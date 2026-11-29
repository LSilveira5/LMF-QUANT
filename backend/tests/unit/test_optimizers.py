"""Portfolio optimization (B5): covariance estimators, QP solver, optimizers, allocator policy.

Optimality is checked independently of the solver: closed-form solutions where they exist,
KKT conditions for bound-constrained problems and random feasible portfolios as a sanity bound.
"""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from lmf_quant.portfolio import optimizers as opt
from lmf_quant.portfolio.allocators import PortfolioConfig, build_allocator
from lmf_quant.portfolio.covariance import CovarianceConfig, estimate, ewma_cov, ledoit_wolf
from lmf_quant.portfolio.qp import solve_qp
from lmf_quant.strategies.base import MarketData


def sample_returns(t=400, n=6, seed=1, drift=0.0004):
    rng = np.random.default_rng(seed)
    vols = np.linspace(0.006, 0.02, n)
    return rng.normal(drift, 1.0, (t, n)) * vols + rng.normal(0, 0.007, (t, 1))


def random_simplex(n, k, lo=0.0, hi=1.0, seed=0):
    """k random long-only fully-invested portfolios inside [lo, hi] (rejection sampling)."""
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(n), size=k * 20)
    w = w[(w >= lo).all(1) & (w <= hi).all(1)]
    return w[:k]


# --- covariance --------------------------------------------------------------------------

def test_sample_covariance_is_numpy_unbiased():
    x = sample_returns()
    est = estimate(x, CovarianceConfig(method="sample"))
    assert np.allclose(est.matrix, np.cov(x, rowvar=False, ddof=1))
    assert est.observations == 400 and est.shrinkage is None


def test_ledoit_wolf_matches_the_paper_formula_computed_the_slow_way():
    x = sample_returns(t=60, n=8, seed=3)
    T, N = x.shape
    xc = x - x.mean(0)
    S = xc.T @ xc / T
    m = np.trace(S) / N
    d2 = np.sum((S - m * np.eye(N)) ** 2) / N
    b2 = sum(np.sum((np.outer(r, r) - S) ** 2) / N for r in xc) / T ** 2   # explicit T x N x N sum
    delta = min(b2, d2) / d2
    expected = delta * m * np.eye(N) + (1 - delta) * S
    got, shrink = ledoit_wolf(x)
    assert shrink == pytest.approx(delta, rel=1e-12)
    assert np.allclose(got, expected, rtol=1e-12, atol=0)
    assert 0 < shrink < 1


def test_ledoit_wolf_improves_conditioning_when_n_is_close_to_t():
    x = sample_returns(t=25, n=20, seed=5)
    s = estimate(x, CovarianceConfig(method="sample"))
    lw = estimate(x, CovarianceConfig(method="ledoit_wolf"))
    assert lw.condition_number < s.condition_number / 5


def test_ewma_weights_by_hand():
    x = np.array([[0.01, 0.0], [0.03, 0.02], [-0.02, 0.01]])
    h = 2
    w = 0.5 ** (np.array([2, 1, 0]) / h)
    w /= w.sum()
    mu = w @ x
    xc = x - mu
    expected = sum(w[t] * np.outer(xc[t], xc[t]) for t in range(3)) / (1 - np.sum(w ** 2))
    assert np.allclose(ewma_cov(x, h), expected)
    # a very long half-life converges to the unbiased sample covariance
    y = sample_returns(t=200, n=3)
    assert np.allclose(ewma_cov(y, 10 ** 9), np.cov(y, rowvar=False), rtol=1e-6)


def test_covariance_config_is_explicit():
    with pytest.raises(ValidationError):
        CovarianceConfig(method="ewma")
    with pytest.raises(ValidationError):
        CovarianceConfig(method="sample", halflife=20)
    with pytest.raises(ValueError):
        estimate(np.array([[0.01, np.nan], [0.02, 0.01]]), CovarianceConfig())


# --- QP solver ---------------------------------------------------------------------------

def test_qp_equality_constrained_closed_form():
    S = np.cov(sample_returns(), rowvar=False)
    n = S.shape[0]
    res = solve_qp(S, np.zeros(n), np.ones((1, n)), [1.0], [1.0])
    w = np.linalg.solve(S, np.ones(n))
    assert res.status == "solved"
    assert np.allclose(res.x, w / w.sum(), atol=1e-8)


def test_qp_reports_infeasibility():
    S = np.eye(3)
    A = np.vstack([np.ones(3), np.eye(3)])
    res = solve_qp(S, np.zeros(3), A, np.r_[1.0, np.zeros(3)], np.r_[1.0, np.full(3, 0.2)])
    assert res.status == "primal_infeasible"


# --- optimizers ----------------------------------------------------------------------------

def kkt_bounded_min_variance(S, w, lo, hi, tol=1e-8):
    """KKT of min w'Sw s.t. sum w = 1, lo <= w <= hi: gradient 2Sw equals λ on free
    coordinates, >= λ at the lower bound, <= λ at the upper bound."""
    g = 2 * S @ w
    free = (w > lo + 1e-9) & (w < hi - 1e-9)
    lam = g[free].mean()
    assert np.allclose(g[free], lam, atol=tol * max(1, abs(lam)) + 1e-12)
    assert np.all(g[w <= lo + 1e-9] >= lam - 1e-10)
    assert np.all(g[w >= hi - 1e-9] <= lam + 1e-10)


def test_min_variance_long_only_with_caps_satisfies_kkt():
    S = np.cov(sample_returns(), rowvar=False)
    n = S.shape[0]
    lo, hi = np.zeros(n), np.full(n, 0.25)
    r = opt.min_variance(opt.Problem(S, lo, hi))
    assert r.status == "solved"
    assert r.weights.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(r.weights >= -1e-12) and np.all(r.weights <= 0.25 + 1e-12)
    kkt_bounded_min_variance(S, r.weights, lo, hi)
    v = r.weights @ S @ r.weights
    assert all(v <= w @ S @ w + 1e-15 for w in random_simplex(n, 500, hi=0.25))


def test_min_variance_groups_turnover_and_gross():
    S = np.cov(sample_returns(), rowvar=False)
    n = S.shape[0]
    free = opt.min_variance(opt.Problem(S, np.zeros(n), np.ones(n)))
    # group cap below the unconstrained allocation binds exactly
    g_idx = np.array([0, 1, 2])
    cap = float(free.weights[g_idx].sum()) - 0.1
    r = opt.min_variance(opt.Problem(S, np.zeros(n), np.ones(n), groups=[opt.Group("g", g_idx, None, cap)]))
    assert r.status == "solved" and r.weights[g_idx].sum() == pytest.approx(cap, abs=1e-10)
    # turnover: from equal weights, at most 0.05 in total may move, and it binds
    w0 = np.full(n, 1 / n)
    r = opt.min_variance(opt.Problem(S, np.zeros(n), np.ones(n), max_turnover=0.05, w_prev=w0))
    assert r.ok and np.abs(r.weights - w0).sum() == pytest.approx(0.05, abs=1e-9)
    assert r.weights @ S @ r.weights < w0 @ S @ w0
    # a turnover limit that does not bind returns the unconstrained solution
    r = opt.min_variance(opt.Problem(S, np.zeros(n), np.ones(n), max_turnover=4.0, w_prev=w0))
    assert np.allclose(r.weights, free.weights, atol=1e-10)
    # long/short with a gross cap: 130/30 at most
    r = opt.min_variance(opt.Problem(S, np.full(n, -0.5), np.ones(n), max_gross=1.6))
    assert r.ok and np.abs(r.weights).sum() <= 1.6 + 1e-9 and r.weights.sum() == pytest.approx(1.0)


def test_max_sharpe_unconstrained_is_the_tangency_portfolio():
    S = np.cov(sample_returns(), rowvar=False)
    n = S.shape[0]
    target = np.array([0.3, 0.2, -0.1, 0.25, 0.15, 0.2])
    mu = 0.05 * S @ target                     # tangency portfolio = Σ^-1 μ / 1'Σ^-1 μ = target
    r = opt.max_sharpe(opt.Problem(S, np.full(n, -10.0), np.full(n, 10.0)), mu)
    assert r.ok and np.allclose(r.weights, target, atol=1e-7)


def test_max_sharpe_long_only_beats_random_portfolios():
    x = sample_returns(drift=0.0006, seed=7)
    S, mu = np.cov(x, rowvar=False), x.mean(0)
    n = S.shape[0]
    r = opt.max_sharpe(opt.Problem(S, np.zeros(n), np.full(n, 0.5)), mu)
    assert r.status == "solved"

    def sharpe(w):
        return (w @ mu) / np.sqrt(w @ S @ w)

    best = sharpe(r.weights)
    assert all(best >= sharpe(w) - 1e-12 for w in random_simplex(n, 2000, hi=0.5))


def test_max_sharpe_without_positive_excess_return_fails_explicitly():
    S = np.cov(sample_returns(), rowvar=False)
    n = S.shape[0]
    r = opt.max_sharpe(opt.Problem(S, np.zeros(n), np.ones(n)), np.full(n, -0.001))
    assert not r.ok and "positive expected excess return" in r.reason


def test_max_diversification_closed_form_and_bound():
    S = np.cov(sample_returns(), rowvar=False)
    n = S.shape[0]
    sd = np.sqrt(np.diag(S))
    r = opt.max_diversification(opt.Problem(S, np.full(n, -10.0), np.full(n, 10.0)))
    w = np.linalg.solve(S, sd)
    assert r.ok and np.allclose(r.weights, w / w.sum(), atol=1e-7)

    def dr(w):
        return (w @ sd) / np.sqrt(w @ S @ w)

    r = opt.max_diversification(opt.Problem(S, np.zeros(n), np.ones(n)))
    assert all(dr(r.weights) >= dr(w) - 1e-12 for w in random_simplex(n, 2000))


def test_infeasible_constraints_are_reported():
    S = np.cov(sample_returns(), rowvar=False)
    n = S.shape[0]
    r = opt.min_variance(opt.Problem(S, np.zeros(n), np.full(n, 0.1)))      # 6 x 10% < 100%
    assert not r.ok and "invested" in r.reason
    g = [opt.Group("a", np.array([0, 1]), 0.7, None), opt.Group("b", np.array([2, 3]), 0.7, None)]
    r = opt.min_variance(opt.Problem(S, np.zeros(n), np.ones(n), groups=g))
    assert not r.ok and r.status in ("primal_infeasible", "max_iter")


# --- HRP ---------------------------------------------------------------------------------

def test_hrp_on_uncorrelated_assets_is_inverse_variance():
    var = np.array([0.04, 0.01, 0.09, 0.02])
    w, _ = opt.hrp(np.diag(var))
    assert np.allclose(w, (1 / var) / (1 / var).sum())


def test_hrp_clusters_correlated_blocks_and_splits_between_them():
    # two blocks of 2 highly correlated assets, uncorrelated across blocks, equal vols
    c = np.array([[1, .9, 0, 0], [.9, 1, 0, 0], [0, 0, 1, .9], [0, 0, .9, 1]]) * 0.01
    w, order = opt.hrp(c)
    assert {frozenset(order[:2]), frozenset(order[2:])} == {frozenset({0, 1}), frozenset({2, 3})}
    assert np.allclose(w, 0.25)
    assert w.sum() == pytest.approx(1.0)


def test_single_linkage_follows_scipy_convention():
    d = np.array([[0, 1, 5, 6], [1, 0, 4, 7], [5, 4, 0, 2], [6, 7, 2, 0]], float)
    # scipy.cluster.hierarchy.linkage(squareform(d), "single") -> [[0,1],[2,3],[4,5]]
    assert opt._single_linkage(d) == [(0, 1), (2, 3), (4, 5)]


# --- allocator policy --------------------------------------------------------------------

def market(x, rf=0.0001, start="2020-01-01"):
    idx = pd.bdate_range(start, periods=len(x), tz="UTC")
    bars = {f"A{i}": pd.DataFrame({"close": 100 * np.exp(np.cumsum(x[:, i]))}, index=idx) for i in range(x.shape[1])}
    return MarketData(bars, 252.0, pd.Series(rf, index=idx))


def test_config_defaults_are_resolved_and_recorded():
    cfg = PortfolioConfig(method="max_sharpe")
    assert cfg.covariance.method == "sample" and cfg.expected_returns == "historical_mean"
    assert cfg.constraints.long_only and cfg.constraints.invested == 1.0
    assert PortfolioConfig(method="hrp").constraints is None
    with pytest.raises(ValidationError):
        PortfolioConfig(method="hrp", constraints={"max_weight": 0.3})
    with pytest.raises(ValidationError):
        PortfolioConfig(method="risk_parity", constraints={"max_weight": 0.3})
    with pytest.raises(ValidationError):
        PortfolioConfig(method="inverse_vol", covariance={"method": "ledoit_wolf"})
    with pytest.raises(ValidationError):
        PortfolioConfig(method="min_variance", constraints={"min_weight": -0.1})       # long_only
    with pytest.raises(ValidationError):
        PortfolioConfig(method="min_variance", expected_returns="historical_mean")


@pytest.mark.parametrize("method", ["min_variance", "max_sharpe", "max_diversification", "hrp"])
def test_optimized_budgets_are_causal(method):
    x = sample_returns(t=300, drift=0.0008)
    full = market(x)
    cut = full.index[200]
    cfg = PortfolioConfig(method=method, rebalance="M", lookback=60)
    a = build_allocator(cfg).budgets(full)
    b = build_allocator(cfg).budgets(full.truncate(cut))
    assert np.allclose(a.loc[:cut].to_numpy(), b.to_numpy(), atol=1e-12)
    assert (a.iloc[-1].sum()) == pytest.approx(1.0)


def test_failed_optimization_keeps_previous_budgets_and_reports_it():
    x = sample_returns(t=300)
    data = market(x)
    cfg = PortfolioConfig(method="min_variance", rebalance="M", lookback=60,
                          constraints={"max_weight": 0.5, "max_turnover": 0.3})
    alloc = build_allocator(cfg)
    alloc.budgets(data)
    assert all(d["status"] in opt.ACCEPTED for d in alloc.diagnostics)
    assert alloc.diagnostics[0]["turnover_constraint"] == "not applied (initial allocation)"
    assert all(d["turnover"] <= 0.3 + 1e-9 for d in alloc.diagnostics[1:])
    # max Sharpe with only negative excess returns: every rebalance fails, budgets stay at cash
    bad = market(x, rf=0.01)
    alloc = build_allocator(PortfolioConfig(method="max_sharpe", rebalance="M", lookback=60))
    b = alloc.budgets(bad)
    assert (b.to_numpy() == 0).all()
    assert all(d["action"] == "kept previous budgets" for d in alloc.diagnostics)
    assert "positive expected excess return" in alloc.diagnostics[0]["reason"]


def test_assets_without_full_window_are_excluded_and_listed():
    x = sample_returns(t=300)
    data = market(x)
    late = data.bars["A5"].copy()
    late.iloc[:250] = np.nan                     # listed late
    data = MarketData({**data.bars, "A5": late}, 252.0, data.risk_free)
    alloc = build_allocator(PortfolioConfig(method="min_variance", rebalance="M", lookback=60))
    b = alloc.budgets(data)
    first = next(d for d in alloc.diagnostics)
    assert "A5" in first["excluded"] and first["weights"]["A5"] == 0.0
    assert b["A5"].iloc[:250].eq(0).all()
    assert b.iloc[-1].sum() == pytest.approx(1.0)
