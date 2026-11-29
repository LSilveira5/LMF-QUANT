"""Risk engine 2.0 (B4): attribution identities, ex-ante decompositions, factor model, key rates."""

import math
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.engine import run_engine
from lmf_quant.fixed_income.pricing import FlowSet, risk_measures
from lmf_quant.fixed_income.zero_curve import ZeroCurve, pv
from lmf_quant.portfolio.covariance import CovarianceConfig
from lmf_quant.risk.attribution import contribution_returns, ex_ante, ex_post
from lmf_quant.risk.factors import factor_model
from lmf_quant.risk.fixed_income import KEY_TENORS_BD, _hats, key_rate_durations
from tests.unit.test_engine_audit import scenario


@pytest.mark.parametrize("seed", range(6))
def test_ex_post_contributions_add_up_exactly(seed):
    inp, st = scenario(seed)
    r = run_engine(inp, st)
    ts = r.timeseries
    c = contribution_returns(r.asset_pnl, ts, st.initial_capital)
    assert np.allclose(c.sum(axis=1).to_numpy(), ts["equity"].pct_change().iloc[1:].to_numpy(), atol=1e-12)
    rep = ex_post(r.asset_pnl, ts, st.initial_capital, 252.0, drawdowns=3)
    vol = ts["equity"].pct_change().iloc[1:].std(ddof=1) * math.sqrt(252)
    assert rep["portfolio_volatility"] == pytest.approx(vol, rel=1e-10)
    assert sum(x["volatility_contribution"] for x in rep["contributions"]) == pytest.approx(vol, rel=1e-10)
    assert sum(x["volatility_share"] for x in rep["contributions"]) == pytest.approx(1.0, rel=1e-10)
    for e in rep["drawdowns"]:
        assert e["sum_of_contributions"] == pytest.approx(e["depth"], abs=1e-12)


def returns_frame(t=300, n=4, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=t, tz="UTC")
    x = rng.normal(0.0003, 0.01, (t, n)) * np.linspace(0.8, 2.0, n) + rng.normal(0, 0.006, (t, 1))
    return pd.DataFrame(x, index=idx, columns=[f"A{i}" for i in range(n)])


def test_ex_ante_decompositions_by_hand():
    R = returns_frame()
    w = pd.Series({"A0": 0.3, "A1": 0.2, "A2": 0.0, "A3": 0.4})     # 10% cash, A2 not held
    rep = ex_ante(w, R, CovarianceConfig(), 0.99, 252.0)
    assert rep["status"] == "ok" and rep["cash_weight"] == pytest.approx(0.1)
    held = ["A0", "A1", "A3"]
    S = np.cov(R[held].to_numpy(), rowvar=False)
    wv = w[held].to_numpy()
    sd = math.sqrt(wv @ S @ wv)
    z = NormalDist().inv_cdf(0.99)
    assert rep["volatility"] == pytest.approx(sd * math.sqrt(252))
    assert rep["var_parametric"] == pytest.approx(-z * sd)
    assets = {a["symbol"]: a for a in rep["assets"]}
    assert set(assets) == set(held)
    assert sum(a["ctr"] for a in assets.values()) == pytest.approx(rep["volatility"])
    assert sum(a["component_var"] for a in assets.values()) == pytest.approx(rep["var_parametric"])
    assert sum(a["risk_share"] for a in assets.values()) == pytest.approx(1.0)
    assert sum(a["component_es_historical"] for a in assets.values()) == pytest.approx(rep["es_historical"])
    scen = R[held].to_numpy() @ wv
    assert rep["var_historical"] == pytest.approx(np.quantile(scen, 0.01))
    # marginal VaR is the derivative of VaR with respect to the weight (finite difference)
    h = 1e-6
    w2 = w.copy()
    w2["A1"] += h
    num = (ex_ante(w2, R, CovarianceConfig(), 0.99, 252.0)["var_parametric"] - rep["var_parametric"]) / h
    assert assets["A1"]["marginal_var"] == pytest.approx(num, rel=1e-4)


def test_ex_ante_missing_window_is_data_not_available():
    R = returns_frame()
    R.iloc[:10, 1] = np.nan
    rep = ex_ante(pd.Series({"A0": 0.5, "A1": 0.5}), R, CovarianceConfig(), 0.95, 252.0)
    assert rep["status"] == "DATA NOT AVAILABLE" and "A1" in rep["reason"]
    assert ex_ante(pd.Series({"A0": 0.0}), R, CovarianceConfig(), 0.95, 252.0)["status"] == "no positions"


def test_factor_model_recovers_exposures_and_decomposes_variance():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2022-01-03", periods=500, tz="UTC")
    F = pd.DataFrame(rng.normal(0, 0.01, (500, 2)), index=idx, columns=["MKT", "USD"])
    port = 0.0002 + 1.2 * F["MKT"] - 0.4 * F["USD"] + rng.normal(0, 0.003, 500)
    rep = factor_model(pd.Series(port, index=idx), F, 252.0)
    ex = {e["factor"]: e for e in rep["exposures"]}
    assert ex["MKT"]["exposure"] == pytest.approx(1.2, abs=0.05) and ex["USD"]["exposure"] == pytest.approx(-0.4, abs=0.05)
    assert rep["systematic_share"] + rep["specific_share"] == pytest.approx(1.0, abs=1e-12)
    assert sum(e["variance_share"] for e in rep["exposures"]) == pytest.approx(rep["systematic_share"])
    # compare with numpy's least squares directly
    X = np.column_stack([np.ones(500), F.to_numpy()])
    coef = np.linalg.lstsq(X, port.to_numpy(), rcond=None)[0]
    assert ex["MKT"]["exposure"] == pytest.approx(coef[1], rel=1e-12)
    assert factor_model(pd.Series(port, index=idx), F.iloc[:0], 252.0)["status"] == "DATA NOT AVAILABLE"
    assert factor_model(pd.Series(port, index=idx), F[[]], 252.0)["status"] == "not configured"


def test_key_rate_weights_partition_unity():
    du = np.array([10, 126, 200, 252, 400, 1000, 2520, 4000, 5040, 8000], float)
    h = _hats(du, KEY_TENORS_BD)
    assert np.allclose(h.sum(axis=0), 1.0)
    assert h[0, 0] == 1 and h[-1, -1] == 1 and h[1, 3] == 1


def test_key_rate_durations_add_up_to_effective_duration():
    curve = ZeroCurve(np.array([21, 126, 252, 504, 1008, 2520, 5040, 7560]),
                      np.array([10.5, 10.8, 11.2, 11.6, 12.0, 12.1, 11.9, 11.8]))
    du = np.array([100, 226, 352, 478, 604, 730, 856, 982, 1108, 1234], float)
    amounts = np.r_[np.full(9, 48.8), 1048.8]
    k = key_rate_durations(curve, du, amounts, spread=0.001)
    assert k["price"] == pytest.approx(pv(curve, du, amounts, 0.001), rel=1e-12)
    assert sum(k["key_rate_durations"]) == pytest.approx(k["effective_duration"], rel=1e-6)
    # a flat curve reduces to the yield-based modified duration of fixed_income/pricing.py
    flat = ZeroCurve(np.array([1, 7560]), np.array([12.0, 12.0]))
    kf = key_rate_durations(flat, du, amounts)
    rm = risk_measures(FlowSet(du / 252, amounts), 0.12)
    assert kf["effective_duration"] == pytest.approx(rm.modified_duration, rel=1e-6)
