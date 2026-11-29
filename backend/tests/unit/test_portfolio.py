"""Allocator tests: hand-derived weights and the defining property of each method."""

import math

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.portfolio.allocators import PortfolioConfig, build_allocator, risk_parity_weights
from lmf_quant.strategies.base import MarketData


def alternating(a: float, n: int) -> np.ndarray:
    """Prices whose returns alternate +a, -a (sample vol known in closed form)."""
    return 100 * np.cumprod(np.r_[1.0, np.tile([1 + a, 1 - a], n // 2)])


def md(**series):
    n = len(next(iter(series.values())))
    idx = pd.bdate_range("2024-01-01", periods=n, tz="UTC")
    return MarketData({k: pd.DataFrame({"close": np.asarray(v, float)}, index=idx) for k, v in series.items()})


def last_budget(method, data, **kw):
    alloc = build_allocator(PortfolioConfig(method=method, rebalance="D", lookback=20, **kw))
    return alloc.budgets(data).iloc[-1]


def test_equal_and_fixed_weight():
    data = md(A=np.ones(30), B=np.ones(30), C=np.ones(30))
    assert last_budget("equal_weight", data).tolist() == pytest.approx([1 / 3] * 3)
    b = last_budget("fixed_weight", data, weights={"A": 0.4, "B": 0.3, "C": 0.2})
    assert b.tolist() == pytest.approx([0.4, 0.3, 0.2])  # 10% cash


def test_inverse_vol_hand_computed():
    # vol(B) = 2 * vol(A) -> budgets 2/3, 1/3
    data = md(A=alternating(0.01, 40), B=alternating(0.02, 40))
    assert last_budget("inverse_vol", data).tolist() == pytest.approx([2 / 3, 1 / 3], rel=1e-9)


def test_risk_parity_equals_inverse_vol_when_uncorrelated_diagonal():
    cov = np.diag([0.01, 0.04, 0.09])
    w = risk_parity_weights(cov)
    inv = 1 / np.sqrt(np.diag(cov))
    assert w == pytest.approx(inv / inv.sum(), rel=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_risk_parity_equal_risk_contributions(seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(6, 6))
    cov = a @ a.T / 6 + np.eye(6) * 0.01
    w = risk_parity_weights(cov)
    rc = w * (cov @ w)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    assert rc / rc.sum() == pytest.approx(np.full(6, 1 / 6), abs=1e-9)


def test_momentum_allocation_proportional_and_cash():
    up_small = np.linspace(100, 110, 30)   # ~ +10% over the window
    up_big = np.linspace(100, 130, 30)
    down = np.linspace(100, 80, 30)
    b = last_budget("momentum", md(A=up_small, B=up_big, C=down))
    ra, rb = up_small[-1] / up_small[-21] - 1, up_big[-1] / up_big[-21] - 1
    assert b.tolist() == pytest.approx([ra / (ra + rb), rb / (ra + rb), 0.0])
    assert last_budget("momentum", md(A=down, B=down)).sum() == 0.0


def test_vol_target_portfolio_hits_target():
    data = md(A=alternating(0.02, 40), B=alternating(0.02, 40)[::-1])
    b = last_budget("vol_target", data, target_vol=0.05)
    rets = data.close.pct_change().iloc[-20:]
    vol = math.sqrt(b.to_numpy() @ rets.cov().to_numpy() @ b.to_numpy()) * math.sqrt(252)
    assert vol == pytest.approx(0.05, rel=1e-9)
    assert last_budget("vol_target", data, target_vol=1.9).sum() == pytest.approx(1.0)  # capped


def test_no_history_means_cash():
    data = md(A=alternating(0.01, 10), B=alternating(0.02, 10))
    assert last_budget("risk_parity", data).sum() == 0.0  # 10 returns < lookback 20


def test_budgets_held_between_monthly_rebalances():
    idx = pd.bdate_range("2024-01-01", "2024-04-30", tz="UTC")
    rng = np.random.default_rng(0)
    data = MarketData({s: pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))}, index=idx)
                       for s in ("A", "B")})
    b = build_allocator(PortfolioConfig(method="inverse_vol", rebalance="M", lookback=10)).budgets(data)
    for _, month in b.groupby(b.index.month):
        assert (month.nunique() == 1).all()


@pytest.mark.parametrize("method", ["equal_weight", "inverse_vol", "risk_parity", "momentum", "vol_target"])
def test_budgets_have_no_lookahead(method):
    idx = pd.bdate_range("2023-01-02", periods=200, tz="UTC")
    rng = np.random.default_rng(1)
    data = MarketData({s: pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0, 0.015, 200)))}, index=idx)
                       for s in ("A", "B", "C")})
    alloc = build_allocator(PortfolioConfig(method=method, rebalance="W", lookback=30))
    full = alloc.budgets(data)
    for t in idx[[40, 99, 150, 199]]:
        pd.testing.assert_series_equal(alloc.budgets(data.truncate(t)).loc[t], full.loc[t], check_names=False)


def test_config_validation():
    with pytest.raises(ValidationError):
        PortfolioConfig(method="fixed_weight", weights={"A": 0.7, "B": 0.5})
    with pytest.raises(ValidationError):
        PortfolioConfig(method="fixed_weight")
    with pytest.raises(ValidationError, match="not in the backtest"):
        BacktestConfig(assets=["A"], strategy="BUY_AND_HOLD", start_date="2020-01-01", end_date="2021-01-01",
                       initial_capital=1, commission=0, slippage=0,
                       portfolio={"method": "fixed_weight", "weights": {"ZZZ": 0.5}})
