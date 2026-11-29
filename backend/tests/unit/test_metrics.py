"""Metric validation against synthetic series with hand-derived answers.

Expected values are derived analytically in the comments, never by calling the code under test.
"""

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lmf_quant.analytics import metrics as m
from lmf_quant.analytics.relative import relative_metrics
from lmf_quant.analytics.trades import trade_statistics
from lmf_quant.risk.drawdown import drawdown_episodes, drawdown_summary, max_drawdown
from lmf_quant.risk.var import historical_cvar, historical_var

PPY = 252


def _series(values, start="2020-01-01", freq="D"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq=freq), dtype=float)


# --- returns ---------------------------------------------------------------------------------

def test_total_return_and_cagr_exact_calendar_year():
    # 100 -> 110 over exactly 365 calendar days: CAGR = 1.1^(365.25/365) - 1
    eq = pd.Series([100.0, 110.0], index=pd.to_datetime(["2021-01-01", "2022-01-01"]))
    assert m.total_return(eq) == pytest.approx(0.10)
    assert m.cagr(eq) == pytest.approx(1.1 ** (365.25 / 365) - 1, rel=1e-12)


def test_cagr_two_years_doubling():
    # doubling over 730.5 days (two "365.25-day years") -> CAGR = sqrt(2) - 1
    idx = pd.DatetimeIndex([pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-01") + pd.Timedelta(days=730.5)])
    eq = pd.Series([1.0, 2.0], index=idx)
    assert m.cagr(eq) == pytest.approx(math.sqrt(2) - 1, rel=1e-12)


def test_cagr_total_loss():
    eq = _series([100.0, 50.0, 0.0])
    assert m.cagr(eq) == -1.0


def test_annualized_return_constant_daily():
    # 252 periods of +0.1% -> annualized = 1.001^252 - 1
    r = _series([0.001] * 252)
    assert m.annualized_return(r, PPY) == pytest.approx(1.001**252 - 1, rel=1e-12)


def test_annual_to_period_rate_round_trip():
    daily = m.annual_to_period_rate(0.1365, 252)
    assert (1 + daily) ** 252 == pytest.approx(1.1365, rel=1e-12)


# --- volatility / ratios ---------------------------------------------------------------------

def test_volatility_alternating():
    # returns alternate +a, -a (n even): mean 0, sample var = n*a^2/(n-1)
    a, n = 0.01, 100
    r = _series([a, -a] * (n // 2))
    assert m.volatility(r, PPY) == pytest.approx(a * math.sqrt(n / (n - 1)) * math.sqrt(PPY), rel=1e-12)


def test_sharpe_two_points():
    # r = [0.01, 0.03]: mean 0.02, sd = sqrt(2*0.01^2/1) = 0.01*sqrt(2)
    r = _series([0.01, 0.03])
    assert m.sharpe_ratio(r, PPY) == pytest.approx(0.02 / (0.01 * math.sqrt(2)) * math.sqrt(PPY))
    # with rf 0.005/period: excess mean 0.015, same sd
    assert m.sharpe_ratio(r, PPY, rf=0.005) == pytest.approx(0.015 / (0.01 * math.sqrt(2)) * math.sqrt(PPY))


def test_sharpe_with_rf_series_alignment():
    r = _series([0.01, 0.03, 0.02])
    rf = _series([0.0, 0.01, 0.0])
    # excess = [0.01, 0.02, 0.02]: mean 0.05/3, sd from deviations (-1/150, 1/300, 1/300)
    ex = np.array([0.01, 0.02, 0.02])
    expected = ex.mean() / ex.std(ddof=1) * math.sqrt(PPY)
    assert m.sharpe_ratio(r, PPY, rf=rf) == pytest.approx(expected)


def test_rf_series_must_cover_returns():
    r = _series([0.01, 0.03, 0.02])
    with pytest.raises(ValueError):
        m.sharpe_ratio(r, PPY, rf=r.iloc[:2])


def test_sharpe_zero_variance_is_nan():
    assert math.isnan(m.sharpe_ratio(_series([0.01] * 10), PPY))


def test_sortino_hand_computed():
    # r = [0.03, -0.01, 0.02, -0.02]; mean = 0.005
    # downside squares: 0.0001, 0.0004 over N=4 -> DD = sqrt(0.000125)
    r = _series([0.03, -0.01, 0.02, -0.02])
    expected = 0.005 / math.sqrt(0.000125) * math.sqrt(PPY)
    assert m.sortino_ratio(r, PPY) == pytest.approx(expected, rel=1e-12)
    assert m.downside_deviation(r, PPY) == pytest.approx(math.sqrt(0.000125) * math.sqrt(PPY))


def test_calmar():
    assert m.calmar_ratio(0.20, -0.40) == pytest.approx(0.5)
    assert math.isnan(m.calmar_ratio(0.20, 0.0))


def test_omega():
    r = _series([0.02, -0.01, 0.03, -0.02])
    assert m.omega_ratio(r) == pytest.approx(0.05 / 0.03)


# --- drawdown --------------------------------------------------------------------------------

EQ_DD = _series([100, 120, 90, 110, 130, 65, 140])


def test_max_drawdown():
    # deepest: 130 -> 65 = -50%
    assert max_drawdown(EQ_DD) == pytest.approx(-0.5)


def test_drawdown_episodes_sorted_by_depth():
    eps = drawdown_episodes(EQ_DD)
    assert [round(e.depth, 10) for e in eps] == [-0.5, -0.25]
    deep, shallow = eps
    idx = EQ_DD.index
    assert (deep.peak, deep.trough, deep.recovery) == (idx[4], idx[5], idx[6])
    assert (shallow.peak, shallow.trough, shallow.recovery) == (idx[1], idx[2], idx[4])
    assert shallow.bars_to_trough == 1 and shallow.bars_to_recovery == 3
    assert shallow.duration_days == 3


def test_unrecovered_drawdown():
    eq = _series([100, 110, 99, 88])
    (ep,) = drawdown_episodes(eq)
    assert ep.recovery is None and ep.bars_to_recovery is None
    assert ep.depth == pytest.approx(88 / 110 - 1)
    assert ep.duration_days == 2  # peak (day 1) -> last observation (day 3)
    s = drawdown_summary(eq)
    assert s["max_drawdown_recovery"] is None


def test_no_drawdown():
    eq = _series([1, 2, 3, 4])
    assert max_drawdown(eq) == 0.0
    assert drawdown_episodes(eq) == []


# --- VaR -------------------------------------------------------------------------------------

def test_historical_var_cvar():
    # 101 evenly spaced returns from -0.50 to 0.50; 5% quantile at position 5 -> -0.45
    r = _series(np.round(np.linspace(-0.5, 0.5, 101), 10))
    assert historical_var(r, 0.95) == pytest.approx(-0.45)
    # tail = -0.50..-0.45 (6 values): mean -0.475
    assert historical_cvar(r, 0.95) == pytest.approx(-0.475)


# --- relative --------------------------------------------------------------------------------

def test_relative_exact_linear_relation():
    rng = np.random.default_rng(0)
    b = _series(rng.normal(0.0005, 0.01, 500))
    p = 2.0 * b + 0.001  # beta 2, alpha 0.001/period, correlation 1
    out = relative_metrics(p, b, PPY)
    assert out["beta"] == pytest.approx(2.0)
    assert out["correlation"] == pytest.approx(1.0)
    assert out["alpha"] == pytest.approx(0.001 * PPY)
    # active = b + 0.001 -> TE = sd(b) * sqrt(252)
    assert out["tracking_error"] == pytest.approx(b.std(ddof=1) * math.sqrt(PPY))
    assert out["information_ratio"] == pytest.approx((b.mean() + 0.001) * PPY / out["tracking_error"])


def test_relative_uses_intersection_of_dates():
    b = _series([0.01, -0.01, 0.02, 0.0])
    p = b.iloc[1:] * 1.0
    assert relative_metrics(p, b, PPY)["observations"] == 3


# --- periodic returns ------------------------------------------------------------------------

def test_monthly_returns_table():
    idx = pd.to_datetime(["2021-01-01", "2021-01-31", "2021-02-28", "2021-03-31"])
    eq = pd.Series([100.0, 110.0, 99.0, 99.0], index=idx)
    t = m.monthly_returns_table(eq)
    assert t.loc[2021, 1] == pytest.approx(0.10)
    assert t.loc[2021, 2] == pytest.approx(-0.10)
    assert t.loc[2021, 3] == pytest.approx(0.0)
    assert t.loc[2021, "YTD"] == pytest.approx(-0.01)
    assert math.isnan(t.loc[2021, 4])


# --- trades ----------------------------------------------------------------------------------

def test_trade_statistics():
    trades = pd.DataFrame(
        {"pnl": [100.0, -50.0, 200.0, -100.0], "return_pct": [0.1, -0.05, 0.2, -0.1], "holding_bars": [5, 3, 10, 2]}
    )
    s = trade_statistics(trades)
    assert s["number_of_trades"] == 4
    assert s["win_rate"] == 0.5 and s["loss_rate"] == 0.5
    assert s["average_win"] == 150.0 and s["average_loss"] == -75.0
    assert s["profit_factor"] == pytest.approx(300 / 150)
    assert s["expectancy"] == pytest.approx(37.5)
    assert s["average_holding_bars"] == 5.0


# --- properties ------------------------------------------------------------------------------

returns_strategy = st.lists(
    st.floats(min_value=-0.2, max_value=0.2, allow_nan=False), min_size=5, max_size=200
)


@settings(max_examples=100, deadline=None)
@given(returns_strategy, st.floats(min_value=0.1, max_value=10))
def test_sharpe_scale_invariant(rs, k):
    r = _series(rs)
    s1, s2 = m.sharpe_ratio(r, PPY), m.sharpe_ratio(r * k, PPY)
    if not (math.isnan(s1) or math.isnan(s2)):
        assert s2 == pytest.approx(s1, rel=1e-6, abs=1e-9)


@settings(max_examples=100, deadline=None)
@given(returns_strategy, st.floats(min_value=0.01, max_value=1e6))
def test_drawdown_bounds_and_scale_invariance(rs, k):
    eq = _series(np.cumprod(1 + np.array(rs)) * 100)
    mdd = max_drawdown(eq)
    assert -1.0 <= mdd <= 0.0
    assert max_drawdown(eq * k) == pytest.approx(mdd, abs=1e-12)
