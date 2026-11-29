"""Known-value tests for the strategy library (look-ahead/shape tests run for every
registered strategy in test_strategies.py)."""

import math

import numpy as np
import pandas as pd
import pytest

from lmf_quant.strategies.base import MarketData
from lmf_quant.strategies.helpers import hysteresis, rebalance_mask, wilder_rsi
from lmf_quant.strategies.registry import all_strategies, build_strategy


def md(**series):
    n = len(next(iter(series.values())))
    idx = pd.bdate_range("2024-01-01", periods=n, tz="UTC")
    bars = {}
    for sym, c in series.items():
        c = np.asarray(c, dtype=float)
        bars[sym] = pd.DataFrame({"open": c, "high": c, "low": c, "close": c}, index=idx)
    return MarketData(bars)


def test_library_registered():
    codes = {s.code for s in all_strategies()}
    assert {"MOMENTUM", "MEAN_REVERSION", "RSI", "BREAKOUT", "DUAL_MOMENTUM", "VOL_TARGET"} <= codes


def test_rebalance_mask_first_bar_of_month():
    idx = pd.DatetimeIndex(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02", "2024-03-01"], tz="UTC")
    assert rebalance_mask(idx, "M").tolist() == [True, False, True, False, True]


def test_hysteresis_keeps_state_between_signals():
    idx = pd.RangeIndex(6)
    enter = pd.DataFrame({"x": [False, True, False, False, False, True]}, index=idx)
    exit_ = pd.DataFrame({"x": [False, False, False, True, False, False]}, index=idx)
    assert hysteresis(enter, exit_)["x"].tolist() == [0, 1, 1, 0, 0, 1]


def test_wilder_rsi_extremes():
    up = pd.DataFrame({"x": np.arange(1.0, 31.0)})
    assert wilder_rsi(up, 14)["x"].iloc[-1] == pytest.approx(100.0)
    flat = pd.DataFrame({"x": np.full(30, 5.0)})
    assert wilder_rsi(flat, 14)["x"].iloc[-1] == 50.0


def test_wilder_rsi_hand_computed():
    # period 2, changes: +1, -1, +2 -> alpha 1/2
    # after 2 changes: gain avg = (0*... ) computed by EMA(adjust=False) seeded at first value:
    # gains: [nan, 1, 0, 2] -> ewm: g1=1, g2=0.5, g3=1.25 ; losses: [nan, 0, 1, 0] -> l1=0, l2=0.5, l3=0.25
    c = pd.DataFrame({"x": [10.0, 11.0, 10.0, 12.0]})
    rsi = wilder_rsi(c, 2)["x"]
    assert math.isnan(rsi.iloc[1])  # min_periods=2 changes
    assert rsi.iloc[2] == pytest.approx(100 - 100 / (1 + 0.5 / 0.5))
    assert rsi.iloc[3] == pytest.approx(100 - 100 / (1 + 1.25 / 0.25))


def test_momentum_known_values():
    c = [10, 10, 10, 12, 12, 9, 9, 9]
    sig = build_strategy("MOMENTUM", {"lookback": 3, "skip": 0, "rebalance": "D"}).generate_signals(md(X=c))["X"]
    # t=3: 12/10-1>0 ->1 ; t=4: 12/10 ->1 ; t=5: 9/10 -> 0 ; t=6: 9/12 ->0 ; t=7: 9/12 ->0
    assert sig.tolist() == [0, 0, 0, 1, 1, 0, 0, 0]


def test_momentum_holds_between_monthly_rebalances():
    idx = pd.bdate_range("2024-01-01", "2024-03-29", tz="UTC")
    c = np.r_[np.linspace(10, 20, 30), np.linspace(20, 5, len(idx) - 30)]
    data = MarketData({"X": pd.DataFrame({"close": c}, index=idx)})
    sig = build_strategy("MOMENTUM", {"lookback": 5, "skip": 0, "rebalance": "M"}).generate_signals(data)["X"]
    for _, month in sig.groupby(sig.index.month):
        assert month.nunique() == 1  # constant within each month


def test_mean_reversion_enters_and_exits():
    c = [10] * 5 + [7, 8, 9, 10, 11, 11]
    sig = build_strategy("MEAN_REVERSION", {"window": 5, "entry_z": 1.5, "exit_z": 0.0}).generate_signals(md(X=c))["X"]
    assert sig.iloc[5] == 1  # sharp drop: z well below -1.5
    assert sig.iloc[-1] == 0  # back above the mean -> exited
    assert sig.iloc[:5].sum() == 0


def test_breakout_uses_previous_bars_only():
    c = [10, 11, 10, 11, 12, 11, 9, 8]
    sig = build_strategy("BREAKOUT", {"entry_window": 3, "exit_window": 2}).generate_signals(md(X=c))["X"]
    # t=4: close 12 > max(11,10,11)=11 -> enter ; t=6: 9 < min(12,11)=11 -> exit
    assert sig.tolist() == [0, 0, 0, 0, 1, 1, 0, 0]


def test_dual_momentum_picks_winner_or_cash():
    up = np.linspace(10, 20, 30)
    down = np.linspace(20, 10, 30)
    s = build_strategy("DUAL_MOMENTUM", {"lookback": 5, "top_n": 1, "rebalance": "D"})
    sig = s.generate_signals(md(A=up, B=down))
    assert sig.iloc[-1].tolist() == [1.0, 0.0]
    assert s.generate_positions(sig).iloc[-1].tolist() == [1.0, 0.0]
    both_down = s.generate_signals(md(A=down, B=down[::-1][::-1] * 0.9))
    assert both_down.iloc[-1].sum() == 0  # absolute momentum filter -> cash


def test_vol_target_scale():
    a, n = 0.01, 40
    c = 100 * np.cumprod(np.r_[1.0, np.tile([1 + a, 1 - a], n // 2)])
    data = md(X=c)
    sig = build_strategy("VOL_TARGET", {"target_vol": 0.05, "vol_window": 20, "rebalance": "D"}).generate_signals(data)["X"]
    rets = pd.Series(c).pct_change().iloc[-20:]
    vol = rets.std(ddof=1) * math.sqrt(252)
    assert sig.iloc[-1] == pytest.approx(0.05 / vol)
    capped = build_strategy("VOL_TARGET", {"target_vol": 1.5, "vol_window": 20, "rebalance": "D"}).generate_signals(data)["X"]
    assert capped.iloc[-1] == 1.0
