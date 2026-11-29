"""B4.1.1: the library against the inline indicator math of the existing strategies, on forward-filled clean data (what
the strategies receive from the runner). The strategies are NOT changed and do NOT import the library; these tests only
record where the two agree and every intentional difference:

* SMA_CROSSOVER: SMA equals pandas rolling mean within 1e-12 (the library sums the window oldest first, pandas keeps a
  running compensated sum), and the signals are identical;
* MEAN_REVERSION: ZSCORE(ddof 1) equals its z within tolerance; identical signals;
* BREAKOUT: its channels are DONCHIAN shifted by one bar (the library includes the current bar) - bit for bit;
* VOL_TARGET: VOLATILITY(simple, ddof 1, periods_per_year = the run's ppy) equals its volatility within tolerance;
* MOMENTUM: ROC(n) = 100 x trailing_return(n, 0) bit for bit;
* RSI: different seed (Wilder's mean of the first n changes vs the first change) and both-zero rule (NaN vs 50): the two
  converge geometrically; recorded, not unified.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lmf_quant.strategies.helpers import hysteresis, trailing_return, wilder_rsi
from lmf_quant.strategies.indicators.panels import RawPanels
from lmf_quant.strategies.indicators.registry import compute
from lmf_quant.strategies.registry import build_strategy
from tests import ohlcv_world as ow
from tests.comparison import assert_close

pytestmark = pytest.mark.strategy_research

KINDS = ["business", "crypto", "mixed"]


def filled(kind):
    data = ow.market_data(kind, fill=True)
    return data, RawPanels.from_bars(data.bars)


def stale(kind) -> pd.DataFrame:
    """True after a symbol's last real bar, where forward filling repeats its last close (CRY on the mixed calendar:
    its series ends ~6 weeks before EQ_A's). There the strategies' pandas rolling std is cancellation noise (~1e-9 instead
    of 0) and the library is exact: a flat window has std 0, so z is NaN and the volatility is 0."""
    raw = ow.market_data(kind).close
    last = {s: raw[s].last_valid_index() for s in raw.columns}
    return pd.DataFrame({s: raw.index > last[s] for s in raw.columns}, index=raw.index)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("fast, slow", [(5, 20), (20, 50)])
def test_sma_crossover(kind, fast, slow):
    data, panels = filled(kind)
    f = compute("SMA", panels, {"period": fast})["value"]
    s = compute("SMA", panels, {"period": slow})["value"]
    pf = data.close.rolling(fast, min_periods=fast).mean()
    assert_close(f.to_numpy(), pf.to_numpy(), rtol=1e-12, atol=1e-12, what="SMA vs pandas rolling mean")
    signal = pd.DataFrame(0.0, index=f.index, columns=f.columns).mask(f > s, 1.0).mask(f < s, -1.0).where(s.notna(), 0.0)
    got = build_strategy("SMA_CROSSOVER", {"fast_period": fast, "slow_period": slow, "allow_short": True}
                         ).generate_signals(data)
    assert got.equals(signal)


@pytest.mark.parametrize("kind", KINDS)
def test_mean_reversion(kind):
    data, panels = filled(kind)
    p = {"window": 10, "entry_z": 1.2, "exit_z": 0.2, "allow_short": True}
    z = compute("ZSCORE", panels, {"period": 10, "ddof": 1})["value"]
    mean = data.close.rolling(10, min_periods=10).mean()
    std = data.close.rolling(10, min_periods=10).std(ddof=1)
    theirs = (data.close - mean) / std.where(std > 0)
    real = ~stale(kind).to_numpy()
    assert_close(z.to_numpy()[real], theirs.to_numpy()[real], rtol=1e-9, atol=1e-9, what="ZSCORE vs MEAN_REVERSION z")
    long = hysteresis(z < -1.2, z > -0.2)
    short = hysteresis(z > 1.2, z < 0.2, level=-1.0)
    got = build_strategy("MEAN_REVERSION", p).generate_signals(data)
    assert got.where(real).equals((long + short).where(real))
    if not real.all():                                      # the stale tail: the library leaves z undefined
        assert np.isnan(z.to_numpy()[~real][12:]).all()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("entry, exit_", [(10, 5), (55, 20)])
def test_breakout_channels_are_donchian_shifted_by_one_bar(kind, entry, exit_):
    data, panels = filled(kind)
    upper = compute("DONCHIAN", panels, {"period": entry})["upper"].shift(1)
    lower = compute("DONCHIAN", panels, {"period": exit_})["lower"].shift(1)
    theirs_up = data.field("high").rolling(entry, min_periods=entry).max().shift(1)
    assert upper.to_numpy().tobytes() == theirs_up.to_numpy().tobytes()
    got = build_strategy("BREAKOUT", {"entry_window": entry, "exit_window": exit_}).generate_signals(data)
    assert got.equals(hysteresis(data.close > upper, data.close < lower))


@pytest.mark.parametrize("kind", KINDS)
def test_vol_target_volatility(kind):
    data, panels = filled(kind)
    p = {"target_vol": 0.25, "vol_window": 10, "max_weight": 0.8, "rebalance": "D"}
    vol = compute("VOLATILITY", panels, {"period": 10, "ddof": 1, "periods_per_year": data.periods_per_year})["value"]
    theirs = data.close.pct_change().rolling(10, min_periods=10).std(ddof=1) * np.sqrt(data.periods_per_year)
    real = ~stale(kind).to_numpy()
    assert_close(vol.to_numpy()[real], theirs.to_numpy()[real], rtol=1e-9, atol=1e-12, what="VOLATILITY vs VOL_TARGET")
    mine = (0.25 / vol.where(vol > 0)).clip(upper=0.8).fillna(0.0)
    got = build_strategy("VOL_TARGET", p).generate_signals(data)
    assert_close(got.to_numpy()[real], mine.to_numpy()[real], rtol=1e-9, atol=1e-12, what="VOL_TARGET signals")
    if not real.all():
        # recorded difference: on the stale tail VOL_TARGET sees noise vol ~1e-9 and goes to max_weight; the library's
        # volatility is exactly 0 there (no defined target weight)
        tail = vol.to_numpy()[~real][12:]
        assert (tail == 0.0).all() and (got.to_numpy()[~real][12:] == 0.8).all()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [1, 40, 252])
def test_roc_is_100_times_trailing_return(kind, n):
    data, panels = filled(kind)
    roc = compute("ROC", panels, {"period": n})["value"]
    theirs = 100.0 * trailing_return(data.close, n, 0)
    assert roc.to_numpy().tobytes() == theirs.to_numpy().tobytes()


@pytest.mark.parametrize("kind", KINDS)
def test_rsi_differs_from_wilder_rsi_early_and_converges(kind):
    """Intentional: the library follows Wilder's book (and the StockCharts table); helpers.wilder_rsi seeds with the first
    change. Same first index; difference largest at the start, below 1e-6 after ~20 periods. Flat windows: NaN vs 50."""
    data, panels = filled(kind)
    n = 14
    lib = compute("RSI", panels, {"period": n})["value"]
    theirs = wilder_rsi(data.close, n)
    for sym in data.symbols:
        a, b = lib[sym].to_numpy(), theirs[sym].to_numpy()
        first_a, first_b = np.flatnonzero(~np.isnan(a))[0], np.flatnonzero(~np.isnan(b))[0]
        assert first_a == first_b
        diff = np.abs(a - b)[first_a:]
        assert diff[0] > 1e-3 and diff[-40:].max() < 1e-6, sym
    flat = pd.DataFrame({"X": [5.0] * 20})
    assert wilder_rsi(flat, 3)["X"].iloc[-1] == 50.0
    assert np.isnan(compute("RSI", RawPanels.from_bars({"X": pd.DataFrame(
        {"open": 5.0, "high": 5.0, "low": 5.0, "close": [5.0] * 20, "volume": 1.0})}), {"period": 3})["value"]["X"]
        .iloc[-1])


def test_unfilled_data_differs_from_the_strategies_view_by_design():
    """Recorded: the strategies see forward-filled bars (a missing day repeats the previous close: a zero return, a
    constant window); the library sees the raw bars and restarts after a missing bar. On EQ_B (missing bars 60, 61, 200)
    the filled SMA has values where the library has none, and both agree once a clean window is back."""
    data = ow.market_data("business")
    raw = RawPanels.from_bars(data.bars, present=pd.DataFrame(True, index=data.index, columns=data.symbols))
    lib = compute("SMA", raw, {"period": 5})["value"]["EQ_B"]
    ffill = ow.market_data("business", fill=True).close["EQ_B"].rolling(5, min_periods=5).mean()
    assert lib.iloc[60:66].isna().all() and ffill.iloc[60:66].notna().all()
    assert_close(lib.iloc[66:200].to_numpy(), ffill.iloc[66:200].to_numpy(), rtol=1e-12, atol=1e-12, what="clean window")
