"""B4.1.0a: the OHLCV world (tests/ohlcv_world.py) - its invariants, and the 9 strategies' look-ahead truncation test on
full OHLCV (the world of test_strategies.py has high == low == close, so BREAKOUT's channels were never built from real
highs and lows).

Truncation: for every bar t, ``generate_signals(data.truncate(t))`` at t must equal the full-sample signal at t, BIT FOR
BIT (tests/comparison.assert_identical_bits; the older test compares 4 bars with pandas' approximate equality). Worlds:
business days with a split, a dividend, gaps, NaN bars and a zero-volume bar; 24/7 crypto; and a mixed calendar (raw with
NaN on weekends and on the closure, and forward-filled as the runner hands it over).

Adjustment: the past of a back-adjusted series depends on later events by a constant factor; a strategy whose rules are
scale-invariant gives the same signals before the event (``assert_close``, tolerance stated: the scaled numbers differ in
the last bits).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lmf_quant.strategies.base import MarketData
from lmf_quant.strategies.registry import get_strategy_class
from tests import ohlcv_world as ow
from tests.comparison import assert_close, assert_identical_bits
from tests.strategy_pins import ACTIVE_PARAMS, CODES, frame_bits_hash

pytestmark = pytest.mark.strategy_research


# --- invariants of the world ----------------------------------------------------------------------------------


def test_the_world_is_deterministic_and_seed_free():
    a, b = ow.world(), ow.world()
    for k in a:
        assert_identical_bits(a[k], b[k], what=k)
    # closed form: the draws are exact integer arithmetic
    assert ow.draws(3, 2, 3, 5).tolist() == [5 / ow.M, 10 / ow.M, 19 / ow.M]


@pytest.mark.parametrize("sym", ["EQ_A", "EQ_B", "EQ_C", "CRY"])
def test_every_bar_is_a_consistent_ohlc_bar(sym):
    f = ow.world()[sym].dropna(subset=["close"])
    o, h, lo, c, v = (f[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
    assert (lo <= np.minimum(o, c)).all() and (np.maximum(o, c) <= h).all() and (lo > 0).all()
    assert (v >= 0).all() and len(np.unique(v)) > 0.9 * len(v)
    normal = v > 0                                   # every traded bar: four distinct prices, a real range
    assert (lo[normal] < np.minimum(o, c)[normal]).all() and (np.maximum(o, c)[normal] < h[normal]).all()
    assert (o[normal] != c[normal]).all()
    assert f.index.is_monotonic_increasing and f.index.is_unique and str(f.index.tz) == "UTC"


def test_gaps_split_dividend_closure_nan_and_zero_volume_are_where_they_should_be():
    w = ow.world()
    a = w["EQ_A"]
    prev_close = a["close"].shift(1)
    gaps = (a["open"] / prev_close - 1.0).abs()
    events = [ow.DIVIDEND_BAR, ow.SPLIT_BAR]          # raw prices jump there by construction (as traded)
    assert (gaps.iloc[list(ow.GAP_BARS)] > 0.04).all()
    assert (gaps.drop(a.index[list(ow.GAP_BARS) + events]).iloc[1:] < 0.04).all()
    assert a["split_ratio"].iloc[ow.SPLIT_BAR] == 2.0 and (a["split_ratio"].drop(a.index[ow.SPLIT_BAR]) == 1.0).all()
    assert 0.4 < a["close"].iloc[ow.SPLIT_BAR] / a["close"].iloc[ow.SPLIT_BAR - 1] < 0.6           # raw price halves
    assert a["volume"].iloc[ow.SPLIT_BAR:].mean() > 1.5 * a["volume"].iloc[:ow.SPLIT_BAR].mean()   # volume doubles
    div = a["dividends"]
    assert div.iloc[ow.DIVIDEND_BAR] > 0 and (div.drop(a.index[ow.DIVIDEND_BAR]) == 0).all()
    assert div.iloc[ow.DIVIDEND_BAR] / a["close"].iloc[ow.DIVIDEND_BAR - 1] == pytest.approx(ow.DIVIDEND_FRACTION)
    # the closure: a non-trading gap of more than a week in the business-day calendar, none in the crypto one
    steps = a.index.to_series().diff().dt.days
    assert steps.max() >= 10 and (a.index.dayofweek < 5).all()
    assert (w["CRY"].index.to_series().diff().dt.days.iloc[1:] == 1).all() and (w["CRY"].index.dayofweek >= 5).any()
    assert w["EQ_B"]["close"].isna().to_numpy().nonzero()[0].tolist() == list(ow.NAN_BARS)
    for sym in ("EQ_A", "EQ_C", "CRY"):
        assert w[sym].notna().all().all()
    z = w["EQ_C"].iloc[ow.ZERO_VOLUME_BAR]
    assert z["volume"] == 0 and z["open"] == z["high"] == z["low"] == z["close"] == w["EQ_C"]["close"].iloc[ow.ZERO_VOLUME_BAR - 1]
    assert (w["EQ_C"]["volume"].drop(w["EQ_C"].index[ow.ZERO_VOLUME_BAR]) > 0).all()


def test_back_adjustment_gives_a_constant_multiple_of_the_economic_path():
    eco = ow.economic_path(ow.N_BUSINESS, 1)
    adj = ow.adjust(ow.raw_with_events(eco, ow.business_index()))
    for k in ("open", "high", "low", "close"):
        ratio = adj[k].to_numpy() / eco[k].to_numpy()
        assert_close(ratio, np.full(len(ratio), (1 - ow.DIVIDEND_FRACTION) / 2.0), rtol=1e-12, atol=0.0, what=k)


# --- look-ahead: truncation at every bar, bit for bit, on full OHLCV ---------------------------------------------


WORLDS = {
    "business": lambda: ow.market_data("business"),
    "business_raw_prices": lambda: ow.market_data("business", adjusted=False),
    "crypto": lambda: ow.market_data("crypto"),
    "mixed_raw_nan": lambda: ow.market_data("mixed"),
    "mixed_ffill": lambda: ow.market_data("mixed", fill=True),
}


def _signals(code: str, params: dict, data: MarketData) -> pd.DataFrame:
    cls = get_strategy_class(code)
    if cls.uses_fundamentals and data.fundamentals is None:
        data = ow.with_fundamentals(data)
    return cls(params).generate_signals(data)


@pytest.mark.parametrize("world", sorted(WORLDS))
@pytest.mark.parametrize("which", ["default", "active"])
@pytest.mark.parametrize("code", CODES)
def test_no_lookahead_at_any_bar_on_full_ohlcv(code, which, world):
    data = WORLDS[world]()
    if get_strategy_class(code).uses_fundamentals:
        data = ow.with_fundamentals(data)
    params = {} if which == "default" else ACTIVE_PARAMS[code]
    full = _signals(code, params, data)
    step = 3 if get_strategy_class(code).uses_fundamentals else 1          # the fundamental view is slower; every 3rd bar
    for t in data.index[::step]:
        part = _signals(code, params, data.truncate(t))
        assert_identical_bits(part.loc[t], full.loc[t], what=f"{code} {which} {world} at {t.date()}")


@pytest.mark.parametrize("code", CODES)
def test_active_parameters_really_trade_on_the_ohlcv_world(code):
    """The truncation test is not vacuous: with the active parameters every strategy changes position on this world."""
    sig = _signals(code, ACTIVE_PARAMS[code], ow.market_data("business"))
    assert int((sig.diff().abs() > 0).sum().sum()) >= (1 if code in ("BUY_AND_HOLD", "FUNDAMENTAL_FILTER") else 4)


def test_breakout_reads_real_highs_and_lows():
    """On the OHLCV world the channels come from high/low, not close: replacing high and low by close changes the
    signals (the old world could not tell the two apart), and every entry happens on a close above the previous bars'
    highest HIGH."""
    data = ow.market_data("business")
    p = ACTIVE_PARAMS["BREAKOUT"]
    real = _signals("BREAKOUT", p, data)
    flat = MarketData({s: b.assign(high=b["close"], low=b["close"]) for s, b in data.bars.items()})
    assert frame_bits_hash(real) != frame_bits_hash(_signals("BREAKOUT", p, flat))
    hh = data.field("high").rolling(p["entry_window"]).max().shift(1)
    entries = (real.diff() > 0) & (real == 1.0)
    assert entries.to_numpy().sum() > 0
    assert (data.close[entries] > hh[entries]).sum().sum() == entries.to_numpy().sum()


# --- adjustment: the past depends on later events by a constant factor --------------------------------------------


SCALE_INVARIANT = CODES     # none of the 9 compares a price to an absolute level, none reads volume


@pytest.mark.parametrize("event", ["dividend", "split"])
@pytest.mark.parametrize("code", SCALE_INVARIANT)
def test_signals_before_a_future_event_do_not_depend_on_it(code, event):
    """adjust(raw[:t]) vs adjust(raw)[:t] with the dividend (or the split) after t: past levels differ by a constant;
    the signals up to t must agree (rtol 1e-9: the scaled values differ in the last bits; 0/1 signals must be equal)."""
    raw = ow.world()["EQ_A"]
    t = raw.index[(ow.DIVIDEND_BAR if event == "dividend" else ow.SPLIT_BAR) - 1]
    params = ACTIVE_PARAMS[code]
    full = _signals(code, params, MarketData({"EQ_A": ow.adjust(raw)})).loc[:t]
    known = _signals(code, params, MarketData({"EQ_A": ow.adjust(raw.loc[:t])}))
    factor = ow.adjust(raw)["close"].iloc[0] / ow.adjust(raw.loc[:t])["close"].iloc[0]
    assert abs(factor - 1.0) > 0.03                         # the two pasts really differ in level
    assert_close(known, full, rtol=1e-9, atol=1e-12, what=f"{code} before the {event}")
