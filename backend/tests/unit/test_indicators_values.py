"""B4.1.1 indicator library: values.

* the one PUBLISHED table embedded here: the StockCharts ChartSchool RSI worked example (14-day RSI of QQQQ closes,
  2009-12-14 .. 2010-02-01, RSI printed with 2 decimals). No other published table is embedded: for every indicator the
  values are checked against the independent loop references of tests/indicator_reference.py (or a loop written here,
  said so) and against values derived by hand;
* every indicator against its loop reference on the OHLCV world and on hypothesis-generated series, with a declared
  tolerance (``TOL``: 0 means bit for bit);
* warm-up exactness: the first value is at row ``output_warmups[o]`` and no value is missing after it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lmf_quant.strategies.indicators.registry import INDICATORS, compute
from tests import indicator_reference as ref
from tests.comparison import assert_close
from tests.unit.test_indicators_core import (
    ALL_CASES,
    CASE_IDS,
    CASES,
    OUTPUT_CASES,
    OUTPUT_IDS,
    frame_panels,
    world_panels,
)

pytestmark = pytest.mark.strategy_research
N = None

# --- the published table ----------------------------------------------------------------------------------------------

# StockCharts ChartSchool, "Relative Strength Index (RSI)", worked example (spreadsheet "cs-rsi"), as reproduced in text by
# timestored.com ("RSI Relative Strength Index in Kdb"): QQQQ closes and the 14-day RSI, Wilder's method (first averages
# = simple means of the first 14 changes, then Wilder smoothing). RSI printed with 2 decimals.
STOCKCHARTS_RSI = [
    (44.34, N), (44.09, N), (44.15, N), (43.61, N), (44.33, N), (44.83, N), (45.10, N), (45.42, N), (45.84, N),
    (46.08, N), (45.89, N), (46.03, N), (45.61, N), (46.28, N), (46.28, 70.53), (46.00, 66.32), (46.03, 66.55),
    (46.41, 69.41), (46.22, 66.36), (45.64, 57.97), (46.21, 62.93), (46.25, 63.26), (45.71, 56.06), (46.45, 62.38),
    (45.78, 54.71), (45.35, 50.42), (44.03, 39.99), (44.18, 41.46), (44.22, 41.87), (44.57, 45.46), (43.42, 37.30),
    (42.66, 33.08), (43.13, 37.77),
]


# The 4-decimal closes of that worksheet as published in the open-source TA suite github.com/bukosabino/ta, file
# test/data/cs-rsi.csv (column Close; fetched and checked digit by digit for B4.1.1 after the audit, M3). Only the closes are
# taken from it (its RSI column is computed by another method). They round to the 2-decimal closes of the text reproduction
# above (checked below), which therefore lose only the rounding: with them the RSI lands up to 0.07 away.
STOCKCHARTS_RSI_CLOSES_4DP = [
    44.3389, 44.0902, 44.1497, 43.6124, 44.3278, 44.8264, 45.0955, 45.4245, 45.8433, 46.0826, 45.8931, 46.0328, 45.6140,
    46.2820, 46.2820, 46.0028, 46.0328, 46.4116, 46.2222, 45.6439, 46.2122, 46.2521, 45.7137, 46.4515, 45.7835, 45.3548,
    44.0288, 44.1783, 44.2181, 44.5672, 43.4205, 42.6628, 43.1314,
]


def _rsi14(close):
    return compute("RSI", frame_panels(close), {"period": 14})["value"]["X"].to_numpy()


def test_rsi_matches_the_stockcharts_published_table():
    published = [w for _, w in STOCKCHARTS_RSI]
    two_dp = [c for c, _ in STOCKCHARTS_RSI]
    assert all(round(c4, 2) == c2 for c4, c2 in zip(STOCKCHARTS_RSI_CLOSES_4DP, two_dp, strict=True))
    got = _rsi14(STOCKCHARTS_RSI_CLOSES_4DP)
    assert np.isnan(got[:14]).all() and not np.isnan(got[14:]).any()        # first value at index n = 14
    for t, want in enumerate(published):
        if want is not None:
            assert abs(got[t] - want) <= 0.005, (t, got[t], want)          # the table prints 2 decimals
    # with the 2-decimal closes of the text reproduction: same shape, within 0.08 everywhere
    coarse = _rsi14(two_dp)
    assert max(abs(coarse[t] - w) for t, w in enumerate(published) if w is not None) < 0.08
    # the first-change seed (helpers.wilder_rsi's convention) does NOT reproduce the table: the seed matters
    first = ref.rsi(STOCKCHARTS_RSI_CLOSES_4DP, 14, seed="first")
    assert abs(first[14] - 70.53) > 15


# --- values derived by hand (exact on dyadic inputs) ------------------------------------------------------------------


def one(code, params, close, **kw):
    out = compute(code, frame_panels(close, **kw), params)
    return {o: [None if np.isnan(v) else float(v) for v in f["X"]] for o, f in out.items()}


def test_hand_values_averages():
    assert one("SMA", {"period": 3}, [1, 2, 3, 4, 5])["value"] == [N, N, 2, 3, 4]
    # EMA(3): alpha 1/2, seed (2+4+6)/3 = 4, then 4 + (8-4)/2 = 6, 6 + (4-6)/2 = 5
    assert one("EMA", {"period": 3}, [2, 4, 6, 8, 4])["value"] == [N, N, 4, 6, 5]
    # WMA(3): (1x1 + 2x2 + 3x4)/6 = 17/6 is not dyadic; use 2, 2, 8: (2 + 4 + 24)/6 = 5
    assert one("WMA", {"period": 3}, [2, 2, 8])["value"] == [N, N, 5]


def test_hand_values_momentum():
    assert one("ROC", {"period": 2}, [100, 110, 125, 50])["value"] == [N, N, 25, 100 * (50 / 110 - 1)]
    # RSI(2): changes +2, -2, +4. seed t=2: gains (2+0)/2 = 1, losses (0+2)/2 = 1 -> 50;
    # t=3: gain (1x1 + 4)/2 = 5/2, loss (1x1 + 0)/2 = 1/2 -> RS 5 -> 100 - 100/6
    r = one("RSI", {"period": 2}, [10, 12, 10, 14])["value"]
    assert r[:2] == [N, N] and r[2] == 50 and r[3] == 100 - 100 / 6
    assert one("RSI", {"period": 2}, [10, 11, 12, 13])["value"][2:] == [100, 100]          # no loss: 100
    assert one("RSI", {"period": 2}, [10, 10, 10, 10])["value"] == [N, N, N, N]            # no move: undefined
    # MACD(1, 2, 1): EMA1 = close; EMA2 seed (2+4)/2 = 3, then 3 + (8-3) 2/3; line = close - EMA2; signal = line
    m = one("MACD", {"fast": 1, "slow": 2, "signal": 1}, [2, 4, 8])
    assert m["line"][:2] == [N, 1] and m["signal"][:2] == [N, 1] and m["hist"][:2] == [N, 0]
    # Stochastic(3, 2): HH 12, LL 8: 100 (11-8)/4 = 75, then HH 12, LL 8: 100 (9-8)/4 = 25; %D = 50
    s = one("STOCHASTIC", {"k_period": 3, "d_period": 2}, [9, 10, 11, 9], high=[10, 11, 12, 11], low=[8, 9, 9, 8])
    assert s["k"] == [N, N, 75, 25] and s["d"] == [N, N, N, 50]
    assert one("STOCHASTIC", {"k_period": 2, "d_period": 1}, [5, 5, 5])["k"] == [N, N, N]   # no range: undefined


def test_hand_values_volatility_and_channels():
    # Bollinger(2, k=1, ddof 0) of 1, 3: mid 2, std 1 -> 1..3; %B of 3 = 1; bandwidth 2/2 = 1
    b = one("BOLLINGER", {"period": 2, "num_std": 1.0}, [1, 3, 3])
    assert b["mid"] == [N, 2, 3] and b["upper"] == [N, 3, 3] and b["lower"] == [N, 1, 3]
    assert b["percent_b"] == [N, 1, N] and b["bandwidth"] == [N, 1, 0]     # equal closes: std 0, %B undefined
    # TR / ATR (Wilder, no first-bar substitute): bars (H, L, C) (10,8,9) (12,9,11) (11,10,10.5) (15,14,14.5)
    h, lo, c = [10, 12, 11, 15], [8, 9, 10, 14], [9, 11, 10.5, 14.5]
    assert one("TRUE_RANGE", {}, c, high=h, low=lo)["value"] == [N, 3, 1, 4.5]
    assert one("ATR", {"period": 2}, c, high=h, low=lo)["value"] == [N, N, 2, 3.25]
    # volatility of returns +1, -1/2 (100 -> 200 -> 100): sample std of (1, -0.5) = 1.5 / sqrt(2)
    v = one("VOLATILITY", {"period": 2}, [100, 200, 100])["value"]
    assert v[:2] == [N, N] and v[2] == math.sqrt(1.125)
    assert one("VOLATILITY", {"period": 2, "periods_per_year": 4.0}, [100, 200, 100])["value"][2] == 2 * math.sqrt(1.125)
    z = one("ZSCORE", {"period": 2, "ddof": 0}, [1, 3, 3])["value"]
    assert z == [N, 1, N]
    d = one("DONCHIAN", {"period": 2}, [0, 0, 0], high=[3, 5, 4], low=[1, 2, 3])
    assert d["upper"] == [N, 5, 5] and d["lower"] == [N, 1, 2] and d["mid"] == [N, 3, 3.5]
    assert one("ROLLING_MAX", {"period": 2}, [1, 3, 2])["value"] == [N, 3, 3]
    assert one("ROLLING_MIN", {"period": 2}, [1, 3, 2])["value"] == [N, 1, 2]


def test_hand_values_volume():
    assert one("OBV", {}, [10, 11, 11, 10.5, 12], volume=[100, 200, 300, 400, 500])["value"] == [0, 200, 200, -200, 300]
    assert one("VOLUME_SMA", {"period": 2}, [1, 1, 1], volume=[2, 4, 8])["value"] == [N, 3, 6]
    # RVOL(2): 8 / mean(2, 4) = 8/3; 0 / mean(4, 8) = 0
    assert one("RELATIVE_VOLUME", {"period": 2}, [1, 1, 1, 1], volume=[2, 4, 8, 0])["value"] == [N, N, 8 / 3, 0]
    assert one("RELATIVE_VOLUME", {"period": 2}, [1, 1, 1], volume=[0, 0, 5])["value"] == [N, N, N]    # average 0


# --- loop references --------------------------------------------------------------------------------------------------

# declared tolerance (rtol, atol) of the library against the loop reference; (0, 0) = bit for bit. The library sums
# sequentially, oldest bar first, like the references' explicit loops; but the references' WMA and standard deviation use
# Python's sum(), which since 3.12 is compensated (Neumaier) for floats, and np.log may differ from math.log by an ulp.
TOL = {code: (0.0, 0.0) for code in CASES}
for _code in ("WMA", "BOLLINGER", "ZSCORE", "VOLATILITY"):
    TOL[_code] = (1e-12, 1e-12)


def _rolling(x, n, fn):
    return [None if t + 1 < n or any(v is None for v in x[t + 1 - n:t + 1]) else fn(x[t + 1 - n:t + 1])
            for t in range(len(x))]


def reference(code: str, params: dict, cols: dict[str, list]) -> dict[str, list]:
    """The loop reference of every output, on one column without interior holes (lists of floats)."""
    p = INDICATORS[code].parse(params)
    c, h, lo, v = cols["close"], cols["high"], cols["low"], cols["volume"]
    if code == "SMA":
        return {"value": ref.sma(c, p.period)}
    if code == "EMA":
        return {"value": ref.ema(c, p.period, seed="sma")}
    if code == "WMA":
        return {"value": ref.wma(c, p.period)}
    if code == "ROC":
        return {"value": ref.roc(c, p.period)}
    if code == "RSI":
        return {"value": ref.rsi(c, p.period, seed="sma", both_zero=None)}
    if code == "MACD":
        line, sig, hist = ref.macd(c, p.fast, p.slow, p.signal, seed="sma")
        return {"line": line, "signal": sig, "hist": hist}
    if code == "STOCHASTIC":
        k, d = ref.stochastic(h, lo, c, p.k_period, p.d_period)
        return {"k": k, "d": d}
    if code == "BOLLINGER":
        low, mid, up = ref.bollinger(c, p.period, p.num_std, p.ddof)
        flat = _rolling(c, p.period, lambda w: max(w) == min(w))
        # a flat window: the library's std is exactly 0 (the reference's can be an ulp off): bands = mid there
        low = [m if f else x for x, m, f in zip(low, mid, flat, strict=True)]
        up = [m if f else x for x, m, f in zip(up, mid, flat, strict=True)]
        pb = [None if a is None or b - a <= 0 else (x - a) / (b - a) for x, a, b in zip(c, low, up, strict=True)]
        bw = [None if a is None or m <= 0 else (b - a) / m for a, b, m in zip(low, up, mid, strict=True)]
        return {"mid": mid, "upper": up, "lower": low, "percent_b": pb, "bandwidth": bw}
    if code == "TRUE_RANGE":
        return {"value": ref.true_range(h, lo, c, first="none")}
    if code == "ATR":
        return {"value": ref.atr(h, lo, c, p.period, first="none")}
    if code == "VOLATILITY":
        return {"value": ref.historical_volatility(c, p.period, p.periods_per_year or 1.0, log=p.returns == "log",
                                                   ddof=p.ddof)}
    if code == "ZSCORE":
        z = ref.zscore(c, p.period, p.ddof)
        flat = _rolling(c, p.period, lambda w: max(w) == min(w))
        return {"value": [None if f else x for x, f in zip(z, flat, strict=True)]}
    if code == "DONCHIAN":
        low, up = ref.donchian(h, lo, p.period)
        return {"upper": up, "lower": low,
                "mid": [None if a is None else (a + b) / 2 for a, b in zip(up, low, strict=True)]}
    if code == "ROLLING_MAX":
        return {"value": _rolling(c, p.period, max)}                       # loop written here
    if code == "ROLLING_MIN":
        return {"value": _rolling(c, p.period, min)}
    if code == "OBV":
        return {"value": ref.obv(c, v)}
    if code == "VOLUME_SMA":
        return {"value": ref.sma(v, p.period)}
    if code == "RELATIVE_VOLUME":                                         # loop written here
        n = p.period
        out = [None] * len(v)
        for t in range(n, len(v)):
            m = sum(v[t - n:t]) / n
            out[t] = None if m <= 0 else v[t] / m
        return {"value": out}
    raise AssertionError(code)


def _arr(x: list) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in x], dtype="float64")


def _check(code, params, panels, sym, what, tol=None):
    out = compute(code, panels, params)
    cols = {f: [float(v) for v in panels.field(f)[sym]] for f in ("open", "high", "low", "close", "volume")}
    want = reference(code, params, cols)
    rtol, atol = tol or TOL[code]
    for o, frame in out.items():
        assert_close(frame[sym].to_numpy(), _arr(want[o]), rtol=rtol, atol=atol, what=f"{what} {code}.{o} {params}")


@pytest.mark.parametrize("code, params", ALL_CASES, ids=CASE_IDS)
@pytest.mark.parametrize("kind, sym", [("business", "EQ_A"), ("business", "EQ_C"), ("crypto", "CRY")])
def test_library_equals_the_loop_reference_on_the_world(code, params, kind, sym):
    _check(code, params, world_panels(kind), sym, f"{kind}/{sym}")


@pytest.mark.parametrize("code, params", ALL_CASES, ids=CASE_IDS)
def test_library_equals_the_loop_reference_on_the_raw_unadjusted_series(code, params):
    """EQ_A as traded: a split halves the prices and doubles the volume, a dividend gaps them down."""
    _check(code, params, world_panels("business", adjusted=False), "EQ_A", "raw")


bar = st.tuples(st.floats(min_value=1.0, max_value=1000.0), st.floats(min_value=0.0, max_value=0.05),
                st.floats(min_value=0.0, max_value=0.05), st.integers(min_value=0, max_value=10_000))


@settings(derandomize=True, max_examples=40, deadline=None)
@given(st.lists(bar, min_size=1, max_size=45), st.sampled_from(ALL_CASES), st.booleans())
def test_library_equals_the_loop_reference_on_generated_series(bars, case, repeat):
    """Random closes, ranges and volumes; ``repeat`` repeats closes (flat windows, zero changes, equal prices).
    Declared tolerance 1e-12 for every indicator here: on a window of equal values the library returns exactly the
    common value (mean, WMA, EMA seed) where the reference's sequential mean can be an ulp off."""
    code, params = case
    close = [round(b[0]) if repeat else b[0] for b in bars]
    high = [c * (1 + b[1]) for c, b in zip(close, bars, strict=True)]
    low = [c * (1 - b[2]) for c, b in zip(close, bars, strict=True)]
    volume = [float(b[3]) for b in bars]
    _check(code, params, frame_panels(close, high=high, low=low, volume=volume), "X", "generated", tol=(1e-12, 1e-12))


# --- warm-up ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("code, params, output", OUTPUT_CASES, ids=OUTPUT_IDS)
@pytest.mark.parametrize("kind, sym", [("business", "EQ_A"), ("crypto", "CRY")])
def test_warmup_is_exact(code, params, output, kind, sym):
    """On clean series: NaN on exactly the first ``output_warmups[o]`` rows, a value on every row after."""
    w = INDICATORS[code].output_warmups(params)[output]
    got = compute(code, world_panels(kind), params)[output][sym].to_numpy()
    assert np.isnan(got[:w]).all(), f"{code}.{output}: a value before the declared warm-up {w}"
    assert not np.isnan(got[w:]).any(), f"{code}.{output}: missing after the warm-up {w} (first at {np.flatnonzero(np.isnan(got[w:]))[:3] + w})"


def test_warmup_formulas_by_hand():
    assert INDICATORS["MACD"].output_warmups({}) == {"line": 25, "signal": 33, "hist": 33}
    assert INDICATORS["MACD"].warmup({}) == 33
    assert INDICATORS["STOCHASTIC"].output_warmups({}) == {"k": 13, "d": 15}
    assert INDICATORS["RSI"].warmup({}) == 14 and INDICATORS["ATR"].warmup({}) == 14
    assert INDICATORS["TRUE_RANGE"].warmup({}) == 1 and INDICATORS["OBV"].warmup({}) == 0
    assert INDICATORS["ROC"].warmup({"period": 9}) == 9 and INDICATORS["SMA"].warmup({"period": 9}) == 8
    assert INDICATORS["VOLATILITY"].warmup({"period": 9}) == 9 and INDICATORS["RELATIVE_VOLUME"].warmup({}) == 20
