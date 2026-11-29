"""B4.1.0a: the independent indicator references (tests/indicator_reference.py) against hand-computed values, and the
existing helpers and inline indicators of the strategies against the references.

Known values are derived by hand in the comments (exact rationals: the references are generic over ``Fraction``). The
cross-checks state their tolerance; a convention that differs from a published one is recorded here, not changed:

* ``helpers.wilder_rsi`` seeds Wilder's average with the FIRST change (pandas ewm, adjust=False), not with the simple mean
  of the first n changes as Wilder's book does. Both give the first value at index n; they differ early and converge
  geometrically (factor (1 - 1/n) per bar). Both-zero averages -> 50 (Wilder does not define it).
* SMA_CROSSOVER / MEAN_REVERSION / BREAKOUT / VOL_TARGET / MOMENTUM / DUAL_MOMENTUM / RSI compute their indicators inline;
  each is re-derived here from the references and the strategy's stated rule, and must give the same signals.
* MEAN_REVERSION and VOL_TARGET use the SAMPLE standard deviation (ddof 1); Bollinger's own definition is the population
  one (ddof 0) - a library Bollinger must say which it uses.
* BREAKOUT's channels exclude the current bar (Donchian breakout form); a library Donchian must state ``include_current``.
"""

from __future__ import annotations

import math
from fractions import Fraction as F

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lmf_quant.strategies.helpers import hysteresis as helper_hysteresis
from lmf_quant.strategies.helpers import trailing_return as helper_trailing_return
from lmf_quant.strategies.helpers import wilder_rsi
from lmf_quant.strategies.registry import build_strategy
from tests import indicator_reference as ref
from tests import ohlcv_world as ow
from tests.comparison import assert_close

pytestmark = pytest.mark.strategy_research
N = None


def fr(*xs):
    return [F(x) for x in xs]


# --- hand-computed known values (exact) ------------------------------------------------------------------------------


def test_sma_wma():
    assert ref.sma(fr(1, 2, 3, 4, 5), 3) == [N, N, 2, 3, 4]
    # WMA(3) of 1,2,3 = (1x1 + 2x2 + 3x3) / 6 = 14/6; of 2,3,4 = (2 + 6 + 12) / 6 = 20/6
    assert ref.wma(fr(1, 2, 3, 4), 3) == [N, N, F(7, 3), F(10, 3)]
    assert ref.sma([1.0, None, 3.0, 4.0, 5.0], 2) == [N, N, N, 3.5, 4.5]          # a hole voids its windows


def test_ema_both_seeds():
    # n = 3 -> alpha = 1/2. SMA seed: EMA_2 = (2+4+6)/3 = 4, EMA_3 = 4 + (8-4)/2 = 6.
    assert ref.ema(fr(2, 4, 6, 8), 3, seed="sma") == [N, N, 4, 6]
    # first seed: 2, 2 + (4-2)/2 = 3, 3 + (6-3)/2 = 9/2, 9/2 + (8-9/2)/2 = 25/4
    assert ref.ema(fr(2, 4, 6, 8), 3, seed="first") == [2, 3, F(9, 2), F(25, 4)]


def test_ema_of_a_ramp_lags_by_n_minus_one_over_two_and_macd_is_exact():
    """On x_t = t an SMA-seeded EMA_n equals t - (n-1)/2 exactly from its seed on (the recursion's fixed point), so
    MACD(12, 26) = (26 - 12)/2 = 7 from bar 25 and its signal line is 7 from bar 33 (histogram 0)."""
    x = [F(t) for t in range(60)]
    e = ref.ema(x, 12, seed="sma")
    assert all(e[t] == t - F(11, 2) for t in range(11, 60))
    line, sig, hist = ref.macd(x)
    assert line[:25] == [N] * 25 and all(v == 7 for v in line[25:])
    assert sig[:33] == [N] * 33 and all(v == 7 for v in sig[33:]) and all(v == 0 for v in hist[33:])


RSI_TABLE = [
    # close, RSI(3) Wilder SMA seed, RSI(3) first-change seed (helpers.wilder_rsi)
    # changes: +2, -1, +3, -1
    # SMA seed  t=3: avg gain (2+0+3)/3 = 5/3, avg loss (0+1+0)/3 = 1/3, RS 5 -> 100 - 100/6 = 250/3
    #           t=4: gain (5/3 x 2 + 0)/3 = 10/9, loss (1/3 x 2 + 1)/3 = 5/9, RS 2 -> 200/3
    # first     t=3: gains 2 -> 4/3 -> 17/9, losses 0 -> 1/3 -> 2/9, RS 17/2 -> 100 - 200/19 = 1700/19
    #           t=4: gain 34/27, loss 13/27, RS 34/13 -> 100 - 1300/47 = 3400/47
    (10, N, N), (12, N, N), (11, N, N), (14, F(250, 3), F(1700, 19)), (13, F(200, 3), F(3400, 47)),
]


def test_rsi_table_both_seeds():
    close = [F(r[0]) for r in RSI_TABLE]
    assert ref.rsi(close, 3, seed="sma") == [r[1] for r in RSI_TABLE]
    assert ref.rsi(close, 3, seed="first") == [r[2] for r in RSI_TABLE]
    # n = 2: the two seeds coincide (the first EWM step averages the first two changes equally)
    assert ref.rsi(fr(10, 11, 10, 12), 2, seed="sma") == ref.rsi(fr(10, 11, 10, 12), 2, seed="first") == [
        N, N, 50, F(250, 3)]


def test_rsi_extremes():
    assert ref.rsi(fr(*range(1, 20)), 5)[-1] == 100
    assert ref.rsi(fr(*([7] * 10)), 5)[-1] == 50 and ref.rsi(fr(*([7] * 10)), 5, both_zero=None)[-1] is None
    assert ref.rsi(fr(*range(20, 1, -1)), 5)[-1] == 0


BARS = [(10, 8, 9), (12, 9, 11), (11, 10, F(21, 2)), (15, 14, F(29, 2))]     # (high, low, close); a gap up at the end


def test_true_range_and_atr():
    h, lo, c = (list(map(F, col)) for col in zip(*BARS, strict=True))
    # TR: 2; max(3, |12-9|, |9-9|) = 3; max(1, |11-11|, |10-11|) = 1; max(1, |15-10.5|, |14-10.5|) = 4.5
    assert ref.true_range(h, lo, c) == [2, 3, 1, F(9, 2)]
    # ATR(2): (2+3)/2 = 5/2; (5/2 + 1)/2 = 7/4; (7/4 + 9/2)/2 = 25/8
    assert ref.atr(h, lo, c, 2) == [N, F(5, 2), F(7, 4), F(25, 8)]
    # Wilder's tables start at the second bar: (3+1)/2 = 2, (2 + 9/2)/2 = 13/4
    assert ref.atr(h, lo, c, 2, first="none") == [N, N, 2, F(13, 4)]


def test_bollinger_population_and_sample():
    lo, mid, up = ref.bollinger([1.0, 2.0, 3.0], 3, 2)
    assert mid[2] == 2.0 and up[2] == pytest.approx(2 + 2 * math.sqrt(2 / 3), abs=1e-15)
    assert ref.bollinger([1.0, 2.0, 3.0], 3, 2, ddof=1) == ([N, N, 0.0], [N, N, 2.0], [N, N, 4.0])


def test_keltner_both_variants():
    # 1960: TP 10 and 11 -> middle 10.5; SMA(2) of the ranges 2 and 4 = 3
    assert ref.keltner(fr(11, 13), fr(9, 9), fr(10, 11), 2, variant="keltner_1960") == ([N, F(15, 2)], [N, F(21, 2)],
                                                                                         [N, F(27, 2)])
    # EMA/ATR: constant close 10, high 11, low 9: EMA 10 from bar 2, ATR(2) = 2 -> 10 +/- 2 x 2
    lo, mid, up = ref.keltner(fr(*[11] * 4), fr(*[9] * 4), fr(*[10] * 4), 3, 2, 2)
    assert (lo, mid, up) == ([N, N, 6, 6], [N, N, 10, 10], [N, N, 14, 14])


def test_stochastic_and_williams():
    h, lo, c = fr(10, 11, 12, 11), fr(8, 9, 9, 8), fr(9, 10, 11, 9)
    k, d = ref.stochastic(h, lo, c, 3, 2)
    assert k == [N, N, 75, 25] and d == [N, N, N, 50]          # 100 (11-8)/(12-8); 100 (9-8)/(12-8); mean
    assert ref.williams_r(h, lo, c, 3) == [N, N, -25, -75]    # -100 (12-11)/4; -100 (12-9)/4
    assert ref.stochastic(fr(5, 5, 5), fr(5, 5, 5), fr(5, 5, 5), 3)[0] == [N, N, N]     # no range: undefined


def test_cci_uses_the_mean_deviation():
    # TP = 1, 2, 6: SMA 3, MD (2 + 1 + 3)/3 = 2, CCI = (6 - 3) / (0.015 x 2) = 100
    tp = fr(1, 2, 6)
    assert ref.cci(tp, tp, tp, 3, constant=F(3, 200)) == [N, N, 100]
    assert ref.cci([1.0, 2.0, 6.0], [1.0, 2.0, 6.0], [1.0, 2.0, 6.0], 3)[2] == pytest.approx(100.0, rel=1e-14)


def test_roc_momentum_trailing_return():
    c = fr(100, 110, 121)
    assert ref.roc(c, 2) == [N, N, 21] and ref.momentum(c, 2) == [N, N, 21]
    assert ref.trailing_return(fr(10, 10, 10, 12, 12, 9), 3, skip=1) == [N, N, N, 0, F(1, 5), F(1, 5)]


def test_obv_and_mfi():
    assert ref.obv(fr(10, 11, 11, F(21, 2), 12), fr(100, 200, 300, 400, 500)) == [0, 200, 200, -200, 300]
    # TP 10, 11, 10.5, 12 with volume 1..4: flows +22, -31.5, +48
    # t=2: 100 - 100/(1 + 22/31.5) = 4400/107 ; t=3: 100 - 100/(1 + 48/31.5) = 3200/53
    tp, v = fr(10, 11, F(21, 2), 12), fr(1, 2, 3, 4)
    assert ref.mfi(tp, tp, tp, v, 2) == [N, N, F(4400, 107), F(3200, 53)]


def test_donchian_with_and_without_the_current_bar():
    x = fr(1, 3, 2, 5, 4)
    assert ref.donchian(x, x, 3)[1] == [N, N, 3, 5, 5]
    assert ref.donchian(x, x, 3, include_current=False) == ([N, N, N, 1, 2], [N, N, N, 3, 5])


def test_zscore_and_historical_volatility():
    z = ref.zscore([1.0, 2.0, 3.0, 10.0], 3)
    assert z[:2] == [N, N] and z[2] == 1.0 and z[3] == pytest.approx(5 / math.sqrt(19), rel=1e-15)
    assert ref.zscore([2.0, 2.0, 2.0], 3) == [N, N, N]                       # zero dispersion: undefined
    # returns +0.1, -0.1, 0: sample std of (0.1, -0.1) = sqrt(0.02), of (-0.1, 0) = sqrt(0.005); x sqrt(4)
    hv = ref.historical_volatility([100.0, 110.0, 99.0, 99.0], 2, periods_per_year=4)
    assert hv[:2] == [N, N] and hv[2] == pytest.approx(2 * math.sqrt(0.02), rel=1e-12)
    assert hv[3] == pytest.approx(2 * math.sqrt(0.005), rel=1e-12)


ADX_BARS = [(10, 8, 9), (11, 9, 10), (12, 10, 11), (11, 9, 10), (13, 10, 12)]


def test_adx_table():
    """n = 2. +DM: 1, 1, 0, 2; -DM: 0, 0, 1, 0; TR: 2, 2, 2, 3.
    t=2: sums TR 4, +DM 2, -DM 0 -> +DI 50, -DI 0, DX 100.
    t=3: TR 4 - 2 + 2 = 4, +DM 2 - 1 + 0 = 1, -DM 0 + 1 = 1 -> 25, 25, DX 0; ADX = (100 + 0)/2 = 50.
    t=4: TR 4 - 2 + 3 = 5, +DM 1 - 1/2 + 2 = 5/2, -DM 1 - 1/2 = 1/2 -> 50, 10, DX 200/3; ADX = (50 + 200/3)/2 = 175/3."""
    h, lo, c = (list(map(F, col)) for col in zip(*ADX_BARS, strict=True))
    pdi, mdi, a = ref.adx(h, lo, c, 2)
    assert pdi == [N, N, 50, 25, 50] and mdi == [N, N, 0, 25, 10] and a == [N, N, N, 50, F(175, 3)]


def test_hysteresis_reference_enter_wins_ties():
    enter = [False, True, False, False, False, True, True]
    exit_ = [False, False, False, True, False, False, True]
    assert ref.hysteresis(enter, exit_) == [0, 1, 1, 0, 0, 1, 1]
    got = helper_hysteresis(pd.DataFrame({"x": enter}), pd.DataFrame({"x": exit_}))["x"].tolist()
    assert got == ref.hysteresis(enter, exit_)


# --- the existing helpers against the references ---------------------------------------------------------------------


def _col(df: pd.DataFrame, sym: str) -> list:
    return [None if pd.isna(v) else float(v) for v in df[sym]]


def _as_array(x: list) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in x], dtype="float64")


@pytest.mark.parametrize("sym", ["EQ_A", "EQ_C", "CRY"])
@pytest.mark.parametrize("n", [2, 5, 14])
def test_wilder_rsi_equals_the_first_change_seed_reference(sym, n):
    data = ow.market_data("crypto" if sym == "CRY" else "business")
    got = wilder_rsi(data.close, n)[sym].to_numpy()
    want = _as_array(ref.rsi(_col(data.close, sym), n, seed="first"))
    assert_close(got, want, rtol=1e-12, atol=1e-10, what=f"wilder_rsi({n}) {sym}")


def test_wilder_rsi_differs_from_wilders_book_seed_early_and_converges():
    """Recorded convention difference: same first index, different early values, geometric convergence."""
    close = ow.market_data("business").close["EQ_A"]
    n = 14
    book = _as_array(ref.rsi([float(v) for v in close], n, seed="sma"))
    got = wilder_rsi(close.to_frame(), n)["EQ_A"].to_numpy()
    assert np.isnan(got[:n]).all() and np.isnan(book[:n]).all() and not np.isnan(got[n]) and not np.isnan(book[n])
    diff = np.abs(got - book)
    assert diff[n] > 1.0                                         # the seeds really differ
    assert diff[n:].max() == diff[n:n + 5].max()                 # largest at the start ...
    assert diff[-50:].max() < 1e-6                               # ... and gone after ~19 periods


def test_wilder_rsi_on_a_hole_differs_from_the_reference_convention():
    """Recorded: pandas ewm skips a NaN change and keeps smoothing (ignore_na=False: the hole still ages the weights),
    the reference refuses to continue through a hole. RSI on series with missing bars is a B4.1.1 decision."""
    close = ow.market_data("business").close["EQ_B"]
    got = wilder_rsi(close.to_frame(), 5)["EQ_B"]
    hole = list(ow.NAN_BARS[:2]) + [ow.NAN_BARS[1] + 1]          # bars 60, 61 missing; the change at 62 is undefined too
    assert got.iloc[hole].notna().all()                          # pandas carries the last average through the hole
    assert got.iloc[ow.NAN_BARS[1] + 2:].notna().all()
    with pytest.raises(ValueError, match="holes"):
        ref.rsi([float(v) if pd.notna(v) else None for v in close], 5)


@pytest.mark.parametrize("lookback, skip", [(5, 0), (40, 5), (252, 21)])
def test_trailing_return_equals_the_reference_and_roc(lookback, skip):
    close = ow.market_data("crypto").close
    got = helper_trailing_return(close, lookback, skip)["CRY"].to_numpy()
    want = _as_array(ref.trailing_return([float(v) for v in close["CRY"]], lookback, skip))
    assert_close(got, want, rtol=1e-13, atol=1e-15, what="trailing_return")
    if skip == 0:
        assert_close(got * 100, _as_array(ref.roc([float(v) for v in close["CRY"]], lookback)), rtol=1e-12, atol=1e-12)


@settings(derandomize=True, max_examples=60, deadline=None)
@given(st.lists(st.floats(min_value=1.0, max_value=1000.0, allow_nan=False), min_size=3, max_size=60),
       st.integers(min_value=2, max_value=20))
def test_wilder_rsi_property_against_the_reference(prices, n):
    got = wilder_rsi(pd.DataFrame({"x": prices}), n)["x"].to_numpy()
    want = _as_array(ref.rsi(prices, n, seed="first"))
    assert_close(got, want, rtol=1e-9, atol=1e-8, what=f"n={n}")


@settings(derandomize=True, max_examples=60, deadline=None)
@given(st.lists(st.floats(min_value=-1e6, max_value=1e6, allow_nan=False), min_size=1, max_size=60),
       st.integers(min_value=1, max_value=15))
def test_pandas_rolling_mean_against_the_reference_sma(x, n):
    got = pd.Series(x).rolling(n, min_periods=n).mean().to_numpy()
    assert_close(got, _as_array(ref.sma(x, n)), rtol=1e-9, atol=1e-6, what=f"n={n}")


# --- the strategies' inline indicators, re-derived from the references ------------------------------------------------


def _strategy_vs_reference(code: str, params: dict, rule, kind: str = "business") -> None:
    data = ow.market_data(kind)
    got = build_strategy(code, params).generate_signals(data)
    for sym in data.symbols:
        want = _as_array(rule(data, sym))
        assert_close(got[sym].to_numpy(), want, rtol=1e-12, atol=1e-12, what=f"{code} {sym}")


def _gt(a, b):
    return a is not None and b is not None and a > b


def _lt(a, b):
    return a is not None and b is not None and a < b


@pytest.mark.parametrize("fast, slow, short", [(5, 20, True), (20, 50, False)])
def test_sma_crossover_inline_sma(fast, slow, short):
    def rule(data, sym):
        c = _col(data.close, sym)
        f, s = ref.sma(c, fast), ref.sma(c, slow)
        return [0.0 if b is None else 1.0 if _gt(a, b) else (-1.0 if short else 0.0) if _lt(a, b) else 0.0
                for a, b in zip(f, s, strict=True)]

    _strategy_vs_reference("SMA_CROSSOVER", {"fast_period": fast, "slow_period": slow, "allow_short": short}, rule)


@pytest.mark.parametrize("window, entry, exit_", [(10, 1.2, 0.2), (20, 2.0, 0.0)])
def test_mean_reversion_inline_zscore(window, entry, exit_):
    def rule(data, sym):
        z = ref.zscore(_col(data.close, sym), window, ddof=1)
        long = ref.hysteresis([_lt(v, -entry) for v in z], [_gt(v, -exit_) for v in z])
        short = ref.hysteresis([_gt(v, entry) for v in z], [_lt(v, exit_) for v in z], level=-1.0)
        return [a + b for a, b in zip(long, short, strict=True)]

    _strategy_vs_reference("MEAN_REVERSION", {"window": window, "entry_z": entry, "exit_z": exit_, "allow_short": True},
                           rule)


@pytest.mark.parametrize("entry, exit_", [(10, 5), (55, 20)])
def test_breakout_inline_donchian(entry, exit_):
    def rule(data, sym):
        c = _col(data.close, sym)
        _, up = ref.donchian(_col(data.field("high"), sym), _col(data.field("low"), sym), entry, include_current=False)
        lo, _ = ref.donchian(_col(data.field("high"), sym), _col(data.field("low"), sym), exit_, include_current=False)
        return ref.hysteresis([_gt(a, b) for a, b in zip(c, up, strict=True)],
                              [_lt(a, b) for a, b in zip(c, lo, strict=True)])

    _strategy_vs_reference("BREAKOUT", {"entry_window": entry, "exit_window": exit_}, rule)


@pytest.mark.parametrize("kind", ["business", "crypto"])
def test_vol_target_inline_volatility(kind):
    """Daily rebalance, so the scale is the indicator itself. EQ_B (NaN bars) is checked separately: pandas pct_change
    across a hole is a convention of its own (below)."""
    p = {"target_vol": 0.25, "vol_window": 10, "max_weight": 0.8, "rebalance": "D"}
    data = ow.market_data(kind)
    got = build_strategy("VOL_TARGET", p).generate_signals(data)
    for sym in [s for s in data.symbols if s != "EQ_B"]:
        vol = ref.historical_volatility(_col(data.close, sym), 10, data.periods_per_year)
        want = [0.0 if v is None or v <= 0 else min(p["target_vol"] / v, p["max_weight"]) for v in vol]
        assert_close(got[sym].to_numpy(), _as_array(want), rtol=1e-10, atol=1e-12, what=f"VOL_TARGET {sym}")


def test_vol_target_across_missing_bars_is_flat_until_the_window_is_clean_again():
    """Recorded: a missing bar voids every return window that touches it (the reference's convention); the strategy is
    compared with it where the reference is defined, and must be flat (0) where it is not."""
    p = {"target_vol": 0.25, "vol_window": 10, "max_weight": 0.8, "rebalance": "D"}
    data = ow.market_data("business")
    got = build_strategy("VOL_TARGET", p).generate_signals(data)["EQ_B"].to_numpy()
    vol = ref.historical_volatility(_col(data.close, "EQ_B"), 10, data.periods_per_year)
    defined = np.array([v is not None for v in vol])
    want = _as_array([min(p["target_vol"] / v, p["max_weight"]) if v else 0.0 for v in vol])
    assert_close(got[defined], want[defined], rtol=1e-10, atol=1e-12, what="VOL_TARGET EQ_B where defined")
    hole = [ow.NAN_BARS[0] + k for k in range(12)]
    assert (got[hole] == 0.0).all()


def test_momentum_inline_trailing_return():
    p = {"lookback": 40, "skip": 5, "threshold": 0.01, "allow_short": True, "rebalance": "D"}

    def rule(data, sym):
        m = ref.trailing_return(_col(data.close, sym), 40, 5)
        return [0.0 if v is None else 1.0 if v > 0.01 else -1.0 if v < -0.01 else 0.0 for v in m]

    _strategy_vs_reference("MOMENTUM", p, rule)


def test_rsi_strategy_inline_rule():
    p = {"period": 5, "oversold": 35, "exit_level": 55}

    def rule(data, sym):
        r = ref.rsi(_col(data.close, sym), 5, seed="first")
        return ref.hysteresis([_lt(v, 35) for v in r], [_gt(v, 55) for v in r])

    data = ow.market_data("crypto")      # no missing bars: see test_wilder_rsi_on_a_hole_...
    got = build_strategy("RSI", p).generate_signals(data)["CRY"].to_numpy()
    assert_close(got, _as_array(rule(data, "CRY")), rtol=0, atol=0, what="RSI")


def test_dual_momentum_inline_rank():
    p = {"lookback": 30, "skip": 2, "top_n": 2, "absolute_threshold": -0.02, "rebalance": "D"}
    data = ow.market_data("business")
    got = build_strategy("DUAL_MOMENTUM", p).generate_signals(data)
    mom = {s: ref.trailing_return(_col(data.close, s), 30, 2) for s in data.symbols}
    for t in range(len(data.index)):
        vals = [(s, mom[s][t]) for s in data.symbols if mom[s][t] is not None]
        ranked = sorted(vals, key=lambda kv: -kv[1])        # stable: ties keep column order (rank method "first")
        top = {s for s, _ in ranked[:2]}
        for s in data.symbols:
            want = 1.0 if s in top and mom[s][t] > -0.02 else 0.0
            assert got[s].iloc[t] == want, (t, s)
