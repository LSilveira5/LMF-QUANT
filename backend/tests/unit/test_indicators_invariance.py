"""B4.1.1 indicator library: causality, the declared invariance of every output, and the missing-data rule.

* truncation invariance BIT FOR BIT at every bar, for every indicator and output, on the business world with missing
  bars (present, NaN) and on the mixed equity + 24/7 calendar (non-session rows skipped);
* multiplicative rescaling of the whole history (what a dividend / split back-adjustment does to every window before the
  event): prices x kp and volume x kv. ``price`` outputs scale by kp, ``ratio`` are unchanged, ``volume`` scale by kv,
  ``price_volume`` by kp x kv - BIT FOR BIT with powers of two (IEEE operations are scale-equivariant), within a declared
  tolerance with generic factors;
* additive shift of every price (continuous futures back-adjusted additively): ``shift`` outputs move by c, ``invariant``
  outputs do not move, ``unsafe`` outputs (additive_safe False) are shown to change - so every flag is earned;
* the restart rule: after a missing bar the values are those of the series started on the bar after the hole, bit for
  bit; non-session rows are skipped (the equity on a mixed calendar equals the equity on its own calendar);
* zero / negative prices, zero volume, zero range, +/-inf.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lmf_quant.strategies.indicators.panels import FIELDS, RawPanels
from lmf_quant.strategies.indicators.registry import INDICATORS, compute
from tests import ohlcv_world as ow
from tests.comparison import assert_close
from tests.unit.test_indicators_core import (
    ALL_CASES,
    CASE_IDS,
    OUTPUT_CASES,
    OUTPUT_IDS,
    assert_same_bits,
    frame_panels,
    rows_slice,
    world_panels,
)

pytestmark = pytest.mark.strategy_research
PRICES = ("open", "high", "low", "close")
FACTOR = {"price": lambda kp, kv: kp, "ratio": lambda kp, kv: 1.0, "volume": lambda kp, kv: kv,
          "price_volume": lambda kp, kv: kp * kv}


# --- truncation -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("code, params", ALL_CASES, ids=CASE_IDS)
@pytest.mark.parametrize("kind", ["business_sessions", "mixed"])
def test_truncation_invariance_bit_for_bit_at_every_bar(code, params, kind):
    panels = world_panels("business", sessions=True) if kind == "business_sessions" else world_panels("mixed")
    full = compute(code, panels, params)
    for t in range(len(panels.index)):
        cut = compute(code, panels.truncate(panels.index[t]), params)
        for o, frame in cut.items():
            assert_same_bits(frame, full[o].iloc[:t + 1], f"{code}.{o} truncated at row {t}")


def test_a_lookahead_would_be_caught():
    """The truncation check above is not vacuous: an output that reads the next bar fails it at the first row."""
    panels = world_panels("crypto")
    full = compute("SMA", panels, {"period": 3})["value"].shift(-1)          # what a shift(-1) bug would produce
    cut = compute("SMA", panels.truncate(panels.index[10]), {"period": 3})["value"].shift(-1)
    assert cut.iloc[:11].to_numpy().tobytes() != full.iloc[:11].to_numpy().tobytes()


# --- multiplicative rescaling -----------------------------------------------------------------------------------------


def scaled(panels: RawPanels, kp: float, kv: float) -> RawPanels:
    return RawPanels(**{f: panels.field(f) * (kp if f in PRICES else kv) for f in FIELDS}, present=panels.present)


def shifted(panels: RawPanels, c: float) -> RawPanels:
    return RawPanels(**{f: panels.field(f) + (c if f in PRICES else 0.0) for f in FIELDS}, present=panels.present)


@pytest.mark.parametrize("code, params, output", OUTPUT_CASES, ids=OUTPUT_IDS)
@pytest.mark.parametrize("kp, kv", [(0.5, 4.0), (8.0, 0.25)])
def test_declared_invariance_class_holds_bit_for_bit_with_power_of_two_factors(code, params, output, kp, kv):
    spec = INDICATORS[code]
    factor = FACTOR[spec.invariance[output]](kp, kv)
    for kind in ("business_sessions", "mixed"):
        panels = world_panels("business", sessions=True) if kind == "business_sessions" else world_panels("mixed")
        base = compute(code, panels, params)[output]
        got = compute(code, scaled(panels, kp, kv), params)[output]
        assert_same_bits(got, base * factor, f"{code}.{output} ({spec.invariance[output]}) x{kp} / volume x{kv} {kind}")


@pytest.mark.parametrize("code, params, output", OUTPUT_CASES, ids=OUTPUT_IDS)
def test_declared_invariance_class_holds_with_generic_factors(code, params, output):
    """A dividend factor (0.96) and a 3:1 split on volume. Declared tolerance: rtol 1e-9, atol 1e-9 x |typical value|."""
    spec = INDICATORS[code]
    kp, kv = 0.96, 3.0
    panels = world_panels("business", sessions=True)
    base = compute(code, panels, params)[output]
    got = compute(code, scaled(panels, kp, kv), params)[output]
    want = base * FACTOR[spec.invariance[output]](kp, kv)
    scale = max(float(np.nanmax(np.abs(want.to_numpy()))), 1.0)
    assert_close(got.to_numpy(), want.to_numpy(), rtol=1e-9, atol=1e-9 * scale, what=f"{code}.{output}")


@pytest.mark.parametrize("code, params, output", OUTPUT_CASES, ids=OUTPUT_IDS)
def test_no_other_invariance_class_would_pass(code, params, output):
    """The declared class is the only one consistent with the data (an output that is constant 0 or NaN would pass
    any class: none is)."""
    spec = INDICATORS[code]
    kp, kv = 0.5, 4.0
    panels = world_panels("business", sessions=True)
    base = compute(code, panels, params)[output]
    got = compute(code, scaled(panels, kp, kv), params)[output]
    distinct = {FACTOR[c](kp, kv) for c in FACTOR} - {FACTOR[spec.invariance[output]](kp, kv)}
    nonzero = base.to_numpy()[np.isfinite(base.to_numpy()) & (base.to_numpy() != 0)]
    assert nonzero.size > 0
    for f in distinct:
        assert got.to_numpy().tobytes() != (base * f).to_numpy().tobytes()


# --- additive shift ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("code, params, output", OUTPUT_CASES, ids=OUTPUT_IDS)
@pytest.mark.parametrize("c", [25.0, 1000.0])
def test_declared_additive_behaviour_holds(code, params, output, c):
    """shift: out + c; invariant: out; unsafe: neither (flagged ``additive_safe`` False). Declared tolerance: values built
    from differences of shifted prices lose ~ulp(price + c): atol 1e-9 x (1 + c) x |typical value|, rtol 1e-9."""
    spec = INDICATORS[code]
    rule = spec.additive[output]
    panels = world_panels("business", sessions=True)
    base = compute(code, panels, params)[output].to_numpy()
    got = compute(code, shifted(panels, c), params)[output].to_numpy()
    scale = max(float(np.nanmax(np.abs(base))), 1.0)
    if rule == "unsafe":
        assert spec.additive_safe[output] is False
        both = np.isfinite(base) & np.isfinite(got)
        assert both.sum() > 10
        rel = np.abs(got[both] - base[both]) / np.maximum(np.abs(base[both]), 1e-12)
        assert rel.max() > 1e-3, f"{code}.{output} declared unsafe but unchanged by +{c}"
        return
    assert spec.additive_safe[output] is True
    want = base + c if rule == "shift" else base
    assert_close(got, want, rtol=1e-9, atol=1e-9 * (1 + c) * scale, what=f"{code}.{output} ({rule}) +{c}")
    if rule == "invariant" and spec.invariance[output] == "price":
        # and it is not a level: a "shift" declaration would have failed
        both = np.isfinite(base)
        assert np.abs(got[both] - (base[both] + c)).max() > c / 2


def test_additive_flags_by_hand():
    """The flags the condition grammar will rely on (B4.1.2): levels shift, differences are invariant, ratios unsafe."""
    safe = {code: s.additive_safe for code, s in INDICATORS.items()}
    assert safe["ROC"] == {"value": False} and safe["VOLATILITY"] == {"value": False}
    assert safe["BOLLINGER"]["bandwidth"] is False and safe["BOLLINGER"]["percent_b"] is True
    assert all(safe[c]["value"] for c in ("SMA", "EMA", "WMA", "RSI", "ATR", "TRUE_RANGE", "ZSCORE", "OBV"))
    assert INDICATORS["SMA"].additive["value"] == "shift" and INDICATORS["ATR"].additive["value"] == "invariant"


# --- missing data -----------------------------------------------------------------------------------------------------

HOLES = (ow.NAN_BARS[1], ow.NAN_BARS[2])          # EQ_B: bars 60-61 and 200 are missing (sessions with no data)


@pytest.mark.parametrize("code, params", ALL_CASES, ids=CASE_IDS)
def test_after_a_missing_bar_the_series_restarts_exactly(code, params):
    """Restart rule: on the bars after a hole, every output equals (bit for bit) the output of the series that starts on
    the bar after the hole; NaN on the hole itself; first value exactly ``warmup`` bars after the hole."""
    panels = world_panels("business", sessions=True)
    full = compute(code, panels, params)
    warm = INDICATORS[code].output_warmups(params)
    for k, hole in enumerate(HOLES):
        stop = HOLES[k + 1] if k + 1 < len(HOLES) else None           # up to the next missing bar
        fresh = compute(code, rows_slice(panels, hole + 1, stop), params)
        for o, frame in fresh.items():
            got = full[o]["EQ_B"].iloc[hole + 1:stop]
            assert got.to_numpy().tobytes() == frame["EQ_B"].to_numpy().tobytes(), f"{code}.{o} after hole {hole}"
            assert np.isnan(full[o]["EQ_B"].iloc[hole]), f"{code}.{o} has a value on the missing bar"
            vals = got.to_numpy()
            first = np.flatnonzero(~np.isnan(vals))
            if len(vals) > warm[o]:
                assert first[0] == warm[o], f"{code}.{o}: first value {first[0]} bars after hole, warm-up {warm[o]}"
    # the other symbols do not see EQ_B's hole
    alone = compute(code, RawPanels(**{f: panels.field(f)[["EQ_A"]] for f in FIELDS},
                                    present=panels.present[["EQ_A"]]), params)
    for o in full:
        assert_same_bits(full[o][["EQ_A"]], alone[o], f"{code}.{o} EQ_A independent of EQ_B")


@pytest.mark.parametrize("code, params", ALL_CASES, ids=CASE_IDS)
def test_rows_without_a_bar_are_skipped_not_missing(code, params):
    """Default ``present`` (a row is a bar when it has a value): EQ_B's empty rows are skipped - the values on the other
    rows are those of the series with those rows removed, and NaN on them. And an equity on the mixed calendar (NaN on
    weekends) equals the same equity on its own business calendar."""
    panels = world_panels("business")
    full = compute(code, panels, params)
    keep = panels.present["EQ_B"].to_numpy()
    compact = RawPanels(**{f: panels.field(f).loc[keep, ["EQ_B"]] for f in FIELDS})
    alone = compute(code, compact, params)
    for o in full:
        assert_same_bits(full[o].loc[keep, ["EQ_B"]], alone[o], f"{code}.{o} skipped rows")
        assert full[o]["EQ_B"][~keep].isna().all()
    mixed = compute(code, world_panels("mixed"), params)
    own = compute(code, RawPanels.from_bars({"EQ_A": ow.adjust(ow.world()["EQ_A"])}), params)
    for o in mixed:
        rows = world_panels("mixed").present["EQ_A"].to_numpy()
        assert_same_bits(mixed[o].loc[rows, ["EQ_A"]], own[o], f"{code}.{o} mixed vs own calendar")
        assert mixed[o]["EQ_A"][~rows].isna().all()


@settings(derandomize=True, max_examples=40, deadline=None)
@given(st.lists(st.floats(min_value=1.0, max_value=500.0), min_size=8, max_size=50), st.integers(min_value=1, max_value=48),
       st.sampled_from(ALL_CASES), st.sampled_from(list(FIELDS)))
def test_restart_rule_on_generated_series(prices, hole, case, field):
    """A missing value of any field the indicator reads is a hole; a field it does not read changes nothing."""
    code, params = case
    hole = min(hole, len(prices) - 2)
    n = len(prices)
    base = {"close": prices, "high": [p * 1.01 for p in prices], "low": [p * 0.99 for p in prices],
            "open": prices, "volume": [float(10 + (i * 7) % 13) for i in range(n)]}
    holed = {f: list(v) for f, v in base.items()}
    holed[field][hole] = float("nan")
    panels = frame_panels(holed["close"], high=holed["high"], low=holed["low"], open_=holed["open"],
                          volume=holed["volume"], present=[True] * n)
    full = compute(code, panels, params)
    reads = field in INDICATORS[code].inputs
    clean = compute(code, frame_panels(base["close"], high=base["high"], low=base["low"], open_=base["open"],
                                       volume=base["volume"]), params)
    for o in full:
        if not reads:
            assert_same_bits(full[o], clean[o], f"{code}.{o} ignores {field}")
            continue
        fresh = compute(code, rows_slice(panels, hole + 1), params)[o]["X"].to_numpy()
        assert full[o]["X"].iloc[hole + 1:].to_numpy().tobytes() == fresh.tobytes()
        assert np.isnan(full[o]["X"].iloc[hole])
        before = compute(code, rows_slice(panels, 0, hole), params)[o]["X"].to_numpy()
        assert full[o]["X"].iloc[:hole].to_numpy().tobytes() == before.tobytes()


# --- zero, negative, flat, inf ----------------------------------------------------------------------------------------


def test_non_positive_prices_void_price_ratios_only():
    close = [10.0, 5.0, 0.0, -2.0, 4.0, 8.0, 16.0]
    roc = compute("ROC", frame_panels(close), {"period": 1})["value"]["X"].tolist()
    assert np.isnan(roc[0]) and roc[1] == -50.0 and roc[5:] == [100.0, 100.0]
    assert np.isnan(roc[2:5]).all()                                         # 0 and -2 make every touching ratio NaN
    vol = compute("VOLATILITY", frame_panels(close), {"period": 2})["value"]["X"]
    assert vol.iloc[:6].isna().all() and vol.iloc[6] == 0.0                # returns +1, +1 -> std 0
    sma = compute("SMA", frame_panels(close), {"period": 2})["value"]["X"].tolist()
    assert sma[3] == -1.0 and sma[4] == 1.0                                 # levels are defined on any finite price
    b = compute("BOLLINGER", frame_panels([-1.0, -3.0, 1.0, 1.0]), {"period": 2, "num_std": 1.0})
    assert b["mid"]["X"].tolist()[1:] == [-2.0, -1.0, 1.0] and b["bandwidth"]["X"].iloc[:3].isna().all()
    assert b["bandwidth"]["X"].iloc[3] == 0.0 and b["percent_b"]["X"].iloc[1] == 0.0


def test_zero_volume_and_zero_range():
    close = [10.0, 11.0, 11.0, 11.0, 11.0, 12.0]
    vol = [100.0, 0.0, 0.0, 0.0, 50.0, 0.0]
    obv = compute("OBV", frame_panels(close, volume=vol), {})["value"]["X"].tolist()
    assert obv == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]                           # zero volume adds nothing
    rv = compute("RELATIVE_VOLUME", frame_panels(close, volume=vol), {"period": 2})["value"]["X"].tolist()
    # 0 / mean(100, 0) = 0; anything / mean(0, 0) undefined; 0 / mean(0, 50) = 0
    assert np.isnan(rv[:2]).all() and rv[2] == 0.0 and np.isnan(rv[3:5]).all() and rv[5] == 0.0
    flat = frame_panels([11.0] * 6)
    for code, p, o in (("STOCHASTIC", {"k_period": 3, "d_period": 1}, "k"), ("BOLLINGER", {"period": 3}, "percent_b"),
                       ("ZSCORE", {"period": 3}, "value"), ("RSI", {"period": 2}, "value")):
        assert compute(code, flat, p)[o]["X"].isna().all(), f"{code}.{o} on a flat series"
    b = compute("BOLLINGER", flat, {"period": 3})
    assert b["upper"]["X"].iloc[2:].tolist() == [11.0] * 4 and b["bandwidth"]["X"].iloc[2:].tolist() == [0.0] * 4
    assert compute("ATR", flat, {"period": 2})["value"]["X"].iloc[2:].tolist() == [0.0] * 4
    assert compute("VOLATILITY", flat, {"period": 2})["value"]["X"].iloc[2:].tolist() == [0.0] * 4


def test_infinite_inputs_are_missing_bars_and_outputs_are_never_infinite():
    close = [10.0, 11.0, np.inf, 12.0, 13.0, 14.0, 15.0]
    as_inf = compute("SMA", frame_panels(close, present=[True] * 7), {"period": 2})["value"]["X"]
    as_nan = compute("SMA", frame_panels([10.0, 11.0, np.nan, 12.0, 13.0, 14.0, 15.0], present=[True] * 7),
                     {"period": 2})["value"]["X"]
    assert as_inf.to_numpy().tobytes() == as_nan.to_numpy().tobytes()
    tiny = [1e-300, 1e-300 * (1 + 1e-15), 1e300, 1e-300, 1e300, 1.0, 1e300]
    for code, params in ALL_CASES:
        for o, frame in compute(code, frame_panels(tiny, high=[v * 2 for v in tiny], low=[v / 2 for v in tiny],
                                                  volume=[0.0, 1e300, 1e300, 0.0, 1.0, 1e-300, 1e300]),
                                params).items():
            assert not np.isinf(frame.to_numpy()).any(), f"{code}.{o}"


def test_an_all_missing_or_empty_column_is_all_nan():
    idx = pd.RangeIndex(5)
    nan = pd.DataFrame({"X": [np.nan] * 5, "Y": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=idx)
    panels = RawPanels(**{f: nan for f in FIELDS})
    for code, params in ALL_CASES:
        for o, frame in compute(code, panels, params).items():
            assert frame["X"].isna().all(), f"{code}.{o}"
    empty = RawPanels(**{f: nan.iloc[:0] for f in FIELDS})
    assert all(f.empty for f in compute("MACD", empty).values())
