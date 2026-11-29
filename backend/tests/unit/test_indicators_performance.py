"""B4.1.1 audit M1: one vectorized pass for every column, whatever its ``present`` mask.

* parity: the packed driver (``IndicatorSpec.compute``) equals, BIT FOR BIT, the previous driver kept here as the
  reference (kernel run once per group of columns sharing a mask, on that group's present rows), for every indicator and
  parameter case, on panels where almost every column has its own mask (staggered starts, early stops, own holidays,
  missing bars);
* the doubling window max / min equal the sequential loop they replaced, bit for bit;
* performance regression: T = 5000 x N = 500 columns with 500 distinct masks, every indicator with its default
  parameters, under a generous bound (measured ~ a second or less per indicator; the bound catches a return to the per-mask
  loop, which took tens of seconds).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from lmf_quant.strategies.indicators import _core
from lmf_quant.strategies.indicators.panels import FIELDS, RawPanels
from lmf_quant.strategies.indicators.registry import INDICATORS, compute
from tests.unit.test_indicators_core import ALL_CASES, CASE_IDS, assert_same_bits

pytestmark = pytest.mark.strategy_research


def grouped_reference(code: str, panels: RawPanels, params) -> dict[str, pd.DataFrame]:
    """The B4.1.1 driver before the audit (verbatim logic): the kernel per group of columns with the same mask."""
    spec = INDICATORS[code]
    p = spec.parse(params)
    index, columns = panels.index, panels.columns
    n_rows, n_cols = len(index), len(columns)
    out = {o: np.full((n_rows, n_cols), np.nan) for o in spec.outputs}
    present = panels.present.to_numpy(dtype=bool)
    raw = {f: panels.field(f).to_numpy(dtype="float64") for f in spec.inputs}
    groups: dict[bytes, list[int]] = {}
    for j in range(n_cols):
        groups.setdefault(present[:, j].tobytes(), []).append(j)
    for members in groups.values():
        sel = present[:, members[0]]
        if not sel.any():
            continue
        take = np.flatnonzero(sel)
        block = {f: raw[f][np.ix_(take, members)] for f in spec.inputs}
        missing = np.zeros(block[spec.inputs[0]].shape, dtype=bool)
        for f in spec.inputs:
            missing |= np.isnan(block[f])
        for f in spec.inputs:
            block[f] = np.where(missing, np.nan, block[f])
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            result = spec.kernel(block, p)
        for o in spec.outputs:
            out[o][np.ix_(take, members)] = np.asarray(result[o], dtype="float64")
    frames = {}
    for o in spec.outputs:
        values = out[o]
        values[np.isinf(values)] = np.nan
        frames[o] = pd.DataFrame(values, index=index, columns=columns)
    return frames


def staggered_panels(n_rows: int, n_cols: int, seed: int = 7) -> RawPanels:
    """Columns that each start and stop on their own bar, skip their own non-session days (present False) and have
    missing bars (present True, NaN) - nearly one mask per column. Deterministic (fixed numpy seed)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-03", periods=n_rows, freq="D", tz="UTC")
    close = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, (n_rows, n_cols)), axis=0))
    high = close * (1.0 + rng.uniform(0.0, 0.02, (n_rows, n_cols)))
    low = close * (1.0 - rng.uniform(0.0, 0.02, (n_rows, n_cols)))
    volume = np.floor(rng.uniform(0.0, 1e5, (n_rows, n_cols)))
    present = np.ones((n_rows, n_cols), dtype=bool)
    for j in range(n_cols):
        start = int(rng.integers(0, n_rows // 3))
        stop = n_rows - int(rng.integers(0, n_rows // 5))
        present[:start, j] = False
        present[stop:, j] = False
        present[rng.random(n_rows) < 0.08, j] = False               # own holidays: not bars
    missing = present & (rng.random((n_rows, n_cols)) < 0.01)        # sessions without data: missing bars
    flat = rng.random((n_rows, n_cols)) < 0.02                      # repeated closes (flat windows, zero changes)
    close = np.where(flat, np.roll(close, 1, axis=0), close)
    cols = [f"S{j:03d}" for j in range(n_cols)]

    def frame(a):
        return pd.DataFrame(np.where(present & ~missing, a, np.nan), index=idx, columns=cols)

    return RawPanels(open=frame(close), high=frame(np.maximum(high, close)), low=frame(np.minimum(low, close)),
                     close=frame(close), volume=frame(volume), present=pd.DataFrame(present, index=idx, columns=cols))


@pytest.fixture(scope="module")
def staggered():
    return staggered_panels(400, 40)


def test_the_staggered_world_really_has_one_mask_per_column(staggered):
    masks = {staggered.present[c].to_numpy().tobytes() for c in staggered.columns}
    assert len(masks) == len(staggered.columns)


@pytest.mark.parametrize("code, params", ALL_CASES, ids=CASE_IDS)
def test_packed_driver_equals_the_grouped_reference_bit_for_bit(code, params, staggered):
    got = compute(code, staggered, params)
    want = grouped_reference(code, staggered, params)
    for o in got:
        assert_same_bits(got[o], want[o], f"{code}.{o}")
    # and per column alone (a column's values do not depend on the others)
    one = RawPanels(**{f: staggered.field(f)[["S007"]] for f in FIELDS}, present=staggered.present[["S007"]])
    alone = compute(code, one, params)
    for o in got:
        assert_same_bits(got[o][["S007"]], alone[o], f"{code}.{o} alone")


@pytest.mark.parametrize("code, params", ALL_CASES, ids=CASE_IDS)
def test_packed_driver_is_truncation_invariant_on_staggered_masks(code, params, staggered):
    full = compute(code, staggered, params)
    for t in range(0, len(staggered.index), 37):
        cut = compute(code, staggered.truncate(staggered.index[t]), params)
        for o in cut:
            assert_same_bits(cut[o], full[o].iloc[:t + 1], f"{code}.{o} at {t}")


def _sequential(a, n, op):
    acc = _core.lag(a, n - 1)
    for k in range(n - 2, -1, -1):
        acc = op(acc, _core.lag(a, k))
    return acc


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 9, 16, 31, 64, 100])
def test_doubling_window_extremes_equal_the_sequential_loop(n):
    rng = np.random.default_rng(n)
    a = rng.normal(size=(300, 6))
    a[rng.random(a.shape) < 0.03] = np.nan
    a[rng.random(a.shape) < 0.1] = 1.5                              # ties
    for op, fn in ((np.maximum, _core.window_max), (np.minimum, _core.window_min)):
        assert fn(a, n).tobytes() == _sequential(a, n, op).tobytes()
    full = _sequential(np.isnan(a).astype(float), n, np.maximum) == 0
    assert (_core.window_full(a, n) == full).all()


@pytest.mark.parametrize("code", sorted(INDICATORS))
def test_performance_5000_rows_500_distinct_masks(code):
    """Generous bound: 20 s per indicator at T = 5000, N = 500 (the per-mask loop needed ~30-90 s for EMA/RSI/MACD)."""
    panels = _big()
    t0 = time.perf_counter()
    out = compute(code, panels, None)
    elapsed = time.perf_counter() - t0
    print(f"PERF {code}: {elapsed:.2f}s")
    assert all(f.shape == (5000, 500) for f in out.values())
    assert elapsed < 20.0, f"{code}: {elapsed:.1f}s for 5000 x 500 with distinct masks"


_BIG: list[RawPanels] = []


def _big() -> RawPanels:
    if not _BIG:
        _BIG.append(staggered_panels(5000, 500, seed=11))
    return _BIG[0]
