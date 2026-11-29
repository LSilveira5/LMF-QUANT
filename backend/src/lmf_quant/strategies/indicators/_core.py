"""Numerical building blocks of the indicators (B4.1.1). Every function takes and returns T x k float64 arrays
(row 0 is the oldest bar) and uses ELEMENTWISE numpy operations only - never a reduction along an axis - so that:

* the value at row t depends only on rows <= t (causal; truncation-invariant bit for bit);
* a rolling statistic depends only on the rows of its window (window-local: no running sum carried across history), so
  a hole followed by a full window gives exactly the value of a series that starts after the hole;
* a column's result does not depend on which other columns are computed with it;
* scaling the inputs by a power of two scales the result exactly (IEEE operations are scale-equivariant).

Sums are accumulated sequentially from the OLDEST to the newest bar of the window, as the loop references in
tests/indicator_reference.py do. Any NaN inside a window gives NaN (conservative missing-data rule).
"""

from __future__ import annotations

from typing import Literal

import numpy as np


def lag(a: np.ndarray, k: int) -> np.ndarray:
    """a shifted down by k rows (row t holds a[t - k]); the first k rows are NaN."""
    out = np.full(a.shape, np.nan)
    if k == 0:
        out[:] = a
    elif k < a.shape[0]:
        out[k:] = a[:-k]
    return out


def window_sum(a: np.ndarray, n: int) -> np.ndarray:
    """Sum of the last n rows (current included), oldest first; NaN if the window is incomplete or holds a NaN."""
    acc = lag(a, n - 1)
    for k in range(n - 2, -1, -1):
        acc = acc + lag(a, k)
    return acc


def window_flat(a: np.ndarray, n: int) -> np.ndarray:
    """True where the last n rows are all present and all equal."""
    return window_max(a, n) == window_min(a, n)


def window_mean(a: np.ndarray, n: int) -> np.ndarray:
    """Mean of the last n rows. A window of equal values gives exactly that value (the sequential sum of n equal floats
    divided by n can be an ulp off, which would make an SMA(5) and an SMA(20) of a flat series cross)."""
    return np.where(window_flat(a, n), a, window_sum(a, n) / n)


def _window_extreme(a: np.ndarray, n: int, op) -> np.ndarray:
    """Max / min of the last n rows by doubling (log2 n passes instead of n): m holds the extreme over the last ``span``
    rows, then two overlapping spans cover the window. Exact (an extreme is one of the values); NaN propagates, and an
    incomplete window is NaN because ``lag`` pads with NaN."""
    m, span = lag(a, 0), 1
    while span * 2 <= n:
        m = op(m, lag(m, span))
        span *= 2
    return m if span == n else op(m, lag(m, n - span))


def window_max(a: np.ndarray, n: int) -> np.ndarray:
    return _window_extreme(a, n, np.maximum)          # propagates NaN


def window_min(a: np.ndarray, n: int) -> np.ndarray:
    return _window_extreme(a, n, np.minimum)


def window_full(a: np.ndarray, n: int) -> np.ndarray:
    """True where the last n rows (current included) are all present (not NaN)."""
    return _window_extreme(np.isnan(a).astype("float64"), n, np.maximum) == 0.0


def window_std(a: np.ndarray, n: int, ddof: int) -> np.ndarray:
    """Standard deviation of the last n rows, two-pass inside each window: sqrt(sum((x - mean)^2) / (n - ddof)).
    A window whose values are all equal has std exactly 0 (the mean of equal floats can differ from them by an ulp)."""
    mean = window_mean(a, n)
    ss = None
    for k in range(n - 1, -1, -1):
        d = lag(a, k) - mean
        ss = d * d if ss is None else ss + d * d
    std = np.sqrt(ss / (n - ddof))
    return np.where(window_flat(a, n), 0.0, std)


def safe_divide(num: np.ndarray, den: np.ndarray, *, positive: bool = False) -> np.ndarray:
    """num / den where den != 0 (den > 0 when ``positive``), NaN elsewhere - an undefined ratio is NaN, never inf."""
    ok = (den > 0) if positive else (den != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / np.where(ok, den, np.nan)
    return np.where(ok, out, np.nan)


def recursive_average(a: np.ndarray, n: int, kind: Literal["ema", "wilder"]) -> np.ndarray:
    """Seeded recursive average with restart (docs/INDICATORS.md):

    * seed: the plain mean of the first n values of an unbroken run of present values (Appel / StockCharts for the EMA,
      Wilder 1978 for Wilder's smoothing), at the n-th value of the run - exactly the common value when the n values
      are equal (as ``window_mean``);
    * then ``ema``: E_t = E_{t-1} + alpha (x_t - E_{t-1}), alpha = 2 / (n + 1); ``wilder``: S_t = (S_{t-1} (n - 1) + x_t) / n;
    * a NaN input ends the run: the state is discarded and a new seed is built from the next n present values (output
      NaN meanwhile) - exactly what a series starting after the hole would give.

    Recursive in time, vectorized across columns."""
    rows, cols = a.shape
    out = np.full((rows, cols), np.nan)
    run = np.zeros(cols, dtype=np.int64)
    acc = np.zeros(cols)
    hi = np.zeros(cols)
    lo = np.zeros(cols)
    state = np.full(cols, np.nan)
    alpha = 2.0 / (n + 1)
    with np.errstate(invalid="ignore"):
        for t in range(rows):
            x = a[t]
            ok = ~np.isnan(x)
            run = np.where(ok, run + 1, 0)
            seeding = ok & (run <= n)
            acc = np.where(run == 1, x, np.where(seeding, acc + x, acc))
            hi = np.where(run == 1, x, np.where(seeding, np.maximum(hi, x), hi))
            lo = np.where(run == 1, x, np.where(seeding, np.minimum(lo, x), lo))
            if kind == "ema":
                step = state + alpha * (x - state)
            else:
                step = (state * (n - 1) + x) / n
            seed = np.where(hi == lo, x, acc / n)
            state = np.where(run == n, seed, np.where(run > n, step, np.nan))
            out[t] = state
    return out


def run_start(ok: np.ndarray) -> np.ndarray:
    """True on the first row of each unbroken run of True values of ``ok``."""
    prev = np.zeros(ok.shape, dtype=bool)
    prev[1:] = ok[:-1]
    return ok & ~prev


RESTART_RULE = ("Restart rule: a row where the listing has no bar (present False) is skipped; a present row where an "
                "input is NaN is a missing bar, and the indicator restarts after it - no value until its full warm-up has "
                "elapsed on the bars after the hole, exactly as if the series started on the bar after the hole "
                "(a window that contains a missing bar is NaN; recursive states are discarded and re-seeded).")
