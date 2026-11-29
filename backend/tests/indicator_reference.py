"""Independent reference implementations of technical indicators (B4.1.0a), for testing the indicator library of B4.1.1
and the inline indicators of the 9 strategies.

Rules of this module:

* plain Python loops over lists, no pandas rolling/ewm and no numpy: an implementation that shares no code path with the
  vectorized one under test;
* generic over the number type: given ``fractions.Fraction`` inputs every function except those that take a square root
  (Bollinger, z-score, historical volatility) returns exact rationals, so a hand-computed value can be checked exactly;
* ``None`` marks "not defined yet" (warm-up) or "undefined" (a zero denominator, stated per function); a ``None`` input
  propagates to every window that contains it;
* every convention that varies between published sources (seed of an EMA, first true range, population vs sample standard
  deviation, both-zero RSI/MFI) is an explicit argument, with the default stated.

Index conventions: ``x[0]`` is the oldest bar. A value at index t uses bars 0..t only (causal by construction).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Literal

Num = float  # or fractions.Fraction / int: the arithmetic is generic
Series = list


def _window(x: Sequence, t: int, n: int) -> list | None:
    if t + 1 < n:
        return None
    w = list(x[t + 1 - n:t + 1])
    return None if any(v is None for v in w) else w


def _mean(w: Sequence) -> Num:
    total = w[0] * 0
    for v in w:
        total += v
    return total / len(w)


def _std(w: Sequence, ddof: int) -> float:
    m = _mean(w)
    ss = sum(((v - m) ** 2 for v in w), w[0] * 0)
    return math.sqrt(ss / (len(w) - ddof))


# --- averages -------------------------------------------------------------------------------------------------------


def sma(x: Sequence, n: int) -> Series:
    """Simple moving average: SMA_t = (x_{t-n+1} + ... + x_t) / n; None for t < n-1."""
    out = []
    for t in range(len(x)):
        w = _window(x, t, n)
        out.append(None if w is None else _mean(w))
    return out


def ema(x: Sequence, n: int | None = None, *, alpha: Num | None = None, seed: Literal["sma", "first"] = "sma") -> Series:
    """Exponential moving average, EMA_t = EMA_{t-1} + alpha (x_t - EMA_{t-1}), alpha = 2 / (n + 1) unless given.

    ``seed="sma"`` (Appel; StockCharts ChartSchool): the first value is the SMA of the first n observations, at index n-1.
    ``seed="first"`` (pandas ``ewm(adjust=False)``): EMA_0 = x_0, defined from index 0.
    Leading ``None`` are skipped (the series starts at the first defined value); a ``None`` afterwards is an error."""
    start = next((i for i, v in enumerate(x) if v is not None), len(x))
    if alpha is None:
        exact = start < len(x) and isinstance(x[start], Fraction | int)
        alpha = Fraction(2, n + 1) if exact else 2 / (n + 1)
    out: Series = [None] * len(x)
    if seed == "first":
        if start == len(x):
            return out
        e = x[start]
        out[start] = e
        first = start + 1
    else:
        if start + n > len(x):
            return out
        e = _mean(x[start:start + n])
        out[start + n - 1] = e
        first = start + n
    for t in range(first, len(x)):
        if x[t] is None:
            raise ValueError("ema: None after the start")
        e = e + alpha * (x[t] - e)
        out[t] = e
    return out


def wma(x: Sequence, n: int) -> Series:
    """Linearly weighted moving average: weights 1..n, the newest bar weighs n; divided by n(n+1)/2."""
    out = []
    for t in range(len(x)):
        w = _window(x, t, n)
        out.append(None if w is None else sum((i + 1) * v for i, v in enumerate(w)) / (n * (n + 1) // 2))
    return out


def wilder_smooth(x: Sequence, n: int, *, seed: Literal["sma", "first"] = "sma", start: int = 0) -> Series:
    """Wilder's smoothing (Wilder 1978, "New Concepts in Technical Trading Systems"): S_t = (S_{t-1} (n-1) + x_t) / n,
    i.e. an EMA with alpha = 1/n. ``seed="sma"``: S at index start+n-1 is the plain average of x[start..start+n-1] (Wilder's
    own procedure). ``seed="first"``: the recursion starts at x[start] and values before index start+n-1 are hidden
    (pandas ``ewm(alpha=1/n, adjust=False, min_periods=n)``, as ``strategies.helpers.wilder_rsi`` uses)."""
    out: Series = [None] * len(x)
    if start + n > len(x):
        return out
    if any(v is None for v in x[start:]):
        raise ValueError("wilder_smooth: a missing value after the start (the references do not smooth through holes)")
    if seed == "sma":
        s = _mean(x[start:start + n])
        out[start + n - 1] = s
        for t in range(start + n, len(x)):
            s = (s * (n - 1) + x[t]) / n
            out[t] = s
        return out
    s = x[start]
    for t in range(start + 1, len(x)):
        s = (s * (n - 1) + x[t]) / n
        if t >= start + n - 1:
            out[t] = s
    if n == 1:
        out[start] = x[start]
    return out


# --- oscillators ----------------------------------------------------------------------------------------------------


def rsi(close: Sequence, n: int, *, seed: Literal["sma", "first"] = "sma", both_zero: Num | None = 50) -> Series:
    """Relative Strength Index (Wilder 1978): changes d_t = c_t - c_{t-1} (t >= 1), gains max(d, 0), losses max(-d, 0),
    each smoothed by Wilder's method; RSI = 100 - 100 / (1 + avg_gain / avg_loss). First value at index n.

    ``seed="sma"``: Wilder's book - the first averages are the simple means of the first n changes.
    ``seed="first"``: the recursion starts at the first change (``helpers.wilder_rsi``: ewm alpha 1/n, adjust=False,
    min_periods n). avg_loss == 0 < avg_gain -> 100; both zero -> ``both_zero`` (50 in ``helpers.wilder_rsi``; Wilder does
    not define it)."""
    d = [None] + [None if close[t] is None or close[t - 1] is None else close[t] - close[t - 1]
                  for t in range(1, len(close))]
    gains = [None] + [None if v is None else max(v, v * 0) for v in d[1:]]
    losses = [None] + [None if v is None else max(-v, v * 0) for v in d[1:]]
    g = wilder_smooth(gains, n, seed=seed, start=1)
    lo = wilder_smooth(losses, n, seed=seed, start=1)
    out: Series = []
    for a, b in zip(g, lo, strict=True):
        if a is None:
            out.append(None)
        elif b == 0:
            out.append(both_zero if a == 0 else a * 0 + 100)
        else:
            out.append(100 - 100 / (1 + a / b))
    return out


def macd(close: Sequence, fast: int = 12, slow: int = 26, signal: int = 9, *,
         seed: Literal["sma", "first"] = "sma") -> tuple[Series, Series, Series]:
    """MACD (Gerald Appel, 1970s): line = EMA_fast - EMA_slow; signal = EMA_signal of the line (seeded the same way over
    the defined part of the line); histogram = line - signal."""
    ef, es = ema(close, fast, seed=seed), ema(close, slow, seed=seed)
    line = [None if a is None or b is None else a - b for a, b in zip(ef, es, strict=True)]
    sig = ema(line, signal, seed=seed)
    hist = [None if a is None or b is None else a - b for a, b in zip(line, sig, strict=True)]
    return line, sig, hist


def stochastic(high: Sequence, low: Sequence, close: Sequence, n: int = 14, d: int = 3) -> tuple[Series, Series]:
    """Stochastic oscillator (George Lane, 1950s): %K_t = 100 (C_t - LL_n) / (HH_n - LL_n) over the last n bars
    (current included); %D = SMA_d of %K. HH == LL -> None (undefined)."""
    k: Series = []
    for t in range(len(close)):
        hw, lw = _window(high, t, n), _window(low, t, n)
        if hw is None or lw is None or max(hw) == min(lw):
            k.append(None)
        else:
            k.append(100 * (close[t] - min(lw)) / (max(hw) - min(lw)))
    dd = [None if t + 1 < d or any(v is None for v in k[t + 1 - d:t + 1]) else _mean(k[t + 1 - d:t + 1])
          for t in range(len(k))]
    return k, dd


def williams_r(high: Sequence, low: Sequence, close: Sequence, n: int = 14) -> Series:
    """Williams %R (Larry Williams, 1973): -100 (HH_n - C_t) / (HH_n - LL_n), in [-100, 0]; HH == LL -> None."""
    out: Series = []
    for t in range(len(close)):
        hw, lw = _window(high, t, n), _window(low, t, n)
        out.append(None if hw is None or lw is None or max(hw) == min(lw)
                   else -100 * (max(hw) - close[t]) / (max(hw) - min(lw)))
    return out


def cci(high: Sequence, low: Sequence, close: Sequence, n: int = 20, constant: Num = 0.015) -> Series:
    """Commodity Channel Index (Donald Lambert, 1980): TP = (H + L + C) / 3; CCI = (TP_t - SMA_n(TP)) / (constant x MD),
    MD = mean of |TP_i - SMA_n(TP)_t| over the window (the CURRENT window's mean, not each bar's). MD == 0 -> None."""
    tp = [(h + lo + c) / 3 for h, lo, c in zip(high, low, close, strict=True)]
    out: Series = []
    for t in range(len(tp)):
        w = _window(tp, t, n)
        if w is None:
            out.append(None)
            continue
        m = _mean(w)
        md = _mean([abs(v - m) for v in w])
        out.append(None if md == 0 else (tp[t] - m) / (constant * md))
    return out


def roc(close: Sequence, n: int) -> Series:
    """Rate of change in percent: 100 (C_t / C_{t-n} - 1); None for t < n."""
    return [None if t < n or close[t] is None or close[t - n] is None else 100 * (close[t] / close[t - n] - 1)
            for t in range(len(close))]


def momentum(close: Sequence, n: int) -> Series:
    """Momentum (difference form): C_t - C_{t-n}; None for t < n."""
    return [None if t < n or close[t] is None or close[t - n] is None else close[t] - close[t - n]
            for t in range(len(close))]


def trailing_return(close: Sequence, lookback: int, skip: int = 0) -> Series:
    """C_{t-skip} / C_{t-lookback} - 1 (12-1 momentum with lookback 252, skip 21); None for t < lookback."""
    return [None if t < lookback or close[t - skip] is None or close[t - lookback] is None
            else close[t - skip] / close[t - lookback] - 1 for t in range(len(close))]


def zscore(x: Sequence, n: int, ddof: int = 1) -> Series:
    """(x_t - SMA_n) / std_n with the given ddof (1 = sample, as MEAN_REVERSION); std == 0 -> None."""
    out: Series = []
    for t in range(len(x)):
        w = _window(x, t, n)
        if w is None:
            out.append(None)
            continue
        s = _std(w, ddof)
        out.append(None if s == 0 else (x[t] - _mean(w)) / s)
    return out


def historical_volatility(close: Sequence, n: int, periods_per_year: float = 252.0, *, log: bool = False,
                          ddof: int = 1) -> Series:
    """Annualized standard deviation of per-bar returns over the last n returns: sample std (ddof 1) of simple returns
    r_t = C_t / C_{t-1} - 1 (or log returns) x sqrt(periods_per_year). First value at index n."""
    r = [None] + [None if close[t] is None or close[t - 1] is None
                  else math.log(close[t] / close[t - 1]) if log else close[t] / close[t - 1] - 1
                  for t in range(1, len(close))]
    out: Series = []
    for t in range(len(close)):
        w = _window(r, t, n)
        out.append(None if w is None else _std(w, ddof) * math.sqrt(periods_per_year))
    return out


# --- ranges and channels --------------------------------------------------------------------------------------------


def true_range(high: Sequence, low: Sequence, close: Sequence, *,
               first: Literal["high_low", "none"] = "high_low") -> Series:
    """True Range (Wilder 1978): max(H_t - L_t, |H_t - C_{t-1}|, |L_t - C_{t-1}|). Bar 0 has no previous close:
    ``first="high_low"`` uses H_0 - L_0 (common in software), ``"none"`` leaves it undefined (Wilder's tables start at
    the second bar)."""
    out: Series = [high[0] - low[0] if first == "high_low" else None]
    for t in range(1, len(close)):
        out.append(max(high[t] - low[t], abs(high[t] - close[t - 1]), abs(low[t] - close[t - 1])))
    return out


def atr(high: Sequence, low: Sequence, close: Sequence, n: int = 14, *,
        first: Literal["high_low", "none"] = "high_low") -> Series:
    """Average True Range (Wilder 1978): Wilder smoothing of the true range, seeded with the simple mean of the first n
    true ranges. With ``first="high_low"`` the first ATR is at index n-1; with ``"none"`` at index n."""
    tr = true_range(high, low, close, first=first)
    return wilder_smooth(tr, n, seed="sma", start=0 if first == "high_low" else 1)


def bollinger(close: Sequence, n: int = 20, k: Num = 2, ddof: int = 0) -> tuple[Series, Series, Series]:
    """Bollinger Bands (John Bollinger, 1980s): middle = SMA_n, bands = middle +/- k x std_n. Bollinger defines the
    POPULATION standard deviation (ddof 0, "Bollinger on Bollinger Bands", 2001); many packages use the sample one."""
    mid = sma(close, n)
    up, lo = [], []
    for t in range(len(close)):
        w = _window(close, t, n)
        if w is None:
            up.append(None)
            lo.append(None)
        else:
            s = _std(w, ddof)
            up.append(mid[t] + k * s)
            lo.append(mid[t] - k * s)
    return lo, mid, up


def keltner(high: Sequence, low: Sequence, close: Sequence, n: int = 20, m: Num = 2, atr_n: int = 10, *,
            variant: Literal["ema_atr", "keltner_1960"] = "ema_atr") -> tuple[Series, Series, Series]:
    """Keltner Channels. ``ema_atr`` (Linda Bradford Raschke's modern form, the usual default): middle = EMA_n(close)
    (SMA seed), bands = middle +/- m x ATR_atr_n. ``keltner_1960`` (Chester Keltner, "How to Make Money in Commodities",
    1960): middle = SMA_n of the typical price (H+L+C)/3, bands = middle +/- SMA_n(H - L) (m ignored)."""
    if variant == "keltner_1960":
        tp = [(h + lo + c) / 3 for h, lo, c in zip(high, low, close, strict=True)]
        mid, rng = sma(tp, n), sma([h - lo for h, lo in zip(high, low, strict=True)], n)
        return ([None if a is None else a - b for a, b in zip(mid, rng, strict=True)], mid,
                [None if a is None else a + b for a, b in zip(mid, rng, strict=True)])
    mid, a = ema(close, n, seed="sma"), atr(high, low, close, atr_n)
    lo = [None if x is None or y is None else x - m * y for x, y in zip(mid, a, strict=True)]
    up = [None if x is None or y is None else x + m * y for x, y in zip(mid, a, strict=True)]
    return lo, mid, up


def donchian(high: Sequence, low: Sequence, n: int, *, include_current: bool = True) -> tuple[Series, Series]:
    """Donchian channel (Richard Donchian): highest high and lowest low of the last n bars. ``include_current=False``:
    the n bars BEFORE t (the breakout form, BREAKOUT's channels), first value at index n."""
    up: Series = []
    lo: Series = []
    for t in range(len(high)):
        e = t if include_current else t - 1
        hw, lw = (_window(high, e, n), _window(low, e, n)) if e >= 0 else (None, None)
        up.append(None if hw is None else max(hw))
        lo.append(None if lw is None else min(lw))
    return lo, up


# --- volume ---------------------------------------------------------------------------------------------------------


def obv(close: Sequence, volume: Sequence) -> Series:
    """On-Balance Volume (Joseph Granville, 1963): OBV_0 = 0; +V_t when C_t > C_{t-1}, -V_t when lower, unchanged when
    equal."""
    out: Series = [volume[0] * 0]
    for t in range(1, len(close)):
        step = volume[t] if close[t] > close[t - 1] else -volume[t] if close[t] < close[t - 1] else volume[t] * 0
        out.append(out[-1] + step)
    return out


def mfi(high: Sequence, low: Sequence, close: Sequence, volume: Sequence, n: int = 14, *,
        both_zero: Num | None = 50) -> Series:
    """Money Flow Index (Gene Quong and Avrum Soudack, 1989): TP = (H+L+C)/3, raw flow = TP x V; positive when
    TP_t > TP_{t-1}, negative when lower, neither when equal; over the last n flows MFI = 100 - 100 / (1 + pos / neg).
    First value at index n (flows start at bar 1). neg == 0 < pos -> 100; both zero -> ``both_zero``."""
    tp = [(h + lo + c) / 3 for h, lo, c in zip(high, low, close, strict=True)]
    pos = [None] + [tp[t] * volume[t] if tp[t] > tp[t - 1] else tp[t] * 0 for t in range(1, len(tp))]
    neg = [None] + [tp[t] * volume[t] if tp[t] < tp[t - 1] else tp[t] * 0 for t in range(1, len(tp))]
    out: Series = []
    for t in range(len(tp)):
        pw, nw = _window(pos, t, n), _window(neg, t, n)
        if pw is None:
            out.append(None)
            continue
        p, q = sum(pw), sum(nw)
        out.append((both_zero if p == 0 else p * 0 + 100) if q == 0 else 100 - 100 / (1 + p / q))
    return out


# --- trend strength -------------------------------------------------------------------------------------------------


def adx(high: Sequence, low: Sequence, close: Sequence, n: int = 14) -> tuple[Series, Series, Series]:
    """+DI, -DI and ADX (Wilder 1978). From bar 1: up = H_t - H_{t-1}, down = L_{t-1} - L_t; +DM = up if up > down and
    up > 0 else 0; -DM = down if down > up and down > 0 else 0; TR as in ``true_range``. Wilder's running sums over n bars
    (first = plain sum of bars 1..n, then S_t = S_{t-1} - S_{t-1}/n + x_t); +DI = 100 S(+DM)/S(TR), -DI likewise
    (first at index n); DX = 100 |+DI - -DI| / (+DI + -DI) (+DI + -DI == 0 -> 0); ADX = Wilder average of DX, seeded with
    the mean of the first n DX values: first ADX at index 2n - 1."""
    m = len(close)
    pdm, mdm, tr = [None] * m, [None] * m, [None] * m
    for t in range(1, m):
        up, down = high[t] - high[t - 1], low[t - 1] - low[t]
        pdm[t] = up if up > down and up > 0 else up * 0
        mdm[t] = down if down > up and down > 0 else down * 0
        tr[t] = max(high[t] - low[t], abs(high[t] - close[t - 1]), abs(low[t] - close[t - 1]))
    pdi, mdi, dx = [None] * m, [None] * m, [None] * m
    if m > n:
        sp, sm, st = sum(pdm[1:n + 1]), sum(mdm[1:n + 1]), sum(tr[1:n + 1])
        for t in range(n, m):
            if t > n:
                sp, sm, st = sp - sp / n + pdm[t], sm - sm / n + mdm[t], st - st / n + tr[t]
            pdi[t], mdi[t] = 100 * sp / st, 100 * sm / st
            total = pdi[t] + mdi[t]
            dx[t] = total * 0 if total == 0 else 100 * abs(pdi[t] - mdi[t]) / total
    adx_ = wilder_smooth(dx, n, seed="sma", start=n) if m >= 2 * n else [None] * m
    return pdi, mdi, adx_


# --- strategy rules -------------------------------------------------------------------------------------------------


def hysteresis(enter: Sequence[bool | None], exit_: Sequence[bool | None], level: Num = 1.0) -> Series:
    """State machine of ``helpers.hysteresis``: state becomes ``level`` when ``enter`` (enter wins a tie), 0 when
    ``exit_``, otherwise keeps the previous state (0 at the start); None counts as False."""
    out: Series = []
    state = 0.0
    for e, x in zip(enter, exit_, strict=True):
        if e:
            state = level
        elif x:
            state = 0.0
        out.append(state)
    return out
