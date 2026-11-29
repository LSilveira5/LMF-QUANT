"""Momentum and oscillators: ROC, RSI, MACD, Stochastic (B4.1.1). Formulas and conventions in docs/INDICATORS.md."""

from __future__ import annotations

import numpy as np
from pydantic import Field, model_validator

from ._core import RESTART_RULE, lag, recursive_average, safe_divide, window_full, window_max, window_mean, window_min
from .spec import IndicatorParams, IndicatorSpec


class RocParams(IndicatorParams):
    period: int = Field(12, ge=1, le=2000, description="Look-back (bars)")


class RsiParams(IndicatorParams):
    period: int = Field(14, ge=2, le=500, description="Wilder smoothing length (bars)")


class MacdParams(IndicatorParams):
    fast: int = Field(12, ge=1, le=500, description="Fast EMA length (bars)")
    slow: int = Field(26, ge=2, le=1000, description="Slow EMA length (bars)")
    signal: int = Field(9, ge=1, le=500, description="EMA length of the signal line (bars)")

    @model_validator(mode="after")
    def _fast_below_slow(self):
        if self.fast >= self.slow:
            raise ValueError("fast must be smaller than slow")
        return self


class StochasticParams(IndicatorParams):
    k_period: int = Field(14, ge=1, le=500, description="Look-back of the highest high / lowest low (bars)")
    d_period: int = Field(3, ge=1, le=100, description="SMA length of %D over %K (bars)")


def _roc(x: dict[str, np.ndarray], p: RocParams) -> dict[str, np.ndarray]:
    c, n = x["close"], p.period
    past = lag(c, n)
    ok = window_full(c, n + 1) & (c > 0) & (past > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = 100.0 * (c / past - 1.0)
    return {"value": np.where(ok, value, np.nan)}


def _rsi(x: dict[str, np.ndarray], p: RsiParams) -> dict[str, np.ndarray]:
    c = x["close"]
    d = c - lag(c, 1)
    gain = np.where(d > 0, d, np.where(np.isnan(d), np.nan, 0.0))
    loss = np.where(d < 0, -d, np.where(np.isnan(d), np.nan, 0.0))
    avg_gain = recursive_average(gain, p.period, "wilder")
    avg_loss = recursive_average(loss, p.period, "wilder")
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    # no loss over the window: 100 when there were gains, undefined (NaN) when the price did not move at all
    rsi = np.where(avg_loss == 0, np.where(avg_gain > 0, 100.0, np.nan), rsi)
    return {"value": rsi}


def _macd(x: dict[str, np.ndarray], p: MacdParams) -> dict[str, np.ndarray]:
    c = x["close"]
    line = recursive_average(c, p.fast, "ema") - recursive_average(c, p.slow, "ema")
    signal = recursive_average(line, p.signal, "ema")
    return {"line": line, "signal": signal, "hist": line - signal}


def _stochastic(x: dict[str, np.ndarray], p: StochasticParams) -> dict[str, np.ndarray]:
    hh = window_max(x["high"], p.k_period)
    ll = window_min(x["low"], p.k_period)
    k = safe_divide(100.0 * (x["close"] - ll), hh - ll, positive=True)
    return {"k": k, "d": window_mean(k, p.d_period)}


ROC = IndicatorSpec(
    code="ROC", name="Rate of change (momentum)",
    description=("ROC_t = 100 (C_t / C_{t-n} - 1), in percent. NaN when C_t or C_{t-n} <= 0 (a ratio of non-positive "
                 "prices is undefined)."),
    Params=RocParams, inputs=("close",), outputs=("value",),
    invariance={"value": "ratio"}, additive={"value": "unsafe"},
    warmups=lambda p: {"value": p.period}, kernel=_roc,
    missing_data=RESTART_RULE + " ROC needs all n + 1 bars t-n..t present, not only the two end points.",
    reference=("StockCharts ChartSchool ROC (written C_t / C_{t-n} - 1 instead of (C_t - C_{t-n}) / C_{t-n}); equals "
               "100 x strategies.helpers.trailing_return(lookback=n, skip=0) bit for bit; loop reference "
               "tests/indicator_reference.py::roc."),
)

RSI = IndicatorSpec(
    code="RSI", name="Relative Strength Index (Wilder)",
    description=("Changes d_t = C_t - C_{t-1}; gains max(d, 0) and losses max(-d, 0) each smoothed by Wilder's method "
                 "(seed: plain mean of the first n changes; then S_t = (S_{t-1} (n-1) + x_t) / n); RSI = 100 - 100 / "
                 "(1 + avg_gain / avg_loss). avg_loss = 0 < avg_gain -> 100; both 0 -> NaN (undefined)."),
    Params=RsiParams, inputs=("close",), outputs=("value",),
    invariance={"value": "ratio"}, additive={"value": "invariant"},
    warmups=lambda p: {"value": p.period}, kernel=_rsi,
    missing_data=RESTART_RULE,
    reference=("Wilder (1978) seed; matches the StockCharts ChartSchool RSI worked example (QQQQ, 14-day, Dec 2009 - "
               "Feb 2010) to its 2 printed decimals. Differs from strategies.helpers.wilder_rsi (first-change seed, "
               "both-zero -> 50), see docs/INDICATORS.md."),
)

MACD = IndicatorSpec(
    code="MACD", name="Moving Average Convergence/Divergence",
    description=("line = EMA_fast(C) - EMA_slow(C); signal = EMA_signal(line); hist = line - signal. Every EMA seeded "
                 "with the SMA of its first n defined inputs."),
    Params=MacdParams, inputs=("close",), outputs=("line", "signal", "hist"),
    invariance={"line": "price", "signal": "price", "hist": "price"},
    additive={"line": "invariant", "signal": "invariant", "hist": "invariant"},
    warmups=lambda p: {"line": p.slow - 1, "signal": p.slow + p.signal - 2, "hist": p.slow + p.signal - 2},
    kernel=_macd, missing_data=RESTART_RULE,
    reference="Appel; StockCharts ChartSchool convention (SMA seeds); loop reference tests/indicator_reference.py::macd.",
)

STOCHASTIC = IndicatorSpec(
    code="STOCHASTIC", name="Stochastic oscillator (fast %K, %D)",
    description=("%K_t = 100 (C_t - LL) / (HH - LL), HH / LL the highest high / lowest low of the last k bars (current "
                 "included); %D = SMA_d(%K). HH = LL -> %K NaN (and every %D window containing it)."),
    Params=StochasticParams, inputs=("high", "low", "close"), outputs=("k", "d"),
    invariance={"k": "ratio", "d": "ratio"}, additive={"k": "invariant", "d": "invariant"},
    warmups=lambda p: {"k": p.k_period - 1, "d": p.k_period + p.d_period - 2},
    kernel=_stochastic, missing_data=RESTART_RULE,
    reference="Lane; loop reference tests/indicator_reference.py::stochastic (no published table).",
)
