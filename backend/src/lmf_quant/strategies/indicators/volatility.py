"""Dispersion and range: Bollinger Bands, True Range, ATR, rolling volatility of returns, z-score (B4.1.1).
Formulas and conventions in docs/INDICATORS.md."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import Field

from ._core import RESTART_RULE, lag, recursive_average, safe_divide, window_mean, window_std
from .spec import IndicatorParams, IndicatorSpec


class BollingerParams(IndicatorParams):
    period: int = Field(20, ge=2, le=1000, description="Window of the middle band and of the standard deviation (bars)")
    num_std: float = Field(2.0, gt=0, le=10, description="Width of the bands in standard deviations")
    ddof: Literal[0, 1] = Field(0, description="0: population std (Bollinger's definition); 1: sample std")


class NoParams(IndicatorParams):
    pass


class AtrParams(IndicatorParams):
    period: int = Field(14, ge=1, le=500, description="Wilder smoothing length (bars)")


class VolatilityParams(IndicatorParams):
    period: int = Field(20, ge=2, le=2000, description="Number of per-bar returns in the window")
    returns: Literal["simple", "log"] = Field("simple", description="simple: C_t / C_{t-1} - 1; log: ln(C_t / C_{t-1})")
    ddof: Literal[0, 1] = Field(1, description="1: sample std (as VOL_TARGET); 0: population std")
    periods_per_year: float | None = Field(
        None, gt=0, le=527_040,
        description="None: per-bar std (no annualization). A number: std x sqrt(periods_per_year), stated explicitly "
                    "(252 for an exchange calendar, 365 for 24/7 markets; never assumed)")


class ZScoreParams(IndicatorParams):
    period: int = Field(20, ge=2, le=1000, description="Window of the mean and the standard deviation (bars)")
    ddof: Literal[0, 1] = Field(1, description="1: sample std (as MEAN_REVERSION); 0: population std")


def _bollinger(x: dict[str, np.ndarray], p: BollingerParams) -> dict[str, np.ndarray]:
    c = x["close"]
    mid = window_mean(c, p.period)
    sd = window_std(c, p.period, p.ddof)
    upper = mid + p.num_std * sd
    lower = mid - p.num_std * sd
    width = upper - lower
    return {"mid": mid, "upper": upper, "lower": lower,
            "percent_b": safe_divide(c - lower, width, positive=True),
            "bandwidth": safe_divide(width, mid, positive=True)}


def _true_range(x: dict[str, np.ndarray]) -> np.ndarray:
    h, lo, prev = x["high"], x["low"], lag(x["close"], 1)
    return np.maximum(np.maximum(h - lo, np.abs(h - prev)), np.abs(lo - prev))      # NaN without a previous close


def _tr(x: dict[str, np.ndarray], p: NoParams) -> dict[str, np.ndarray]:
    return {"value": _true_range(x)}


def _atr(x: dict[str, np.ndarray], p: AtrParams) -> dict[str, np.ndarray]:
    return {"value": recursive_average(_true_range(x), p.period, "wilder")}


def _returns(c: np.ndarray, kind: str) -> np.ndarray:
    prev = lag(c, 1)
    ok = (c > 0) & (prev > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = c / prev
        r = np.log(r) if kind == "log" else r - 1.0
    return np.where(ok, r, np.nan)


def _volatility(x: dict[str, np.ndarray], p: VolatilityParams) -> dict[str, np.ndarray]:
    sd = window_std(_returns(x["close"], p.returns), p.period, p.ddof)
    if p.periods_per_year is not None:
        sd = sd * math.sqrt(p.periods_per_year)
    return {"value": sd}


def _zscore(x: dict[str, np.ndarray], p: ZScoreParams) -> dict[str, np.ndarray]:
    c = x["close"]
    return {"value": safe_divide(c - window_mean(c, p.period), window_std(c, p.period, p.ddof), positive=True)}


BOLLINGER = IndicatorSpec(
    code="BOLLINGER", name="Bollinger Bands",
    description=("mid = SMA_n(C); upper / lower = mid +/- k x std_n(C) (population std by default); percent_b = "
                 "(C - lower) / (upper - lower), NaN when the bands touch (std 0); bandwidth = (upper - lower) / mid, "
                 "a fraction, NaN when mid <= 0."),
    Params=BollingerParams, inputs=("close",), outputs=("mid", "upper", "lower", "percent_b", "bandwidth"),
    invariance={"mid": "price", "upper": "price", "lower": "price", "percent_b": "ratio", "bandwidth": "ratio"},
    additive={"mid": "shift", "upper": "shift", "lower": "shift", "percent_b": "invariant", "bandwidth": "unsafe"},
    warmups=lambda p: dict.fromkeys(("mid", "upper", "lower", "percent_b", "bandwidth"), p.period - 1),
    kernel=_bollinger, missing_data=RESTART_RULE + " A window of equal closes has std exactly 0.",
    reference=("Bollinger, 'Bollinger on Bollinger Bands' (2001): population std; loop reference "
               "tests/indicator_reference.py::bollinger (no published table)."),
)

TRUE_RANGE = IndicatorSpec(
    code="TRUE_RANGE", name="True Range",
    description=("TR_t = max(H_t - L_t, |H_t - C_{t-1}|, |L_t - C_{t-1}|). Needs the previous close: NaN on the first "
                 "bar (and on the first bar after a missing bar)."),
    Params=NoParams, inputs=("high", "low", "close"), outputs=("value",),
    invariance={"value": "price"}, additive={"value": "invariant"},
    warmups=lambda p: {"value": 1}, kernel=_tr, missing_data=RESTART_RULE,
    reference=("Wilder (1978); his tables start at the second bar (no H - L substitute on the first bar, unlike "
               "StockCharts); loop reference tests/indicator_reference.py::true_range(first='none')."),
)

ATR = IndicatorSpec(
    code="ATR", name="Average True Range (Wilder)",
    description=("Wilder smoothing of TRUE_RANGE: seed = plain mean of the first n true ranges (bars 1..n), then "
                 "ATR_t = (ATR_{t-1} (n - 1) + TR_t) / n; first value at bar n."),
    Params=AtrParams, inputs=("high", "low", "close"), outputs=("value",),
    invariance={"value": "price"}, additive={"value": "invariant"},
    warmups=lambda p: {"value": p.period}, kernel=_atr, missing_data=RESTART_RULE,
    reference=("Wilder (1978); loop reference tests/indicator_reference.py::atr(first='none'). StockCharts uses H - L "
               "for the first bar's TR (first ATR one bar earlier): not followed."),
)

VOLATILITY = IndicatorSpec(
    code="VOLATILITY", name="Rolling volatility of returns",
    description=("std (ddof 1 by default) of the last n per-bar returns, simple C_t / C_{t-1} - 1 or log; per bar unless "
                 "periods_per_year is given (then x sqrt(periods_per_year)). A return needs C_t > 0 and C_{t-1} > 0."),
    Params=VolatilityParams, inputs=("close",), outputs=("value",),
    invariance={"value": "ratio"}, additive={"value": "unsafe"},
    warmups=lambda p: {"value": p.period}, kernel=_volatility, missing_data=RESTART_RULE,
    reference=("Historical volatility (close-to-close); loop reference tests/indicator_reference.py::"
               "historical_volatility (no published table)."),
)

ZSCORE = IndicatorSpec(
    code="ZSCORE", name="Z-score of the close",
    description="z_t = (C_t - SMA_n(C)) / std_n(C) (sample std by default); std 0 -> NaN.",
    Params=ZScoreParams, inputs=("close",), outputs=("value",),
    invariance={"value": "ratio"}, additive={"value": "invariant"},
    warmups=lambda p: {"value": p.period - 1}, kernel=_zscore, missing_data=RESTART_RULE,
    reference="Loop reference tests/indicator_reference.py::zscore (no published table).",
)
