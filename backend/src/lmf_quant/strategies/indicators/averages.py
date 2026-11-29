"""Moving averages of the close: SMA, EMA, WMA (B4.1.1). Formulas and conventions in docs/INDICATORS.md."""

from __future__ import annotations

import numpy as np
from pydantic import Field

from ._core import RESTART_RULE, lag, recursive_average, window_flat, window_mean
from .spec import IndicatorParams, IndicatorSpec


class PeriodParams(IndicatorParams):
    period: int = Field(20, ge=1, le=1000, description="Window length (bars)")


def _sma(x: dict[str, np.ndarray], p: PeriodParams) -> dict[str, np.ndarray]:
    return {"value": window_mean(x["close"], p.period)}


def _ema(x: dict[str, np.ndarray], p: PeriodParams) -> dict[str, np.ndarray]:
    return {"value": recursive_average(x["close"], p.period, "ema")}


def _wma(x: dict[str, np.ndarray], p: PeriodParams) -> dict[str, np.ndarray]:
    n = p.period
    acc = None
    for i in range(n):                              # oldest bar weighs 1, the current bar weighs n
        term = (i + 1) * lag(x["close"], n - 1 - i)
        acc = term if acc is None else acc + term
    # a window of equal closes gives exactly that close (as SMA)
    return {"value": np.where(window_flat(x["close"], n), x["close"], acc / (n * (n + 1) // 2))}


SMA = IndicatorSpec(
    code="SMA", name="Simple moving average",
    description="SMA_t = (C_{t-n+1} + ... + C_t) / n: the plain mean of the last n closes, current bar included.",
    Params=PeriodParams, inputs=("close",), outputs=("value",),
    invariance={"value": "price"}, additive={"value": "shift"},
    warmups=lambda p: {"value": p.period - 1}, kernel=_sma,
    missing_data=RESTART_RULE,
    reference="Textbook definition; independent loop reference tests/indicator_reference.py::sma (no published table).",
)

EMA = IndicatorSpec(
    code="EMA", name="Exponential moving average",
    description=("EMA_t = EMA_{t-1} + alpha (C_t - EMA_{t-1}), alpha = 2 / (n + 1), seeded with the SMA of the first n "
                 "closes (first value at bar n-1)."),
    Params=PeriodParams, inputs=("close",), outputs=("value",),
    invariance={"value": "price"}, additive={"value": "shift"},
    warmups=lambda p: {"value": p.period - 1}, kernel=_ema,
    missing_data=RESTART_RULE,
    reference=("SMA seed as in Appel / StockCharts ChartSchool (NOT pandas ewm(adjust=False), which seeds with the first "
               "close); loop reference tests/indicator_reference.py::ema(seed='sma')."),
)

WMA = IndicatorSpec(
    code="WMA", name="Linearly weighted moving average",
    description=("WMA_t = (1 C_{t-n+1} + 2 C_{t-n+2} + ... + n C_t) / (n (n + 1) / 2): weights 1..n, the current bar "
                 "weighs n."),
    Params=PeriodParams, inputs=("close",), outputs=("value",),
    invariance={"value": "price"}, additive={"value": "shift"},
    warmups=lambda p: {"value": p.period - 1}, kernel=_wma,
    missing_data=RESTART_RULE,
    reference="Textbook definition; loop reference tests/indicator_reference.py::wma (no published table).",
)
