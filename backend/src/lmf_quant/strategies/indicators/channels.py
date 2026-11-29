"""Channels and rolling extremes: Donchian, rolling max / min of the close (B4.1.1). Formulas in docs/INDICATORS.md."""

from __future__ import annotations

import numpy as np
from pydantic import Field

from ._core import RESTART_RULE, window_max, window_min
from .spec import IndicatorParams, IndicatorSpec


class WindowParams(IndicatorParams):
    period: int = Field(20, ge=1, le=1000, description="Window length (bars), current bar included")


def _donchian(x: dict[str, np.ndarray], p: WindowParams) -> dict[str, np.ndarray]:
    upper = window_max(x["high"], p.period)
    lower = window_min(x["low"], p.period)
    return {"upper": upper, "lower": lower, "mid": (upper + lower) / 2.0}


def _rolling_max(x: dict[str, np.ndarray], p: WindowParams) -> dict[str, np.ndarray]:
    return {"value": window_max(x["close"], p.period)}


def _rolling_min(x: dict[str, np.ndarray], p: WindowParams) -> dict[str, np.ndarray]:
    return {"value": window_min(x["close"], p.period)}


DONCHIAN = IndicatorSpec(
    code="DONCHIAN", name="Donchian channel",
    description=("upper = highest high of the last n bars, lower = lowest low of the last n bars (current bar "
                 "INCLUDED), mid = (upper + lower) / 2. A breakout rule compares C_t with the channel of t-1."),
    Params=WindowParams, inputs=("high", "low"), outputs=("upper", "lower", "mid"),
    invariance={"upper": "price", "lower": "price", "mid": "price"},
    additive={"upper": "shift", "lower": "shift", "mid": "shift"},
    warmups=lambda p: dict.fromkeys(("upper", "lower", "mid"), p.period - 1),
    kernel=_donchian, missing_data=RESTART_RULE,
    reference=("Donchian; loop reference tests/indicator_reference.py::donchian(include_current=True). BREAKOUT's "
               "channels are this channel shifted by one bar."),
)

ROLLING_MAX = IndicatorSpec(
    code="ROLLING_MAX", name="Rolling maximum of the close",
    description="max(C_{t-n+1}, ..., C_t).",
    Params=WindowParams, inputs=("close",), outputs=("value",),
    invariance={"value": "price"}, additive={"value": "shift"},
    warmups=lambda p: {"value": p.period - 1}, kernel=_rolling_max, missing_data=RESTART_RULE,
    reference="Definition; loop reference max over the window (no published table).",
)

ROLLING_MIN = IndicatorSpec(
    code="ROLLING_MIN", name="Rolling minimum of the close",
    description="min(C_{t-n+1}, ..., C_t).",
    Params=WindowParams, inputs=("close",), outputs=("value",),
    invariance={"value": "price"}, additive={"value": "shift"},
    warmups=lambda p: {"value": p.period - 1}, kernel=_rolling_min, missing_data=RESTART_RULE,
    reference="Definition; loop reference min over the window (no published table).",
)
