"""The indicator registry (B4.1.1): a STATIC literal dictionary.

No decorators, no registration at import, no lookup of a module attribute by text: the implementation identity
(strategies/identity.py) follows the names written here, so a strategy that reads ``INDICATORS`` has every indicator in
its identity, and changing any indicator changes that identity (review H7). Adding an indicator = one entry below.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from .averages import EMA, SMA, WMA
from .channels import DONCHIAN, ROLLING_MAX, ROLLING_MIN
from .momentum import MACD, ROC, RSI, STOCHASTIC
from .panels import RawPanels
from .spec import IndicatorParams, IndicatorSpec
from .volatility import ATR, BOLLINGER, TRUE_RANGE, VOLATILITY, ZSCORE
from .volume import OBV, RELATIVE_VOLUME, VOLUME_SMA

INDICATORS: dict[str, IndicatorSpec] = {
    "SMA": SMA,
    "EMA": EMA,
    "WMA": WMA,
    "ROC": ROC,
    "RSI": RSI,
    "MACD": MACD,
    "STOCHASTIC": STOCHASTIC,
    "BOLLINGER": BOLLINGER,
    "TRUE_RANGE": TRUE_RANGE,
    "ATR": ATR,
    "VOLATILITY": VOLATILITY,
    "ZSCORE": ZSCORE,
    "DONCHIAN": DONCHIAN,
    "ROLLING_MAX": ROLLING_MAX,
    "ROLLING_MIN": ROLLING_MIN,
    "OBV": OBV,
    "VOLUME_SMA": VOLUME_SMA,
    "RELATIVE_VOLUME": RELATIVE_VOLUME,
}

# Not in this phase (docs/INDICATORS.md, "Deferred"): ADX, Ichimoku, MFI, VWAP.


def get_indicator(code: str) -> IndicatorSpec:
    try:
        return INDICATORS[code]
    except (KeyError, TypeError):
        raise ValueError(f"unknown indicator {code!r}; available: {', '.join(sorted(INDICATORS))}") from None


def compute(code: str, panels: RawPanels, params: Mapping[str, Any] | IndicatorParams | None = None
            ) -> dict[str, pd.DataFrame]:
    """``{output: T x N DataFrame}`` of indicator ``code`` with validated ``params`` (None: defaults)."""
    return get_indicator(code).compute(panels, params)
