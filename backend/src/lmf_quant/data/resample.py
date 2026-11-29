"""Resample canonical bars to a lower frequency.

Aggregation: open=first, high=max, low=min, close=last, adj_close=last, volume=sum,
dividends=sum, split_ratio=product.

Weekly/monthly bars are stamped with the **last actual session** in the period (not the
calendar period end), so a bar never carries a timestamp later than its last observation.
"""

from __future__ import annotations

import pandas as pd

from lmf_quant.core.enums import Frequency

_AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "adj_close": "last",
    "volume": "sum",
    "dividends": "sum",
    "split_ratio": "prod",
    "bid": "last",
    "ask": "last",
}


def resample_bars(bars: pd.DataFrame, target: Frequency) -> pd.DataFrame:
    if bars.empty:
        return bars
    if target in (Frequency.W1, Frequency.MO1):
        key = bars.index.tz_localize(None).to_period("W-FRI" if target == Frequency.W1 else "M")
        grouped = bars.groupby(key)
        out = grouped.agg({k: v for k, v in _AGG.items() if k in bars.columns})
        out.index = pd.DatetimeIndex(grouped.apply(lambda g: g.index[-1]).to_numpy(), name="ts")
        if out.index.tz is None:
            out.index = out.index.tz_localize("UTC")
        return out[[c for c in bars.columns if c in _AGG]]
    out = bars.resample(target.pandas_rule, origin="start_day", label="left", closed="left").agg(
        {k: v for k, v in _AGG.items() if k in bars.columns})
    out = out.dropna(subset=["close"])
    return out[[c for c in bars.columns if c in _AGG]]
