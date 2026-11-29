"""Fundamental filter (phase C, block 17): hold, in equal weight, the assets whose normalized metric or valuation
multiple passes a threshold on each rebalance date - e.g. a quality factor: ROIC > 15%.

Causality: on a rebalance bar t the metric is asked with ``as_of`` = t's date, so only fundamentals available on
that date and the close of t are used (``fundamentals.view``); the engine fills the orders at t+1. Between
rebalances the selection is held. An asset whose metric is DATA NOT AVAILABLE on the date is not selected
(never assumed to pass). With no asset selected the portfolio is in cash.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import Field, field_validator

from lmf_quant.core.errors import ValidationError
from lmf_quant.fundamentals.normalization import METRICS
from lmf_quant.fundamentals.valuation import VALUATION_METRICS
from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from lmf_quant.strategies.registry import register


class FundamentalFilterParams(StrategyParams):
    metric: str = Field("roic", description=f"Normalized metric {METRICS} or valuation multiple {VALUATION_METRICS}")
    threshold: float = Field(0.15, description="Selection threshold (ratios as fractions: 0.15 = 15%)")
    direction: Literal["above", "below"] = Field("above", description="Select metric > threshold (above) or < (below)")
    basis: Literal["ttm", "fy"] = "ttm"
    rebalance: Literal["monthly", "quarterly", "daily"] = "monthly"

    @field_validator("metric")
    @classmethod
    def _known(cls, v):
        if v not in METRICS and v not in VALUATION_METRICS:
            raise ValueError(f"unknown metric {v!r}")
        return v


@register
class FundamentalFilter(Strategy):
    code = "FUNDAMENTAL_FILTER"
    name = "Fundamental filter"
    version = "1.0.0"
    description = ("Equal weight in the assets whose point-in-time fundamental metric (e.g. ROIC) or valuation "
                   "multiple (e.g. EV/EBITDA) passes a threshold on each rebalance date; cash when none passes.")
    Params = FundamentalFilterParams
    uses_fundamentals = True

    def warmup_bars(self) -> int:
        # valuation multiples need price history back to the share-count date and a 1-year dividend window
        return 300 if self.params.metric in VALUATION_METRICS else 0

    def rebalance_bars(self, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        if self.params.rebalance == "daily" or len(index) == 0:
            return index
        naive = index.tz_localize(None) if index.tz is not None else index      # session dates (00:00 UTC)
        key = naive.to_period("M") if self.params.rebalance == "monthly" else naive.to_period("Q")
        first = ~pd.Series(key, index=index).duplicated().to_numpy()
        return index[first]

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        view = data.fundamentals
        if view is None:
            raise ValidationError("FUNDAMENTAL_FILTER needs point-in-time fundamentals (MarketData.fundamentals).")
        p = self.params
        close = data.close
        sig = pd.DataFrame(float("nan"), index=close.index, columns=close.columns)
        for ts in self.rebalance_bars(close.index):
            d = ts.date()
            for sym in close.columns:
                if pd.isna(close.at[ts, sym]):
                    sig.at[ts, sym] = 0.0
                    continue
                v = view.value(sym, p.metric, d, p.basis)
                ok = v is not None and (v > p.threshold if p.direction == "above" else v < p.threshold)
                sig.at[ts, sym] = 1.0 if ok else 0.0
        return sig.ffill().fillna(0.0).where(close.notna(), 0.0)

    def generate_positions(self, signals: pd.DataFrame) -> pd.DataFrame:
        n = signals.clip(lower=0.0).sum(axis=1)
        return signals.clip(lower=0.0).div(n.where(n > 0), axis=0).fillna(0.0)
