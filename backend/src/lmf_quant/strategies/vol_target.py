import math

import pandas as pd
from pydantic import Field

from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from lmf_quant.strategies.helpers import RebalanceFreq, hold_between_rebalances
from lmf_quant.strategies.registry import register


class VolTargetParams(StrategyParams):
    target_vol: float = Field(0.15, gt=0, le=2, description="Annualized volatility target per asset (0.15 = 15%)")
    vol_window: int = Field(63, ge=5, le=1000, description="Window of realized volatility (bars)")
    max_weight: float = Field(1.0, gt=0, le=1, description="Cap on the exposure signal (no leverage in this version)")
    rebalance: RebalanceFreq = Field("W", description="D, W, M or Q (first bar of each period)")


@register
class VolatilityTargeting(Strategy):
    code = "VOL_TARGET"
    name = "Volatility Targeting"
    version = "1.0.0"
    description = (
        "Long exposure scaled by target_vol / realized volatility (annualized, sample std of "
        "per-bar returns over vol_window), capped at max_weight. Capital is split equally "
        "across assets."
    )
    Params = VolTargetParams

    def warmup_bars(self) -> int:
        return self.params.vol_window + 1

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        p = self.params
        rets = data.close.pct_change()
        vol = rets.rolling(p.vol_window, min_periods=p.vol_window).std(ddof=1) * math.sqrt(data.periods_per_year)
        scale = (p.target_vol / vol.where(vol > 0)).clip(upper=p.max_weight)
        return hold_between_rebalances(scale, p.rebalance).fillna(0.0)
