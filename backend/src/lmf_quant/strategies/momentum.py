import pandas as pd
from pydantic import Field, model_validator

from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from lmf_quant.strategies.helpers import RebalanceFreq, hold_between_rebalances, trailing_return
from lmf_quant.strategies.registry import register


class MomentumParams(StrategyParams):
    lookback: int = Field(252, ge=2, le=2000, description="Momentum window (bars)")
    skip: int = Field(21, ge=0, le=500, description="Most recent bars excluded (e.g. 21 = 12-1 momentum)")
    threshold: float = Field(0.0, ge=-1, le=1, description="Minimum trailing return to be long")
    allow_short: bool = Field(False, description="Short when return is below -threshold")
    rebalance: RebalanceFreq = Field("M", description="D, W, M or Q (first bar of each period)")

    @model_validator(mode="after")
    def _skip_below_lookback(self):
        if self.skip >= self.lookback:
            raise ValueError("skip must be smaller than lookback")
        return self


@register
class TimeSeriesMomentum(Strategy):
    code = "MOMENTUM"
    name = "Time-series Momentum"
    version = "1.0.0"
    description = (
        "Long when the return from t-lookback to t-skip exceeds the threshold, flat (or short) "
        "otherwise. Evaluated on the first bar of each rebalance period."
    )
    Params = MomentumParams

    def warmup_bars(self) -> int:
        return self.params.lookback

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        p = self.params
        mom = trailing_return(data.close, p.lookback, p.skip)
        sig = pd.DataFrame(0.0, index=mom.index, columns=mom.columns).mask(mom > p.threshold, 1.0)
        if p.allow_short:
            sig = sig.mask(mom < -p.threshold, -1.0)
        sig = sig.where(mom.notna())  # undefined until the window is full
        return hold_between_rebalances(sig, p.rebalance).fillna(0.0)
