import pandas as pd
from pydantic import Field, model_validator

from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from lmf_quant.strategies.registry import register


class SMACrossoverParams(StrategyParams):
    fast_period: int = Field(20, ge=2, le=500, description="Fast simple moving average length (bars)")
    slow_period: int = Field(50, ge=3, le=1000, description="Slow simple moving average length (bars)")
    allow_short: bool = Field(False, description="Go short (-1) when fast < slow instead of flat")

    @model_validator(mode="after")
    def _fast_below_slow(self):
        if self.fast_period >= self.slow_period:
            raise ValueError("fast_period must be smaller than slow_period")
        return self


@register
class SMACrossover(Strategy):
    code = "SMA_CROSSOVER"
    name = "SMA Crossover"
    version = "1.0.0"
    description = (
        "Long when the fast SMA of close is above the slow SMA, flat (or short) otherwise. "
        "No signal until the slow SMA has a full window."
    )
    Params = SMACrossoverParams

    def warmup_bars(self) -> int:
        return self.params.slow_period

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        close = data.close
        fast = close.rolling(self.params.fast_period, min_periods=self.params.fast_period).mean()
        slow = close.rolling(self.params.slow_period, min_periods=self.params.slow_period).mean()
        down = -1.0 if self.params.allow_short else 0.0
        signal = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        signal = signal.mask(fast > slow, 1.0).mask(fast < slow, down)
        return signal.where(slow.notna(), 0.0)
