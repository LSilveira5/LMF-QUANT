import pandas as pd
from pydantic import Field, model_validator

from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from lmf_quant.strategies.helpers import hysteresis, wilder_rsi
from lmf_quant.strategies.registry import register


class RSIParams(StrategyParams):
    period: int = Field(14, ge=2, le=200, description="RSI length (bars), Wilder smoothing")
    oversold: float = Field(30, ge=1, le=99, description="Enter long when RSI falls below")
    exit_level: float = Field(50, ge=1, le=99, description="Exit long when RSI rises above")

    @model_validator(mode="after")
    def _levels(self):
        if self.oversold >= self.exit_level:
            raise ValueError("oversold must be below exit_level")
        return self


@register
class RSIReversion(Strategy):
    code = "RSI"
    name = "RSI Oversold Reversion"
    version = "1.0.0"
    description = "Long when RSI (Wilder) drops below 'oversold'; exit when it rises above 'exit_level'."
    Params = RSIParams

    def warmup_bars(self) -> int:
        return self.params.period * 3  # Wilder EMA needs a few periods to settle

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        p = self.params
        rsi = wilder_rsi(data.close, p.period)
        return hysteresis(rsi < p.oversold, rsi > p.exit_level)
