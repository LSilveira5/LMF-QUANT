import pandas as pd
from pydantic import Field

from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from lmf_quant.strategies.helpers import hysteresis
from lmf_quant.strategies.registry import register


class BreakoutParams(StrategyParams):
    entry_window: int = Field(55, ge=2, le=500, description="Enter when close exceeds the highest high of the previous N bars")
    exit_window: int = Field(20, ge=2, le=500, description="Exit when close falls below the lowest low of the previous M bars")


@register
class DonchianBreakout(Strategy):
    code = "BREAKOUT"
    name = "Donchian Breakout"
    version = "1.0.0"
    description = (
        "Long when the close breaks above the highest high of the PREVIOUS entry_window bars; "
        "exit when it breaks below the lowest low of the previous exit_window bars."
    )
    Params = BreakoutParams

    def warmup_bars(self) -> int:
        return max(self.params.entry_window, self.params.exit_window) + 1

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        p = self.params
        close, high, low = data.close, data.field("high"), data.field("low")
        # shift(1): channels exclude the current bar, otherwise a close could never exceed them
        upper = high.rolling(p.entry_window, min_periods=p.entry_window).max().shift(1)
        lower = low.rolling(p.exit_window, min_periods=p.exit_window).min().shift(1)
        return hysteresis(close > upper, close < lower)
