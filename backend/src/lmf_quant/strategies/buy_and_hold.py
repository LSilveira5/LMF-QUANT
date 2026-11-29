import pandas as pd

from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from lmf_quant.strategies.registry import register


class BuyAndHoldParams(StrategyParams):
    pass


@register
class BuyAndHold(Strategy):
    code = "BUY_AND_HOLD"
    name = "Buy & Hold"
    version = "1.0.0"
    description = (
        "Fully invested from the first tradable bar, equal weight across selected assets. "
        "Weights are rebalanced back to target only when they drift beyond the engine's "
        "rebalance threshold."
    )
    Params = BuyAndHoldParams

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        close = data.close
        return pd.DataFrame(1.0, index=close.index, columns=close.columns).where(close.notna(), 0.0)
