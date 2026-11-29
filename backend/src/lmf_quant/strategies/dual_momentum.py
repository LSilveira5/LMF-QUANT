import pandas as pd
from pydantic import Field, model_validator

from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from lmf_quant.strategies.helpers import RebalanceFreq, hold_between_rebalances, trailing_return
from lmf_quant.strategies.registry import register


class DualMomentumParams(StrategyParams):
    lookback: int = Field(252, ge=2, le=2000, description="Momentum window (bars)")
    skip: int = Field(0, ge=0, le=500, description="Most recent bars excluded")
    top_n: int = Field(1, ge=1, le=50, description="Number of assets held (relative momentum)")
    absolute_threshold: float = Field(
        0.0, ge=-1, le=1,
        description="Absolute momentum filter: a selected asset is held only if its return exceeds this; otherwise cash",
    )
    rebalance: RebalanceFreq = Field("M", description="D, W, M or Q (first bar of each period)")

    @model_validator(mode="after")
    def _skip_below_lookback(self):
        if self.skip >= self.lookback:
            raise ValueError("skip must be smaller than lookback")
        return self


@register
class DualMomentum(Strategy):
    code = "DUAL_MOMENTUM"
    name = "Dual Momentum"
    version = "1.0.0"
    description = (
        "Relative momentum: rank assets by trailing return and select the top_n. Absolute "
        "momentum: hold a selected asset only if its return beats the threshold, else keep its "
        "slot in cash. Selected assets get 1/top_n of equity. Intended for 2+ assets."
    )
    Params = DualMomentumParams

    def warmup_bars(self) -> int:
        return self.params.lookback

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        p = self.params
        mom = trailing_return(data.close, p.lookback, p.skip)
        rank = mom.rank(axis=1, ascending=False, method="first")
        selected = (rank <= p.top_n) & (mom > p.absolute_threshold)
        sig = selected.astype(float).where(mom.notna().any(axis=1), axis=0)
        return hold_between_rebalances(sig, p.rebalance).fillna(0.0)

    def generate_positions(self, signals: pd.DataFrame) -> pd.DataFrame:
        slots = min(self.params.top_n, max(len(signals.columns), 1))
        return signals.clip(0.0, 1.0) / slots
