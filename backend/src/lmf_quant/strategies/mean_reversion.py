import pandas as pd
from pydantic import Field, model_validator

from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from lmf_quant.strategies.helpers import hysteresis
from lmf_quant.strategies.registry import register


class MeanReversionParams(StrategyParams):
    window: int = Field(20, ge=3, le=500, description="Rolling window for mean and std (bars)")
    entry_z: float = Field(2.0, gt=0, le=10, description="Enter long when z-score < -entry_z")
    exit_z: float = Field(0.0, ge=-10, le=10, description="Exit when z-score > -exit_z")
    allow_short: bool = Field(False, description="Also short when z-score > entry_z (exit below exit_z)")

    @model_validator(mode="after")
    def _exit_inside_entry(self):
        if self.exit_z >= self.entry_z:
            raise ValueError("exit_z must be smaller than entry_z")
        return self


@register
class ZScoreMeanReversion(Strategy):
    code = "MEAN_REVERSION"
    name = "Z-score Mean Reversion"
    version = "1.0.0"
    description = (
        "z = (close - SMA) / rolling std. Enters long when z < -entry_z and exits when z > -exit_z "
        "(hysteresis). Optional symmetric short side."
    )
    Params = MeanReversionParams

    def warmup_bars(self) -> int:
        return self.params.window

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        p = self.params
        close = data.close
        mean = close.rolling(p.window, min_periods=p.window).mean()
        std = close.rolling(p.window, min_periods=p.window).std(ddof=1)
        z = (close - mean) / std.where(std > 0)
        long = hysteresis(z < -p.entry_z, z > -p.exit_z)
        if not p.allow_short:
            return long
        short = hysteresis(z > p.entry_z, z < p.exit_z, level=-1.0)
        return long + short  # the two states cannot be active at once since exit_z < entry_z
