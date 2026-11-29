"""Test-only strategies for the raw-panel route (B4.1.1 plumbing): never registered globally (tests register them with
``monkeypatch.setitem(registry._REGISTRY, ...)``)."""

from __future__ import annotations

import pandas as pd
from pydantic import Field

from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from lmf_quant.strategies.indicators.raw_strategy import RawPanelStrategy

RAW_CODE = "RAW_TEST_OWN_BARS"
FLAG_CODE = "RAW_TEST_FLAG_ONLY"


class RawOwnBars(RawPanelStrategy):
    """Long while the fast average of the listing's OWN closes is above the slow one and its own volume is not below half
    its slow average volume; windows on the listing's own bars (non-present labels skipped), the last decision held on a
    label where the listing has no bar."""

    code = RAW_CODE
    name = "Raw panels test strategy"
    version = "1.0.0"

    class Params(StrategyParams):
        fast: int = Field(3, ge=1, le=50)
        slow: int = Field(8, ge=2, le=100)

    def warmup_bars(self) -> int:
        return self.params.slow

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        raw = self.raw_panels(data)
        out = {}
        for s in raw.columns:
            own = raw.present[s]
            c, v = raw.close[s][own], raw.volume[s][own]
            fast, slow = c.rolling(self.params.fast).mean(), c.rolling(self.params.slow).mean()
            vol_ok = v >= 0.5 * v.rolling(self.params.slow).mean()
            sig = ((fast > slow) & vol_ok).astype("float64").where(fast.notna() & slow.notna())
            out[s] = sig.reindex(raw.index)
        return pd.DataFrame(out, index=raw.index).ffill().fillna(0.0)


class FlagOnly(Strategy):
    """Declares ``uses_raw_panels`` without subclassing RawPanelStrategy: must get the plain MarketData."""

    code = FLAG_CODE
    name = "Flag only"
    version = "1.0.0"
    uses_raw_panels = True
    seen: list = []

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        FlagOnly.seen.append(type(data))
        return pd.DataFrame(1.0, index=data.index, columns=data.symbols)
