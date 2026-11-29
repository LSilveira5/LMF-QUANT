"""Tax models (estimates reported next to the pre-tax results).

The engine's equity curve is always PRE-TAX. A tax model estimates, from the closed trades and
cash income events, the tax that would have been due. No tax table is built in: rates are
data supplied in the backtest configuration (e.g. the regressive income-tax table of a given
jurisdiction and period), so a change in law is a change in data, not in code.

Simplifications (stated in every estimate): gains are taxed per closed round-trip trade using
its holding period in calendar days; losses are not offset against gains; income events are
taxed at ``income_rate`` when it is given, otherwise not taxed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator


class TaxBracket(BaseModel):
    max_days: int | None = Field(None, ge=0, description="Holding period upper bound in calendar days (None = above)")
    rate: float = Field(..., ge=0, le=1)


class TaxModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str = Field("holding_period", pattern="^holding_period$")
    name: str = Field(..., max_length=200, description="Label and source of the rates, e.g. the law they come from")
    brackets: list[TaxBracket] = Field(..., min_length=1)
    applies_to: list[str] = Field(default_factory=lambda: ["fixed_income"],
                                  description="Asset classes the model applies to")
    income_rate: float | None = Field(None, ge=0, le=1, description="Rate on cash income events (coupons, dividends)")

    @model_validator(mode="after")
    def _ordered(self):
        bounds = [b.max_days for b in self.brackets]
        if bounds[-1] is not None:
            raise ValueError("the last bracket must have max_days = null (open-ended)")
        finite = [b for b in bounds[:-1] if b is not None]
        if len(finite) != len(bounds) - 1 or finite != sorted(finite):
            raise ValueError("brackets must be in increasing max_days, only the last one open-ended")
        return self


class TaxModel(ABC):
    @abstractmethod
    def estimate(self, trades: pd.DataFrame, events: pd.DataFrame | None, asset_classes: dict[str, str]) -> dict: ...


class NoTaxModel(TaxModel):
    def estimate(self, trades, events, asset_classes) -> dict:
        return {"model": "none", "note": "No tax model configured: all results are pre-tax."}


class HoldingPeriodTaxModel(TaxModel):
    def __init__(self, cfg: TaxModelConfig):
        self.cfg = cfg

    def rate(self, days: int) -> float:
        for b in self.cfg.brackets:
            if b.max_days is None or days <= b.max_days:
                return b.rate
        raise AssertionError("unreachable: last bracket is open-ended")

    def estimate(self, trades, events, asset_classes) -> dict:
        applies = set(self.cfg.applies_to)
        rows = []
        closed = trades[~trades["is_open"].astype(bool)] if len(trades) else trades
        for t in closed.itertuples():
            if asset_classes.get(t.symbol) not in applies or not t.pnl > 0:
                continue
            days = (pd.Timestamp(t.exit_ts) - pd.Timestamp(t.entry_ts)).days
            r = self.rate(days)
            rows.append({"symbol": t.symbol, "exit_ts": str(t.exit_ts), "holding_days": days, "gain": float(t.pnl),
                         "rate": r, "tax": float(t.pnl) * r})
        income_tax = 0.0
        if self.cfg.income_rate is not None and events is not None and len(events):
            inc = events[(events["type"] == "income") & events["symbol"].map(lambda s: asset_classes.get(s) in applies)]
            income_tax = float(inc["amount"].clip(lower=0).sum()) * self.cfg.income_rate
        return {"model": "holding_period", "name": self.cfg.name, "brackets": [b.model_dump() for b in self.cfg.brackets],
                "applies_to": sorted(applies), "tax_on_gains": sum(r["tax"] for r in rows), "tax_on_income": income_tax,
                "trades": rows,
                "note": "Estimate only; the equity curve is pre-tax. Per closed trade, losses not offset, "
                        "open positions not taxed."}


def build_tax_model(cfg: TaxModelConfig | None) -> TaxModel:
    return NoTaxModel() if cfg is None else HoldingPeriodTaxModel(cfg)
