"""Universe definitions (what may be held, and when).

Types
-----
* ``static``      the backtest's asset list, always eligible while it trades.
* ``dynamic``     candidates = the backtest's asset list; on each selection date the members are
                  the candidates that pass every filter, optionally ranked and cut (top / bottom N,
                  quantile q of k, long/short quantiles).
* ``membership``  members come from a stored membership set (an index composition or a custom
                  list imported with its dates and source), intersected with the asset list;
                  filters and ranking may still apply on top.

Criteria (all computed from data up to and including the selection bar; see universe/engine.py):

  price         last traded price (split adjustments of the provider undone), local currency
  adv           mean daily financial volume (traded price x volume, base currency) over ``window``
  presence      fraction of the last ``window`` sessions with a bar
  history       number of bars up to the date
  volatility    annualized std of returns (backtest price basis) over ``window``
  momentum      return from t-window to t-skip (backtest price basis)
  market_cap    point-in-time attribute ``market_cap``, or ``shares_outstanding`` x traded price
  dividend_yield  cash dividends with ex-date in the last ``window`` bars / price (provider units);
                not available for sources without corporate actions (e.g. COTAHIST)
  illiquidity   Amihud: mean of |return| / financial volume (per million) over days with volume
  book_to_market  attribute ``book_equity`` / market_cap
  roe           attributes ``net_income`` / ``book_equity``, else attribute ``roe``
  asset_class, exchange, currency, country   reference data of the asset; ``country`` is the LISTING country (rules_v10: the
                imported attribute ``listing_country`` only, point in time; up to rules_v9 the register's market)
  <other name>  any point-in-time attribute imported for the assets (e.g. ``sector``; ``domicile_country``, ``risk_country``,
                ``incorporation_country``: other country facts, ISO 3166-1 alpha-2, never the listing country)
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lmf_quant.factors.config import ScoreConfig
from lmf_quant.strategies.helpers import RebalanceFreq

NUMERIC = ("price", "adv", "presence", "history", "volatility", "momentum", "market_cap", "dividend_yield",
           "illiquidity", "book_to_market", "roe")
STATIC = ("asset_class", "exchange", "currency", "country")
WINDOWED = ("adv", "presence", "volatility", "momentum", "dividend_yield", "illiquidity")


class Filter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    criterion: str = Field(..., min_length=1, max_length=40)
    op: Literal[">=", "<=", ">", "<", "in", "not_in"]
    value: float | list[str]
    window: int | None = Field(None, ge=2, le=2520, description="bars, for adv / presence / volatility / momentum")
    skip: int = Field(0, ge=0, le=252, description="momentum only: most recent bars left out")

    @model_validator(mode="after")
    def _check(self):
        self.criterion = self.criterion.lower()
        if self.op in ("in", "not_in"):
            if not isinstance(self.value, list) or not self.value:
                raise ValueError(f"{self.criterion}: '{self.op}' needs a non-empty list of values")
            if self.criterion in NUMERIC:
                raise ValueError(f"{self.criterion} is numeric; use >=, <=, > or <")
        elif not isinstance(self.value, (int, float)):
            raise ValueError(f"{self.criterion}: '{self.op}' needs a number")
        if self.criterion in STATIC and self.op not in ("in", "not_in"):
            raise ValueError(f"{self.criterion} is categorical; use 'in' or 'not_in'")
        _window_rule(self.criterion, self.window, self.skip)
        return self


class Ranking(BaseModel):
    """Order the eligible assets by a numeric criterion and keep a slice of them."""

    model_config = ConfigDict(extra="forbid")
    criterion: str = Field(..., min_length=1, max_length=40)
    window: int | None = Field(None, ge=2, le=2520)
    skip: int = Field(0, ge=0, le=252)
    descending: bool = Field(True, description="True: the highest values rank first")
    select: Literal["top", "bottom", "quantile", "long_short"]
    n: int | None = Field(None, ge=1, le=1000, description="top / bottom: number of assets")
    quantiles: int | None = Field(None, ge=2, le=20, description="quantile / long_short: number of groups")
    quantile: int | None = Field(None, ge=1, le=20, description="quantile: group kept (1 = first in rank order)")
    score: ScoreConfig | None = Field(None, description="criterion 'score': multi-factor score (factors/)")

    @model_validator(mode="after")
    def _check(self):
        self.criterion = self.criterion.lower()
        if self.criterion in STATIC:
            raise ValueError("ranking needs a numeric criterion")
        if self.criterion == "score":
            if self.score is None:
                raise ValueError("criterion 'score' needs a score configuration")
            if self.window is not None or self.skip:
                raise ValueError("window / skip are set per factor inside the score")
        elif self.score is not None:
            raise ValueError("score applies to criterion 'score' only")
        else:
            _window_rule(self.criterion, self.window, self.skip)
        if self.select in ("top", "bottom") and self.n is None:
            raise ValueError(f"select '{self.select}' needs n")
        if self.select in ("quantile", "long_short") and self.quantiles is None:
            raise ValueError(f"select '{self.select}' needs quantiles")
        if self.select == "quantile" and (self.quantile is None or self.quantile > self.quantiles):
            raise ValueError("select 'quantile' needs quantile between 1 and quantiles")
        return self


def _window_rule(criterion: str, window: int | None, skip: int) -> None:
    if criterion in WINDOWED and window is None:
        raise ValueError(f"{criterion} needs a window (bars)")
    if criterion not in WINDOWED and window is not None:
        raise ValueError(f"window does not apply to {criterion}")
    if skip and criterion != "momentum":
        raise ValueError("skip applies to momentum only")
    if criterion == "momentum" and window is not None and skip >= window:
        raise ValueError("momentum: skip must be smaller than window")


class UniverseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["static", "dynamic", "membership"] = "dynamic"
    membership_set: str | None = Field(None, max_length=40, description="membership: stored set code (e.g. IBOV)")
    rebalance: RebalanceFreq = Field("M", description="selection dates: first bar of each D / W / M / Q period")
    filters: list[Filter] = Field(default_factory=list, max_length=20)
    ranking: Ranking | None = None
    stale_bars: int = Field(5, ge=1, le=60, description="an asset without a bar in this many sessions is not "
                                                          "trading and cannot be selected")

    @model_validator(mode="after")
    def _check(self):
        if self.type == "membership":
            if not self.membership_set:
                raise ValueError("type 'membership' needs membership_set")
            self.membership_set = self.membership_set.upper()
        elif self.membership_set:
            raise ValueError("membership_set applies to type 'membership' only")
        if self.type == "static" and (self.filters or self.ranking):
            raise ValueError("a static universe has no filters or ranking (use type 'dynamic')")
        return self

    def max_window(self) -> int:
        """Longest look-back (bars) any criterion needs: the warm-up the runner must load."""
        ws = [f.window or 0 for f in self.filters] + ([self.ranking.window or 0] if self.ranking else [])
        if self.ranking is not None and self.ranking.score is not None:
            ws.append(self.ranking.score.max_window())
        return max(ws, default=0)
