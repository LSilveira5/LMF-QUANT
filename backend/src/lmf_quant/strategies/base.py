"""Strategy interface.

Contract
--------
* ``generate_signals(data)`` returns a DataFrame (index = bar timestamps, columns = symbols)
  whose value at row t may use ONLY information available at the close of bar t.
  Values: +1 long, 0 flat, -1 short, or any value in between for partial conviction.
* ``generate_positions(signals)`` turns signals into target portfolio weights (fraction of
  equity per symbol). The default splits capital equally across symbols.
* Strategies never shift signals for execution; the backtest engine applies the execution
  delay (signal at close T -> fill at T+1). Doing it in one place prevents look-ahead bias.
* Indicators are computed on the price basis chosen for the backtest (total-return
  adjusted by default), so ex-dividend price drops do not trigger false signals.

Adding a strategy: create a module in ``lmf_quant/strategies/``, subclass ``Strategy``,
define a pydantic ``Params`` model and decorate the class with ``@register``. Bump
``version`` whenever a change alters its signals.
"""

from __future__ import annotations

import hashlib
import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import InitVar, dataclass, field
from typing import Any, ClassVar

import pandas as pd
from pydantic import BaseModel, ConfigDict


class StrategyParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class MarketData:
    """Bars per symbol on a common, sorted index (the union of all symbols' sessions)."""

    bars: dict[str, pd.DataFrame]
    periods_per_year: float = 252.0  # annualization factor of the bar frequency
    risk_free: pd.Series | None = None  # per-bar risk-free return on the same index (allocators only)
    # point-in-time fundamentals and valuation multiples (fundamentals.view.FundamentalsView), given only to
    # strategies with ``uses_fundamentals``; the value for bar t must be asked with as_of = t's date
    fundamentals: Any = None
    # point-in-time series port (``data.service.PitSeriesPort``): ``code -> Series`` on the bar labels whose value at
    # bar t was PUBLISHED by t's decision instant (availability rule of the run). A CONSTRUCTOR argument only: it is
    # kept privately (``_series_source``, wrapped by ``truncate`` so that it never returns a label after the
    # truncation end) and is NOT a public attribute - the only door to its data is ``series(code)`` (audit L4b).
    series_source: InitVar[Callable[[str], pd.Series] | None] = None
    _series_source: Callable[[str], pd.Series] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self, series_source: Callable[[str], pd.Series] | None) -> None:
        object.__setattr__(self, "_series_source", series_source)

    def series(self, code: str) -> pd.Series:
        """The ONLY door to scalar series (macro, rates, COT...) for strategies, allocators and universes: values
        aligned point-in-time to ``index`` (never filled: NaN until something is published). Truncation-safe: a
        truncated MarketData returns the prefix (the value at t does not depend on anything after t)."""
        from lmf_quant.core.errors import DataUnavailableError

        if self._series_source is None:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: series '{code}' - this run provides no point-in-time "
                                       "series port (MarketData(series_source=...)).")
        s = self._series_source(code)
        missing = self.index[~self.index.isin(s.index)]
        if len(missing):
            raise ValueError(f"series '{code}': the port is not aligned to the bars ({len(missing)} bar label(s) "
                             f"missing, first {missing[0]}).")
        return s.reindex(self.index)

    @property
    def symbols(self) -> list[str]:
        return list(self.bars)

    def field(self, name: str) -> pd.DataFrame:
        return pd.DataFrame({s: b[name] for s, b in self.bars.items()})

    @property
    def close(self) -> pd.DataFrame:
        return self.field("close")

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.close.index

    def truncate(self, end: pd.Timestamp) -> MarketData:
        rf = self.risk_free.loc[:end] if self.risk_free is not None else None
        fund = self.fundamentals.truncate(end) if self.fundamentals is not None else None
        src = self._series_source
        # the port answers on the FULL bar index: the truncated view only ever sees labels <= end (lazy - a run that
        # reads no series never calls the port)
        cut = None if src is None else (lambda code: src(code).loc[:end])
        return MarketData({s: b.loc[:end] for s, b in self.bars.items()}, self.periods_per_year, rf, fund,
                          series_source=cut)


# The constructor argument is not an attribute: ``MarketData(...).series_source`` raises AttributeError instead of
# exposing the port (whose series cover the whole run, past any truncation). Data only through ``series(code)``.
del MarketData.series_source


class Strategy(ABC):
    code: ClassVar[str]
    name: ClassVar[str]
    version: ClassVar[str]
    description: ClassVar[str] = ""
    Params: ClassVar[type[StrategyParams]] = StrategyParams
    uses_fundamentals: ClassVar[bool] = False    # True: the runner provides MarketData.fundamentals

    def __init__(self, params: StrategyParams | dict | None = None):
        if isinstance(params, self.Params):
            self.params = params
        else:
            self.params = self.Params.model_validate(params or {})

    def warmup_bars(self) -> int:
        """Bars of history needed before the first valid signal."""
        return 0

    @abstractmethod
    def generate_signals(self, data: MarketData) -> pd.DataFrame: ...

    def generate_positions(self, signals: pd.DataFrame) -> pd.DataFrame:
        n = max(len(signals.columns), 1)
        return signals.clip(-1.0, 1.0) / n

    @classmethod
    def source_hash(cls) -> str:
        return hashlib.sha256(inspect.getsource(cls).encode()).hexdigest()

    @classmethod
    def describe(cls) -> dict:
        return {
            "code": cls.code,
            "name": cls.name,
            "version": cls.version,
            "description": cls.description,
            "param_schema": cls.Params.model_json_schema(),
            "source_hash": cls.source_hash(),
        }
