"""How a strategy receives the RAW bars (B4.1.1, decision D3, review H8): ``RawPanelStrategy`` and ``RawMarketData``.

The runner hands every strategy a ``MarketData`` whose columns are forward-filled over the union index of the run's
listings (``backtest/runner.py``, ``prepare``). That is kept bit for bit for the 9 existing strategies (their identity and
every stored number depend on it). A strategy that subclasses ``RawPanelStrategy`` gets instead a ``RawMarketData``: the SAME
``MarketData`` (same ``bars`` objects, same ``periods_per_year``, ``risk_free``, fundamentals and point-in-time series port)
plus ``raw``: a ``RawPanels`` of the same frames, NOT forward-filled.

What ``raw`` carries
--------------------
* Price basis and currency: exactly those of ``MarketData.bars`` - the frame of each listing the runner builds before its
  forward fill (price adjustment of the run, base-currency conversion at the valuation fixing, rules_v8 gross signal basis
  where it applies). The only difference from ``MarketData`` is the fill: ``raw.field(f)[t, s]`` equals the listing's own
  value at ``t``, NaN where it has none (``+/-inf`` becomes NaN, ``RawPanels``) - with the one exception below (volume).
* High / low of a listing in another currency: converted like every price field of the frame, so under ``instant_v1`` the
  high is multiplied by the larger and the low by the smaller of the open and close fixings (``_to_base_instant``): the
  base-currency high/low are an ENVELOPE of the local range over the FX move between the two fixings, not prices traded
  in the base currency. Indicators that read the range (TRUE_RANGE, ATR, STOCHASTIC, DONCHIAN) include that FX move.
* Volume: the listing's share volume as served (consistent with its prices: provider-adjusted, or split-adjusted with the
  canonical bars where the run builds them), never converted. A volume the data layer marks as NOT RECORDED - the 0 served
  on a CLOSE-ONLY stretch, a backfilled span - is NaN, on exactly the bars ``universe_inputs`` treats as unknown volume
  (``BacktestRunner._volume_not_recorded``, same rule): a volume indicator restarts after it instead of reading a zero.
  ``MarketData`` keeps the served 0. Any other served 0 is a real zero (no trade).
* Index and columns: those of ``MarketData`` (the union of the listings' bar labels; the symbols in the same order).
* ``present[t, s]``: the label ``t`` is a row of listing ``s``'s own series as the run loaded it (a bar it delivered, even if
  its values are NaN). A label that exists only because ANOTHER listing has a bar there - a weekend or holiday of an
  exchange listing in a portfolio with a 24/7 listing, an exchange holiday of one market and not the other, a day before
  the listing's first bar or after its last - is ``present`` False and NaN.

Mixed calendars (the rule)
--------------------------
An indicator counts its window on the listing's OWN bars: a non-present label is skipped (it is in no window and its output
is NaN, never a carried value); a present row with a NaN input is a missing bar and the indicator restarts after it
(``panels`` module notes, docs/INDICATORS.md). So a 20-bar average of an exchange listing in a portfolio with a 24/7 listing
is the average of its last 20 sessions, and its value on a Saturday is NaN; what the strategy does on a label where an
asset has no value is the strategy's decision (``MarketData`` still offers the forward-filled view for that).

Unserved sessions are SKIPPED, not missing (on this route)
---------------------------------------------------------
A session with no row in the listing's series (the provider omitted it, or the data layer did not serve the bar - a bar
with no valid price is not served as a row) is ``present`` False: the indicator does NOT restart there; its windows (and
returns) span the hole as if the session did not exist. Only a served row with a NaN input restarts it. The run's
data-quality warnings state such missing sessions. Why the runner does not mark calendar sessions as present although it
knows the calendars: a session label is in the run's index only if SOME listing of the run has a bar there, so the hole of
a listing could be seen only when another listing traded that day - its indicator would then depend on which other assets
are in the portfolio. Inserting every calendar session into the index instead would change the engine's bar clock and
every existing run. With ``present`` = the listing's own rows, its own-bar column is the same alone or in any portfolio.

Not a look-ahead channel
------------------------
``raw`` is built from the frames ``MarketData.bars`` is forward-filled from, on the same index: at every label it holds a
subset of what ``MarketData`` holds (the value itself or NaN, where ``MarketData`` holds the last value at or before the
label). ``RawMarketData.truncate(end)`` truncates both views at the same label, and construction refuses panels whose index
or symbols differ from the bars'. Snapshot replay rebuilds the same frames from the recorded data, so the same panels.

Identity
--------
The runner gives ``RawMarketData`` only to an INSTANCE of ``RawPanelStrategy`` (never on a flag a class could set without
it). This class refers to ``RawMarketData`` and ``RawPanels`` statically, so the implementation identity of every strategy
that receives raw panels contains how they are built (``RawMarketData.attach``) and read; the 9 existing strategies do not
import this module and their identity is unchanged (``strategies.identity`` needs no ``INJECTED`` entry for it).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from lmf_quant.core.errors import ValidationError
from lmf_quant.strategies.base import MarketData, Strategy
from lmf_quant.strategies.indicators.panels import FIELDS, RawPanels


@dataclass(frozen=True)
class RawMarketData(MarketData):
    """``MarketData`` (forward-filled, unchanged) plus ``raw``: the same frames, not forward-filled (module notes)."""

    raw: RawPanels | None = field(default=None, compare=False, repr=False)

    def __post_init__(self, series_source) -> None:
        super().__post_init__(series_source)
        raw = self.raw
        if not isinstance(raw, RawPanels):
            raise TypeError("RawMarketData.raw: a RawPanels is required")
        if not raw.index.equals(self.index) or list(raw.columns) != self.symbols:
            raise ValueError("RawMarketData: the raw panels must have exactly the index and the symbols of the bars "
                             "(a truncated MarketData with untruncated panels, or panels of other listings)")

    @classmethod
    def attach(cls, md: MarketData, frames: Mapping[str, pd.DataFrame],
               volume_unknown: Mapping[str, pd.Index] | None = None) -> RawMarketData:
        """``md`` with the raw panels of ``frames`` (symbol -> the listing's frame BEFORE the forward fill, on its own bar
        labels). ``md`` itself is not copied: the strategy's ``bars`` are the very objects the runner built.
        ``volume_unknown`` (symbol -> bar labels): bars whose volume the data layer marks as NOT RECORDED (served as 0 on a
        close-only stretch, or a backfilled span): their volume is NaN in the panels (a missing value, never a zero)."""
        index = md.index
        if list(frames) != md.symbols:
            raise ValueError("RawMarketData.attach: the frames must be those of the bars' symbols, in the same order")
        unknown = dict(volume_unknown or {})
        if not set(unknown) <= set(frames):
            raise ValueError("RawMarketData.attach: volume_unknown names a symbol that is not in the bars")
        panels: dict[str, dict[str, pd.Series]] = {f: {} for f in FIELDS}
        present: dict[str, np.ndarray] = {}
        for sym, frame in frames.items():
            own = frame.index
            if not own.is_unique or not own.isin(index).all():
                raise ValueError(f"RawMarketData.attach: {sym}: its bar labels must be unique and inside the bars' index")
            g = frame.reindex(index)                       # NaN where the listing has no row: NEVER filled
            present[sym] = np.asarray(index.isin(own), dtype=bool)
            for f in FIELDS:
                panels[f][sym] = (g[f].astype("float64") if f in g.columns
                                  else pd.Series(np.nan, index=index, dtype="float64"))
            if sym in unknown:                             # not recorded: NaN, so a volume window restarts after it
                panels["volume"][sym] = panels["volume"][sym].mask(index.isin(unknown[sym]))
        raw = RawPanels(**{f: pd.DataFrame(panels[f], index=index) for f in FIELDS},
                        present=pd.DataFrame(present, index=index))
        return cls(md.bars, md.periods_per_year, md.risk_free, md.fundamentals,
                   series_source=md._series_source, raw=raw)

    def truncate(self, end: pd.Timestamp) -> RawMarketData:
        cut = MarketData.truncate(self, end)
        return RawMarketData(cut.bars, cut.periods_per_year, cut.risk_free, cut.fundamentals,
                             series_source=cut._series_source, raw=self.raw.truncate(end))


class RawPanelStrategy(Strategy):
    """Base of a strategy that reads raw panels (module notes). ``generate_signals(data)`` receives a ``RawMarketData``;
    ``raw_panels(data)`` is the door to the panels and refuses a forward-filled ``MarketData`` (a path that did not build
    them) instead of letting the strategy run on filled data."""

    @staticmethod
    def raw_panels(data: MarketData) -> RawPanels:
        if not isinstance(data, RawMarketData):
            raise ValidationError("This strategy reads raw (not forward-filled) bars, and was given a forward-filled "
                                  "MarketData only: run it through BacktestRunner.prepare, which builds RawMarketData.")
        return data.raw
