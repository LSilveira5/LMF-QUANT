"""Read-through cache over MarketDataService for studies that run many backtests.

A request for [start, end] is served as a slice of a previously loaded wider range, which is
exactly what the database would return for that range. Each backtest in a study therefore
sees the same data as a standalone run with the same configuration.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from lmf_quant.core.enums import Frequency
from lmf_quant.data.service import MarketDataService, _utc
from lmf_quant.database.models import Asset


class CachedMarketData:
    def __init__(self, service: MarketDataService):
        self._svc = service
        self._bars: dict[tuple[int, str], tuple[date, date, pd.DataFrame]] = {}
        self._rates: dict = {}

    def __getattr__(self, name):  # everything else goes to the real service
        return getattr(self._svc, name)

    def get_bars(self, asset: Asset, frequency: Frequency, start: date, end: date,
                 suspension_calendars: frozenset[str] | None = None,
                 closure_calendars: frozenset[str] | None = None, **rules) -> pd.DataFrame:
        # symbol: an alias may pin another source; the suspension rule changes the served bars, so it is in the key
        # (rules_v8: ``alias_complement`` too - only passed when not the default, so older keys are unchanged)
        key = (asset.id, asset.symbol, frequency.value, suspension_calendars, closure_calendars,
               *sorted(rules.items()))
        hit = self._bars.get(key)
        if hit is None or not (hit[0] <= start and hit[1] >= end):
            lo = min(start, hit[0]) if hit else start
            hi = max(end, hit[1]) if hit else end
            self._bars[key] = (lo, hi, self._svc.get_bars(asset, frequency, lo, hi,
                                                          suspension_calendars=suspension_calendars,
                                                          closure_calendars=closure_calendars, **rules))
        bars = self._bars[key][2]
        sliced = bars[(bars.index >= _utc(start)) & (bars.index <= _utc(end, True))]
        return sliced.copy()

    def rate_growth(self, code: str, start: date, end: date) -> pd.Series:
        return self._memo("growth", code, start, end, self._svc.rate_growth)

    def benchmark_growth(self, code: str, start: date, end: date):
        return self._memo("bench", code, start, end, self._svc.benchmark_growth)

    def series_pit(self, code: str, instants, rule: str, strictly_before: bool = False, start: date | None = None,
                   ensure: bool = True, publication=None):
        """``MarketDataService.series_pit`` memoised per (code, RULE, strictly_before, start, instants): a
        by_date_v0 and an instant_v1 alignment of the same series never share an entry in one process. The
        accrual / benchmark entries above stay rule-free (they are outside the availability rule)."""
        idx = pd.DatetimeIndex(instants)
        pub = None if publication is None else repr(sorted(publication.record().items()))
        key = ("pit", code.upper(), rule, bool(strictly_before), start, str(idx.tz), idx.asi8.tobytes(), pub)
        if key not in self._rates:
            extra = {"publication": publication} if publication is not None else {}
            self._rates[key] = self._svc.series_pit(code, idx, rule, strictly_before, start, ensure, **extra)
        values, info = self._rates[key]
        return values.copy(), dict(info)

    def _memo(self, kind, code, start, end, fn):
        key = (kind, code, start, end)
        if key not in self._rates:
            self._rates[key] = fn(code, start, end)
        hit = self._rates[key]       # copies, like the siblings: one cell must not change what the next reads
        if isinstance(hit, tuple):
            return tuple(x.copy() if hasattr(x, "copy") else x for x in hit)
        return hit.copy() if hasattr(hit, "copy") else hit

    def daily_rate(self, code: str, start: date, end: date) -> pd.Series:
        hit = self._rates.get(code)
        if hit is None or not (hit[0] <= start and hit[1] >= end):
            lo = min(start, hit[0]) if hit else start
            hi = max(end, hit[1]) if hit else end
            self._rates[code] = (lo, hi, self._svc.daily_rate(code, lo, hi))
        s = self._rates[code][2]
        idx = s.index
        return s[(idx >= pd.Timestamp(start, tz="UTC")) & (idx <= pd.Timestamp(end, tz="UTC"))].copy()

    def warm(self, assets: list[Asset], frequency: Frequency, start: date, end: date,
             suspension_calendars: frozenset[str] | None = None,
             closure_calendars: frozenset[str] | None = None, **rules) -> None:
        """Pre-load under the SAME key the runs will ask with (their execution rules' suspension / closure calendars): a warm under
        another key would not be a hit and a later narrower request could fail where a wide hit served an empty slice."""
        for a in assets:
            self.get_bars(a, frequency, start, end, suspension_calendars=suspension_calendars,
                          closure_calendars=closure_calendars, **rules)
