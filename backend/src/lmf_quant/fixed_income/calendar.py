"""Brazilian business-day calendars for fixed income.

National holidays (Lei 662/1949, 6.802/1980, 10.607/2002 and Lei 14.759/2023 for 20 November)
are computed by rule: fixed-date holidays plus the Easter-based Carnival (Monday and Tuesday),
Good Friday and Corpus Christi.

Point-in-time: a calendar must be the one KNOWN at the valuation date. 20 November became a
national holiday by Lei 14.759, published 2023-12-21; official Tesouro Direto prices computed
before 2023-12-22 count 20 November as a business day even for future years. Using today's
calendar for past valuations shifts the day count by one per affected year (verified against
official Tesouro Direto unit prices).

Settlement for Tesouro Direto quotes follows the B3 calendar (which also closes on São Paulo
holidays): D+1 up to 2021-09-10 and D+0 from 2021-09-13. The switch date was INFERRED from the
official Tesouro Direto price/rate history (99.4% of LTN prices since 2004 reproduced within
R$0.02); no normative source was consulted.
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

import numpy as np
from dateutil.easter import easter

NOV20_LAW_EFFECTIVE = date(2023, 12, 22)
TD_SAME_DAY_SETTLEMENT = date(2021, 9, 13)
_FIXED = [(1, 1), (4, 21), (5, 1), (9, 7), (10, 12), (11, 2), (11, 15), (12, 25)]
_RANGE = (1990, 2100)


def national_holidays(year: int, as_of: date | None = None) -> set[date]:
    e = easter(year)
    hs = {date(year, m, d) for m, d in _FIXED}
    hs |= {e - timedelta(days=48), e - timedelta(days=47), e - timedelta(days=2), e + timedelta(days=60)}
    if year >= 2024 and (as_of is None or as_of >= NOV20_LAW_EFFECTIVE):
        hs.add(date(year, 11, 20))
    return hs


@lru_cache(maxsize=4)
def _business_days(with_nov20: bool) -> np.ndarray:
    as_of = NOV20_LAW_EFFECTIVE if with_nov20 else date(2000, 1, 1)
    hol = set().union(*(national_holidays(y, as_of) for y in range(*_RANGE)))
    d = np.arange(np.datetime64(f"{_RANGE[0]}-01-01"), np.datetime64(f"{_RANGE[1]}-01-01"), dtype="datetime64[D]")
    weekday = (d.astype("int64") + 3) % 7  # 1970-01-01 was a Thursday -> Monday = 0
    mask = weekday < 5
    days = d[mask]
    hol_arr = np.array(sorted(hol), dtype="datetime64[D]")
    return days[~np.isin(days, hol_arr)]


class BrazilCalendar:
    """National calendar as known on ``as_of`` (None = current legislation)."""

    def __init__(self, as_of: date | None = None):
        self.as_of = as_of
        self._bd = _business_days(as_of is None or as_of >= NOV20_LAW_EFFECTIVE)

    def is_business_day(self, d: date) -> bool:
        i = np.searchsorted(self._bd, np.datetime64(d))
        return i < len(self._bd) and self._bd[i] == np.datetime64(d)

    def business_days(self, start: date, end: date) -> int:
        """Business days in [start, end) - the 'du' of Brazilian fixed income."""
        return int(np.searchsorted(self._bd, np.datetime64(end)) - np.searchsorted(self._bd, np.datetime64(start)))

    def adjust_following(self, d: date) -> date:
        i = np.searchsorted(self._bd, np.datetime64(d))
        return self._bd[i].astype(object)

    def add_business_days(self, d: date, n: int) -> date:
        i = np.searchsorted(self._bd, np.datetime64(d))
        if not self.is_business_day(d) and n > 0:
            n -= 1
        return self._bd[i + n].astype(object)


def tesouro_settlement(base: date) -> date:
    """Settlement date of a Tesouro Direto quote dated ``base`` (see module notes)."""
    if base >= TD_SAME_DAY_SETTLEMENT:
        return base
    import exchange_calendars as xc

    cal = xc.get_calendar("BVMF", start="2000-01-01")
    nxt = cal.sessions[cal.sessions.searchsorted(np.datetime64(base), side="right")]
    return nxt.date()
