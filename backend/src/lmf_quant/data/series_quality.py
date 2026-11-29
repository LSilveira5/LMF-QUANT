"""Quality of a scalar time series (a data-quality measure, not a financial metric).

* completeness: observed / expected periods between the first and last observation.
  Monthly/quarterly/annual: every calendar period is expected. Daily: weekdays are expected
  (no holiday calendar is applied to macro series, so daily completeness is a lower bound).
* freshness: days since the last observation vs. the grace period of the frequency.
* consistency: extreme moves in level series (robust z-score > 10), non-finite values.
* revisions: number of values changed by the provider after first download.

score (0-100, a summary for ranking datasets, not a statistical measure):
  100 x completeness (1 when not evaluated), minus 20 if stale, minus 2 per extreme move
  (at most 20); 0 when there is no data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date

import numpy as np
import pandas as pd

GRACE_DAYS = {"D": 7, "W": 14, "M": 62, "Q": 200, "A": 400, "IRR": 60}
_PERIOD = {"M": "M", "Q": "Q", "A": "Y"}


@dataclass
class SeriesQuality:
    observations: int
    first: str | None
    last: str | None
    completeness: float | None
    completeness_basis: str
    days_since_last: int | None
    fresh: bool | None
    extreme_moves: int
    revisions: int
    warnings: list[str]

    @property
    def score(self) -> float:
        if self.observations == 0:
            return 0.0
        base = 100.0 * (self.completeness if self.completeness is not None else 1.0)
        base -= 20.0 if self.fresh is False else 0.0
        base -= min(20.0, 2.0 * self.extreme_moves)
        return round(max(0.0, base), 1)

    def to_dict(self) -> dict:
        return {**asdict(self), "score": self.score}


def series_quality(values: pd.Series, frequency: str, unit: str, today: date, revisions: int = 0) -> SeriesQuality:
    warnings: list[str] = []
    n = len(values)
    if n == 0:
        return SeriesQuality(0, None, None, None, "no data", None, None, 0, revisions, ["DATA NOT AVAILABLE"])
    idx = pd.DatetimeIndex(values.index).tz_localize(None) if values.index.tz is not None else pd.DatetimeIndex(values.index)
    first, last = idx[0], idx[-1]
    if frequency in _PERIOD:
        periods = idx.to_period(_PERIOD[frequency])
        expected = len(pd.period_range(periods[0], periods[-1], freq=_PERIOD[frequency]))
        completeness = periods.nunique() / expected
        basis = "calendar periods"
    elif frequency == "D":
        expected = len(pd.bdate_range(first, last))
        completeness = min(1.0, n / expected) if expected else None
        basis = "weekdays (no holiday calendar: lower bound)"
    else:
        completeness, basis = None, "not evaluated"
    days = (pd.Timestamp(today) - last).days
    fresh = days <= GRACE_DAYS.get(frequency, 60)
    if not fresh:
        warnings.append(f"Last observation is {days} days old (stale for a {frequency} series).")
    extreme = 0
    if unit in ("index", "level", "brl_per_unit", "units_per_usd", "units_per_eur", "usd_billions") and n > 20:
        lr = np.log(values[values > 0]).diff().dropna()
        mad = float(np.median(np.abs(lr - np.median(lr)))) or 1e-12
        extreme = int((np.abs(lr - np.median(lr)) / (1.4826 * mad) > 10).sum())
        if extreme:
            warnings.append(f"{extreme} extreme move(s) (robust z > 10); please verify.")
    if revisions:
        warnings.append(f"{revisions} value(s) were revised by the provider after first download.")
    if completeness is not None and completeness < 0.95:
        warnings.append(f"Completeness {completeness:.1%} ({basis}).")
    return SeriesQuality(n, first.date().isoformat(), last.date().isoformat(), completeness, basis, days, fresh,
                         extreme, revisions, warnings)
