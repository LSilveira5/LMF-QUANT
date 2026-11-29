"""Annualization factor of a backtest, from the trading calendars of its listings.

* Only exchange calendars (B3, NYSE, LSE...): the factor of the bar frequency, unchanged
  (``Frequency.periods_per_year``: 252 trading days for daily bars, 52 weekly, 12 monthly).
* Any 24/7 listing (crypto): the backtest index then has a bar every calendar day (the union of
  sessions), so daily bars annualize with **365** (a calendar year; leap days are not special-cased,
  so a 366-day year carries one extra bar), weekly 52, monthly 12, intraday 365 x bars per 24 h.

The factor and its basis are recorded with every backtest (``data_snapshot.annualization``); views
and studies that re-annualize a stored backtest read it from there.
"""

from __future__ import annotations

from lmf_quant.core.enums import Frequency

CONTINUOUS = "24/7"
CALENDAR_DAYS_PER_YEAR = 365


def periods_per_year(frequency: Frequency, calendars: list[str | None]) -> tuple[float, str]:
    """(factor, basis) for a backtest whose listings follow ``calendars``."""
    continuous = any(c == CONTINUOUS for c in calendars)
    if not continuous:
        return frequency.periods_per_year, f"exchange sessions ({frequency.periods_per_year:g} {frequency.value} bars/year)"
    if frequency == Frequency.D1:
        ppy = float(CALENDAR_DAYS_PER_YEAR)
    elif frequency in (Frequency.W1, Frequency.MO1):
        ppy = frequency.periods_per_year
    else:
        ppy = CALENDAR_DAYS_PER_YEAR * 86400 / frequency.timedelta.total_seconds()
    mixed = not all(c == CONTINUOUS for c in calendars)
    return ppy, (f"24/7 calendar ({ppy:g} {frequency.value} bars/year)"
                 + (" - mixed with exchange-calendar listings, whose prices are carried over non-sessions"
                    if mixed else ""))


def stored_periods_per_year(backtest_config: dict, data_snapshot: dict | None) -> float:
    """Factor used by a stored backtest (older backtests: the frequency's factor)."""
    ann = (data_snapshot or {}).get("annualization") or {}
    return float(ann.get("periods_per_year") or Frequency(backtest_config["frequency"]).periods_per_year)
