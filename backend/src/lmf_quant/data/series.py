"""Scalar time series (macro indicators, rates, FX fixings) and their metadata.

A series is identified by (provider, source_id) and exposed to the rest of the platform under
a stable ``code`` (e.g. ``CDI``, ``IPCA``, ``FRED:DGS10``). Observations are stored as
published; conversions (percent -> decimal, annual -> per period, cross FX rates) happen when
the series is consumed and are recorded as transformations in the lineage.

Units (``unit``) drive how a rate series compounds:

* ``percent_per_business_day``   value/100 per business day (e.g. BCB CDI, Selic)
* ``percent_per_year_act360``    money-market annual rate: accrues value/100 x days/360
                                 between consecutive observations (e.g. SOFR, Fed Funds)
* ``percent_per_year``           annual yield, not an accrual rate (e.g. Treasury yields)
* ``percent_change``             period percentage change (e.g. monthly IPCA)
* ``index``                      index level (e.g. CPI)
* ``brl_per_unit`` / ``units_per_usd`` / ``units_per_eur``  FX quotes (``units_per_eur``: ECB euro
                                 reference rates, quote currency per 1 EUR)
* ``brl_per_mwh`` / ``MWmed``     power sector: R$ per MWh, average MW
* ``percent`` / ``level``        other levels
* ``return_decimal`` / ``return_percent``   return of a (factor) portfolio on the observation
                                 date (NEFIN: decimal; Kenneth French: percent)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum


class SeriesFrequency(StrEnum):
    DAILY = "D"
    WEEKLY = "W"
    MONTHLY = "M"
    QUARTERLY = "Q"
    ANNUAL = "A"
    IRREGULAR = "IRR"


ACCRUAL_UNITS = {"percent_per_business_day", "percent_per_year_act360"}
RETURN_UNITS = {"return_decimal": 1.0, "return_percent": 100.0}   # divisor to a decimal return


@dataclass(frozen=True)
class SeriesInfo:
    provider: str
    source_id: str
    code: str
    name: str
    unit: str
    frequency: SeriesFrequency
    currency: str | None = None
    country: str | None = None
    category: str = "other"  # rates | inflation | fx | activity | labor | credit | prices | energy | other
    description: str = ""
    notes: str = ""
    # Observation date vs. availability: e.g. IPCA of month M is published around day 10 of
    # M+1. Approximate, documented lag used to avoid look-ahead when a series feeds signals.
    publication_lag_days: int | None = None
    # True when each value refers to a period that starts at the observation date
    # (e.g. BCB TR carries a 'dataFim').
    period_based: bool = False
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["frequency"] = self.frequency.value
        return d

    @property
    def is_accrual_rate(self) -> bool:
        return self.unit in ACCRUAL_UNITS
