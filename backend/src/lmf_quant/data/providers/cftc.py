"""CFTC Commitments of Traders (COT) - weekly positions in futures, from the CFTC Public Reporting Environment.

Source (Socrata SODA API, no key; verified 2026-10-07): ``https://publicreporting.cftc.gov/resource/<dataset>.json``
with SoQL ``$where`` / ``$select`` / ``$order`` / ``$limit``. Dataset used: ``6dca-aqww`` "Legacy - Futures Only"
(one row per contract market and report date; columns ``cftc_contract_market_code``, ``report_date_as_yyyy_mm_dd``,
``open_interest_all``, ``noncomm_positions_long_all``, ``noncomm_positions_short_all``, ... all as strings). An
empty result is ``[]``.

``source_id`` = ``<dataset>/<contract market code>/<column>``, e.g. ``6dca-aqww/088691/open_interest_all``. Values
are the published position counts (contracts), never netted or otherwise derived here.

Terms (CONFIRMED, read 2026-10-07): CFTC Web Policy, https://www.cftc.gov/webpolicy/index.htm - "Government
information at the CFTC website is in the public domain"; it may be freely distributed and copied; acknowledgement
of the CFTC is requested. (The portal is hosted on Socrata/Tyler; the data are CFTC government information.)

Availability (point in time). The observation date is the report "as of" date (normally a Tuesday, positions at
the close). CFTC "About the COT Reports" / "Release Schedule" (read 2026-10-07): the reports are released at
3:30 p.m. ET, usually on the Friday of the same week; federal holidays may delay the release by one or two days
(2026 schedule: some releases on the following Monday, 6 days after the Tuesday). The API carries NO release
date and the CFTC keeps no list of historical release dates (only ~13 months of schedule). Conservative documented
rule: ``publication_lag_days = 6`` (as-of date + 6 calendar days covers Friday and holiday-delayed Monday
releases). Extraordinary delays (outside the published schedule) are not covered. Early history (1986-1990s) has
bi-weekly and non-Tuesday as-of dates. Revisions: the CFTC corrects published data (FAQ "Corrected Data");
``series_revisions`` detects them when a window is downloaded again.

Socrata throttles anonymous requests (no app token used); the client limits itself to 30 requests/minute.
"""

from __future__ import annotations

import logging
import re
from datetime import date

import httpx
import pandas as pd

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, RateLimiter, SeriesCapability
from lmf_quant.data.series import SeriesFrequency as F
from lmf_quant.data.series import SeriesInfo

log = logging.getLogger(__name__)

BASE_URL = "https://publicreporting.cftc.gov/resource"
TERMS_URL = "https://www.cftc.gov/webpolicy/index.htm"
LEGACY_FO = "6dca-aqww"
_P = "cftc"
_DATE = "report_date_as_yyyy_mm_dd"
_CODE = "cftc_contract_market_code"
_ID = re.compile(r"^[a-z0-9]{4}-[a-z0-9]{4}/[0-9A-Z]{5,6}/[a-z0-9_]+$")
_FIELDS = {  # column -> (alias in the code, label)
    "open_interest_all": ("OI", "open interest, all"),
    "noncomm_positions_long_all": ("NONCOMM_LONG", "non-commercial long positions, all"),
    "noncomm_positions_short_all": ("NONCOMM_SHORT", "non-commercial short positions, all"),
}
_MARKETS = {  # contract market code -> (label, first as-of date in the dataset at verification)
    "088691": ("Gold - COMEX", "1986-01-15"),
    "067651": ("Crude oil, light sweet (WTI) - NYMEX", "1986-01-15"),
    "13874A": ("E-mini S&P 500 - CME", "1997-09-16"),
    "043602": ("10-year U.S. Treasury notes - CBOT", "1986-01-15"),
    "102741": ("Brazilian real - CME", "1995-11-21"),
}


def _info(market: str, column: str) -> SeriesInfo:
    alias, label = _FIELDS[column]
    name, first = _MARKETS[market]
    return SeriesInfo(
        provider=_P, source_id=f"{LEGACY_FO}/{market}/{column}", code=f"CFTC:{market}.{alias}",
        name=f"COT legacy futures-only: {name}, {label}", unit="contracts", frequency=F.WEEKLY, country="US",
        category="positioning", description=f"CFTC Commitments of Traders, Legacy futures-only report, contract market "
                                            f"{market} ({name}): {label}, as of the report date (normally Tuesday).",
        notes=f"Observation date = report as-of date. Released ~3:30 pm ET usually the Friday after; holidays delay "
              f"it (conservative lag 6 days; API has no release date). First as-of date {first}.",
        publication_lag_days=6,
        extra={"attribution": "U.S. Commodity Futures Trading Commission (CFTC)", "terms": TERMS_URL,
               "dataset": LEGACY_FO, "contract_market_code": market, "column": column, "first_observation": first,
               "release_time_et": "15:30", "availability_rule": "as_of + 6 calendar days (conservative)",
               "verified": "2026-10-07"})


CATALOG: list[SeriesInfo] = [_info(m, c) for m in _MARKETS for c in _FIELDS]


class CFTCProvider(DataProvider):
    code = _P
    name = "CFTC Commitments of Traders (Public Reporting Environment)"

    def __init__(self, timeout: float = 120.0, rate_limit_per_minute: int = 30):
        self._timeout = timeout
        self._limiter = RateLimiter(rate_limit_per_minute)
        self._caps = ProviderCapabilities(
            series=SeriesCapability(supported=True), rate_limit_per_minute=rate_limit_per_minute,
            notes="Weekly COT positions (public domain, cite the CFTC). Observation = as-of Tuesday; available only "
                  "after the Friday 3:30 pm ET release (publication_lag_days=6, conservative). Not prices.")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def series_catalog(self) -> list[SeriesInfo]:
        return CATALOG

    def _get(self, url: str, params: dict) -> httpx.Response:
        self._limiter.acquire()
        try:
            return httpx.get(url, params=params, timeout=self._timeout, follow_redirects=True)
        except httpx.HTTPError as exc:
            raise ProviderError(f"CFTC request failed: {exc}") from exc

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        if not isinstance(source_id, str) or not _ID.match(source_id):
            raise DataUnavailableError(f"CFTC series id '{source_id}' must be '<dataset>/<contract code>/<column>'.")
        dataset, market, column = source_id.split("/")
        if end < start:
            raise DataUnavailableError("End date is before start date.")
        url = f"{BASE_URL}/{dataset}.json"
        params = {"$select": f"{_DATE},{column}",
                  "$where": f"{_CODE}='{market}' AND {_DATE} between '{start.isoformat()}T00:00:00' "
                            f"and '{end.isoformat()}T00:00:00'",
                  "$order": _DATE, "$limit": "50000"}
        resp = self._get(url, params)
        if resp.status_code != 200:
            raise ProviderError(f"CFTC API returned HTTP {resp.status_code} for {source_id}: {resp.text[:160]}")
        try:
            rows = resp.json()
        except ValueError as exc:
            raise ProviderError(f"CFTC API: unexpected response for {source_id}: {resp.text[:120]!r}") from exc
        if not isinstance(rows, list):
            raise ProviderError(f"CFTC API: unexpected response for {source_id}: {str(rows)[:120]}")
        if len(rows) >= 50000:
            raise ProviderError(f"CFTC API: result limit reached for {source_id}; split the window.")
        dates, values = [], []
        for r in rows:
            if not isinstance(r, dict) or _DATE not in r:
                raise ProviderError(f"CFTC API: unexpected record for {source_id}: {str(r)[:120]}")
            raw = r.get(column)
            if raw is None or str(raw).strip() == "":
                continue                                              # not published: dropped, never filled
            try:
                values.append(float(raw))
            except (TypeError, ValueError) as exc:
                raise ProviderError(f"CFTC API: non-numeric {column} {raw!r} for {source_id}.") from exc
            dates.append(pd.Timestamp(str(r[_DATE])[:10]))
        out = pd.DataFrame({"value": values}, index=pd.DatetimeIndex(dates, name="date")).sort_index()
        if out.index.duplicated().any():
            raise ProviderError(f"CFTC API: duplicated report date for {source_id}.")
        info = self.series_info(source_id)
        out.attrs.update({"provider": self.code, "series_id": source_id, "raw_unit": info.unit if info else None,
                          "frequency": F.WEEKLY.value, "calendar": "report as-of dates", "source_url": url,
                          "availability_rule": "as_of + 6 calendar days (conservative; release date not in the API)"})
        return out
