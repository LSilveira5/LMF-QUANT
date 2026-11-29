"""Federal Reserve Bank of New York - Markets Data API: reference rates straight from their administrator.

Endpoint (no key; verified 2026-10-07): ``https://markets.newyorkfed.org/api/rates/<group>/<rate>/search.json
?startDate=YYYY-MM-DD&endDate=YYYY-MM-DD`` -> ``{"refRates": [{"effectiveDate", "type", "percentRate",
"percentPercentile1/25/75/99", "volumeInBillions", ["targetRateFrom", "targetRateTo" (EFFR)], "revisionIndicator"},
...]}`` (newest first). A window without publications answers ``{"refRates": [ ]}``; the whole history comes in one
call (SOFR 2018-04-02.., EFFR 2000-07-03.., OBFR 2016-03-01.., TGCR/BGCR 2018-04-02..).

Terms (CONFIRMED, read 2026-10-07; "Terms of Use", last updated 6/9/2023, https://www.newyorkfed.org/privacy/termsofuse):
non-exclusive licence to use, copy and distribute Content "for your personal or business purposes"; access
"manually or through an automated process or device" without interfering with the website; download, store and use
in any format. Conditions: keep source identifiers; reference-rate data presented or distributed must carry the
notice "The [rate] is subject to the Terms of Use posted at newyorkfed.org..." and the disclaimer; modified content
must be labelled. SOFR and BGCR are calculated with data licensed to the New York Fed by DTCC Solutions LLC
(liability disclaimer in the terms). Values are stored unaltered here.

Publication (New York Fed reference-rate pages, read 2026-10-07): SOFR, BGCR and TGCR for business day t are
published at about 8:00 a.m. ET on the next business day; EFFR and OBFR at about 9:00 a.m. ET on the next business
day. SOFR/BGCR/TGCR may be revised at about 2:30 p.m. ET of the publication day (change > 1 bp); EFFR/OBFR may also
be revised. ``revisionIndicator`` ("r") marks revised values (counted in the frame attrs). Hence
``publication_lag_days=1``; ``MarketDataService.ensure_series`` never requests beyond ``today - 1`` and revisions are
caught by ``series_revisions`` when a window is downloaded again.
"""

from __future__ import annotations

import logging
from datetime import date

import httpx
import pandas as pd

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, RateLimiter, SeriesCapability
from lmf_quant.data.series import SeriesFrequency as F
from lmf_quant.data.series import SeriesInfo

log = logging.getLogger(__name__)

BASE_URL = "https://markets.newyorkfed.org/api/rates"
TERMS_URL = "https://www.newyorkfed.org/privacy/termsofuse"
_P = "nyfed"
_RATES = {   # source_id -> (path, name, first observation, publication time ET, description)
    "SOFR": ("secured/sofr", "Secured Overnight Financing Rate", "2018-04-02", "08:00",
             "Broad measure of the cost of borrowing cash overnight collateralized by Treasury securities "
             "(tri-party, GCF and FICC DVP bilateral repo); volume-weighted median."),
    "BGCR": ("secured/bgcr", "Broad General Collateral Rate", "2018-04-02", "08:00",
             "Overnight Treasury GC repo in tri-party and GCF repo; volume-weighted median."),
    "TGCR": ("secured/tgcr", "Tri-Party General Collateral Rate", "2018-04-02", "08:00",
             "Overnight Treasury GC repo in the tri-party market; volume-weighted median."),
    "EFFR": ("unsecured/effr", "Effective Federal Funds Rate", "2000-07-03", "09:00",
             "Volume-weighted median of overnight federal funds transactions (FR 2420)."),
    "OBFR": ("unsecured/obfr", "Overnight Bank Funding Rate", "2016-03-01", "09:00",
             "Volume-weighted median of overnight federal funds and Eurodollar transactions (FR 2420)."),
}
_DTCC = {"SOFR", "BGCR"}


def _notice(rate: str) -> str:
    return (f"The {rate} is subject to the Terms of Use posted at newyorkfed.org. The New York Fed is not responsible "
            f"for publication of the {rate} by this platform, does not sanction or endorse any part of it, and "
            "is not affiliated with it.")


def _info(sid: str) -> SeriesInfo:
    path, name, first, time_et, desc = _RATES[sid]
    notes = (f"Overnight money-market rate, ACT/360. Rate for business day t published ~{time_et} ET on the next "
             f"business day; may be revised the same day. First observation {first}. Values unaltered.")
    if sid in _DTCC:
        notes += " Calculated with data licensed to the New York Fed by DTCC Solutions LLC."
    return SeriesInfo(provider=_P, source_id=sid, code=f"NYFED:{sid}", name=f"{name} ({sid})",
                      unit="percent_per_year_act360", frequency=F.DAILY, currency="USD", country="US",
                      category="rates", description=desc, notes=notes, publication_lag_days=1,
                      extra={"attribution": "Federal Reserve Bank of New York", "notice": _notice(sid),
                             "terms": TERMS_URL, "endpoint": f"{BASE_URL}/{path}/search.json", "day_count": "ACT/360",
                             "release_time_et": time_et, "first_observation": first, "administrator": "FRBNY",
                             "verified": "2026-10-07"})


CATALOG: list[SeriesInfo] = [_info(s) for s in _RATES]


class NYFedProvider(DataProvider):
    code = _P
    name = "Federal Reserve Bank of New York (Markets Data API)"

    def __init__(self, timeout: float = 60.0, rate_limit_per_minute: int = 30):
        self._timeout = timeout
        self._limiter = RateLimiter(rate_limit_per_minute)
        self._caps = ProviderCapabilities(
            series=SeriesCapability(supported=True), rate_limit_per_minute=rate_limit_per_minute,
            notes="Reference rates from their administrator (SOFR, BGCR, TGCR, EFFR, OBFR). No key. Presentation must "
                  "carry the New York Fed notice (series metadata). Self-imposed limit (none documented).")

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
            raise ProviderError(f"New York Fed request failed: {exc}") from exc

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        if source_id not in _RATES:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: New York Fed rate '{source_id}' is not one of "
                                       f"{sorted(_RATES)}.")
        if end < start:
            raise DataUnavailableError("End date is before start date.")
        url = f"{BASE_URL}/{_RATES[source_id][0]}/search.json"
        resp = self._get(url, {"startDate": start.isoformat(), "endDate": end.isoformat()})
        if resp.status_code != 200:
            raise ProviderError(f"New York Fed API returned HTTP {resp.status_code} for {source_id}: {resp.text[:120]}")
        try:
            rows = resp.json()["refRates"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderError(f"New York Fed API: unexpected response for {source_id}: {resp.text[:120]!r}") from exc
        if not isinstance(rows, list):
            raise ProviderError(f"New York Fed API: 'refRates' is not a list for {source_id}.")
        dates, values, revised = [], [], 0
        for r in rows:
            if not isinstance(r, dict) or r.get("type") != source_id or "effectiveDate" not in r:
                raise ProviderError(f"New York Fed API: unexpected record for {source_id}: {str(r)[:120]}")
            v = r.get("percentRate")
            if v is None or v == "":
                continue                                              # not published: dropped, never filled
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ProviderError(f"New York Fed API: non-numeric percentRate {v!r} for {source_id}.")
            dates.append(pd.Timestamp(r["effectiveDate"]))
            values.append(float(v))
            revised += r.get("revisionIndicator") not in (None, "")
        out = pd.DataFrame({"value": values}, index=pd.DatetimeIndex(dates, name="date")).sort_index()
        if out.index.duplicated().any():
            raise ProviderError(f"New York Fed API: duplicated effectiveDate for {source_id}.")
        info = self.series_info(source_id)
        out.attrs.update({"provider": self.code, "series_id": source_id, "raw_unit": info.unit,
                          "frequency": info.frequency.value, "calendar": "source-defined", "source_url": url,
                          "revised_values": revised, "notice": info.extra["notice"]})
        return out
