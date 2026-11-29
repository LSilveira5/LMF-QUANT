"""U.S. Bureau of Labor Statistics - Public Data API (no key), monthly macro series.

Endpoint (verified 2026-10-07): ``POST https://api.bls.gov/publicAPI/v2/timeseries/data/`` with JSON
``{"seriesid": [...], "startyear": "YYYY", "endyear": "YYYY"}``; answer ``{"status": "REQUEST_SUCCEEDED" | ...,
"message": [...], "Results": {"series": [{"seriesID", "data": [{"year", "period" ("M01".."M12"; "M13" = annual
average, ignored), "periodName", "value" ("-" = not available: dropped), "footnotes": [{"code": "P", ...}]}]}]}}``.
An unknown series answers REQUEST_SUCCEEDED with an empty ``data`` and the message "Series does not exist ...".
Without a registration key the API serves at most 10 years per request and a small daily quota (BLS API FAQ; the
FAQ page refused automated reading on 2026-10-07, so the exact quota is NOT verified here): windows are split into
10-year requests and the provider limits itself to 10 requests/minute.

Endpoint shape and parsing follow the OpenBB BLS connector (github.com/OpenBB-finance/OpenBB,
openbb_platform/providers/bls, Apache-2.0) as a reference; no OpenBB code or dependency is used.

Terms (CONFIRMED, read 2026-10-07): BLS "Public Data API Terms of Service" (last modified 2023-08-30),
https://www.bls.gov/developers/termsOfService.htm - no control over end use; cite the date the data were retrieved
and state that BLS cannot vouch for the data or analyses derived from them after retrieval; do not modify content
while citing BLS; access may be limited or blocked. U.S. government statistics.

Observation date = month START (``period_end`` = month end). Publication: CPI ~10-15 days after the month,
Employment Situation the first Friday after it (approximate ``publication_lag_days`` from the month start).
Preliminary values (footnote code ``P``) are revised later; ``series_revisions`` records it.
"""

from __future__ import annotations

import re
from datetime import date

import httpx
import pandas as pd

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, RateLimiter, SeriesCapability
from lmf_quant.data.series import SeriesFrequency as F
from lmf_quant.data.series import SeriesInfo

API_URL = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
TERMS_URL = "https://www.bls.gov/developers/termsOfService.htm"
DISCLAIMER = "BLS cannot vouch for the data or analyses derived from these data after the data have been retrieved."
_P = "bls"
_MAX_YEARS = 10
_ID = re.compile(r"^[A-Z0-9]{8,20}$")


def _s(sid, name, unit, category, lag, first, description, sa) -> SeriesInfo:
    return SeriesInfo(provider=_P, source_id=sid, code=f"BLS:{sid}", name=name, unit=unit, frequency=F.MONTHLY,
                      currency=None, country="US", category=category, description=description,
                      notes=f"{'Seasonally adjusted' if sa else 'Not seasonally adjusted'}. First observation {first}. "
                            "Preliminary values (footnote P) are revised.",
                      publication_lag_days=lag, period_based=True,
                      extra={"attribution": "U.S. Bureau of Labor Statistics", "disclaimer": DISCLAIMER,
                             "terms": TERMS_URL, "first_observation": first, "observation_date": "month start",
                             "verified": "2026-10-07"})


CATALOG: list[SeriesInfo] = [
    _s("CUUR0000SA0", "US CPI-U, all items, U.S. city average (NSA, 1982-84=100)", "index", "inflation", 45,
       "1913-01", "Consumer Price Index for All Urban Consumers, all items, not seasonally adjusted.", False),
    _s("CUSR0000SA0", "US CPI-U, all items, U.S. city average (SA, 1982-84=100)", "index", "inflation", 45,
       "1947-01", "Consumer Price Index for All Urban Consumers, all items, seasonally adjusted.", True),
    _s("LNS14000000", "US unemployment rate (CPS, SA)", "percent", "labor", 37, "1948-01",
       "Unemployment rate, 16 years and over, seasonally adjusted (Current Population Survey).", True),
    _s("CES0000000001", "US total nonfarm payroll employment (CES, SA, thousands)", "level", "labor", 37, "1939-01",
       "All employees, total nonfarm, thousands, seasonally adjusted (Current Employment Statistics).", True),
]


class BLSProvider(DataProvider):
    code = _P
    name = "U.S. Bureau of Labor Statistics (Public Data API)"

    def __init__(self, timeout: float = 60.0, rate_limit_per_minute: int = 10):
        self._timeout = timeout
        self._limiter = RateLimiter(rate_limit_per_minute)
        self._caps = ProviderCapabilities(
            series=SeriesCapability(supported=True), rate_limit_per_minute=rate_limit_per_minute,
            notes="US CPI and labour series. No key: 10 years per request, small daily quota. Cite retrieval date and "
                  "the BLS disclaimer (series metadata).")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def series_catalog(self) -> list[SeriesInfo]:
        return CATALOG

    def _post(self, payload: dict) -> httpx.Response:
        self._limiter.acquire()
        try:
            return httpx.post(API_URL, json=payload, timeout=self._timeout)
        except httpx.HTTPError as exc:
            raise ProviderError(f"BLS request failed: {exc}") from exc

    def _window(self, sid: str, y0: int, y1: int) -> tuple[list, list, int]:
        resp = self._post({"seriesid": [sid], "startyear": str(y0), "endyear": str(y1)})
        if resp.status_code != 200:
            raise ProviderError(f"BLS API returned HTTP {resp.status_code}: {resp.text[:160]}")
        try:
            body = resp.json()
        except ValueError as exc:
            raise ProviderError(f"BLS API: non-JSON answer: {resp.text[:120]!r}") from exc
        messages = " | ".join(map(str, body.get("message") or [])) if isinstance(body, dict) else ""
        if not isinstance(body, dict) or body.get("status") != "REQUEST_SUCCEEDED":
            raise ProviderError(f"BLS API: {body.get('status') if isinstance(body, dict) else body}: {messages[:200]}")
        if "does not exist" in messages:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: BLS series '{sid}' does not exist ({messages[:160]}).")
        try:
            (series,) = body["Results"]["series"]
            if series["seriesID"] != sid:
                raise ProviderError(f"BLS API: answer for {series['seriesID']}, expected {sid}.")
            rows = series["data"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError(f"BLS API: unexpected layout for {sid} ({exc!r}).") from exc
        dates, values, prelim = [], [], 0
        for r in rows:
            period = str(r.get("period", ""))
            if period == "M13":
                continue                                             # annual average: not a monthly observation
            if not re.fullmatch(r"M(0[1-9]|1[0-2])", period):
                raise ProviderError(f"BLS API: unsupported period '{period}' in {sid}.")
            raw = str(r.get("value", "")).strip()
            if raw in ("", "-"):
                continue                                             # not available: dropped, never filled
            try:
                values.append(float(raw.replace(",", "")))
            except ValueError as exc:
                raise ProviderError(f"BLS API: non-numeric value {raw!r} in {sid}.") from exc
            dates.append(pd.Timestamp(year=int(r["year"]), month=int(period[1:]), day=1))
            prelim += any(isinstance(f, dict) and f.get("code") == "P" for f in r.get("footnotes") or [])
        return dates, values, prelim

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        if not isinstance(source_id, str) or not _ID.match(source_id):
            raise DataUnavailableError(f"BLS series id '{source_id}' is not valid.")
        if end < start:
            raise DataUnavailableError("End date is before start date.")
        dates, values, prelim = [], [], 0
        for y0 in range(start.year, end.year + 1, _MAX_YEARS):
            d, v, p = self._window(source_id, y0, min(y0 + _MAX_YEARS - 1, end.year))
            dates += d
            values += v
            prelim += p
        out = pd.DataFrame({"value": values}, index=pd.DatetimeIndex(dates, name="date"))
        if out.index.duplicated().any():
            raise ProviderError(f"BLS API: duplicated period in {source_id}.")
        out = out.sort_index()
        out["period_end"] = [d + pd.offsets.MonthEnd(0) for d in out.index]
        out = out[(out.index >= pd.Timestamp(start)) & (out.index <= pd.Timestamp(end))]
        out.attrs.update({"provider": self.code, "series_id": source_id, "frequency": F.MONTHLY.value,
                          "calendar": "monthly (period start)", "preliminary_values": prelim,
                          "disclaimer": DISCLAIMER, "retrieved_note": "cite the retrieval date (BLS terms)"})
        return out
