"""Bank of Japan - "BOJ Time-Series Data Search" API (no key). Macro/money-market series only.

Endpoint (API manual, 2026-02-18; verified 2026-10-07): ``https://www.stat-search.boj.or.jp/api/v1/getDataCode
?format=json&lang=en&db=<DB>&code=<series code>&startDate=<YYYYMM>&endDate=<YYYYMM>`` (monthly/weekly/daily series
take YYYYMM bounds: whole months are requested and the observations are filtered to [start, end]). JSON:
``STATUS``, ``MESSAGEID``, ``MESSAGE``, ``NEXTPOSITION`` (non-null = truncated by the 60,000 data-point limit),
``RESULTSET[0]`` with ``SERIES_CODE``, ``NAME_OF_TIME_SERIES``, ``UNIT``, ``FREQUENCY``, ``LAST_UPDATE`` and
``VALUES.SURVEY_DATES`` (YYYYMMDD / YYYYMM / YYYYQQ) + ``VALUES.VALUES`` (``null`` = no value: dropped, never
filled). Errors: HTTP 400 with ``{"STATUS":400,"MESSAGEID":"M181013E","MESSAGE":"Nonexistent series code..."}``.
A window without data answers 200 "Successfully completed with no applicable data" (all values null).

Terms (CONFIRMED, read 2026-10-07):
* "Notice Regarding the Use of the API Service" (https://www.stat-search.boj.or.jp/info/api_notice_en.pdf):
  a service RELEASED with the API must notify the BOJ Research and Statistics Department and show the credit
  below; no excessive access frequency; the BOJ may limit or suspend access.
* "Notice for the BOJ Time-series Data Search web site" (https://www.stat-search.boj.or.jp/info/notice_en.html):
  the information may be copied or reproduced crediting the Bank of Japan, except for commercial purposes (this
  deployment is internal, academic, non-commercial).
Credit kept in each series' metadata: "This service uses the API provided by the "Bank of Japan Time-Series Data
Search." The Bank of Japan does not guarantee the content of the service."

Spacing: at least 1 second between requests (``_MIN_INTERVAL``), well below "excessive access frequency".
Availability: data are made available at around 8:50 a.m. JST (API manual I.4); daily market data of day t appear
the next business day or later -> ``publication_lag_days=1``; the producer price index of month M ~10th of M+1.
"""

from __future__ import annotations

import re
import threading
import time
from datetime import date

import httpx
import pandas as pd

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, SeriesCapability
from lmf_quant.data.series import SeriesFrequency as F
from lmf_quant.data.series import SeriesInfo

API_URL = "https://www.stat-search.boj.or.jp/api/v1/getDataCode"
NOTICE_URL = "https://www.stat-search.boj.or.jp/info/api_notice_en.pdf"
CREDIT = ('This service uses the API provided by the "Bank of Japan Time-Series Data Search." The Bank of Japan does '
          "not guarantee the content of the service.")
_P = "boj"
_MIN_INTERVAL = 1.0
_ID = re.compile(r"^[A-Z0-9]{2,6}/[A-Za-z0-9_@$']{1,40}$")


def _s(db, code, name, unit, freq, category, lag, first, description, currency=None, **extra) -> SeriesInfo:
    return SeriesInfo(provider=_P, source_id=f"{db}/{code}", code=f"BOJ:{db}.{code}", name=name, unit=unit,
                      frequency=freq, currency=currency, country="JP", category=category, description=description,
                      notes=f"First observation {first}. Values as published by the Bank of Japan.",
                      publication_lag_days=lag, period_based=freq != F.DAILY,
                      extra={"attribution": "Bank of Japan", "credit": CREDIT, "terms": NOTICE_URL, "db": db,
                             "series_code": code, "first_observation": first, "verified": "2026-10-07", **extra})


CATALOG: list[SeriesInfo] = [
    _s("FM01", "STRDCLUCON", "Japan call rate, uncollateralized overnight, average", "percent_per_year", F.DAILY,
       "rates", 1, "1998-01-05", "Uncollateralized overnight call rate (TONA), daily average, % per annum.",
       currency="JPY", release="~8:50 JST, next business day or later"),
    _s("FM08", "FXERD04", "USD/JPY spot rate at 17:00 JST, Tokyo market", "units_per_usd", F.DAILY, "fx", 1,
       "1998-01-05", "US dollar/yen spot rate at 17:00 JST in the Tokyo market (yen per US dollar).",
       currency="JPY", base="USD", quote="JPY", fixing_time="17:00 JST"),
    _s("PR01", "PRCG20_2200000000", "Japan producer price index, all commodities (2020=100)", "index", F.MONTHLY,
       "inflation", 41, "1960-01", "Corporate Goods Price Index (2020 base) - Producer Price Index, all commodities.",
       release="around the 10th business-day window of the following month (approximate)"),
]


def _period(token) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    t = str(token)
    if re.fullmatch(r"\d{8}", t):
        return pd.Timestamp(f"{t[:4]}-{t[4:6]}-{t[6:]}"), None
    if re.fullmatch(r"\d{6}", t):
        p = pd.Period(year=int(t[:4]), month=int(t[4:]), freq="M")
        return p.start_time.normalize(), p.end_time.normalize()
    raise ProviderError(f"BOJ API: unsupported survey date '{t}'.")


class BOJProvider(DataProvider):
    code = _P
    name = "Bank of Japan - Time-Series Data Search API"

    def __init__(self, timeout: float = 60.0, min_interval: float = _MIN_INTERVAL):
        self._timeout = timeout
        self._min_interval = min_interval
        self._lock = threading.Lock()
        self._last = 0.0
        self._caps = ProviderCapabilities(
            series=SeriesCapability(supported=True), rate_limit_per_minute=60,
            notes="Japanese macro and money-market series (non-commercial reuse, credit the Bank of Japan; API credit "
                  "in series metadata). At least 1 s between requests.")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def series_catalog(self) -> list[SeriesInfo]:
        return CATALOG

    def _get(self, url: str, params: dict) -> httpx.Response:
        with self._lock:
            wait = self._min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
        try:
            return httpx.get(url, params=params, timeout=self._timeout, follow_redirects=True)
        except httpx.HTTPError as exc:
            raise ProviderError(f"BOJ request failed: {exc}") from exc

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        if not isinstance(source_id, str) or not _ID.match(source_id):
            raise DataUnavailableError(f"BOJ series id '{source_id}' must be '<DB>/<series code>'.")
        if end < start:
            raise DataUnavailableError("End date is before start date.")
        db, code = source_id.split("/")
        info = self.series_info(source_id)
        if info is not None and info.frequency == F.QUARTERLY:
            raise ProviderError("BOJ: quarterly series are not handled (YYYYQQ bounds).")
        params = {"format": "json", "lang": "en", "db": db, "code": code,
                  "startDate": f"{start.year:04d}{start.month:02d}", "endDate": f"{end.year:04d}{end.month:02d}"}
        resp = self._get(API_URL, params)
        try:
            payload = resp.json()
        except ValueError as exc:
            raise ProviderError(f"BOJ API: non-JSON answer (HTTP {resp.status_code}): {resp.text[:120]!r}") from exc
        if not isinstance(payload, dict):
            raise ProviderError(f"BOJ API: unexpected answer for {source_id}: {str(payload)[:120]}")
        if resp.status_code != 200 or payload.get("STATUS") != 200:
            msg = f"{payload.get('MESSAGEID')} {payload.get('MESSAGE')}"
            if "Nonexistent series code" in str(payload.get("MESSAGE")):
                raise DataUnavailableError(f"DATA NOT AVAILABLE: BOJ series '{source_id}' does not exist ({msg}).")
            raise ProviderError(f"BOJ API returned HTTP {resp.status_code} for {source_id}: {msg}")
        if payload.get("NEXTPOSITION") is not None:
            raise ProviderError(f"BOJ API: answer truncated for {source_id} (NEXTPOSITION); split the window.")
        try:
            (series,) = payload["RESULTSET"]
            if series["SERIES_CODE"] != code:
                raise ProviderError(f"BOJ API: answer for series {series['SERIES_CODE']}, expected {code}.")
            dates, values = series["VALUES"]["SURVEY_DATES"], series["VALUES"]["VALUES"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError(f"BOJ API: unexpected layout for {source_id} ({exc!r}).") from exc
        if len(dates) != len(values):
            raise ProviderError(f"BOJ API: {len(dates)} dates for {len(values)} values in {source_id}.")
        idx, ends, vals = [], [], []
        for d, v in zip(dates, values, strict=True):
            if v is None:
                continue                                             # not published: dropped, never filled
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ProviderError(f"BOJ API: non-numeric value {v!r} in {source_id}.")
            obs, pend = _period(d)
            idx.append(obs)
            ends.append(pend)
            vals.append(float(v))
        out = pd.DataFrame({"value": vals}, index=pd.DatetimeIndex(idx, name="date"))
        if any(e is not None for e in ends):
            out["period_end"] = ends
        if out.index.duplicated().any():
            raise ProviderError(f"BOJ API: duplicated survey date in {source_id}.")
        out = out.sort_index()
        out = out[(out.index >= pd.Timestamp(start)) & (out.index <= pd.Timestamp(end))]
        out.attrs.update({"provider": self.code, "series_id": source_id, "raw_unit": series.get("UNIT"),
                          "frequency": info.frequency.value if info else str(series.get("FREQUENCY")),
                          "calendar": "source-defined", "credit": CREDIT, "last_update": series.get("LAST_UPDATE"),
                          "source_url": API_URL})
        return out
