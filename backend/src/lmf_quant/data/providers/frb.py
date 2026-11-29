"""Board of Governors of the Federal Reserve System - Data Download Program (DDP), CSV packages (no key).

Endpoint (verified 2026-10-07): ``https://www.federalreserve.gov/datadownload/Output.aspx?rel=<release>&series=<package
hash>&lastobs=&from=&to=&filetype=csv&label=include&layout=seriescolumn&type=package``. The CSV has 5 metadata rows
("Series Description", "Unit:", "Multiplier:", "Currency:", "Unique Identifier:") then a header "Time Period",
<series names...> and one row per period (monthly ``YYYY-MM``); empty cells / ``ND`` = no data (dropped, never
filled). The H.6 package hash comes from the OpenBB federal_reserve connector (github.com/OpenBB-finance/OpenBB,
openbb_platform/providers/federal_reserve, ``money_measures.py``, Apache-2.0) and was checked against the live
file; no OpenBB code or dependency is used.

``source_id`` = ``<release>/<package hash>/<column>``, e.g. ``H6/798e2796917702a5f8423426ba7e6b42/M2.M``. The
column must be present; its "Unique Identifier", unit and multiplier are recorded. Values are kept as published
(the multiplier is recorded, not applied).

Terms (CONFIRMED, read 2026-10-07): Federal Reserve Board website disclaimer, https://www.federalreserve.gov/
disclaimer.htm - "Unless otherwise indicated, information on Board's website is in the public domain and may be
copied and distributed without permission. Please cite to the Board as the source"; material identified as non-Board
needs the owner's permission. H.6 money stock measures are Board statistics.

H.6 is released monthly (usually the 4th Tuesday) for the month before -> observation date = month start,
``publication_lag_days`` ~55 (approximate). Revisions (annual benchmark, seasonal factors) are frequent and are
caught by ``series_revisions``.
"""

from __future__ import annotations

import io
import re
from datetime import date

import httpx
import pandas as pd

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, RateLimiter, SeriesCapability
from lmf_quant.data.series import SeriesFrequency as F
from lmf_quant.data.series import SeriesInfo

DDP_URL = "https://www.federalreserve.gov/datadownload/Output.aspx"
TERMS_URL = "https://www.federalreserve.gov/disclaimer.htm"
H6_PACKAGE = "798e2796917702a5f8423426ba7e6b42"
_P = "frb"
_ID = re.compile(r"^[A-Z0-9]{2,6}/[0-9a-f]{32}/[A-Za-z0-9_.]{1,40}$")
_META = ("Series Description", "Unit:", "Multiplier:", "Currency:", "Unique Identifier:")


def _s(column, name, description, sa) -> SeriesInfo:
    return SeriesInfo(provider=_P, source_id=f"H6/{H6_PACKAGE}/{column}", code=f"FRB:H6.{column}", name=name,
                      unit="usd_billions", frequency=F.MONTHLY, currency="USD", country="US", category="money",
                      description=description,
                      notes=f"{'Seasonally adjusted' if sa else 'Not seasonally adjusted'}; billions of dollars "
                            "(DDP multiplier 1e9 recorded). First observation 1959-01. Revised (benchmarks).",
                      publication_lag_days=55, period_based=True,
                      extra={"attribution": "Board of Governors of the Federal Reserve System, H.6", "terms": TERMS_URL,
                             "release": "H6", "package": H6_PACKAGE, "column": column, "first_observation": "1959-01",
                             "reference_connector": "OpenBB federal_reserve money_measures (Apache-2.0)",
                             "verified": "2026-10-07"})


CATALOG: list[SeriesInfo] = [
    _s("M2.M", "US money stock M2 (SA, USD bn)", "H.6 Money Stock Measures: M2, seasonally adjusted, monthly.", True),
    _s("M1.M", "US money stock M1 (SA, USD bn)", "H.6 Money Stock Measures: M1, seasonally adjusted, monthly.", True),
]


def parse_ddp_csv(text: str, column: str) -> tuple[pd.DataFrame, dict]:
    lines = text.splitlines()
    if len(lines) < 6 or not all(lines[i].startswith(f'"{m}') for i, m in enumerate(_META)):
        raise ProviderError(f"Federal Reserve DDP: unexpected CSV layout: {text[:120]!r}")
    meta = pd.read_csv(io.StringIO("\n".join(lines[:5])), header=None, dtype=str, keep_default_na=False)
    data = pd.read_csv(io.StringIO("\n".join(lines[5:])), dtype=str, keep_default_na=False)
    if data.columns[0] != "Time Period":
        raise ProviderError("Federal Reserve DDP: the data header does not start with 'Time Period'.")
    if column not in data.columns:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: column '{column}' is not in this DDP package.")
    pos = list(data.columns).index(column)
    info = {str(meta.iloc[i, 0]).rstrip(":"): str(meta.iloc[i, pos]) for i in range(len(_META))}
    raw = data[column].str.strip()
    missing = raw.isin(["", "ND", "NA", "NC"])
    values = pd.to_numeric(raw.where(~missing), errors="coerce")
    if (values.isna() & ~missing).any():
        raise ProviderError(f"Federal Reserve DDP: non-numeric value in {column}: "
                            f"{raw[values.isna() & ~missing].head(3).tolist()}")
    periods = data["Time Period"]
    if not periods.str.fullmatch(r"\d{4}-\d{2}").all():
        raise ProviderError("Federal Reserve DDP: only monthly YYYY-MM periods are handled.")
    idx = pd.DatetimeIndex(pd.to_datetime(periods + "-01"), name="date")
    out = pd.DataFrame({"value": values.to_numpy(dtype="float64")}, index=idx)[~missing.to_numpy()]
    if out.index.duplicated().any():
        raise ProviderError(f"Federal Reserve DDP: duplicated period in {column}.")
    out["period_end"] = [d + pd.offsets.MonthEnd(0) for d in out.index]
    return out.sort_index(), info


class FederalReserveBoardProvider(DataProvider):
    code = _P
    name = "Federal Reserve Board - Data Download Program"

    def __init__(self, timeout: float = 120.0, rate_limit_per_minute: int = 20):
        self._timeout = timeout
        self._limiter = RateLimiter(rate_limit_per_minute)
        self._caps = ProviderCapabilities(
            series=SeriesCapability(supported=True), rate_limit_per_minute=rate_limit_per_minute,
            notes="Board statistics from DDP CSV packages (public domain, cite the Board). Monthly H.6 money stock in "
                  "the catalogue. Self-imposed rate limit.")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def series_catalog(self) -> list[SeriesInfo]:
        return CATALOG

    def _get(self, params: dict) -> httpx.Response:
        self._limiter.acquire()
        try:
            return httpx.get(DDP_URL, params=params, timeout=self._timeout, follow_redirects=True)
        except httpx.HTTPError as exc:
            raise ProviderError(f"Federal Reserve DDP request failed: {exc}") from exc

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        if not isinstance(source_id, str) or not _ID.match(source_id):
            raise DataUnavailableError(f"Federal Reserve series id '{source_id}' must be '<release>/<hash>/<column>'.")
        if end < start:
            raise DataUnavailableError("End date is before start date.")
        rel, package, column = source_id.split("/")
        resp = self._get({"rel": rel, "series": package, "lastobs": "", "from": "", "to": "", "filetype": "csv",
                          "label": "include", "layout": "seriescolumn", "type": "package"})
        if resp.status_code != 200:
            raise ProviderError(f"Federal Reserve DDP returned HTTP {resp.status_code} for {source_id}.")
        if "csv" not in resp.headers.get("content-type", "").lower():
            raise ProviderError(f"Federal Reserve DDP: unexpected content type {resp.headers.get('content-type')!r}.")
        out, info = parse_ddp_csv(resp.text, column)
        out = out[(out.index >= pd.Timestamp(start)) & (out.index <= pd.Timestamp(end))]
        out.attrs.update({"provider": self.code, "series_id": source_id, "frequency": F.MONTHLY.value,
                          "calendar": "monthly (period start)", "ddp_metadata": info, "source_url": DDP_URL})
        return out
