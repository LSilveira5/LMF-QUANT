"""U.S. Energy Information Administration, API v2 (energy spot prices).

Verified on 2026-09-24 (eia.gov/opendata/documentation.php and the EIA API dashboard):
* An API key is REQUIRED (free registration); it is a URL parameter ``api_key``.
* Route of petroleum spot prices: ``https://api.eia.gov/v2/petroleum/pri/spt/data/`` with
  ``frequency=daily``, ``data[0]=value``, ``facets[series][]=RWTC`` (WTI Cushing), ``sort[0][column]=period``,
  ``offset`` / ``length`` (at most 5,000 rows per request); rows carry ``period``, ``value``, ``units``
  (``$/BBL``), ``series``, ``series-description``. Series ids are the ones of EIA's spot-price table
  (RWTC WTI Cushing, RBRTE Brent).
* Licence: U.S. government publications are public domain (citation requested). EIA names its spot-price
  source as "Refinitiv, an LSEG business" (third-party origin).

``provider_symbol`` = ``<route>:<series>``, e.g. ``petroleum/pri/spt:RWTC``. Bars are close-only (EIA
publishes one assessment per day). Without ``LMF_EIA_API_KEY`` the provider is disabled; the same
EIA series are also available without a key through FRED (DCOILWTICO, DCOILBRENTEU).
"""

from __future__ import annotations

import logging
from datetime import date

import httpx
import pandas as pd

from lmf_quant.config import get_settings
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import ProviderError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, RateLimiter, SeriesCapability
from lmf_quant.data.schema import close_only_bars, empty_bars

log = logging.getLogger(__name__)

API_URL = "https://api.eia.gov/v2"
PAGE = 5000


class EIAProvider(DataProvider):
    code = "eia"
    name = "U.S. EIA API v2"
    requires_key = True

    def __init__(self, api_key: str | None = None, timeout: float | None = None, rate_limit_per_minute: int = 60):
        s = get_settings()
        self._key = api_key or (s.eia_api_key.get_secret_value() if s.eia_api_key else None)
        self._timeout = timeout or s.http_timeout_seconds
        self._limiter = RateLimiter(rate_limit_per_minute)
        self._caps = ProviderCapabilities(
            series=SeriesCapability(supported=True),
            native_frequencies={Frequency.D1: None},
            derived_frequencies={Frequency.W1: Frequency.D1, Frequency.MO1: Frequency.D1},
            asset_classes=(AssetClass.COMMODITY,), requires_api_key=True, rate_limit_per_minute=rate_limit_per_minute,
            notes="Energy spot price assessments (close-only daily bars); API key required; public domain with "
                  "citation; spot prices sourced by EIA from Refinitiv (LSEG).",
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def is_configured(self) -> bool:
        return bool(self._key)

    def _get(self, url: str, params: dict) -> dict:
        if not self._key:
            raise ProviderError("EIA API key is not configured (LMF_EIA_API_KEY); FRED serves the same WTI/Brent "
                                "series without a key.")
        self._limiter.acquire()
        try:
            r = httpx.get(url, params={**params, "api_key": self._key}, timeout=self._timeout)
        except httpx.HTTPError as exc:
            raise ProviderError(f"EIA request failed: {exc}") from exc
        if r.status_code != 200:
            raise ProviderError(f"EIA API returned HTTP {r.status_code}: {r.text[:200]}")
        return r.json()

    def fetch_bars(self, provider_symbol: str, frequency: Frequency, start: date, end: date) -> pd.DataFrame:
        if frequency != Frequency.D1:
            raise ProviderError("EIA bars: daily series only.")
        route, _, series = provider_symbol.partition(":")
        if not route or not series:
            raise ProviderError(f"EIA provider symbol must be '<route>:<series>', got '{provider_symbol}'.")
        rows, offset, units = [], 0, set()
        while True:
            body = self._get(f"{API_URL}/{route.strip('/')}/data/", {
                "frequency": "daily", "data[0]": "value", "facets[series][]": series, "start": start.isoformat(),
                "end": end.isoformat(), "sort[0][column]": "period", "sort[0][direction]": "asc",
                "offset": offset, "length": PAGE})
            page = (body.get("response") or {}).get("data") or []
            rows += page
            units |= {r.get("units") for r in page if r.get("units")}
            total = int((body.get("response") or {}).get("total") or 0)
            offset += len(page)
            if not page or offset >= total or len(page) < PAGE:
                break
        values = pd.Series({pd.Timestamp(r["period"]): pd.to_numeric(r.get("value"), errors="coerce") for r in rows},
                           dtype="float64").dropna().sort_index()
        if values.empty:
            return empty_bars()
        if values.index.duplicated().any():
            raise ProviderError(f"EIA {series}: more than one value for a period.")
        bars = close_only_bars(values)
        bars.attrs["provider_note"] = (f"EIA {route} series {series}, units {sorted(units)}: one assessment per day "
                                       "used as the close; open/high/low/volume not published (NaN)")
        return bars

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        route, _, series = source_id.partition(":")
        if not route or not series:
            raise ProviderError(f"EIA series id must be '<route>:<series>', got '{source_id}'.")
        rows, offset = [], 0
        unit_values: set[str] = set()
        while True:
            body = self._get(f"{API_URL}/{route.strip('/')}/data/", {
                "frequency": "daily", "data[0]": "value", "facets[series][]": series,
                "start": start.isoformat(), "end": end.isoformat(), "sort[0][column]": "period",
                "sort[0][direction]": "asc", "offset": offset, "length": PAGE,
            })
            response = body.get("response") or {}
            page = response.get("data") or []
            rows.extend(page)
            unit_values.update(str(r["units"]) for r in page if r.get("units"))
            offset += len(page)
            total = int(response.get("total") or 0)
            if not page or offset >= total or len(page) < PAGE:
                break
        parsed = []
        for row in rows:
            value = pd.to_numeric(row.get("value"), errors="coerce")
            if pd.isna(value):
                continue
            parsed.append((pd.Timestamp(row["period"]), float(value)))
        if not parsed:
            return pd.DataFrame(columns=["value"], index=pd.DatetimeIndex([], name="date"))
        out = pd.DataFrame(parsed, columns=["date", "value"]).set_index("date").sort_index()
        if out.index.duplicated().any():
            raise ProviderError(f"EIA {series}: duplicate observations for a period.")
        out.attrs.update({"provider": self.code, "series_id": source_id, "raw_unit": sorted(unit_values),
                          "frequency": "daily", "calendar": "source-defined"})
        return out
