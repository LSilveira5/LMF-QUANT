"""FRED - Federal Reserve Bank of St. Louis economic data.

Two access paths (both official):

* Public CSV download (no key): https://fred.stlouisfed.org/graph/fredgraph.csv?id=<ID>&cosd=..&coed=..
  Works for any series id; empty cells (holidays) are dropped. A 404 means the id does not exist.
* FRED API (free key, env ``LMF_FRED_API_KEY``): adds full metadata and search by text.
  Without a key, search is limited to the curated catalog below.

Every catalog id was verified to return data on 2026-09-23. Coverage caveat: ICE BofA credit
spread series (BAMLH0A0HYM2, BAMLC0A0CM) are limited by licensing to roughly the last 3 years
on FRED (first observation 2023-09-25 at verification time).

FRED requires attribution: data are sourced from FRED, Federal Reserve Bank of St. Louis, and
the original sources listed per series.
"""

from __future__ import annotations

import io
import logging
from datetime import date

import httpx
import pandas as pd

from lmf_quant.config import get_settings
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, RateLimiter, SeriesCapability
from lmf_quant.data.schema import close_only_bars, empty_bars
from lmf_quant.data.series import SeriesFrequency as F
from lmf_quant.data.series import SeriesInfo

log = logging.getLogger(__name__)

CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
API_URL = "https://api.stlouisfed.org/fred"
_P = "fred"
_FREQ = {"D": F.DAILY, "W": F.WEEKLY, "BW": F.WEEKLY, "M": F.MONTHLY, "Q": F.QUARTERLY, "SA": F.ANNUAL, "A": F.ANNUAL}


def _s(sid, name, unit, freq, category, description="", currency="USD", **kw) -> SeriesInfo:
    return SeriesInfo(provider=_P, source_id=sid, code=f"FRED:{sid}", name=name, unit=unit, frequency=freq,
                      currency=currency, country="US", category=category, description=description, **kw)


CATALOG: list[SeriesInfo] = [
    _s("DGS3MO", "US Treasury 3-Month constant maturity", "percent_per_year", F.DAILY, "rates",
       "Market yield on US Treasury securities at 3-month constant maturity, quoted on an investment basis."),
    _s("DGS2", "US Treasury 2-Year constant maturity", "percent_per_year", F.DAILY, "rates"),
    _s("DGS5", "US Treasury 5-Year constant maturity", "percent_per_year", F.DAILY, "rates"),
    _s("DGS10", "US Treasury 10-Year constant maturity", "percent_per_year", F.DAILY, "rates"),
    _s("DGS30", "US Treasury 30-Year constant maturity", "percent_per_year", F.DAILY, "rates"),
    _s("DTB3", "3-Month Treasury Bill secondary market rate", "percent_per_year", F.DAILY, "rates",
       notes="Discount basis, not a bond-equivalent yield."),
    _s("DFF", "Effective Federal Funds Rate", "percent_per_year_act360", F.DAILY, "rates",
       "Daily effective fed funds rate; published for every calendar day."),
    _s("SOFR", "Secured Overnight Financing Rate", "percent_per_year_act360", F.DAILY, "rates",
       "SOFR, business days; accrues over weekends/holidays until the next observation."),
    _s("FEDFUNDS", "Federal Funds Effective Rate (monthly average)", "percent_per_year", F.MONTHLY, "rates"),
    _s("CPIAUCSL", "US CPI, all urban consumers (SA)", "index", F.MONTHLY, "inflation",
       "Index 1982-1984=100, seasonally adjusted.", publication_lag_days=45,
       notes="BLS publishes around mid of the following month (lag is an approximation)."),
    _s("UNRATE", "US unemployment rate", "percent", F.MONTHLY, "labor", publication_lag_days=37,
       notes="Published on the first Friday of the following month (lag is an approximation)."),
    _s("GDP", "US gross domestic product (nominal, SAAR)", "usd_billions", F.QUARTERLY, "activity",
       publication_lag_days=120, notes="Observation date = quarter start; advance estimate about a month after quarter end; revised later."),
    _s("T10YIE", "10-Year breakeven inflation rate", "percent_per_year", F.DAILY, "inflation"),
    _s("T5YIE", "5-Year breakeven inflation rate", "percent_per_year", F.DAILY, "inflation"),
    _s("BAMLH0A0HYM2", "ICE BofA US High Yield OAS", "percent", F.DAILY, "credit",
       notes="Licensing limits FRED history to about the last 3 years."),
    _s("BAMLC0A0CM", "ICE BofA US Corporate (IG) OAS", "percent", F.DAILY, "credit",
       notes="Licensing limits FRED history to about the last 3 years."),
    _s("DEXBZUS", "Brazilian reals per US dollar (H.10 noon buying rate)", "units_per_usd", F.DAILY, "fx",
       currency="BRL", extra={"base": "USD", "quote": "BRL"}),
    _s("DEXKOUS", "South Korean won per US dollar (H.10)", "units_per_usd", F.DAILY, "fx",
       currency="KRW", extra={"base": "USD", "quote": "KRW"}),
    _s("DEXJPUS", "Japanese yen per US dollar (H.10)", "units_per_usd", F.DAILY, "fx",
       currency="JPY", extra={"base": "USD", "quote": "JPY"}),
    _s("DEXSZUS", "Swiss francs per US dollar (H.10)", "units_per_usd", F.DAILY, "fx",
       currency="CHF", extra={"base": "USD", "quote": "CHF"}),
    # B3.5.4 (2026-10-09): FRED CSV first observation 1981-01-02 for both; FRED page "Public Domain: Citation
    # Requested".
    # DEXCHUS is the ONSHORE renminbi (CNY); there is no offshore (CNH) series here.
    _s("DEXCHUS", "Chinese yuan renminbi per US dollar (H.10)", "units_per_usd", F.DAILY, "fx",
       currency="CNY", extra={"base": "USD", "quote": "CNY"},
       notes="Onshore CNY noon buying rate in New York; not an offshore (CNH) rate."),
    _s("DEXHKUS", "Hong Kong dollars per US dollar (H.10)", "units_per_usd", F.DAILY, "fx",
       currency="HKD", extra={"base": "USD", "quote": "HKD"},
       notes="Noon buying rate in New York (a real fixing, not a static parity)."),
    # B3.5.6 (2026-10-16): FRED page "Taiwan Dollars to U.S. Dollar Spot Exchange Rate", H.10, TWD per USD, daily; the public
    # CSV starts 1983-10-03 (39.42); last observation read 2026-10-09 (31.94).
    _s("DEXTAUS", "Taiwan dollars per US dollar (H.10)", "units_per_usd", F.DAILY, "fx",
       currency="TWD", extra={"base": "USD", "quote": "TWD"},
       notes="Noon buying rate in New York (H.10), not a Taipei fixing; the last observations lag a few days."),
    # B3.5.7 (2026-10-16): FRED page "India Rupees to U.S. Dollar Spot Exchange Rate", H.10, INR per USD, daily; the public CSV
    # starts 1973-01-02 (8.02); last observation read 2026-10-09 (96.73).
    _s("DEXINUS", "Indian rupees per US dollar (H.10)", "units_per_usd", F.DAILY, "fx",
       currency="INR", extra={"base": "USD", "quote": "INR"},
       notes="Noon buying rate in New York (H.10), not a Mumbai fixing; the last observations lag a few days."),
    # B3.5.2 Europe (2026-10-17): FRED CSVs "Swedish Kronor / Norwegian Kroner / Danish Kroner to U.S. Dollar Spot Exchange Rate"
    # (H.10), units per USD, daily; all three start 1971-01-04 (SEK 5.1643, NOK 7.1359, DKK 7.485), last observation read
    # 2026-10-09 (SEK 10.0039, NOK 9.5665, DKK 6.678); 2015-01-02: 7.8986 / 7.5682 / 6.1954. DEXUSEU (USD per EUR, from
    # 1999-01-04) and DEXUSUK / DEXSZUS already exist.
    _s("DEXSDUS", "Swedish kronor per US dollar (H.10)", "units_per_usd", F.DAILY, "fx",
       currency="SEK", extra={"base": "USD", "quote": "SEK"},
       notes="Noon buying rate in New York (H.10), not a Stockholm fixing; the last observations lag a few days."),
    _s("DEXNOUS", "Norwegian kroner per US dollar (H.10)", "units_per_usd", F.DAILY, "fx",
       currency="NOK", extra={"base": "USD", "quote": "NOK"},
       notes="Noon buying rate in New York (H.10), not an Oslo fixing; the last observations lag a few days."),
    _s("DEXDNUS", "Danish kroner per US dollar (H.10)", "units_per_usd", F.DAILY, "fx",
       currency="DKK", extra={"base": "USD", "quote": "DKK"},
       notes="Noon buying rate in New York (H.10), not a Copenhagen fixing; the last observations lag a few days."),
    _s("DEXUSEU", "US dollars per euro (H.10)", "usd_per_unit", F.DAILY, "fx",
       extra={"base": "EUR", "quote": "USD"}),
    _s("DEXUSUK", "US dollars per British pound (H.10)", "usd_per_unit", F.DAILY, "fx",
       extra={"base": "GBP", "quote": "USD"}),
]


class FREDProvider(DataProvider):
    code = _P
    name = "FRED (Federal Reserve Bank of St. Louis)"
    supports_series = True

    def __init__(self, api_key: str | None = None, timeout: float = 60.0, rate_limit_per_minute: int = 100):
        key = api_key
        if key is None:
            secret = get_settings().fred_api_key
            key = secret.get_secret_value() if secret else None
        self._key = key or None
        self._timeout = timeout
        self._limiter = RateLimiter(rate_limit_per_minute)
        self._caps = ProviderCapabilities(
            series=SeriesCapability(supported=True),
            # daily series (e.g. EIA spot prices) can be the close-only price of a commodity spot listing
            native_frequencies={Frequency.D1: None},
            derived_frequencies={Frequency.W1: Frequency.D1, Frequency.MO1: Frequency.D1},
            asset_classes=(AssetClass.COMMODITY,), rate_limit_per_minute=rate_limit_per_minute,
            notes="Public CSV without key; API key enables metadata and text search. Cite FRED as source. As a "
                  "price source: close-only bars (one published value per day; no open/high/low/volume).",
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    @property
    def has_api_key(self) -> bool:
        return self._key is not None

    def series_catalog(self) -> list[SeriesInfo]:
        return CATALOG

    def _get(self, url: str, params: dict) -> httpx.Response:
        self._limiter.acquire()
        try:
            return httpx.get(url, params=params, timeout=self._timeout, follow_redirects=True)
        except httpx.HTTPError as exc:
            raise ProviderError(f"FRED request failed: {exc}") from exc

    def fetch_bars(self, provider_symbol: str, frequency: Frequency, start: date, end: date) -> pd.DataFrame:
        """Close-only daily bars of a FRED series (commodity spot assessments)."""
        if frequency != Frequency.D1:
            raise ProviderError("FRED bars: daily series only.")
        obs = self.fetch_series(provider_symbol, start, end)
        if obs.empty:
            return empty_bars()
        bars = close_only_bars(obs["value"])
        bars.attrs["provider_note"] = (f"FRED {provider_symbol}: one published value per day used as the close; "
                                       "open/high/low/volume not published (NaN)")
        return bars

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        if not source_id or source_id.strip() != source_id or ":" in source_id:
            raise DataUnavailableError(f"FRED series '{source_id}' is not a valid provider series id.")
        log.info("fred fetch", extra={"series": source_id, "start": str(start), "end": str(end)})
        resp = self._get(CSV_URL, {"id": source_id, "cosd": start.isoformat(), "coed": end.isoformat()})
        if resp.status_code == 404:
            raise DataUnavailableError(f"FRED series '{source_id}' does not exist.")
        if resp.status_code != 200 or "observation_date" not in resp.text[:200]:
            raise ProviderError(f"FRED CSV returned HTTP {resp.status_code}: {resp.text[:120]}")
        raw = pd.read_csv(io.StringIO(resp.text))
        col = raw.columns[1]
        values = pd.to_numeric(raw[col], errors="coerce")
        out = pd.DataFrame({"value": values.to_numpy()},
                           index=pd.DatetimeIndex(pd.to_datetime(raw["observation_date"]), name="date"))
        out = out.dropna(subset=["value"])
        if out.index.duplicated().any():
            raise ProviderError(f"FRED series '{source_id}' returned duplicate observation dates.")
        info = self.series_info(source_id)
        out.attrs.update({
            "provider": self.code,
            "series_id": source_id,
            "raw_unit": info.unit if info else None,
            "frequency": info.frequency.value if info else "unknown",
            "calendar": "source-defined",
        })
        return out

    def series_info(self, source_id: str) -> SeriesInfo | None:
        known = super().series_info(source_id)
        if known is not None or not self.has_api_key:
            return known
        resp = self._get(f"{API_URL}/series", {"series_id": source_id, "api_key": self._key, "file_type": "json"})
        if resp.status_code != 200:
            return None
        items = resp.json().get("seriess", [])
        return self._from_api(items[0]) if items else None

    def search_series(self, query: str) -> list[SeriesInfo]:
        local = super().search_series(query)
        if not self.has_api_key:
            return local
        resp = self._get(f"{API_URL}/series/search",
                         {"search_text": query, "api_key": self._key, "file_type": "json", "limit": 25,
                          "order_by": "popularity", "sort_order": "desc"})
        if resp.status_code != 200:
            raise ProviderError(f"FRED search failed: HTTP {resp.status_code}")
        seen = {s.source_id for s in local}
        return local + [self._from_api(i) for i in resp.json().get("seriess", []) if i["id"] not in seen]

    @staticmethod
    def _from_api(item: dict) -> SeriesInfo:
        return SeriesInfo(provider=_P, source_id=item["id"], code=f"FRED:{item['id']}", name=item.get("title", item["id"]),
                          unit=item.get("units_short") or item.get("units") or "unknown",
                          frequency=_FREQ.get(item.get("frequency_short", ""), F.IRREGULAR),
                          country=None, category="other", description=item.get("notes", "")[:500],
                          extra={"observation_start": item.get("observation_start"),
                                 "observation_end": item.get("observation_end"),
                                 "last_updated": item.get("last_updated"),
                                 "seasonal_adjustment": item.get("seasonal_adjustment_short")})
