"""Eurostat - euro-area macro series through the SDMX 2.1 REST API (no key), via the generic SDMX client.

Entry point ``https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1``; data ``/data/<flow>/<key>?format=SDMX-CSV
&startPeriod=&endPeriod=`` (verified 2026-10-07). Standard SDMX-CSV 1.0: ``DATAFLOW`` (``ESTAT:FLOW(1.0)``),
``LAST UPDATE``, the dimension columns in DSD order, ``TIME_PERIOD``, ``OBS_VALUE``, ``OBS_FLAG`` (e.g. ``e``
estimated, ``p`` provisional), ``CONF_STATUS``. Observed behaviour: periods are returned only when ENTIRELY inside
the window (so the client asks for whole years and filters); a window without observations, like an unknown
dimension value, answers HTTP 400 with an XML fault (``INVALID_QUERY_DIMENSION_VALUE``) - the TIME_PERIOD case is
"no observation", any other 400 is an error.

Terms (CONFIRMED, read 2026-10-07): Eurostat copyright notice,
https://ec.europa.eu/eurostat/web/main/help/copyright-notice - Commission reuse policy (Decision 2011/833/EU), CC BY
4.0; data reusable for commercial or non-commercial purposes "provided the source is acknowledged"; exceptions:
third-party material, and data of countries outside the EU/EFTA/candidates and some trade data are non-commercial
only (still allowed for this internal academic use). The catalogue holds euro-area aggregates compiled by Eurostat.
Cite: "Source: Eurostat, <dataset>, <link>, <access date>".

Observation date = period START (monthly 2024-03 -> 2024-03-01; ``period_end`` kept). Publication is weeks after the
period: ``publication_lag_days`` (approximate, from the period start, documented) - HICP flash ~1st working day after
the month, unemployment ~1 month after, GDP flash ~30 days after the quarter. Values are revised (flash -> final);
``series_revisions`` records it on re-download. No vintages through this API.
"""

from __future__ import annotations

import httpx

from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, SeriesCapability
from lmf_quant.data.providers.sdmx import SdmxRestClient, split_source_id
from lmf_quant.data.series import SeriesFrequency as F
from lmf_quant.data.series import SeriesInfo

ENTRY_POINT = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1"
TERMS_URL = "https://ec.europa.eu/eurostat/web/main/help/copyright-notice"
_P = "eurostat"


def _no_observation(resp: httpx.Response) -> bool:
    return (resp.status_code == 400 and "INVALID_QUERY_DIMENSION_VALUE" in resp.text
            and "TIME_PERIOD" in resp.text)


def _s(flow, key, name, unit, freq, category, lag, first, description, notes="") -> SeriesInfo:
    return SeriesInfo(provider=_P, source_id=f"{flow}/{key}", code=f"ESTAT:{flow.upper()}.{key}", name=name,
                      unit=unit, frequency=freq, currency=None, country="EA", category=category,
                      description=description, notes=(notes + f" First observation {first}.").strip(),
                      publication_lag_days=lag, period_based=True,
                      extra={"attribution": f"Source: Eurostat, {flow}", "terms": TERMS_URL, "dataflow": flow,
                             "series_key": key, "first_observation": first, "observation_date": "period start",
                             "verified": "2026-10-07"})


CATALOG: list[SeriesInfo] = [
    _s("prc_hicp_minr", "M.RCH_A.TOTAL.EA", "Euro area HICP - all items, annual rate of change", "percent_change",
       F.MONTHLY, "inflation", 32, "1997-01",
       "HICP (COICOP 2018 dataset prc_hicp_minr), all items, % change on the same month of the previous year; euro "
       "area (EA, changing composition).",
       "Flash estimate (flag 'e') ~end of the month / first working day after; final ~mid next month (revised)."),
    _s("une_rt_m", "M.SA.TOTAL.PC_ACT.T.EA21", "Euro area (EA21) unemployment rate, seasonally adjusted", "percent",
       F.MONTHLY, "labor", 62, "2000-01",
       "Unemployment as % of the active population, total age and sex, seasonally adjusted, euro area 21 "
       "(fixed composition back-calculated).",
       "Published about one month after the reference month; revised."),
    _s("namq_10_gdp", "Q.CLV_PCH_PRE.SCA.B1GQ.EA", "Euro area GDP, chain-linked volumes, % change q/q (SCA)",
       "percent_change", F.QUARTERLY, "activity", 122, "1995-Q2",
       "GDP at market prices, chain-linked volumes, percentage change on previous period, seasonally and calendar "
       "adjusted; euro area (EA, changing composition).",
       "Preliminary flash ~30 days after the quarter; revised in later releases."),
]


class EurostatProvider(DataProvider):
    code = _P
    name = "Eurostat (SDMX 2.1 REST)"

    def __init__(self, timeout: float = 60.0, rate_limit_per_minute: int = 30, client: SdmxRestClient | None = None):
        self._client = client or SdmxRestClient(ENTRY_POINT, "Eurostat", timeout, rate_limit_per_minute,
                                                csv_format="SDMX-CSV", no_data=_no_observation, whole_years=True)
        self._caps = ProviderCapabilities(
            series=SeriesCapability(supported=True), rate_limit_per_minute=rate_limit_per_minute,
            notes="Euro-area macro (CC BY 4.0, cite Eurostat). Observation date = period start; publication lag in "
                  "series metadata. Self-imposed rate limit (none documented).")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def series_catalog(self) -> list[SeriesInfo]:
        return CATALOG

    def fetch_series(self, source_id, start, end):
        flow, key = split_source_id(source_id)
        res = self._client.fetch_series(flow, key, start, end)
        out = res.observations
        info = self.series_info(source_id)
        out.attrs.update({"provider": self.code, "series_id": source_id,
                          "raw_unit": info.unit if info else None,
                          "frequency": info.frequency.value if info else "unknown", "calendar": "source-defined",
                          "attribution": f"Source: Eurostat, {flow}", "source_url": self._client.data_url(flow, key),
                          "sdmx_attributes": dict(res.attributes), "obs_flag_counts": dict(res.obs_status_counts),
                          "dropped_missing": res.dropped_missing})
        return out
