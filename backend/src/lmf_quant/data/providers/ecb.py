"""ECB Data Portal - statistical time series through the SDMX 2.1 REST API (no key).

Entry point ``https://data-api.ecb.europa.eu/service/``; a series is ``<FLOW>/<KEY>`` (``source_id``), e.g.
``EXR/D.USD.EUR.SP00.A``. Transport and CSV parsing: ``data.providers.sdmx`` (generic SDMX client).

Terms (CONFIRMED, read 2026-10-07): ECB statistics usage policy
https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html -
free access and free reuse of the published statistics, commercial or not, citing the source
("Source: ECB statistics"); statistics and their metadata must not be altered; the permission does NOT cover data
of third parties without the originator's permission; revisions may change published values.

Third-party data: the ECB disseminates some series it does not produce (verified 2026-10-07: dataflow FM, key
``M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA``, ``PROVIDER_FM=RT`` = Refinitiv, title "... provided by Refinitiv"). The
originator attributes ``PROVIDER_FM`` (codelist CL_PROVIDER_FM: ``4F`` = ECB; BL Bloomberg, RT Refinitiv, ...),
``SOURCE_AGENCY`` and ``COMPILING_ORG`` (``4F0`` = ECB) are checked on every download: a non-ECB originator is
refused (DATA NOT AVAILABLE), and a series outside the curated catalogue whose originator cannot be established
from those attributes is refused too (missing language is never a permission).

Publication times (observed 2026-10-07 from the ``Last-Modified`` header and the last observation; ECB statements):

* EXR reference rates: concertation at 14:15 CET (series title), published around 16:00 CET the SAME day
  (observation 2026-10-07 present, Last-Modified 13:57 UTC = 15:57 CEST) -> ``publication_lag_days=0``, intraday.
* EST (euro short-term rate): rate for day t published the next TARGET day around 08:00 CET (observation
  2026-10-06 present on 2026-10-07, Last-Modified 06:05 UTC) -> ``publication_lag_days=1``.
* YC (euro area yield curves): released every TARGET working day at 12:00 CE(S)T (technical notes) for the
  previous working day (observation 2026-10-06 present, Last-Modified 10:00 UTC on 2026-10-07)
  -> ``publication_lag_days=1``. Bond and price inputs are provided by MTS Markets (technical notes); the
  published curve is an ECB estimate (``PROVIDER_FM=4F``).
* FM key interest rates: calendar-day step series of the rate in force; decided and announced before the
  effective date. Future-dated observations, if any, are dropped by ``MarketDataService.ensure_series``.

Same-day use: ``MarketDataService.ensure_series`` never requests beyond ``today - 1``, so an observation dated
today (EXR after 16:00 CET) is never stored on its own date. The platform does not model the intraday
publication time of a series; ``publication_lag_days`` is the documented, approximate lag (series metadata).

Vintages: SDMX ``includeHistory`` exposes previous versions only in SDMX-ML (not in CSV) -> not used; revisions are
detected by ``series_revisions`` between downloads. Observations DELETED by the ECB (reported by ``updatedAfter``)
are not detected by that mechanism (limitation). Rate limits: none documented by the ECB; this client limits
itself to 30 requests/minute.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, SeriesCapability
from lmf_quant.data.providers.sdmx import SdmxRestClient, split_source_id
from lmf_quant.data.series import SeriesFrequency as F
from lmf_quant.data.series import SeriesInfo

ENTRY_POINT = "https://data-api.ecb.europa.eu/service"
ATTRIBUTION = "Source: ECB statistics"
TERMS_URL = ("https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/"
             "usage_policy.en.html")
ECB_ORIGINATOR_CODES = {"PROVIDER_FM": {"4F"}, "SOURCE_AGENCY": {"4F0"}, "COMPILING_ORG": {"4F0"}}
_P = "ecb"
_RATE_LIMIT = 30
_COMMON = {"attribution": ATTRIBUTION, "terms": TERMS_URL, "unaltered": True, "verified": "2026-10-07"}


def _s(flow, key, name, unit, category, *, currency=None, country="EA", description="", notes="",
       publication_lag_days=None, **extra) -> SeriesInfo:
    return SeriesInfo(provider=_P, source_id=f"{flow}/{key}", code=f"ECB:{flow}.{key}", name=name, unit=unit,
                      frequency=F.DAILY, currency=currency, country=country, category=category,
                      description=description, notes=notes, publication_lag_days=publication_lag_days,
                      extra={**_COMMON, "dataflow": flow, "series_key": key, **extra})


def _exr(ccy: str, label: str, first: str, decimals: int) -> SeriesInfo:
    return _s("EXR", f"D.{ccy}.EUR.SP00.A", f"{label} per euro (ECB euro foreign exchange reference rate)",
              "units_per_eur", "fx", currency=ccy, publication_lag_days=0,
              description=f"ECB reference exchange rate, {label}/Euro, 2.15 pm (C.E.T.): {ccy} per 1 EUR.",
              notes="Concertation 14:15 CET, published ~16:00 CET the same TARGET day; no value on TARGET holidays "
                    f"(not filled). First observation {first}. Information rate only (ECB: not for transactions).",
              base="EUR", quote=ccy, first_observation=first, decimals=decimals, release_time_cet="16:00",
              originator="ECB (SOURCE_AGENCY=4F0)")


def _yc(tenor: str, years: int) -> SeriesInfo:
    return _s("YC", f"B.U2.EUR.4F.G_N_A.SV_C_YM.SR_{tenor}", f"Euro area AAA government yield curve - {years}-year "
              "spot rate", "percent_per_year", "rates", currency="EUR", publication_lag_days=1,
              description=f"Svensson model, continuous compounding, all euro area central-government issuers rated "
                          f"AAA: {years}-year spot (zero-coupon) rate.",
              notes="Continuously compounded zero rate, % a.a. Released every TARGET working day at 12:00 CE(S)T "
                    "for the previous working day. Inputs (bond prices) provided by MTS Markets; the curve is an "
                    "ECB estimate. First observation 2004-09-06.",
              compounding="continuous", model="Svensson", rating_set="AAA", tenor_years=years,
              first_observation="2004-09-06", release_time_cet="12:00", originator="ECB (PROVIDER_FM=4F)",
              third_party_inputs="MTS Markets (bond and price information, per ECB technical notes)")


CATALOG: list[SeriesInfo] = [
    _exr("USD", "US dollar", "1999-01-04", 4),
    _exr("BRL", "Brazilian real", "2000-01-13", 4),
    _exr("JPY", "Japanese yen", "1999-01-04", 2),
    _exr("GBP", "Pound sterling", "1999-01-04", 5),
    _exr("CHF", "Swiss franc", "1999-01-04", 4),
    _s("FM", "D.U2.EUR.4F.KR.DFR.LEV", "ECB deposit facility rate", "percent_per_year", "rates", currency="EUR",
       publication_lag_days=0,
       description="Key ECB interest rate: deposit facility, level in force on each calendar day.",
       notes="Step series (date of changes), one value per CALENDAR day. Decided and announced before the effective "
             "date. Policy rate, not an accrual rate. First observation 1999-01-01.",
       first_observation="1999-01-01", originator="ECB (PROVIDER_FM=4F)"),
    _s("FM", "D.U2.EUR.4F.KR.MRR_FR.LEV", "ECB main refinancing operations - fixed rate", "percent_per_year",
       "rates", currency="EUR", publication_lag_days=0,
       description="Key ECB interest rate: main refinancing operations, fixed rate tenders, level in force on each "
                   "calendar day.",
       notes="Step series (date of changes), one value per CALENDAR day. NO observations from 2000-06-28 to "
             "2008-10-14 (variable rate tenders: the minimum bid rate is another series) - DATA NOT AVAILABLE, "
             "never filled. First observation 1999-01-01.",
       first_observation="1999-01-01", gap="2000-06-28..2008-10-14", originator="ECB (PROVIDER_FM=4F)"),
    _s("EST", "B.EU000A2X2A25.WT", "Euro short-term rate (EUR STR)", "percent_per_year_act360", "rates",
       currency="EUR", publication_lag_days=1,
       description="Volume-weighted trimmed mean rate - unsecured - overnight - borrowing - financial corporations.",
       notes="Overnight rate, ACT/360; TARGET business days. Rate for day t is published the next TARGET day at "
             "~08:00 CET. Administered and published by the ECB. First observation 2019-10-01.",
       first_observation="2019-10-01", day_count="ACT/360", release_time_cet="08:00",
       originator="ECB (benchmark administrator; flow EST has no originator attribute - verified by hand)"),
    _yc("2Y", 2),
    _yc("5Y", 5),
    _yc("10Y", 10),
]


class ECBProvider(DataProvider):
    code = _P
    name = "ECB Data Portal (European Central Bank)"

    def __init__(self, timeout: float = 60.0, rate_limit_per_minute: int = _RATE_LIMIT,
                 client: SdmxRestClient | None = None):
        self._client = client or SdmxRestClient(ENTRY_POINT, "ECB Data Portal", timeout, rate_limit_per_minute)
        self._caps = ProviderCapabilities(
            series=SeriesCapability(supported=True),
            rate_limit_per_minute=rate_limit_per_minute,
            notes=(f"SDMX 2.1 REST, no key. {ATTRIBUTION}: free reuse; statistics and metadata must not be altered; "
                   "third-party series (non-ECB originator) are refused. Self-imposed limit "
                   f"{rate_limit_per_minute}/min (none documented). No vintages (CSV); revisions via "
                   "series_revisions."),
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def series_catalog(self) -> list[SeriesInfo]:
        return CATALOG

    def _check_originator(self, source_id: str, attributes: dict[str, str]) -> str:
        """The ECB reuse permission does not cover third-party data: refuse a non-ECB originator, and refuse an
        uncatalogued series whose originator the attributes do not establish."""
        found = {k: attributes[k] for k in ECB_ORIGINATOR_CODES if attributes.get(k)}
        foreign = {k: v for k, v in found.items() if v not in ECB_ORIGINATOR_CODES[k]}
        if foreign:
            raise DataUnavailableError(
                f"DATA NOT AVAILABLE: ECB series '{source_id}' has a third-party originator {foreign}; the ECB reuse "
                "policy does not cover third-party data without the originator's permission.")
        if found:
            return ", ".join(f"{k}={v}" for k, v in found.items())
        info = super().series_info(source_id)
        if info is None:
            raise DataUnavailableError(
                f"DATA NOT AVAILABLE: ECB series '{source_id}' carries no originator attribute (PROVIDER_FM / "
                "SOURCE_AGENCY / COMPILING_ORG) and is not in the verified catalogue; its reuse rights cannot be "
                "established.")
        return info.extra.get("originator", "catalogue")

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        flow, key = split_source_id(source_id)
        res = self._client.fetch_series(flow, key, start, end)
        out = res.observations
        originator = self._check_originator(source_id, res.attributes) if res.attributes or not out.empty else None
        info = self.series_info(source_id)
        out.attrs.update({
            "provider": self.code,
            "series_id": source_id,
            "raw_unit": info.unit if info else res.attributes.get("UNIT") or res.attributes.get("UNIT_MEASURE"),
            "frequency": info.frequency.value if info else "unknown",
            "calendar": "source-defined",
            "attribution": ATTRIBUTION,
            "source_url": self._client.data_url(flow, key),
            "sdmx_attributes": dict(res.attributes),
            "unit_mult": res.attributes.get("UNIT_MULT"),
            "obs_status_counts": dict(res.obs_status_counts),
            "dropped_missing": res.dropped_missing,
            "originator": originator,
        })
        return out
