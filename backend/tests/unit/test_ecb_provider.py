"""ECB Data Portal provider and the generic SDMX client (offline).

Fixtures in tests/fixtures/ecb/ are the first rows of real ``format=csvdata`` responses of the ECB API, downloaded
2026-10-07 (header verbatim; ECB statistics, reused under the ECB usage policy - "Source: ECB statistics"). Rows that
model situations the real sample did not contain (a missing observation, another originator, a duplicated period)
are built in the tests below and say so.
"""

from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.licensing import license_info
from lmf_quant.data.providers.base import MarketDataCapability, SeriesCapability
from lmf_quant.data.providers.ecb import ATTRIBUTION, CATALOG, ECBProvider
from lmf_quant.data.providers.sdmx import parse_sdmx_csv, split_source_id

FIX = Path(__file__).parents[1] / "fixtures" / "ecb"
EXR = "EXR/D.USD.EUR.SP00.A"
DFR = "FM/D.U2.EUR.4F.KR.DFR.LEV"
EST = "EST/B.EU000A2X2A25.WT"
YC10 = "YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y"


def fixture(name: str) -> str:
    return (FIX / name).read_text(encoding="utf-8")


def provider_answering(status: int, body: str, content_type: str = "text/csv", calls: list | None = None):
    prov = ECBProvider(rate_limit_per_minute=0)

    def fake_get(url, params):
        if calls is not None:
            calls.append((url, dict(params)))
        return httpx.Response(status, text=body, headers={"content-type": content_type})

    prov._client._get = fake_get  # noqa: SLF001
    return prov


def test_reference_rates_are_parsed_as_published_without_fill():
    calls = []
    prov = provider_answering(200, fixture("exr_d_usd_eur.csv"), calls=calls)
    df = prov.fetch_series(EXR, date(2024, 12, 20), date(2024, 12, 24))
    url, params = calls[0]
    assert url == "https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A"
    assert params == {"startPeriod": "2024-12-20", "endPeriod": "2024-12-24", "format": "csvdata"}
    assert list(df.columns) == ["value"] and df.index.name == "date" and df.index.tz is None
    # Friday 20, Monday 23, Tuesday 24: the weekend is NOT filled
    assert df.index.strftime("%Y-%m-%d").tolist() == ["2024-12-20", "2024-12-23", "2024-12-24"]
    assert df["value"].tolist() == [1.039, 1.0393, 1.0395]
    assert df.attrs["attribution"] == ATTRIBUTION and df.attrs["unit_mult"] == "0"
    assert df.attrs["raw_unit"] == "units_per_eur" and df.attrs["originator"] == "SOURCE_AGENCY=4F0"
    assert df.attrs["sdmx_attributes"]["TITLE_COMPL"].endswith("2.15 pm (C.E.T.)")


def test_missing_observation_is_dropped_not_filled():
    # synthetic row (not in the real sample): an observation published as missing (OBS_STATUS M, empty value)
    body = fixture("exr_d_usd_eur.csv")
    last = body.strip().splitlines()[-1]
    body = body.rstrip("\n") + "\n" + last.replace("2024-12-24,1.0395,A", "2024-12-27,,M") + "\n"
    df = provider_answering(200, body).fetch_series(EXR, date(2024, 12, 20), date(2024, 12, 27))
    assert pd.Timestamp("2024-12-27") not in df.index and len(df) == 3
    assert df.attrs["dropped_missing"] == 1 and df.attrs["obs_status_counts"] == {"A": 3, "M": 1}


def test_empty_body_means_no_observation_in_window():
    df = provider_answering(200, "").fetch_series(EXR, date(2024, 12, 25), date(2024, 12, 26))
    assert df.empty and list(df.columns) == ["value"]


def test_http_404_is_data_not_available():
    body = '{"type":"/service/data/NOPE/D.USD.EUR.SP00.A","title":"Not Found","status":404}'
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        provider_answering(404, body, "application/problem+json").fetch_series(
            "NOPE/D.USD.EUR.SP00.A", date(2024, 1, 1), date(2024, 1, 31))


@pytest.mark.parametrize("status", [304, 400, 406, 500, 501, 503])
def test_other_http_statuses_are_provider_errors(status):
    with pytest.raises(ProviderError, match=f"HTTP {status}"):
        provider_answering(status, "<html>error</html>", "text/html").fetch_series(EXR, date(2024, 1, 1),
                                                                                   date(2024, 1, 31))


def test_transport_failure_is_provider_error(monkeypatch):
    import lmf_quant.data.providers.sdmx as sdmx

    def boom(*args, **kwargs):
        raise httpx.ConnectError("unreachable")

    monkeypatch.setattr(sdmx.httpx, "get", boom)
    with pytest.raises(ProviderError, match="request failed"):
        ECBProvider(rate_limit_per_minute=0).fetch_series(EXR, date(2024, 1, 1), date(2024, 1, 31))


@pytest.mark.parametrize("body, ctype, match", [
    ("<html>maintenance</html>", "text/html", "content type"),
    ("<html>maintenance</html>", "text/csv", "markup"),
    ("TIME_PERIOD,VALUE\n2024-12-20,1\n", "text/csv", "missing columns"),
    ("TIME_PERIOD,OBS_VALUE\n2024-12-20,1\n", "text/csv", "neither KEY nor DATAFLOW"),
])
def test_unexpected_payloads_are_provider_errors(body, ctype, match):
    with pytest.raises(ProviderError, match=match):
        provider_answering(200, body, ctype).fetch_series(EXR, date(2024, 12, 20), date(2024, 12, 24))


def test_rows_of_another_series_duplicates_and_garbage_values_are_errors():
    real = fixture("exr_d_usd_eur.csv")
    other = real.splitlines()[0] + "\n" + "\n".join(
        [real.splitlines()[1].replace("EXR.D.USD", "EXR.D.JPY"), *real.splitlines()[2:]]) + "\n"
    with pytest.raises(ProviderError, match="expected only"):
        provider_answering(200, other).fetch_series(EXR, date(2024, 12, 20), date(2024, 12, 24))
    lines = real.strip().splitlines()
    dup = "\n".join([*lines, lines[-1]]) + "\n"                                # synthetic duplicated period
    with pytest.raises(ProviderError, match="duplicated TIME_PERIOD"):
        provider_answering(200, dup).fetch_series(EXR, date(2024, 12, 20), date(2024, 12, 24))
    bad = real.replace("2024-12-23,1.0393", "2024-12-23,n/a")                   # synthetic garbage value
    with pytest.raises(ProviderError, match="non-numeric OBS_VALUE"):
        provider_answering(200, bad).fetch_series(EXR, date(2024, 12, 20), date(2024, 12, 24))


def test_third_party_originator_is_refused():
    # synthetic: the real FM layout with PROVIDER_FM=RT (Refinitiv), as the ECB publishes Euribor in flow FM
    body = fixture("fm_d_dfr.csv").replace("FM.D.U2.EUR.4F.KR.DFR.LEV,D,U2,EUR,4F,",
                                           "FM.D.U2.EUR.RT.KR.DFR.LEV,D,U2,EUR,RT,")
    with pytest.raises(DataUnavailableError, match="third-party originator"):
        provider_answering(200, body).fetch_series("FM/D.U2.EUR.RT.KR.DFR.LEV", date(2024, 12, 20),
                                                   date(2024, 12, 22))


def test_series_without_originator_attribute_needs_the_verified_catalogue():
    est = fixture("est_b_wt.csv")
    df = provider_answering(200, est).fetch_series(EST, date(2024, 12, 20), date(2024, 12, 23))   # catalogued
    assert df["value"].tolist() == [2.916, 2.911]
    other = est.replace("EST.B.EU000A2X2A25.WT,B,EU000A2X2A25,WT", "EST.B.EU000A2X2A25.VL,B,EU000A2X2A25,VL")
    with pytest.raises(DataUnavailableError, match="no originator attribute"):
        provider_answering(200, other).fetch_series("EST/B.EU000A2X2A25.VL", date(2024, 12, 20), date(2024, 12, 23))


def test_ecb_policy_rate_and_yield_curve_values_are_unaltered():
    dfr = provider_answering(200, fixture("fm_d_dfr.csv")).fetch_series(DFR, date(2024, 12, 20), date(2024, 12, 22))
    assert dfr["value"].tolist() == [3.0, 3.0, 3.0] and len(dfr) == 3          # calendar-day step series
    yc = provider_answering(200, fixture("yc_b_aaa_sr_10y.csv")).fetch_series(YC10, date(2024, 12, 20),
                                                                               date(2024, 12, 23))
    assert yc["value"].tolist() == [2.3746841926, 2.4023438214]
    assert yc.attrs["originator"] == "PROVIDER_FM=4F"


@pytest.mark.parametrize("sid", ["EXR/D..EUR.SP00.A", "EXR/D.USD+JPY.EUR.SP00.A", "EXR", " EXR/D.USD", "A/B/C",
                                 "EXR/", "/D.USD", "EXR/D.USD."])
def test_only_single_fully_specified_series_ids(sid):
    with pytest.raises(DataUnavailableError):
        split_source_id(sid)


def test_non_daily_periods_carry_their_period_end_and_weekly_is_refused():
    head = "KEY,TIME_PERIOD,OBS_VALUE\n"
    m = parse_sdmx_csv(head + "F.K,2024-01,1.5\nF.K,2024-02,1.6\n", "F", "K").observations
    assert m.index[0] == pd.Timestamp("2024-01-01") and m["period_end"].iloc[0] == pd.Timestamp("2024-01-31")
    q = parse_sdmx_csv(head + "F.K,2024-Q2,1\n", "F", "K").observations
    assert q["period_end"].iloc[0] == pd.Timestamp("2024-06-30")
    with pytest.raises(ProviderError, match="unsupported TIME_PERIOD"):
        parse_sdmx_csv(head + "F.K,2024-W01,1\n", "F", "K")


def test_catalogue_is_storable_attributed_and_consistent():
    codes = [s.code for s in CATALOG]
    assert len(codes) == len(set(codes)) == 11
    for s in CATALOG:
        assert s.code == s.code.upper() and len(s.code) <= 60 and len(s.source_id) <= 100
        assert s.code == "ECB:" + s.source_id.replace("/", ".")
        split_source_id(s.source_id)
        assert s.extra["attribution"] == ATTRIBUTION and s.extra["unaltered"] is True
        assert s.publication_lag_days is not None and s.extra["originator"].startswith("ECB")
    fx = [s for s in CATALOG if s.category == "fx"]
    assert {s.extra["quote"] for s in fx} == {"USD", "BRL", "JPY", "GBP", "CHF"}
    assert all(s.unit == "units_per_eur" and s.extra["base"] == "EUR" and s.currency == s.extra["quote"] for s in fx)
    est = ECBProvider().series_info(EST)
    assert est.unit == "percent_per_year_act360" and est.is_accrual_rate and est.publication_lag_days == 1


def test_capabilities_and_licence():
    prov = ECBProvider()
    assert prov.capabilities.series == SeriesCapability(supported=True)
    assert prov.supports(SeriesCapability) and prov.supports_series
    assert not prov.supports(MarketDataCapability) and not prov.supports_bars
    lic = license_info("ecb")
    assert lic["status"] == "permitted" and lic["confidence"] == "CONFIRMED" and lic["checked"] == "2026-10-07"
    assert "Source: ECB statistics" in lic["terms"] and "not be altered" in lic["terms"]
    assert license_info("b3_cotahist")["checked"] == "2026-09-24"
