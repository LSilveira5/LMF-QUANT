"""Eurostat (SDMX-CSV through the generic SDMX client) and Bank of Japan providers (offline).

Fixtures are small real answers (2026-10-07): Eurostat SDMX-CSV verbatim; BOJ JSON trimmed to the first 8 days of
December 2024 (call rate) and the Q1 2024 producer price index. Other cases are built here and say so."""

import json
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.licensing import license_info
from lmf_quant.data.providers.base import SeriesCapability
from lmf_quant.data.providers.boj import CATALOG as BOJ_CATALOG
from lmf_quant.data.providers.boj import CREDIT, BOJProvider
from lmf_quant.data.providers.eurostat import CATALOG as ESTAT_CATALOG
from lmf_quant.data.providers.eurostat import EurostatProvider
from lmf_quant.data.providers.sdmx import parse_sdmx_csv

FIX = Path(__file__).parents[1] / "fixtures"
HICP = "prc_hicp_minr/M.RCH_A.TOTAL.EA"
GDP = "namq_10_gdp/Q.CLV_PCH_PRE.SCA.B1GQ.EA"
CSV = "application/vnd.sdmx.data+csv;version=1.0.0"


def eurostat(status, body, ctype=CSV, calls=None):
    prov = EurostatProvider(rate_limit_per_minute=0)

    def get(url, params):
        if calls is not None:
            calls.append((url, dict(params)))
        return httpx.Response(status, text=body, headers={"content-type": ctype})

    prov._client._get = get  # noqa: SLF001
    return prov


def boj(status, body, calls=None):
    prov = BOJProvider(min_interval=0)

    def get(url, params):
        if calls is not None:
            calls.append(dict(params))
        return httpx.Response(status, text=body) if isinstance(body, str) else httpx.Response(status, json=body)

    prov._get = get  # noqa: SLF001
    return prov


# --- Eurostat / generic SDMX-CSV -------------------------------------------------------------------------------

def test_eurostat_monthly_series_period_start_whole_year_request_and_filter():
    calls = []
    body = (FIX / "eurostat" / "prc_hicp_minr_ea_2024q1.csv").read_text(encoding="utf-8")
    df = eurostat(200, body, calls=calls).fetch_series(HICP, date(2024, 1, 15), date(2024, 3, 10))
    url, params = calls[0]
    assert url.endswith("/data/prc_hicp_minr/M.RCH_A.TOTAL.EA")
    # whole years are requested (Eurostat returns only periods entirely inside the window)
    assert params == {"startPeriod": "2024-01-01", "endPeriod": "2024-12-31", "format": "SDMX-CSV"}
    # observation date = period start; January (2024-01-01) is outside [01-15, 03-10] and is left for that window
    assert df.index.strftime("%Y-%m-%d").tolist() == ["2024-02-01", "2024-03-01"]
    assert df["value"].tolist() == [2.6, 2.4] and df["period_end"].iloc[0] == pd.Timestamp("2024-02-29")
    assert df.attrs["attribution"].startswith("Source: Eurostat") and df.attrs["sdmx_attributes"]["LAST UPDATE"]


def test_eurostat_quarterly_and_no_data_answer():
    body = (FIX / "eurostat" / "namq_10_gdp_ea_2024.csv").read_text(encoding="utf-8")
    df = eurostat(200, body).fetch_series(GDP, date(2024, 1, 1), date(2024, 12, 31))
    assert df["value"].tolist() == [0.4, 0.2, 0.5, 0.3] and df.index[1] == pd.Timestamp("2024-04-01")
    fault = ('<?xml version="1.0"?><S:Fault><faultcode>150</faultcode><faultstring>INVALID_QUERY_DIMENSION_VALUE: '
             "... not allowed: TIME_PERIOD: &gt;=1980-01-01</faultstring></S:Fault>")     # real wording, trimmed
    assert eurostat(400, fault, "application/xml").fetch_series(HICP, date(1980, 1, 1), date(1980, 3, 31)).empty
    other = fault.replace("TIME_PERIOD: &gt;=1980-01-01", "GEO=XX")
    with pytest.raises(ProviderError, match="HTTP 400"):
        eurostat(400, other, "application/xml").fetch_series("prc_hicp_minr/M.RCH_A.TOTAL.XX", date(2024, 1, 1),
                                                             date(2024, 3, 31))


def test_sdmx_csv_identity_is_verified_without_key_column():
    body = (FIX / "eurostat" / "prc_hicp_minr_ea_2024q1.csv").read_text(encoding="utf-8")
    assert len(parse_sdmx_csv(body, "prc_hicp_minr", "M.RCH_A.TOTAL.EA").observations) == 3
    with pytest.raises(ProviderError, match="expected only"):                  # another geo in the rows
        parse_sdmx_csv(body, "prc_hicp_minr", "M.RCH_A.TOTAL.EA20")
    with pytest.raises(ProviderError, match="is not"):                         # another dataflow
        parse_sdmx_csv(body, "une_rt_m", "M.RCH_A.TOTAL.EA")
    with pytest.raises(ProviderError, match="dimension columns"):              # key with a different arity
        parse_sdmx_csv(body, "prc_hicp_minr", "M.RCH_A.EA")
    with pytest.raises(ProviderError, match="neither KEY nor DATAFLOW"):
        parse_sdmx_csv("TIME_PERIOD,OBS_VALUE\n2024-01,1\n", "f", "k")


def test_eurostat_catalogue_and_licence():
    for s in ESTAT_CATALOG:
        assert s.code == s.code.upper() and len(s.code) <= 60 and s.period_based and s.publication_lag_days >= 30
        assert s.extra["attribution"].startswith("Source: Eurostat")
    assert EurostatProvider().supports(SeriesCapability)
    lic = license_info("eurostat")
    assert lic["confidence"] == "CONFIRMED" and "CC BY 4.0" in lic["terms"]


# --- Bank of Japan ----------------------------------------------------------------------------------------------

def test_boj_daily_series_nulls_dropped_and_window_filtered():
    calls = []
    body = json.loads((FIX / "boj" / "fm01_call_rate_202412.json").read_text(encoding="utf-8"))
    df = boj(200, body, calls).fetch_series("FM01/STRDCLUCON", date(2024, 12, 3), date(2024, 12, 31))
    assert calls[0] == {"format": "json", "lang": "en", "db": "FM01", "code": "STRDCLUCON", "startDate": "202412",
                        "endDate": "202412"}
    # 2024-12-01 (Sunday, null) dropped; 12-02 outside the window; weekend 7-8 null -> absent (not filled)
    assert df.index.strftime("%Y-%m-%d").tolist() == ["2024-12-03", "2024-12-04", "2024-12-05", "2024-12-06"]
    assert df["value"].tolist() == [0.227, 0.227, 0.232, 0.227] and df.attrs["credit"] == CREDIT


def test_boj_monthly_series_has_period_end():
    body = json.loads((FIX / "boj" / "pr01_ppi_2024q1.json").read_text(encoding="utf-8"))
    df = boj(200, body).fetch_series("PR01/PRCG20_2200000000", date(2024, 1, 1), date(2024, 3, 31))
    assert df["value"].tolist() == [120.4, 120.6, 121.0]
    assert df.index[0] == pd.Timestamp("2024-01-01") and df["period_end"].iloc[2] == pd.Timestamp("2024-03-31")


def test_boj_errors_are_explicit():
    nonexistent = {"STATUS": 400, "MESSAGEID": "M181013E", "MESSAGE": "Nonexistent series code: 1"}  # real shape
    with pytest.raises(DataUnavailableError, match="does not exist"):
        boj(400, nonexistent).fetch_series("FM01/NOPE123", date(2024, 12, 1), date(2024, 12, 31))
    body = json.loads((FIX / "boj" / "fm01_call_rate_202412.json").read_text(encoding="utf-8"))
    truncated = json.loads(json.dumps(body))
    truncated["NEXTPOSITION"] = 2                                                # synthetic
    wrong = json.loads(json.dumps(body))
    wrong["RESULTSET"][0]["SERIES_CODE"] = "OTHER"                               # synthetic
    uneven = json.loads(json.dumps(body))
    uneven["RESULTSET"][0]["VALUES"]["VALUES"].pop()                             # synthetic
    garbage = json.loads(json.dumps(body))
    garbage["RESULTSET"][0]["VALUES"]["VALUES"][1] = "x"                         # synthetic
    for status, payload, match in [(500, {"STATUS": 500, "MESSAGE": "err"}, "HTTP 500"), (200, "<html/>", "non-JSON"),
                                   (200, truncated, "truncated"), (200, wrong, "expected STRDCLUCON"),
                                   (200, uneven, "dates for"), (200, garbage, "non-numeric"),
                                   (200, {"STATUS": 200, "RESULTSET": []}, "unexpected layout")]:
        with pytest.raises(ProviderError, match=match):
            boj(status, payload).fetch_series("FM01/STRDCLUCON", date(2024, 12, 1), date(2024, 12, 31))
    with pytest.raises(DataUnavailableError):
        BOJProvider().fetch_series("FM01'STRDCLUCON", date(2024, 12, 1), date(2024, 12, 31))


def test_boj_spacing_catalogue_and_licence(monkeypatch):
    import lmf_quant.data.providers.boj as mod

    slept = []
    monkeypatch.setattr(mod.time, "sleep", lambda s: slept.append(s))
    monkeypatch.setattr(mod.httpx, "get", lambda *a, **k: httpx.Response(200, json={}))
    prov = BOJProvider()
    prov._get("u", {})  # noqa: SLF001
    prov._get("u", {})  # noqa: SLF001
    assert slept and 0 < slept[0] <= 1.0                                         # >= 1 s between requests
    for s in BOJ_CATALOG:
        assert s.code == s.code.upper() and s.extra["credit"] == CREDIT and s.publication_lag_days >= 1
    lic = license_info("boj")
    assert lic["confidence"] == "CONFIRMED" and "commercial" in lic["terms"]
