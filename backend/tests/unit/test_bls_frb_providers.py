"""BLS Public Data API and Federal Reserve Board DDP providers (offline). Fixtures: real answers of 2026-10-07 trimmed
to Q1 2024 (BLS JSON: three months of CPI-U NSA; DDP CSV: the 5 metadata rows, the header and three months of the H.6
package). Other cases are built here and say so."""

import json
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.licensing import license_info
from lmf_quant.data.providers.base import SeriesCapability
from lmf_quant.data.providers.bls import CATALOG as BLS_CATALOG
from lmf_quant.data.providers.bls import DISCLAIMER, BLSProvider
from lmf_quant.data.providers.frb import CATALOG as FRB_CATALOG
from lmf_quant.data.providers.frb import H6_PACKAGE, FederalReserveBoardProvider

FIX = Path(__file__).parents[1] / "fixtures"
CPI = "CUUR0000SA0"


def bls(bodies, calls=None):
    prov = BLSProvider(rate_limit_per_minute=0)
    seq = list(bodies)

    def post(payload):
        if calls is not None:
            calls.append(payload)
        body = seq.pop(0) if len(seq) > 1 else seq[0]
        return httpx.Response(200, text=body) if isinstance(body, str) else httpx.Response(200, json=body)

    prov._post = post  # noqa: SLF001
    return prov


def cpi_body():
    return json.loads((FIX / "bls" / "cpi_2024q1.json").read_text(encoding="utf-8"))


def test_bls_monthly_values_month_start_and_ten_year_windows():
    calls = []
    df = bls([cpi_body()], calls).fetch_series(CPI, date(2024, 1, 1), date(2024, 3, 31))
    assert calls == [{"seriesid": [CPI], "startyear": "2024", "endyear": "2024"}]
    assert df.index.strftime("%Y-%m-%d").tolist() == ["2024-01-01", "2024-02-01", "2024-03-01"]
    assert df["value"].tolist() == [308.417, 310.326, 312.332]
    assert df["period_end"].iloc[1] == pd.Timestamp("2024-02-29") and df.attrs["disclaimer"] == DISCLAIMER
    calls = []
    empty = {"status": "REQUEST_SUCCEEDED", "message": [], "Results": {"series": [{"seriesID": CPI, "data": []}]}}
    bls([empty], calls).fetch_series(CPI, date(2000, 1, 1), date(2024, 12, 31))
    assert [(c["startyear"], c["endyear"]) for c in calls] == [("2000", "2009"), ("2010", "2019"), ("2020", "2024")]


def test_bls_missing_annual_preliminary_and_errors():
    body = cpi_body()
    rows = body["Results"]["series"][0]["data"]
    rows[0]["value"] = "-"                                                    # synthetic: not available
    rows[1]["footnotes"] = [{"code": "P", "text": "preliminary"}]           # synthetic
    rows.append({"year": "2024", "period": "M13", "value": "999", "footnotes": [{}]})   # synthetic annual avg
    df = bls([body]).fetch_series(CPI, date(2024, 1, 1), date(2024, 12, 31))
    assert df["value"].tolist() == [308.417, 310.326] and df.attrs["preliminary_values"] == 1
    nonexistent = {"status": "REQUEST_SUCCEEDED", "message": ["Series does not exist for Series XXXX0000"],
                   "Results": {"series": [{"seriesID": "XXXX0000", "data": []}]}}       # real wording
    with pytest.raises(DataUnavailableError, match="does not exist"):
        bls([nonexistent]).fetch_series("XXXX0000", date(2024, 1, 1), date(2024, 3, 31))
    quota = {"status": "REQUEST_NOT_PROCESSED", "message": ["daily threshold reached"], "Results": {}}
    garbage = cpi_body()
    garbage["Results"]["series"][0]["data"][0]["value"] = "abc"
    for payload, match in [(quota, "REQUEST_NOT_PROCESSED"), ("<html/>", "non-JSON"), (garbage, "non-numeric")]:
        with pytest.raises(ProviderError, match=match):
            bls([payload]).fetch_series(CPI, date(2024, 1, 1), date(2024, 3, 31))


def frb(text, ctype="text/csv"):
    prov = FederalReserveBoardProvider(rate_limit_per_minute=0)
    prov._get = lambda params: httpx.Response(200, text=text, headers={"content-type": ctype})  # noqa: SLF001
    return prov


def test_frb_ddp_package_column_and_metadata():
    text = (FIX / "frb" / "h6_2024q1.csv").read_text(encoding="utf-8")
    df = frb(text).fetch_series(f"H6/{H6_PACKAGE}/M2.M", date(2024, 2, 1), date(2024, 3, 31))
    assert df.index.strftime("%Y-%m-%d").tolist() == ["2024-02-01", "2024-03-01"]
    assert df["value"].tolist() == [20921.7, 20965.9]
    meta = df.attrs["ddp_metadata"]
    assert meta["Unique Identifier"] == "H6/H6_M2/M2.M" and meta["Multiplier"] == "1e+09"


def test_frb_errors_and_missing_values():
    text = (FIX / "frb" / "h6_2024q1.csv").read_text(encoding="utf-8")
    with pytest.raises(DataUnavailableError, match="not in this DDP package"):
        frb(text).fetch_series(f"H6/{H6_PACKAGE}/M9.M", date(2024, 1, 1), date(2024, 3, 31))
    with pytest.raises(ProviderError, match="content type"):
        frb("<html/>", "text/html").fetch_series(f"H6/{H6_PACKAGE}/M2.M", date(2024, 1, 1), date(2024, 3, 31))
    with pytest.raises(ProviderError, match="unexpected CSV layout"):
        frb("a,b\n1,2\n").fetch_series(f"H6/{H6_PACKAGE}/M2.M", date(2024, 1, 1), date(2024, 3, 31))
    lines = text.splitlines()
    header = lines[5].split(",")
    col = header.index('"M2.M"')
    row = lines[7].split(",")
    row[col] = "ND"                                                            # synthetic: no data
    nd = "\n".join([*lines[:7], ",".join(row), *lines[8:]]) + "\n"
    df = frb(nd).fetch_series(f"H6/{H6_PACKAGE}/M2.M", date(2024, 1, 1), date(2024, 3, 31))
    assert pd.Timestamp("2024-02-01") not in df.index and len(df) == 2
    with pytest.raises(DataUnavailableError):
        FederalReserveBoardProvider().fetch_series("H6/notahash/M2.M", date(2024, 1, 1), date(2024, 3, 31))


def test_catalogues_capabilities_and_licences():
    for s in [*BLS_CATALOG, *FRB_CATALOG]:
        assert s.code == s.code.upper() and len(s.code) <= 60 and s.period_based and s.publication_lag_days > 30
    assert BLSProvider().supports(SeriesCapability) and FederalReserveBoardProvider().supports(SeriesCapability)
    assert license_info("bls")["confidence"] == "CONFIRMED" and "public domain" in license_info("frb")["terms"]
