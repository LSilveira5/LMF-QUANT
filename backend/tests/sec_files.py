"""Synthetic SEC EDGAR bundles in the EXACT JSON layout of data.sec.gov (submissions + companyfacts), verified
against the real Apple (CIK 0000320193) responses on 2026-09-25. Values are SYNTHETIC."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from lmf_quant.fundamentals.base import RawFile

CIK = "9999999"
NAME = "TESTCO INC"
EIN = "123456789"


def filing(accn, form, filing_date, report_date, accepted):
    return {"accessionNumber": accn, "filingDate": filing_date, "reportDate": report_date,
            "acceptanceDateTime": accepted, "form": form, "primaryDocument": f"{accn}.htm"}


def fact(val, end, accn, form, filed, start=None, fy=2025, fp="FY"):
    e = {"end": end, "val": val, "accn": accn, "fy": fy, "fp": fp, "form": form, "filed": filed}
    if start:
        e["start"] = start
    return e


def bundle(filings: list[dict], facts: dict[str, list[dict]], units: dict[str, str] | None = None, cik=CIK,
           name=NAME, ein=EIN, pages: list[dict] | None = None, dei: dict[str, list[dict]] | None = None,
           tickers: list[str] | None = None) -> RawFile:
    cols = ["accessionNumber", "filingDate", "reportDate", "acceptanceDateTime", "form", "primaryDocument"]
    recent = {c: [f[c] for f in filings] for c in cols}
    subs = {"cik": cik.zfill(10), "entityType": "operating", "sicDescription": "Services", "name": name,
            "tickers": tickers or ["TSTX"], "exchanges": ["Nasdaq"], "ein": ein, "category": "Large accelerated filer",
            "fiscalYearEnd": "1231", "stateOfIncorporation": "DE",
            "filings": {"recent": recent, "files": []}}
    cf = {"cik": int(cik), "entityName": name,
          "facts": {"us-gaap": {tag: {"label": tag, "description": "", "units": {(units or {}).get(tag, "USD"): v}}
                                for tag, v in facts.items()}}}
    if dei:
        cf["facts"]["dei"] = {tag: {"label": tag, "description": "", "units": {"shares": v}} for tag, v in dei.items()}
    b = {"cik": cik.zfill(10), "submissions": subs, "pages": pages or [], "companyfacts": cf}
    return RawFile(f"sec_CIK{cik.zfill(10)}.json", json.dumps(b, sort_keys=True).encode(), None,
                   datetime(2026, 9, 25, tzinfo=UTC))
