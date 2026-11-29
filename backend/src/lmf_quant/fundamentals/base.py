"""Interfaces of phase B sources (separate from ``data/providers/base.DataProvider``, which is for prices).

* ``RegulatoryDataProvider``: the register of regulated companies (legal entity, registration code,
  status and its dates).
* ``FundamentalDataProvider``: periodic filings and the facts they report, each fact with its financial
  period and its filing (receipt) date.
* ``DocumentProvider``: where the original document of a filing can be obtained (link and format);
  the platform stores the reference, not the document.

One source may implement several interfaces (the CVM open-data portal implements the three). Every
provider returns RAW files (``RawFile``) and parses them into records; storing and point-in-time
querying are done by ``services/fundamentals.py`` and ``fundamentals/pit.py``, identical for all sources.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Protocol, runtime_checkable

import pandas as pd


@dataclass
class RawFile:
    filename: str
    content: bytes
    source_url: str | None
    retrieved_at: datetime


@dataclass
class RegistrationRecord:
    tax_id: str                     # digits only
    legal_name: str
    trade_name: str | None
    code: str                       # regulator's code (CVM: CD_CVM without leading zeros)
    registration_date: date | None
    status: str | None
    status_since: date | None
    cancel_date: date | None
    cancel_reason: str | None
    category: str | None
    category_since: date | None
    issuer_status: str | None
    issuer_status_since: date | None
    sector: str | None
    market_type: str | None
    control: str | None


@dataclass
class FilingRecord:
    tax_id: str
    filer_code: str
    filer_name: str
    form_type: str                  # DFP | ITR | 10-K | 10-Q | 20-F ...
    document_id: str                # CVM ID_DOC | SEC accession number
    version: int
    reference_date: date            # CVM DT_REFER | SEC reportDate (period of report)
    filing_date: date
    link: str | None
    accepted_at: datetime | None = None     # exact acceptance time (UTC) when the source gives it (SEC)
    tax_id_type: str = "CNPJ"


@dataclass
class ParsedFinancials:
    filings: list[FilingRecord]
    # one row per fact: document_id, statement, scope, account_code, account_name, fixed_account,
    # period_start, period_end, comparative, value, currency, reported_scale
    facts: pd.DataFrame
    report: dict = field(default_factory=dict)


@dataclass
class DocumentRef:
    link: str | None
    format: str
    note: str


@runtime_checkable
class RegulatoryDataProvider(Protocol):
    code: str
    regulator: str

    def fetch_register(self) -> RawFile: ...

    def parse_register(self, raw: RawFile) -> tuple[list[RegistrationRecord], dict]: ...


@runtime_checkable
class FundamentalDataProvider(Protocol):
    """Parses a raw file into filings and facts. How files are fetched is source-specific (CVM: one file per
    form and year; SEC: one bundle per company)."""

    code: str
    regulator: str

    def parse_financials(self, raw: RawFile, form: str | None = None) -> ParsedFinancials: ...


@runtime_checkable
class DocumentProvider(Protocol):
    code: str

    def document_ref(self, filing) -> DocumentRef: ...
