"""CVM open-data instrument reference adapter.

Two official datasets:

* ``cad_cia_aberta.csv`` (current register): identifies regulated COMPANIES, not listings. Its ``CATEG_REG`` is the
  issuer's registration category - the real values are only "Categoria A", "Categoria B" or blank (verified on the
  register downloaded 2026-10-06: 949 / 490 / 1239 rows). It says nothing about the instrument type, so no
  instrument classification (ETF, fund, ...) is derived from it; the raw category is returned in ``metadata``.
* ``fca_cia_aberta_valor_mobiliario`` (FCA, section 2 of Annex 22 of ICVM 480): the securities a company declares,
  with their B3 trading code and trading period - the issuer (CNPJ / CVM code) <-> traded security link. A row is
  usable from the next B3 session after the DT_RECEB of its document version (the DFP/ITR rule) and only while no
  later version of the same document is usable. The FCA has no ISIN: an ISIN is never inferred, and the link to a
  platform listing is made by ``services.fundamentals.ingest_fca`` (point-in-time ticker resolution), not here.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date

from lmf_quant.core.errors import AmbiguousSymbolError, DataUnavailableError
from lmf_quant.data.providers.base import (
    DataProvider,
    FundamentalsCapability,
    InstrumentReference,
    InstrumentReferenceCapability,
    ProviderCapabilities,
)
from lmf_quant.fundamentals.base import ParsedFinancials, RawFile, RegistrationRecord
from lmf_quant.fundamentals.cvm import (
    FCA_DATASET,
    REGISTER_URL,
    CVMOpenDataProvider,
    ParsedFCA,
    cnpj_digits,
    cvm_code,
)
from lmf_quant.fundamentals.pit import availability_date

_SUPPORTED = ("CNPJ", "CVM_CODE")


def _hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _valid(record: RegistrationRecord, as_of: date | None) -> bool:
    if as_of is None:
        return True
    return (record.registration_date is None or as_of >= record.registration_date) and (
        record.cancel_date is None or as_of <= record.cancel_date
    )


def usable_fca_documents(parsed: ParsedFCA, as_of: date | None) -> dict[str, dict]:
    """Document versions of an FCA file whose ``valor_mobiliario`` content is usable on ``as_of``:
    ID_DOC -> {version, filing_date, availability_date}. A version is usable from the next B3 session after its
    DT_RECEB and only while no later version of the same (CNPJ, DT_REFER) is usable; ``as_of=None`` = every
    version (current view). The file publishes only the latest version's rows, so when an earlier version is the
    one usable on ``as_of`` its content is simply absent (DATA NOT AVAILABLE), never taken from the later one."""
    best: dict[tuple[str, date], tuple[int, str, date, date]] = {}
    for f in parsed.filings:
        avail = availability_date(f.filing_date)
        if as_of is not None and avail > as_of:
            continue
        k = (f.tax_id, f.reference_date)
        if k not in best or f.version > best[k][0]:
            best[k] = (f.version, f.document_id, f.filing_date, avail)
    return {doc: {"version": v, "filing_date": fd, "availability_date": av} for v, doc, fd, av in best.values()}


class CVMInstrumentReferenceProvider(DataProvider):
    code = "cvm"
    name = "CVM open-data instrument reference"

    def __init__(self, timeout: float = 120.0):
        self._regulator = CVMOpenDataProvider(timeout=timeout)
        self._caps = ProviderCapabilities(
            instrument_reference=InstrumentReferenceCapability(
                supported=True,
                supported_identifiers=_SUPPORTED,
            ),
            fundamentals=FundamentalsCapability(supported=True, point_in_time=True),
            notes=(
                f"Official CVM open data ({REGISTER_URL}); register is a current snapshot and "
                "DFP/ITR facts retain filing and availability dates. FCA valor_mobiliario links an "
                "issuer (CNPJ/CVM code) to the B3 trading codes it declares, point in time by DT_RECEB; "
                "no ISIN and no prices."
            ),
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    @staticmethod
    def _identifier(identifier_type: str, value: str) -> tuple[str, str]:
        kind = identifier_type.strip().upper()
        if kind == "CNPJ":
            return kind, cnpj_digits(value)
        if kind in {"CVM", "CVM_CODE"}:
            return "CVM_CODE", cvm_code(value)
        raise DataUnavailableError(
            f"DATA NOT AVAILABLE: CVM register has no supported identifier '{identifier_type}'."
        )

    def _references(self, raw: RawFile, identifier_type: str, identifier_value: str,
                    as_of: date | None) -> list[InstrumentReference]:
        records, _ = self._regulator.parse_register(raw)
        matches = [
            r for r in records
            if _valid(r, as_of)
            and ((identifier_type == "CNPJ" and r.tax_id == identifier_value)
                 or (identifier_type == "CVM_CODE" and r.code == identifier_value))
        ]
        if not matches:
            raise DataUnavailableError(
                f"DATA NOT AVAILABLE: CVM identifier {identifier_type}={identifier_value} has no record"
                + (f" valid on {as_of.isoformat()}." if as_of else ".")
            )
        if len(matches) > 1:
            raise AmbiguousSymbolError(
                f"CVM identifier {identifier_type}={identifier_value} has {len(matches)} valid records."
            )
        r = matches[0]
        raw_hash = hashlib.sha256(raw.content).hexdigest()
        normalized = {
            "identifier_type": identifier_type,
            "identifier_value": identifier_value,
            "owner_type": "company",
            "name": r.legal_name,
            # CATEG_REG is the issuer's registration category (Categoria A / B), not an instrument class
            "classification": None,
            "classification_source": None,
            "valid_from": r.registration_date,
            "valid_to": r.cancel_date,
            "source": "CVM",
            "dataset": "cad_cia_aberta",
        }
        metadata = {"cvm_code": r.code, "registration_category": r.category,
                    "registration_category_since": r.category_since}
        normalized_hash = _hash({**normalized, "metadata": metadata})
        return [InstrumentReference(
            **normalized,
            metadata=metadata,
            security_id=None,
            listing_id=None,
            retrieved_at=raw.retrieved_at.date(),
            raw_hash=raw_hash,
            normalized_hash=normalized_hash,
        )]

    def parse_instrument_reference(
        self, raw: RawFile, identifier_type: str, identifier_value: str, as_of: date | None = None
    ) -> list[InstrumentReference]:
        kind, value = self._identifier(identifier_type, identifier_value)
        return self._references(raw, kind, value, as_of)

    def fetch_instrument_reference(
        self, identifier_type: str, identifier_value: str, as_of: date | None = None
    ) -> list[InstrumentReference]:
        kind, value = self._identifier(identifier_type, identifier_value)
        raw = self._regulator.fetch_register()
        return self._references(raw, kind, value, as_of)

    # --- FCA valor_mobiliario: issuer -> traded securities ------------------------------------------------
    def fetch_fca(self, year: int) -> RawFile:
        self.require_capability(InstrumentReferenceCapability, "fetch_fca", str(year))
        return self._regulator.fetch_fca(year)

    def parse_fca(self, raw: RawFile) -> ParsedFCA:
        return self._regulator.parse_fca(raw)

    def parse_traded_securities(
        self, raw: RawFile, identifier_type: str, identifier_value: str, as_of: date | None = None
    ) -> list[InstrumentReference]:
        """The B3 trading codes an issuer (CNPJ or CVM code) declares in an FCA file, as known on ``as_of``: one
        reference per (ticker, trading period) row, ``owner_type='security'``, listing/security ids None (the
        platform link is ``services.fundamentals.ingest_fca``). Rows without a B3-shaped code are not returned.
        Nothing usable on ``as_of`` -> DataUnavailableError (DATA NOT AVAILABLE)."""
        kind, value = self._identifier(identifier_type, identifier_value)
        parsed = self._regulator.parse_fca(raw)
        companies = {f.tax_id for f in parsed.filings if (kind == "CNPJ" and f.tax_id == value)
                     or (kind == "CVM_CODE" and f.filer_code == value)}
        if len(companies) > 1:
            raise AmbiguousSymbolError(f"CVM identifier {kind}={value} names {len(companies)} CNPJs in the FCA index.")
        usable = usable_fca_documents(parsed, as_of)
        rows = [s for s in parsed.securities if s.tax_id in companies and s.document_id in usable and s.ticker]
        if not rows:
            raise DataUnavailableError(
                f"DATA NOT AVAILABLE: no B3 trading code declared in {raw.filename} for {kind}={value}"
                + (f" usable on {as_of.isoformat()}" if as_of else "")
                + " (the file publishes only each document's latest version)."
            )
        raw_hash = hashlib.sha256(raw.content).hexdigest()
        out = []
        for s in rows:
            doc = usable[s.document_id]
            normalized = {
                "identifier_type": kind, "identifier_value": value, "owner_type": "security",
                "name": s.company_name, "classification": None, "classification_source": None,
                "valid_from": s.trading_start, "valid_to": s.trading_end, "source": "CVM", "dataset": FCA_DATASET,
            }
            metadata = {
                "ticker": s.ticker, "raw_ticker": s.raw_ticker, "tax_id": s.tax_id, "security_type": s.security_type,
                "preferred_class": s.preferred_class, "market": s.market, "administrator": s.administrator,
                "segment": s.segment, "listing_start": s.listing_start, "listing_end": s.listing_end,
                "document_id": s.document_id, "version": s.version, "reference_date": s.reference_date,
                "filing_date": doc["filing_date"], "availability_date": doc["availability_date"],
            }
            out.append(InstrumentReference(
                **normalized, metadata=metadata, security_id=None, listing_id=None,
                retrieved_at=raw.retrieved_at.date(), raw_hash=raw_hash,
                normalized_hash=_hash({**normalized, "metadata": metadata}),
            ))
        return out

    # --- DFP / ITR ----------------------------------------------------------------------------------------
    def fetch_financials(self, form: str, year: int) -> RawFile:
        self.require_capability(FundamentalsCapability, "fetch_financials", f"{form}/{year}")
        return self._regulator.fetch_financials(form, year)

    def fetch_register(self) -> RawFile:
        return self._regulator.fetch_register()

    def parse_register(self, raw: RawFile) -> tuple[list[RegistrationRecord], dict]:
        return self._regulator.parse_register(raw)

    def parse_financials(self, raw: RawFile, form: str | None = None) -> ParsedFinancials:
        if form is None:
            raise DataUnavailableError(
                "DATA NOT AVAILABLE: CVM financial files require an explicit form (DFP or ITR)."
            )
        self.require_capability(FundamentalsCapability, "parse_financials", form)
        return self._regulator.parse_financials(raw, form)
