"""Issuer LEI enrichment (GLEIF, F5): stored WITHOUT schema change as a ``company_registrations`` row
(``regulator='GLEIF'``, ``code=<LEI>``; String(10)/String(20) fit; ``uq_registration_code`` keeps one company per LEI).

Link rule (data.providers.gleif): exact official identifier only - the company's CNPJ, formatted as the Receita
Federal writes it, registered with authority RA000681 in jurisdiction BR. Never by name. 0 matches: nothing stored;
>1 match: ambiguous, nothing stored; an LEI already linked to another company: conflict, nothing changed. Every
outcome is reported. The row is a CURRENT snapshot (``retrieved_at``); only ``registration_date`` (GLEIF initial
registration) is history.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.data.providers.gleif import CNPJ_AUTHORITY, GLEIFProvider, LEIRecord
from lmf_quant.database.models import Company, CompanyRegistration

REGULATOR = "GLEIF"


def _source(rec: LEIRecord) -> str:
    return (f"GLEIF API lei-records registeredAs={rec.registered_as} ({CNPJ_AUTHORITY}); golden copy "
            f"{rec.golden_copy or 'n/a'}; {rec.corroboration or 'corroboration n/a'}; CC0")[:200]


def link_company_lei(session: Session, company: Company, provider: GLEIFProvider | None = None) -> dict:
    """Look up and store the LEI of one company. Returns a report (never raises for 'not found'/'ambiguous')."""
    provider = provider or GLEIFProvider()
    report = {"company_id": company.id, "tax_id": company.tax_id, "tax_id_type": company.tax_id_type}
    if company.tax_id_type != "CNPJ":
        return {**report, "outcome": "unsupported", "reason": "only CNPJ (RA000681) is matched in F5"}
    records = provider.leis_for_cnpj(company.tax_id)
    if not records:
        return {**report, "outcome": "not_found"}
    if len(records) > 1:
        return {**report, "outcome": "ambiguous", "leis": sorted(r.lei for r in records)}
    rec = records[0]
    row = session.scalar(select(CompanyRegistration).where(CompanyRegistration.regulator == REGULATOR,
                                                           CompanyRegistration.code == rec.lei))
    if row is not None and row.company_id != company.id:
        return {**report, "outcome": "conflict", "lei": rec.lei, "linked_company_id": row.company_id}
    other = session.scalar(select(CompanyRegistration).where(CompanyRegistration.regulator == REGULATOR,
                                                             CompanyRegistration.company_id == company.id,
                                                             CompanyRegistration.code != rec.lei))
    if other is not None:
        return {**report, "outcome": "conflict", "lei": rec.lei, "stored_lei": other.code,
                "reason": "the company already has another LEI stored; not replaced silently"}
    if row is None:
        row = CompanyRegistration(company_id=company.id, regulator=REGULATOR, code=rec.lei, source=_source(rec))
        session.add(row)
        outcome = "linked"
    else:
        outcome = "refreshed"
    row.registration_date = rec.initial_registration
    row.status = (rec.registration_status or None) and rec.registration_status[:60]
    row.issuer_status = (rec.entity_status or None) and rec.entity_status[:100]
    row.source, row.retrieved_at = _source(rec), datetime.now(UTC)
    session.flush()
    return {**report, "outcome": outcome, "lei": rec.lei, "legal_name_at_gleif": rec.legal_name,
            "registration_status": rec.registration_status, "golden_copy": rec.golden_copy}


def link_leis(session: Session, provider: GLEIFProvider | None = None, limit: int | None = None) -> list[dict]:
    """Run ``link_company_lei`` for the CNPJ companies (optionally the first ``limit`` by id)."""
    provider = provider or GLEIFProvider()
    q = select(Company).where(Company.tax_id_type == "CNPJ").order_by(Company.id)
    if limit is not None:
        q = q.limit(limit)
    return [link_company_lei(session, c, provider) for c in session.scalars(q)]
