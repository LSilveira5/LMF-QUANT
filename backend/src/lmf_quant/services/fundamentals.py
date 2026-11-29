"""Ingestion of regulatory files into the company master, filings and point-in-time facts (phase B).

Rules
-----
* Every file is kept on disk by its SHA-256 (``<data_dir>/regulatory/<provider>/<sha>.<ext>``) and
  recorded in ``fundamental_ingestions`` with the parse report: the lineage of every fact.
* Filings are APPEND-ONLY by document id: a restatement is a new row. A document already stored keeps
  its receipt date; a file stating another date for it is reported as a conflict, never applied.
* Facts are written once per filing version. A version already holding facts is not rewritten; a
  file with different values for the same version is reported as a conflict.
* A company (legal entity) is created from the register, or from a filing index when the register
  has not been ingested yet (``source`` says which). Nothing is inferred: securities are linked to
  their issuer explicitly (``link_security``), with the source of the link.
* CVM FCA (``ingest_fca``): the issuer's declared B3 trading codes, read point in time (``FCA_LINK_RULE``), link a
  listing's security to its issuer through ``link_security`` with the FCA document/version/DT_RECEB as source. An
  existing different link is reported as a conflict, never overwritten.
"""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import pandas as pd
from sqlalchemy import func, insert, select
from sqlalchemy.orm import Session

from lmf_quant.config import get_settings
from lmf_quant.core.errors import NotFoundError, ValidationError
from lmf_quant.database.models import (
    Company,
    CompanyRegistration,
    Filing,
    FundamentalFact,
    FundamentalIngestion,
    Security,
)
from lmf_quant.fundamentals.base import FundamentalDataProvider, RawFile, RegulatoryDataProvider
from lmf_quant.fundamentals.pit import AVAILABILITY_RULE, availability_for

BATCH = 20_000


def _store(raw: RawFile, provider: str, data_dir: str | None) -> tuple[str, str]:
    sha = hashlib.sha256(raw.content).hexdigest()
    ext = raw.filename.rsplit(".", 1)[-1].lower() if "." in raw.filename else "bin"
    rel = f"regulatory/{provider}/{sha}.{ext}"
    path = Path(data_dir or get_settings().data_dir) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(raw.content)
    return sha, rel


def _ingestion(session, provider, dataset, year, raw, sha, rel, report) -> FundamentalIngestion:
    row = FundamentalIngestion(provider=provider, dataset=dataset, year=year, filename=raw.filename, sha256=sha,
                               stored_as=rel, source_url=raw.source_url, bytes=len(raw.content), report=report,
                               retrieved_at=raw.retrieved_at)
    session.add(row)
    session.flush()
    return row


def company_by_tax_id(session: Session, tax_id: str, tax_id_type: str = "CNPJ") -> Company | None:
    return session.scalar(select(Company).where(Company.tax_id_type == tax_id_type, Company.tax_id == tax_id))


def _ensure_company(session, tax_id: str, name: str, source: str, trade_name: str | None = None,
                    tax_id_type: str = "CNPJ", country: str | None = "BR") -> Company:
    c = company_by_tax_id(session, tax_id, tax_id_type)
    if c is None:
        c = Company(tax_id_type=tax_id_type, tax_id=tax_id, country=country, legal_name=name or tax_id,
                    trade_name=trade_name, source=source)
        session.add(c)
        session.flush()
    return c


def ingest_register(session: Session, provider: RegulatoryDataProvider, raw: RawFile,
                    data_dir: str | None = None) -> dict:
    """Company master from the regulator's register (CVM: cad_cia_aberta.csv)."""
    records, report = provider.parse_register(raw)
    sha, rel = _store(raw, provider.code, data_dir)
    source = f"{provider.regulator} register {raw.filename} (sha256 {sha[:12]})"
    created = updated = 0
    for r in records:
        c = company_by_tax_id(session, r.tax_id)
        if c is None:
            c = _ensure_company(session, r.tax_id, r.legal_name, source, r.trade_name)
            created += 1
        elif r.cancel_date is None:              # the active registration names the entity
            c.legal_name, c.trade_name = r.legal_name or c.legal_name, r.trade_name or c.trade_name
        reg = session.scalar(select(CompanyRegistration).where(CompanyRegistration.regulator == provider.regulator,
                                                                CompanyRegistration.code == r.code))
        vals = {k: getattr(r, k) for k in ("registration_date", "status", "status_since", "cancel_date",
                                            "cancel_reason", "category", "category_since", "issuer_status",
                                            "issuer_status_since", "sector", "market_type", "control")}
        if reg is None:
            session.add(CompanyRegistration(company_id=c.id, regulator=provider.regulator, code=r.code, source=source,
                                            retrieved_at=raw.retrieved_at, **vals))
        else:
            if reg.company_id != c.id:
                report.setdefault("conflicts", []).append({"code": r.code, "reason": "code now under another CNPJ"})
                continue
            for k, v in vals.items():             # current-state snapshot: refreshed, dated fields kept as given
                setattr(reg, k, v)
            reg.source, reg.retrieved_at = source, raw.retrieved_at
            updated += 1
    report.update({"companies_created": created, "registrations_updated": updated,
                   "note": "the register is a current snapshot; only its dated fields are history"})
    ing = _ingestion(session, provider.code, "register", None, raw, sha, rel, report)
    session.flush()
    return {"ingestion_id": ing.id, "sha256": sha, **report}


def ingest_financials(session: Session, provider: FundamentalDataProvider, raw: RawFile, form: str,
                      data_dir: str | None = None) -> dict:
    """Filings (every version in the index) and the facts of the versions whose values are published."""
    parsed = provider.parse_financials(raw, form)
    sha, rel = _store(raw, provider.code, data_dir)
    report = dict(parsed.report)
    report["availability_rule"] = AVAILABILITY_RULE
    ing = _ingestion(session, provider.code, form.lower(), report.get("year"), raw, sha, rel, report)
    source = f"{provider.regulator} {form} index {raw.filename}"
    report.update(_ingest_parsed(session, provider.regulator, parsed, ing, source, raw.retrieved_at))
    ing.report = report
    session.flush()
    return {"ingestion_id": ing.id, "sha256": sha, **report}


def _ingest_parsed(session: Session, regulator: str, parsed, ing: FundamentalIngestion, source: str, retrieved_at,
                   company: Company | None = None) -> dict:
    """Filings and facts of a parsed file (shared by every regulator). ``company``: the filer, when the
    file is a single company's (SEC); otherwise each filing's company is found or created by tax id."""
    existing = {d: f for d, f in session.execute(
        select(Filing.document_id, Filing).where(Filing.regulator == regulator,
                                                 Filing.document_id.in_([f.document_id for f in parsed.filings])))}
    companies: dict[str, Company] = {}
    new_filings = 0
    conflicts = []
    by_doc: dict[str, Filing] = {}
    for rec in parsed.filings:
        c = company or companies.get(rec.tax_id) or _ensure_company(session, rec.tax_id, rec.filer_name, source,
                                                                    tax_id_type=rec.tax_id_type)
        companies[rec.tax_id] = c
        if company is None and not session.scalar(select(func.count()).select_from(CompanyRegistration).where(
                CompanyRegistration.regulator == regulator, CompanyRegistration.code == rec.filer_code)):
            session.add(CompanyRegistration(company_id=c.id, regulator=regulator, code=rec.filer_code,
                                            source=source, retrieved_at=retrieved_at))
            session.flush()
        f = existing.get(rec.document_id)
        if f is not None:
            if (f.filing_date, f.version, f.reference_date) != (rec.filing_date, rec.version, rec.reference_date):
                conflicts.append({"document_id": rec.document_id, "stored": [str(f.filing_date), f.version],
                                  "file": [str(rec.filing_date), rec.version]})
            by_doc[rec.document_id] = f
            continue
        avail, basis = availability_for(regulator, rec.filing_date, rec.accepted_at)
        f = Filing(company_id=c.id, regulator=regulator, form_type=rec.form_type, document_id=rec.document_id,
                   version=rec.version, reference_date=rec.reference_date, filing_date=rec.filing_date,
                   availability_date=avail, accepted_at=rec.accepted_at, availability_basis=basis,
                   filer_code=rec.filer_code, filer_name=rec.filer_name, link=rec.link, values_published=False,
                   ingestion_id=ing.id)
        session.add(f)
        by_doc[rec.document_id] = f
        new_filings += 1
    session.flush()

    facts = parsed.facts
    written = skipped_versions = added_statements = 0
    if len(facts):
        for doc, g in facts.groupby("document_id", sort=False):
            f = by_doc.get(doc)
            if f is None:
                continue
            stored = dict(session.execute(select(FundamentalFact.statement, func.count())
                                          .where(FundamentalFact.filing_id == f.id)
                                          .group_by(FundamentalFact.statement)).all())
            if stored:
                # a statement already stored for this version is never rewritten; one not yet stored (e.g. a
                # statement the platform started to read later, like CAPITAL) is added
                in_file = g.groupby("statement").size()
                for st, n in in_file.items():
                    if st in stored and stored[st] != n:
                        conflicts.append({"document_id": doc, "statement": st,
                                          "reason": f"{stored[st]} facts stored, {n} in file"})
                g = g[~g["statement"].isin(list(stored))]
                if g.empty:
                    skipped_versions += 1
                    continue
                added_statements += 1
            f.values_published = True
            rows = g.assign(filing_id=f.id, company_id=f.company_id, report_date=f.reference_date,
                            filing_date=f.filing_date, availability_date=f.availability_date)
            rows = rows.drop(columns="document_id")
            rows = rows.astype(object).where(pd.notna(rows), None).to_dict("records")
            for i in range(0, len(rows), BATCH):
                session.execute(insert(FundamentalFact), rows[i:i + BATCH])
            written += len(rows)
    unpublished = sum(1 for f in by_doc.values() if not f.values_published)
    session.flush()
    return {"filings_in_index": len(parsed.filings), "filings_new": new_filings, "facts_written": written,
            "versions_already_stored": skipped_versions, "versions_with_statements_added": added_statements,
            "versions_without_published_values": unpublished,
            "conflicts": conflicts}


def link_security(session: Session, security_id: int, company_id: int, source: str) -> Security:
    """Issuer of a security (explicit, with its source: e.g. 'CVM FRE item 18' or 'B3 issuer page')."""
    if not source or not source.strip():
        raise ValidationError("State the source of the security -> issuer link.")
    sec, comp = session.get(Security, security_id), session.get(Company, company_id)
    if sec is None or comp is None:
        raise NotFoundError("Security or company not found.")
    if sec.company_id is not None and sec.company_id != company_id:
        raise ValidationError(f"Security {security_id} is already linked to company {sec.company_id}.")
    sec.company_id, sec.company_link_source = company_id, source.strip()
    session.flush()
    return sec


FCA_LINK_RULE = ("CVM FCA valor_mobiliario: a row is usable from the next B3 session after the DT_RECEB of its "
                 "document version, and only while no later version of that document is usable on as_of; its B3 "
                 "ticker is resolved to a listing with resolve_symbol('<ticker>:BVMF', period=(trading start, "
                 "trading end or as_of)) - historical, no ever-carried fallback; never by name.")


def _fca_evidence(doc: str, version: int, filing_date: date, avail: date, ticker: str, filename: str,
                  sha: str, resolution: str | None = None) -> str:
    """``link_source`` of an FCA link (``securities.company_link_source`` is String(200)). ``resolution``: the
    ticker resolution status (``ResolutionStatus``), placed before the file name so it survives the cut."""
    res = f" [{resolution}]" if resolution else ""
    s = (f"CVM FCA valor_mobiliario doc {doc} v{version} DT_RECEB {filing_date.isoformat()} "
         f"(usable {avail.isoformat()}) ticker {ticker}{res}; {filename} sha256 {sha[:12]}")
    return s[:200]


def _resolution(how: dict | None) -> dict:
    """The part of a ``resolve_symbol_explained`` record kept in the FCA report (per ticker)."""
    how = how or {}
    return {k: how.get(k) for k in ("status", "identifier_type", "basis", "resolution_source", "reason")}


def ingest_fca(session: Session, provider, raw: RawFile, as_of: date | None = None,
               data_dir: str | None = None) -> dict:
    """CVM FCA (``fca_cia_aberta_<year>.zip``): its document versions are stored as filings (form FCA, append-only,
    availability by the CVM rule) and each declared B3 trading code links the listing's security to the issuer.

    ``as_of`` (default: the retrieval date): only document versions usable on ``as_of`` are read (``FCA_LINK_RULE``);
    a version superseded by a later stored version usable on ``as_of`` is not read. Per (issuer, ticker) the
    outcome is recorded in the ingestion report - linked | already_linked | conflict (security linked to another
    issuer: reported, never overwritten) | ambiguous (AmbiguousSymbolError, or several issuers declare the
    security) | data_not_available (no listing carried the ticker in the trading period, ticker never registered,
    trading period not stated, listing without security) | not_usable_on_as_of | not_b3. Nothing is linked by
    name. Every outcome that reached the ticker resolution carries ``resolution`` (``resolve_symbol_explained``:
    status TEMPORAL_MATCH | UNBOUNDED | AMBIGUOUS | UNRESOLVED, identifier type, basis, source, reason); the report
    counts them in ``resolution_counts``. An UNBOUNDED single candidate is accepted for the link, with
    ``resolution_note`` and the status written into the link evidence (``[UNBOUNDED]``)."""
    from lmf_quant.core.enums import ResolutionStatus
    from lmf_quant.core.errors import AmbiguousSymbolError, DataUnavailableError
    from lmf_quant.data.providers.cvm import usable_fca_documents
    from lmf_quant.database import repositories as repo
    from lmf_quant.fundamentals.base import ParsedFinancials

    parsed = provider.parse_fca(raw)
    sha, rel = _store(raw, provider.code, data_dir)
    as_of = as_of or raw.retrieved_at.date()
    report = dict(parsed.report)
    report.update({"as_of": as_of.isoformat(), "availability_rule": AVAILABILITY_RULE, "link_rule": FCA_LINK_RULE})
    # a copy: the final report is assigned at the end (a mutated same object would not be seen as a change)
    ing = _ingestion(session, provider.code, "fca", report.get("year"), raw, sha, rel, dict(report))
    source = f"CVM FCA index {raw.filename} (sha256 {sha[:12]})"
    stored = _ingest_parsed(session, "CVM", ParsedFinancials(parsed.filings, pd.DataFrame(), {}), ing, source,
                            raw.retrieved_at)
    stored.pop("versions_without_published_values", None)          # FCA has no statement values
    stored.pop("facts_written", None)
    report["filings"] = stored

    # versions usable on as_of: by the file, then by the STORED filings (append-only: a stored receipt date wins;
    # a later version ingested from another file supersedes the file's)
    usable = usable_fca_documents(parsed, as_of)
    stored_f = {f.document_id: f for f in session.scalars(select(Filing).where(
        Filing.regulator == "CVM", Filing.document_id.in_(list(usable) or [""])))}
    for doc in list(usable):
        f = stored_f.get(doc)
        if f is None or f.availability_date > as_of:
            usable.pop(doc)
            continue
        newer = session.scalar(select(func.max(Filing.version)).where(
            Filing.company_id == f.company_id, Filing.regulator == "CVM", Filing.form_type == "FCA",
            Filing.reference_date == f.reference_date, Filing.availability_date <= as_of))
        if newer is not None and newer > f.version:
            usable.pop(doc)
            continue
        usable[doc] = {"version": f.version, "filing_date": f.filing_date, "availability_date": f.availability_date}

    # (issuer, ticker) -> trading periods of the usable rows
    groups: dict[tuple[str, str], list] = {}
    outcomes: list[dict] = []
    for s in parsed.securities:
        if not s.ticker:
            continue
        if s.document_id not in usable:
            outcomes.append({"tax_id": s.tax_id, "ticker": s.ticker, "document_id": s.document_id,
                             "status": "not_usable_on_as_of",
                             "reason": f"DATA NOT AVAILABLE: document version {s.version} not usable on "
                                       f"{as_of.isoformat()} (received later or superseded)"})
            continue
        if s.administrator != "B3":
            outcomes.append({"tax_id": s.tax_id, "ticker": s.ticker, "document_id": s.document_id,
                             "status": "not_b3", "reason": f"administrator {s.administrator!r}, not B3"})
            continue
        groups.setdefault((s.tax_id, s.ticker), []).append(s)

    resolved: dict[tuple[str, str], tuple] = {}
    for (tax_id, ticker), rows in sorted(groups.items()):
        doc = rows[0].document_id
        base = {"tax_id": tax_id, "ticker": ticker, "document_id": doc, "version": usable[doc]["version"],
                "security_types": sorted({r.security_type for r in rows if r.security_type})}
        starts = [r.trading_start for r in rows if r.trading_start is not None]
        if not starts:
            outcomes.append({**base, "status": "data_not_available",
                             "reason": "DATA NOT AVAILABLE: trading start not stated (Data_Inicio_Negociacao blank)"})
            continue
        ends = [r.trading_end for r in rows]
        start = min(starts)
        end = as_of if any(e is None for e in ends) else min(max(ends), as_of)
        base["period"] = [start.isoformat(), end.isoformat()]
        if start > end:
            outcomes.append({**base, "status": "data_not_available",
                             "reason": f"DATA NOT AVAILABLE: trading period [{start}, {end}] not before as_of"})
            continue
        try:
            asset, _, how = repo.resolve_symbol_explained(session, f"{ticker}:BVMF", period=(start, end))
        except AmbiguousSymbolError as exc:
            outcomes.append({**base, "status": "ambiguous", "resolution": _resolution(getattr(exc, "resolution", None)),
                             "reason": str(exc)[:500]})
            continue
        except DataUnavailableError as exc:
            outcomes.append({**base, "status": "data_not_available",
                             "resolution": _resolution(getattr(exc, "resolution", None)), "reason": str(exc)[:500]})
            continue
        except ValidationError as exc:              # no listing ever carried the ticker
            outcomes.append({**base, "status": "data_not_available",
                             "resolution": _resolution(getattr(exc, "resolution", None)),
                             "reason": f"DATA NOT AVAILABLE: {str(exc)[:480]}"})
            continue
        base["resolution"] = _resolution(how)
        if asset is None or asset.security_id is None:
            outcomes.append({**base, "status": "data_not_available", "listing_id": asset.id if asset else None,
                             "reason": "DATA NOT AVAILABLE: the listing has no security"})
            continue
        # UNBOUNDED (one listing, matched only through a validity of unknown start): accepted for the link -
        # there is a single candidate - but recorded as such in the outcome and in the link evidence
        if how["status"] == ResolutionStatus.UNBOUNDED.value:
            base["resolution_note"] = ("UNBOUNDED: single listing matched only through a validity of unknown start "
                                       "(not point-in-time evidence); accepted for the issuer link, recorded")
        resolved[(tax_id, ticker)] = (asset, base)

    claims: dict[int, set[str]] = {}
    for (tax_id, _), (asset, _) in resolved.items():
        claims.setdefault(asset.security_id, set()).add(tax_id)
    for (tax_id, ticker), (asset, base) in sorted(resolved.items()):
        base = {**base, "listing_id": asset.id, "security_id": asset.security_id}
        if len(claims[asset.security_id]) > 1:
            outcomes.append({**base, "status": "ambiguous",
                             "reason": f"security declared by {len(claims[asset.security_id])} issuers in this file: "
                                       f"{sorted(claims[asset.security_id])}"})
            continue
        company = company_by_tax_id(session, tax_id)
        sec = session.get(Security, asset.security_id)
        doc = base["document_id"]
        evidence = _fca_evidence(doc, usable[doc]["version"], usable[doc]["filing_date"],
                                 usable[doc]["availability_date"], ticker, raw.filename, sha,
                                 base["resolution"]["status"])
        if sec.company_id is None:
            link_security(session, sec.id, company.id, evidence)
            outcomes.append({**base, "status": "linked", "company_id": company.id, "evidence": evidence})
        elif sec.company_id == company.id:
            outcomes.append({**base, "status": "already_linked", "company_id": company.id,
                             "existing_source": sec.company_link_source, "evidence": evidence})
        else:
            outcomes.append({**base, "status": "conflict", "company_id": company.id,
                             "linked_company_id": sec.company_id, "existing_source": sec.company_link_source,
                             "evidence": evidence,
                             "reason": "security already linked to another issuer: NOT overwritten"})
    counts: dict[str, int] = {}
    res_counts: dict[str, int] = {}
    for o in outcomes:
        counts[o["status"]] = counts.get(o["status"], 0) + 1
        if o.get("resolution"):
            k = o["resolution"]["status"] or "NONE"
            res_counts[k] = res_counts.get(k, 0) + 1
    report.update({"usable_documents": len(usable), "link_counts": counts, "resolution_counts": res_counts,
                   "links": outcomes})
    ing.report = report
    session.flush()
    return {"ingestion_id": ing.id, "sha256": sha, **report}


FCA_SAMPLES = 10


def _parse_years(spec: str) -> list[int]:
    """``2010-2026`` | ``2024`` | ``2010,2012,2020-2022`` -> sorted distinct years (FCA files exist since 2010)."""
    years: set[int] = set()
    for part in filter(None, (p.strip() for p in spec.split(","))):
        lo, sep, hi = part.partition("-")
        try:
            a, b = int(lo), int(hi) if sep else int(lo)
        except ValueError as exc:
            raise ValidationError(f"invalid year or range {part!r} (e.g. 2010-2026)") from exc
        if a > b:
            raise ValidationError(f"year range {part!r} starts after it ends")
        if a < 2010:
            raise ValidationError(f"FCA files exist since 2010 (got {a})")
        years.update(range(a, b + 1))
    if not years:
        raise ValidationError("no year given")
    return sorted(years)


def fca_summary(rep: dict, seconds: float, nbytes: int) -> dict:
    """Compact view of an ``ingest_fca`` report (the full one stays in ``fundamental_ingestions.report``)."""
    links = rep.get("links", [])

    def sample(status: str) -> list[dict]:
        return [{k: o.get(k) for k in ("ticker", "tax_id", "company_id", "linked_company_id", "listing_id",
                                        "security_id", "reason")} | {"resolution": (o.get("resolution") or {})
                                                                     .get("status")}
                for o in links if o["status"] == status][:FCA_SAMPLES]
    return {"ingestion_id": rep.get("ingestion_id"), "sha256": rep.get("sha256"), "bytes": nbytes,
            "seconds": round(seconds, 1), "as_of": rep.get("as_of"), "index_rows": rep.get("index_rows"),
            "documents_in_index": rep.get("filings", {}).get("filings_in_index"),
            "filings_new": rep.get("filings", {}).get("filings_new"),
            "filing_conflicts": len(rep.get("filings", {}).get("conflicts", [])),
            "usable_documents": rep.get("usable_documents"), "rows": rep.get("rows"),
            "rejected": rep.get("rejected"), "tickers_valid": rep.get("tickers_valid"),
            "tickers_blank": rep.get("tickers_blank"), "tickers_not_b3_shaped": rep.get("tickers_not_b3_shaped"),
            "link_counts": rep.get("link_counts"), "resolution_counts": rep.get("resolution_counts"),
            "unbounded_linked": sum(1 for o in links if o["status"] == "linked"
                                    and (o.get("resolution") or {}).get("status") == "UNBOUNDED"),
            "conflicts": sample("conflict"), "ambiguous": sample("ambiguous")}


def main(argv: list[str] | None = None) -> None:
    """``python -m lmf_quant.services.fundamentals fca --years 2010-2026 [--as-of YYYY-MM-DD]``: download the CVM
    FCA file of each year, ingest it (``ingest_fca``) and commit it year by year; prints one JSON summary per
    year (the full report is stored in ``fundamental_ingestions``) and a total. A year whose file is not
    available is reported as an error for that year and nothing of it is written."""
    import argparse
    import json
    import time

    from lmf_quant.core.errors import LMFError
    from lmf_quant.data.licensing import dataset_license_info
    from lmf_quant.data.providers.cvm import CVMInstrumentReferenceProvider
    from lmf_quant.database.session import _session_factory

    ap = argparse.ArgumentParser(prog="python -m lmf_quant.services.fundamentals",
                                 description="Ingest CVM regulatory datasets")
    ap.add_argument("dataset", choices=["fca"], help="fca: Formulário Cadastral valor_mobiliario (issuer links)")
    ap.add_argument("--years", required=True, help="2010-2026 | 2024 | 2010,2015-2016")
    ap.add_argument("--as-of", type=date.fromisoformat, default=None,
                    help="read only document versions usable on this date (default: each file's retrieval date)")
    ap.add_argument("--data-dir", default=None, help="where raw files are kept (default: settings.data_dir)")
    args = ap.parse_args(argv)
    try:
        years = _parse_years(args.years)
    except ValidationError as exc:
        ap.error(str(exc))
    lic = dataset_license_info("cvm", "fca_cia_aberta")
    if not lic or lic.get("status") != "permitted":
        raise SystemExit("CVM FCA dataset licence not recorded as permitted (data.licensing.DATASET_LICENSES)")
    print(json.dumps({"dataset": "fca", "years": years, "license": lic["license"], "source": lic["source"]},
                     ensure_ascii=False), flush=True)
    provider = CVMInstrumentReferenceProvider()
    s = _session_factory()()
    total = {"years_ok": 0, "years_failed": [], "bytes": 0, "seconds": 0.0, "link_counts": {},
             "resolution_counts": {}}
    try:
        for year in years:
            t0 = time.monotonic()
            try:
                raw = provider.fetch_fca(year)
                rep = ingest_fca(s, provider, raw, as_of=args.as_of, data_dir=args.data_dir)
                s.commit()
            except LMFError as exc:
                s.rollback()
                total["years_failed"].append({"year": year, "error": str(exc)[:300]})
                print(json.dumps({str(year): {"error": str(exc)[:300]}}, ensure_ascii=False), flush=True)
                continue
            out = fca_summary(rep, time.monotonic() - t0, len(raw.content))
            total["years_ok"] += 1
            total["bytes"] += out["bytes"]
            total["seconds"] += out["seconds"]
            for key in ("link_counts", "resolution_counts"):
                for k, v in (out[key] or {}).items():
                    total[key][k] = total[key].get(k, 0) + v
            print(json.dumps({str(year): out}, default=str, ensure_ascii=False), flush=True)
    finally:
        s.close()
    total["seconds"] = round(total["seconds"], 1)
    print(json.dumps({"total": total}, default=str, ensure_ascii=False), flush=True)


def filings_of(session: Session, company_id: int, form: str | None = None, reported_until: date | None = None):
    q = select(Filing).where(Filing.company_id == company_id)
    if form:
        q = q.where(Filing.form_type == form)
    if reported_until:
        q = q.where(Filing.reference_date <= reported_until)
    return session.scalars(q.order_by(Filing.reference_date, Filing.version)).all()


def ingest_sec_company(session: Session, provider, cik: str | int | None = None, raw: RawFile | None = None,
                       data_dir: str | None = None) -> dict:
    """One SEC filer: company (EIN when the SEC states it, else CIK) + CIK registration, every accession with
    XBRL facts (acceptance time kept), and the facts. ``raw``: a bundle already fetched (``fetch_company``)."""
    raw = raw if raw is not None else provider.fetch_company(cik)
    info, parsed = provider.parse_company(raw)
    sha, rel = _store(raw, provider.code, data_dir)
    report = dict(parsed.report)
    report.update({"availability_rule": AVAILABILITY_RULE, "tickers": info.tickers, "exchanges": info.exchanges})
    ing = _ingestion(session, provider.code, "companyfacts", None, raw, sha, rel, report)
    source = f"SEC submissions + companyfacts CIK {info.cik} (sha256 {sha[:12]})"
    reg = session.scalar(select(CompanyRegistration).where(CompanyRegistration.regulator == "SEC",
                                                           CompanyRegistration.code == info.cik))
    if reg is not None:
        company = session.get(Company, reg.company_id)
    else:
        tid, ttype = (info.ein, "EIN") if info.ein else (info.cik, "CIK")
        company = _ensure_company(session, tid, info.name, source, tax_id_type=ttype, country=None)
        reg = CompanyRegistration(company_id=company.id, regulator="SEC", code=info.cik, source=source)
        session.add(reg)
    reg.category, reg.sector = info.category, info.sic_description
    reg.market_type = "; ".join(sorted(set(info.exchanges)))[:60] or None    # one entry per ticker at the SEC
    reg.source, reg.retrieved_at = source, raw.retrieved_at
    session.flush()
    report.update(_ingest_parsed(session, "SEC", parsed, ing, source, raw.retrieved_at, company=company))
    ing.report = report
    session.flush()
    return {"ingestion_id": ing.id, "sha256": sha, "company_id": company.id, **report}


if __name__ == "__main__":
    main()
