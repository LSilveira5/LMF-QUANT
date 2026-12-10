"""Companies (legal entities), regulatory filings and point-in-time fundamentals (phase B, blocks 10A/10D).

Every fundamentals read requires ``as_of``: the API answers what was PUBLIC on that date (see
fundamentals/pit.py), never the latest value."""

from datetime import UTC, date, datetime

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from lmf_quant.api.limits import read_upload
from lmf_quant.config import get_settings
from lmf_quant.core.errors import AmbiguousSymbolError, NotFoundError, ValidationError
from lmf_quant.database.models import Company, CompanyRegistration, Filing, FundamentalIngestion, Security
from lmf_quant.database.session import get_session
from lmf_quant.fundamentals import pit
from lmf_quant.fundamentals.base import RawFile
from lmf_quant.fundamentals.cvm import FORMS, LICENSE, CVMOpenDataProvider, cnpj_digits
from lmf_quant.fundamentals.normalization import BASES, MAPPING_VERSION, METRICS, normalized
from lmf_quant.fundamentals.sec import LICENSE as SEC_LICENSE
from lmf_quant.fundamentals.sec import SECEdgarProvider
from lmf_quant.fundamentals.sheet import MAX_YEARS, company_sheet
from lmf_quant.services import fundamentals as svc

router = APIRouter(tags=["fundamentals"])


def _company(session: Session, tax_id: str, id_type: str = "CNPJ") -> Company:
    """A company by CNPJ (default), EIN or SEC CIK (``id_type``)."""
    id_type = id_type.upper()
    if id_type == "CIK":
        reg = session.scalar(select(CompanyRegistration).where(CompanyRegistration.regulator == "SEC",
                                                               CompanyRegistration.code == str(int(tax_id))))
        c = session.get(Company, reg.company_id) if reg else None
    else:
        key = cnpj_digits(tax_id) if id_type == "CNPJ" else "".join(ch for ch in tax_id if ch.isdigit())
        c = svc.company_by_tax_id(session, key, id_type)
    if c is None:
        raise NotFoundError(f"Company {id_type} {tax_id} not found (ingest its filings first).")
    return c


def _company_out(session: Session, c: Company) -> dict:
    regs = session.scalars(select(CompanyRegistration).where(CompanyRegistration.company_id == c.id)
                           .order_by(CompanyRegistration.registration_date)).all()
    secs = session.scalars(select(Security).where(Security.company_id == c.id)).all()
    return {"id": c.id, "tax_id_type": c.tax_id_type, "tax_id": c.tax_id, "country": c.country,
            "legal_name": c.legal_name, "trade_name": c.trade_name, "source": c.source,
            "registrations": [{k: getattr(r, k) for k in ("regulator", "code", "registration_date", "status",
                                                            "status_since", "cancel_date", "cancel_reason", "category",
                                                            "issuer_status", "sector", "market_type", "source",
                                                            "retrieved_at")} for r in regs],
            "securities": [{"security_id": s.id, "isin": s.isin, "name": s.name, "link_source": s.company_link_source}
                           for s in secs]}


@router.get("/companies")
def companies(q: str | None = None, limit: int = Query(50, le=500), session: Session = Depends(get_session)):
    stmt = select(Company)
    if q:
        digits = "".join(ch for ch in q if ch.isdigit())
        conds = [Company.legal_name.ilike(f"%{q}%"), Company.trade_name.ilike(f"%{q}%")]
        if digits:
            conds.append(Company.tax_id.like(f"{digits}%"))
        stmt = stmt.where(or_(*conds))
    return [{"id": c.id, "tax_id": c.tax_id, "tax_id_type": c.tax_id_type, "country": c.country,
             "legal_name": c.legal_name, "trade_name": c.trade_name}
            for c in session.scalars(stmt.order_by(Company.legal_name).limit(limit))]


@router.get("/companies/{tax_id}")
def company(tax_id: str, id_type: str = "CNPJ", session: Session = Depends(get_session)):
    return _company_out(session, _company(session, tax_id, id_type))


class SecurityLink(BaseModel):
    model_config = ConfigDict(extra="forbid")
    security_id: int | None = None
    isin: str | None = None
    source: str = Field(..., description="Where the issuer of the security was stated")


@router.post("/companies/{tax_id}/securities")
def link_security(tax_id: str, body: SecurityLink, session: Session = Depends(get_session)):
    c = _company(session, tax_id)
    sid = body.security_id
    if sid is None and body.isin:
        sid = session.scalar(select(Security.id).where(Security.isin == body.isin.strip().upper()))
    if sid is None:
        raise ValidationError("Give security_id or the ISIN of a registered security.")
    svc.link_security(session, sid, c.id, body.source)
    session.commit()
    return _company_out(session, c)


@router.get("/companies/{tax_id}/sheet")
def sheet(tax_id: str, as_of: date | None = Query(None, description="Virtual date (default: today): only data public "
                                                                    "on it is used"),
          years: int = Query(5, ge=1, le=MAX_YEARS), id_type: str = "CNPJ", session: Session = Depends(get_session)):
    """Financial history and issuer-credit ratios of a company as known on ``as_of`` (contract: v2_company.md)."""
    c = _company(session, tax_id, id_type)
    day = pit._check_as_of(as_of or datetime.now(UTC).date())
    facts = pit.load_company_facts(session, c.id, day)
    return {"company": _company_out(session, c), "sheet": company_sheet(facts, day, years)}


@router.get("/companies/{tax_id}/filings")
def filings(tax_id: str, form: str | None = None, id_type: str = "CNPJ", session: Session = Depends(get_session)):
    c = _company(session, tax_id, id_type)
    return [{"form_type": f.form_type, "document_id": f.document_id, "version": f.version,
             "reference_date": f.reference_date, "filing_date": f.filing_date,
             "availability_date": f.availability_date, "accepted_at": f.accepted_at,
             "availability_basis": f.availability_basis, "values_published": f.values_published, "link": f.link}
            for f in svc.filings_of(session, c.id, form)]


@router.get("/fundamentals/{tax_id}/facts")
def facts(tax_id: str, as_of: date = Query(..., description="Virtual date: only data public on it is returned"),
          account_code: str | None = None, statement: str | None = None, scope: str = "con",
          period_end: date | None = None, id_type: str = "CNPJ", session: Session = Depends(get_session)):
    c = _company(session, tax_id, id_type)
    df = pit.facts_as_of(session, c.id, as_of, account_code=account_code, statement=statement, scope=scope,
                         period_end=period_end)
    return {"as_of": as_of, "availability_rule": pit.AVAILABILITY_RULE, "company": c.tax_id,
            "facts": [] if df.empty else df.drop(columns="filing_id").to_dict("records")}


@router.get("/fundamentals/{tax_id}/fact")
def fact(tax_id: str, account_code: str, period_end: date,
         as_of: date = Query(..., description="Virtual date: only data public on it is returned"),
         period_start: date | None = None, statement: str | None = None, scope: str = "con",
         id_type: str = "CNPJ", session: Session = Depends(get_session)):
    c = _company(session, tax_id, id_type)
    return pit.fact_as_of(session, c.id, as_of, account_code=account_code, period_start=period_start,
                          period_end=period_end, statement=statement, scope=scope).to_dict()


@router.post("/fundamentals/cvm/import", status_code=201)
async def import_cvm(dataset: str = Form(..., description="register | DFP | ITR"),
                     file: UploadFile = File(..., description="cad_cia_aberta.csv or {dfp,itr}_cia_aberta_<year>.zip "
                                                              "as downloaded from dados.cvm.gov.br"),
                     session: Session = Depends(get_session)):
    content = await run_in_threadpool(read_upload, file, get_settings().upload_max_archive_bytes,
                                        "LMF_UPLOAD_MAX_ARCHIVE_BYTES")   # 413 above the limit
    raw = RawFile(file.filename or "upload", content, None, datetime.now(UTC))
    out = _ingest(session, dataset, raw)
    session.commit()
    return out


class CvmFetch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: str = Field(..., description="register | DFP | ITR")
    year: int | None = Field(None, ge=2010, description="DFP/ITR year (files exist since 2010 for DFP, 2011 for ITR)")


@router.post("/fundamentals/cvm/fetch", status_code=201)
def fetch_cvm(body: CvmFetch, session: Session = Depends(get_session)):
    cvm = CVMOpenDataProvider()
    if body.dataset == "register":
        raw = cvm.fetch_register()
    elif body.dataset in FORMS:
        if body.year is None:
            raise ValidationError("year is required for DFP / ITR.")
        raw = cvm.fetch_financials(body.dataset, body.year)
    else:
        raise ValidationError("dataset must be register, DFP or ITR.")
    out = _ingest(session, body.dataset, raw)
    session.commit()
    return out


def _ingest(session: Session, dataset: str, raw: RawFile) -> dict:
    cvm = CVMOpenDataProvider()
    if dataset == "register":
        return svc.ingest_register(session, cvm, raw)
    if dataset in FORMS:
        return svc.ingest_financials(session, cvm, raw, dataset)
    raise ValidationError("dataset must be register, DFP or ITR.")


@router.get("/fundamentals/{tax_id}/normalized")
def normalized_metric(tax_id: str, metric: str = Query(..., description=f"One of {METRICS}"),
                      as_of: date = Query(..., description="Virtual date: only data public on it is used"),
                      basis: str = Query("ttm", description=f"{BASES}"), id_type: str = "CNPJ",
                      session: Session = Depends(get_session)):
    """A normalized metric with the source facts it used (``components``)."""
    c = _company(session, tax_id, id_type)
    facts = pit.load_company_facts(session, c.id, pit._check_as_of(as_of))
    return normalized(facts, metric, as_of, basis=basis).to_dict()


class SecFetch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cik: str = Field(..., description="SEC Central Index Key, e.g. 320193")


@router.post("/fundamentals/sec/fetch", status_code=201)
def fetch_sec(body: SecFetch, session: Session = Depends(get_session)):
    """Submissions + companyfacts of one filer from data.sec.gov (needs LMF_SEC_USER_AGENT; <= 8 requests/s)."""
    out = svc.ingest_sec_company(session, SECEdgarProvider(), body.cik)
    session.commit()
    return out


@router.get("/fundamentals/sources")
def sources(session: Session = Depends(get_session)):
    rows = session.execute(select(FundamentalIngestion.dataset, FundamentalIngestion.year,
                                  func.count(), func.max(FundamentalIngestion.retrieved_at))
                           .group_by(FundamentalIngestion.dataset, FundamentalIngestion.year)
                           .order_by(FundamentalIngestion.dataset, FundamentalIngestion.year)).all()
    return {"providers": {"cvm": LICENSE, "sec": SEC_LICENSE}, "mapping_version": MAPPING_VERSION,
            "availability_rule": pit.AVAILABILITY_RULE,
            "ingested": [{"dataset": d, "year": y, "files": n, "last_retrieved_at": t} for d, y, n, t in rows],
            "filings": session.scalar(select(func.count()).select_from(Filing))}


@router.get("/valuation/{symbol}")
def valuation_metric(symbol: str, metric: str = Query(..., description="market_cap | enterprise_value | ev_ebitda | "
                                                                          "dividend_yield"),
                     as_of: date = Query(..., description="Virtual date: fundamentals available and last close on it"),
                     basis: str = "ttm", session: Session = Depends(get_session)):
    """A valuation multiple of a LISTING on ``as_of``: market data of that date x fundamentals available on it."""
    from datetime import timedelta

    from lmf_quant.core.enums import Frequency
    from lmf_quant.data.service import MarketDataService
    from lmf_quant.fundamentals.valuation import ListingPrices, corporate_action_coverage, valuation

    svc_data = MarketDataService(session)
    pit._check_as_of(as_of)
    # REQUIRES_AS_OF (B3.2.1): the listing that carried the symbol ON as_of (DATA NOT AVAILABLE / ambiguous
    # otherwise), never today's carrier
    try:
        asset, _ = svc_data.resolve_asset(symbol, as_of=as_of)
    except AmbiguousSymbolError:
        raise
    except ValidationError as exc:                   # never registered: 404 as before
        raise NotFoundError(f"Listing {symbol} not found.") from exc
    from lmf_quant.data.adjustments import apply_price_scale

    # audit rt9 L10: prices in the listing's TRADING currency (a London line is stored in pence; its fundamentals are in pounds)
    bars = apply_price_scale(svc_data.load_bars(asset, Frequency.D1, as_of - timedelta(days=800), as_of),
                             getattr(asset, "price_scale", None))
    code = asset.provider.code if asset.provider else None
    splits, dividends, note = corporate_action_coverage(code, asset.metadata_)
    listing = ListingPrices(symbol.upper(), asset.currency, code, bars, splits, dividends, note)
    company = svc_data.company_of(asset)
    facts = pit.load_company_facts(session, company["company_id"], as_of) if company else None
    return valuation(facts, listing, metric, as_of, basis=basis).to_dict()
