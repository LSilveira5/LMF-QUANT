"""Securities (economic instruments / fund share classes), their fund terms and their listings."""

from datetime import date

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from lmf_quant.core.enums import InstrumentType
from lmf_quant.core.errors import NotFoundError, ValidationError
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Security
from lmf_quant.database.session import get_session
from lmf_quant.services import instruments

router = APIRouter(tags=["securities"])


class SecurityCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    isin: str | None = Field(None, examples=["IE00BK5BQT80"])
    name: str | None = None
    domicile_country: str | None = Field(None, description="ISO 3166 alpha-2 of the fund's domicile, e.g. IE")
    fund_currency: str | None = Field(None, description="Base currency of the fund (not the trading currency)")
    classification: str | None = Field(None, description="ETF, FII, FIAGRO... - requires classification_source")
    classification_source: str | None = None
    source: str = Field(..., description="Where these reference data come from")


class FundTermsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    valid_from: date = Field(..., description="Date from which these terms are known to apply")
    source: str
    fund_group: str | None = Field(None, description="Fund whose share classes hold the same portfolio")
    issuer: str | None = None
    fund_manager: str | None = None
    benchmark: str | None = None
    ucits: bool | None = None
    distribution_policy: str | None = Field(None, description="ACC | DIST (a property of the share class)")
    distribution_frequency: str | None = None
    replication_method: str | None = Field(None, description="PHYSICAL_FULL | PHYSICAL_SAMPLING | SYNTHETIC | OTHER")
    expense_ratio: float | None = Field(None, description="Yearly fraction: 0.0014 = 0.14% a.a.")


class ListingCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticker: str
    venue: str = Field(..., description="MIC of the listing exchange (XLON, XAMS, XNYS...)")
    currency: str = Field(..., description="Trading currency as quoted (USD, EUR, GBp...)")
    instrument_type: InstrumentType
    security_id: int | None = None
    isin: str | None = Field(None, description="Link to (or create) the security with this ISIN")
    name: str | None = None
    provider: str | None = Field(None, description="Price provider of this listing, e.g. binance_public")
    provider_symbol: str | None = Field(None, description="Symbol at the provider, e.g. BTCUSDT")
    source: str = Field(..., description="Where the listing reference data come from")


def _security(session: Session, security_id: int) -> Security:
    from lmf_quant.api.policy import BIGINT_MAX, BIGINT_MIN

    if not BIGINT_MIN <= security_id <= BIGINT_MAX:     # final audit L4: no row can have it -> 404, never a database error (500)
        raise NotFoundError(f"Security {security_id} not found")
    sec = session.get(Security, security_id)
    if sec is None:
        raise NotFoundError(f"Security {security_id} not found")
    return sec


@router.post("/securities", status_code=201)
def create_security(body: SecurityCreate, session: Session = Depends(get_session)):
    """Create the security, or return the existing one with the same ISIN (never duplicated)."""
    sec = instruments.ensure_security(session, isin=body.isin, name=body.name, classification=body.classification,
                                      classification_source=body.classification_source,
                                      domicile_country=body.domicile_country, fund_currency=body.fund_currency,
                                      source=body.source)
    out = instruments.security_view(session, sec)
    session.commit()
    return out


@router.get("/securities/by-isin/{isin}")
def security_by_isin(isin: str, as_of: date | None = None, session: Session = Depends(get_session)):
    sec = instruments.security_by_isin(session, isin, as_of)
    if sec is None:
        raise NotFoundError(f"No security with ISIN {isin}")
    return instruments.security_view(session, sec)


@router.get("/securities/{security_id}")
def get_security(security_id: int, session: Session = Depends(get_session)):
    return instruments.security_view(session, _security(session, security_id))


@router.post("/securities/{security_id}/fund-terms", status_code=201)
def set_fund_terms(security_id: int, body: FundTermsIn, session: Session = Depends(get_session)):
    """Fund metadata valid from ``valid_from`` (point in time; all fields optional, source required)."""
    sec = _security(session, security_id)
    fields = body.model_dump(exclude={"valid_from", "source"})
    instruments.set_fund_terms(session, sec, valid_from=body.valid_from, source=body.source, **fields)
    out = instruments.security_view(session, sec)
    session.commit()
    return out


@router.post("/listings", status_code=201)
def create_listing(body: ListingCreate, session: Session = Depends(get_session)):
    """A tradable line of a security on a venue, without prices yet (import them with
    ``POST /data/import/structured``). The venue sets calendar, country and time zone."""
    if body.security_id is not None and body.isin:
        raise ValidationError("Give security_id or isin, not both.")
    sec = _security(session, body.security_id) if body.security_id is not None else (
        instruments.ensure_security(session, isin=body.isin, name=body.name, source=body.source) if body.isin
        else None)
    prov = None
    if body.provider:
        prov = repo.get_provider(session, body.provider)
        if prov is None:
            raise ValidationError(f"Unknown provider '{body.provider}'.")
    listing = instruments.create_listing(session, ticker=body.ticker, venue=body.venue, currency=body.currency,
                                         instrument_type=body.instrument_type,
                                         instrument_type_source=f"user: {body.source}", security=sec,
                                         name=body.name, provider_id=prov.id if prov else None,
                                         provider_symbol=(body.provider_symbol or body.ticker) if prov else None)
    out = instruments.identity(session, listing)
    session.commit()
    return out
