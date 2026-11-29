"""Commodity spot listings, futures contracts and continuous-futures previews (blocks 8-9)."""

from datetime import date, timedelta

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from lmf_quant.core.enums import Frequency, InstrumentType
from lmf_quant.core.errors import DataUnavailableError, NotFoundError
from lmf_quant.data.commodities import NOT_AVAILABLE, SPOT
from lmf_quant.data.continuous import ChainContract, ContinuousBuildError, ContinuousFutureSpec, build_continuous
from lmf_quant.data.schema import empty_bars
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.session import get_session
from lmf_quant.services import futures as svc
from lmf_quant.services import instruments

router = APIRouter(tags=["futures & commodities"])


class ContractCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    underlying: str = Field(..., examples=["CL"])
    contract_code: str = Field(..., examples=["CLZ2025"], description="Ticker of the contract (4-digit year advised)")
    venue: str = Field(..., examples=["XNYM"])
    currency: str = "USD"
    contract_month: date = Field(..., description="First day of the delivery month")
    last_trade_date: date
    expiration: date
    first_notice_date: date | None = None
    multiplier: float = Field(..., gt=0, examples=[1000], description="Units per contract")
    multiplier_unit: str = Field(..., examples=["bbl"])
    quote_unit: str = Field(..., examples=["bbl"], description="Unit the price refers to (USD per ...)")
    settlement_type: str | None = Field(None, description="physical | cash")
    instrument_type: InstrumentType = InstrumentType.COMMODITY_FUTURE
    source: str = Field(..., description="Contract specifications used (exchange page, date)")
    name: str | None = None


class ContinuousPreview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec: ContinuousFutureSpec
    start_date: date
    end_date: date


@router.get("/commodities")
def commodities():
    """Spot commodities with an approved free source, and those that are DATA NOT AVAILABLE (with why)."""
    return {"available": [{"code": c.code, "name": c.name, "location": c.location, "quote_unit": c.quote_unit,
                           "currency": c.currency, "sources": [{"provider": p, "symbol": s, "licence": lic}
                                                               for p, s, lic in c.sources]} for c in SPOT.values()],
            "not_available": [{"code": k, "reason": v} for k, v in NOT_AVAILABLE.items()]}


@router.post("/commodities/{code}/listing", status_code=201)
def commodity_listing(code: str, provider: str | None = None, session: Session = Depends(get_session)):
    listing = svc.register_spot_commodity(session, code, provider)
    out = instruments.identity(session, listing) | {"quote_unit": listing.quote_unit,
                                                     "provider_symbol": listing.provider_symbol}
    session.commit()
    return out


@router.post("/futures/contracts", status_code=201)
def register_contract(body: ContractCreate, session: Session = Depends(get_session)):
    listing = svc.register_contract(session, **body.model_dump())
    terms = session.get(svc.FutureContract, listing.id)
    out = instruments.identity(session, listing) | {"terms": svc.terms_dict(terms)}
    session.commit()
    return out


@router.get("/futures/{underlying}")
def chain(underlying: str, venue: str, session: Session = Depends(get_session)):
    rows = svc.chain(session, underlying, venue)
    if not rows:
        raise NotFoundError(f"No {underlying} contracts on {venue}")
    return [{"key": f"{a.symbol}:{a.exchange}", "listing_id": a.id, "active": a.is_active, **svc.terms_dict(t)}
            for a, t in rows]


@router.post("/futures/continuous/preview")
def continuous_preview(body: ContinuousPreview, session: Session = Depends(get_session)):
    """Build the continuous series from the stored contracts without running a backtest: the rolls
    (date, contracts, closes, gap, trigger) and the series (contract held, real and adjusted close)."""
    data = MarketDataService(session)
    chain_rows = [(a, t) for a, t in data.future_chain(body.spec.underlying, body.spec.venue)
                  if t.last_trade_date >= body.start_date
                  and t.contract_month <= body.end_date + timedelta(days=400)]
    contracts = []
    for a, t in chain_rows:
        try:
            b = data.get_bars(a, Frequency.D1, body.start_date, body.end_date + timedelta(days=400))
        except DataUnavailableError:
            b = empty_bars()
        contracts.append(ChainContract(t.contract_code, t.last_trade_date, t.first_notice_date, b))
    try:
        res = build_continuous(contracts, body.spec)
    except ContinuousBuildError as exc:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: {exc}") from exc
    session.commit()
    return {"method": res.method, "rolls": res.rolls,
            "series": [{"date": d.date().isoformat(), "contract": res.active[d],
                        "close": float(res.active_bars.at[d, "close"]),
                        "adjusted_close": float(res.signal_bars.at[d, "close"])} for d in res.active_bars.index]}
