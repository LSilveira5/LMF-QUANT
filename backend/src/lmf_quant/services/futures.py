"""Futures contracts and commodity spot listings (application service, blocks 8-9).

* A futures CONTRACT is a listing (``instrument_type`` COMMODITY_FUTURE or CRYPTO_FUTURE) plus its terms in
  ``future_contracts``: underlying root, contract month, last trade date, expiration, first notice date,
  multiplier and its unit, settlement type and the source of the specs. Prices arrive as a structured CSV
  (``POST /data/import/structured`` with ``ticker`` = contract code and ``venue``); the CSV close should be
  the exchange SETTLEMENT price, and an Open Interest column may be mapped.
* A contract stops trading after its last trade date: it is registered as delisted from that date, so a
  backtest holding it is settled at its last bar.
* A commodity SPOT listing is created from the catalog in ``data/commodities.py``.
"""

from __future__ import annotations

from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.core.enums import InstrumentType
from lmf_quant.core.errors import ValidationError
from lmf_quant.data.commodities import spot_commodity
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, FutureContract  # noqa: F401 (re-exported for the router)
from lmf_quant.services import instruments

FUTURE_TYPES = (InstrumentType.COMMODITY_FUTURE, InstrumentType.CRYPTO_FUTURE)


def register_contract(session: Session, *, underlying: str, contract_code: str, venue: str, currency: str,
                      contract_month: date, last_trade_date: date, expiration: date, multiplier: float,
                      multiplier_unit: str, quote_unit: str, source: str,
                      first_notice_date: date | None = None, settlement_type: str | None = None,
                      instrument_type: InstrumentType = InstrumentType.COMMODITY_FUTURE, name: str | None = None,
                      today: date | None = None) -> Asset:
    """Create the listing of one futures contract and its terms (validated, never inferred)."""
    if instrument_type not in FUTURE_TYPES:
        raise ValidationError(f"instrument_type must be one of {[t.value for t in FUTURE_TYPES]}")
    if not source or not source.strip():
        raise ValidationError("Contract terms need their source (e.g. the exchange's contract specifications).")
    if not multiplier or multiplier <= 0:
        raise ValidationError("multiplier must be positive (units per contract, e.g. 1000 bbl).")
    if contract_month.day != 1:
        raise ValidationError("contract_month is the first day of the delivery month (e.g. 2025-12-01).")
    if not last_trade_date <= expiration:
        raise ValidationError("last_trade_date cannot be after expiration.")
    if first_notice_date is not None and first_notice_date > last_trade_date:
        raise ValidationError("first_notice_date after last_trade_date: check the contract specifications.")
    if settlement_type not in (None, "physical", "cash"):
        raise ValidationError("settlement_type is 'physical' or 'cash'.")
    root, mic = underlying.strip().upper(), venue.strip().upper()
    if session.scalar(select(FutureContract).where(FutureContract.underlying == root, FutureContract.venue == mic,
                                                   FutureContract.contract_month == contract_month)):
        raise ValidationError(f"{root} {contract_month:%Y-%m} on {mic} is already registered.")
    expired = last_trade_date < (today or date.today())
    listing = instruments.create_listing(
        session, ticker=contract_code, venue=mic, currency=currency, instrument_type=instrument_type,
        instrument_type_source=f"user: contract registration ({source.strip()})",
        name=name or f"{root} {contract_month:%b %Y} futures", quote_unit=quote_unit, listed_at=None,
        delisted_at=last_trade_date if expired else None,
        metadata={"futures": {"underlying": root, "contract_month": contract_month.isoformat()}})
    session.add(FutureContract(asset_id=listing.id, underlying=root, venue=mic, contract_code=contract_code.upper(),
                               contract_month=contract_month, last_trade_date=last_trade_date,
                               expiration=expiration, first_notice_date=first_notice_date,
                               multiplier=float(multiplier), multiplier_unit=multiplier_unit,
                               settlement_type=settlement_type, source=source.strip()))
    session.flush()
    return listing


def chain(session: Session, underlying: str, venue: str) -> list[tuple[Asset, FutureContract]]:
    """Contracts of an underlying on a venue, by contract month."""
    rows = session.execute(select(Asset, FutureContract).join(FutureContract, FutureContract.asset_id == Asset.id)
                           .where(FutureContract.underlying == underlying.upper(),
                                  FutureContract.venue == venue.upper())
                           .order_by(FutureContract.contract_month)).all()
    return [(a, t) for a, t in rows]


def terms_dict(t: FutureContract) -> dict:
    return {"underlying": t.underlying, "venue": t.venue, "contract_code": t.contract_code,
            "contract_month": t.contract_month, "last_trade_date": t.last_trade_date, "expiration": t.expiration,
            "first_notice_date": t.first_notice_date, "multiplier": t.multiplier,
            "multiplier_unit": t.multiplier_unit, "settlement_type": t.settlement_type, "source": t.source}


def register_spot_commodity(session: Session, code: str, provider: str | None = None) -> Asset:
    """Listing of a commodity spot price from the catalog (venue OTCSPOT; close-only bars)."""
    c = spot_commodity(code)
    options = [s for s in c.sources if provider in (None, s[0])]
    if not options:
        raise ValidationError(f"{c.code} has no source '{provider}'; sources: {[s[0] for s in c.sources]}")
    prov_code, symbol, licence = options[0]
    prov = repo.get_provider(session, prov_code)
    if prov is None:
        raise ValidationError(f"Provider '{prov_code}' is not registered.")
    existing = session.scalar(select(Asset).where(Asset.symbol == c.code, Asset.exchange == "OTCSPOT"))
    if existing is not None:
        return existing
    return instruments.create_listing(
        session, ticker=c.code, venue="OTCSPOT", currency=c.currency, instrument_type=InstrumentType.COMMODITY_SPOT,
        instrument_type_source="commodity catalog (data/commodities.py)", name=f"{c.name} - {c.location}",
        provider_id=prov.id, provider_symbol=symbol, quote_unit=c.quote_unit,
        metadata={"spot": {"location": c.location, "licence": licence, "close_only": True}})
