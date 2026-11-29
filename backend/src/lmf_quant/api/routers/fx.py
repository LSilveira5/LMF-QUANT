"""Exchange rates with lineage (which series, provider, inversion or cross was used)."""

from datetime import date

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from lmf_quant.data.fx import (
    DIRECT,
    FIXING_TIME_UTC,
    STABLECOIN_DIRECT,
    STABLECOIN_USD,
    SUPPORTED,
    FXService,
    _hhmm,
)
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.session import get_session

router = APIRouter(prefix="/fx", tags=["fx"])


@router.get("/routes")
def routes():
    # ``currencies`` and ``direct`` keep their original shape (the UI reads them); the stablecoin routes (F8) and
    # the fixing instant of each direct series are additive fields
    return {"currencies": list(SUPPORTED),
            "direct": [{"pair": f"{b}/{q}", "series": s, "fixing_time_utc": _hhmm(FIXING_TIME_UTC.get(s))}
                       for (b, q), s in DIRECT.items()],
            "stablecoins": sorted({b for b, _ in STABLECOIN_DIRECT}),
            "stablecoin_direct": [{"pair": f"{b}/{q}", "series": s, "fixing_time_utc": _hhmm(FIXING_TIME_UTC.get(s)),
                                   "kind": "exchange_price"} for (b, q), s in STABLECOIN_DIRECT.items()],
            # additive (decision 2026-10-15): Coinbase stablecoin/USD legs, exploratory source
            "stablecoin_usd": [{"pair": f"{b}/{q}", "legs": [{"series": c, "inverted": inv} for c, inv in legs],
                                "fixing_time_utc": "00:00", "kind": "exchange_price", "tier": "exploratory"}
                               for (b, q), legs in STABLECOIN_USD.items()]}


@router.get("")
def rate(base: str, quote: str, start_date: date, end_date: date, session: Session = Depends(get_session)):
    fx = FXService(MarketDataService(session)).rate(base, quote, start_date, end_date)
    session.commit()
    return {**fx.lineage(), "data": [{"date": d.date(), "rate": float(v)} for d, v in fx.series.items()]}
