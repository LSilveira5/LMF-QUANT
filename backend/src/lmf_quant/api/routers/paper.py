"""Paper trading: accounts, advance, orders, fills, event log, NAV and reconciliation."""

from datetime import date
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.errors import ValidationError
from lmf_quant.database.models import PaperAccount, PaperEvent, PaperFill, PaperNav, PaperOrder
from lmf_quant.database.session import get_session
from lmf_quant.paper.broker import State
from lmf_quant.services import paper as svc

router = APIRouter(prefix="/paper", tags=["paper trading"])


class AccountCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    config: BacktestConfig = Field(..., description="start_date = first bar traded; end_date is ignored")


class AdvanceRequest(BaseModel):
    until: date | None = Field(None, description="Last session to process (default and maximum: yesterday)")


class OrderCreate(BaseModel):
    symbol: str
    quantity: float = Field(..., description="In the instrument's unit (shares, bonds, contracts): positive buys, "
                                             "negative sells")
    limit: float | None = Field(None, gt=0)
    tif: Literal["DAY", "GTC"] = "DAY"
    note: str | None = Field(None, max_length=200)


class StatusUpdate(BaseModel):
    status: Literal["active", "paused", "closed"]


def _summary(a: PaperAccount, tier: dict | None = None, model: str = "equity_v0") -> dict:
    """``tier``: the account's data tier (``svc.account_data_tier``), shown as ``data_tier_level``; ``model``: its paper
    model (``svc.paper_model``, P7)."""
    st = State.from_dict(a.state)
    eq = st.equity()
    return {"id": str(a.id), "name": a.name, "status": a.status, "strategy": a.config.get("strategy"),
            "assets": a.config.get("assets"), "start_date": a.config.get("start_date"),
            "currency": a.config.get("currency"), "initial_cash": a.initial_cash, "cash": st.cash, "equity": eq,
            "return": eq / a.initial_cash - 1.0 if a.initial_cash else None,
            "last_bar": a.last_bar, "pending_orders": len(st.pending), "created_at": a.created_at,
            "engine_version": a.engine_version, "data_tier_level": (tier or {}).get("tier"),
            "paper_model": model}


@router.post("/accounts", status_code=201)
def create(body: AccountCreate, session: Session = Depends(get_session)):
    a = svc.create_account(session, body.name, body.config)
    session.commit()
    return _summary(a, svc.account_data_tier(session, a), svc.paper_model(session, a))


@router.get("/accounts")
def accounts(session: Session = Depends(get_session)):
    return [_summary(a, svc.account_data_tier(session, a), svc.paper_model(session, a))
            for a in session.scalars(select(PaperAccount).order_by(PaperAccount.created_at.desc()))]


@router.get("/accounts/{account_id}")
def account(account_id: UUID, session: Session = Depends(get_session)):
    a = svc._get(session, account_id)
    st = State.from_dict(a.state)
    eq = st.equity()
    instruments = svc.instruments_view(session, a)          # P7: static facts per configured asset
    positions = []
    for k, q in sorted(st.qty.items()):
        if abs(q) <= 1e-12:
            continue
        info = instruments.get(k) or {}
        # value = exposure (notional for a future, as the engine's weights); market_value = what it adds to equity
        positions.append({"symbol": k, "quantity": q, "last_close": st.last_close.get(k), "value": st.exposure(k),
                          "weight": st.exposure(k) / eq if eq else None, "target": st.prev_target.get(k),
                          "kind": info.get("kind"), "unit": info.get("unit"), "currency": info.get("currency"),
                          "multiplier": st.futures.get(k, 1.0), "margined": k in st.futures,
                          "market_value": st.market_value(k), "notional": st.exposure(k)})
    tier = svc.account_data_tier(session, a)
    return {**_summary(a, tier, svc.paper_model(session, a)), "config": a.config, "positions": positions,
            "pending": st.pending, "data_tier": tier, "instruments": instruments}


@router.patch("/accounts/{account_id}")
def set_status(account_id: UUID, body: StatusUpdate, session: Session = Depends(get_session)):
    a = svc._get(session, account_id, lock=True)
    if a.status == "closed":
        raise ValidationError("A closed account cannot be reopened.")
    svc.append_events(session, a, [{"type": "status", "ts": None, "from": a.status, "to": body.status}])
    a.status = body.status
    session.commit()
    return _summary(a, svc.account_data_tier(session, a), svc.paper_model(session, a))


@router.delete("/accounts/{account_id}", status_code=204)
def delete(account_id: UUID, session: Session = Depends(get_session)):
    svc.delete_account(session, account_id)
    session.commit()


@router.post("/accounts/{account_id}/advance")
def advance(account_id: UUID, body: AdvanceRequest, session: Session = Depends(get_session)):
    """Process every complete session after the last processed bar: fills of pending orders,
    corporate actions, interest, marking, and the strategy's decision at each close."""
    out = svc.advance(session, account_id, body.until)
    session.commit()
    return out


@router.post("/accounts/{account_id}/orders", status_code=201)
def place(account_id: UUID, body: OrderCreate, session: Session = Depends(get_session)):
    o = svc.place_order(session, account_id, body.symbol, body.quantity, body.limit, body.tif, body.note)
    session.commit()
    return o


@router.post("/accounts/{account_id}/orders/{order_id}/cancel")
def cancel(account_id: UUID, order_id: int, session: Session = Depends(get_session)):
    out = svc.cancel_order(session, account_id, order_id)
    session.commit()
    return out


def _cols(row, names):
    return {n: getattr(row, n) for n in names}


@router.get("/accounts/{account_id}/orders")
def orders(account_id: UUID, status: str | None = None, session: Session = Depends(get_session)):
    q = select(PaperOrder).where(PaperOrder.account_id == account_id)
    if status:
        q = q.where(PaperOrder.status == status)
    cols = ["order_id", "symbol", "source", "kind", "target_value", "quantity", "limit_price", "tif", "decided_ts",
            "status", "filled_quantity", "fill_price", "closed_ts", "reason"]
    return [_cols(o, cols) for o in session.scalars(q.order_by(PaperOrder.order_id.desc()).limit(1000))]


@router.get("/accounts/{account_id}/fills")
def fills(account_id: UUID, session: Session = Depends(get_session)):
    cols = ["order_id", "ts", "symbol", "side", "quantity", "ref_price", "fill_price", "commission", "slippage_cost",
            "source"]
    q = select(PaperFill).where(PaperFill.account_id == account_id).order_by(PaperFill.ts.desc(), PaperFill.id.desc())
    return [_cols(f, cols) for f in session.scalars(q.limit(2000))]


@router.get("/accounts/{account_id}/events")
def events(account_id: UUID, type: str | None = None, limit: int = Query(200, le=2000), offset: int = 0,
           session: Session = Depends(get_session)):
    q = select(PaperEvent).where(PaperEvent.account_id == account_id)
    if type:
        q = q.where(PaperEvent.type == type)
    rows = session.scalars(q.order_by(PaperEvent.seq.desc()).offset(offset).limit(limit))
    return [{"seq": e.seq, "bar_ts": e.bar_ts, "type": e.type, "payload": e.payload, "recorded_at": e.recorded_at}
            for e in rows]


@router.get("/accounts/{account_id}/nav")
def nav(account_id: UUID, session: Session = Depends(get_session)):
    rows = session.scalars(select(PaperNav).where(PaperNav.account_id == account_id).order_by(PaperNav.ts))
    return [{"ts": n.ts, "cash": n.cash, "equity": n.equity} for n in rows]


@router.post("/accounts/{account_id}/reconcile")
def reconcile(account_id: UUID, session: Session = Depends(get_session)):
    return svc.reconcile(session, account_id)
