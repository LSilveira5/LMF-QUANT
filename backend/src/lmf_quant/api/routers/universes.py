"""Universe data: point-in-time attributes, membership sets (index compositions, custom lists)."""

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from lmf_quant.api.limits import read_upload
from lmf_quant.config import get_settings
from lmf_quant.core.errors import NotFoundError, ValidationError
from lmf_quant.database.models import Asset, AssetAttribute, UniverseMembership
from lmf_quant.database.session import get_session
from lmf_quant.services import universes as svc

router = APIRouter(prefix="/universes", tags=["universes"])


def _clean(value: str | None, what: str) -> str | None:
    """A query / path value without NUL or other control characters (the database refuses them: a 422, not a 500)."""
    if value is not None:
        svc._no_controls(value, f"Parameter '{what}'")
        if len(value) > svc.LIMITS["symbol"] * 2:
            raise ValidationError(f"Parameter '{what}' is too long.")
    return value


@router.post("/attributes", status_code=201)
async def import_attributes(file: UploadFile = File(...), source: str | None = Form(None),
                            session: Session = Depends(get_session)):
    """CSV ``symbol,attribute,valid_from,value[,source,valid_to,available_at,availability_evidence,source_kind,note,value_type]``.
    ``value_type`` (``numeric`` | ``text``) declares the type of the row; a value that is not a number in an attribute the engine
    reads as a number (market_cap, shares_outstanding, book_equity, net_income, roe) rejects the file.
    ``valid_from`` / ``valid_to`` = the period the value describes; ``available_at`` (ISO date or date-time with offset) = when
    it became public, with ``availability_evidence`` = the document that proves it. Without them the row is NOT point in time
    for decisions before this import (runs refuse it unless ``attributes_pit_override``). Append-only: a re-import that changes
    anything is a new version. Numeric values are stored as numbers (market_cap, shares_outstanding), others as text (sector).
    Numbers: ASCII digits, a dot as the only decimal separator, optional sign and exponent (``1234.5``, ``-5``, ``1.5E-3``); no
    thousands separator, no ``nan`` / ``inf``, no overflow, no underflow to zero. ``1.000`` needs ``value_type=numeric``; a
    label that looks like a number (``007``, ``nan``) needs ``value_type=text``. Anything invalid, a cell longer than the stored
    column or a control character is a 422 naming the row and column. All-or-nothing."""
    content = await run_in_threadpool(read_upload, file, get_settings().upload_max_bytes)   # 413 above the limit
    out = await run_in_threadpool(svc.import_attributes, session, content, source)     # thousands of rows: not on the event loop
    await run_in_threadpool(session.commit)
    return out


@router.get("/attributes")
def attributes(symbol: str | None = None, session: Session = Depends(get_session)):
    symbol = _clean(symbol, "symbol")
    if symbol is None:
        return svc.attribute_summary(session)
    rows = session.execute(select(AssetAttribute).join(Asset, Asset.id == AssetAttribute.asset_id)
                           .where(Asset.symbol == symbol.upper())
                           .order_by(AssetAttribute.attribute, AssetAttribute.valid_from, AssetAttribute.asset_id)).scalars().all()
    return [{"attribute": r.attribute, "valid_from": r.valid_from, **svc.attribute_value(r.value_num, r.value_text),
             "source": r.source} for r in rows]


@router.get("/attributes/history")
def attribute_history(symbol: str, attribute: str | None = None, session: Session = Depends(get_session)):
    """Every version of a symbol's attributes: availability, provenance and corrections (nothing is ever overwritten)."""
    return svc.attribute_history(session, _clean(symbol, "symbol"), _clean(attribute, "attribute"))


@router.post("/memberships/{code}", status_code=201)
async def import_membership(code: str, file: UploadFile = File(...), source: str | None = Form(None),
                            session: Session = Depends(get_session)):
    """CSV ``symbol,start_date,end_date[,source]`` (end_date empty = still a member). Replaces
    the whole set. All-or-nothing. Cells longer than the stored column, control characters, a date outside 1800-2200 and a file that
    is not UTF-8 text are refused (422) with the row and column."""
    content = await run_in_threadpool(read_upload, file, get_settings().upload_max_bytes)   # 413 above the limit
    out = await run_in_threadpool(svc.import_membership, session, code, content, source)
    await run_in_threadpool(session.commit)
    return out


@router.get("/memberships")
def membership_sets(session: Session = Depends(get_session)):
    return svc.membership_sets(session)


@router.get("/memberships/{code}")
def membership(code: str, session: Session = Depends(get_session)):
    _clean(code, "code")
    rows = session.execute(select(Asset.symbol, UniverseMembership).join(Asset, Asset.id == UniverseMembership.asset_id)
                           .where(UniverseMembership.set_code == code.upper())
                           .order_by(Asset.symbol, UniverseMembership.start_date, UniverseMembership.asset_id)).all()
    if not rows:
        raise NotFoundError(f"Membership set '{code.upper()}' not found")
    return [{"symbol": s, "start_date": m.start_date, "end_date": m.end_date, "source": m.source} for s, m in rows]
