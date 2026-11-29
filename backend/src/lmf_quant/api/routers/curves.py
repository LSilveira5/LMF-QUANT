"""Yield curves: definitions, points on a date, standard tenors, forwards and tenor history."""

from datetime import date, timedelta

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from lmf_quant.core.errors import NotFoundError
from lmf_quant.data.service import _today
from lmf_quant.database.models import CurveDefinition, YieldCurvePoint
from lmf_quant.database.session import get_session
from lmf_quant.fixed_income import curves as cv
from lmf_quant.fixed_income.marking import remark_all

router = APIRouter(prefix="/yield-curves", tags=["yield curves"])


@router.post("/sync")
def sync(us_start: date | None = None, session: Session = Depends(get_session)):
    """Refresh the Tesouro quotes, rebuild the Brazilian curves from them and download the US par curve."""
    tesouro = cv.refresh_tesouro_quotes(session)
    br = cv.build_br_curves(session)
    us = cv.sync_us_treasury(session, us_start or date(_today().year - 5, 1, 1), _today() - timedelta(days=1))
    session.commit()                 # the curves are kept whatever happens to the re-marking below
    remarked = remark_all(session)   # model-marked instruments follow the new curves (failures recorded per symbol)
    session.commit()
    return {"tesouro": tesouro, "curves": [s.__dict__ for s in [*br, us]], "remarked": remarked}


@router.get("")
def list_curves(session: Session = Depends(get_session)):
    cv.ensure_definitions(session)
    stats = {r.curve_code: r for r in session.execute(
        select(YieldCurvePoint.curve_code, func.min(YieldCurvePoint.date).label("first"),
               func.max(YieldCurvePoint.date).label("last"), func.count().label("points"))
        .group_by(YieldCurvePoint.curve_code)).all()}
    out = []
    for d in session.scalars(select(CurveDefinition).order_by(CurveDefinition.code)):
        st = stats.get(d.code)
        out.append({"code": d.code, "name": d.name, "country": d.country, "currency": d.currency, "rate_type": d.rate_type,
                    "compounding": d.compounding, "tenor_basis": d.tenor_basis, "provider": d.provider_code,
                    "build_method": d.build_method, "first_date": st.first if st else None,
                    "last_date": st.last if st else None, "points": st.points if st else 0})
    session.commit()
    return out


def _defn(session: Session, code: str) -> CurveDefinition:
    d = session.get(CurveDefinition, code.upper())
    if d is None:
        raise NotFoundError(f"Curve '{code}' not found")
    return d


@router.get("/{code}")
def curve(code: str, on: date | None = None, session: Session = Depends(get_session)):
    d = _defn(session, code)
    day, pts = cv.curve_on(session, d.code, on)
    if day is None:
        raise NotFoundError(f"No data for curve {d.code}" + (f" on or before {on}" if on else ""))
    out = {"code": d.code, "date": day, "requested": on, "rate_type": d.rate_type, "compounding": d.compounding,
           "build_method": d.build_method, "points": pts.to_dict("records"), "standard_tenors": cv.standard_tenors(d, pts)}
    if d.rate_type in ("zero", "real_zero") and len(pts) >= 2:
        out["forwards"] = cv.forwards(pts["tenor_days"].to_numpy(), pts["rate"].to_numpy())
    return out


@router.get("/{code}/history")
def history(code: str, tenor_days: int, start_date: date, end_date: date, session: Session = Depends(get_session)):
    d = _defn(session, code)
    s = cv.tenor_history(session, d.code, tenor_days, start_date, end_date)
    return {"code": d.code, "tenor_days": tenor_days, "data": [{"date": k, "rate": float(v)} for k, v in s.items()]}
