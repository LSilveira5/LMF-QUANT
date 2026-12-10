"""Covenant monitor (v2.0). Contract: docs/contracts/v2_covenants.md. Rules are per account (api/policy.py)."""

from datetime import UTC, date, datetime
from typing import Literal

from fastapi import APIRouter, Depends, Query, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from lmf_quant.api.routers.fundamentals import _company
from lmf_quant.credit import covenants as rule
from lmf_quant.database.session import get_session
from lmf_quant.fundamentals import pit
from lmf_quant.services import covenants as svc

router = APIRouter(prefix="/covenants", tags=["covenants"])
Operator = Literal["<=", "<", ">=", ">"]
Basis = Literal["latest", "fy"]


class CovenantCreate(BaseModel):
    tax_id: str = Field(..., max_length=40)
    id_type: str = Field("CNPJ", max_length=10)
    name: str = Field(..., max_length=400)
    metric: str = Field(..., max_length=40)
    operator: Operator
    threshold: float
    basis: Basis = "latest"
    note: str = Field("", max_length=4000)


class CovenantUpdate(BaseModel):
    name: str | None = Field(None, max_length=400)
    metric: str | None = Field(None, max_length=40)
    operator: Operator | None = None
    threshold: float | None = None
    basis: Basis | None = None
    note: str | None = Field(None, max_length=4000)


@router.get("/metrics")
def metrics():
    """Lines of the company sheet a covenant can test, and the operators."""
    return {"rule": rule.RULE, "metrics": list(rule.METRICS), "operators": list(rule.OPERATORS),
            "bases": list(rule.BASES), "near_threshold": rule.NEAR}


@router.get("")
def monitor(as_of: date | None = Query(None, description="Virtual date (default: today)"), tax_id: str | None = None,
            id_type: str = "CNPJ", session: Session = Depends(get_session)):
    day = pit._check_as_of(as_of or datetime.now(UTC).date())
    return svc.monitor(session, day, _company(session, tax_id, id_type) if tax_id else None)


@router.post("", status_code=201)
def create(body: CovenantCreate, session: Session = Depends(get_session)):
    out = svc.create(session, _company(session, body.tax_id, body.id_type), name=body.name, metric=body.metric,
                     operator=body.operator, threshold=body.threshold, basis=body.basis, note=body.note)
    session.commit()
    return out


@router.patch("/{covenant_id}")
def update(covenant_id: int, body: CovenantUpdate, session: Session = Depends(get_session)):
    out = svc.update(session, covenant_id, **body.model_dump(exclude_unset=True))
    session.commit()
    return out


@router.delete("/{covenant_id}", status_code=204)
def delete(covenant_id: int, session: Session = Depends(get_session)):
    svc.remove(session, covenant_id)
    session.commit()
    return Response(status_code=204)
