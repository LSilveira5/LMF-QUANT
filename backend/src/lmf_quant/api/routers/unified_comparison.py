"""B4.4 U1 (read-only, additive): ONE comparison of stored backtests and study cells with a real config diff, and the cells of a
study made addressable. Semantics: ``services.unified_comparison``, ``analytics.unified_comparison``, contract_report.md and
docs/API.md "Comparação unificada". The existing comparison endpoints (``/backtests/comparison``, ``/backtests/compare``,
``/research/{id}/comparison``) are untouched."""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from lmf_quant.api import policy
from lmf_quant.database.session import get_session
from lmf_quant.services import unified_comparison as svc

router = APIRouter(tags=["comparison"])
# Ownership (B4.4 U6, contract_org.md section 4): the study of a path is visible to the account or 404; the refs of a body are
# loaded through ``services.unified_comparison.load_backtest`` / ``load_study`` (``session.get`` under the ORM ownership filter:
# another account's object is None -> the same 404 as a missing one). Idempotent with the entries pre-declared in api/policy.py.
policy.declare("GET", "/research/{run_id}/cells", policy.owned("research_run", "run_id"))
policy.declare("POST", "/comparison/unified", policy.OWNER_SCOPED)


class BacktestRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["backtest"]
    id: UUID


class StudyCellRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["study_cell"]
    study_id: UUID
    index: int = Field(..., ge=0, description="0-based position in GET /research/{study_id}/cells")


Ref = Annotated[BacktestRef | StudyCellRef, Field(discriminator="kind")]


class UnifiedComparisonRequest(BaseModel):
    """2 to 10 stored runs - backtests and / or study cells; the first is the reference of every difference."""

    model_config = ConfigDict(extra="forbid")
    items: list[Ref] = Field(..., min_length=2, max_length=svc.MAX_ITEMS)


@router.get("/research/{run_id}/cells")
def study_cells(run_id: UUID, session: Session = Depends(get_session)):
    """The cells of a ``sensitivity`` / ``walk_forward`` / ``strategy_comparison`` / ``allocator_comparison`` /
    ``cost_sensitivity`` study with the 0-based ``index`` a unified comparison refers to (other kinds: 422)."""
    return svc.list_cells(session, run_id)


@router.post("/comparison/unified")
def unified_comparison(body: UnifiedComparisonRequest, session: Session = Depends(get_session)):
    """Comparability (the existing classes), the config diff value by value, stored metrics and, when at least two items have a
    stored series, the series on the common window. Read-only. No ranking, no score."""
    return svc.unified(session, [r.model_dump(mode="json") for r in body.items])
