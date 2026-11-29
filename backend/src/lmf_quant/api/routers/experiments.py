"""Research experiments: create, run (as a job), reopen, reproduce, compare; dataset snapshots."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import String, cast, select
from sqlalchemy.orm import Session

from lmf_quant.api.auth import principal_of
from lmf_quant.api.routers.jobs import error_detail, job_out, run_inline_if_configured
from lmf_quant.core.errors import NotFoundError
from lmf_quant.database.models import DatasetSnapshot, Experiment, Job
from lmf_quant.database.session import get_session
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as svc
from lmf_quant.services import org
from lmf_quant.services.provenance import experiment_provenance

router = APIRouter(tags=["experiments"])


class ExperimentCreate(BaseModel):
    name: str | None = Field(None, max_length=200)
    notes: str | None = None
    spec: ResearchSpec
    run: bool = Field(True, description="Queue the execution right away")


class ReproduceRequest(BaseModel):
    mode: Literal["snapshot", "live"] = Field(
        "snapshot", description="snapshot: frozen data of the original run; live: current data")


class CompareRequest(BaseModel):
    ids: list[UUID] = Field(..., min_length=2, max_length=10)


def summary(e: Experiment) -> dict:
    rep = e.reproduction or {}
    return {"id": str(e.id), "name": e.name, "study": e.study, "status": e.status, "data_mode": e.data_mode,
            "spec_hash": e.spec_hash, "strategy": e.spec["config"]["strategy"], "assets": e.spec["config"]["assets"],
            "dataset_snapshot_id": e.dataset_snapshot_id, "reproduction_of": str(e.reproduction_of) if e.reproduction_of
            else None, "reproduction_exact": rep.get("exact"), "engine_version": e.engine_version,
            "created_at": e.created_at, "finished_at": e.finished_at, "error": e.error}


def detail(session: Session, e: Experiment) -> dict:
    snap = session.get(DatasetSnapshot, e.dataset_snapshot_id) if e.dataset_snapshot_id else None
    job = session.get(Job, e.job_id) if e.job_id else None
    return {**summary(e), "notes": e.notes, "spec": e.spec, "resolved": e.resolved, "results": e.results,
            "reproduction": e.reproduction, "backtest_id": str(e.backtest_id) if e.backtest_id else None,
            "research_run_id": str(e.research_run_id) if e.research_run_id else None,
            "app_version": e.app_version, "started_at": e.started_at,
            "provenance": experiment_provenance(session, e),      # B4 F0.2: tier, licences, versions, warnings
            "job": job_out(job) if job else None,
            # structured failure (DataQualityError: full list + override field) recorded on the experiment's job;
            # None when the run did not fail that way or the job is gone (clients fall back to ``error``)
            "error_detail": error_detail(job) if e.status == "failed" else None,
            "dataset_snapshot": None if snap is None else {
                "id": snap.id, "items": snap.items, "bytes": snap.bytes, "created_at": snap.created_at,
                "versions": snap.manifest.get("versions"),
                "used_by": session.scalars(select(Experiment.id).where(
                    Experiment.dataset_snapshot_id == snap.id)).all().__len__()}}


@router.post("/experiments", status_code=201)
def create(body: ExperimentCreate, session: Session = Depends(get_session)):
    exp = svc.create(session, body.spec, body.name, body.notes)
    if body.run:
        svc.submit(session, exp)
    session.commit()
    run_inline_if_configured()
    return detail(session, exp)


@router.get("/experiments")
def list_experiments(limit: int = Query(100, le=500), tag: str | None = None, project_id: int | None = None,
                     favorite: bool | None = None, session: Session = Depends(get_session)):
    q = select(Experiment).order_by(Experiment.created_at.desc()).limit(limit)
    if (u3 := org.filter_clause("experiment", cast(Experiment.id, String), tag, project_id, favorite)) is not None:
        q = q.where(u3)              # B4.4 U3 filters (additive; absent = the previous query)
    return [summary(e) for e in session.scalars(q)]


@router.post("/experiments/compare")
def compare(body: CompareRequest, session: Session = Depends(get_session)):
    return svc.compare(session, body.ids)


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: UUID, session: Session = Depends(get_session)):
    return detail(session, svc.get(session, experiment_id))


@router.post("/experiments/{experiment_id}/run", status_code=202)
def run(experiment_id: UUID, session: Session = Depends(get_session)):
    """(Re)run a draft, failed or cancelled experiment with its own spec."""
    exp = svc.submit(session, svc.get(session, experiment_id))
    session.commit()
    run_inline_if_configured()
    return detail(session, exp)


@router.post("/experiments/{experiment_id}/reproduce", status_code=202)
def reproduce(experiment_id: UUID, body: ReproduceRequest, session: Session = Depends(get_session)):
    """Create and queue a reproduction; its verdict is in ``reproduction`` once it finishes."""
    exp = svc.reproduce(session, experiment_id, body.mode)
    session.commit()
    run_inline_if_configured()
    return detail(session, exp)


@router.get("/dataset-snapshots/{snapshot_id}")
def snapshot(snapshot_id: str, request: Request, session: Session = Depends(get_session)):
    snap = session.get(DatasetSnapshot, snapshot_id)
    if snap is None:
        raise NotFoundError(f"Dataset snapshot {snapshot_id} not found")
    who = principal_of(request)          # B4.4 audit L9: a server filesystem path is not shown to non-admin accounts (jwt)
    path = None if who is not None and who.mode == "jwt" and not who.admin else snap.storage_path
    return {"id": snap.id, "created_at": snap.created_at, "items": snap.items, "bytes": snap.bytes,
            "storage_path": path, "methodology": snap.methodology, "manifest": snap.manifest}
