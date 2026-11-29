"""Background jobs: submit, follow (progress), cancel."""

from __future__ import annotations

import threading
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.api import policy
from lmf_quant.config import get_settings
from lmf_quant.core.errors import NotFoundError, ValidationError
from lmf_quant.database.models import Job
from lmf_quant.database.session import _session_factory, get_session
from lmf_quant.jobs.handlers import HANDLERS, validate
from lmf_quant.jobs.queue import TERMINAL, enqueue, enqueue_idempotent

router = APIRouter(prefix="/jobs", tags=["jobs"])


class JobSubmit(BaseModel):
    kind: str = Field(..., description=f"One of {sorted(HANDLERS)}")
    name: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = Field(None, description="Optional idempotency key (same as the Idempotency-Key header): a retried "
                                   "submit with the same key, kind and params returns the existing job.")


def error_detail(j: Job | None) -> dict | None:
    """Structured detail of a FAILED job (the worker stores it in ``job.result``, e.g. ``{"error_type":
    "DataQualityError", "data_quality_errors": {symbol: [{type, date, detail}]}, "override_field":
    "data_quality_override"}``); None otherwise (and for jobs that failed before it was recorded)."""
    if j is None or j.status != "failed" or not isinstance(j.result, dict) or "error_type" not in j.result:
        return None
    return j.result


def job_out(j: Job) -> dict:
    from lmf_quant.jobs.backtest_job import job_stage

    return {"id": str(j.id), "kind": j.kind, "name": j.name, "status": j.status, "progress": j.progress,
            "message": j.message, "stage": job_stage(j.kind, j.status, j.message), "result": j.result, "error": j.error, "error_detail": error_detail(j),
            "cancel_requested": j.cancel_requested, "origin": j.origin,
            "worker": j.worker, "created_at": j.created_at, "started_at": j.started_at,
            "finished_at": j.finished_at, "heartbeat_at": j.heartbeat_at}


def _idempotency_key(header: str | None, body: str | None) -> str | None:
    key = header if header is not None else body
    if header is not None and body is not None and header != body:
        raise ValidationError("Idempotency-Key and request_id differ; send one of them (or the same value).")
    if key is None:
        return None
    if not 1 <= len(key) <= 200 or not key.isprintable():
        raise ValidationError("The idempotency key must be 1 to 200 printable characters.")
    return key


def _payload(params: dict) -> dict:
    """The submitted parameters without the server-side pin (a replay carries a later instant)."""
    from lmf_quant.jobs.backtest_job import PIN_KEY

    return {k: v for k, v in (params or {}).items() if k != PIN_KEY}


@router.post("", status_code=202, responses={409: {"description": "Idempotency key already used with different parameters"}})
def submit(body: JobSubmit, request: Request, session: Session = Depends(get_session),
           idempotency_key: str | None = Header(None, alias="Idempotency-Key")):
    """Queue a job. It runs in a worker process (``python -m lmf_quant.jobs.worker``), or in a
    thread of the API process when LMF_INLINE_JOBS=true.

    ``backtest`` jobs are checked here exactly like ``POST /backtests`` (invalid config -> the same 422 body; strategy
    version gate -> 422 ``StrategyVersionError``) and their knowledge instant is pinned now. An optional idempotency key
    (``Idempotency-Key`` header or ``request_id``) makes a retried submit return the existing job (``deduplicated: true``)."""
    key = _idempotency_key(idempotency_key, body.request_id)
    params = body.params
    policy.check_job_submit(request, session, body.kind, params)     # B4.4 U6: jwt mode only (admin kinds, referenced ids)
    if body.kind == "backtest":
        from lmf_quant.jobs.backtest_job import prepare_submit

        params = prepare_submit(session, params)
    elif body.kind == "strategy_comparison":        # B4.1.5 S5b: every cell validated, the version gate of EVERY strategy
        from lmf_quant.research.strategy_comparison import prepare_submit as prepare_comparison

        params = prepare_comparison(session, params)
    elif body.kind == "allocator_comparison":       # B4.2a P3: every method validated, RULE_BUILDER refused, version gate
        from lmf_quant.research.allocator_comparison import prepare_submit as prepare_allocators

        params = prepare_allocators(session, params)
    elif body.kind == "cost_sensitivity":           # B4.3 R2: common config + the two cost lists validated, version gate
        from lmf_quant.research.cost_sensitivity import prepare_submit as prepare_costs

        params = prepare_costs(session, params)
    elif body.kind == "delay_sensitivity":          # V12 (rules_v12): common config + the delay list validated, version gate
        from lmf_quant.research.delay_sensitivity import prepare_submit as prepare_delays

        params = prepare_delays(session, params)
    validate(body.kind, params)
    if key is None:
        job, created = enqueue(session, body.kind, params, body.name), True
    else:
        job, created = enqueue_idempotent(session, body.kind, params, key, body.name)
        if not created and _payload(job.params) != _payload(body.params):
            return JSONResponse(status_code=409, content={
                "error": "IdempotencyKeyConflict", "job_id": str(job.id),
                "detail": "This idempotency key was already used for a job with different parameters; "
                          "use a new key for a new submission."})
    session.commit()
    if created:
        run_inline_if_configured()
    return {**job_out(job), "deduplicated": not created}


def run_inline_if_configured() -> None:
    """With LMF_INLINE_JOBS=true (no worker process), run the queue in a thread of the API."""
    if get_settings().inline_jobs:
        from lmf_quant.jobs.worker import run_pending

        threading.Thread(target=run_pending, args=(_session_factory(), "api-inline", 1), daemon=True).start()


@router.get("")
def list_jobs(status: str | None = None, kind: str | None = None, limit: int = Query(50, le=500),
              session: Session = Depends(get_session)):
    q = select(Job).order_by(Job.created_at.desc()).limit(limit)
    if status:
        q = q.where(Job.status == status)
    if kind:
        q = q.where(Job.kind == kind)
    return [job_out(j) for j in session.scalars(q)]


@router.get("/schedule")
def get_schedule(session: Session = Depends(get_session)):
    """The worker's daily agenda: per task its time (UTC), next run, and the last scheduled job and its status."""
    from lmf_quant.jobs.schedule import schedule_status

    return schedule_status(session, get_settings())


def _job(session: Session, job_id: UUID) -> Job:
    j = session.get(Job, job_id)
    if j is None:
        raise NotFoundError(f"Job {job_id} not found")
    return j


@router.get("/{job_id}")
def get_job(job_id: UUID, session: Session = Depends(get_session)):
    return job_out(_job(session, job_id))


@router.post("/{job_id}/cancel")
def cancel(job_id: UUID, session: Session = Depends(get_session)):
    """Request cancellation: a queued job is cancelled at once; a running one stops at its next check."""
    j = _job(session, job_id)
    if j.status not in TERMINAL:
        j.cancel_requested = True
        if j.status == "queued":
            j.status, j.message = "cancelled", "Cancelled before it started."
        session.commit()
    return job_out(j)
