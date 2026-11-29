"""Job queue on PostgreSQL (no extra infrastructure).

* enqueue: insert a ``queued`` row.
* claim: ``UPDATE ... WHERE id = (SELECT id ... FOR UPDATE SKIP LOCKED LIMIT 1)`` so concurrent
  workers never take the same job.
* progress / heartbeat / cancel flags are written through a SEPARATE session that commits
  immediately, independent of the (possibly long) transaction doing the work.
* stale jobs: ``running`` with no heartbeat for ``job_stale_seconds`` are failed (their worker
  died); nothing is retried automatically, the user re-submits.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, sessionmaker

from lmf_quant.config import get_settings
from lmf_quant.core.errors import QueueFullError
from lmf_quant.database.models import Job

TERMINAL = ("succeeded", "failed", "cancelled")


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None                      # JSONB has no NaN / Infinity
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_clean(x) for x in v]
    return v


def sanitize_result(result):
    """A job result that PostgreSQL JSONB can store: dates/Decimals/UUIDs become text, NaN/Inf become null, objects
    that JSON cannot represent are replaced by an explicit marker (never an exception: the work is already committed)."""
    if result is None:
        return None
    try:
        return json.loads(json.dumps(_clean(result), default=str))
    except (TypeError, ValueError):
        return {"_result_not_serialisable": True}


def sanitize_error(exc: BaseException, limit: int = 300) -> str:
    """Short, safe text for ``jobs.error`` (returned by GET /jobs): exception type and first line of the message,
    without SQL statements or bound parameters (database errors keep only the driver error class). The full text
    goes to the log."""
    from sqlalchemy.exc import SQLAlchemyError

    name = type(exc).__name__
    if isinstance(exc, SQLAlchemyError):
        orig = getattr(exc, "orig", None)
        return f"{name}: database error" + (f" ({type(orig).__name__})" if orig is not None else "")
    msg = (str(exc).strip().splitlines() or [""])[0]
    for marker in ("[SQL:", "[parameters:", "SELECT ", "INSERT ", "UPDATE ", "DELETE "):
        i = msg.find(marker)
        if i >= 0:
            msg = msg[:i].rstrip()
    msg = msg[:limit]
    return f"{name}: {msg}" if msg else name


QUEUE_LOCK_KEY = 7_305_001          # advisory lock: the count-then-insert of the queue cap is atomic across API processes


def check_queue_capacity(session: Session, max_pending: int | None = None) -> None:
    """Refuse (QueueFullError, HTTP 429) when `max_pending` jobs are already queued. Scheduled jobs (`enqueue_once`) are
    exempt on purpose: at most one per agenda entry per day (unique key), and losing one silently is worse than 1 extra."""
    limit = get_settings().job_queue_max_pending if max_pending is None else max_pending
    _check_account_capacity(session)          # B4.4 U6: per account (jwt mode only)
    if limit <= 0:
        return
    session.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": QUEUE_LOCK_KEY})
    n = session.scalar(text("SELECT count(*) FROM jobs WHERE status = 'queued'"))
    if n >= limit:
        raise QueueFullError(f"The job queue is full ({n} queued, limit {limit}); wait for some to finish or cancel "
                             "queued ones, then submit again.")


def _check_account_capacity(session: Session) -> None:
    """B4.4 U6 (jwt mode: an ownership scope is active): at most ``account_job_queue_max_pending`` queued jobs per account
    (QueueFullError, HTTP 429), counted under the queue lock. No scope (off mode, scheduled jobs): nothing."""
    from lmf_quant.database.ownership import current_scope

    scope, cap = current_scope(), get_settings().account_job_queue_max_pending
    if scope is None or cap <= 0:
        return
    session.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": QUEUE_LOCK_KEY})
    mine = session.scalar(text("SELECT count(*) FROM jobs WHERE status = 'queued' AND owner_id = :o"), {"o": scope.owner_id})
    if mine >= cap:
        raise QueueFullError(f"Your job queue is full ({mine} queued, limit {cap} per account, "
                             "LMF_ACCOUNT_JOB_QUEUE_MAX_PENDING); wait for some to finish or cancel queued ones.")


def job_timeout_seconds(kind: str, settings=None) -> int:
    """Wall-clock limit (s) of a running job of `kind` (0 = none)."""
    s = settings or get_settings()
    return int(s.job_timeout_overrides.get(kind, s.job_timeout_seconds))


def enqueue(session: Session, kind: str, params: dict, name: str | None = None,
            max_pending: int | None = None) -> Job:
    check_queue_capacity(session, max_pending)
    job = Job(kind=kind, params=params, name=name, status="queued", progress=0.0, cancel_requested=False)
    session.add(job)
    session.flush()
    return job


IDEMPOTENCY_PREFIX = "idem/"        # in ``jobs.schedule_key`` (UNIQUE, 80 chars): "idem/" + sha256 hex (64) = 69; no migration


def idempotency_key(kind: str, key: str) -> str:
    """The unique ``schedule_key`` of a client request id: scoped by kind, hashed (the raw key is never stored). B4.4 U6:
    in jwt mode also scoped by the account (two accounts never share a key); off mode: the previous value exactly."""
    import hashlib

    from lmf_quant.database.ownership import current_scope

    scope = current_scope()
    raw = f"{kind}|{key}" if scope is None else f"{scope.owner_id}|{kind}|{key}"
    return IDEMPOTENCY_PREFIX + hashlib.sha256(raw.encode()).hexdigest()


def find_by_idempotency_key(session: Session, kind: str, key: str) -> Job | None:
    from sqlalchemy import select

    return session.scalars(select(Job).where(Job.schedule_key == idempotency_key(kind, key))).first()


def enqueue_idempotent(session: Session, kind: str, params: dict, key: str, name: str | None = None,
                       max_pending: int | None = None) -> tuple[Job, bool]:
    """``enqueue`` keyed by a client request id: returns ``(job, created)``. A retry of the same submit gets the existing job
    (never a second one, and never the queue-cap refusal); a concurrent duplicate loses the unique-key insert
    (ON CONFLICT DO NOTHING) and also gets the winner. Does not commit. The caller compares ``params`` of the returned job."""
    existing = find_by_idempotency_key(session, kind, key)
    if existing is not None:
        return existing, False
    check_queue_capacity(session, max_pending)
    from lmf_quant.database.ownership import current_scope

    owner = {} if current_scope() is None else {"owner_id": current_scope().owner_id}    # B4.4 U6 (Core insert: no ORM fill)
    stmt = (pg_insert(Job).values(kind=kind, params=params, name=name, status="queued", progress=0.0,
                                  cancel_requested=False, schedule_key=idempotency_key(kind, key), **owner)
            .on_conflict_do_nothing(index_elements=["schedule_key"]).returning(Job.id))
    job_id = session.execute(stmt).scalar()
    if job_id is None:
        session.expire_all()
        return find_by_idempotency_key(session, kind, key), False
    return session.get(Job, job_id), True


def enqueue_once(session: Session, schedule_key: str, kind: str, params: dict, name: str | None = None,
                 origin: str = "schedule") -> uuid.UUID | None:
    """Insert a queued job unless ``schedule_key`` already exists (unique constraint: atomic across workers).
    Returns the new job id, or None when another enqueue already took the key. Does not commit."""
    stmt = (pg_insert(Job).values(kind=kind, params=params, name=name, status="queued", progress=0.0,
                                  cancel_requested=False, origin=origin, schedule_key=schedule_key)
            .on_conflict_do_nothing(index_elements=["schedule_key"]).returning(Job.id))
    return session.execute(stmt).scalar()


def claim(session: Session, worker: str) -> uuid.UUID | None:
    """The oldest claimable queued job. B4.4 U6: a job of an account that already has ``account_jobs_max_running`` running
    jobs is skipped (it stays queued); jobs without an owner (off mode, scheduled, legacy) are never skipped. Across several
    worker processes two claims may race past the cap by one (each sees the other's job still queued)."""
    cap = get_settings().account_jobs_max_running
    row = session.execute(text("""
        UPDATE jobs SET status = 'running', started_at = now(), heartbeat_at = now(), worker = :w
        WHERE id = (SELECT j.id FROM jobs j WHERE j.status = 'queued' AND NOT j.cancel_requested
                    AND (j.owner_id IS NULL OR :cap <= 0 OR (SELECT count(*) FROM jobs r
                         WHERE r.owner_id = j.owner_id AND r.status = 'running') < :cap)
                    ORDER BY j.created_at FOR UPDATE SKIP LOCKED LIMIT 1)
        RETURNING id
    """), {"w": worker, "cap": cap}).first()
    session.commit()
    return row[0] if row else None


def fail_stale(session: Session, stale_seconds: int) -> int:
    msg = "Worker stopped responding (no heartbeat for " + str(int(stale_seconds)) + " s); resubmit the job."
    stale = session.execute(text("""
        UPDATE jobs SET status = 'failed', finished_at = now(), error = :msg
        WHERE status = 'running' AND heartbeat_at < now() - make_interval(secs => :s)
        RETURNING id
    """), {"s": stale_seconds, "msg": msg}).scalars().all()
    n = len(stale)
    if stale:   # the experiment linked to a dead job would stay 'running' forever
        session.execute(text("""
            UPDATE experiments SET status = 'failed', finished_at = now(), error = :msg
            WHERE job_id = ANY(:ids) AND status IN ('queued', 'running')
        """), {"ids": stale, "msg": msg})
    n += session.execute(text("""
        UPDATE jobs SET status = 'cancelled', finished_at = now(), message = 'Cancelled before it started.'
        WHERE status = 'queued' AND cancel_requested
    """)).rowcount
    session.commit()
    return n


class JobContext:
    """Progress, heartbeat and cancellation for one running job (own short transactions)."""

    def __init__(self, job_id: uuid.UUID, factory: sessionmaker, min_interval: float = 0.5,
                 clock: Callable[[], float] = time.monotonic):
        self.job_id, self.factory, self.min_interval = job_id, factory, min_interval
        self._clock = clock                 # injectable (tests): drives the deadline only
        self.started = clock()
        self.deadline: float | None = None  # set by the worker from the kind's timeout; None = no limit
        self.timed_out = False
        self.timeout_result: dict | None = None   # structured detail stored with a time-limit failure (kinds that expose one)
        self._last_progress = 0.0
        self._last_cancel_check = 0.0
        self._cancelled = False

    def _exec(self, sql: str, **params):
        with self.factory() as s:
            r = s.execute(text(sql), {"id": self.job_id, **params})
            s.commit()
            return r

    def progress(self, fraction: float | None, message: str | None = None, force: bool = False) -> None:
        """``fraction`` None keeps the stored fraction (a stage whose extent is unknown: no invented percentage)."""
        now = time.monotonic()
        if not force and now - self._last_progress < self.min_interval:
            return
        self._last_progress = now
        self._exec("UPDATE jobs SET progress = COALESCE(:p, progress), message = COALESCE(:m, message), heartbeat_at = now() "
                   "WHERE id = :id", p=None if fraction is None else max(0.0, min(1.0, float(fraction))), m=message)

    def heartbeat(self) -> None:
        self._exec("UPDATE jobs SET heartbeat_at = now() WHERE id = :id")

    def set_timeout(self, seconds: int) -> None:
        self.deadline = self.started + seconds if seconds > 0 else None

    def cancelled(self, fresh: bool = False) -> bool:
        """``fresh``: read the flag now (the last check before a commit), not at most once per second.
        True once the user asked to cancel OR the job's time limit passed (`timed_out`): handlers poll this and raise
        JobCancelled; the worker tells the two apart by `timed_out`."""
        if self.deadline is not None and self._clock() >= self.deadline:
            self.timed_out = self._cancelled = True
            return True
        now = time.monotonic()
        if self._cancelled or (not fresh and now - self._last_cancel_check < 1.0):
            return self._cancelled
        self._last_cancel_check = now
        with self.factory() as s:
            self._cancelled = bool(s.scalar(text("SELECT cancel_requested FROM jobs WHERE id = :id"),
                                            {"id": self.job_id}))
        return self._cancelled

    def finish_timed_out(self, message: str, result: dict | None = None) -> bool:
        """Fail the job (and the experiment linked to it) with the time-limit message. Only a job still `running` is
        touched: a job that already reached a terminal state keeps it. Returns whether it changed."""
        with self.factory() as s:
            n = s.execute(text("UPDATE jobs SET status = 'failed', finished_at = now(), error = :m, message = :m "
                               "WHERE id = :id AND status = 'running'"), {"id": self.job_id, "m": message}).rowcount
            if n and result is not None:         # structured detail of the kinds that expose one (backtest)
                job = s.get(Job, self.job_id)
                job.result = sanitize_result(result)
            s.execute(text("UPDATE experiments SET status = 'failed', finished_at = now(), error = :m "
                           "WHERE job_id = :id AND status IN ('queued', 'running', 'cancelled')"),
                      {"id": self.job_id, "m": message})
            s.commit()
        return bool(n)

    def finish(self, status: str, result: dict | None = None, error: str | None = None,
               message: str | None = None) -> None:
        with self.factory() as s:
            job = s.get(Job, self.job_id)
            job.status, job.result, job.error, job.finished_at = status, sanitize_result(result), error, datetime.now(UTC)
            if status == "succeeded":
                job.progress = 1.0
            if message:
                job.message = message
            s.commit()
