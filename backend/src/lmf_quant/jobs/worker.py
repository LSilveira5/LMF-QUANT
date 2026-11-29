"""Job worker: ``python -m lmf_quant.jobs.worker``.

Loop: fail stale jobs, claim the oldest queued job, run its handler, record the outcome. A
background thread keeps the heartbeat while a handler runs (some steps, e.g. downloads, report
no progress for minutes). Several workers can run at once; SKIP LOCKED keeps them apart.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import socket
import threading
import time
import uuid

from sqlalchemy.orm import sessionmaker

from lmf_quant.config import get_settings
from lmf_quant.config.logging import configure_logging
from lmf_quant.core.errors import JobCancelled, LMFError, ValidationError, structured_error
from lmf_quant.database.models import Job
from lmf_quant.database.ownership import owner_scope, scope_for
from lmf_quant.jobs import backtest_job, schedule
from lmf_quant.jobs.handlers import HANDLERS
from lmf_quant.jobs.queue import JobContext, claim, fail_stale, job_timeout_seconds, sanitize_error

log = logging.getLogger(__name__)
HEARTBEAT_SECONDS = 15
WATCHDOG_POLL_SECONDS = 1.0
HARD_EXIT_CODE = 70
DETAIL_KINDS = frozenset({"backtest", "strategy_comparison", "allocator_comparison", "cost_sensitivity",
                          "delay_sensitivity"})      # kinds whose failure always carries ``error_detail`` (the sync endpoint's body)


def timeout_message(timeout: int) -> str:
    return (f"Job exceeded the time limit of {timeout} s and was stopped; its uncommitted work was rolled back (steps it had already committed, e.g. in a data sync, are kept). "
            "Resubmit with a smaller scope or raise LMF_JOB_TIMEOUT_SECONDS / LMF_JOB_TIMEOUT_OVERRIDES.")


def _hard_exit(code: int) -> None:  # pragma: no cover - replaced in tests
    os._exit(code)


def reap_children() -> int:
    """Terminate the worker's remaining child processes (research pool). Returns how many were alive."""
    kids = multiprocessing.active_children()
    for p in kids:
        p.terminate()
    for p in kids:
        p.join(5)
    return len(kids)


def watchdog(ctx: JobContext, stop: threading.Event, timeout: int, grace: int, poll: float = WATCHDOG_POLL_SECONDS) -> None:
    """Backstop of the cooperative timeout (`ctx.cancelled()`): a handler stuck outside any check (a hung download, a
    long C call) is never freed by the flag, and the heartbeat would keep it `running` forever. `grace` seconds after the
    limit: mark the job failed, stop the heartbeat, kill the children and EXIT the worker process (uncommitted work is
    rolled back by PostgreSQL when the connection dies; a supervisor restarts the worker)."""
    while not stop.wait(poll):
        if ctx._clock() >= ctx.started + timeout + grace:
            log.error("job stuck past its time limit; stopping the worker process",
                      extra={"job_id": str(ctx.job_id), "timeout_s": timeout, "grace_s": grace})
            try:
                ctx.finish_timed_out(timeout_message(timeout), ctx.timeout_result)
            finally:
                stop.set()
                reap_children()
                _hard_exit(HARD_EXIT_CODE)
            return


def run_job(job_id: uuid.UUID, factory: sessionmaker) -> str:
    ctx = JobContext(job_id, factory)
    stop = threading.Event()

    def beat():
        while not stop.wait(HEARTBEAT_SECONDS):
            try:
                ctx.heartbeat()
            except Exception:  # pragma: no cover - heartbeat must never kill the job
                log.exception("heartbeat failed")

    t = threading.Thread(target=beat, daemon=True)
    t.start()
    status = "failed"
    try:
        with factory() as s:
            job = s.get(Job, job_id)
            kind = job.kind
            timeout = job_timeout_seconds(kind)
            ctx.set_timeout(timeout)
            if kind in DETAIL_KINDS:
                ctx.timeout_result = backtest_job.timeout_detail(timeout_message(timeout))
            if timeout > 0 and not get_settings().inline_jobs:     # the watchdog exits the process: never the API's
                threading.Thread(target=watchdog, args=(ctx, stop, timeout, get_settings().job_timeout_grace_seconds),
                                 daemon=True).start()
            log.info("job started", extra={"job_id": str(job_id), "kind": kind, "timeout_s": timeout})
            committed, result = False, None
            try:
                handler = HANDLERS.get(kind)
                if handler is None:
                    raise ValidationError(f"Unknown job kind '{kind}'")
                # B4.4 U6: the job runs as its owner (rows it reads are that account's, rows it creates belong to it);
                # no owner (off mode, scheduled, legacy) -> no scope, exactly as before
                owner = job.owner_id
                with owner_scope(scope_for(owner, get_settings().auth_legacy_account or None)):
                    result = handler(s, dict(job.params), ctx)
                    if owner is not None:
                        s.flush()       # pending rows get their owner inside the scope (the commit below runs outside it)
                s.commit()
                committed = True
            except JobCancelled:
                s.rollback()
                reap_children()
                if ctx.timed_out:       # the time limit, not the user: a FAILURE with a clear message
                    msg = timeout_message(timeout)
                    log.error("job timed out", extra={"job_id": str(job_id), "kind": kind, "timeout_s": timeout})
                    ctx.finish_timed_out(msg, ctx.timeout_result)
                    status = "failed"
                else:
                    ctx.finish("cancelled", message="Cancelled by the user.")
                    status = "cancelled"
            except LMFError as exc:
                s.rollback()
                log.warning("job failed", extra={"job_id": str(job_id), "kind": kind, "error": str(exc)[:500]})
                # a structured failure (e.g. DataQualityError: full error list + override field) goes to
                # job.result next to the text error (kept as is for older clients); see api.routers.jobs.job_out
                ctx.finish("failed", error=str(exc),
                           result=backtest_job.failure_detail(exc) if kind in DETAIL_KINDS else structured_error(exc))
            except Exception as exc:  # unexpected: full text (and traceback) only in the log
                s.rollback()
                log.exception("job failed", extra={"job_id": str(job_id)})
                ctx.finish("failed", error=sanitize_error(exc),
                           result=backtest_job.failure_detail(exc) if kind in DETAIL_KINDS else None)
            if committed:
                # the handler's work is committed: recording the outcome must never turn it into a failure
                try:
                    ctx.finish("succeeded", result=result, message="Completed.")
                except Exception:
                    log.exception("could not store the result of job %s", job_id)
                    ctx.finish("succeeded", result=None, message="Completed (result could not be stored).")
                status = "succeeded"
    finally:
        stop.set()
    log.info("job finished", extra={"job_id": str(job_id), "status": status})
    return status


def run_pending(factory: sessionmaker, worker: str, max_jobs: int | None = None) -> int:
    """Run queued jobs until the queue is empty (or ``max_jobs``). Returns how many ran."""
    n = 0
    while max_jobs is None or n < max_jobs:
        with factory() as s:
            fail_stale(s, get_settings().job_stale_seconds)
            job_id = claim(s, worker)
        if job_id is None:
            return n
        run_job(job_id, factory)
        n += 1
    return n


def main() -> None:  # pragma: no cover - process entry point
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    from lmf_quant.database.session import _session_factory, set_role

    set_role("worker")      # PostgreSQL limits of the worker (and, through the environment, of its pool children)
    factory = _session_factory()
    worker = f"{socket.gethostname()}:{os.getpid()}"
    log.info("worker started", extra={"worker": worker})
    log.info("scheduler %s", "on: " + ", ".join(f"{e.name}@{e.time_utc}Z" for e in settings.schedule if e.enabled)
             if settings.schedule_enabled else "off (LMF_SCHEDULE_ENABLED=false)")
    last_tick = float("-inf")
    while True:
        if settings.schedule_enabled and time.monotonic() - last_tick >= schedule.TICK_SECONDS:
            last_tick = time.monotonic()
            schedule.tick(factory, settings)     # enqueues the day's due tasks once (unique key); never raises
        if run_pending(factory, worker) == 0:
            time.sleep(1.0)


if __name__ == "__main__":  # pragma: no cover
    main()
