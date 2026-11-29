"""Daily scheduler inside the worker (no cron, no new dependency).

The agenda is declarative (``Settings.schedule``: name, job kind, time in UTC, weekdays). On every tick the worker
asks which tasks are DUE: today (UTC) is one of its weekdays, the scheduled time has passed, and it is still inside
the tolerance window (``tolerance_minutes`` after the time, never beyond the UTC day). A due task is enqueued with
``jobs.schedule_key = "<name>:<UTC date>"``, a UNIQUE column: the insert is ``ON CONFLICT DO NOTHING``, so a task is
enqueued at most once per day however many workers tick, and a failed run is not re-enqueued the same day (the
failure is the job's own record; re-submit by hand). A worker that was down at the time catches up the CURRENT day
only; past days are never replayed. The clock is injectable (``now``) for tests.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from lmf_quant.config.settings import ScheduleEntry, Settings
from lmf_quant.database.models import Job
from lmf_quant.jobs.queue import enqueue_once

log = logging.getLogger(__name__)
TICK_SECONDS = 30.0


def utc_now() -> datetime:
    return datetime.now(UTC)


def _as_utc(now: datetime) -> datetime:
    if now.tzinfo is None:
        raise ValueError("the scheduler clock must be timezone-aware (UTC)")
    return now.astimezone(UTC)


def scheduled_at(entry: ScheduleEntry, day: date) -> datetime:
    h, m = (int(x) for x in entry.time_utc.split(":"))
    return datetime.combine(day, time(h, m), tzinfo=UTC)


def key_for(entry: ScheduleEntry, day: date) -> str:
    return f"{entry.name}:{day.isoformat()}"


def _window(entry: ScheduleEntry, settings: Settings, day: date) -> tuple[datetime, datetime]:
    start = scheduled_at(entry, day)
    tol = entry.tolerance_minutes if entry.tolerance_minutes is not None else settings.schedule_tolerance_minutes
    end = min(start + timedelta(minutes=max(tol, 0)), datetime.combine(day + timedelta(days=1), time(0), tzinfo=UTC))
    return start, end


def due_entries(settings: Settings, now: datetime) -> list[tuple[ScheduleEntry, date]]:
    """Entries to enqueue at ``now`` (today's UTC occurrence only)."""
    now = _as_utc(now)
    if not settings.schedule_enabled:
        return []
    out = []
    for e in settings.schedule:
        if not e.enabled or now.weekday() not in e.weekdays:
            continue
        start, end = _window(e, settings, now.date())
        if start <= now < end:
            out.append((e, now.date()))
    return out


def tick(factory: sessionmaker, settings: Settings, now: Callable[[], datetime] = utc_now) -> list[str]:
    """Enqueue the due tasks that are not yet enqueued today. Returns the keys it created. One entry failing never
    stops the others (the error is logged); the next tick tries again."""
    created = []
    for entry, day in due_entries(settings, now()):
        key = key_for(entry, day)
        try:
            with factory() as s:
                job_id = enqueue_once(s, key, entry.kind, dict(entry.params), name=f"[agenda] {entry.name} {day}")
                s.commit()
            if job_id is not None:
                created.append(key)
                log.info("scheduled job enqueued", extra={"schedule_key": key, "job_id": str(job_id)})
        except Exception:
            log.exception("scheduler: could not enqueue %s", key)
    return created


def next_run(entry: ScheduleEntry, settings: Settings, now: datetime, enqueued_today: bool) -> datetime | None:
    """When the entry runs next: today's time if today is a day of the entry, it is not enqueued yet and the window
    has not closed (a time already passed inside the window means "due now", reported as ``now``); otherwise the
    next matching day."""
    now = _as_utc(now)
    if not settings.schedule_enabled or not entry.enabled:
        return None
    for i in range(8):
        day = now.date() + timedelta(days=i)
        if day.weekday() not in entry.weekdays:
            continue
        start, end = _window(entry, settings, day)
        if i == 0 and (enqueued_today or now >= end):
            continue
        return max(start, now) if i == 0 else start
    return None


def schedule_status(session: Session, settings: Settings, now: Callable[[], datetime] = utc_now) -> dict:
    n = _as_utc(now())
    tasks = []
    for e in settings.schedule:
        last = session.scalars(select(Job).where(Job.schedule_key.like(f"{e.name}:%"))
                               .order_by(Job.created_at.desc()).limit(1)).first()
        today_done = bool(last and last.schedule_key == key_for(e, n.date()))
        tasks.append({
            "name": e.name, "kind": e.kind, "time_utc": e.time_utc, "weekdays": e.weekdays, "enabled": e.enabled,
            "tolerance_minutes": e.tolerance_minutes if e.tolerance_minutes is not None
            else settings.schedule_tolerance_minutes,
            "next_run": next_run(e, settings, n, today_done),
            "last_run": None if last is None else {
                "job_id": str(last.id), "schedule_key": last.schedule_key, "status": last.status,
                "message": last.message, "error": last.error, "created_at": last.created_at,
                "started_at": last.started_at, "finished_at": last.finished_at}})
    return {"enabled": settings.schedule_enabled, "now": n, "tasks": tasks}
