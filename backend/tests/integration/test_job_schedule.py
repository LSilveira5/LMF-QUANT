"""Worker scheduler: once per UTC day, idempotent across workers, current-day catch-up only, off by config, failures
recorded. Uses COMMITTED rows in the test database (own sessions) and removes them at the end; the clock is injected."""

from datetime import UTC, datetime, timedelta, timezone
from threading import Barrier, Thread

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import main as api_main
from lmf_quant.config.settings import DEFAULT_SCHEDULE, ScheduleEntry, Settings
from lmf_quant.database.models import Job
from lmf_quant.database.session import get_session
from lmf_quant.jobs import handlers, schedule
from lmf_quant.jobs.worker import run_job

pytestmark = pytest.mark.integration

# 2026-10-14 is a Wednesday
WED = datetime(2026, 10, 14, tzinfo=UTC)


def at(h: int, m: int = 0, days: int = 0) -> datetime:
    return WED + timedelta(days=days, hours=h, minutes=m)


def cfg(**kw) -> Settings:
    entries = kw.pop("entries", [ScheduleEntry(name="tst-a", kind="paper_advance", time_utc="13:00")])
    return Settings(schedule=entries, **kw)


@pytest.fixture
def factory(db_engine):
    f = sessionmaker(bind=db_engine, expire_on_commit=False)

    def clean():
        with f() as s:
            s.execute(delete(Job).where(Job.kind.in_(["paper_advance", "factor"])))
            s.commit()

    clean()
    yield f
    clean()


def keys(f):
    with f() as s:
        return sorted(s.scalars(select(Job.schedule_key).where(Job.kind.in_(["paper_advance", "factor"]))))


def test_default_agenda_is_utc_weekdays():
    by = {e.name: e for e in DEFAULT_SCHEDULE}
    assert by["twse_archive"].time_utc == "22:00" and by["curves_sync"].time_utc == "13:00"
    assert all(e.weekdays == [0, 1, 2, 3, 4] for e in DEFAULT_SCHEDULE if e.name != "cvm_ipe_refresh")
    assert by["cvm_ipe_refresh"].weekdays == [5] and by["cvm_ipe_refresh"].time_utc == "09:00"   # weekly (B3.6.5)
    assert {e.kind for e in DEFAULT_SCHEDULE} <= set(handlers.HANDLERS)


def test_not_due_before_the_time_and_enqueued_once_after(factory):
    s = cfg()
    assert schedule.tick(factory, s, lambda: at(12, 59)) == []
    assert schedule.tick(factory, s, lambda: at(13, 0)) == ["tst-a:2026-10-14"]
    for t in (at(13, 1), at(13, 30), at(20)):                       # later ticks the same day: nothing new
        assert schedule.tick(factory, s, lambda t=t: t) == []
    assert keys(factory) == ["tst-a:2026-10-14"]
    with factory() as ses:
        j = ses.scalars(select(Job).where(Job.kind == "paper_advance")).one()
        assert (j.origin, j.status, j.name) == ("schedule", "queued", "[agenda] tst-a 2026-10-14")


def test_next_day_enqueues_again(factory):
    s = cfg()
    schedule.tick(factory, s, lambda: at(13, 5))
    assert schedule.tick(factory, s, lambda: at(13, 5, days=1)) == ["tst-a:2026-10-15"]
    assert keys(factory) == ["tst-a:2026-10-14", "tst-a:2026-10-15"]


def test_two_workers_ticking_together_enqueue_one(factory):
    s = cfg()
    barrier, out = Barrier(4), []

    def worker():
        barrier.wait()
        out.extend(schedule.tick(factory, s, lambda: at(14)))

    threads = [Thread(target=worker) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert out == ["tst-a:2026-10-14"] and keys(factory) == ["tst-a:2026-10-14"]


def test_catch_up_is_current_day_only(factory):
    # worker starts at 03:00 the next morning (UTC), 14 h after 13:00: outside the 12 h window and another date
    s = cfg()
    assert schedule.tick(factory, s, lambda: at(3, days=1)) == []
    assert keys(factory) == []
    # started 5 h late the same day: caught up, once
    assert schedule.tick(factory, s, lambda: at(18)) == ["tst-a:2026-10-14"]
    # a late start past the tolerance window the same day is not caught up either
    s2 = cfg(schedule_tolerance_minutes=60)
    assert schedule.tick(factory, s2, lambda: at(15, days=1)) == []
    assert keys(factory) == ["tst-a:2026-10-14"]


def test_window_never_crosses_midnight_utc():
    e = ScheduleEntry(name="x", kind="backtest", time_utc="22:00", weekdays=[0, 1, 2, 3, 4, 5, 6])
    s = Settings(schedule=[e], schedule_tolerance_minutes=720)
    assert schedule.due_entries(s, at(23, 59))
    assert [d for _, d in schedule.due_entries(s, at(0, 1, days=1))] == []          # 22:00 of the previous day is gone


def test_weekends_are_skipped(factory):
    s = cfg()
    sat = at(14, days=3)                                                  # 2026-10-17 Saturday
    assert sat.weekday() == 5 and schedule.tick(factory, s, lambda: sat) == []
    assert keys(factory) == []


def test_disabled_by_config(factory):
    assert schedule.tick(factory, cfg(schedule_enabled=False), lambda: at(14)) == []
    off = [ScheduleEntry(name="tst-a", kind="paper_advance", time_utc="13:00", enabled=False)]
    assert schedule.tick(factory, cfg(entries=off), lambda: at(14)) == []
    assert keys(factory) == []
    with factory() as ses:
        st = schedule.schedule_status(ses, cfg(schedule_enabled=False), lambda: at(14))
    assert st["enabled"] is False and st["tasks"][0]["next_run"] is None


def test_time_is_utc_whatever_the_clock_zone(factory):
    # 10:30 at UTC-3 is 13:30 UTC: due. 13:30 local at UTC-3 would be 16:30 UTC (also due), but 09:59-03:00 is 12:59Z
    brt = timezone(timedelta(hours=-3))
    s = cfg()
    assert schedule.tick(factory, s, lambda: datetime(2026, 10, 14, 9, 59, tzinfo=brt)) == []
    assert schedule.tick(factory, s, lambda: datetime(2026, 10, 14, 10, 0, tzinfo=brt)) == ["tst-a:2026-10-14"]
    with pytest.raises(ValueError):
        schedule.due_entries(s, datetime(2026, 10, 14, 13, 0))            # a naive clock is refused


def test_bad_time_rejected():
    with pytest.raises(ValueError):
        ScheduleEntry(name="x", kind="backtest", time_utc="25:00")
    with pytest.raises(ValueError):
        ScheduleEntry(name="x", kind="backtest", weekdays=[7])


def test_failure_is_recorded_and_does_not_block_the_next_day(factory, monkeypatch):
    def boom(s, params, ctx):
        raise RuntimeError("provider down")

    monkeypatch.setitem(handlers.HANDLERS, "factor", boom)
    s = cfg(entries=[ScheduleEntry(name="tst-a", kind="factor", time_utc="13:00")])
    schedule.tick(factory, s, lambda: at(13))
    with factory() as ses:
        j = ses.scalars(select(Job).where(Job.kind == "factor")).one()
        job_id = j.id
    assert run_job(job_id, factory) == "failed"
    with factory() as ses:
        j = ses.get(Job, job_id)
        assert j.status == "failed" and "provider down" in j.error and j.origin == "schedule"
    # a failed run is not re-enqueued the same day, and tomorrow runs normally
    assert schedule.tick(factory, s, lambda: at(15)) == []
    assert schedule.tick(factory, s, lambda: at(13, days=1)) == ["tst-a:2026-10-15"]


def test_one_entry_failing_does_not_stop_the_others(factory, monkeypatch):
    real = schedule.enqueue_once

    def flaky(session, key, kind, *a, **k):
        if key.startswith("tst-bad"):
            raise RuntimeError("db hiccup")
        return real(session, key, kind, *a, **k)

    monkeypatch.setattr(schedule, "enqueue_once", flaky)
    s = cfg(entries=[ScheduleEntry(name="tst-bad", kind="paper_advance", time_utc="13:00"),
                     ScheduleEntry(name="tst-a", kind="paper_advance", time_utc="13:00")])
    assert schedule.tick(factory, s, lambda: at(14)) == ["tst-a:2026-10-14"]


def test_schedule_endpoint(factory):
    s = cfg()
    schedule.tick(factory, s, lambda: at(14))
    with factory() as ses:
        st = schedule.schedule_status(ses, s, lambda: at(14, 30))
    t = st["tasks"][0]
    assert t["last_run"]["status"] == "queued" and t["last_run"]["schedule_key"] == "tst-a:2026-10-14"
    assert t["next_run"] == at(13, days=1)                                # done today: tomorrow 13:00Z
    with factory() as ses:
        before = schedule.schedule_status(ses, cfg(entries=[ScheduleEntry(name="tst-z", kind="paper_advance",
                                                                          time_utc="22:00")]), lambda: at(10))
    assert before["tasks"][0]["next_run"] == at(22) and before["tasks"][0]["last_run"] is None
    app = api_main.create_app() if hasattr(api_main, "create_app") else api_main.app

    def override():
        with factory() as ses:
            yield ses

    app.dependency_overrides[get_session] = override
    try:
        with TestClient(app) as c:
            r = c.get("/jobs/schedule")
            assert r.status_code == 200
            body = r.json()
            assert {"enabled", "now", "tasks"} <= body.keys()
            assert {t["name"] for t in body["tasks"]} >= {"twse_archive", "curves_sync"}
    finally:
        app.dependency_overrides.pop(get_session, None)
