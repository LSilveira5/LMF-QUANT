"""B3.7 hardening of the job queue/worker: JSON-safe results, stale experiments, unknown kinds, sanitised errors,
destructive-downgrade guard."""
from __future__ import annotations

import importlib.util
import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from sqlalchemy import delete, text
from sqlalchemy.orm import sessionmaker

from lmf_quant.config.settings import ScheduleEntry
from lmf_quant.database.models import Experiment, Job
from lmf_quant.jobs import handlers
from lmf_quant.jobs.kinds import JOB_KINDS
from lmf_quant.jobs.queue import enqueue, fail_stale, sanitize_error, sanitize_result
from lmf_quant.jobs.worker import run_job


@pytest.fixture
def factory(db_engine):
    f = sessionmaker(bind=db_engine, expire_on_commit=False)
    yield f
    with f() as s:
        s.execute(delete(Experiment))
        s.execute(delete(Job))
        s.commit()


def _new_job(factory, kind, params=None) -> Job:
    with factory() as s:
        job = enqueue(s, kind, params or {})
        job.status = "running"
        s.commit()
        return job


def test_job_kinds_match_handlers():
    assert set(handlers.HANDLERS) == set(JOB_KINDS)


def test_schedule_entry_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unknown job kind"):
        ScheduleEntry(name="x", kind="no_such_kind")
    assert ScheduleEntry(name="x", kind="curves_sync").kind == "curves_sync"


def test_sanitize_result_makes_dates_decimals_nan_storable():
    out = sanitize_result({"d": date(2026, 10, 16), "x": Decimal("1.5"), "n": float("nan"), "l": [date(2026, 1, 1)],
                           "t": (1, 2)})
    json.dumps(out)
    assert out == {"d": "2026-10-16", "x": "1.5", "n": None, "l": ["2026-01-01"], "t": [1, 2]}
    assert sanitize_result({"o": object()})["o"].startswith("<object")


def test_curves_sync_result_is_json_serialisable_and_stored(factory, monkeypatch):
    from lmf_quant.fixed_income import curves as cv, marking

    monkeypatch.setattr(cv, "refresh_tesouro_quotes", lambda s: {"status": "ok", "latest_quote_date": date(2026, 10, 16)})
    monkeypatch.setattr(cv, "build_br_curves", lambda s: [cv.BuildSummary("DI", 3, 30)])
    monkeypatch.setattr(cv, "sync_us_treasury", lambda s, a, b: cv.BuildSummary("UST", 2, 20))
    monkeypatch.setattr(marking, "remark_all", lambda s: [])
    job = _new_job(factory, "curves_sync")
    assert run_job(job.id, factory) == "succeeded"
    with factory() as s:
        j = s.get(Job, job.id)
        assert j.status == "succeeded" and j.result["tesouro"]["latest_quote_date"] == "2026-10-16"
        assert j.result["curves"][0]["curve"] == "DI"


def test_unserialisable_result_does_not_fail_a_committed_job(factory, monkeypatch):
    monkeypatch.setitem(handlers.HANDLERS, "backtest", lambda s, p, c: {"bad": {1, object()}})
    job = _new_job(factory, "backtest")
    assert run_job(job.id, factory) == "succeeded"
    with factory() as s:
        assert s.get(Job, job.id).status == "succeeded"


def test_finish_failure_after_commit_still_records_succeeded(factory, monkeypatch):
    from lmf_quant.jobs import queue

    calls = []
    real = queue.JobContext.finish

    def flaky(self, status, result=None, error=None, message=None):
        calls.append(status)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return real(self, status, result=result, error=error, message=message)

    monkeypatch.setattr(queue.JobContext, "finish", flaky)
    monkeypatch.setitem(handlers.HANDLERS, "backtest", lambda s, p, c: {"ok": 1})
    job = _new_job(factory, "backtest")
    assert run_job(job.id, factory) == "succeeded"
    with factory() as s:
        j = s.get(Job, job.id)
        assert j.status == "succeeded" and j.error is None and "result could not be stored" in j.message


def test_unknown_kind_fails_the_job_not_the_worker(factory):
    job = _new_job(factory, "ghost_kind")
    assert run_job(job.id, factory) == "failed"
    with factory() as s:
        j = s.get(Job, job.id)
        assert j.status == "failed" and "ghost_kind" in j.error


def test_job_error_has_no_sql_or_parameters(factory, monkeypatch):
    def boom(s, p, c):
        s.execute(text("SELECT * FROM secret_table_xyz WHERE token = :t"), {"t": "SECRET-PARAM"})

    monkeypatch.setitem(handlers.HANDLERS, "backtest", boom)
    job = _new_job(factory, "backtest")
    assert run_job(job.id, factory) == "failed"
    with factory() as s:
        err = s.get(Job, job.id).error
    assert "SECRET-PARAM" not in err and "SELECT" not in err and "secret_table_xyz" not in err and len(err) < 300
    assert err.startswith("ProgrammingError")


def test_sanitize_error_truncates_and_cuts_sql():
    assert sanitize_error(ValueError("bad value\nsecond line")) == "ValueError: bad value"
    assert len(sanitize_error(ValueError("x" * 5000))) <= 300 + len("ValueError: ")
    assert "UPDATE" not in sanitize_error(RuntimeError("failed UPDATE jobs SET x=1"))


def test_fail_stale_marks_the_linked_experiment_failed(factory):
    with factory() as s:
        job = enqueue(s, "experiment", {})
        job.status, job.heartbeat_at = "running", datetime.now(UTC) - timedelta(hours=1)
        s.flush()
        exp = Experiment(spec={}, spec_hash="0" * 64, study="backtest", status="running", job_id=job.id,
                         engine_version="t", app_version="t")
        other = Experiment(spec={}, spec_hash="1" * 64, study="backtest", status="running", engine_version="t",
                           app_version="t")
        done = Experiment(spec={}, spec_hash="2" * 64, study="backtest", status="succeeded", job_id=job.id,
                          engine_version="t", app_version="t")
        s.add_all([exp, other, done])
        s.commit()
        assert fail_stale(s, 180) >= 1
        s.refresh(exp), s.refresh(other), s.refresh(done)
        assert exp.status == "failed" and exp.finished_at is not None and "heartbeat" in exp.error
        assert other.status == "running" and done.status == "succeeded"


def test_destructive_downgrade_guard(factory, db_engine, monkeypatch):
    path = next(Path(__file__).resolve().parents[2].glob("alembic/versions/e5a8c3f1b726_*.py"))
    spec = importlib.util.spec_from_file_location("mig_e5a8", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _new_job(factory, "backtest")
    with db_engine.connect() as conn, Operations.context(MigrationContext.configure(conn)):
        monkeypatch.delenv("LMF_ALLOW_DESTRUCTIVE_DOWNGRADE", raising=False)
        with pytest.raises(RuntimeError, match="Refusing to downgrade"):
            mod._refuse_if_data("jobs")
        mod._refuse_if_data("experiments")                       # empty table: allowed
        monkeypatch.setenv("LMF_ALLOW_DESTRUCTIVE_DOWNGRADE", "1")
        mod._refuse_if_data("jobs")                               # explicit override
