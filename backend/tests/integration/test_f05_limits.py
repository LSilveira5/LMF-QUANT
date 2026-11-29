"""F0.5 operational limits: upload 413, queue cap, job timeout, cancellation consistency, workers, DB timeouts,
synchronous research limits."""
from __future__ import annotations

import asyncio
import io
import multiprocessing
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import UploadFile
from sqlalchemy import create_engine, delete, func, select, text
from sqlalchemy.exc import DBAPIError, OperationalError

from lmf_quant.api.limits import CHUNK, BodySizeLimitMiddleware, read_upload
from lmf_quant.config import get_settings
from lmf_quant.core.errors import JobCancelled, PayloadTooLargeError, QueueFullError
from lmf_quant.database import session as dbsession
from lmf_quant.database.models import DatasetSnapshot, Experiment, Job, ResearchRun
from lmf_quant.jobs import queue as jq
from lmf_quant.jobs import worker
from lmf_quant.jobs.queue import JobContext, claim, enqueue, enqueue_once
from lmf_quant.jobs.worker import run_job
from lmf_quant.research import parallel
from tests.integration.test_jobs import GRID, base_cfg, client, factory  # noqa: F401  (fixtures)

pytestmark = pytest.mark.integration


def settings_with(**kw):
    return get_settings().model_copy(update=kw)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture(autouse=True)
def _clean(factory, monkeypatch):
    monkeypatch.delenv(dbsession.ROLE_ENV, raising=False)
    yield
    with factory() as s:
        s.execute(delete(Experiment))
        s.execute(delete(DatasetSnapshot))
        s.execute(delete(Job))
        s.execute(delete(ResearchRun))
        s.commit()


# ----------------------------------------------------------------------------- uploads: 413


class CountingFile(io.BytesIO):
    reads = 0

    def read(self, n=-1):
        data = super().read(n)
        type(self).reads += len(data)
        return data


def test_read_upload_stops_at_the_limit_without_reading_everything():
    CountingFile.reads = 0
    big = CountingFile(b"x" * (10 * CHUNK))
    with pytest.raises(PayloadTooLargeError):
        read_upload(UploadFile(big, filename="a.csv"), CHUNK + 10)
    assert CountingFile.reads <= 2 * CHUNK          # refused after ~1 chunk over the limit, not after 10 MB
    assert read_upload(UploadFile(io.BytesIO(b"abc"), filename="a.csv"), 3) == b"abc"
    assert read_upload(UploadFile(io.BytesIO(b"x" * 50), filename="a.csv"), 0) == b"x" * 50    # 0 = no limit


def _asgi(app, method, headers, chunks):
    sent = []

    async def go():
        queue = list(chunks)

        async def receive():
            if not queue:
                return {"type": "http.disconnect"}
            body = queue.pop(0)
            return {"type": "http.request", "body": body, "more_body": bool(queue)}

        async def send(m):
            sent.append(m)

        await app({"type": "http", "method": method, "headers": headers}, receive, send)

    asyncio.run(go())
    return sent


def _echo_app(log):
    async def app(scope, receive, send):
        while True:
            m = await receive()
            if m["type"] != "http.request":
                log.append(m["type"])
                break
            log.append(len(m["body"]))
            if not m.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})
    return app


MP = [(b"content-type", b"multipart/form-data; boundary=x")]


def test_middleware_refuses_declared_oversize_before_reading_anything():
    log = []
    mw = BodySizeLimitMiddleware(_echo_app(log), limits=lambda: (100, 10))
    sent = _asgi(mw, "POST", MP + [(b"content-length", b"101")], [b"x" * 101])
    assert sent[0]["status"] == 413 and log == []                 # the application never ran
    sent = _asgi(mw, "POST", [(b"content-length", b"11")], [b"x" * 11])            # non-multipart: its own limit
    assert sent[0]["status"] == 413
    sent = _asgi(mw, "POST", MP + [(b"content-length", b"100")], [b"x" * 100])
    assert sent[0]["status"] == 200


def test_middleware_stops_a_chunked_body_without_content_length():
    log = []
    mw = BodySizeLimitMiddleware(_echo_app(log), limits=lambda: (100, 10))
    sent = _asgi(mw, "POST", MP, [b"x" * 60, b"x" * 60, b"x" * 60])
    assert [m["status"] for m in sent if m["type"] == "http.response.start"] == [413]     # only the 413 went out
    assert log[0] == 60 and "http.disconnect" in log             # the app saw the first chunk, then a disconnect
    assert _asgi(mw, "GET", [], [b"x" * 500])[0]["status"] == 200               # GET is not limited


def test_upload_endpoints_answer_413_json(client, monkeypatch):
    small = settings_with(upload_max_bytes=1000, upload_max_archive_bytes=5000)
    for mod in ("lmf_quant.api.routers.data", "lmf_quant.api.routers.universes", "lmf_quant.api.routers.fundamentals",
                "lmf_quant.api.main"):
        monkeypatch.setattr(f"{mod}.get_settings", lambda: small)
    csv = b"Date,Close\n" + b"2024-01-02,1\n" * 200                                  # ~2.4 kB: over 1000, under 5000
    form = {"symbol": "ZZZ", "currency": "BRL"}
    r = client.post("/data/import", data=form, files={"file": ("a.csv", csv)})
    assert r.status_code == 413 and r.json()["error"] == "PayloadTooLargeError" and "limit" in r.json()["detail"]
    r = client.post("/universes/attributes", files={"file": ("a.csv", csv)})
    assert r.status_code == 413
    r = client.post("/universes/memberships/X", files={"file": ("a.csv", csv)})
    assert r.status_code == 413
    # the archive limit (CVM zips) is its own, larger one: the same bytes pass the endpoint-level check there...
    r = client.post("/fundamentals/cvm/import", data={"dataset": "register"}, files={"file": ("a.csv", csv)})
    assert r.status_code != 413
    # ...and the global multipart cap refuses above it before any endpoint runs
    r = client.post("/fundamentals/cvm/import", data={"dataset": "register"}, files={"file": ("a.csv", b"x" * 6000)})
    assert r.status_code == 413


def test_json_body_over_the_request_limit_is_413(client, monkeypatch):
    monkeypatch.setattr("lmf_quant.api.main.get_settings", lambda: settings_with(request_max_bytes=200))
    r = client.post("/jobs", json={"kind": "backtest", "params": {"x": "y" * 500}})
    assert r.status_code == 413


def test_frontend_nginx_limit_matches_the_api():
    path = Path(__file__).resolve().parents[3] / "frontend" / "nginx.conf"
    if not path.exists():        # the test image mounts only backend/: the check runs from a full checkout
        pytest.skip("frontend/nginx.conf not mounted")
    conf = path.read_text(encoding="utf-8")
    line = next(ln for ln in conf.splitlines() if ln.strip().startswith("client_max_body_size"))
    mb = int(line.split()[1].rstrip(";").rstrip("m"))
    assert mb * 1024 * 1024 >= get_settings().upload_max_archive_bytes      # nginx never refuses what the API accepts


# ----------------------------------------------------------------------------- queue cap


def test_queue_full_is_refused_with_429_and_a_clear_message(client, factory, monkeypatch):
    monkeypatch.setattr(jq, "get_settings", lambda: settings_with(job_queue_max_pending=2))
    body = {"kind": "tesouro_sync", "params": {}}
    ids = [client.post("/jobs", json=body).json()["id"] for _ in range(2)]
    r = client.post("/jobs", json=body)
    assert r.status_code == 429 and r.headers["retry-after"] and "queue is full" in r.json()["detail"]
    with factory() as s:
        assert s.scalar(select(func.count()).select_from(Job)) == 2                    # nothing half-created
    # cancelling a queued job frees a slot
    assert client.post(f"/jobs/{ids[0]}/cancel").json()["status"] == "cancelled"
    assert client.post("/jobs", json=body).status_code == 202


def test_experiments_obey_the_cap_and_leave_no_orphan_draft(client, factory, monkeypatch):
    monkeypatch.setattr(jq, "get_settings", lambda: settings_with(job_queue_max_pending=1))
    spec = {"config": base_cfg().model_dump(mode="json"), "study": {"type": "backtest"}}
    assert client.post("/experiments", json={"spec": spec, "name": "a"}).status_code == 201
    r = client.post("/experiments", json={"spec": spec, "name": "b"})
    assert r.status_code == 429
    with factory() as s:
        assert s.scalar(select(func.count()).select_from(Experiment)) == 1             # the refused one was rolled back
    # a draft (run=false) does not queue anything: still allowed
    assert client.post("/experiments", json={"spec": spec, "name": "c", "run": False}).status_code == 201


def test_scheduled_jobs_are_never_refused_by_the_cap(factory):
    with factory() as s:
        enqueue(s, "tesouro_sync", {}, max_pending=1)
        s.commit()
        with pytest.raises(QueueFullError):
            enqueue(s, "tesouro_sync", {}, max_pending=1)
        s.rollback()
        assert enqueue_once(s, "agenda:2026-11-04", "curves_sync", {}) is not None      # exempt, atomic, not lost
        s.commit()


def test_cap_zero_disables_it(factory):
    with factory() as s:
        for _ in range(3):
            enqueue(s, "tesouro_sync", {}, max_pending=0)
        s.commit()


# ----------------------------------------------------------------------------- job timeout


def _install_fake_clock(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(worker, "JobContext", lambda jid, fac: JobContext(jid, fac, clock=clock))
    return clock


def test_job_timeout_resolution_per_kind():
    s = settings_with(job_timeout_seconds=100, job_timeout_overrides={"curves_sync": 7})
    assert jq.job_timeout_seconds("curves_sync", s) == 7
    assert jq.job_timeout_seconds("experiment", s) == 100
    d = get_settings()
    assert jq.job_timeout_seconds("experiment", d) >= 3600 and 600 <= jq.job_timeout_seconds("curves_sync", d) <= 3600


def test_overdue_job_is_failed_with_a_clear_message_and_nothing_is_kept(factory, monkeypatch):
    clock = _install_fake_clock(monkeypatch)
    monkeypatch.setattr(worker, "job_timeout_seconds", lambda kind: 600)
    monkeypatch.setattr(worker, "reap_children", lambda: 0)
    with factory() as s:
        job = enqueue(s, "experiment", {})
        exp = Experiment(name="e", spec=base_cfg().model_dump(mode="json"), spec_hash="h", study="backtest",
                         status="draft", data_mode="live", engine_version="x", app_version="x", job_id=job.id)
        s.add(exp)
        s.commit()
        assert claim(s, "w") == job.id
        exp_id = exp.id

    def handler(s, params, ctx):
        e = s.get(Experiment, exp_id)
        e.status = "running"
        s.commit()
        enqueue(s, "tesouro_sync", {}, name="uncommitted-partial", max_pending=0)   # work not committed by the handler
        s.flush()
        assert not ctx.cancelled()                  # inside the limit
        clock.t = 601.0                             # the limit passes
        assert ctx.cancelled() and ctx.timed_out
        with factory() as s2:                       # what services.experiments.run does on JobCancelled
            e2 = s2.get(Experiment, exp_id)
            e2.status, e2.error = "cancelled", "Cancelled by the user."
            s2.commit()
        raise JobCancelled("Cancelled by the user.")

    monkeypatch.setitem(worker.HANDLERS, "experiment", handler)
    assert run_job(job.id, factory) == "failed"
    with factory() as s:
        j = s.get(Job, job.id)
        assert j.status == "failed" and "time limit of 600 s" in j.error and j.finished_at is not None
        assert j.error == j.message
        e = s.get(Experiment, exp_id)
        assert e.status == "failed" and "time limit" in e.error          # not "cancelled by the user"
        assert s.scalar(select(func.count()).select_from(Job).where(Job.name == "uncommitted-partial")) == 0


def test_a_user_cancel_is_still_cancelled_not_a_timeout(factory, monkeypatch):
    clock = _install_fake_clock(monkeypatch)
    monkeypatch.setattr(worker, "job_timeout_seconds", lambda kind: 600)
    with factory() as s:
        job = enqueue(s, "tesouro_sync", {})
        s.commit()
        claim(s, "w")
        s.execute(text("UPDATE jobs SET cancel_requested = true WHERE id = :i"), {"i": job.id})
        s.commit()
    clock.t = 10.0

    def handler(s, params, ctx):
        while not ctx.cancelled():
            pass
        raise JobCancelled("x")

    monkeypatch.setitem(worker.HANDLERS, "tesouro_sync", handler)
    assert run_job(job.id, factory) == "cancelled"


def test_a_job_inside_its_limit_succeeds(factory, monkeypatch):
    _install_fake_clock(monkeypatch)
    monkeypatch.setattr(worker, "job_timeout_seconds", lambda kind: 600)
    with factory() as s:
        job = enqueue(s, "tesouro_sync", {})
        s.commit()
        claim(s, "w")
    monkeypatch.setitem(worker.HANDLERS, "tesouro_sync", lambda s, p, ctx: {"ok": not ctx.cancelled()})
    assert run_job(job.id, factory) == "succeeded"


def test_watchdog_stops_a_stuck_job_after_the_grace_period(factory, monkeypatch):
    """A handler that never polls ctx.cancelled() (hung download): the heartbeat keeps it alive, so the watchdog fails
    it, reaps the children and exits the worker process."""
    clock = FakeClock()
    exits, reaped = [], []
    monkeypatch.setattr(worker, "_hard_exit", exits.append)
    monkeypatch.setattr(worker, "reap_children", lambda: reaped.append(1) or 0)
    with factory() as s:
        job = enqueue(s, "tesouro_sync", {})
        s.commit()
        claim(s, "w")
    ctx = JobContext(job.id, factory, clock=clock)
    stop = threading.Event()
    t = threading.Thread(target=worker.watchdog, args=(ctx, stop, 600, 120, 0.01))
    t.start()
    clock.t = 700.0                                    # past the limit, inside the grace: nothing happens yet
    t.join(0.2)
    assert t.is_alive() and not exits
    clock.t = 721.0
    t.join(5)
    assert not t.is_alive() and exits == [worker.HARD_EXIT_CODE] and reaped and stop.is_set()
    with factory() as s:
        j = s.get(Job, job.id)
        assert j.status == "failed" and "time limit of 600 s" in j.error


def test_a_finished_job_is_not_touched_by_the_timeout(factory):
    with factory() as s:
        job = enqueue(s, "tesouro_sync", {})
        s.commit()
        claim(s, "w")
    ctx = JobContext(job.id, factory)
    ctx.finish("succeeded", result={})
    assert ctx.finish_timed_out("late") is False       # only a still-running job is touched
    with factory() as s:
        assert s.get(Job, job.id).status == "succeeded"


# ----------------------------------------------------------------------------- cancellation leaves no partial state


def test_cancelled_study_leaves_no_snapshot_no_run_no_cells(factory, tmp_path, monkeypatch):
    from lmf_quant.research.experiment import ResearchSpec
    from lmf_quant.services import experiments as svc

    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    monkeypatch.setattr("lmf_quant.research.parallel.default_workers", lambda: 1)
    spec = ResearchSpec.model_validate({"config": base_cfg().model_dump(mode="json"),
                                        "study": {"type": "sensitivity", "grid": GRID}})
    with factory() as s:
        exp = svc.submit(s, svc.create(s, spec, "to cancel"))
        s.commit()
        exp_id, job_id = exp.id, exp.job_id
        assert claim(s, "w") == job_id
    calls = {"n": 0}
    real = JobContext.cancelled

    def cancel_after_three_cells(self):
        calls["n"] += 1
        return True if calls["n"] > 3 else real(self)

    monkeypatch.setattr(JobContext, "cancelled", cancel_after_three_cells)
    assert run_job(job_id, factory) == "cancelled"
    assert calls["n"] > 3
    with factory() as s:
        e = s.get(Experiment, exp_id)
        assert e.status == "cancelled" and e.dataset_snapshot_id is None and e.results is None
        assert s.get(Job, job_id).status == "cancelled"
        assert s.scalar(select(func.count()).select_from(ResearchRun)) == 0
        assert s.scalar(select(func.count()).select_from(DatasetSnapshot)) == 0
    assert list(tmp_path.iterdir()) == []                          # no snapshot directory, no .tmp-* leftover


# ----------------------------------------------------------------------------- concurrency


def test_default_workers_formula_and_cap(monkeypatch):
    def workers(cpus, **kw):
        base = dict(research_workers=0, worker_instances=1, research_max_workers=8)
        monkeypatch.setattr("lmf_quant.config.get_settings", lambda: settings_with(**{**base, **kw}))
        return parallel.default_workers(cpus)

    assert workers(24) == 8                                        # capped
    assert workers(24, research_max_workers=0) == 23               # no cap: cpus - 1 (the previous behaviour)
    assert workers(4) == 3 and workers(2) == 1 and workers(1) == 1
    assert workers(24, worker_instances=4, research_max_workers=0) == 5
    assert workers(24, research_workers=3) == 3                    # explicit
    assert workers(24, research_workers=50) == 8                   # explicit but capped
    for cpus in (2, 4, 8, 16, 24, 64):                             # never oversubscribed when not explicit
        for inst in (1, 2, 3, 5):
            assert inst * workers(cpus, worker_instances=inst, research_max_workers=0) <= max(cpus - 1, inst)


def test_pool_children_get_one_blas_thread_and_parent_env_is_restored(monkeypatch):
    from concurrent.futures import ProcessPoolExecutor

    for k in parallel.BLAS_THREAD_VARS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MKL_NUM_THREADS", "3")                     # an operator's choice is kept
    with parallel.single_threaded_children():
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            seen = pool.submit(_env, list(parallel.BLAS_THREAD_VARS)).result(60)
    assert seen == ["1", "1", "3"]
    assert "OMP_NUM_THREADS" not in os.environ and os.environ["MKL_NUM_THREADS"] == "3"


def _env(names):
    import os as _os
    return [_os.environ.get(n) for n in names]


# ----------------------------------------------------------------------------- database timeouts


def _engine_with(db_engine, **kw):
    opts = dbsession.connect_options("api", settings_with(**{f"db_api_{k}": v for k, v in kw.items()}))
    return create_engine(db_engine.url, connect_args={"options": opts})


def test_connect_options_per_role():
    s = settings_with(db_api_statement_timeout_ms=5, db_api_lock_timeout_ms=6, db_api_idle_in_transaction_timeout_ms=7,
                      db_worker_statement_timeout_ms=50, db_worker_lock_timeout_ms=60,
                      db_worker_idle_in_transaction_timeout_ms=0)
    assert dbsession.connect_options("api", s) == ("-c statement_timeout=5 -c lock_timeout=6 "
                                                   "-c idle_in_transaction_session_timeout=7")
    assert "statement_timeout=50 " in dbsession.connect_options("worker", s) and \
        dbsession.connect_options("worker", s).endswith("idle_in_transaction_session_timeout=0")
    assert dbsession.connect_options(None, s) is None              # CLI scripts / ingestions: unchanged behaviour
    with pytest.raises(ValueError):
        dbsession.set_role("nope")


def test_statement_timeout_cancels_a_slow_query(db_engine):
    eng = _engine_with(db_engine, statement_timeout_ms=300)
    try:
        with eng.connect() as c:
            assert c.scalar(text("SHOW statement_timeout")) == "300ms"
            with pytest.raises(OperationalError, match="statement timeout"):
                c.execute(text("SELECT pg_sleep(3)"))
            c.rollback()
            assert c.scalar(text("SELECT 1")) == 1                  # the connection is still usable
    finally:
        eng.dispose()


def test_lock_timeout_gives_up_waiting(db_engine):
    with db_engine.begin() as c:
        c.execute(text("CREATE TABLE IF NOT EXISTS f05_lock_t (id int)"))
    eng = _engine_with(db_engine, lock_timeout_ms=300)
    try:
        with db_engine.connect() as holder:
            holder.execute(text("LOCK TABLE f05_lock_t IN ACCESS EXCLUSIVE MODE"))
            with eng.connect() as c, pytest.raises(OperationalError, match="lock timeout"):
                c.execute(text("SELECT * FROM f05_lock_t"))
            holder.rollback()
    finally:
        eng.dispose()
        with db_engine.begin() as c:
            c.execute(text("DROP TABLE IF EXISTS f05_lock_t"))


def test_idle_in_transaction_timeout_drops_a_forgotten_transaction(db_engine):
    import time

    eng = _engine_with(db_engine, idle_in_transaction_timeout_ms=300)
    try:
        with eng.connect() as c:
            c.execute(text("SELECT 1"))                              # opens the transaction and leaves it idle
            time.sleep(1.0)
            with pytest.raises(DBAPIError, match="idle-in-transaction"):
                c.execute(text("SELECT 1"))
    finally:
        eng.dispose()


def test_role_from_the_environment_reaches_the_engine(db_engine, monkeypatch):
    monkeypatch.setattr(dbsession, "get_settings", lambda: settings_with(db_worker_statement_timeout_ms=1_800_000))
    dbsession._engine.cache_clear()
    url = db_engine.url.render_as_string(hide_password=False)
    dbsession.set_role("worker")
    try:
        eng = dbsession.get_engine(url)
        with eng.connect() as c:
            assert c.scalar(text("SHOW statement_timeout")) == "30min"
        dbsession.set_role(None)
        with dbsession.get_engine(url).connect() as c:
            assert c.scalar(text("SHOW statement_timeout")) == "0"
    finally:
        dbsession.set_role(None)
        dbsession._engine.cache_clear()
        dbsession._factory.cache_clear()


# ----------------------------------------------------------------------------- synchronous /research limits


def test_sync_sensitivity_refuses_a_grid_over_the_cell_limit(client, factory, monkeypatch):
    from lmf_quant.api.routers import research

    monkeypatch.setattr(research, "get_settings", lambda: settings_with(research_sync_max_cells=4))
    body = {"config": base_cfg().model_dump(mode="json"), "grid": GRID}
    r = client.post("/research/sensitivity", json=body)
    assert r.status_code == 422 and "POST /jobs" in r.json()["detail"] and "9 combinations" in r.json()["detail"]
    r = client.post("/research/walk-forward", json={**body, "train_months": 24, "test_months": 12})
    assert r.status_code == 422
    with factory() as s:
        assert s.scalar(select(func.count()).select_from(ResearchRun)) == 0


def test_sync_sensitivity_inside_the_limits_still_works(client):
    body = {"config": base_cfg().model_dump(mode="json"), "grid": {"fast_period": [5, 10]}}
    r = client.post("/research/sensitivity", json=body)
    assert r.status_code == 201 and r.json()["kind"] == "sensitivity"


def test_sync_study_past_its_time_limit_is_504_and_saves_nothing(client, factory, monkeypatch):
    from lmf_quant.api.routers import research

    monkeypatch.setattr(research, "get_settings", lambda: settings_with(research_sync_max_seconds=5))
    ticks = iter([0.0])
    monkeypatch.setattr(research, "time", SimpleNamespace(monotonic=lambda: next(ticks, 1e9)))
    body = {"config": base_cfg().model_dump(mode="json"), "grid": GRID}
    r = client.post("/research/sensitivity", json=body)
    assert r.status_code == 504 and r.json()["error"] == "OperationTimeoutError" and "POST /jobs" in r.json()["detail"]
    with factory() as s:
        assert s.scalar(select(func.count()).select_from(ResearchRun)) == 0


# ----------------------------------------------------------------------------- audit fixes (M4, L7, L8, L9, L12)


def test_sync_cell_limit_default_keeps_the_frozen_400_cell_contract():
    assert get_settings().research_sync_max_cells == 400           # = research.sensitivity.MAX_CELLS


def test_413_message_names_the_variable_that_applies(client, monkeypatch):
    monkeypatch.setattr("lmf_quant.api.main.get_settings",
                        lambda: settings_with(request_max_bytes=200, upload_max_archive_bytes=5000))
    r = client.post("/jobs", json={"kind": "backtest", "params": {"x": "y" * 500}})
    assert r.status_code == 413 and "LMF_REQUEST_MAX_BYTES" in r.json()["detail"]
    r = client.post("/fundamentals/cvm/import", data={"dataset": "register"}, files={"file": ("a.csv", b"x" * 6000)})
    assert r.status_code == 413 and "LMF_UPLOAD_MAX_ARCHIVE_BYTES" in r.json()["detail"]
    with pytest.raises(PayloadTooLargeError, match="LMF_UPLOAD_MAX_BYTES"):
        read_upload(UploadFile(io.BytesIO(b"xxxx"), filename="a.csv"), 2)


def test_lifespan_does_not_leak_the_database_role(monkeypatch, factory):
    from lmf_quant.api import main as api_main

    monkeypatch.setattr(api_main, "_session_factory", lambda *a: factory)
    monkeypatch.setattr(api_main, "seed_reference_data", lambda s: None)
    seen = {}

    async def go():
        async with api_main.lifespan(api_main.create_app()):
            seen["inside"] = os.environ.get(dbsession.ROLE_ENV)

    asyncio.run(go())
    assert seen["inside"] == "api" and dbsession.ROLE_ENV not in os.environ


def test_inline_jobs_have_no_process_killing_watchdog(factory, monkeypatch):
    started = []
    monkeypatch.setattr(worker, "watchdog", lambda *a, **k: started.append(1))
    monkeypatch.setattr(worker, "job_timeout_seconds", lambda kind: 600)
    monkeypatch.setitem(worker.HANDLERS, "tesouro_sync", lambda s, p, ctx: {})
    for inline, expected in ((True, 0), (False, 1)):
        monkeypatch.setattr(worker, "get_settings", lambda inline=inline: settings_with(inline_jobs=inline))
        with factory() as s:
            job = enqueue(s, "tesouro_sync", {}, max_pending=0)
            s.commit()
            claim(s, "w")
        started.clear()
        assert run_job(job.id, factory) == "succeeded"
        import time
        time.sleep(0.2)
        assert len(started) == expected


def test_database_lock_timeout_is_a_clear_503(client, monkeypatch):
    import psycopg
    from sqlalchemy.exc import OperationalError

    def boom(*a, **k):
        raise OperationalError("SELECT 1", {}, psycopg.errors.LockNotAvailable("canceling statement due to lock timeout"))

    monkeypatch.setattr("lmf_quant.api.routers.jobs.validate", boom)
    r = client.post("/jobs", json={"kind": "tesouro_sync", "params": {}})
    assert r.status_code == 503 and r.json()["error"] == "DatabaseTimeout" and r.headers["retry-after"]
    assert "SELECT" not in r.text                                  # no SQL in the body

    def other(*a, **k):
        raise OperationalError("SELECT 1", {}, psycopg.errors.UndefinedTable("x"))

    monkeypatch.setattr("lmf_quant.api.routers.jobs.validate", other)
    r = client.post("/jobs", json={"kind": "tesouro_sync", "params": {}})
    assert r.status_code == 500 and r.json()["error"] == "InternalServerError"
