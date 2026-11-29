"""B4.1.0b: a backtest submitted as a job (``POST /jobs {kind: backtest}``) is the SAME run as ``POST /backtests``.

Covers: equivalence (hashes, time series bits, orders / trades / positions position by position, metrics, warnings,
accounting identities), submit-time errors identical to the sync endpoint, the pinned knowledge instant, idempotent submit,
progress stages, structured failures, data-quality override flow, cancel (queued / during load / after the engine), no partial
backtest on failure or cancel, timeout, queue cap, and a job left running by a dead worker.

Jobs use their OWN sessions, so the world is COMMITTED test data (CSV-provider assets, no downloads), deleted at the end."""

from __future__ import annotations

import threading
import time
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import main as api_main
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import (
    Asset,
    Backtest,
    BacktestOrder,
    BacktestPosition,
    BacktestTimeseries,
    BacktestTrade,
    DataProvider,
    DatasetSnapshot,
    Job,
    StrategyRecord,
)
from lmf_quant.database.session import get_session
from lmf_quant.jobs import backtest_job, worker
from lmf_quant.jobs import queue as jq
from lmf_quant.jobs.queue import JobContext, claim, fail_stale
from lmf_quant.jobs.worker import run_pending

pytestmark = pytest.mark.integration
A, B, BAD = "JBTA", "JBTB", "JBTBAD"
SYMS = (A, B, BAD)
BAD_DAYS = pd.bdate_range("2021-03-01", periods=12, freq="7D", tz="UTC")


@pytest.fixture(scope="module")
def factory(db_engine, shared_seed, request):
    f = sessionmaker(bind=db_engine, expire_on_commit=False)
    with f() as s:
        prov = repo.get_provider(s, "csv")
        created_provider = prov is None
        if created_provider:
            prov = DataProvider(code="csv", name="CSV import")
            s.add(prov)
            s.flush()
        days = pd.bdate_range("2019-01-01", "2024-12-31", tz="UTC")
        for k, sym in enumerate(SYMS):
            a = Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id,
                      provider_symbol=sym)
            s.add(a)
            s.flush()
            rng = np.random.default_rng(50 + k)
            c = 50 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, len(days))))
            bars = pd.DataFrame({"open": c * (1 + rng.normal(0, 0.002, len(days))), "high": c * 1.01, "low": c * 0.99,
                                 "close": c, "adj_close": c, "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0},
                                index=days)
            if sym == BAD:    # a dividend above the whole previous close: implausible_dividend (a GRAVE data error)
                bars.loc[bars.index.isin(BAD_DAYS), "dividends"] = 1000.0
            repo.upsert_bars(s, a.id, "1d", prov.id, bars)
        s.commit()
    release = shared_seed("test_backtest_jobs: JBT csv world", request)      # shared committed world: restored by the isolation hook if a test leaks
    yield f
    release()
    with f() as s:
        s.execute(delete(Job))
        s.execute(delete(Backtest))
        s.execute(delete(DatasetSnapshot))
        s.execute(delete(Asset).where(Asset.symbol.in_(SYMS)))
        s.execute(delete(StrategyRecord))
        if created_provider:
            s.execute(delete(DataProvider).where(DataProvider.code == "csv"))
        s.commit()


@pytest.fixture(autouse=True)
def clean(factory):
    """Each test starts with an empty queue (``run_pending`` takes the oldest queued job; the cap counts queued jobs) and no backtests."""
    with factory() as s:
        s.execute(delete(Job))
        s.execute(delete(Backtest))
        s.commit()
    yield


@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture
def client(factory):
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c


def cfg(symbols=(A, B), **kw) -> dict:
    return BacktestConfig(**{"assets": list(symbols), "strategy": "SMA_CROSSOVER",
                             "parameters": {"fast_period": 10, "slow_period": 50},
                             "start_date": date(2020, 1, 2), "end_date": date(2023, 12, 28),
                             "initial_capital": 100_000, "commission": 0.0005, "slippage": 0.0005,
                             "risk_free": 0.0, "fractional_shares": True, **kw}).model_dump(mode="json")


def submit(client, config, key=None, wrapped=False, **extra):
    headers = {"Idempotency-Key": key} if key else {}
    return client.post("/jobs", json={"kind": "backtest", "params": {"config": config} if wrapped else config, **extra},
                       headers=headers)


def run_one(factory, client, config, **kw):
    r = submit(client, config, **kw)
    assert r.status_code == 202, r.text
    assert run_pending(factory, "w", max_jobs=1) == 1
    return client.get(f"/jobs/{r.json()['id']}").json()


def n_backtests(factory) -> int:
    with factory() as s:
        return s.scalar(select(func.count()).select_from(Backtest))


# --- equivalence ------------------------------------------------------------------------------------------------

def _rows(factory, bt_id):
    out = {}
    with factory() as s:
        for name, model, order in (("ts", BacktestTimeseries, BacktestTimeseries.ts),
                                   ("orders", BacktestOrder, BacktestOrder.exec_ts),
                                   ("trades", BacktestTrade, BacktestTrade.entry_ts),
                                   ("positions", BacktestPosition, BacktestPosition.ts)):
            cols = [c.name for c in model.__table__.columns if c.name not in ("id", "backtest_id")]
            tie = [c for c in model.__table__.primary_key.columns if c.name != "backtest_id"]
            items = s.scalars(select(model).where(model.backtest_id == bt_id).order_by(order, *tie)).all()
            out[name] = [{c: repr(getattr(i, c)) for c in cols} for i in items]
    return out


def _strip(d: dict) -> dict:
    drop = {"id", "created_at", "duration_ms", "name"}
    return {k: v for k, v in d.items() if k not in drop}


def test_job_and_sync_backtest_are_the_same_run(client, factory):
    config = cfg()
    sync = client.post("/backtests", json=config)
    assert sync.status_code == 201, sync.text
    job = run_one(factory, client, config)
    assert job["status"] == "succeeded", job
    assert set(job["result"]) == {"backtest_id", "config_hash", "dataset_hash", "knowledge_as_of"}
    other = client.get(f"/backtests/{job['result']['backtest_id']}")
    assert other.status_code == 200
    a, b = sync.json(), other.json()
    assert a["id"] != b["id"]
    assert b["config_hash"] == a["config_hash"] == job["result"]["config_hash"]
    assert b["dataset_hash"] == a["dataset_hash"] == job["result"]["dataset_hash"]
    assert _strip(a) == _strip(b)                       # config, metrics, warnings, snapshot, provenance, headline...
    assert a["metrics"] and a["metrics"]["strategy"]["full"]
    ra, rb = _rows(factory, a["id"]), _rows(factory, b["id"])
    assert len(ra["ts"]) > 100 and len(ra["orders"]) > 0
    for k in ra:                                        # position by position, float reprs (bit-identical)
        assert ra[k] == rb[k], k
    # accounting identities on the job's backtest
    with factory() as s:
        ts = s.execute(select(BacktestTimeseries.equity, BacktestTimeseries.drawdown)
                       .where(BacktestTimeseries.backtest_id == b["id"]).order_by(BacktestTimeseries.ts)).all()
    eq = np.array([r[0] for r in ts])
    assert np.isfinite(eq).all() and (eq > 0).all()
    np.testing.assert_allclose([r[1] for r in ts], eq / np.maximum.accumulate(eq) - 1, atol=1e-9)
    full = b["metrics"]["strategy"]["full"]
    assert full["total_return"] == pytest.approx(eq[-1] / eq[0] - 1, rel=1e-6, abs=1e-9)
    for path in ("trades", "orders", "timeseries", "performance"):    # the served views agree too
        assert client.get(f"/backtests/{a['id']}/{path}").json() == client.get(f"/backtests/{b['id']}/{path}").json() \
            or path in ("trades", "orders")          # trades / orders carry per-run ids, compared as rows above


def test_wrapped_and_plain_params_are_the_same_job(client, factory):
    j1 = run_one(factory, client, cfg())
    j2 = run_one(factory, client, cfg(), wrapped=True)
    assert j1["status"] == j2["status"] == "succeeded"
    assert j1["result"]["dataset_hash"] == j2["result"]["dataset_hash"]
    assert j1["result"]["config_hash"] == j2["result"]["config_hash"]


def test_stages_progress_and_success_shape(client, factory, monkeypatch):
    seen = []
    orig = JobContext.progress
    monkeypatch.setattr(JobContext, "progress", lambda self, f, m=None, force=False: (seen.append((f, m)),
                                                                                    orig(self, f, m, force))[1])
    j = run_one(factory, client, cfg())
    assert j["status"] == "succeeded" and j["progress"] == 1.0 and j["message"] == "Completed."
    msgs = [m for _, m in seen]
    assert msgs[0] == "validating"
    assert f"loading data: {A} (1 of 2)" in msgs and f"loading data: {B} (2 of 2)" in msgs
    assert msgs[-1] == "running the engine"
    fr = [f for f, _ in seen]
    assert fr == sorted(fr) and 0 < fr[0] < fr[-1] < 1
    assert j["started_at"] and j["finished_at"] and j["worker"] == "w" and j["error"] is None
    assert j["error_detail"] is None


# --- submit-time errors identical to the sync endpoint ---------------------------------------------------------

def test_invalid_config_422_is_the_sync_body(client):
    bad = {**cfg(), "commission": -1, "start_date": "not-a-date"}
    s = client.post("/backtests", json=bad)
    j = submit(client, bad)
    k = submit(client, bad, wrapped=True)
    assert s.status_code == j.status_code == k.status_code == 422
    assert s.json() == j.json() == k.json()
    with_extra = submit(client, {**cfg(), "nonsense": 1})
    assert with_extra.status_code == 422 and client.post("/backtests", json={**cfg(), "nonsense": 1}).json() == with_extra.json()


def test_strategy_version_error_is_a_422_at_submit_not_a_failed_job(client, factory):
    assert client.post("/backtests", json=cfg()).status_code == 201          # registers the (code, version)
    with factory() as s:
        s.execute(text("UPDATE strategies SET source_hash = :h WHERE code = 'SMA_CROSSOVER'"), {"h": "f" * 64})
        s.commit()
    try:
        sync = client.post("/backtests", json=cfg())
        job = submit(client, cfg())
        assert sync.status_code == job.status_code == 422
        assert job.json()["error"] == sync.json()["error"] == "StrategyVersionError"
        assert job.json() == sync.json()
        with factory() as s:
            assert s.scalar(select(func.count()).select_from(Job)) == 0           # nothing was queued
        unknown = submit(client, {**cfg(), "strategy": "NO_SUCH"})
        assert unknown.status_code == 422 and unknown.json()["error"] == "ValidationError"
    finally:
        with factory() as s:
            s.execute(delete(Backtest))
            s.execute(delete(StrategyRecord))
            s.commit()


# --- the knowledge instant is pinned at submit ------------------------------------------------------------------

def test_knowledge_instant_is_pinned_at_submit(client, factory, monkeypatch):
    t0 = datetime.now(UTC)
    r = submit(client, cfg())
    t1 = datetime.now(UTC)
    with factory() as s:
        pin = datetime.fromisoformat(s.get(Job, r.json()["id"]).params[backtest_job.PIN_KEY])
    assert t0 <= pin <= t1
    seen = {}
    orig = BacktestRunner.__init__

    def spy(self, session, *a, **kw):
        seen["kw"] = kw.get("knowledge_floor")         # B4.1.0b: preferred instant (no download here: it governs)
        orig(self, session, *a, **kw)

    monkeypatch.setattr(BacktestRunner, "__init__", spy)
    time.sleep(0.05)                                    # the worker starts LATER than the submit
    assert run_pending(factory, "w", max_jobs=1) == 1
    j = client.get(f"/jobs/{r.json()['id']}").json()
    assert j["status"] == "succeeded"
    assert pd.Timestamp(seen["kw"]) == pd.Timestamp(pin)                # handed to the runner
    assert pd.Timestamp(j["result"]["knowledge_as_of"]) == pd.Timestamp(pin) < pd.Timestamp(datetime.now(UTC))


def test_a_client_supplied_pin_is_discarded(client, factory):
    r = submit(client, {**cfg(), backtest_job.PIN_KEY: "2001-01-01T00:00:00+00:00"})
    assert r.status_code == 202, r.text
    with factory() as s:
        assert s.get(Job, r.json()["id"]).params[backtest_job.PIN_KEY] > "2020"


# --- idempotent submit ------------------------------------------------------------------------------------------

def test_duplicate_submit_returns_the_existing_job(client, factory):
    r1 = submit(client, cfg(), key="click-1")
    r2 = submit(client, cfg(), key="click-1")
    assert r1.status_code == r2.status_code == 202
    assert r1.json()["deduplicated"] is False and r2.json()["deduplicated"] is True
    assert r1.json()["id"] == r2.json()["id"]
    with factory() as s:
        assert s.scalar(select(func.count()).select_from(Job)) == 1
    # the body field is the same key; a different kind does not collide
    r3 = client.post("/jobs", json={"kind": "backtest", "params": cfg(), "request_id": "click-1"})
    assert r3.json()["id"] == r1.json()["id"] and r3.json()["deduplicated"] is True
    # after the job ran, the replay still returns it (no second backtest)
    assert run_pending(factory, "w", max_jobs=1) == 1
    r4 = submit(client, cfg(), key="click-1")
    assert r4.json()["id"] == r1.json()["id"] and r4.json()["status"] == "succeeded" and r4.json()["deduplicated"]
    assert run_pending(factory, "w", max_jobs=1) == 0
    assert n_backtests(factory) == 1


def test_same_key_with_other_params_is_a_409(client):
    r1 = submit(client, cfg(), key="k")
    r2 = submit(client, cfg(initial_capital=50_000), key="k")
    assert r2.status_code == 409
    assert r2.json()["error"] == "IdempotencyKeyConflict" and r2.json()["job_id"] == r1.json()["id"]
    assert submit(client, cfg(), key="other-key").json()["id"] != r1.json()["id"]
    both = client.post("/jobs", json={"kind": "backtest", "params": cfg(), "request_id": "a"}, headers={"Idempotency-Key": "b"})
    assert both.status_code == 422
    assert submit(client, cfg(), key="x" * 201).status_code == 422
    assert submit(client, cfg(), key="bad\nkey").status_code == 422


def test_replay_is_not_refused_by_a_full_queue(client, monkeypatch):
    r1 = submit(client, cfg(), key="full")
    monkeypatch.setattr(jq, "get_settings", lambda: _cap(1))
    assert submit(client, cfg(), key="new").status_code == 429
    r2 = submit(client, cfg(), key="full")
    assert r2.status_code == 202 and r2.json()["id"] == r1.json()["id"]


def _cap(n):
    from lmf_quant.config import get_settings

    return get_settings().model_copy(update={"job_queue_max_pending": n})


def test_concurrent_duplicate_submits_create_one_job(factory):
    from lmf_quant.jobs.queue import enqueue_idempotent

    barrier, out = threading.Barrier(4), []

    def go():
        with factory() as s:
            barrier.wait()
            job, created = enqueue_idempotent(s, "backtest", cfg(), "race")
            s.commit()
            out.append((str(job.id), created))

    ts = [threading.Thread(target=go) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len({i for i, _ in out}) == 1 and sum(c for _, c in out) == 1
    with factory() as s:
        assert s.scalar(select(func.count()).select_from(Job)) == 1


# --- queue cap --------------------------------------------------------------------------------------------------

def test_queue_cap_is_a_429_and_nothing_is_queued(client, factory, monkeypatch):
    monkeypatch.setattr(jq, "get_settings", lambda: _cap(1))
    assert submit(client, cfg()).status_code == 202
    r = submit(client, cfg())
    assert r.status_code == 429 and r.json()["error"] == "QueueFullError" and r.headers["Retry-After"] == "60"
    with factory() as s:
        assert s.scalar(select(func.count()).select_from(Job)) == 1


# --- failures: structured, safe, nothing persisted --------------------------------------------------------------

def test_data_quality_block_then_override_resubmit(client, factory):
    blocked = cfg((BAD, A))
    sync = client.post("/backtests", json=blocked)
    assert sync.status_code == 422 and sync.json()["error"] == "DataQualityError"
    j = run_one(factory, client, blocked, wrapped=True, name="dq")
    assert j["status"] == "failed" and j["error"].startswith("DATA QUALITY:")
    d = j["error_detail"]
    assert d["error"] == d["error_type"] == "DataQualityError" and d["http_status"] == 422 and d["detail"]
    assert d["data_quality_errors"] == sync.json()["data_quality_errors"]
    assert d["override_field"] == sync.json()["override_field"] == "data_quality_override"
    assert len(d["data_quality_errors"][BAD]) == len(BAD_DAYS)
    assert n_backtests(factory) == 0                                      # nothing persisted by the blocked run
    retry = {**blocked, d["override_field"]: True}
    j2 = run_one(factory, client, retry, wrapped=True, key="override-1")
    assert j2["status"] == "succeeded", j2
    assert n_backtests(factory) == 1


def test_domain_failure_detail_matches_the_sync_body(client, factory):
    bad = cfg(("JBTNOPE", A))
    sync = client.post("/backtests", json=bad)
    assert sync.status_code >= 400
    j = run_one(factory, client, bad)
    assert j["status"] == "failed" and j["error"]
    d = j["error_detail"]
    assert d["http_status"] == sync.status_code and d["error"] == sync.json()["error"] and d["detail"] == sync.json()["detail"]
    assert d.get("suggestion") == sync.json().get("suggestion")
    assert n_backtests(factory) == 0


def test_unexpected_error_is_generic_and_leaks_nothing(client, factory, monkeypatch):
    def boom(self, *a, **k):
        raise RuntimeError("secret /srv/app/x.py SELECT * FROM backtests WHERE pw='hunter2'")

    monkeypatch.setattr(BacktestRunner, "run", boom)
    j = run_one(factory, client, cfg())
    assert j["status"] == "failed"
    assert "hunter2" not in j["error"] and "SELECT" not in j["error"] and "Traceback" not in j["error"]   # sanitize_error
    blob = str(j["error_detail"])           # the structured body is the sync endpoint's generic 500: no message at all
    assert "hunter2" not in blob and "SELECT" not in blob and "/srv/app" not in blob and "Traceback" not in blob
    assert j["error_detail"] == {"error": "InternalServerError", "error_type": "InternalServerError",
                                 "detail": backtest_job.INTERNAL_ERROR_TEXT, "http_status": 500}
    assert n_backtests(factory) == 0


# --- cancel ----------------------------------------------------------------------------------------------------

def test_cancel_while_queued_writes_nothing(client, factory):
    r = submit(client, cfg())
    c = client.post(f"/jobs/{r.json()['id']}/cancel")
    assert c.json()["status"] == "cancelled" and c.json()["message"] == "Cancelled before it started."
    assert run_pending(factory, "w", max_jobs=1) == 0
    assert n_backtests(factory) == 0


def _request_cancel(factory, job_id):
    with factory() as s:
        s.execute(text("UPDATE jobs SET cancel_requested = true WHERE id = :i"), {"i": job_id})
        s.commit()


def test_cancel_between_listings_stops_before_the_next_load(client, factory, monkeypatch):
    r = submit(client, cfg())
    job_id = r.json()["id"]
    loaded = []
    orig = MarketDataService.get_bars

    def slow_first(self, asset, *a, **k):
        out = orig(self, asset, *a, **k)
        if asset.symbol not in loaded and not loaded:
            _request_cancel(factory, job_id)
            time.sleep(1.1)                             # the flag is polled at most once per second
        loaded.append(asset.symbol)
        return out

    monkeypatch.setattr(MarketDataService, "get_bars", slow_first)
    assert run_pending(factory, "w", max_jobs=1) == 1
    j = client.get(f"/jobs/{job_id}").json()
    assert j["status"] == "cancelled" and j["message"] == "Cancelled by the user." and j["error_detail"] is None
    assert B not in loaded
    assert n_backtests(factory) == 0


def test_cancel_after_the_engine_still_writes_nothing(client, factory, monkeypatch):
    r = submit(client, cfg())
    job_id = r.json()["id"]
    orig = BacktestRunner.run

    def run_then_cancel(self, *a, **k):
        out = orig(self, *a, **k)                       # persisted into the session, not committed
        _request_cancel(factory, job_id)
        return out

    monkeypatch.setattr(BacktestRunner, "run", run_then_cancel)
    assert run_pending(factory, "w", max_jobs=1) == 1
    assert client.get(f"/jobs/{job_id}").json()["status"] == "cancelled"
    assert n_backtests(factory) == 0                    # all-or-nothing: the rollback dropped the whole run
    with factory() as s:
        assert s.scalar(select(func.count()).select_from(BacktestTimeseries)) == 0
        assert s.scalar(select(func.count()).select_from(BacktestOrder)) == 0


# --- time limit, dead worker ------------------------------------------------------------------------------------

class FakeClock:
    t = 0.0

    def __call__(self):
        return self.t


def test_job_time_limit_is_a_structured_failure_and_nothing_is_kept(client, factory, monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(worker, "JobContext", lambda jid, fac: JobContext(jid, fac, clock=clock))
    monkeypatch.setattr(worker, "job_timeout_seconds", lambda kind: 600)
    monkeypatch.setattr(worker, "reap_children", lambda: 0)
    orig = BacktestRunner.run

    def run_past_the_limit(self, *a, **k):
        out = orig(self, *a, **k)
        clock.t = 601.0
        return out

    monkeypatch.setattr(BacktestRunner, "run", run_past_the_limit)
    r = submit(client, cfg())
    assert run_pending(factory, "w", max_jobs=1) == 1
    j = client.get(f"/jobs/{r.json()['id']}").json()
    assert j["status"] == "failed" and "time limit" in j["error"]
    assert j["error_detail"]["error_type"] == "JobTimeout" and j["error_detail"]["http_status"] == 504
    assert n_backtests(factory) == 0


def test_job_left_running_by_a_dead_worker_is_failed_and_resubmittable(client, factory):
    r = submit(client, cfg(), key="dead")
    with factory() as s:
        assert str(claim(s, "worker-that-dies")) == r.json()["id"]
        s.execute(text("UPDATE jobs SET heartbeat_at = now() - interval '1 hour' WHERE id = :i"), {"i": r.json()["id"]})
        s.commit()
        assert fail_stale(s, 180) == 1
    j = client.get(f"/jobs/{r.json()['id']}").json()
    assert j["status"] == "failed" and "Worker stopped responding" in j["error"] and "resubmit" in j["error"]
    assert n_backtests(factory) == 0
    j2 = run_one(factory, client, cfg(), key="after-restart")          # a new submit (new key) runs normally
    assert j2["status"] == "succeeded" and n_backtests(factory) == 1
    # the same key replays the failed job (keys live with the job): the contract says use a NEW key to retry
    assert submit(client, cfg(), key="dead").json()["id"] == r.json()["id"]


def test_all_backtest_jobs_are_listed_for_reload_recovery(client, factory):
    r = submit(client, cfg())
    lst = client.get("/jobs", params={"kind": "backtest", "status": "queued"}).json()
    assert [x["id"] for x in lst] == [r.json()["id"]]
    assert "params" not in lst[0]
