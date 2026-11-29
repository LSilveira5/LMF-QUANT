"""Job queue, worker, parallel research cells.

Jobs and child processes use their OWN sessions, so these tests work on COMMITTED data in the
test database (a CSV-provider asset: no downloads) and delete everything they created at the end.
"""

from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import main as api_main
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import (
    Asset,
    DataProvider,
    DatasetSnapshot,
    Experiment,
    Job,
    ResearchCell,
    ResearchRun,
    StrategyRecord,
)
from lmf_quant.database.session import get_session
from lmf_quant.jobs.queue import claim, enqueue, fail_stale
from lmf_quant.jobs.worker import run_job, run_pending
from lmf_quant.research.sensitivity import run_sensitivity

pytestmark = pytest.mark.integration
SYMBOLS = ("JOBA", "JOBB")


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
        for k, sym in enumerate(SYMBOLS):
            a = Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id,
                      provider_symbol=sym)
            s.add(a)
            s.flush()
            rng = np.random.default_rng(10 + k)
            c = 50 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, len(days))))
            bars = pd.DataFrame({"open": c * (1 + rng.normal(0, 0.002, len(days))), "high": c * 1.01,
                                 "low": c * 0.99, "close": c, "adj_close": c, "volume": 1e5, "dividends": 0.0,
                                 "split_ratio": 1.0}, index=days)
            repo.upsert_bars(s, a.id, "1d", prov.id, bars)
        s.commit()
    release = shared_seed("test_jobs: JOBA/JOBB csv world", request)      # shared committed world: restored by the isolation hook if a test leaks
    yield f
    release()
    with f() as s:
        s.execute(delete(Experiment))
        s.execute(delete(DatasetSnapshot))
        s.execute(delete(Job))
        s.execute(delete(ResearchRun))
        s.execute(delete(Asset).where(Asset.symbol.in_(SYMBOLS)))
        s.execute(delete(StrategyRecord))
        if created_provider:
            s.execute(delete(DataProvider).where(DataProvider.code == "csv"))
        s.commit()


def base_cfg(**kw) -> BacktestConfig:
    return BacktestConfig(**{"assets": list(SYMBOLS), "strategy": "SMA_CROSSOVER",
                             "parameters": {"fast_period": 10, "slow_period": 50},
                             "start_date": date(2020, 1, 2), "end_date": date(2024, 12, 30),
                             "initial_capital": 100_000, "commission": 0.0005, "slippage": 0.0005,
                             "risk_free": 0.0, "fractional_shares": True, **kw})


GRID = {"fast_period": [5, 10, 20], "slow_period": [40, 60, 120]}


def test_parallel_cells_equal_serial_cells(factory):
    with factory() as s:
        serial = run_sensitivity(s, base_cfg(), GRID)
        s.rollback()
    with factory() as s:
        parallel = run_sensitivity(s, base_cfg(), GRID, workers=2, commit=s.commit)
        s.rollback()
    for a, b in zip(serial.cells, parallel.cells, strict=True):
        assert a["params"] == b["params"] and a["valid"] and b["valid"]
        assert a["config_hash"] == b["config_hash"] and a["dataset_hash"] == b["dataset_hash"]
        for k in ("sharpe", "cagr", "max_drawdown", "number_of_trades"):
            assert a["metrics"][k] == pytest.approx(b["metrics"][k], rel=1e-12, abs=1e-12)
    assert serial.diagnostics["overfitting"]["pbo"] == pytest.approx(parallel.diagnostics["overfitting"]["pbo"])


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


def test_job_lifecycle_through_the_api(client, factory):
    body = {"name": "grid", "config": base_cfg().model_dump(mode="json"), "grid": GRID, "metric": "sharpe"}
    r = client.post("/jobs", json={"kind": "sensitivity", "name": "job test", "params": body})
    assert r.status_code == 202 and r.json()["status"] == "queued"
    job_id = r.json()["id"]
    assert run_pending(factory, "test-worker", max_jobs=1) == 1
    j = client.get(f"/jobs/{job_id}").json()
    assert j["status"] == "succeeded" and j["progress"] == 1.0 and j["worker"] == "test-worker", j
    run_id = j["result"]["research_run_id"]
    with factory() as s:
        n = s.scalar(select(func.count()).select_from(ResearchCell).where(ResearchCell.research_run_id == run_id))
        assert n == 9
        hashes = s.scalars(select(ResearchCell.config_hash).where(ResearchCell.research_run_id == run_id)).all()
        assert all(len(h) == 64 for h in hashes)
    assert client.get(f"/research/{run_id}").json()["kind"] == "sensitivity"
    assert client.post("/jobs", json={"kind": "nope", "params": {}}).status_code == 422
    assert client.post("/jobs", json={"kind": "sensitivity", "params": {"grid": {}}}).status_code == 422


def test_cancel_queued_and_running_jobs(client, factory):
    body = {"config": base_cfg().model_dump(mode="json"), "grid": GRID}
    queued = client.post("/jobs", json={"kind": "sensitivity", "params": body}).json()
    assert client.post(f"/jobs/{queued['id']}/cancel").json()["status"] == "cancelled"
    with factory() as s:
        job = enqueue(s, "sensitivity", body)
        s.commit()
        assert claim(s, "w") == job.id
        s.execute(text("UPDATE jobs SET cancel_requested = true WHERE id = :i"), {"i": job.id})
        s.commit()
    assert run_job(job.id, factory) == "cancelled"
    with factory() as s:
        assert s.get(Job, job.id).status == "cancelled"


def test_stale_running_job_is_failed(factory):
    with factory() as s:
        job = enqueue(s, "sensitivity", {})
        s.flush()
        job.status, job.heartbeat_at = "running", datetime.now(UTC) - timedelta(hours=1)
        s.commit()
        assert fail_stale(s, 180) >= 1
        s.refresh(job)
        assert job.status == "failed" and "heartbeat" in job.error


def test_parallel_experiment_reproduces_from_snapshot_through_the_queue(factory, tmp_path, monkeypatch):
    """Children of a parallel reproduction read the SNAPSHOT: changing live data changes nothing."""
    from lmf_quant.research.experiment import ResearchSpec
    from lmf_quant.services import experiments as svc

    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    monkeypatch.setattr("lmf_quant.research.parallel.default_workers", lambda: 2)
    spec = ResearchSpec.model_validate({"config": base_cfg().model_dump(mode="json"),
                                        "study": {"type": "sensitivity", "grid": GRID}})
    with factory() as s:
        exp = svc.submit(s, svc.create(s, spec, "parallel original"))
        s.commit()
        orig_id = exp.id
    assert run_pending(factory, "w", max_jobs=1) == 1
    with factory() as s:
        orig = s.get(Experiment, orig_id)
        assert orig.status == "succeeded", orig.error
        s.execute(text("UPDATE price_bars SET close = close * 1.05 WHERE asset_id IN "
                       "(SELECT id FROM assets WHERE symbol = 'JOBA') AND ts > '2023-01-01'"))
        s.commit()
        rep_id = svc.reproduce(s, orig_id, "snapshot").id
        s.commit()
    assert run_pending(factory, "w", max_jobs=1) == 1
    with factory() as s:
        rep = s.get(Experiment, rep_id)
        orig = s.get(Experiment, orig_id)
        assert rep.status == "succeeded", rep.error
        assert rep.reproduction["exact"], rep.reproduction["result_differences"][:3]
        assert rep.results == orig.results
        s.execute(text("UPDATE price_bars SET close = close / 1.05 WHERE asset_id IN "
                       "(SELECT id FROM assets WHERE symbol = 'JOBA') AND ts > '2023-01-01'"))
        s.commit()
