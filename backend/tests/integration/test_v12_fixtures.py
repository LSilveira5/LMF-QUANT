"""V12: REAL payload fixtures of the rules_v12 execution delay (``execution_delay`` on a backtest, the ``delay_sensitivity`` study,
its robustness row, the 422s) and the guard that keeps them true - the pattern of ``test_robustness_fixtures`` (TestClient over a
synthetic CSV world, normalized with the same ``normalize``).

Also here: a delay-study cell equals the standalone backtest of its configuration (same config_hash, same stored metrics; the
delay-1 cell IS the plain T+1 configuration), a failing delay study leaves no backtest and no study, and the R5 trial count leaves
the delay cells out.

Synthetic data only. Error responses: ``{"status_code": N, "body": <body>}``. Canonical copy: ``backend/tests/fixtures/v12/*.json``;
UI copy ``frontend/src/lib/__fixtures__/v12/*.json``, byte-identical (checked when that directory is visible). Regenerate with
``test_print_v12_fixtures`` (runs only when named; ``backend/tools/fixtures/v12/regen.py --write v12`` writes both copies)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import main as api_main
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.errors import ValidationError as DomainValidationError
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import (
    Asset,
    Backtest,
    BacktestMetrics,
    DataProvider,
    DatasetSnapshot,
    Job,
    ResearchRun,
    StrategyRecord,
)
from lmf_quant.database.session import get_session
from lmf_quant.jobs.worker import run_pending
from lmf_quant.services import robustness as svc
from tests.integration.test_portfolio_fixtures import _bars, _error, _no_lifespan, dumps
from tests.integration.test_robustness_fixtures import normalize

pytestmark = pytest.mark.integration

A, B, IDX = "V12A", "V12B", "V12I"
HERE = Path(__file__).resolve()
BACKEND_DIR = HERE.parents[1] / "fixtures" / "v12"
FRONTEND_DIR = HERE.parents[3] / "frontend" / "src" / "lib" / "__fixtures__" / "v12"
MARK_BEGIN, MARK_END = "===V12_FIXTURE ", "===END_V12_FIXTURE==="
NAMES = ("delay_job_succeeded", "delay_study", "delay_422_config_key", "delay_422_values", "backtest_execution_delay_extract",
         "execution_delay_422_range", "paper_execution_delay_422", "robustness_delay_row")
DAYS = pd.bdate_range("2019-06-03", "2021-12-31", tz="UTC")
BARS = {A: _bars(DAYS, 1201, 0.012), B: _bars(DAYS, 1202, 0.020), IDX: _bars(DAYS, 1203, 0.010)}
COMMON = {"assets": [A, B], "start_date": "2020-01-02", "end_date": "2021-12-30", "initial_capital": 100_000.0,
          "commission": 0.001, "slippage": 0.0005, "fixed_fee": 0.0, "risk_free": 0.0, "fractional_shares": True,
          "benchmark": IDX, "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 5, "slow_period": 20}}
DELAYS = [1, 2, 3, 5]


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
        for sym, bars in BARS.items():
            a = Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id, provider_symbol=sym)
            s.add(a)
            s.flush()
            repo.upsert_bars(s, a.id, "1d", prov.id, bars)
        s.commit()
    release = shared_seed("test_v12_fixtures: V12 csv world", request)
    yield f
    release()
    with f() as s:
        s.execute(delete(Job))
        s.execute(delete(ResearchRun))
        s.execute(delete(Backtest))
        s.execute(delete(DatasetSnapshot))
        s.execute(delete(Asset).where(Asset.symbol.in_(list(BARS))))
        s.execute(delete(StrategyRecord))
        if created_provider:
            s.execute(delete(DataProvider).where(DataProvider.code == "csv"))
        s.commit()


@pytest.fixture
def client(factory):
    with factory() as s:
        s.execute(delete(Job))
        s.execute(delete(ResearchRun))
        s.execute(delete(Backtest))
        s.commit()
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c


def _delay_job(client, factory, name: str | None = "atraso da SMA") -> dict:
    sub = client.post("/jobs", json={"kind": "delay_sensitivity", "name": name,
                                     "params": {"name": name, "config": COMMON, "delays": DELAYS}})
    assert sub.status_code == 202, sub.text
    assert run_pending(factory, "w", max_jobs=1) == 1
    return client.get(f"/jobs/{sub.json()['id']}").json()


def generate(factory, client) -> dict[str, object]:
    out: dict[str, object] = {}
    out["delay_job_succeeded"] = job = _delay_job(client, factory)
    assert job["status"] == "succeeded", job
    rid = job["result"]["research_run_id"]
    out["delay_study"] = study = client.get(f"/research/{rid}").json()
    res = study["result"]
    assert study["kind"] == "delay_sensitivity" and [c["delay"] for c in res["cells"]] == DELAYS
    assert res["break_even"]["label"] == "interpolado" and res["values"] == [c["metrics"]["excess_return"] for c in res["cells"]]
    assert res["engine_version"] == "0.18.0"
    # each cell is the standalone backtest of its configuration; the delay-1 cell is the plain (T+1) configuration
    for cell, delay in zip(res["cells"], DELAYS, strict=True):
        body = {**COMMON, **({"execution_delay": delay} if delay != 1 else {})}
        alone = client.post("/backtests", json=body)
        assert alone.status_code == 201, alone.text
        detail = client.get(f"/backtests/{alone.json()['id']}").json()
        assert detail["config_hash"] == cell["config_hash"] and detail["dataset_hash"] == cell["dataset_hash"]
        with factory() as s:
            m = s.scalar(select(BacktestMetrics.metrics).where(BacktestMetrics.backtest_id == alone.json()["id"],
                                                               BacktestMetrics.scope == "strategy", BacktestMetrics.sample == "full"))
        assert {k: m.get(k) for k in cell["metrics"]} == cell["metrics"]
        if delay == 3:
            out["backtest_execution_delay_extract"] = {
                "config": {"execution_delay": detail["config"]["execution_delay"]}, "config_hash": detail["config_hash"],
                "engine_version": detail["engine_version"],
                "data_snapshot": {"execution_rules": detail["data_snapshot"]["execution_rules"],
                                  "execution_delay": detail["data_snapshot"]["execution_delay"]},
                "warnings": [w for w in detail["warnings"] if w["code"] in ("engine", "execution_model",
                                                                           "orders_not_executed_delay")]}
        if delay == 1:
            assert "execution_delay" not in detail["config"] and "execution_delay" not in detail["data_snapshot"]
        client.delete(f"/backtests/{alone.json()['id']}")
    rob = client.get(f"/backtests/{res['cells'][1]['backtest_id']}/robustness").json()
    out["robustness_delay_row"] = {"criteria": [r for r in rob["criteria"] if r["key"] == "delay_break_even"],
                                   "keys": [r["key"] for r in rob["criteria"]]}
    row = out["robustness_delay_row"]["criteria"][0]
    assert row["study_id"] == rid and row["status"] != "not_available" and row["unit"] == "bars"
    assert len(rob["criteria"]) == 10 and rob["criteria"][-1]["key"] == "delay_break_even"
    post = lambda params: client.post("/jobs", json={"kind": "delay_sensitivity", "params": params})   # noqa: E731
    out["delay_422_config_key"] = _error(post({"config": {**COMMON, "execution_delay": 2}, "delays": DELAYS}))
    out["delay_422_values"] = _error(post({"config": COMMON, "delays": [2, 2, 11]}))
    out["execution_delay_422_range"] = _error(client.post("/backtests", json={**COMMON, "execution_delay": 11}))
    out["paper_execution_delay_422"] = _error(client.post("/paper/accounts", json={"name": "x", "config": {
        **COMMON, "execution_delay": 2, "price_adjustment": "cash_income", "benchmark": None}}))
    assert all(out[k]["status_code"] == 422 for k in NAMES if "_422" in k)
    with factory() as s:
        assert not s.scalars(select(Job).where(Job.status == "queued")).all()
    assert set(out) == set(NAMES)
    return out


def test_committed_v12_fixtures_are_what_the_api_returns(factory, client):
    produced = {k: normalize(v) for k, v in generate(factory, client).items()}
    missing = [k for k in NAMES if not (BACKEND_DIR / f"{k}.json").is_file()]
    assert not missing, f"fixtures missing in {BACKEND_DIR}: {missing} (regenerate: see the module docstring)"
    for k in NAMES:
        committed = json.loads((BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8"))
        assert produced[k] == committed, f"{k}.json is stale: the API now returns something else (regenerate)"
        assert (BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8") == dumps(produced[k]), f"{k}.json is not canonical"
    if FRONTEND_DIR.is_dir():
        for k in NAMES:
            assert (FRONTEND_DIR / f"{k}.json").read_bytes() == (BACKEND_DIR / f"{k}.json").read_bytes(), k


def test_v12_fixtures_stay_small():
    sizes = {p.name: p.stat().st_size for p in BACKEND_DIR.glob("*.json")} if BACKEND_DIR.is_dir() else {}
    assert sizes and max(sizes.values()) < 40_000 and sum(sizes.values()) < 120_000, sizes


@pytest.mark.skipif(not any("test_print_v12_fixtures" in a for a in sys.argv),
                    reason="prints the fixtures for the host script; runs only when named")
def test_print_v12_fixtures(factory, client, capsys):
    produced = {k: normalize(v) for k, v in generate(factory, client).items()}
    with capsys.disabled():
        for k in NAMES:
            sys.stdout.write(f"{MARK_BEGIN}{k}===\n{dumps(produced[k])}{MARK_END}\n")


def test_failed_delay_study_leaves_nothing(factory, client, monkeypatch):
    orig, calls = BacktestRunner.run, []

    def fail_seventh(self, cfg, *a, **k):
        calls.append(1)
        if len(calls) == 7:                     # 4 download runs, then the 3rd persisted cell
            raise DomainValidationError("synthetic failure")
        return orig(self, cfg, *a, **k)

    sub = client.post("/jobs", json={"kind": "delay_sensitivity", "params": {"config": COMMON, "delays": DELAYS}})
    assert sub.status_code == 202, sub.text
    monkeypatch.setattr(BacktestRunner, "run", fail_seventh)
    assert run_pending(factory, "w", max_jobs=1) == 1
    monkeypatch.setattr(BacktestRunner, "run", orig)
    job = client.get(f"/jobs/{sub.json()['id']}").json()
    assert job["status"] == "failed" and job["error_detail"]["candidate"] == {"index": 2, "delay": 3}
    assert job["error"].startswith("cells[2] (atraso 3)") or "cells[2] (atraso 3)" in job["error"]
    with factory() as s:
        assert s.scalar(select(func.count()).select_from(Backtest)) == 0
        assert s.scalar(select(func.count()).select_from(ResearchRun)) == 0


def test_trial_count_leaves_the_delay_cells_out(factory, client):
    job = _delay_job(client, factory, None)
    ids = job["result"]["backtest_ids"]
    with factory() as s:
        t = svc.trial_count(s, s.get(Backtest, ids[0]), 252.0)
        assert (t["backtests"], t["study_cells"], t["n_trials"]) == (1, 0, 1)       # itself; the 3 other cells left out
        assert t["delay_studies"] == 0               # the study's base configuration is this run's own (already counted)
        assert "atraso de execução" in t["rule"]
    # V12 audit L1: for ANOTHER run of the same key the delay study is ONE trial (its base configuration), like a cost study
    other = client.post("/backtests", json={**COMMON, "parameters": {"fast_period": 8, "slow_period": 30}})
    assert other.status_code == 201, other.text
    with factory() as s:
        t2 = svc.trial_count(s, s.get(Backtest, other.json()["id"]), 252.0)
        assert (t2["backtests"], t2["delay_studies"], t2["cost_studies"], t2["n_trials"]) == (1, 1, 0, 2)
