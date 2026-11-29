"""B4.2a P3: the study "N allocation methods over the same configuration" (``POST /jobs {kind: allocator_comparison}``).

Every cell is the standalone run of its configuration (config_hash, dataset_hash, metrics, every stored row bit for bit), the
conditions are identical by construction, the comparability classes the difference as ``allocation`` (portfolio follows from
it), submit-time refusals (RULE_BUILDER, duplicates, located field errors, version gate), nothing partial on failure or cancel,
``prior_trials`` untouched, ``GET /research/{id}/comparison`` serves the SAME comparison payload.

Jobs use their OWN sessions, so the world is COMMITTED test data (CSV-provider assets, no downloads), deleted at the end."""

from __future__ import annotations

from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import main as api_main
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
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
    ResearchCell,
    ResearchRun,
    StrategyRecord,
)
from lmf_quant.database.session import get_session
from lmf_quant.jobs.worker import run_pending
from lmf_quant.research.allocator_comparison import CELL_KEYS
from lmf_quant.research.sensitivity import prior_trials

pytestmark = pytest.mark.integration
SYMS = ("ALCA", "ALCB", "ALCC")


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
        days = pd.bdate_range("2019-01-01", "2023-12-29", tz="UTC")
        for k, sym in enumerate(SYMS):
            a = Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id, provider_symbol=sym)
            s.add(a)
            s.flush()
            rng = np.random.default_rng(90 + k)
            c = 40 * np.exp(np.cumsum(rng.normal(0.0003, 0.01 + 0.006 * k, len(days))))
            repo.upsert_bars(s, a.id, "1d", prov.id, pd.DataFrame(
                {"open": c * (1 + rng.normal(0, 0.002, len(days))), "high": c * 1.01, "low": c * 0.99, "close": c,
                 "adj_close": c, "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=days))
        s.commit()
    release = shared_seed("test_allocator_comparison: ALC csv world", request)
    yield f
    release()
    with f() as s:
        s.execute(delete(Job))
        s.execute(delete(ResearchRun))
        s.execute(delete(Backtest))
        s.execute(delete(DatasetSnapshot))
        s.execute(delete(Asset).where(Asset.symbol.in_(SYMS)))
        s.execute(delete(StrategyRecord))
        if created_provider:
            s.execute(delete(DataProvider).where(DataProvider.code == "csv"))
        s.commit()


@pytest.fixture(autouse=True)
def clean(factory):
    with factory() as s:
        s.execute(delete(Job))
        s.execute(delete(ResearchRun))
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


COMMON = {"assets": list(SYMS), "strategy": "BUY_AND_HOLD", "parameters": {}, "start_date": "2020-07-01",
          "end_date": "2022-12-29", "initial_capital": 100_000.0, "commission": 0.0005, "slippage": 0.0005, "risk_free": 0.0,
          "fractional_shares": True}
METHODS = [{"portfolio": {"method": "equal_weight", "rebalance": "M"}, "label": "Pesos iguais"},
           {"portfolio": {"method": "inverse_vol", "rebalance": "M", "lookback": 63}},
           {"portfolio": {"method": "min_variance", "rebalance": "Q", "lookback": 126, "constraints": {"max_weight": 0.6}},
            "label": "Mínima variância"}]


def cfg(portfolio=None, name=None, **kw) -> dict:
    return BacktestConfig(**{**COMMON, "portfolio": portfolio, "name": name, **kw}).model_dump(mode="json")


def n(factory, model) -> int:
    with factory() as s:
        return s.scalar(select(func.count()).select_from(model))


def submit(client, methods=METHODS, common=None, **extra):
    return client.post("/jobs", json={"kind": "allocator_comparison",
                                      "params": {"name": "três alocações", "config": common or COMMON, "methods": methods,
                                                 **extra}})


def run_study(factory, client, methods=METHODS):
    r = submit(client, methods)
    assert r.status_code == 202, r.text
    assert run_pending(factory, "w", max_jobs=1) == 1
    return client.get(f"/jobs/{r.json()['id']}").json()


def rows(factory, bt_id) -> dict:
    out = {}
    with factory() as s:
        for name, model, order in (("ts", BacktestTimeseries, BacktestTimeseries.ts), ("orders", BacktestOrder, BacktestOrder.exec_ts),
                                   ("trades", BacktestTrade, BacktestTrade.entry_ts), ("positions", BacktestPosition, BacktestPosition.ts)):
            cols = [c.name for c in model.__table__.columns if c.name not in ("id", "backtest_id")]
            tie = [c for c in model.__table__.primary_key.columns if c.name != "backtest_id"]
            items = s.scalars(select(model).where(model.backtest_id == bt_id).order_by(order, *tie)).all()
            out[name] = [{c: repr(getattr(i, c)) for c in cols} for i in items]
    return out


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in ("id", "created_at", "duration_ms")}


def test_each_cell_is_the_standalone_backtest_bit_for_bit(client, factory):
    job = run_study(factory, client)
    assert job["status"] == "succeeded", job
    res = job["result"]
    assert set(res) == {"research_run_id", "backtest_ids", "comparable", "verdict", "knowledge_as_of"}
    comp = client.get(f"/research/{res['research_run_id']}").json()["result"]["comparability"]
    assert res["comparable"] is True and res["verdict"] == "comparable" and len(res["backtest_ids"]) == 3, comp["reasons"]
    for m, bt_id in zip(METHODS, res["backtest_ids"], strict=True):
        cell = client.get(f"/backtests/{bt_id}").json()
        alone = client.post("/backtests", json=cfg(m["portfolio"], m.get("label"))).json()
        assert cell["config_hash"] == alone["config_hash"] and cell["dataset_hash"] == alone["dataset_hash"]
        assert cell["metrics"] == alone["metrics"] and _strip(cell) == _strip(alone)
        ra, rb = rows(factory, bt_id), rows(factory, alone["id"])
        assert len(ra["ts"]) > 100
        for k in ra:
            assert ra[k] == rb[k], (m["portfolio"]["method"], k)
    run = client.get(f"/research/{res['research_run_id']}").json()
    assert run["kind"] == "allocator_comparison" and run["name"] == "três alocações"
    assert [c["method"] for c in run["result"]["cells"]] == ["equal_weight", "inverse_vol", "min_variance"]
    assert [c["label"] for c in run["result"]["cells"]] == ["Pesos iguais", None, "Mínima variância"]
    assert run["result"]["methods"] == [{"portfolio": m["portfolio"], "label": m.get("label")} for m in METHODS]
    assert {c["strategy"] for c in run["result"]["cells"]} == {"BUY_AND_HOLD"}
    with factory() as s:
        cells = s.scalars(select(ResearchCell).where(ResearchCell.research_run_id == res["research_run_id"])
                          .order_by(ResearchCell.id)).all()
        assert [c.config_hash for c in cells] == [c["config_hash"] for c in run["result"]["cells"]]
        assert [c.params["portfolio"]["method"] for c in cells] == ["equal_weight", "inverse_vol", "min_variance"]
    listed = [r for r in client.get("/research?kind=allocator_comparison").json() if r["id"] == res["research_run_id"]]
    assert len(listed) == 1 and listed[0]["strategy"] == "BUY_AND_HOLD"


def test_identical_conditions_and_the_allocation_class(client, factory):
    job = run_study(factory, client)
    configs = [client.get(f"/backtests/{i}").json()["config"] for i in job["result"]["backtest_ids"]]
    common = [{k: v for k, v in c.items() if k not in CELL_KEYS} for c in configs]
    assert common[0] == common[1] == common[2]
    out = client.get(f"/research/{job['result']['research_run_id']}/comparison").json()
    comp = out["comparability"]
    dims = {d["key"]: d for d in comp["dimensions"]}
    for key in ("strategy", "window_requested", "window_actual", "assets", "costs", "currency", "price_basis", "frequency",
                "execution_timing", "execution_rules", "initial_capital", "risk_free", "period_data", "knowledge",
                "knowledge_instant", "engine_version"):
        assert dims[key]["status"] == "equal", key
    assert dims["allocator"]["status"] == "different" and dims["allocator"]["class"] == "allocation"
    assert dims["portfolio"]["explained_by"] == ["allocator"]
    assert comp["differences"]["allocation"] == ["allocator"] and comp["differences"]["strategy"] == ["portfolio"]
    assert comp["verdict"] == "comparable" and comp["blocking"] == []
    assert out["ids"] == job["result"]["backtest_ids"]
    assert out == {**client.post("/backtests/comparison", json={"ids": out["ids"]}).json(),
                   "research_run_id": out["research_run_id"], "name": "três alocações", "missing_backtest_ids": [],
                   "missing_note": None}
    assert "ranking" not in str(sorted(out)) and out["note"]


def test_submission_refusals_queue_nothing(client, factory):
    rb_tree = {"strategy": "RULE_BUILDER"}
    bad = [
        submit(client, common={**COMMON, "portfolio": {"method": "equal_weight"}}),               # per-cell key in config
        submit(client, METHODS[:1]),                                                                  # one method
        submit(client, [METHODS[0], {"portfolio": {"method": "equal_weight"}}]),                     # same after defaults
        submit(client, [METHODS[0], {"portfolio": {"method": "no_such"}}]),                          # unknown method
        submit(client, common={**COMMON, **rb_tree}),                                                 # RULE_BUILDER
        submit(client, common={**COMMON, "end_date": "2019-01-01"}),                                 # invalid common config
        submit(client, [*METHODS, *({"portfolio": {"method": "inverse_vol", "lookback": 20 + i}} for i in range(8))]),   # 11
        submit(client, common={**COMMON, "strategy": "NO_SUCH"}),                                     # unknown strategy
    ]
    assert [r.status_code for r in bad] == [422] * len(bad), [r.text for r in bad]
    assert bad[0].json()["detail"][0]["loc"] == ["body", "config", "portfolio"]
    assert "methods[1] repeats methods[0]" in bad[2].text
    assert bad[3].json()["detail"][0]["loc"][:4] == ["body", "methods", 1, "portfolio"]
    assert bad[4].json()["error"] == "ValidationError" and "RULE_BUILDER sizes its own positions" in bad[4].json()["detail"]
    assert n(factory, Job) == 0


def test_the_version_gate_applies_at_submit(client, factory):
    assert client.post("/backtests", json=cfg()).status_code == 201                       # registers (code, version)
    with factory() as s:
        s.execute(text("UPDATE strategies SET source_hash = :h WHERE code = 'BUY_AND_HOLD'"), {"h": "f" * 64})
        s.commit()
    try:
        r = submit(client)
        assert r.status_code == 422 and r.json()["error"] == "StrategyVersionError", r.text
        assert n(factory, Job) == 0
    finally:
        with factory() as s:
            s.execute(delete(Backtest))
            s.execute(delete(StrategyRecord))
            s.commit()


def test_a_failing_persisted_cell_is_named_and_leaves_nothing(client, factory, monkeypatch):
    from lmf_quant.core.errors import ValidationError as DomainValidationError

    orig, calls = BacktestRunner.run, []

    def fail_fifth(self, cfg_, *a, **k):
        calls.append(k.get("persist", True))
        if len(calls) == 5:                    # download pass x3, then persisted cell 1, then persisted cell 2
            raise DomainValidationError("synthetic failure")
        return orig(self, cfg_, *a, **k)

    monkeypatch.setattr(BacktestRunner, "run", fail_fifth)
    job = run_study(factory, client)
    assert calls == [False, False, False, True, True]
    assert job["status"] == "failed" and job["error"] == "methods[1] (inverse_vol): synthetic failure"
    assert job["error_detail"]["candidate"] == {"index": 1, "method": "inverse_vol", "label": None}
    assert n(factory, Backtest) == n(factory, BacktestTimeseries) == n(factory, ResearchRun) == n(factory, ResearchCell) == 0


def test_a_cancel_after_the_cells_leaves_nothing(client, factory, monkeypatch):
    r = submit(client)
    job_id = r.json()["id"]
    orig, calls = BacktestRunner.run, []

    def run_then_cancel(self, *a, **k):
        out = orig(self, *a, **k)
        calls.append(1)
        if len(calls) == 6:
            with factory() as s:
                s.execute(text("UPDATE jobs SET cancel_requested = true WHERE id = :i"), {"i": job_id})
                s.commit()
        return out

    monkeypatch.setattr(BacktestRunner, "run", run_then_cancel)
    assert run_pending(factory, "w", max_jobs=1) == 1
    assert client.get(f"/jobs/{job_id}").json()["status"] == "cancelled"
    assert n(factory, Backtest) == n(factory, BacktestTimeseries) == n(factory, ResearchRun) == 0


def test_audit_every_persisted_cell_reads_the_one_study_instant(client, factory, monkeypatch):
    """A11: the persisted cells are built with ONE knowledge instant - the study's ``knowledge_as_of``."""
    orig, seen = BacktestRunner.__init__, []

    def capture(self, *a, **k):
        seen.append(k.get("knowledge_as_of"))
        return orig(self, *a, **k)

    monkeypatch.setattr(BacktestRunner, "__init__", capture)
    job = run_study(factory, client)
    assert job["status"] == "succeeded"
    persisted = [x for x in seen if x is not None]
    assert len(persisted) == len(METHODS) and len({pd.Timestamp(x) for x in persisted}) == 1
    assert pd.Timestamp(persisted[0]) == pd.Timestamp(job["result"]["knowledge_as_of"])


def test_audit_a_cancel_during_the_download_pass_stops_before_any_persisted_cell(client, factory, monkeypatch):
    """A12: cancel is checked before the persisted cells (a cancel seen after the last download starts none)."""
    import time

    r = submit(client)
    job_id = r.json()["id"]
    orig, calls = BacktestRunner.run, []

    def run_then_cancel(self, *a, **k):
        out = orig(self, *a, **k)
        calls.append(k.get("persist", True))
        if len(calls) == len(METHODS):                 # the LAST download run
            with factory() as s:
                s.execute(text("UPDATE jobs SET cancel_requested = true WHERE id = :i"), {"i": job_id})
                s.commit()
            time.sleep(1.1)                            # the flag is polled at most once per second
        return out

    monkeypatch.setattr(BacktestRunner, "run", run_then_cancel)
    assert run_pending(factory, "w", max_jobs=1) == 1
    assert client.get(f"/jobs/{job_id}").json()["status"] == "cancelled"
    assert calls == [False] * len(METHODS)                 # no persisted cell ran
    assert n(factory, Backtest) == n(factory, ResearchRun) == 0


def test_prior_trials_are_not_changed_by_the_study(client, factory):
    base = BacktestConfig.model_validate(cfg())
    with factory() as s:
        before = prior_trials(s, base)
    assert run_study(factory, client)["status"] == "succeeded"
    with factory() as s:
        assert prior_trials(s, base) == before
        assert prior_trials(s, BacktestConfig.model_validate(cfg(METHODS[1]["portfolio"]))) == before


def test_research_comparison_of_a_deleted_cell(client, factory):
    job = run_study(factory, client)
    rid, ids = job["result"]["research_run_id"], job["result"]["backtest_ids"]
    assert client.delete(f"/backtests/{ids[1]}").status_code == 204
    body = client.get(f"/research/{rid}/comparison").json()
    assert body["ids"] == [ids[0], ids[2]] and body["missing_backtest_ids"] == [ids[1]]
    assert client.delete(f"/backtests/{ids[0]}").status_code == 204
    assert client.get(f"/research/{rid}/comparison").status_code == 409
