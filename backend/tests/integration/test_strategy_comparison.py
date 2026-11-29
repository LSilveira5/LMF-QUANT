"""B4.1.5: comparison endpoint (S5a) and the study "N strategies over the same configuration" (S5b).

S5a: ``POST /backtests/comparison`` contract (keys, order, aligned series from the stored timeseries, verdicts), errors, the
additive ``comparability`` of ``POST /backtests/compare``. S5b: ``POST /jobs {kind: strategy_comparison}``: every cell is
the standalone run of its configuration (config_hash, dataset_hash, metrics, every stored row bit for bit), identical
window by construction, order-independent and repeatable, submit-time refusals (version gate of EVERY strategy), nothing
partial on failure or cancel, ``prior_trials`` untouched, ``GET /research/{id}/comparison``.

Jobs use their OWN sessions, so the world is COMMITTED test data (CSV-provider assets, no downloads), deleted at the end."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import date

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
from lmf_quant.research.sensitivity import prior_trials
from lmf_quant.research.strategy_comparison import CELL_KEYS

pytestmark = pytest.mark.integration
A, B = "SCMPA", "SCMPB"
SYMS = (A, B)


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
            rng = np.random.default_rng(70 + k)
            c = 50 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, len(days))))
            bars = pd.DataFrame({"open": c * (1 + rng.normal(0, 0.002, len(days))), "high": c * 1.01, "low": c * 0.99,
                                 "close": c, "adj_close": c, "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0},
                                index=days)
            repo.upsert_bars(s, a.id, "1d", prov.id, bars)
        s.commit()
    release = shared_seed("test_strategy_comparison: SCMP csv world", request)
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


COMMON = {"assets": [A, B], "start_date": "2020-01-02", "end_date": "2022-12-29", "initial_capital": 100_000.0,
          "commission": 0.0005, "slippage": 0.0005, "risk_free": 0.0, "fractional_shares": True}
CANDIDATES = [{"strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 50}, "label": "SMA 10/50"},
              {"strategy": "MOMENTUM", "parameters": {"lookback": 120, "skip": 5}},
              {"strategy": "BUY_AND_HOLD", "parameters": {}, "label": "B&H"}]


def cfg(strategy="SMA_CROSSOVER", parameters=None, name=None, **kw) -> dict:
    return BacktestConfig(**{**COMMON, "strategy": strategy, "parameters": parameters or {}, "name": name, **kw}).model_dump(mode="json")


def n(factory, model) -> int:
    with factory() as s:
        return s.scalar(select(func.count()).select_from(model))


def submit(client, strategies=CANDIDATES, common=None, **extra):
    return client.post("/jobs", json={"kind": "strategy_comparison",
                                      "params": {"name": "três estratégias", "config": common or COMMON,
                                                 "strategies": strategies, **extra}})


def run_study(factory, client, strategies=CANDIDATES):
    r = submit(client, strategies)
    assert r.status_code == 202, r.text
    assert run_pending(factory, "w", max_jobs=1) == 1
    return client.get(f"/jobs/{r.json()['id']}").json()


def rows(factory, bt_id) -> dict:
    out = {}
    with factory() as s:
        for name, model, order in (("ts", BacktestTimeseries, BacktestTimeseries.ts),
                                   ("orders", BacktestOrder, BacktestOrder.exec_ts),
                                   ("trades", BacktestTrade, BacktestTrade.entry_ts),
                                   ("positions", BacktestPosition, BacktestPosition.ts)):
            cols = [c.name for c in model.__table__.columns if c.name not in ("id", "backtest_id")]
            tie = [c for c in model.__table__.primary_key.columns if c.name != "backtest_id"]
            items = s.scalars(select(model).where(model.backtest_id == bt_id).order_by(order, *tie)).all()
            out[name] = [{c: repr(getattr(i, c)) for c in cols} for i in items]    # float reprs: bit-identical
    return out


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in ("id", "created_at", "duration_ms")}


# --- S5a: the endpoint ------------------------------------------------------------------------------------------------

def test_comparison_endpoint_contract(client):
    a = client.post("/backtests", json=cfg()).json()
    b = client.post("/backtests", json=cfg("BUY_AND_HOLD")).json()
    r = client.post("/backtests/comparison", json={"ids": [a["id"], b["id"]]})
    assert r.status_code == 200, r.text
    out = r.json()
    assert set(out) == {"ids", "backtests", "comparability", "common_window", "series", "metrics", "trades", "stability",
                        "note"}
    assert set(out["metrics"]) == {"full", "common_window", "samples", "relative"}
    assert out["ids"] == [a["id"], b["id"]] and [x["id"] for x in out["backtests"]] == out["ids"]
    assert set(out["backtests"][0]) == {"id", "name", "strategy", "parameters", "created_at", "config_hash", "dataset_hash",
                                        "engine_version", "periods_per_year", "window"}
    assert out["backtests"][0]["config_hash"] == a["config_hash"] and out["backtests"][1]["strategy"] == "BUY_AND_HOLD"
    c = out["comparability"]
    assert c["comparable"] is True and c["verdict"] == "comparable", c["reasons"]
    assert c["differences"]["strategy"][:1] == ["strategy"] and c["differences"]["execution"] == []
    dims = {d["key"]: d for d in c["dimensions"]}
    assert dims["period_data"]["status"] == "equal"                       # recorded by new runs: in-period inputs PROVEN equal
    assert set(c["differences"]["data"]) <= {"warmup_history", "dataset"}  # explained by the declared warm-up only
    if dims["dataset"]["status"] == "different":
        assert dims["dataset"]["explained_by"] == ["warmup", "warmup_history"]
    assert out["metrics"]["samples"]["status"] == "ok" and out["metrics"]["relative"] == {"status": "no_benchmark"}
    ts = client.get(f"/backtests/{a['id']}/timeseries").json()
    dates = [row[0] for row in ts["data"]]
    assert out["series"]["dates"] == dates                             # same calendar: the union is the series itself
    eq = [row[ts["columns"].index("equity")] for row in ts["data"]]
    assert out["series"]["equity"][0] == [v / eq[0] for v in eq]
    assert out["series"]["drawdown"][0] == [row[ts["columns"].index("drawdown")] for row in ts["data"]]
    assert out["metrics"]["full"][0]["sharpe"] == a["metrics"]["strategy"]["full"]["sharpe"]
    assert out["metrics"]["common_window"][0]["sharpe"] == a["metrics"]["strategy"]["full"]["sharpe"]
    assert out["trades"][0]["number_of_trades"] == a["metrics"]["strategy"]["full"]["number_of_trades"]
    assert [p["label"] for p in out["stability"]["yearly"]] == ["2020", "2021", "2022"]
    assert [p["label"] for p in out["stability"]["halves"]] == ["H1", "H2"]
    # the older compare endpoint carries the same verdict (additive)
    old = client.post("/backtests/compare", json={"ids": [a["id"], b["id"]]}).json()
    assert old["comparability"] == c and len(old["columns"]) == 2


def test_different_windows_and_costs_are_not_comparable(client):
    a = client.post("/backtests", json=cfg()).json()
    b = client.post("/backtests", json=cfg(start_date="2021-01-04", commission=0.001)).json()
    out = client.post("/backtests/comparison", json={"ids": [a["id"], b["id"]]}).json()
    c = out["comparability"]
    assert c["comparable"] is False and c["verdict"] == "not_comparable"
    assert c["blocking"] == ["window_requested", "costs"]
    assert "window_requested differs (start_date)" in c["reasons"] and "costs differs (commission)" in c["reasons"]
    assert c["differences"]["strategy"] == []                         # never a strategy difference
    assert out["common_window"]["start"].startswith("2021-01-04")
    assert out["series"]["equity"][0][0] == out["series"]["equity"][1][0] == 1.0


def test_comparison_errors(client):
    a = client.post("/backtests", json=cfg()).json()
    assert client.post("/backtests/comparison", json={"ids": [a["id"]]}).status_code == 422
    assert client.post("/backtests/comparison", json={"ids": [a["id"], a["id"]]}).status_code == 422
    assert client.post("/backtests/comparison", json={"ids": [a["id"]] * 11}).status_code == 422
    missing = client.post("/backtests/comparison", json={"ids": [a["id"], "00000000-0000-0000-0000-000000000000"]})
    assert missing.status_code == 404


# --- S5b: the study ---------------------------------------------------------------------------------------------------

def test_each_cell_is_the_standalone_backtest_bit_for_bit(client, factory):
    job = run_study(factory, client)
    assert job["status"] == "succeeded", job
    res = job["result"]
    assert set(res) == {"research_run_id", "backtest_ids", "comparable", "verdict", "knowledge_as_of"}
    assert res["comparable"] is True and res["verdict"] == "comparable"
    assert len(res["backtest_ids"]) == 3
    for cand, bt_id in zip(CANDIDATES, res["backtest_ids"], strict=True):
        cell = client.get(f"/backtests/{bt_id}").json()
        alone = client.post("/backtests", json=cfg(cand["strategy"], cand["parameters"], cand.get("label"))).json()
        assert cell["config_hash"] == alone["config_hash"] and cell["dataset_hash"] == alone["dataset_hash"]
        assert cell["metrics"] == alone["metrics"]
        assert _strip(cell) == _strip(alone)
        ra, rb = rows(factory, bt_id), rows(factory, alone["id"])
        assert len(ra["ts"]) > 100
        for k in ra:
            assert ra[k] == rb[k], (cand["strategy"], k)
    run = client.get(f"/research/{res['research_run_id']}").json()
    assert run["kind"] == "strategy_comparison" and run["name"] == "três estratégias"
    assert run["result"]["backtest_ids"] == res["backtest_ids"]
    assert [c["strategy"] for c in run["result"]["cells"]] == ["SMA_CROSSOVER", "MOMENTUM", "BUY_AND_HOLD"]
    with factory() as s:
        cells = s.scalars(select(ResearchCell).where(ResearchCell.research_run_id == res["research_run_id"])
                          .order_by(ResearchCell.id)).all()
        assert [(c.strategy, c.config_hash) for c in cells] == [(c["strategy"], c["config_hash"]) for c in run["result"]["cells"]]


def test_identical_window_and_conditions_by_construction(client, factory):
    job = run_study(factory, client)
    configs = [client.get(f"/backtests/{i}").json()["config"] for i in job["result"]["backtest_ids"]]
    common = [{k: v for k, v in c.items() if k not in CELL_KEYS} for c in configs]
    assert common[0] == common[1] == common[2]
    assert {(c["start_date"], c["end_date"]) for c in configs} == {("2020-01-02", "2022-12-29")}
    out = client.get(f"/research/{job['result']['research_run_id']}/comparison").json()
    dims = {d["key"]: d for d in out["comparability"]["dimensions"]}
    for key in ("window_requested", "window_actual", "assets", "costs", "currency", "price_basis", "frequency",
                "execution_timing", "execution_rules", "initial_capital", "risk_free", "period_data", "data_evidence",
                "knowledge", "knowledge_instant", "engine_version"):
        assert dims[key]["status"] == "equal", key
    assert out["ids"] == job["result"]["backtest_ids"] and out["research_run_id"] == job["result"]["research_run_id"]
    assert out == {**client.post("/backtests/comparison", json={"ids": out["ids"]}).json(),
                   "research_run_id": out["research_run_id"], "name": "três estratégias", "missing_backtest_ids": [],
                   "missing_note": None}


def test_cells_do_not_depend_on_their_order_or_on_a_previous_run(client, factory):
    first = run_study(factory, client)["result"]["backtest_ids"]
    again = run_study(factory, client)["result"]["backtest_ids"]
    reverse = run_study(factory, client, list(reversed(CANDIDATES)))["result"]["backtest_ids"]
    for i, (x, y, z) in enumerate(zip(first, again, reversed(reverse), strict=True)):
        bx, by, bz = (client.get(f"/backtests/{k}").json() for k in (x, y, z))
        assert bx["config_hash"] == by["config_hash"] == bz["config_hash"], i
        assert bx["dataset_hash"] == by["dataset_hash"] == bz["dataset_hash"], i
        assert bx["metrics"] == by["metrics"] == bz["metrics"], i
        assert rows(factory, x) == rows(factory, y) == rows(factory, z), i


def test_submission_refusals_queue_nothing(client, factory):
    bad = [
        submit(client, common={**COMMON, "strategy": "MOMENTUM"}),                              # per-cell key in config
        submit(client, CANDIDATES[:1]),                                                           # one candidate
        submit(client, [CANDIDATES[0], dict(CANDIDATES[0])]),                                     # repeated candidate
        submit(client, [CANDIDATES[0], {"strategy": "RSI", "parameters": {"oversold": 60, "exit_level": 50}}]),  # params
        submit(client, [CANDIDATES[0], {"strategy": "NO_SUCH"}]),                                 # unknown strategy
        submit(client, common={**COMMON, "end_date": "2019-01-01"}),                              # invalid common config
        submit(client, [*CANDIDATES, *({"strategy": "MOMENTUM", "parameters": {"lookback": 30 + i, "skip": 1}}
                                         for i in range(8))]),                                    # 11 candidates
    ]
    assert [r.status_code for r in bad] == [422] * len(bad), [r.text for r in bad]
    assert "strategies[1] repeats strategies[0]" in bad[2].text and "strategies[1] (RSI)" in bad[3].text
    assert bad[0].json()["detail"][0]["loc"] == ["body", "config", "strategy"]
    assert n(factory, Job) == 0


def test_default_equivalent_candidates_are_duplicates(client, factory):
    """Audit LOW-2: {} and the explicit defaults resolve to the same parameters - the same candidate."""
    from lmf_quant.strategies.registry import build_strategy

    explicit = build_strategy("SMA_CROSSOVER", {}).params.model_dump(mode="json")
    r = submit(client, [{"strategy": "SMA_CROSSOVER", "parameters": {}}, {"strategy": "sma_crossover", "parameters": explicit}])
    assert r.status_code == 422 and "strategies[1] repeats strategies[0]" in r.text
    assert n(factory, Job) == 0


def test_errors_have_the_shape_of_post_backtests_and_blame_the_right_part(client, factory):
    """Audit LOW-3: a common-config error is located under body.config (never candidate 0), a candidate field error under
    body.strategies.i, a strategy parameter error is the same domain error POST /backtests gives, with the candidate named."""
    common_bad = submit(client, common={**COMMON, "commission": -1})
    sync_bad = client.post("/backtests", json={**cfg(), "commission": -1})
    assert common_bad.status_code == sync_bad.status_code == 422
    assert set(common_bad.json()) == set(sync_bad.json()) == {"detail"}
    a, b = common_bad.json()["detail"][0], sync_bad.json()["detail"][0]
    assert a["loc"] == ["body", "config", "commission"] and b["loc"] == ["body", "commission"]
    assert (a["type"], a["msg"]) == (b["type"], b["msg"])
    label_bad = submit(client, [CANDIDATES[0], {"strategy": "BUY_AND_HOLD", "label": "x" * 201}])
    assert label_bad.status_code == 422 and label_bad.json()["detail"][0]["loc"][:3] == ["body", "strategies", 1]
    params_bad = submit(client, [CANDIDATES[0], {"strategy": "RSI", "parameters": {"oversold": 60, "exit_level": 50}}])
    sync_params = client.post("/backtests", json=cfg("RSI", {"oversold": 60, "exit_level": 50}))
    assert set(params_bad.json()) == set(sync_params.json()) and params_bad.json()["error"] == sync_params.json()["error"]
    assert params_bad.json()["detail"] == f"strategies[1] (RSI): {sync_params.json()['detail']}"
    assert n(factory, Job) == 0


def test_the_version_gate_of_every_strategy_applies_at_submit(client, factory):
    for code in ("SMA_CROSSOVER", "MOMENTUM", "BUY_AND_HOLD"):                         # registers each (code, version)
        assert client.post("/backtests", json=cfg(code)).status_code == 201
    with factory() as s:
        s.execute(text("UPDATE strategies SET source_hash = :h WHERE code = 'MOMENTUM'"), {"h": "f" * 64})
        s.commit()
    try:
        r = submit(client)               # MOMENTUM is neither the first candidate nor the first code in sorted order
        assert r.status_code == 422 and r.json()["error"] == "StrategyVersionError", r.text
        assert n(factory, Job) == 0
    finally:
        with factory() as s:
            s.execute(delete(Backtest))
            s.execute(delete(StrategyRecord))
            s.commit()


def test_a_failing_cell_leaves_nothing(client, factory, monkeypatch):
    orig, calls = BacktestRunner.run, []

    def fail_second(self, cfg_, *a, **k):
        calls.append(cfg_.strategy)
        if len(calls) == 2:
            raise RuntimeError("boom in the second cell")
        return orig(self, cfg_, *a, **k)

    monkeypatch.setattr(BacktestRunner, "run", fail_second)
    job = run_study(factory, client)
    assert job["status"] == "failed" and calls == ["SMA_CROSSOVER", "MOMENTUM"]
    assert n(factory, Backtest) == n(factory, BacktestTimeseries) == n(factory, ResearchRun) == n(factory, ResearchCell) == 0


def test_a_failing_persisted_cell_is_named_and_leaves_nothing(client, factory, monkeypatch):
    """Audit LOW-4: a domain failure in the persisted pass names the candidate (text and error_detail.candidate)."""
    from lmf_quant.core.errors import ValidationError as DomainValidationError

    orig, calls = BacktestRunner.run, []

    def fail_fifth(self, cfg_, *a, **k):
        calls.append((cfg_.strategy, k.get("persist", True)))
        if len(calls) == 5:                    # download pass x3, then persisted cell 1, then persisted cell 2
            raise DomainValidationError("synthetic failure")
        return orig(self, cfg_, *a, **k)

    monkeypatch.setattr(BacktestRunner, "run", fail_fifth)
    job = run_study(factory, client)
    assert [p for _, p in calls] == [False, False, False, True, True]
    assert job["status"] == "failed" and job["error"] == "strategies[1] (MOMENTUM): synthetic failure"
    assert job["error_detail"]["candidate"] == {"index": 1, "strategy": "MOMENTUM", "label": None}
    assert job["error_detail"]["error_type"] == "ValidationError" and job["error_detail"]["http_status"] == 422
    assert n(factory, Backtest) == n(factory, ResearchRun) == 0


def test_a_cancel_after_the_cells_leaves_nothing(client, factory, monkeypatch):
    r = submit(client)
    job_id = r.json()["id"]
    orig, calls = BacktestRunner.run, []

    def run_then_cancel(self, *a, **k):
        out = orig(self, *a, **k)
        calls.append(1)
        if len(calls) == 6:                    # after the LAST persisted cell: only the final (fresh) check can see it
            with factory() as s:
                s.execute(text("UPDATE jobs SET cancel_requested = true WHERE id = :i"), {"i": job_id})
                s.commit()
        return out

    monkeypatch.setattr(BacktestRunner, "run", run_then_cancel)
    assert run_pending(factory, "w", max_jobs=1) == 1
    assert client.get(f"/jobs/{job_id}").json()["status"] == "cancelled"
    assert n(factory, Backtest) == n(factory, BacktestTimeseries) == n(factory, ResearchRun) == 0


def test_a_cancel_between_cells_stops_before_the_next_one(client, factory, monkeypatch):
    import time

    r = submit(client)
    job_id = r.json()["id"]
    orig, calls = BacktestRunner.run, []

    def run_then_cancel(self, *a, **k):
        out = orig(self, *a, **k)
        calls.append(1)
        with factory() as s:
            s.execute(text("UPDATE jobs SET cancel_requested = true WHERE id = :i"), {"i": job_id})
            s.commit()
        time.sleep(1.1)                         # the flag is polled at most once per second
        return out

    monkeypatch.setattr(BacktestRunner, "run", run_then_cancel)
    assert run_pending(factory, "w", max_jobs=1) == 1
    assert client.get(f"/jobs/{job_id}").json()["status"] == "cancelled"
    assert calls == [1]
    assert n(factory, Backtest) == n(factory, ResearchRun) == 0


def test_prior_trials_are_not_changed_by_the_study(client, factory):
    base = BacktestConfig.model_validate(cfg())
    with factory() as s:
        before = prior_trials(s, base)
    assert run_study(factory, client)["status"] == "succeeded"
    with factory() as s:
        assert prior_trials(s, base) == before
        assert prior_trials(s, BacktestConfig.model_validate(cfg("MOMENTUM", {"lookback": 120, "skip": 5}))) == before


def test_research_comparison_refuses_another_kind(client, factory):
    with factory() as s:
        run = ResearchRun(kind="sensitivity", name=None, base_config={}, study_params={}, result={},
                          engine_version="x", app_version="x")
        s.add(run)
        s.commit()
        rid = run.id
    assert client.get(f"/research/{rid}/comparison").status_code == 422
    assert client.get("/research/00000000-0000-0000-0000-000000000000/comparison").status_code == 404


def test_a_deleted_backtest_leaves_the_others_compared_and_two_deleted_give_409(client, factory):
    """Audit LOW-5: the study comparison covers the remaining cells and lists the missing ones; with fewer than 2 left: 409."""
    job = run_study(factory, client)
    rid, ids = job["result"]["research_run_id"], job["result"]["backtest_ids"]
    assert client.delete(f"/backtests/{ids[1]}").status_code == 204
    out = client.get(f"/research/{rid}/comparison")
    assert out.status_code == 200
    body = out.json()
    assert body["ids"] == [ids[0], ids[2]] and body["missing_backtest_ids"] == [ids[1]]
    assert body["missing_note"] == "1 of the 3 backtests of this study were deleted; the comparison covers the remaining ones."
    assert client.delete(f"/backtests/{ids[0]}").status_code == 204
    gone = client.get(f"/research/{rid}/comparison")
    assert gone.status_code == 409 and gone.json()["error"] == "StudyBacktestsDeleted"
    assert gone.json()["missing_backtest_ids"] == [ids[0], ids[1]]


# --- audit H1 / H2 on REAL runs (the audit repros, inverted) ---------------------------------------------------------------

def _own_asset(factory, sym: str, bars: pd.DataFrame) -> None:
    with factory() as s:
        prov = repo.get_provider(s, "csv")
        a = Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id,
                  provider_symbol=sym)
        s.add(a)
        s.flush()
        repo.upsert_bars(s, a.id, "1d", prov.id, bars)
        s.commit()


def _upsert(factory, sym: str, bars: pd.DataFrame) -> None:
    with factory() as s:
        a = s.scalar(select(Asset).where(Asset.symbol == sym))
        repo.upsert_bars(s, a.id, "1d", repo.get_provider(s, "csv").id, bars)
        s.commit()


def _drop_assets(factory, syms) -> None:
    with factory() as s:
        s.execute(delete(Backtest))
        s.execute(delete(Asset).where(Asset.symbol.in_(list(syms))))
        s.commit()


def _bars(days, seed, drift=0.0002, vol=0.015) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 50 * np.exp(np.cumsum(rng.normal(drift, vol, len(days))))
    return pd.DataFrame({"open": c * (1 + rng.normal(0, 0.002, len(days))), "high": c * 1.01, "low": c * 0.99,
                         "close": c, "adj_close": c, "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=days)


def test_h1_a_real_in_period_revision_is_not_comparable_even_when_the_strategies_differ(client, factory):
    days = pd.bdate_range("2019-01-01", "2023-06-30", tz="UTC")
    syms = ("SCMRA", "SCMRB")
    bars_a = _bars(days, 11)
    _own_asset(factory, syms[0], bars_a)
    _own_asset(factory, syms[1], _bars(days, 12))
    try:
        common = {"assets": list(syms)}
        sma = client.post("/backtests", json=cfg(parameters={"fast_period": 10, "slow_period": 50}, **common)).json()
        revised = bars_a.copy()
        t = pd.Timestamp("2021-06-15", tz="UTC")
        revised.loc[t, ["close", "adj_close"]] *= 1.004
        _upsert(factory, syms[0], revised.loc[[t]])
        bh = client.post("/backtests", json=cfg("BUY_AND_HOLD", **common)).json()
        c = client.post("/backtests/comparison", json={"ids": [sma["id"], bh["id"]]}).json()["comparability"]
        dims = {d["key"]: d for d in c["dimensions"]}
        assert c["verdict"] == "not_comparable" and c["blocking"] == ["period_data"], c["reasons"]
        assert dims["period_data"]["differing_fields"] == [syms[0]]
        assert dims["dataset"]["explained_by"] == ["period_data"]
        assert dims["data_evidence"]["status"] == "equal"           # counts and extremes could not see it
    finally:
        _drop_assets(factory, syms)


def test_h2_a_real_history_backfill_of_the_same_strategy_is_a_blocking_data_difference(client, factory):
    days = pd.bdate_range("2019-01-01", "2023-06-30", tz="UTC")
    sym = "SCMRC"
    full = _bars(days, 21, drift=0.002, vol=0.004)
    cut = pd.Timestamp("2019-12-02", tz="UTC")
    _own_asset(factory, sym, full[full.index >= cut])
    try:
        c = cfg(parameters={"fast_period": 10, "slow_period": 50}, assets=[sym])
        short = client.post("/backtests", json=c).json()
        _upsert(factory, sym, full[full.index < cut])
        longer = client.post("/backtests", json=c).json()
        out = client.post("/backtests/comparison", json={"ids": [short["id"], longer["id"]]}).json()
        comp = out["comparability"]
        assert comp["differences"]["strategy"] == []                  # never a strategy difference
        assert comp["blocking"] == ["warmup_history"] and comp["verdict"] == "not_comparable", comp["reasons"]
        loaded = next(d for d in comp["dimensions"] if d["key"] == "warmup_history")["values"]
        assert loaded[0] < 50 <= loaded[1]
    finally:
        _drop_assets(factory, [sym])
