"""B4.1.5: REAL payload fixtures of the comparison API (the UI's contract tests read them) and the guard that keeps them true.

Every fixture is what the API returns through FastAPI's TestClient over a synthetic CSV world (no hand-written JSON), then
NORMALIZED (``normalize``) so that it is deterministic:

* every UUID (backtest, study, job ids), also inside strings (``reasons``), becomes ``<id-N>`` - N = order of first appearance
  in a depth-first walk of that fixture (dict order as served);
* the values of the wall-clock keys ``created_at``, ``started_at``, ``finished_at``, ``heartbeat_at``, ``knowledge_as_of`` and
  ``duration_ms`` become ``"<key>"`` (null stays null);
* in a comparability dimension: ``knowledge_instant`` values become ``"<knowledge_as_of>"`` (null stays null) and the
  ``data_evidence`` digests become ``"<digest>"`` (the evidence includes the database's listing ids).

Error responses are stored as ``{"status_code": N, "body": <body>}``; every other fixture is the response body itself.

Canonical copy: ``backend/tests/fixtures/comparison/*.json`` (mounted in the test runners). The UI copy,
``frontend/src/lib/__fixtures__/comparison/*.json``, is written by the same host script and must be byte-identical (checked here
whenever that directory is visible to the test process; the isolated runners do not mount the frontend). Regenerate:
``test_print_comparison_fixtures`` (runs only when named) prints them between markers; ``backend/tools/fixtures/b412cmp/write_fixtures.py`` writes
both copies."""

from __future__ import annotations

import json
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.orm.attributes import flag_modified

from lmf_quant.api import main as api_main
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.errors import ValidationError as DomainValidationError
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, Backtest, DataProvider, DatasetSnapshot, Job, ResearchRun, StrategyRecord
from lmf_quant.database.session import get_session
from lmf_quant.jobs.worker import run_pending

pytestmark = pytest.mark.integration

A, B, BEN = "FXCMA", "FXCMB", "FXCMI"           # two traded listings and an asset benchmark (synthetic CSV world)
HERE = Path(__file__).resolve()
BACKEND_DIR = HERE.parents[1] / "fixtures" / "comparison"
FRONTEND_DIR = HERE.parents[3] / "frontend" / "src" / "lib" / "__fixtures__" / "comparison"
MARK_BEGIN, MARK_END = "===COMPARISON_FIXTURE ", "===END_COMPARISON_FIXTURE==="
NAMES = (
    "comparison_comparable", "comparison_caveat_no_period_data", "comparison_not_comparable",
    "comparison_no_benchmark_samples_differ", "study_comparison", "study_comparison_after_delete", "study_comparison_409",
    "job_downloading", "job_backtest", "job_succeeded", "job_failed_candidate", "job_422_common_config",
    "job_422_candidate_field", "job_422_duplicate", "job_422_unknown_strategy", "research_list_row")

# --- normalization --------------------------------------------------------------------------------------------------------

UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
VOLATILE_KEYS = ("created_at", "started_at", "finished_at", "heartbeat_at", "knowledge_as_of", "duration_ms")


def normalize(payload):
    ids: dict[str, str] = {}

    def sub(text: str) -> str:
        return UUID_RE.sub(lambda m: ids.setdefault(m.group(0), f"<id-{len(ids) + 1}>"), text)

    def walk(o):
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                if k in VOLATILE_KEYS and v is not None:
                    out[k] = f"<{k}>"
                else:
                    out[k] = walk(v)
            if out.get("key") == "knowledge_instant" and isinstance(out.get("values"), list):
                out["values"] = [None if v is None else "<knowledge_as_of>" for v in out["values"]]
            if out.get("key") == "data_evidence" and isinstance(out.get("values"), list):
                out["values"] = [v if not isinstance(v, dict) else {**v, "digest": "<digest>"} for v in out["values"]]
            return out
        if isinstance(o, list):
            return [walk(v) for v in o]
        if isinstance(o, str):
            return sub(o)
        return o

    return walk(payload)


def dumps(payload) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


# --- world ----------------------------------------------------------------------------------------------------------------

def _bars(days: pd.DatetimeIndex, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 50 * np.exp(np.cumsum(rng.normal(0.0003, 0.014, len(days))))
    return pd.DataFrame({"open": c * (1 + rng.normal(0, 0.002, len(days))), "high": c * 1.01, "low": c * 0.99,
                         "close": c, "adj_close": c, "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=days)


DAYS = pd.bdate_range("2019-01-01", "2022-06-30", tz="UTC")
BARS = {A: _bars(DAYS, 501), B: _bars(DAYS, 502), BEN: _bars(DAYS, 503)}
REVISED_BAR = pd.Timestamp("2021-03-15", tz="UTC")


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
            a = Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id,
                      provider_symbol=sym)
            s.add(a)
            s.flush()
            repo.upsert_bars(s, a.id, "1d", prov.id, bars)
        s.commit()
    release = shared_seed("test_comparison_fixtures: FXCM csv world", request)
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


@asynccontextmanager
async def _no_lifespan(app):
    yield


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


COMMON = {"assets": [A, B], "start_date": "2020-07-01", "end_date": "2021-12-30", "initial_capital": 100_000.0,
          "commission": 0.0005, "slippage": 0.0005, "risk_free": 0.0, "fractional_shares": True, "benchmark": BEN,
          "out_of_sample_start": "2021-07-01"}
CANDIDATES = [{"strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 50}, "label": "SMA 10/50"},
              {"strategy": "MOMENTUM", "parameters": {"lookback": 60, "skip": 5}},
              {"strategy": "BUY_AND_HOLD", "parameters": {}, "label": "B&H"}]


def _cfg(c: dict, **kw) -> dict:
    return BacktestConfig(**{**COMMON, "strategy": c["strategy"], "parameters": c["parameters"], "name": c.get("label"),
                             **kw}).model_dump(mode="json")


def _run(client, c: dict, **kw) -> str:
    r = client.post("/backtests", json=_cfg(c, **kw))
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _compare(client, ids) -> dict:
    r = client.post("/backtests/comparison", json={"ids": ids})
    assert r.status_code == 200, r.text
    return r.json()


def _set_close(factory, sym: str, ts: pd.Timestamp, close: float) -> None:
    with factory() as s:
        a = s.scalar(select(Asset).where(Asset.symbol == sym))
        bar = BARS[sym].loc[[ts]].copy()
        bar["close"] = bar["adj_close"] = close
        repo.upsert_bars(s, a.id, "1d", a.provider_id, bar)
        s.commit()


def _error(r) -> dict:
    return {"status_code": r.status_code, "body": r.json()}


def generate(factory, client, monkeypatch) -> dict[str, object]:
    """Every fixture, as served (before normalization). The order of the steps is part of the fixtures."""
    out: dict[str, object] = {}
    # (1) three comparable runs: period_data equal, benchmark present, the same sample cut
    ids = [_run(client, c) for c in CANDIDATES]
    out["comparison_comparable"] = cmp1 = _compare(client, ids)
    assert cmp1["comparability"]["verdict"] == "comparable", cmp1["comparability"]["reasons"]
    assert cmp1["metrics"]["relative"]["status"] == cmp1["metrics"]["samples"]["status"] == "ok"
    # (2) the same, one run as recorded before B4.1.5 (no period_data: its data_snapshot without the block)
    with factory() as s:
        bt = s.get(Backtest, ids[2])
        snap = dict(bt.data_snapshot)
        snap.pop("period_data")
        bt.data_snapshot = snap
        flag_modified(bt, "data_snapshot")
        s.commit()
    out["comparison_caveat_no_period_data"] = cmp2 = _compare(client, ids)
    assert cmp2["comparability"]["verdict"] == "comparable_with_caveats"
    # (3) not comparable: other costs AND an in-period revision of one close of A
    x = _run(client, CANDIDATES[0])
    _set_close(factory, A, REVISED_BAR, float(BARS[A].loc[REVISED_BAR, "close"]) * 1.004)
    try:
        y = _run(client, CANDIDATES[0], commission=0.001)
    finally:
        _set_close(factory, A, REVISED_BAR, float(BARS[A].loc[REVISED_BAR, "close"]))
    out["comparison_not_comparable"] = cmp3 = _compare(client, [x, y])
    assert cmp3["comparability"]["blocking"] == ["costs", "period_data"], cmp3["comparability"]["reasons"]
    # (4) no benchmark, different sample cuts
    p = _run(client, CANDIDATES[0], benchmark=None, out_of_sample_start="2021-04-01")
    q = _run(client, CANDIDATES[2], benchmark=None)
    out["comparison_no_benchmark_samples_differ"] = cmp4 = _compare(client, [p, q])
    assert cmp4["metrics"]["relative"] == {"status": "no_benchmark"}
    assert cmp4["metrics"]["samples"]["status"] == "not_comparable"
    # (5) + (6) a strategy_comparison study through the job queue, with the job body seen at each pass
    common = {k: v for k, v in COMMON.items()}
    sub = client.post("/jobs", json={"kind": "strategy_comparison", "name": "três estratégias",
                                     "params": {"name": "três estratégias", "config": common, "strategies": CANDIDATES}})
    assert sub.status_code == 202, sub.text
    job_id = sub.json()["id"]
    seen: dict[str, object] = {}
    orig = BacktestRunner.run

    def watch(self, cfg, *a, **k):
        key = "job_backtest" if k.get("persist", True) else "job_downloading"
        if key not in seen:
            seen[key] = client.get(f"/jobs/{job_id}").json()
        return orig(self, cfg, *a, **k)

    monkeypatch.setattr(BacktestRunner, "run", watch)
    assert run_pending(factory, "w", max_jobs=1) == 1
    monkeypatch.setattr(BacktestRunner, "run", orig)
    out["job_downloading"], out["job_backtest"] = seen["job_downloading"], seen["job_backtest"]
    out["job_succeeded"] = job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "succeeded", job
    rid, bt_ids = job["result"]["research_run_id"], job["result"]["backtest_ids"]
    out["study_comparison"] = client.get(f"/research/{rid}/comparison").json()
    out["research_list_row"] = [r for r in client.get("/research?kind=strategy_comparison").json() if r["id"] == rid][0]
    assert client.delete(f"/backtests/{bt_ids[1]}").status_code == 204
    out["study_comparison_after_delete"] = client.get(f"/research/{rid}/comparison").json()
    assert client.delete(f"/backtests/{bt_ids[0]}").status_code == 204
    gone = client.get(f"/research/{rid}/comparison")
    assert gone.status_code == 409
    out["study_comparison_409"] = _error(gone)
    # a study whose second PERSISTED cell fails with a domain error (download pass x3, then persisted cells)
    calls = []

    def fail_fifth(self, cfg, *a, **k):
        calls.append(1)
        if len(calls) == 5:
            raise DomainValidationError("synthetic failure")
        return orig(self, cfg, *a, **k)

    sub = client.post("/jobs", json={"kind": "strategy_comparison", "params": {"config": common, "strategies": CANDIDATES}})
    monkeypatch.setattr(BacktestRunner, "run", fail_fifth)
    assert run_pending(factory, "w", max_jobs=1) == 1
    monkeypatch.setattr(BacktestRunner, "run", orig)
    out["job_failed_candidate"] = failed = client.get(f"/jobs/{sub.json()['id']}").json()
    assert failed["status"] == "failed" and failed["error_detail"]["candidate"]["index"] == 1
    # submission refusals (nothing queued)
    post = lambda params: client.post("/jobs", json={"kind": "strategy_comparison", "params": params})   # noqa: E731
    out["job_422_common_config"] = _error(post({"config": {**common, "commission": -1}, "strategies": CANDIDATES}))
    out["job_422_candidate_field"] = _error(post({"config": common, "strategies": [CANDIDATES[0],
                                                                                    {"strategy": "BUY_AND_HOLD", "label": "x" * 201}]}))
    out["job_422_duplicate"] = _error(post({"config": common, "strategies": [CANDIDATES[0], dict(CANDIDATES[0])]}))
    out["job_422_unknown_strategy"] = _error(post({"config": common, "strategies": [CANDIDATES[0], {"strategy": "NO_SUCH"}]}))
    assert all(out[k]["status_code"] == 422 for k in NAMES if k.startswith("job_422"))
    assert set(out) == set(NAMES)
    return out


def test_committed_fixtures_are_what_the_api_returns(factory, client, monkeypatch):
    produced = {k: normalize(v) for k, v in generate(factory, client, monkeypatch).items()}
    missing = [k for k in NAMES if not (BACKEND_DIR / f"{k}.json").is_file()]
    assert not missing, f"fixtures missing in {BACKEND_DIR}: {missing} (regenerate: see the module docstring)"
    for k in NAMES:
        committed = json.loads((BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8"))
        assert produced[k] == committed, f"{k}.json is stale: the API now returns something else (regenerate)"
        assert (BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8") == dumps(produced[k]), f"{k}.json is not canonical"
    if FRONTEND_DIR.is_dir():           # the UI copy must be byte-identical (visible only where the frontend is mounted)
        for k in NAMES:
            assert (FRONTEND_DIR / f"{k}.json").read_bytes() == (BACKEND_DIR / f"{k}.json").read_bytes(), k


def test_normalization_is_deterministic_and_complete():
    a = {"id": "0a1b2c3d-0000-4000-8000-000000000001", "ids": ["0a1b2c3d-0000-4000-8000-000000000001",
                                                               "0a1b2c3d-0000-4000-8000-000000000002"],
         "reasons": ["dataset not recorded by backtest(s) 0a1b2c3d-0000-4000-8000-000000000002"],
         "created_at": "2026-11-18T00:00:00+00:00", "finished_at": None, "duration_ms": 12,
         "dimensions": [{"key": "knowledge_instant", "values": ["2026-11-18T00:00:00+00:00", None]},
                        {"key": "data_evidence", "values": [{"assets": 2, "digest": "abc"}, None]}]}
    n = normalize(a)
    assert n == {"id": "<id-1>", "ids": ["<id-1>", "<id-2>"], "reasons": ["dataset not recorded by backtest(s) <id-2>"],
                 "created_at": "<created_at>", "finished_at": None, "duration_ms": "<duration_ms>",
                 "dimensions": [{"key": "knowledge_instant", "values": ["<knowledge_as_of>", None]},
                                {"key": "data_evidence", "values": [{"assets": 2, "digest": "<digest>"}, None]}]}
    assert normalize(n) == n


@pytest.mark.skipif(not any("test_print_comparison_fixtures" in a for a in sys.argv),
                    reason="prints the fixtures for the host script; runs only when named")
def test_print_comparison_fixtures(factory, client, monkeypatch, capsys):
    produced = generate(factory, client, monkeypatch)
    with capsys.disabled():
        for k in NAMES:
            sys.stdout.write(f"\n{MARK_BEGIN}{k}===\n{dumps(normalize(produced[k]))}{MARK_END}\n")
        sys.stdout.flush()
