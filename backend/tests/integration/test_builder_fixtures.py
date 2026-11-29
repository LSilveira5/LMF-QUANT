"""B4.1.3b: REAL payload fixtures of the Builder's API (the UI's contract tests read them) and the guard that keeps them true.

Every fixture is what the API returns through FastAPI's TestClient (no hand-written JSON): the indicator catalog, the
validation of a tree (ok / with warnings / with errors by path / ok with every exit kind / an invalid exits block / not a
tree), every ``/strategy-definitions`` response, the 422 / 404 bodies, and the RULE_BUILDER backtest jobs with their
backtests (one with an exits block and its ``data_snapshot.strategy.exit_reasons``, B4.1.4), over a synthetic CSV world. Then NORMALIZED (``normalize``) so that it is deterministic:

* every UUID (backtest, job ids), also inside strings, becomes ``<id-N>`` and every library ``key`` (32 hex characters) becomes
  ``<key-N>`` - N = order of first appearance in a depth-first walk of that fixture (dict order as served); a key is a different
  random value in every run, so the UI must not hard-code it;
* the values of the wall-clock keys ``created_at``, ``started_at``, ``finished_at``, ``heartbeat_at``, ``knowledge_as_of`` and
  ``duration_ms`` become ``"<key>"`` (null stays null); the backtest's ``dataset_hash`` (it covers the database's listing ids)
  becomes ``"<dataset_hash>"``.

Error responses are stored as ``{"status_code": N, "body": <body>}``; every other fixture is the response body itself.

Canonical copy: ``backend/tests/fixtures/builder/*.json`` (mounted in the test runners). The UI copy,
``frontend/src/lib/__fixtures__/builder/*.json``, is written by the same host script and must be byte-identical (checked here
whenever that directory is visible to the test process; the isolated runners do not mount the frontend). Regenerate:
``test_print_builder_fixtures`` (runs only when named) prints them between markers; ``backend/tools/fixtures/b413b/write_fixtures.py`` writes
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
from sqlalchemy import delete
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import main as api_main
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, Backtest, DataProvider, DatasetSnapshot, Job, ResearchRun, StrategyRecord
from lmf_quant.database.session import get_session
from lmf_quant.jobs.worker import run_pending
from tests import rules_trees as rt

pytestmark = pytest.mark.integration

A, B = "BLDA", "BLDB"
HERE = Path(__file__).resolve()
BACKEND_DIR = HERE.parents[1] / "fixtures" / "builder"
FRONTEND_DIR = HERE.parents[3] / "frontend" / "src" / "lib" / "__fixtures__" / "builder"
MARK_BEGIN, MARK_END = "===BUILDER_FIXTURE ", "===END_BUILDER_FIXTURE==="
NAMES = (
    "indicators_catalog",
    "validate_ok", "validate_warnings", "validate_errors", "validate_errors_schema", "validate_ok_exits",
    "validate_errors_exits", "validate_not_a_tree",
    "strategy_definitions_empty", "strategy_definition_created", "strategy_definitions_list", "strategy_definitions_list_all",
    "strategy_definition_history", "strategy_definition_version_1", "strategy_definition_version_2",
    "strategy_definition_new_version_201", "strategy_definition_new_version_200", "strategy_definition_archived",
    "strategy_definition_unarchived", "strategy_definitions_by_hash", "strategy_definitions_by_hash_empty",
    "create_422_rule_errors", "create_422_exits_errors", "create_422_name", "create_422_body", "version_422_rule_errors",
    "version_422_parent", "error_404_unknown_key", "error_404_unknown_version",
    "job_422_rule_errors", "job_422_grid", "job_backtest_succeeded", "backtest_rule_builder",
    "job_backtest_exits_succeeded", "backtest_rule_builder_exits")

# --- normalization --------------------------------------------------------------------------------------------------------

UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
KEY_RE = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")
VOLATILE_KEYS = ("created_at", "started_at", "finished_at", "heartbeat_at", "knowledge_as_of", "duration_ms")
OPAQUE_KEYS = ("dataset_hash", "listing_id")   # listing_id: a DB sequence value, depends on what ran before


def normalize(payload):
    ids: dict[str, str] = {}
    keys: dict[str, str] = {}

    def sub(text: str) -> str:
        text = UUID_RE.sub(lambda m: ids.setdefault(m.group(0), f"<id-{len(ids) + 1}>"), text)
        return KEY_RE.sub(lambda m: keys.setdefault(m.group(0), f"<key-{len(keys) + 1}>"), text)

    def walk(o):
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                if k in VOLATILE_KEYS and v is not None:
                    out[k] = f"<{k}>"
                elif k in OPAQUE_KEYS and v is not None:
                    out[k] = f"<{k}>"
                else:
                    out[k] = walk(v)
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

DAYS = pd.bdate_range("2019-01-01", "2022-12-31", tz="UTC")


def _bars(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 40 * np.exp(np.cumsum(rng.normal(0.0002, 0.018, len(DAYS))) + 0.25 * np.sin(np.arange(len(DAYS)) / 45))
    return pd.DataFrame({"open": c * (1 + rng.normal(0, 0.003, len(DAYS))), "high": c * 1.012, "low": c * 0.988, "close": c,
                         "adj_close": c, "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=DAYS)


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
        for k, sym in enumerate((A, B)):
            a = Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id, provider_symbol=sym)
            s.add(a)
            s.flush()
            repo.upsert_bars(s, a.id, "1d", prov.id, _bars(1413 + k))
        s.commit()
    release = shared_seed("test_builder_fixtures: BLD csv world", request)
    yield f
    release()
    with f() as s:
        s.execute(delete(Job))
        s.execute(delete(ResearchRun))
        s.execute(delete(Backtest))
        s.execute(delete(DatasetSnapshot))
        s.execute(delete(Asset).where(Asset.symbol.in_([A, B])))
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


# --- trees ----------------------------------------------------------------------------------------------------------------

def sma_cross():
    return rt.sma_cross_tree()                      # two free parameters, no warnings


def price_vs_constant():
    return rt.tree(rt.cmp(rt.price("close"), ">", rt.const(20, "price")),
                   rt.cmp(rt.ind("RSI", period=14), ">", rt.const(70)))    # a price constant: scale_dependent_constant


def with_errors():
    t = sma_cross()
    t["entry"]["left"]["code"] = "NOPE"
    t["entry"]["right"]["params"]["period"] = 0
    t["exit"]["left"]["params"]["period"] = "$undeclared"
    return t


def with_schema_error():
    t = sma_cross()
    t["sizing"]["max_positions"] = -3
    return t


def with_exits():
    """B4.1.4: every exit kind once (RULE_BUILDER 1.1.0 runs them), a free parameter inside the block."""
    return rt.tree(rt.cmp(rt.ind("SMA", period=5), ">", rt.ind("SMA", period=20)), None,
                   parameters={"stop": rt.float_param(0.05, 0.02, 0.15)},
                   exits=[rt.stop_loss("$stop"), rt.atr_stop(14, 3, True), rt.trailing_stop(0.1), rt.take_profit(0.25),
                          rt.time_stop(60), rt.reversal()])


def with_exit_errors():
    """An invalid exits block: out of order, a repeated kind, a fraction outside (0, 1) and a free parameter whose range
    the slot cannot take."""
    t = rt.tree(rt.cmp(rt.ind("SMA", period=5), ">", rt.ind("SMA", period=20)), None,
                parameters={"stop": rt.float_param(0.5, 0.1, 1.5)},
                exits=[rt.time_stop(10), rt.stop_loss("$stop"), rt.time_stop(20)])
    return t


def with_exit_schema_error():
    return rt.tree(rt.cmp(rt.ind("SMA", period=5), ">", rt.ind("SMA", period=20)), None,
                   exits=[rt.stop_loss(1.5)])


def rsi_band():
    return rt.tree(rt.cmp(rt.ind("RSI", period=14), "<", rt.const("$low")), rt.cmp(rt.ind("RSI", period=14), ">", rt.const(60)),
                   parameters={"low": rt.float_param(35.0, 20.0, 45.0)}, sizing=rt.equal_weight(max_positions=2), rebalance="W")


RUN_TREE = rt.tree(rt.cmp(rt.ind("SMA", period="$fast"), "crosses_above", rt.ind("SMA", period=40)),
                   rt.cmp(rt.ind("SMA", period="$fast"), "crosses_below", rt.ind("SMA", period=40)),
                   parameters={"fast": rt.int_param(10, 3, 30)}, sizing=rt.equal_weight(max_positions=2))
EXITS_RUN_TREE = rt.tree(rt.cmp(rt.ind("SMA", period=10), "crosses_above", rt.ind("SMA", period=40)),
                         rt.cmp(rt.ind("SMA", period=10), "crosses_below", rt.ind("SMA", period=40)),
                         parameters={"stop": rt.float_param(0.04, 0.02, 0.15)},
                         exits=[rt.stop_loss("$stop"), rt.trailing_stop(0.08), rt.time_stop(30)],
                         sizing=rt.equal_weight(max_positions=2))
COMMON = {"assets": [A, B], "start_date": "2020-01-02", "end_date": "2021-12-30", "initial_capital": 100_000.0,
          "commission": 0.0005, "slippage": 0.0005, "risk_free": 0.0, "fractional_shares": True}
UNKNOWN_KEY = "f" * 32
LIB = "/strategy-definitions"


def _error(r) -> dict:
    return {"status_code": r.status_code, "body": r.json()}


def _ok(r, code=200):
    assert r.status_code == code, r.text
    return r.json()


def generate(factory, client) -> dict[str, object]:
    """Every fixture, as served (before normalization). The order of the steps is part of the fixtures."""
    out: dict[str, object] = {}
    out["indicators_catalog"] = _ok(client.get("/indicators"))
    # validation (read-only)
    out["validate_ok"] = v = _ok(client.post("/strategies/rules/validate", json=sma_cross()))
    assert v["ok"] and not v["warnings"] and v["free_parameters"]
    out["validate_warnings"] = v = _ok(client.post("/strategies/rules/validate", json=price_vs_constant()))
    assert v["ok"] and v["warnings"]
    out["validate_errors"] = v = _ok(client.post("/strategies/rules/validate", json=with_errors()))
    assert not v["ok"] and len({e["path"] for e in v["errors"]}) >= 3
    out["validate_errors_schema"] = v = _ok(client.post("/strategies/rules/validate", json=with_schema_error()))
    assert not v["ok"] and v["errors"][0]["path"] == "sizing.max_positions"
    out["validate_ok_exits"] = v = _ok(client.post("/strategies/rules/validate", json=with_exits()))
    assert v["ok"] and len(v["canonical"]["exits"]) == 6 and v["warmup"] == 19      # ATR(14): 14 < SMA(20): 19
    assert {w["code"] for w in v["warnings"]} == {"additive_exit_fraction"}
    out["validate_errors_exits"] = v = _ok(client.post("/strategies/rules/validate", json=with_exit_errors()))
    assert not v["ok"] and {e["code"] for e in v["errors"]} >= {"exits_order", "duplicate_exit", "param_bounds"}
    out["validate_not_a_tree"] = v = _ok(client.post("/strategies/rules/validate", json=[]))
    assert not v["ok"] and v["errors"][0]["path"] == ""
    # the library
    out["strategy_definitions_empty"] = _ok(client.get(LIB))
    assert out["strategy_definitions_empty"] == []
    out["strategy_definition_created"] = a1 = _ok(client.post(LIB, json={"name": "Cruzamento de médias",
                                                                          "description": "SMA rápida cruza a lenta",
                                                                          "tree": sma_cross()}), 201)
    b1 = _ok(client.post(LIB, json={"name": "IFR com banda", "description": "", "tree": rsi_band()}), 201)
    c1 = _ok(client.post(LIB, json={"name": "Preço acima de 20", "description": "com aviso", "tree": price_vs_constant()}), 201)
    out["strategy_definition_new_version_201"] = a2 = _ok(client.post(f"{LIB}/{a1['key']}/versions", json={
        "name": "Cruzamento de médias", "description": "SMA rápida cruza a lenta (curta 5)",
        "tree": {**sma_cross(), "parameters": {**sma_cross()["parameters"], "fast": rt.int_param(5, 2, 50)}},
        "parent_version": 1}), 201)
    assert a2["version"] == 2 and a2["parent_version"] == 1
    out["strategy_definition_new_version_200"] = same = _ok(client.post(f"{LIB}/{a1['key']}/versions", json={
        "name": a2["name"], "description": a2["description"], "tree": a2["tree"], "parent_version": 2}), 200)
    assert same == a2
    out["strategy_definitions_list"] = _ok(client.get(LIB, params={"include_archived": "false"}))
    assert [x["key"] for x in out["strategy_definitions_list"]] == [a1["key"], c1["key"], b1["key"]]
    out["strategy_definition_history"] = _ok(client.get(f"{LIB}/{a1['key']}"))
    out["strategy_definition_version_1"] = _ok(client.get(f"{LIB}/{a1['key']}/versions/1"))
    out["strategy_definition_version_2"] = _ok(client.get(f"{LIB}/{a1['key']}/versions/2"))
    out["strategy_definitions_by_hash"] = _ok(client.get(f"{LIB}/by-hash/{c1['definition_hash']}"))
    assert out["strategy_definitions_by_hash"] == [{"key": c1["key"], "version": 1, "name": "Preço acima de 20"}]
    out["strategy_definitions_by_hash_empty"] = _ok(client.get(f"{LIB}/by-hash/{'0' * 64}"))
    out["strategy_definition_archived"] = s = _ok(client.post(f"{LIB}/{b1['key']}/archive"))
    assert s["archived"] is True
    out["strategy_definitions_list_all"] = _ok(client.get(LIB, params={"include_archived": "true"}))
    assert len(out["strategy_definitions_list_all"]) == 3
    assert [x["key"] for x in _ok(client.get(LIB))] == [a1["key"], c1["key"]]
    out["strategy_definition_unarchived"] = s = _ok(client.post(f"{LIB}/{b1['key']}/unarchive"))
    assert s["archived"] is False
    # refusals
    out["create_422_rule_errors"] = _error(client.post(LIB, json={"name": "x", "tree": with_errors()}))
    out["create_422_exits_errors"] = _error(client.post(LIB, json={"name": "x", "tree": with_exit_schema_error()}))
    assert out["create_422_exits_errors"]["body"]["rule_errors"][0]["path"] == "exits[0].fraction"
    out["create_422_name"] = _error(client.post(LIB, json={"name": "   ", "tree": sma_cross()}))
    out["create_422_body"] = _error(client.post(LIB, json={"tree": sma_cross()}))
    out["version_422_rule_errors"] = _error(client.post(f"{LIB}/{a1['key']}/versions", json={"tree": with_errors()}))
    out["version_422_parent"] = _error(client.post(f"{LIB}/{a1['key']}/versions", json={"tree": rsi_band(), "parent_version": 9}))
    out["error_404_unknown_key"] = _error(client.get(f"{LIB}/{UNKNOWN_KEY}"))
    out["error_404_unknown_version"] = _error(client.get(f"{LIB}/{a1['key']}/versions/9"))
    assert all(out[k]["status_code"] == 422 for k in NAMES if k.startswith(("create_422", "version_422")))
    assert all(out[k]["status_code"] == 404 for k in NAMES if k.startswith("error_404"))
    # the 422 of the run paths (B4.1.3a), as the editor's "Testar" sees them
    bad_cfg = {**COMMON, "strategy": "RULE_BUILDER", "parameters": with_errors()}
    out["job_422_rule_errors"] = _error(client.post("/jobs", json={"kind": "backtest", "params": bad_cfg}))
    grid_cfg = {**COMMON, "strategy": "RULE_BUILDER", "parameters": RUN_TREE}
    out["job_422_grid"] = _error(client.post("/jobs", json={"kind": "sensitivity", "params": {
        "config": grid_cfg, "grid": {"$fast": [5, 10, 99], "$nope": [1]}}}))
    assert out["job_422_rule_errors"]["status_code"] == out["job_422_grid"]["status_code"] == 422
    # a RULE_BUILDER backtest through the job queue, and its backtest
    sub = client.post("/jobs", json={"kind": "backtest", "name": "Cruzamento rápido",
                                     "params": {**COMMON, "strategy": "RULE_BUILDER", "parameters": RUN_TREE}})
    assert sub.status_code == 202, sub.text
    assert run_pending(factory, "w", max_jobs=1) == 1
    out["job_backtest_succeeded"] = job = _ok(client.get(f"/jobs/{sub.json()['id']}"))
    assert job["status"] == "succeeded", job
    out["backtest_rule_builder"] = bt = _ok(client.get(f"/backtests/{job['result']['backtest_id']}"))
    assert bt["strategy"] == "RULE_BUILDER" and bt["data_snapshot"]["strategy"]["definition_hash"]
    # B4.1.4: a RULE_BUILDER backtest with an exits block, and its exit reasons (data_snapshot.strategy.exit_reasons)
    sub = client.post("/jobs", json={"kind": "backtest", "name": "Cruzamento com stops",
                                     "params": {**COMMON, "strategy": "RULE_BUILDER", "parameters": EXITS_RUN_TREE}})
    assert sub.status_code == 202, sub.text
    assert run_pending(factory, "w", max_jobs=1) == 1
    out["job_backtest_exits_succeeded"] = job = _ok(client.get(f"/jobs/{sub.json()['id']}"))
    assert job["status"] == "succeeded", job
    out["backtest_rule_builder_exits"] = bt = _ok(client.get(f"/backtests/{job['result']['backtest_id']}"))
    counts = bt["data_snapshot"]["strategy"]["exit_reasons"]["counts"]
    assert sum(counts[k] for k in ("stop_loss", "trailing_stop", "time_stop")) > 0 and counts["condition"] > 0, counts
    return out


def test_committed_fixtures_are_what_the_api_returns(factory, client):
    produced = {k: normalize(v) for k, v in generate(factory, client).items()}
    assert set(produced) == set(NAMES)
    missing = [k for k in NAMES if not (BACKEND_DIR / f"{k}.json").is_file()]
    assert not missing, f"fixtures missing in {BACKEND_DIR}: {missing} (regenerate: see the module docstring)"
    for k in NAMES:
        committed = json.loads((BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8"))
        assert produced[k] == committed, f"{k}.json is stale: the API now returns something else (regenerate)"
        assert (BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8") == dumps(produced[k]), f"{k}.json is not canonical"
    extra = sorted(p.name for p in BACKEND_DIR.glob("*.json") if p.stem not in NAMES)
    assert not extra, f"fixtures nobody generates: {extra}"
    if FRONTEND_DIR.is_dir():           # the UI copy must be byte-identical (visible only where the frontend is mounted)
        for k in NAMES:
            assert (FRONTEND_DIR / f"{k}.json").read_bytes() == (BACKEND_DIR / f"{k}.json").read_bytes(), k
        assert sorted(p.name for p in FRONTEND_DIR.glob("*.json")) == sorted(f"{k}.json" for k in NAMES)


def test_the_fixtures_show_the_contract(factory, client):
    """What the UI relies on, read from the real payloads (not from the contract text)."""
    f = {k: normalize(v) for k, v in generate(factory, client).items()}
    assert [k for k in f["strategy_definition_history"]["versions"][0]] == ["version", "name", "description", "definition_hash",
                                                                            "created_at", "parent_version"]
    assert [v["version"] for v in f["strategy_definition_history"]["versions"]] == [2, 1]          # latest first
    assert f["create_422_rule_errors"]["body"]["location"] == "tree"
    assert f["job_422_rule_errors"]["body"]["location"] == "parameters"
    assert f["job_422_grid"]["body"]["location"] == "grid"
    assert f["strategy_definition_created"]["key"] == "<key-1>" and f["error_404_unknown_key"]["body"]["detail"].count("<key-1>") == 1
    assert (f["backtest_rule_builder"]["data_snapshot"]["strategy"]["definition_hash"]
            == definition_hash_of(f["backtest_rule_builder"]["config"]["parameters"]))


def definition_hash_of(tree) -> str:
    from lmf_quant.strategies.rules.canonical import definition_hash

    return definition_hash(tree)


def test_normalization_is_deterministic_and_complete():
    k1, k2 = "a" * 32, "b" * 32
    a = {"key": k1, "other": k2, "again": [k1], "hash": "c" * 64, "id": "0a1b2c3d-0000-4000-8000-000000000001",
         "msg": f"strategy '{k1}' of 0a1b2c3d-0000-4000-8000-000000000002", "created_at": "2026-11-18T00:00:00+00:00",
         "finished_at": None, "duration_ms": 12, "dataset_hash": "d" * 64}
    n = normalize(a)
    assert n == {"key": "<key-1>", "other": "<key-2>", "again": ["<key-1>"], "hash": "c" * 64, "id": "<id-1>",
                 "msg": "strategy '<key-1>' of <id-2>", "created_at": "<created_at>", "finished_at": None,
                 "duration_ms": "<duration_ms>", "dataset_hash": "<dataset_hash>"}
    assert normalize(n) == n


@pytest.mark.skipif(not any("test_print_builder_fixtures" in a for a in sys.argv),
                    reason="prints the fixtures for the host script; runs only when named")
def test_print_builder_fixtures(factory, client, capsys):
    produced = generate(factory, client)
    with capsys.disabled():
        for k in NAMES:
            sys.stdout.write(f"\n{MARK_BEGIN}{k}===\n{dumps(normalize(produced[k]))}{MARK_END}\n")
        sys.stdout.flush()
