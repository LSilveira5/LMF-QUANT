"""B4.2a: REAL payload fixtures of the portfolio research API (exposure, costs, orders page, allocator comparison study) and the
guard that keeps them true - the pattern of ``test_comparison_fixtures``.

Every fixture is what the API returns through FastAPI's TestClient over a synthetic CSV world (no hand-written JSON), then
NORMALIZED so that it is deterministic whatever ran before in the same database (a previous guard failed only in the full suite
because of a sequence id):

* every UUID, also inside strings, becomes ``<id-N>`` (order of first appearance in a depth-first walk of that fixture);
* the values of the wall-clock keys ``created_at``, ``started_at``, ``finished_at``, ``heartbeat_at``, ``knowledge_as_of``,
  ``knowledge_instant`` and ``duration_ms`` become ``"<key>"`` (null stays null); every ``listing_id`` value (a database
  sequence) becomes ``"<listing_id>"``;
* in a comparability dimension: ``knowledge_instant`` values become ``"<knowledge_as_of>"`` and the ``data_evidence`` digests
  ``"<digest>"`` (the evidence includes listing ids).

No database id is served by these endpoints otherwise (orders carry ``seq``, their rank inside the run, never the row id).
Error responses are stored as ``{"status_code": N, "body": <body>}``.

Canonical copy: ``backend/tests/fixtures/portfolio/*.json``. UI copy: ``frontend/src/lib/__fixtures__/portfolio/*.json``,
byte-identical (checked here whenever that directory is visible; the isolated runners do not mount the frontend). Regenerate:
``test_print_portfolio_fixtures`` (runs only when named) prints them between markers; ``backend/tools/fixtures/b42a/write_fixtures.py`` writes
both copies."""

from __future__ import annotations

import json
import re
import sys
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import main as api_main
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.errors import ValidationError as DomainValidationError
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import (
    Asset,
    AssetAttributeVersion,
    Backtest,
    BacktestPosition,
    DataProvider,
    DatasetSnapshot,
    Job,
    ResearchRun,
    StrategyRecord,
)
from lmf_quant.database.session import get_session
from lmf_quant.jobs.worker import run_pending
pytestmark = pytest.mark.integration
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def dumps(payload) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


A, B, C = "PFXA", "PFXB", "PFXC"
HERE = Path(__file__).resolve()
BACKEND_DIR = HERE.parents[1] / "fixtures" / "portfolio"
FRONTEND_DIR = HERE.parents[3] / "frontend" / "src" / "lib" / "__fixtures__" / "portfolio"
MARK_BEGIN, MARK_END = "===PORTFOLIO_FIXTURE ", "===END_PORTFOLIO_FIXTURE==="
NAMES = (
    "exposure_classified", "exposure_not_recorded", "costs_basic", "orders_page", "orders_page_filtered", "orders_422",
    "alloc_job_succeeded", "alloc_study", "alloc_research_comparison", "alloc_research_list_row", "alloc_job_failed",
    "alloc_422_rule_builder", "alloc_422_duplicate", "alloc_422_config_key", "alloc_422_method_field")
VOLATILE_KEYS = ("created_at", "started_at", "finished_at", "heartbeat_at", "knowledge_as_of", "knowledge_instant", "duration_ms")


def normalize(payload):
    ids: dict[str, str] = {}

    def sub(text: str) -> str:
        return UUID_RE.sub(lambda m: ids.setdefault(m.group(0), f"<id-{len(ids) + 1}>"), text)

    def walk(o):
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                if k in VOLATILE_KEYS and v is not None and not isinstance(v, (dict, list)):
                    out[k] = f"<{k}>"
                elif k == "listing_id" and v is not None:
                    out[k] = "<listing_id>"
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


def _bars(days: pd.DatetimeIndex, seed: int, vol: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 30 * np.exp(np.cumsum(rng.normal(0.0002, vol, len(days))))
    return pd.DataFrame({"open": c * (1 + rng.normal(0, 0.002, len(days))), "high": c * 1.01, "low": c * 0.99, "close": c,
                         "adj_close": c, "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=days)


DAYS = pd.bdate_range("2019-06-03", "2021-12-31", tz="UTC")
BARS = {A: _bars(DAYS, 601, 0.012), B: _bars(DAYS, 602, 0.018), C: _bars(DAYS, 603, 0.025)}
LONG_AGO = datetime(2019, 1, 1, tzinfo=UTC)


def _ledger_rows(ids: dict[str, int]) -> list[AssetAttributeVersion]:
    """asset_class / listing_country for A and B; sector for A only, published mid-2021 (it appears there, never before)."""
    def row(sym, attribute, value, valid_from=date(2000, 1, 1), available_at=LONG_AGO):
        return AssetAttributeVersion(asset_id=ids[sym], attribute=attribute, valid_from=valid_from, version=1, value_text=value,
                                     available_at=available_at, availability_status="evidenced", availability_evidence="doc",
                                     source="synthetic test row", source_kind="manual_import", imported_at=LONG_AGO)
    return [row(A, "asset_class", "equity"), row(B, "asset_class", "etf"), row(A, "listing_country", "BR"),
            row(B, "listing_country", "US"), row(A, "sector", "Energia", available_at=datetime(2021, 6, 15, 12, tzinfo=UTC))]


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
        ids = {}
        for sym, bars in BARS.items():
            a = Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id, provider_symbol=sym)
            s.add(a)
            s.flush()
            ids[sym] = a.id
            repo.upsert_bars(s, a.id, "1d", prov.id, bars)
        s.add_all(_ledger_rows(ids))
        s.commit()
    release = shared_seed("test_portfolio_fixtures: PFX csv world", request)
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


COMMON = {"assets": [A, B, C], "start_date": "2021-01-04", "end_date": "2021-12-30", "initial_capital": 100_000.0,
          "commission": 0.001, "slippage": 0.0005, "fixed_fee": 1.0, "risk_free": 0.0, "fractional_shares": True}
LEVERED = {**COMMON, "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 40, "allow_short": True},
           "max_leverage": 2.0, "short_borrow_rate": 0.02,
           "portfolio": {"method": "min_variance", "rebalance": "M", "lookback": 63, "constraints": {"invested": 1.5, "max_weight": 1.0}}}
ALLOC_COMMON = {**COMMON, "strategy": "BUY_AND_HOLD", "parameters": {}}
METHODS = [{"portfolio": {"method": "equal_weight", "rebalance": "M"}, "label": "Pesos iguais"},
           {"portfolio": {"method": "inverse_vol", "rebalance": "M", "lookback": 63}},
           {"portfolio": {"method": "min_variance", "rebalance": "Q", "lookback": 126, "constraints": {"max_weight": 0.6}},
            "label": "Mínima variância"}]


def _error(r) -> dict:
    return {"status_code": r.status_code, "body": r.json()}


def generate(factory, client, monkeypatch) -> dict[str, object]:
    out: dict[str, object] = {}
    r = client.post("/backtests", json={**LEVERED, "name": "SMA long-short alavancada"})
    assert r.status_code == 201, r.text
    bid = r.json()["id"]
    out["exposure_classified"] = exp = client.get(f"/backtests/{bid}/exposure").json()
    assert exp["status"] == "ok" and exp["reconciliation"]["ok"] and exp["dimensions"]["sector"]["status"] == "ok"
    assert max(exp["total"]["short"]) > 0 and max(exp["total"]["gross"]) > 1.0
    out["costs_basic"] = cst = client.get(f"/backtests/{bid}/costs").json()
    assert cst["reconciliation"]["ok"] is True
    out["orders_page"] = client.get(f"/backtests/{bid}/orders/page", params={"limit": 5}).json()
    out["orders_page_filtered"] = client.get(f"/backtests/{bid}/orders/page",
                                             params={"symbol": B.lower(), "sort": "cost", "order": "desc", "limit": 5}).json()
    out["orders_422"] = _error(client.get(f"/backtests/{bid}/orders/page", params={"sort": "id"}))
    old = client.post("/backtests", json={**COMMON, "strategy": "BUY_AND_HOLD", "parameters": {}, "name": "sem posições"}).json()
    with factory() as s:
        s.execute(delete(BacktestPosition).where(BacktestPosition.backtest_id == old["id"]))
        s.commit()
    out["exposure_not_recorded"] = client.get(f"/backtests/{old['id']}/exposure").json()

    sub = client.post("/jobs", json={"kind": "allocator_comparison", "name": "três alocações",
                                     "params": {"name": "três alocações", "config": ALLOC_COMMON, "methods": METHODS}})
    assert sub.status_code == 202, sub.text
    assert run_pending(factory, "w", max_jobs=1) == 1
    out["alloc_job_succeeded"] = job = client.get(f"/jobs/{sub.json()['id']}").json()
    assert job["status"] == "succeeded", job
    rid = job["result"]["research_run_id"]
    out["alloc_study"] = client.get(f"/research/{rid}").json()
    out["alloc_research_comparison"] = cmp_ = client.get(f"/research/{rid}/comparison").json()
    assert cmp_["comparability"]["differences"]["allocation"] == ["allocator"]
    out["alloc_research_list_row"] = [x for x in client.get("/research?kind=allocator_comparison").json() if x["id"] == rid][0]
    orig, calls = BacktestRunner.run, []

    def fail_fifth(self, cfg, *a, **k):
        calls.append(1)
        if len(calls) == 5:
            raise DomainValidationError("synthetic failure")
        return orig(self, cfg, *a, **k)

    sub = client.post("/jobs", json={"kind": "allocator_comparison", "params": {"config": ALLOC_COMMON, "methods": METHODS}})
    monkeypatch.setattr(BacktestRunner, "run", fail_fifth)
    assert run_pending(factory, "w", max_jobs=1) == 1
    monkeypatch.setattr(BacktestRunner, "run", orig)
    out["alloc_job_failed"] = failed = client.get(f"/jobs/{sub.json()['id']}").json()
    assert failed["status"] == "failed" and failed["error_detail"]["candidate"]["index"] == 1
    post = lambda params: client.post("/jobs", json={"kind": "allocator_comparison", "params": params})   # noqa: E731
    out["alloc_422_rule_builder"] = _error(post({"config": {**ALLOC_COMMON, "strategy": "RULE_BUILDER"}, "methods": METHODS}))
    out["alloc_422_duplicate"] = _error(post({"config": ALLOC_COMMON, "methods": [METHODS[0], {"portfolio": {"method": "equal_weight"}}]}))
    out["alloc_422_config_key"] = _error(post({"config": {**ALLOC_COMMON, "portfolio": {"method": "equal_weight"}}, "methods": METHODS}))
    out["alloc_422_method_field"] = _error(post({"config": ALLOC_COMMON,
                                                 "methods": [METHODS[0], {"portfolio": {"method": "inverse_vol", "lookback": 1}}]}))
    assert all(out[k]["status_code"] == 422 for k in NAMES if "_422" in k)
    with factory() as s:
        assert not s.scalars(select(Job).where(Job.status == "queued")).all()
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
    if FRONTEND_DIR.is_dir():
        for k in NAMES:
            assert (FRONTEND_DIR / f"{k}.json").read_bytes() == (BACKEND_DIR / f"{k}.json").read_bytes(), k


def test_normalization_hides_every_sequence_and_clock():
    a = {"id": "0a1b2c3d-0000-4000-8000-000000000001", "listing": {"listing_id": 17}, "knowledge_instant": "2026-11-18T00:00:00+00:00",
         "classification": {"knowledge_instant": "x", "knowledge_instant_source": "created_at"}, "seq": 3,
         "dimensions": [{"key": "knowledge_instant", "values": ["t", None]}]}
    n = normalize(a)
    assert n == {"id": "<id-1>", "listing": {"listing_id": "<listing_id>"}, "knowledge_instant": "<knowledge_instant>",
                 "classification": {"knowledge_instant": "<knowledge_instant>", "knowledge_instant_source": "created_at"}, "seq": 3,
                 "dimensions": [{"key": "knowledge_instant", "values": ["<knowledge_as_of>", None]}]}
    assert normalize(n) == n


@pytest.mark.skipif(not any("test_print_portfolio_fixtures" in a for a in sys.argv),
                    reason="prints the fixtures for the host script; runs only when named")
def test_print_portfolio_fixtures(factory, client, monkeypatch, capsys):
    produced = generate(factory, client, monkeypatch)
    with capsys.disabled():
        for k in NAMES:
            sys.stdout.write(f"\n{MARK_BEGIN}{k}===\n{dumps(normalize(produced[k]))}{MARK_END}\n")
        sys.stdout.flush()
