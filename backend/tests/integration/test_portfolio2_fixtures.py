"""B4.2b (P5 / P6): REAL payload fixtures for the frontend - a run with the semiannual calendar, a drift band (relative + per
group) and a benchmark; its ex-ante risk series and its attribution by group; a run without benchmark; old runs without
positions; the 422s of the new configuration values and query parameters - and the guard that keeps them true (the pattern of
``test_portfolio_fixtures``: TestClient over a synthetic CSV world, normalized with the same ``normalize``).

``band_run`` is an EXTRACT of ``GET /backtests/{id}`` (``config.portfolio``, ``config_hash``, ``data_snapshot.portfolio`` and
``data_snapshot.drift_band``), every other file is a whole response. Error responses: ``{"status_code": N, "body": <body>}``.
Canonical copy: ``backend/tests/fixtures/portfolio2/*.json``; UI copy ``frontend/src/lib/__fixtures__/portfolio2/*.json``,
byte-identical (checked when that directory is visible). Regenerate with ``test_print_portfolio2_fixtures`` (runs only when
named; ``backend/tools/fixtures/b42b/write_fixtures_portfolio.py`` writes both copies)."""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import main as api_main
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
from tests.integration.test_portfolio_fixtures import _bars, _error, _no_lifespan, dumps, normalize

pytestmark = pytest.mark.integration

A, B, C, IDX, D = "P2XA", "P2XB", "P2XC", "P2XI", "P2XD"
HERE = Path(__file__).resolve()
BACKEND_DIR = HERE.parents[1] / "fixtures" / "portfolio2"
FRONTEND_DIR = HERE.parents[3] / "frontend" / "src" / "lib" / "__fixtures__" / "portfolio2"
MARK_BEGIN, MARK_END = "===PORTFOLIO2_FIXTURE ", "===END_PORTFOLIO2_FIXTURE==="
NAMES = ("band_run", "ex_ante_band_run", "attribution_band_run", "attribution_no_benchmark", "ex_ante_not_recorded",
         "attribution_not_recorded", "band_422_strategy", "band_422_unknown_group", "band_422_empty", "band_422_range",
         "attribution_422", "ex_ante_422", "attribution_partial_cash_income", "ex_ante_unstored_flows")
DAYS = pd.bdate_range("2020-01-02", "2021-12-31", tz="UTC")
BARS = {A: _bars(DAYS, 701, 0.011), B: _bars(DAYS, 702, 0.017), C: _bars(DAYS, 703, 0.024), IDX: _bars(DAYS, 704, 0.010),
        D: _bars(DAYS, 705, 0.013)}
BARS[D].loc[pd.Timestamp("2021-03-15", tz="UTC"), "dividends"] = 0.6         # a dividend payer (cash_income run below)
BARS[D].loc[pd.Timestamp("2021-09-15", tz="UTC"), "dividends"] = 0.7
LONG_AGO = datetime(2019, 1, 1, tzinfo=UTC)
COMMON = {"assets": [A, B, C], "start_date": "2021-01-04", "end_date": "2021-12-30", "initial_capital": 100_000.0,
          "commission": 0.001, "slippage": 0.0005, "fixed_fee": 1.0, "risk_free": 0.0, "fractional_shares": True,
          "strategy": "BUY_AND_HOLD", "parameters": {}}
GROUPS = [{"name": "Núcleo", "assets": [A, B], "min": None, "max": 0.8}]
BAND_RUN = {**COMMON, "name": "mínima variância semestral com banda", "benchmark": IDX,
            "portfolio": {"method": "min_variance", "rebalance": "S", "lookback": 63, "constraints": {"groups": GROUPS},
                          "drift_band": {"relative": 0.25, "groups": {"Núcleo": 0.1}}}}
PLAIN_RUN = {**COMMON, "name": "pesos iguais mensal", "portfolio": {"method": "equal_weight", "rebalance": "M"}}


def _ledger_rows(ids: dict[str, int]) -> list[AssetAttributeVersion]:
    def row(sym, attribute, value):
        return AssetAttributeVersion(asset_id=ids[sym], attribute=attribute, valid_from=date(2000, 1, 1), version=1,
                                     value_text=value, available_at=LONG_AGO, availability_status="evidenced",
                                     availability_evidence="doc", source="synthetic test row", source_kind="manual_import",
                                     imported_at=LONG_AGO)
    return [row(A, "asset_class", "equity"), row(B, "asset_class", "etf"), row(A, "listing_country", "BR"),
            row(B, "listing_country", "US")]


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
    release = shared_seed("test_portfolio2_fixtures: P2X csv world", request)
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


def generate(factory, client) -> dict[str, object]:
    out: dict[str, object] = {}
    r = client.post("/backtests", json=BAND_RUN)
    assert r.status_code == 201, r.text
    bid = r.json()["id"]
    detail = client.get(f"/backtests/{bid}").json()
    out["band_run"] = {"config": {"portfolio": detail["config"]["portfolio"]}, "config_hash": detail["config_hash"],
                       "data_snapshot": {"portfolio": detail["data_snapshot"]["portfolio"],
                                         "drift_band": detail["data_snapshot"]["drift_band"]}}
    assert detail["data_snapshot"]["drift_band"]["band_rebalances"] > 0
    out["ex_ante_band_run"] = ea = client.get(f"/backtests/{bid}/risk/ex-ante", params={"lookback": 40}).json()
    assert ea["benchmark"]["status"] == "ok" and any(p["status"] == "ok" and p["predicted"]["beta"] is not None
                                                     for p in ea["points"])
    assert any(p["status"] == "DATA NOT AVAILABLE" for p in ea["points"])
    out["attribution_band_run"] = at = client.get(f"/backtests/{bid}/attribution", params={"by": "asset_class",
                                                                                          "period": "Q"}).json()
    assert at["reconciliation"]["ok"] is True and abs(at["total"]["check"]["difference"]) < 1e-12
    assert {g["key"] for g in at["total"]["groups"]} == {"equity", "etf", "unknown"}
    assert at["brinson"]["status"] == "not_available" and IDX in at["brinson"]["reason"]
    plain = client.post("/backtests", json=PLAIN_RUN).json()
    out["attribution_no_benchmark"] = nb = client.get(f"/backtests/{plain['id']}/attribution",
                                                     params={"by": "country", "period": "A"}).json()
    assert nb["reconciliation"]["ok"] is True and "não tem benchmark" in nb["brinson"]["reason"]
    with factory() as s:
        s.execute(delete(BacktestPosition).where(BacktestPosition.backtest_id == plain["id"]))
        s.commit()
    out["ex_ante_not_recorded"] = client.get(f"/backtests/{plain['id']}/risk/ex-ante").json()
    out["attribution_not_recorded"] = client.get(f"/backtests/{plain['id']}/attribution").json()
    cash = client.post("/backtests", json={**COMMON, "assets": [A, D], "price_adjustment": "cash_income",
                                           "name": "pesos iguais com proventos em caixa",
                                           "portfolio": {"method": "equal_weight", "rebalance": "Q"}})
    assert cash.status_code == 201, cash.text
    cid = cash.json()["id"]
    out["attribution_partial_cash_income"] = pa = client.get(f"/backtests/{cid}/attribution",
                                                             params={"by": "asset_class", "period": "Q"}).json()
    assert pa["partial"] is True and [x["symbol"] for x in pa["non_separable"]] == [D] and pa["reconciliation"]["ok"] is True
    out["ex_ante_unstored_flows"] = eu = client.get(f"/backtests/{cid}/risk/ex-ante", params={"lookback": 20}).json()
    assert any(p["status"] == "DATA NOT AVAILABLE" and "P2XD em 2021-" in (p["reason"] or "") for p in eu["points"])
    pf = BAND_RUN["portfolio"]
    post = lambda portfolio: _error(client.post("/backtests", json={**COMMON, "portfolio": portfolio}))   # noqa: E731
    out["band_422_strategy"] = post({"method": "strategy", "drift_band": {"relative": 0.2}})
    out["band_422_unknown_group"] = post({**pf, "drift_band": {"groups": {"Bancos": 0.1}}})
    out["band_422_empty"] = post({"method": "equal_weight", "drift_band": {"relative": None, "groups": None}})
    out["band_422_range"] = post({"method": "equal_weight", "rebalance": "S", "drift_band": {"relative": 1.5}})
    out["attribution_422"] = _error(client.get(f"/backtests/{bid}/attribution", params={"by": "sector_x"}))
    out["ex_ante_422"] = _error(client.get(f"/backtests/{bid}/risk/ex-ante", params={"lookback": 5}))
    assert all(out[k]["status_code"] == 422 for k in NAMES if "_422" in k)
    assert set(out) == set(NAMES)
    return out


def test_committed_portfolio2_fixtures_are_what_the_api_returns(factory, client):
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


def test_portfolio2_fixtures_stay_small():
    sizes = {p.name: p.stat().st_size for p in BACKEND_DIR.glob("*.json")} if BACKEND_DIR.is_dir() else {}
    assert sizes and max(sizes.values()) < 120_000 and sum(sizes.values()) < 400_000, sizes


@pytest.mark.skipif(not any("test_print_portfolio2_fixtures" in a for a in sys.argv),
                    reason="prints the fixtures for the host script; runs only when named")
def test_print_portfolio2_fixtures(factory, client, capsys):
    produced = generate(factory, client)
    with capsys.disabled():
        for k in NAMES:
            sys.stdout.write(f"\n{MARK_BEGIN}{k}===\n{dumps(normalize(produced[k]))}{MARK_END}\n")
        sys.stdout.flush()
