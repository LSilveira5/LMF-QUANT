"""API tests against the test database, with the fake provider (no network)."""

import io
import json
import zipfile
from datetime import date

import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.database.models import Asset
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.database.session import get_session
from tests.integration.test_data_service import FakeProvider

pytestmark = pytest.mark.integration


@pytest.fixture
def client(db_session, monkeypatch):
    prov = ProviderRow(code="fake", name="Fake")
    csv = ProviderRow(code="csv", name="CSV import")
    db_session.add_all([prov, csv])
    db_session.flush()
    for sym in ("AAA3", "BENCH", "BENCH2"):
        db_session.add(Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF",
                             provider_id=prov.id, provider_symbol=sym))
    db_session.flush()
    registry = ProviderRegistry([FakeProvider()])
    monkeypatch.setattr("lmf_quant.data.service.default_registry", lambda: registry)
    monkeypatch.setattr("lmf_quant.data.service._today", lambda: date(2025, 1, 1))

    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield db_session

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c


from contextlib import asynccontextmanager  # noqa: E402


@asynccontextmanager
async def _no_lifespan(app):
    yield


BODY = {
    "name": "api test", "assets": ["AAA3"], "strategy": "SMA_CROSSOVER",
    "parameters": {"fast_period": 5, "slow_period": 20},
    "start_date": "2023-01-02", "end_date": "2024-06-28", "frequency": "1d",
    "initial_capital": 100000, "commission": 0.0005, "slippage": 0.0005,
    "execution": "next_open", "benchmark": "BENCH", "risk_free": 0.1,
}


def test_strategies_endpoint(client):
    r = client.get("/strategies")
    assert r.status_code == 200
    sma = next(s for s in r.json() if s["code"] == "SMA_CROSSOVER")
    assert "fast_period" in sma["param_schema"]["properties"]


def test_backtest_lifecycle(client):
    r = client.post("/backtests", json=BODY)
    assert r.status_code == 201, r.text
    bt = r.json()
    bid = bt["id"]
    assert bt["headline"]["sharpe"] is not None
    assert bt["metrics"]["relative"]["full"]["beta"] is not None
    assert bt["config"]["commission"] == 0.0005
    # data tier (policy 2026-10-09): additive; a provider without licence risk is "standard"
    assert bt["data_tier"]["tier"] == "standard" and bt["data_tier_level"] == "standard"
    assert bt["data_tier"]["providers"] == ["fake"] and bt["data_snapshot"]["benchmark"]["provider"] == "fake"

    assert client.get("/backtests").json()[0]["id"] == bid
    assert client.get("/backtests").json()[0]["data_tier_level"] == "standard"
    assert client.get(f"/backtests/{bid}").json()["data_tier"]["tier"] == "standard"
    perf = client.get(f"/backtests/{bid}/performance").json()
    ch = perf["charts"]
    assert len(ch["dates"]) == len(ch["equity"]) == len(ch["drawdown"])
    assert ch["benchmark"] is not None and ch["monthly_returns"]
    assert "sharpe_30" in ch["rolling"] and ch["returns_histogram"]["counts"]
    assert list(ch["weights"]) == ["AAA3"] and len(ch["weights"]["AAA3"]) == len(ch["dates"])
    assert client.get(f"/backtests/{bid}/risk").json()["full"]["drawdowns"]
    trades = client.get(f"/backtests/{bid}/trades").json()
    assert trades and {"entry_ts", "pnl", "return_pct"} <= trades[0].keys()
    assert client.get(f"/backtests/{bid}/orders").json()

    rr = client.post(f"/backtests/{bid}/rerun").json()
    assert rr["config_identical"] and rr["dataset_identical"] and rr["metrics_identical"], rr

    for fmt, ctype in [("json", "application/json"), ("csv", "application/zip"),
                       ("xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")]:
        e = client.get(f"/backtests/{bid}/export", params={"format": fmt})
        assert e.status_code == 200, e.text
        assert e.headers["content-type"].startswith(ctype)
    z = zipfile.ZipFile(io.BytesIO(client.get(f"/backtests/{bid}/export?format=csv").content))
    names = z.namelist()
    assert {"config.json", "timeseries.csv", "trades.csv", "metrics.csv", "data_tier.json"} <= set(names)
    # audit 2026-10-11 (H2): the tier travels with the exports, outside config.json too
    tier_json = json.loads(z.read("data_tier.json"))
    assert tier_json["tier"] == "standard" and tier_json["providers"] == ["fake"]
    assert tier_json["unreviewed_providers"] == [{"provider": "fake", "status": "not_in_licence_table"}]
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(client.get(f"/backtests/{bid}/export?format=xlsx").content))
    assert "data_tier" in wb.sheetnames
    summary = {r[0]: r[1] for r in wb["summary"].iter_rows(min_row=2, values_only=True)}
    assert summary["data tier"] == "standard" and summary["data tier reasons"] == "-"

    cmp = client.post("/backtests/compare", json={"ids": [bid, rr["new_backtest_id"]]}).json()
    assert len(cmp["columns"]) == 2

    assert client.delete(f"/backtests/{bid}").status_code == 204
    assert client.get(f"/backtests/{bid}").status_code == 404


def test_missing_costs_rejected(client):
    body = {k: v for k, v in BODY.items() if k not in ("commission", "slippage")}
    r = client.post("/backtests", json=body)
    assert r.status_code == 422
    assert "commission" in r.text and "slippage" in r.text


def test_domain_errors_map_to_http(client):
    assert client.post("/backtests", json={**BODY, "assets": ["ZZZ9"]}).status_code == 422
    assert client.post("/backtests", json={**BODY, "parameters": {"fast_period": 50, "slow_period": 5}}).status_code == 422
    assert client.get("/backtests/00000000-0000-0000-0000-000000000000").status_code == 404


def test_fx_routes_lists_stablecoin_routes_additively(client):
    body = client.get("/fx/routes").json()
    direct_pairs = {r["pair"]: r["series"] for r in body["direct"]}
    # original contract unchanged (the UI reads currencies and direct[].pair/series)
    assert body["currencies"] == ["BRL", "USD", "EUR", "JPY", "GBP", "CHF", "KRW", "CNY", "HKD", "TWD", "INR", "SEK", "NOK", "DKK"]   # + B3.5.4, B3.5.6, B3.5.7, B3.5.2 (appended)
    assert direct_pairs["USD/CNY"] == "FRED:DEXCHUS" and direct_pairs["USD/HKD"] == "FRED:DEXHKUS"
    direct = {r["pair"]: r for r in body["direct"]}
    assert direct["USD/BRL"]["series"] == "USDBRL_PTAX" and direct["USD/BRL"]["fixing_time_utc"] == "17:00"
    assert body["stablecoins"] == ["USDC", "USDT"]
    assert body["stablecoin_direct"] == [
        {"pair": "USDT/BRL", "series": "BINANCE:USDTBRL", "fixing_time_utc": "00:00", "kind": "exchange_price"},
        {"pair": "USDC/BRL", "series": "BINANCE:USDCBRL", "fixing_time_utc": "00:00", "kind": "exchange_price"}]
    assert not any(r["pair"].startswith(("USDT", "USDC")) for r in body["direct"])


def test_csv_import(client):
    csv = "Date,Open,High,Low,Close,Volume\n" + "\n".join(
        f"2024-01-{d:02d},10,11,9,{10 + d / 10},100" for d in (2, 3, 4, 5, 8, 9))
    r = client.post("/data/import", files={"file": ("my.csv", csv, "text/csv")},
                    data={"symbol": "MYCSV", "currency": "BRL", "exchange": "BVMF"})
    assert r.status_code == 201, r.text
    j = r.json()
    assert j["rows_written"] == 6 and j["asset"]["provider_code"] == "csv"
    assert j["quality"]["observations"] == 6
    p = client.get("/data/prices/MYCSV", params={"start_date": "2024-01-01", "end_date": "2024-01-31"}).json()
    assert p["rows"] == 6


def test_dashboard_and_metric_definitions(client):
    assert client.post("/backtests", json=BODY).status_code == 201
    d = client.get("/dashboard").json()
    assert d["counts"]["backtests"] == 1 and d["backtests"][0]["strategy"] == "SMA_CROSSOVER"
    assert d["last_complete_session"] == "2024-12-31"
    # the fake provider's data ends in mid-2024: the assets are reported as stale, not hidden
    stale = {a["symbol"] for a in d["data"]["stale_assets"]}
    assert "AAA3" in stale and d["data"]["stale_assets_total"] >= 1
    defs = client.get("/metrics/definitions").json()["definitions"]
    assert defs["sharpe"]["annualization"] and "ddof" in defs["annualized_volatility"]["formula"]


def test_extra_benchmarks_reach_charts_and_export(client):
    r = client.post("/backtests", json={**BODY, "extra_benchmarks": ["BENCH2"]})
    assert r.status_code == 201, r.text
    bt = r.json()
    assert bt["config"]["extra_benchmarks"] == ["BENCH2"]
    assert bt["metrics"]["benchmarks"]["full"]["BENCH2"]["relative"]["beta"] is not None
    ch = client.get(f"/backtests/{bt['id']}/performance").json()["charts"]
    assert ch["benchmarks"]["BENCH2"] == ch["benchmark"]          # same fake prices as BENCH
    assert "benchmark_equity:BENCH2" in client.get(f"/backtests/{bt['id']}/timeseries").json()["columns"]
    csv = zipfile.ZipFile(io.BytesIO(client.get(f"/backtests/{bt['id']}/export?format=csv").content))
    assert "relative:BENCH2" in csv.read("metrics.csv").decode()
    plain = client.post("/backtests", json=BODY).json()
    assert client.get(f"/backtests/{plain['id']}/performance").json()["charts"]["benchmarks"] == {}
