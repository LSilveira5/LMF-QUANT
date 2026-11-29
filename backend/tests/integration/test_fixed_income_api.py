from contextlib import asynccontextmanager
from datetime import date

import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.database.session import get_session
from lmf_quant.fixed_income.calendar import BrazilCalendar

pytestmark = pytest.mark.integration


@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture
def client(db_session):
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield db_session

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c


def test_custom_zero_coupon_cdb_price_and_yield(client):
    r = client.post("/fixed-income", json={"symbol": "CDB-TEST", "name": "CDB pré 12%", "instrument_type": "CDB_PRE",
                                           "category": "bank", "issuer": "Banco X", "maturity": "2028-01-03",
                                           "face_value": 1000})
    assert r.status_code == 201, r.text
    du = BrazilCalendar().business_days(date(2026, 1, 2), date(2028, 1, 3))
    p = client.post("/fixed-income/CDB-TEST/price", json={"valuation_date": "2026-01-02", "rate_pct": 12.0}).json()
    assert p["dirty_price"] == pytest.approx(1000 / 1.12 ** (du / 252))
    assert p["macaulay_duration"] == pytest.approx(du / 252)
    back = client.post("/fixed-income/CDB-TEST/price", json={"valuation_date": "2026-01-02", "price": p["dirty_price"]}).json()
    assert back["yield_pct"] == pytest.approx(12.0, abs=1e-9)
    assert [s["shift_bps"] for s in p["scenarios"]] == [-100, -50, -25, 0, 25, 50, 100]


def test_custom_us_treasury_accrued(client):
    r = client.post("/fixed-income", json={"symbol": "UST-TEST", "name": "UST 4% 2030", "instrument_type": "US_TREASURY",
                                           "category": "government", "country": "US", "currency": "USD",
                                           "maturity": "2030-08-15", "coupon_rate": 0.04, "coupon_frequency": 2})
    assert r.status_code == 201, r.text
    p = client.post("/fixed-income/UST-TEST/price", json={"valuation_date": "2026-08-15", "rate_pct": 4.0}).json()
    assert p["dirty_price"] == pytest.approx(100.0) and p["accrued_interest"] == 0.0
    sched = client.get("/fixed-income/UST-TEST/schedule", params={"after": "2029-12-31"}).json()
    assert [s["date"] for s in sched] == ["2030-02-15", "2030-08-15", "2030-08-15"]


def test_validation_errors(client):
    bad = client.post("/fixed-income", json={"symbol": "X1", "name": "x", "maturity": "2030-01-01", "coupon_rate": 0.1})
    assert bad.status_code == 422
    client.post("/fixed-income", json={"symbol": "X2", "name": "x", "maturity": "2030-01-01"})
    both = client.post("/fixed-income/X2/price", json={"valuation_date": "2026-01-02", "rate_pct": 10, "price": 900})
    assert both.status_code == 422


def test_unified_search(client, db_session):
    from lmf_quant.database.models import DataSeries
    db_session.add(DataSeries(code="FRED:DGS10", provider_code="fred", source_id="DGS10", name="US Treasury 10-Year",
                              unit="percent_per_year", frequency="D", category="rates", metadata_={}))
    client.post("/fixed-income", json={"symbol": "CDB-S", "name": "CDB pré", "instrument_type": "CDB_PRE",
                                       "category": "bank", "maturity": "2028-01-03"})
    r = client.get("/search", params={"q": "US10Y"}).json()
    assert r["results"][0]["code"] == "FRED:DGS10" and r["results"][0]["alias"]
    r = client.get("/search", params={"q": "cdb pré"}).json()
    assert r["results"][0]["kind"] == "fixed_income" and r["results"][0]["category"] == "Fixed Income"
    r = client.get("/search", params={"q": "ABCD3"}).json()
    assert r["hint"] and "not registered" in r["hint"]
