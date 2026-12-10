# ruff: noqa: E501
"""GET /backtests/{id}/tax: the after-tax estimate from a stored run, with tax classes read from the registered assets."""

from datetime import UTC, date, datetime

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.database.models import Asset, Backtest, BacktestTimeseries, BacktestTrade, FixedIncomeTerms
from lmf_quant.database.session import get_session
from lmf_quant.services import tax as svc

pytestmark = pytest.mark.integration
DAYS = pd.bdate_range("2024-01-02", "2024-12-30", tz="UTC")


def _asset(s, symbol, asset_class, instrument_type, country="BR", bond=None):
    a = Asset(symbol=symbol, asset_class=asset_class, currency="BRL", exchange="BVMF" if country == "BR" else "XNYS",
              timezone="America/Sao_Paulo" if country == "BR" else "America/New_York", instrument_type=instrument_type, listing_country=country)
    s.add(a)
    s.flush()
    if bond:
        s.add(FixedIncomeTerms(asset_id=a.id, instrument_type=bond, category="bank", country="BR", maturity_date=date(2030, 1, 2), quote_basis="price",
                               face_value=1000.0, coupon_rate=0.0, coupon_frequency=0, day_count="BUS/252", indexer="PRE"))
        s.flush()


@pytest.fixture
def world(db_session):
    s = db_session
    _asset(s, "TAXA3", "equity", "STOCK")
    _asset(s, "TAXB", "equity", "STOCK", country="US")
    _asset(s, "TAXCDB", "fixed_income", "BOND", bond="CDB_PRE")
    _asset(s, "TAXLCI", "fixed_income", "BOND", bond="LCI_PRE")
    bt = Backtest(name="tax", status="completed", config={"currency": "BRL", "frequency": "1d"}, config_hash="0" * 64, app_version="t",
                  engine_version="t", execution_model="next_open")
    s.add(bt)
    s.flush()
    s.add_all([BacktestTimeseries(backtest_id=bt.id, ts=d.to_pydatetime(), equity=1_000_000.0 + 400.0 * i, cash=0.0, gross_exposure=1.0,
                                  net_exposure=1.0, leverage=1.0, drawdown=0.0) for i, d in enumerate(DAYS)])

    def trade(symbol, entry, exit_, pnl, sales=100_000.0, is_open=False):
        return BacktestTrade(backtest_id=bt.id, symbol=symbol, direction="long", entry_ts=datetime.fromisoformat(entry).replace(tzinfo=UTC),
                             exit_ts=datetime.fromisoformat(exit_).replace(tzinfo=UTC), quantity=1.0, entry_price=sales - pnl, exit_price=sales,
                             pnl=pnl, return_pct=0.0, fees=0.0, holding_bars=1, is_open=is_open)
    s.add_all([trade("TAXA3", "2024-01-10", "2024-03-05", 40_000.0), trade("TAXB", "2024-01-10", "2024-04-05", 10_000.0),
               trade("TAXCDB", "2024-01-10", "2024-05-06", 20_000.0), trade("TAXLCI", "2024-01-10", "2024-05-06", 20_000.0),
               trade("TAXA3", "2024-06-03", "2024-12-30", 99_000.0, is_open=True)])
    s.flush()
    app = api_main.create_app()

    def _session():
        yield s

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c, s, bt


def test_individual_profile(world):
    c, s, bt = world
    assert svc.classes_of(s, ["TAXA3", "TAXB", "TAXCDB", "TAXLCI", "NOPE"]) == {
        "TAXA3": "br_stock", "TAXB": "foreign", "TAXCDB": "fixed_income", "TAXLCI": "fixed_income_exempt"}
    r = c.get(f"/backtests/{bt.id}/tax")
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["rule"] == "tax_br_v1" and out["profile"] == "pf" and out["currency"] == "BRL"
    pay = {p["tax_class"]: (p["due"], p["tax"], p["accrued"]) for p in out["payments"]}
    assert pay == {"br_stock": ("2024-04-30", pytest.approx(6_000.0), False), "fixed_income": ("2024-05-06", pytest.approx(4_500.0), False),
                   "foreign": ("2025-05-31", pytest.approx(1_500.0), True)}
    assert out["tax_total"] == pytest.approx(12_000.0) and out["tax_by_year"] == [{"year": 2024, "tax": pytest.approx(12_000.0)}]
    assert out["gross"]["final"] == pytest.approx(1_000_000.0 + 400.0 * (len(DAYS) - 1)) and out["net"]["final"] < out["gross"]["final"]
    assert len(out["curve"]["dates"]) == len(DAYS) == len(out["curve"]["net"]) and out["curve"]["net"][0] == 1_000_000.0
    assert out["net"]["annual_return"] < out["gross"]["annual_return"] and out["limits"] and out["classes"]["br_stock"] == "Ações"


def test_fund_profile_and_refusals(world):
    c, s, bt = world
    out = c.get(f"/backtests/{bt.id}/tax", params={"profile": "fund", "fund_type": "equity"}).json()
    gain = 400.0 * (len(DAYS) - 1)
    assert [p["tax_class"] for p in out["payments"]] == ["redemption"] and out["tax_total"] == pytest.approx(gain * 0.15)
    lt = c.get(f"/backtests/{bt.id}/tax", params={"profile": "fund"}).json()
    assert [p["tax_class"] for p in lt["payments"]] == ["come_cotas", "come_cotas", "redemption"] and lt["redemption_rate"] == 0.175
    assert gain * 0.175 * 0.99 < lt["tax_total"] < gain * 0.175        # come-cotas is an advance; cancelled quotas change the gain slightly
    assert c.get(f"/backtests/{bt.id}/tax", params={"profile": "pj"}).status_code == 422
    assert c.get("/backtests/00000000-0000-0000-0000-000000000000/tax").status_code == 404
    bt.status = "failed"
    s.flush()
    r = c.get(f"/backtests/{bt.id}/tax")
    assert r.status_code == 404 or "DATA NOT AVAILABLE" in r.text
