"""Instrument -> cash flows -> curve -> pricing -> mark-to-model -> backtest, for a bond without quotes."""

from contextlib import asynccontextmanager
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import DataProvider, YieldCurvePoint
from lmf_quant.database.seed import seed_reference_data
from lmf_quant.database.session import get_session
from lmf_quant.fixed_income import curves as cv
from lmf_quant.fixed_income.calendar import BrazilCalendar

pytestmark = pytest.mark.integration
DAYS = pd.bdate_range("2024-01-02", "2025-12-31")


@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture
def client(db_session, monkeypatch):
    seed_reference_data(db_session)
    cv.ensure_definitions(db_session)
    rng = np.random.default_rng(3)
    level = 11 + np.cumsum(rng.normal(0, 0.05, len(DAYS)))       # the curve moves every day
    now = datetime.now(UTC)
    rows = []
    for d, lv in zip(DAYS, level, strict=True):
        for du, slope in ((21, -0.3), (252, 0.0), (756, 0.4), (1260, 0.6)):
            rows.append(YieldCurvePoint(curve_code="BR_PRE", date=d.date(), tenor_days=du, tenor_label="LTN",
                                        tenor_years=du / 252, rate=float(lv + slope), retrieved_at=now))
    db_session.add_all(rows)
    db_session.flush()
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield db_session

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c, db_session


def test_cdb_without_quotes_is_marked_priced_and_backtested(client):
    c, s = client
    r = c.post("/fixed-income", json={"symbol": "CDB-MODEL", "name": "CDB pré", "instrument_type": "CDB_PRE",
                                      "category": "bank", "issuer": "Banco X", "issue_date": "2024-01-02",
                                      "maturity": "2025-07-01", "issue_yield_pct": 12.5})
    assert r.status_code == 201, r.text
    m = r.json()["marking"]
    assert m["bars"] > 300 and m["last"] == "2025-07-01" and 50 < m["z_spread_bps"] < 250

    px = c.get("/data/prices/CDB-MODEL", params={"start_date": "2024-01-01", "end_date": "2025-12-31"}).json()
    close = pd.Series({row[0][:10]: row[4] for row in px["data"]})
    du_total = BrazilCalendar().business_days(date(2024, 1, 2), date(2025, 7, 1))
    assert close.iloc[0] == pytest.approx(1000 / 1.125 ** (du_total / 252), rel=1e-9)   # issue price
    assert close.iloc[-1] == pytest.approx(1000.0)                                      # redemption
    assert close.pct_change().abs().max() < 0.01                  # the curve moved, the price followed

    # the curve prices the same instrument; the Z-spread of the model price is the issue spread
    cp = c.post("/fixed-income/CDB-MODEL/curve-price", json={"valuation_date": "2024-09-02", "spread_bps": 0,
                                                             "quote": float(close.loc["2024-09-02"])}).json()
    assert cp["z_spread_bps"] == pytest.approx(m["z_spread_bps"], abs=1e-6)

    # hold to maturity in a backtest: redemption event, cash at the end
    data = MarketDataService(s, today=date(2026, 1, 1))
    out = BacktestRunner(s, data).run(BacktestConfig(
        assets=["CDB-MODEL"], strategy="BUY_AND_HOLD", start_date=date(2024, 1, 2), end_date=date(2025, 12, 30),
        initial_capital=10_000, commission=0.0, slippage=0.0, risk_free=0.0, fractional_shares=True,
        interest_on_cash=False), persist=False)
    ev = out.engine.events
    assert (ev["type"] == "redemption").any() and out.engine.quantities["CDB-MODEL"].iloc[-1] == 0
    assert any(w["code"] == "model_prices" for w in out.warnings)
    bought = out.engine.orders.iloc[0]
    held_return = 1000.0 / bought["fill_price"] - 1
    du_held = BrazilCalendar().business_days(bought["exec_ts"].date(), date(2025, 7, 1))
    # bought one day after issue at the model price: the yield to maturity is the curve + spread of that day,
    # close to (not exactly) the issue yield
    assert (1 + held_return) ** (252 / du_held) - 1 == pytest.approx(0.125, abs=0.01)
    assert s.query(DataProvider).filter_by(code="model").one() is not None
