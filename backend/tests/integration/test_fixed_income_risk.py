"""Risk engine 2.0 (B4) through the database: fixed income rate risk and the backtest risk report."""

from contextlib import asynccontextmanager
from datetime import UTC, date, datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.database.models import FixedIncomeQuote, YieldCurvePoint
from lmf_quant.database.seed import seed_reference_data
from lmf_quant.database.session import get_session
from lmf_quant.fixed_income import curves as cv
from lmf_quant.fixed_income import service as fi
from lmf_quant.fixed_income.instruments import tesouro_instrument
from lmf_quant.fixed_income.sync import upsert_instrument
from lmf_quant.risk.fixed_income import KEY_LABELS, portfolio_rate_risk

pytestmark = pytest.mark.integration
ON = date(2025, 3, 10)


@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture
def bonds(db_session):
    s = db_session
    seed_reference_data(s)
    cv.ensure_definitions(s)
    now = datetime.now(UTC)
    for du, rate in ((21, 13.0), (252, 14.0), (504, 14.4), (1008, 14.6), (2520, 14.3), (5040, 14.0)):
        s.add(YieldCurvePoint(curve_code="BR_PRE", date=ON, tenor_days=du, tenor_label="LTN", tenor_years=du / 252,
                              rate=rate, retrieved_at=now))
    specs = [("Tesouro Prefixado", date(2027, 1, 1), 14.35), ("Tesouro Prefixado com Juros Semestrais",
                                                              date(2031, 1, 1), 14.5),
             ("Tesouro Selic", date(2029, 3, 1), 0.10)]
    symbols = []
    for product, maturity, rate in specs:
        inst = tesouro_instrument(product, maturity)
        a = upsert_instrument(s, inst, "tesouro_direto", "TESOURO", ON)
        s.add(FixedIncomeQuote(asset_id=a.id, date=ON, bid_rate=rate, ask_rate=rate, provider_code="tesouro_direto",
                               retrieved_at=now))
        symbols.append(inst.symbol)
    s.flush()
    return s, symbols


def test_portfolio_rate_risk(bonds):
    s, (ltn, ntnf, lft) = bonds
    out = portfolio_rate_risk(s, {ltn: 60_000.0, ntnf: 30_000.0, lft: 10_000.0, "PETR4": 5_000.0}, ON)
    by = {b["symbol"]: b for b in out["bonds"]}
    assert set(by) == {ltn, ntnf, lft}
    assert out["excluded"][0]["symbol"] == "PETR4" and out["covered_fraction"] == pytest.approx(1.0)
    # per-bond measures are the instrument analytics (fixed_income/pricing.py), not a new implementation
    _, _, inst = fi.load(s, ltn)
    a = fi.analytics(inst, ON, rate_pct=14.35)
    assert by[ltn]["modified_duration"] == pytest.approx(a["modified_duration"], rel=1e-12)
    assert by[ltn]["dv01"] == pytest.approx(60_000 * a["modified_duration"] * 1e-4)
    # key rates: priced on the curve + Z-spread at the quote; they add up to the effective duration
    for sym in (ltn, ntnf):
        k = by[sym]["key_rates"]
        assert k["price"] == pytest.approx(fi.analytics(fi.load(s, sym)[2], ON, rate_pct=by[sym]["rate_pct"])
                                           ["dirty_price"], rel=1e-9)
        assert sum(k["key_rate_durations"]) == pytest.approx(k["effective_duration"], rel=1e-6)
    # the zero-coupon LTN (~1.8y) has no exposure at 5Y and beyond
    krd = dict(zip(KEY_LABELS, by[ltn]["key_rates"]["key_rate_durations"], strict=True))
    assert krd["5Y"] == krd["10Y"] == krd["20Y"] == 0.0 and krd["2Y"] > 0
    # Selic-indexed: no curve, said so; durations are with respect to the spread
    assert by[lft]["key_rates"] is None and "Selic" in by[lft]["key_rates_reason"]
    assert by[lft]["rate_basis"] == "spread over Selic"
    p = out["portfolio"]
    assert p["dv01"] == pytest.approx(sum(b["dv01"] for b in by.values()))
    basis = out["by_rate_basis"]
    assert set(basis) == {"nominal yield", "spread over Selic"}
    assert basis["nominal yield"]["dv01"] == pytest.approx(by[ltn]["dv01"] + by[ntnf]["dv01"])
    exp = out["curve_exposure"]["BR_PRE"]
    assert sum(exp["key_rate_dv01"].values()) == pytest.approx(
        sum(by[x]["key_rates"]["effective_duration"] * by[x]["market_value"] * 1e-4 for x in (ltn, ntnf)), rel=1e-6)


def test_missing_quote_is_data_not_available(bonds):
    s, (ltn, *_) = bonds
    out = portfolio_rate_risk(s, {ltn: 1000.0}, date(2024, 1, 2))
    assert out["bonds"] == [] and "DATA NOT AVAILABLE" in out["excluded"][0]["reason"]


def test_fixed_income_risk_endpoint(bonds):
    s, (ltn, ntnf, _) = bonds
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield s

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        r = c.post("/risk/fixed-income", json={"holdings": {ltn.lower(): 100.0, ntnf: 100.0},
                                               "valuation_date": ON.isoformat()})
        assert r.status_code == 200, r.text
        body = r.json()
        assert len(body["bonds"]) == 2 and np.isfinite(body["portfolio"]["dv01"])
