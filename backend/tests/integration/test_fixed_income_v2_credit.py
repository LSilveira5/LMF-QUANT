# ruff: noqa: E501
"""v2.0 private credit by contract terms: CRI / CRA types, linear amortization (prefixed, curve-marked) and IPCA+
marked on the real curve (price moves with real rates; converges to the accrued value)."""

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.database.models import YieldCurvePoint
from lmf_quant.database.seed import seed_reference_data
from lmf_quant.database.session import get_session
from lmf_quant.fixed_income import curves as cv
from lmf_quant.fixed_income import service as fi
from lmf_quant.fixed_income.calendar import BrazilCalendar
from lmf_quant.fixed_income.instruments import FixedIncomeInstrument
from tests.integration.test_fixed_income_synthetic import IPCA_MONTHS, _no_lifespan, _store

pytestmark = pytest.mark.integration
DAYS = pd.bdate_range("2024-01-02", "2025-12-31")
HALF = 1.10 ** 0.5 - 1.0


def test_linear_schedule_by_hand():
    b = FixedIncomeInstrument("X", "X", "CRI_PRE", "corporate", "BR", "BRL", date(2026, 1, 2), 1000.0, 0.10, 2,
                              issue_date=date(2024, 1, 2), metadata={"amortization": "linear"})
    flows = [(f.date.isoformat(), f.kind, round(f.amount, 6)) for f in b.schedule()]
    assert flows == [("2024-07-02", "coupon", round(1000 * HALF, 6)), ("2024-07-02", "amortization", 250.0),
                     ("2025-01-02", "coupon", round(750 * HALF, 6)), ("2025-01-02", "amortization", 250.0),
                     ("2025-07-02", "coupon", round(500 * HALF, 6)), ("2025-07-02", "amortization", 250.0),
                     ("2026-01-02", "coupon", round(250 * HALF, 6)), ("2026-01-02", "principal", 250.0)]
    assert [b.outstanding(date.fromisoformat(d)) for d in ("2024-07-01", "2024-07-02", "2025-12-31", "2026-01-02")] == [1000.0, 750.0, 250.0, 250.0]
    assert [f.date.isoformat() for f in b.schedule(date(2025, 1, 2))][0] == "2025-07-02"
    assert sum(f.amount for f in b.schedule() if f.kind != "coupon") == pytest.approx(1000.0)
    # the accrued coupon runs on the balance of the period
    fs, accrued = b.flow_set(date(2025, 4, 2))
    cal = BrazilCalendar()
    assert accrued == pytest.approx(500 * HALF * cal.business_days(date(2025, 1, 2), date(2025, 4, 2)) / cal.business_days(date(2025, 1, 2), date(2025, 7, 2)))
    assert len(fs.amounts) == 4
    bullet = FixedIncomeInstrument("Y", "Y", "CRI_PRE", "corporate", "BR", "BRL", date(2026, 1, 2), 1000.0, 0.10, 2, issue_date=date(2024, 1, 2))
    assert [f.kind for f in bullet.schedule()] == ["coupon"] * 4 + ["principal"] and bullet.outstanding(date(2025, 6, 1)) == 1000.0
    with pytest.raises(Exception, match="issue date"):
        FixedIncomeInstrument("Z", "Z", "CRI_PRE", "corporate", "BR", "BRL", date(2026, 1, 2), 1000.0, 0.10, 2, metadata={"amortization": "linear"}).schedule()


@pytest.fixture
def client(db_session):
    s = db_session
    seed_reference_data(s)
    cv.ensure_definitions(s)
    rng = np.random.default_rng(11)
    _store(s, "IPCA", IPCA_MONTHS, np.round(0.4 + rng.normal(0, 0.2, len(IPCA_MONTHS)), 2))
    now = datetime.now(UTC)
    for code, base, label in (("BR_PRE", 11.0, "LTN"), ("BR_REAL", 6.0, "NTN-B")):
        level = base + np.cumsum(rng.normal(0, 0.05, len(DAYS)))
        s.add_all([YieldCurvePoint(curve_code=code, date=d.date(), tenor_days=du, tenor_label=label, tenor_years=du / 252,
                                   rate=float(lv + slope), retrieved_at=now)
                   for d, lv in zip(DAYS, level, strict=True) for du, slope in ((21, -0.3), (252, 0.0), (756, 0.4), (1260, 0.6))])
    s.flush()
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield s

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c, s


def _prices(c, symbol):
    px = c.get(f"/data/prices/{symbol}", params={"start_date": "2024-01-01", "end_date": "2025-12-31"}).json()
    cols = px["columns"]
    return pd.DataFrame(px["data"], columns=cols).assign(day=lambda d: d[cols[0]].str[:10]).set_index("day")


def test_amortizing_cri_is_marked_on_the_curve(client):
    c, _ = client
    r = c.post("/fixed-income", json={"symbol": "CRI-PRE-AMORT", "name": "CRI pré amortizável", "instrument_type": "CRI_PRE",
                                      "category": "corporate", "issuer": "Securitizadora X", "issue_date": "2024-01-02",
                                      "maturity": "2025-07-01", "issue_yield_pct": 10.0, "coupon_rate": 0.10, "coupon_frequency": 2,
                                      "amortization": "linear"})
    assert r.status_code == 201, r.text
    assert r.json()["marking"]["bars"] > 300 and r.json()["instrument_type"] == "CRI_PRE"
    sched = c.get("/fixed-income/CRI-PRE-AMORT/schedule").json()
    assert [(x["date"], x["kind"]) for x in sched] == [("2024-07-01", "coupon"), ("2024-07-01", "amortization"), ("2025-01-01", "coupon"),
                                                       ("2025-01-01", "amortization"), ("2025-07-01", "coupon"), ("2025-07-01", "principal")]
    px = _prices(c, "CRI-PRE-AMORT")
    third = 1000.0 / 3
    assert px["close"].iloc[0] == pytest.approx(1000.0, rel=5e-3)                 # issued at the coupon rate: about par
    assert px.loc["2024-07-01", "dividends"] == pytest.approx(1000 * HALF + third)
    assert px.loc["2025-01-01", "dividends"] == pytest.approx(2 * third * HALF + third)   # (the test curve has a point that day)
    assert px["close"].iloc[-1] == pytest.approx(third) and px["dividends"].iloc[-1] == pytest.approx(third * HALF)
    assert px.loc["2024-07-01", "close"] < 0.72 * px.loc["2024-06-28", "close"]   # a third of the principal left the price
    assert px["dividends"].sum() + px["close"].iloc[-1] == pytest.approx(1000 + (1000 + 2 * third + third) * HALF)
    total = (px["close"] + px["dividends"]) / px["close"].shift(1)                # daily total return: no jump on payment dates
    assert total.dropna().sub(1).abs().max() < 0.01


def test_ipca_cri_on_the_real_curve_moves_with_rates_and_converges(client):
    c, s = client
    terms = {"name": "CRI IPCA+ 6%", "instrument_type": "CRI_IPCA", "category": "corporate", "issuer": "Securitizadora X",
             "issue_date": "2024-02-20", "maturity": "2025-12-16", "indexer": "IPCA", "spread_pct": 6.0}
    a = c.post("/fixed-income", json={**terms, "symbol": "CRI-ACCRUAL"})
    m = c.post("/fixed-income", json={**terms, "symbol": "CRI-CURVE", "marking": "curve"})
    assert a.status_code == 201 and m.status_code == 201, (a.text, m.text)
    mk = m.json()["marking"]
    assert mk["marking"] == "curve" and mk["dates_without_curve"] == 0 and "marking" not in a.json()["marking"]
    acc, cur = _prices(c, "CRI-ACCRUAL")["close"], _prices(c, "CRI-CURVE")["close"]
    assert list(acc.index) == list(cur.index) and cur.iloc[0] == pytest.approx(1000.0, rel=1e-9)   # par on the issue curve
    assert cur.iloc[-1] == pytest.approx(acc.iloc[-1], rel=1e-12) and acc.index[-1] == "2025-12-16"   # converges at maturity
    # one date by hand from the stored curve
    d, issue, mat = date(2024, 9, 2), date(2024, 2, 20), date(2025, 12, 16)
    n = BrazilCalendar(issue).business_days(issue, mat)
    s0 = 1.06 * float(fi.zero_curve_on(s, "BR_REAL", issue)[1].df(float(n))[0]) ** (252.0 / n) - 1.0
    tau = BrazilCalendar(d).business_days(d, mat)
    factor = 1.06 ** (tau / 252) * float(fi.zero_curve_on(s, "BR_REAL", d)[1].df(float(tau))[0]) * (1 + s0) ** (-tau / 252)
    assert cur.loc["2024-09-02"] / acc.loc["2024-09-02"] == pytest.approx(factor, rel=1e-12)
    assert mk["z_spread_bps"] == pytest.approx(s0 * 1e4, abs=1e-6)
    gap = (cur / acc).pct_change().dropna()                                       # what the real curve adds to the accrual
    assert gap.std() > 3e-4 and cur.pct_change().std() > acc.pct_change().std()   # rate risk shows up as volatility
    assert (cur / acc - 1).abs().max() > 0.002 and abs(cur.iloc[-2] / acc.iloc[-2] - 1) < 1e-3
    detail = c.get("/fixed-income/CRI-CURVE").json()
    assert detail["model"]["marking"] == "curve" and detail["model"]["curve"] == "BR_REAL" and "mark-to-model on BR_REAL" in detail["model"]["method"]


def test_types_and_refusals(client):
    c, _ = client
    base = {"name": "x", "category": "corporate", "issue_date": "2024-02-20", "maturity": "2025-12-16"}
    for bad, needle in (({"symbol": "A1", "instrument_type": "CRA_CDI", "indexer": "CDI", "cdi_mode": "percent", "cdi_pct": 105, "marking": "curve"}, "marking 'curve'"),
                        ({"symbol": "A2", "instrument_type": "CRA_PRE", "issue_yield_pct": 12, "marking": "curve"}, "marking 'curve'"),
                        ({"symbol": "A3", "instrument_type": "CRI_IPCA", "indexer": "IPCA", "spread_pct": 6, "amortization": "linear"}, "amortization 'linear'"),
                        ({"symbol": "A4", "instrument_type": "CRI_PRE", "issue_yield_pct": 12, "amortization": "linear"}, "amortization 'linear'"),
                        ({"symbol": "A5", "instrument_type": "CRI_PRE", "indexer": "IPCA", "spread_pct": 6}, "does not match")):
        r = c.post("/fixed-income", json={**base, **bad})
        assert r.status_code == 422 and needle in r.text, (bad, r.text)
    # an IPCA paper longer than the stored real curve cannot be curve-marked: said, with the way out
    far = c.post("/fixed-income", json={**base, "symbol": "CRA-LONG", "instrument_type": "CRA_IPCA", "indexer": "IPCA", "spread_pct": 6,
                                        "maturity": "2034-12-15", "marking": "curve"})
    assert far.status_code == 201 and "DATA NOT AVAILABLE" in str(far.json()["marking"]) and "curve" in str(far.json()["marking"])
