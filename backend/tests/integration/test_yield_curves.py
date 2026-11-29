from contextlib import asynccontextmanager
from datetime import UTC, date, datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.database.models import FixedIncomeQuote
from lmf_quant.database.session import get_session
from lmf_quant.fixed_income import curves as cv
from lmf_quant.fixed_income.calendar import BrazilCalendar
from lmf_quant.fixed_income.instruments import tesouro_instrument
from lmf_quant.fixed_income.sync import upsert_instrument


def test_flat_forward_reprices_nodes_and_keeps_forward_constant():
    t, r = np.array([100, 300]), np.array([10.0, 12.0])
    assert np.allclose(cv.flat_forward(t, r, t), r)
    mid = cv.flat_forward(t, r, np.array([150, 250]))
    fwd = cv.forwards(t, r)[0]["forward_pct"] / 100
    # growth to 150 and 250 both lie on the constant forward from the 100 node
    for bd, z in zip([150, 250], mid, strict=True):
        assert (1 + z / 100) ** (bd / 252) == pytest.approx(1.1 ** (100 / 252) * (1 + fwd) ** ((bd - 100) / 252))
    assert np.isnan(cv.flat_forward(t, r, np.array([50, 400]))).all()   # never extrapolated


@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.mark.integration
def test_br_curves_from_quotes_and_api(db_session):
    base = date(2024, 3, 1)
    rates = {date(2025, 1, 1): 10.5, date(2027, 1, 1): 11.0, date(2029, 1, 1): 11.3}
    real = {date(2026, 8, 15): 6.0, date(2035, 5, 15): 6.2}
    for product, table in (("Tesouro Prefixado", rates), ("Tesouro IPCA+", real)):
        for m, r in table.items():
            a = upsert_instrument(db_session, tesouro_instrument(product, m), None, "TESOURO_DIRETO", base)
            db_session.add(FixedIncomeQuote(asset_id=a.id, date=base, bid_rate=r, provider_code="tesouro_direto",
                                          retrieved_at=datetime.now(UTC)))
    db_session.flush()
    out = {s.curve: s.points for s in cv.build_br_curves(db_session, base, base)}
    assert out == {"BR_PRE": 3, "BR_REAL": 2, "BR_BREAKEVEN": 1}   # only 3Y lies inside both curves

    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan
    app.dependency_overrides[get_session] = lambda: (yield db_session)
    with TestClient(app) as c:
        pre = c.get("/yield-curves/br_pre", params={"on": "2024-03-05"}).json()
        assert pre["date"] == "2024-03-01"
        du = BrazilCalendar(base).business_days(base, date(2025, 1, 1))
        assert pre["points"][0]["tenor_days"] == du and pre["points"][0]["rate"] == 10.5
        std = {s["tenor"]: s for s in pre["standard_tenors"]}
        assert std["1M"]["rate"] is None and "DATA NOT AVAILABLE" in std["1M"]["status"]
        assert len(pre["forwards"]) == 2
        be = c.get("/yield-curves/BR_BREAKEVEN").json()["points"][0]
        assert be["tenor_label"] == "3Y"
        codes = {x["code"]: x for x in c.get("/yield-curves").json()}
        assert codes["BR_PRE"]["points"] == 3 and codes["US_TREASURY_PAR"]["points"] == 0
        assert c.get("/yield-curves/US_TREASURY_PAR").status_code == 404
        h = c.get("/yield-curves/BR_PRE/history", params={"tenor_days": 252, "start_date": "2024-01-01",
                                                           "end_date": "2024-12-31"}).json()
        assert len(h["data"]) == 1 and 10.5 < h["data"][0]["rate"] < 11.0


@pytest.mark.integration
def test_curve_refresh_downloads_tesouro_first_and_survives_a_failed_download(db_session, monkeypatch):
    """Refreshing the curves syncs the Tesouro quotes first (the BR curves are built from them, so a refresh
    without it rebuilt stale curves). A failed download keeps the stored quotes and says so."""
    from lmf_quant.core.errors import ProviderError
    from lmf_quant.fixed_income import sync as fi_sync

    base = date(2024, 3, 1)
    a = upsert_instrument(db_session, tesouro_instrument("Tesouro Prefixado", date(2027, 1, 1)), None,
                          "TESOURO_DIRETO", base)
    db_session.add(FixedIncomeQuote(asset_id=a.id, date=base, bid_rate=11.0, provider_code="tesouro_direto",
                                    retrieved_at=datetime.now(UTC)))
    db_session.flush()
    calls = []

    def fresh(session):
        calls.append(1)
        session.add(FixedIncomeQuote(asset_id=a.id, date=date(2024, 3, 4), bid_rate=11.1,
                                     provider_code="tesouro_direto", retrieved_at=datetime.now(UTC)))
        return {"quotes": 1}

    monkeypatch.setattr(fi_sync, "sync_tesouro", fresh)
    out = cv.refresh_tesouro_quotes(db_session)
    assert calls and out["status"] == "ok" and out["latest_quote_date"] == date(2024, 3, 4)

    def down(session):
        session.add(FixedIncomeQuote(asset_id=a.id, date=date(2024, 3, 5), bid_rate=11.2,
                                     provider_code="tesouro_direto", retrieved_at=datetime.now(UTC)))
        session.flush()
        raise ProviderError("Tesouro Transparente unreachable")

    monkeypatch.setattr(fi_sync, "sync_tesouro", down)
    out = cv.refresh_tesouro_quotes(db_session)
    assert out["status"] == "failed" and "unreachable" in out["error"]
    assert out["latest_quote_date"] == date(2024, 3, 4)   # the partial write was rolled back, stored quotes kept
    assert {s.curve for s in cv.build_br_curves(db_session, base, date(2024, 3, 4))} >= {"BR_PRE"}
