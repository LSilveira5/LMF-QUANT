# ruff: noqa: E501
"""Covenant monitor: the pure rule, the migration, and the API (rules per account, outcome point in time)."""

from contextlib import asynccontextmanager
from datetime import date

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from lmf_quant.api import main as api_main
from lmf_quant.credit import covenants as rule
from lmf_quant.database.session import get_session
from lmf_quant.fundamentals.sheet import company_sheet
from tests.integration.test_b44_migration import _catalog
from tests.integration.test_company_sheet import CNPJ, company  # noqa: F401  (fixture)
from tests.integration.test_corporate_actions_ledger import _alembic, scratch_db  # noqa: F401  (fixture)

pytestmark = pytest.mark.integration
ON = date(2026, 6, 30)


def test_rule_by_hand(company):  # noqa: F811
    s = company_sheet(company, ON)
    # FY2024: net debt (300 + 100 + 500 + 200 - 400) / EBITDA (180 + 80) = 700 / 260
    lev = rule.evaluate(company_sheet(company, date(2026, 1, 15)), "net_debt_to_ebitda", "<=", 3.5)
    cur = lev["current"]
    assert lev["status"] == "ok" and cur["value"] == pytest.approx(700 / 260) and str(cur["period_end"]) == "2024-12-31"
    assert cur["headroom"] == pytest.approx(3.5 - 700 / 260) and cur["headroom_pct"] == pytest.approx((3.5 - 700 / 260) / 3.5)
    assert cur["near"] is False and cur["documents"] and lev["rule"] == "covenant_v1"
    tight = rule.evaluate(company_sheet(company, date(2026, 1, 15)), "net_debt_to_ebitda", "<=", 2.8)
    assert tight["status"] == "ok" and tight["current"]["near"] is True                 # 3.8% of headroom
    broken = rule.evaluate(company_sheet(company, date(2026, 1, 15)), "net_debt_to_ebitda", "<", 2.5)
    assert broken["status"] == "breach" and broken["current"]["headroom"] < 0
    # FY2025: EBIT -50 + D&A 80 = EBITDA 30 > 0 -> defined; interest coverage has no expense reported -> unavailable
    cov = rule.evaluate(s, "interest_coverage", ">=", 2.0)
    assert cov["status"] == "unavailable" and cov["reason"] and cov["current"]["value"] is None
    assert [h["status"] for h in cov["history"]] == ["unavailable", "ok", "ok"]        # 2025, 2024 (260/90), 2023 (230/60)
    assert cov["history"][1]["value"] == pytest.approx(260 / 90)
    floor = rule.evaluate(s, "total_equity", ">=", 2_500_000.0)
    assert floor["status"] == "breach" and floor["current"]["headroom"] == -500_000.0
    zero = rule.evaluate(s, "net_income", ">", 0.0)
    assert zero["status"] == "breach" and zero["current"]["headroom_pct"] is None        # threshold 0: no percentage
    nothing = rule.evaluate(company_sheet(company, date(2020, 1, 1)), "roe", ">", 0.1)
    assert nothing["status"] == "unavailable" and nothing["current"] is None and nothing["history"] == []
    for bad in (("nope", "<=", 1.0, "latest"), ("roe", "=", 1.0, "latest"), ("roe", "<", 1.0, "quarter")):
        with pytest.raises(ValueError):
            rule.evaluate(s, *bad)


def test_migration_creates_the_table_as_modelled(scratch_db, db_engine):  # noqa: F811
    _alembic(scratch_db, "upgrade", "head")
    eng = create_engine(scratch_db)
    with eng.connect() as migrated, db_engine.connect() as modelled:
        mig, mod = _catalog(migrated, ("covenants",)), _catalog(modelled, ("covenants",))
    eng.dispose()
    assert mig["columns"] and mig == mod
    _alembic(scratch_db, "downgrade", "7fac1b238e31")
    eng = create_engine(scratch_db)
    with eng.connect() as c:
        assert _catalog(c, ("covenants",))["columns"] == []
    eng.dispose()


def test_api(db_session, company):  # noqa: F811
    @asynccontextmanager
    async def _no_lifespan(app):
        yield

    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield db_session

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as client:
        m = client.get("/covenants/metrics").json()
        assert "net_debt_to_ebitda" in m["metrics"] and m["operators"] == ["<=", "<", ">=", ">"]
        assert client.get("/covenants").json()["items"] == []
        body = {"tax_id": CNPJ, "name": "  Debênture 3ª emissão  ", "metric": "net_debt_to_ebitda", "operator": "<=", "threshold": 3.5}
        made = client.post("/covenants", json=body)
        assert made.status_code == 201, made.text
        cid = made.json()["id"]
        assert made.json()["name"] == "Debênture 3ª emissão" and made.json()["company"]["tax_id"] == CNPJ and made.json()["basis"] == "latest"
        client.post("/covenants", json={**body, "name": "Cobertura", "metric": "interest_coverage", "operator": ">=", "threshold": 2.0, "basis": "fy"})
        mon = client.get("/covenants", params={"as_of": "2026-01-15"}).json()
        assert mon["counts"] == {"ok": 2, "breach": 0, "unavailable": 0} and mon["as_of"] == "2026-01-15"
        first = mon["items"][0]
        assert first["outcome"]["current"]["value"] == pytest.approx(700 / 260) and first["currency"] == "BRL"
        later = client.get("/covenants", params={"as_of": "2026-06-30", "tax_id": CNPJ}).json()
        assert later["counts"]["unavailable"] == 1                           # FY2025 reports no financial expenses
        assert client.get("/covenants", params={"tax_id": "00000000000191"}).status_code == 404
        up = client.patch(f"/covenants/{cid}", json={"threshold": 2.0, "note": "repactuado"})
        assert up.status_code == 200 and up.json()["threshold"] == 2.0 and up.json()["note"] == "repactuado" and up.json()["metric"] == "net_debt_to_ebitda"
        assert client.get("/covenants", params={"as_of": "2026-01-15"}).json()["counts"]["breach"] == 1
        for bad in ({**body, "metric": "nope"}, {**body, "operator": "="}, {**body, "name": "   "}, {**body, "threshold": "x"}, {**body, "tax_id": "00000000000191"}):
            assert client.post("/covenants", json=bad).status_code in (404, 422), bad
        assert client.patch(f"/covenants/{cid}", json={"metric": "nope"}).status_code == 422
        assert client.patch("/covenants/999999", json={"threshold": 1}).status_code == 404
        assert client.delete(f"/covenants/{cid}").status_code == 204
        assert client.delete(f"/covenants/{cid}").status_code == 404
        assert len(client.get("/covenants").json()["items"]) == 1
