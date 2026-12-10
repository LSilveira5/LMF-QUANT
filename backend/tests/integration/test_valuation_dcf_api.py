# ruff: noqa: E501
"""Valuation service and endpoints: DCF starting point from the reported statements, and the calculator."""

from contextlib import asynccontextmanager
from datetime import date

import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.database.session import get_session
from lmf_quant.fundamentals import pit
from lmf_quant.services import fundamentals as fsvc
from lmf_quant.services import valuation as svc
from lmf_quant.valuation import dcf as m
from tests.fundamentals_world import ingest_all
from tests.integration.test_company_sheet import CNPJ, company  # noqa: F401  (fixture)

pytestmark = pytest.mark.integration
ASSUME = {"revenue0": 1000.0, "years": 3, "growth": 0.10, "ebit_margin": 0.20, "tax_rate": 0.30, "da_pct": 0.05,
          "capex_pct": 0.06, "nwc_pct": 0.10, "wacc": 0.12, "terminal": {"method": "gordon", "growth": 0.03},
          "net_debt": 300.0, "minority_interest": 20.0, "shares": 100.0}


def test_base_is_the_reported_history_by_hand(company):  # noqa: F811
    b = svc.base(company, date(2026, 6, 30))
    assert b["status"] == "available" and b["currency"] == "BRL" and b["rule"] == "valuation_v1"
    assert b["base_period"] == {"basis": "fy", "period_end": date(2025, 12, 31)} and b["revenue0"] == 1_000_000.0
    assert b["net_debt"] == (0 + 100 + 500 + 200 - 300 - 100) * 1000.0
    h = {str(x["period_end"]): x for x in b["history"]}
    assert h["2025-12-31"]["growth"] == pytest.approx(1000 / 900 - 1) and h["2024-12-31"]["growth"] == pytest.approx(0.125)
    assert h["2023-12-31"]["growth"] is None                                  # no earlier year to compare with
    assert h["2024-12-31"]["ebit_margin"] == pytest.approx(0.2) and h["2025-12-31"]["ebit_margin"] == pytest.approx(-0.05)
    assert h["2024-12-31"]["tax_rate"] == pytest.approx(0.30) and h["2025-12-31"]["tax_rate"] is None   # pre-tax loss
    ref = b["history_reference"]
    assert ref["growth"] == pytest.approx((1000 / 900 - 1 + 0.125) / 2) and ref["ebit_margin"] == pytest.approx(0.1875)
    assert ref["da_pct"] == pytest.approx(80 / 900) and ref["capex_pct"] == pytest.approx(150 / 900) and ref["tax_rate"] == pytest.approx(0.30)
    assert b["shares"] is None and any("equity value" in n for n in b["notes"])
    # point in time: before the 2025 DFP was public the base year is 2024
    early = svc.base(company, date(2026, 1, 15))
    assert early["base_period"]["period_end"] == date(2024, 12, 31) and early["revenue0"] == 900_000.0


def test_base_refuses_a_bank_and_an_empty_date(db_session, tmp_path, company):  # noqa: F811
    ingest_all(db_session, tmp_path)
    bank = fsvc.company_by_tax_id(db_session, "98765432000110")
    b = svc.base(pit.load_company_facts(db_session, bank.id), date(2026, 6, 30))
    assert b["status"] == "unavailable" and "financial institution" in b["reason"] and b["revenue0"] is None
    none = svc.base(company, date(2020, 1, 1))
    assert none["status"] == "unavailable" and none["reason"]


def test_compute_matches_the_pure_model_and_reports_everything():
    req = svc.ValuationRequest.model_validate({
        "assumptions": ASSUME,
        "scenarios": [{"name": "otimista", "growth": 0.15, "ebit_margin": 0.24}, {"name": "pessimista", "growth": 0.02, "wacc": 0.14},
                      {"name": "impossível", "wacc": 0.02}],
        "sensitivity": {"wacc": [0.10, 0.12, 0.14], "second": [0.02, 0.03, 0.04]},
        "multiples": [{"label": "EV/EBITDA", "kind": "ev", "metric_value": 260.0, "multiple": 7.0},
                      {"label": "P/L", "kind": "equity", "metric_value": -5.0, "multiple": 10.0}],
        "target_equity": 1500.0,
        "monte_carlo": {"draws": 500, "seed": 7, "price": 10.0, "dists": {"growth": {"kind": "normal", "mean": 0.10, "sd": 0.03}}}})
    out = svc.compute(req)
    pure = m.dcf(m.assumptions(**{**{k: v for k, v in ASSUME.items() if k != "terminal"}, "terminal": "gordon", "terminal_growth": 0.03}))
    assert out["base"]["status"] == "ok" and out["base"]["value_per_share"] == pytest.approx(pure.value_per_share)
    assert out["assumptions"]["growth"] == [0.10, 0.10, 0.10] and out["disclaimer"] and out["rule"] == "valuation_v1"
    sc = {s["name"]: s for s in out["scenarios"]}
    assert sc["otimista"]["result"]["value_per_share"] > pure.value_per_share > sc["pessimista"]["result"]["value_per_share"]
    assert sc["impossível"]["result"]["status"] == "refused" and "terminal growth" in sc["impossível"]["result"]["reason"]
    assert out["sensitivity"]["values"][1][1] == pytest.approx(pure.value_per_share)
    assert out["multiples"][0]["value_per_share"] == 15.0 and out["multiples"][1]["status"] == "refused"
    assert out["implied_growth"]["status"] == "ok" and out["implied_growth"]["target_equity"] == 1500.0
    again = m.dcf(m._with(m.assumptions(**{**{k: v for k, v in ASSUME.items() if k != "terminal"}, "terminal": "gordon", "terminal_growth": 0.03}),
                          growth=out["implied_growth"]["growth"]))
    assert again.equity_value == pytest.approx(1500.0, rel=1e-5)
    assert out["monte_carlo"]["valid"] == 500 and out["monte_carlo"]["seed"] == 7
    assert svc.compute(req)["monte_carlo"] == out["monte_carlo"]             # reproducible
    codes = {w["code"] for w in out["warnings"]}
    assert "terminal_dominates" in codes                                      # 3 explicit years: the perpetuity is most of it


def test_endpoints(db_session, company):  # noqa: F811
    @asynccontextmanager
    async def _no_lifespan(app):
        yield

    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield db_session

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as client:
        r = client.get(f"/valuation/base/{CNPJ}", params={"as_of": "2026-06-30"})
        assert r.status_code == 200, r.text
        assert r.json()["base"]["revenue0"] == 1_000_000.0 and r.json()["company"]["tax_id"] == CNPJ
        assert client.get("/valuation/base/00000000000191").status_code == 404
        ok = client.post("/valuation/dcf", json={"assumptions": ASSUME})
        assert ok.status_code == 200, ok.text
        assert ok.json()["base"]["status"] == "ok" and ok.json()["scenarios"] == [] and ok.json()["monte_carlo"] is None
        bad = client.post("/valuation/dcf", json={"assumptions": {**ASSUME, "wacc": 0.02}})
        assert bad.status_code in (400, 422) and "terminal growth" in bad.text
        assert client.post("/valuation/dcf", json={"assumptions": {**ASSUME, "tax_rate": 1.5}}).status_code == 422
        dup = client.post("/valuation/dcf", json={"assumptions": ASSUME, "scenarios": [{"name": "a"}, {"name": "a"}]})
        assert dup.status_code in (400, 422)
        mc = client.post("/valuation/dcf", json={"assumptions": ASSUME, "monte_carlo": {"dists": {"net_debt": {"kind": "normal", "mean": 1, "sd": 1}}}})
        assert mc.status_code in (400, 422) and "cannot sample" in mc.text
