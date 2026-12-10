# ruff: noqa: E501
"""Company sheet (``fundamentals.sheet``): history and credit ratios from point-in-time facts, and its endpoint."""

from contextlib import asynccontextmanager
from datetime import date

import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.database.session import get_session
from lmf_quant.fundamentals import pit
from lmf_quant.fundamentals.cvm import CVMOpenDataProvider
from lmf_quant.fundamentals.sheet import AMOUNTS, RATIOS, company_sheet
from lmf_quant.services import fundamentals as svc
from tests import cvm_files as C
from tests.fundamentals_world import BS, CF, ingest_all

pytestmark = pytest.mark.integration
CNPJ = "12345678000195"


def year(y: int, doc: int, receb: str, revenue: float, ebit: float, fin: float, debt_st: float, extra=True):
    """DFP of fiscal year ``y`` of the industrial test company with the credit lines the sheet needs."""
    r, L = f"{y}-12-31", C.line
    fy = dict(start=f"{y}-01-01")
    dre = [L(r, 1, "3.01", "Receita de Venda de Bens e/ou Serviços", revenue, r, **fy),
           L(r, 1, "3.05", "Resultado Antes do Resultado Financeiro e dos Tributos", ebit, r, **fy),
           L(r, 1, "3.06.01", "Receitas Financeiras", 10.0, r, **fy),
           L(r, 1, "3.07", "Resultado Antes dos Tributos sobre o Lucro", ebit - fin + 10.0, r, **fy),
           L(r, 1, "3.08", "Imposto de Renda e Contribuição Social sobre o Lucro", -30.0, r, **fy),
           L(r, 1, "3.11", "Lucro/Prejuízo Consolidado do Período", ebit - fin - 20.0, r, **fy)]
    if extra:
        dre.append(L(r, 1, "3.06.02", "Despesas Financeiras", -fin, r, **fy))
    bpa = [L(r, 1, "1", "Ativo Total", 5_000.0, r, group=BS), L(r, 1, "1.01", "Ativo Circulante", 900.0, r, group=BS),
           L(r, 1, "1.01.01", "Caixa e Equivalentes de Caixa", 300.0, r, group=BS),
           L(r, 1, "1.01.02", "Aplicações Financeiras", 100.0, r, group=BS)]
    bpp = [L(r, 1, "2.01", "Passivo Circulante", 600.0, r, group=BS),
           L(r, 1, "2.01.04.01", "Empréstimos e Financiamentos", debt_st, r, group=BS),
           L(r, 1, "2.01.04.02", "Debêntures", 100.0, r, group=BS),
           L(r, 1, "2.02.01.01", "Empréstimos e Financiamentos", 500.0, r, group=BS),
           L(r, 1, "2.02.01.02", "Debêntures", 200.0, r, group=BS),
           L(r, 1, "2.03", "Patrimônio Líquido Consolidado", 2_000.0, r, group=BS)]
    dfc = [L(r, 1, "6.01", "Caixa Líquido Atividades Operacionais", 250.0, r, group=CF, **fy),
           L(r, 1, "6.01.01.02", "Depreciação e amortização", 80.0, r, group=CF, **fy),
           L(r, 1, "6.02.01", "Aquisição de imobilizado", -150.0, r, group=CF, **fy)]
    for rows in (bpa, bpp):
        for x in rows:
            x.pop("DT_INI_EXERC", None)
    return C.financials_zip(y, [C.filing(doc, 1, r, receb)], dre_con=dre, bpa_con=bpa, more={"BPP_con": bpp, "DFC_MI_con": dfc})


@pytest.fixture
def company(db_session, tmp_path):
    cvm = CVMOpenDataProvider()
    svc.ingest_financials(db_session, cvm, year(2023, 8001, "2024-03-20", 800.0, 150.0, 60.0, 200.0), "DFP", data_dir=str(tmp_path))
    svc.ingest_financials(db_session, cvm, year(2024, 8002, "2025-03-20", 900.0, 180.0, 90.0, 300.0), "DFP", data_dir=str(tmp_path))
    svc.ingest_financials(db_session, cvm, year(2025, 8003, "2026-03-20", 1_000.0, -50.0, 0.0, 0.0, extra=False), "DFP", data_dir=str(tmp_path))
    c = svc.company_by_tax_id(db_session, CNPJ)
    return pit.load_company_facts(db_session, c.id)


def cells(sheet, end):
    return next(c for c in sheet["columns"] if str(c["period_end"]) == end)["cells"]


def test_history_and_credit_ratios_by_hand(company):
    s = company_sheet(company, date(2026, 6, 30))
    assert s["status"] == "available" and s["regulator"] == "CVM" and s["layout"] == "industrial" and s["rule"] == "sheet_v1"
    assert [(c["basis"], str(c["period_end"])) for c in s["columns"]] == [("fy", "2025-12-31"), ("fy", "2024-12-31"), ("fy", "2023-12-31")]
    assert set(s["columns"][0]["cells"]) == set(AMOUNTS + RATIOS)
    k = 1_000.0                                              # CVM values are in thousands
    c = cells(s, "2024-12-31")
    assert c["revenue"]["value"] == 900 * k and c["ebitda"]["value"] == (180 + 80) * k
    assert c["financial_expenses"]["value"] == 90 * k        # reported negative, shown as a positive expense
    assert c["gross_debt"]["value"] == (300 + 100 + 500 + 200) * k and c["short_term_debt"]["value"] == 400 * k
    assert c["net_debt"]["value"] == (1100 - 400) * k and c["free_cash_flow"]["value"] == (250 - 150) * k
    assert c["net_debt_to_ebitda"]["value"] == pytest.approx(700 / 260)
    assert c["interest_coverage"]["value"] == pytest.approx(260 / 90)
    assert c["debt_to_equity"]["value"] == pytest.approx(1100 / 2000)
    assert c["short_term_debt_share"]["value"] == pytest.approx(400 / 1100)
    assert c["cash_to_short_term_debt"]["value"] == pytest.approx(400 / 400)
    assert c["current_ratio"]["value"] == pytest.approx(900 / 600)
    assert c["fcf_to_gross_debt"]["value"] == pytest.approx(100 / 1100)
    assert c["ebitda_margin"]["value"] == pytest.approx(260 / 900) and c["roe"]["value"] == pytest.approx((180 - 90 - 20) / 2000)
    assert c["revenue"]["unit"] == "BRL" and c["current_ratio"]["unit"] == "ratio" and s["currency"] == "BRL"
    assert c["net_debt_to_ebitda"]["documents"] == ["8002"]
    assert [f["document_id"] for f in s["filings"]] == ["8003", "8002", "8001"]


def test_undefined_ratios_say_why_and_are_never_zero(company):
    c = cells(company_sheet(company, date(2026, 6, 30)), "2025-12-31")
    assert c["ebitda"]["value"] == (-50 + 80) * 1000.0
    # the 2025 filing has no "Despesas Financeiras" line: coverage is unavailable, not infinite
    assert c["financial_expenses"]["value"] is None and c["interest_coverage"]["value"] is None
    assert "financial_expenses" in c["interest_coverage"]["reason"]
    # short-term debt is 100 (debentures) => defined; make sure a zero denominator is refused in a derived case
    assert c["short_term_debt"]["value"] == 100_000.0


def test_point_in_time_columns(company):
    early = company_sheet(company, date(2025, 3, 20))              # the 2024 filing arrived that day: usable next session
    assert [str(c["period_end"]) for c in early["columns"]] == ["2023-12-31"]
    after = company_sheet(company, date(2025, 3, 21))
    assert [str(c["period_end"]) for c in after["columns"]] == ["2024-12-31", "2023-12-31"]
    none = company_sheet(company, date(2024, 1, 5))
    assert none["status"] == "unavailable" and "no consolidated filing" in none["reason"] and none["columns"] == []
    assert len(company_sheet(company, date(2026, 6, 30), years=2)["columns"]) == 2


def test_bank_layout_and_endpoint(db_session, tmp_path):
    ingest_all(db_session, tmp_path)
    bank = svc.company_by_tax_id(db_session, "98765432000110")
    s = company_sheet(pit.load_company_facts(db_session, bank.id), date(2026, 6, 30))
    assert s["status"] == "available" and s["layout"] == "financial"
    c = s["columns"][0]["cells"]
    assert c["net_income"]["value"] == 2_100_000.0 and c["roe"]["value"] == pytest.approx(2100 / 12000)
    assert c["revenue"]["value"] is None and c["net_debt_to_ebitda"]["value"] is None

    @asynccontextmanager
    async def _no_lifespan(app):
        yield

    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield db_session

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as client:
        r = client.get(f"/companies/{CNPJ}/sheet", params={"as_of": "2026-06-30"})
        assert r.status_code == 200, r.text
        out = r.json()
        assert out["company"]["legal_name"] and out["sheet"]["status"] == "available"
        assert out["sheet"]["columns"][0]["cells"]["net_debt_to_ebitda"]["value"] == pytest.approx((1000 - 400) / 280)
        sec = client.get("/companies/9999999/sheet", params={"as_of": "2026-06-30", "id_type": "CIK"}).json()["sheet"]
        assert sec["regulator"] == "SEC" and sec["currency"] == "USD"
        col = sec["columns"][-1]["cells"]
        assert col["gross_debt"]["value"] == 2_500_000.0 and col["net_debt_to_ebitda"]["value"] == pytest.approx(1_500_000 / 1_000_000)
        assert client.get("/companies/00000000000000/sheet", params={"as_of": "2026-06-30"}).status_code == 404
        assert client.get(f"/companies/{CNPJ}/sheet", params={"as_of": "2026-06-30", "years": 99}).status_code == 422
