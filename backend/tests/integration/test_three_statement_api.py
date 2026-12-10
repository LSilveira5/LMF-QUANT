# ruff: noqa: E501
"""Three-statement model by spreadsheet: template from the reported statements, upload, results (JSON and workbook)."""

import io

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from lmf_quant.api import main as api_main
from lmf_quant.database.session import get_session
from lmf_quant.valuation import three_statement as ts
from lmf_quant.valuation import workbook as wbk
from tests.integration.test_company_sheet import CNPJ, company, year  # noqa: F401

pytestmark = pytest.mark.integration
BASE = {"revenue": 1000.0, "cash": 100.0, "nwc": 150.0, "fixed_assets": 800.0, "debt": 400.0, "equity": 500.0,
        "wacc": 0.12, "terminal_growth": 0.03, "minority_interest": 10.0, "shares": 100.0}
YEAR = {"growth": 0.10, "ebitda_margin": 0.25, "da_pct": 0.05, "capex_pct": 0.06, "nwc_pct": 0.15, "interest_rate": 0.10,
        "cash_yield": 0.05, "tax_rate": 0.30, "net_borrowing": 0.0, "payout": 0.5}


def _clear(wb, column):                                       # (cell(value=None) does not clear a cell in openpyxl)
    for r in range(2, 12):
        wb["Premissas"].cell(row=r, column=column).value = None


def _edit(content: bytes, fn) -> bytes:
    wb = load_workbook(io.BytesIO(content))
    fn(wb)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_workbook_round_trip_matches_the_model():
    filled = wbk.template(BASE, 3, YEAR)
    inp = wbk.read(filled)
    assert inp.base == {k: BASE[k] for k in ts.BASE_KEYS} and inp.years == [YEAR] * 3 and inp.shares == 100.0 and inp.wacc == 0.12
    direct = ts.run(inp)
    out = load_workbook(io.BytesIO(wbk.with_results(filled, direct)))
    assert {"Leia-me", "Base", "Premissas", "Historico", "DRE", "Fluxo de caixa", "Balanço", "Crédito", "Valuation"} <= set(out.sheetnames)
    assert out["DRE"]["B2"].value == pytest.approx(1100.0) and out["DRE"]["A10"].value == "Lucro líquido" and out["DRE"]["B10"].value == pytest.approx(129.5)
    assert out["Balanço"]["B2"].value == 100.0 and out["Balanço"]["C8"].value == pytest.approx(0.0, abs=1e-9)     # base column, then the check row
    assert out["Valuation"]["B17"].value == pytest.approx(direct["valuation"]["value_per_share"])
    # a second pass over the result workbook gives the same answer (result sheets are replaced, inputs untouched)
    again = wbk.read(wbk.with_results(wbk.with_results(filled, direct), direct))
    assert again == inp
    # fewer years: the trailing columns emptied
    two = _edit(filled, lambda wb: _clear(wb, 5))
    assert len(wbk.read(two).years) == 2


@pytest.mark.parametrize("change, needle", [
    (lambda wb: wb["Premissas"].__setitem__("D4", None), "aba Premissas, célula D4"),
    (lambda wb: wb["Base"].__setitem__("C8", "doze"), "não numérico em aba Base, célula C8"),
    (lambda wb: wb.remove(wb["Premissas"]), "não tem a aba Premissas"),
    (lambda wb: wb["Base"].__setitem__("A3", "caixa"), "faltam as linhas ['cash']"),
    (lambda wb: _clear(wb, 3), "nenhum ano preenchido"),
])
def test_workbook_problems_name_the_cell(change, needle):
    with pytest.raises(wbk.WorkbookError) as e:
        wbk.read(_edit(wbk.template(BASE, 3, YEAR), change))
    assert needle in str(e.value)
    with pytest.raises(wbk.WorkbookError, match="abrir o arquivo"):
        wbk.read(b"not a workbook")


@pytest.fixture
def client(db_session, company):  # noqa: F811
    app = api_main.create_app()

    def _session():
        yield db_session

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c


def test_template_upload_and_results(client):
    r = client.get(f"/valuation/model/{CNPJ}/template", params={"years": 4})
    assert r.status_code == 200, r.text
    assert "spreadsheetml" in r.headers["content-type"] and ".xlsx" in r.headers["content-disposition"]
    wb = load_workbook(io.BytesIO(r.content))
    base = {wb["Base"].cell(row=i, column=1).value: wb["Base"].cell(row=i, column=3).value for i in range(2, 12)}
    assert base["revenue"] and base["revenue"] > 0 and base["wacc"] is None and base["terminal_growth"] is None   # the user's, never suggested
    assert [wb["Premissas"].cell(row=1, column=c).value for c in range(3, 7)] == ["Ano 1", "Ano 2", "Ano 3", "Ano 4"]
    prem = {wb["Premissas"].cell(row=i, column=1).value: wb["Premissas"].cell(row=i, column=3).value for i in range(2, 12)}
    assert prem["cash_yield"] is None and prem["payout"] is None and prem["net_borrowing"] == 0
    assert wb["Historico"].max_column >= 2
    # as downloaded it is incomplete: the answer says which cell
    r1 = client.post("/valuation/model", files={"file": ("m.xlsx", r.content)})
    assert r1.status_code == 422 and "Falta preencher" in r1.text

    def fill(w):
        for i in range(2, 12):
            k = w["Base"].cell(row=i, column=1).value
            if w["Base"].cell(row=i, column=3).value is None and k != "shares":
                w["Base"].cell(row=i, column=3, value={"wacc": 0.14, "terminal_growth": 0.04}.get(k, BASE[k]))
        for i in range(2, 12):
            k = w["Premissas"].cell(row=i, column=1).value
            for col in range(3, 7):
                if w["Premissas"].cell(row=i, column=col).value is None:
                    w["Premissas"].cell(row=i, column=col, value=YEAR[k])
    filled = _edit(r.content, fill)
    ok = client.post("/valuation/model", files={"file": ("m.xlsx", filled)})
    assert ok.status_code == 200, ok.text
    out = ok.json()
    assert out["rule"] == "three_statement_v1" and len(out["years"]) == 4
    assert all(abs(y["balance_check"]) < 1e-6 * max(1.0, abs(y["equity"])) for y in out["years"])
    assert out["valuation"]["wacc"] == 0.14 and out["base"]["revenue"] == base["revenue"]
    x = client.post("/valuation/model", params={"format": "xlsx"}, files={"file": ("m.xlsx", filled)})
    assert x.status_code == 200 and "Valuation" in load_workbook(io.BytesIO(x.content)).sheetnames
    bad = _edit(filled, lambda w: w["Base"].cell(row=8, column=3, value=0.01))
    r2 = client.post("/valuation/model", files={"file": ("m.xlsx", bad)})
    assert r2.status_code == 422 and "above terminal growth" in r2.text
    assert client.get("/valuation/model/00000000000000/template").status_code == 404
    assert client.post("/valuation/model", params={"format": "pdf"}, files={"file": ("m.xlsx", filled)}).status_code == 422
