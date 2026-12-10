"""composicao_capital rows repeated in the CVM file (seen in the real 2025 DFP): identical repeats are read once,
disagreeing repeats reject the document - never a silent pick, never a failed import."""

from lmf_quant.fundamentals.cvm import CVMOpenDataProvider
from tests import cvm_files as C

OTHER = "98.765.432/0001-10"


def _parse(capital_rows):
    r = "2025-12-31"
    index = [C.filing(9001, 1, r, "2026-03-15"),
             C.filing(7001, 1, r, "2026-02-10", cnpj=OTHER, name="OUTRA S.A.", code="088888")]
    dre = [C.line(r, 1, "3.01", "Receita de Venda de Bens e/ou Serviços", 1.0, r, start="2025-01-01")]
    raw = C.financials_zip(2025, index, dre_con=dre, more={"composicao_capital": capital_rows})
    return CVMOpenDataProvider().parse_financials(raw, "DFP")


def _capital(parsed):
    f = parsed.facts
    return f[f["statement"] == "CAPITAL"]


def test_identical_repeat_is_read_once_and_counted():
    row = C.capital("2025-12-31", 1, 1_000_000, 400_000)
    parsed = _parse([row, dict(row)])
    cap = _capital(parsed)
    assert len(cap) == 6 and not cap.duplicated(["document_id", "account_code", "period_end"]).any()
    assert cap.set_index("account_code")["value"]["QT_ACAO_TOTAL_CAP_INTEGR"] == 1_400_000.0
    assert parsed.report["rejected"]["CAPITAL"] == {"repeated row of a document (identical, read once)": 1}


def test_disagreeing_repeat_rejects_that_document_only():
    a = C.capital("2025-12-31", 1, 1_000_000, 400_000)
    b = C.capital("2025-12-31", 1, 1_000_000, 500_000)
    other = C.capital("2025-12-31", 1, 7_000, 0, cnpj=OTHER)
    parsed = _parse([a, b, other])
    cap = _capital(parsed)
    assert set(cap["document_id"].astype(str)) == {"7001"} and len(cap) == 6
    assert parsed.report["rejected"]["CAPITAL"] == {
        "repeated rows of a document with different share counts (document rejected)": 1}


def test_no_repeat_reports_nothing():
    parsed = _parse([C.capital("2025-12-31", 1, 1_000_000, 0)])
    assert len(_capital(parsed)) == 6 and "CAPITAL" not in parsed.report.get("rejected", {})
