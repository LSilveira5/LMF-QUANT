"""Synthetic filers for the phase B tests (values SYNTHETIC; layouts exact - see cvm_files.py / sec_files.py):

* CVM industrial company (CNPJ 12.345.678/0001-95): DFP 2025 received 2026-03-15 (a Sunday -> usable 2026-03-16),
  values in thousands (ESCALA_MOEDA = MIL);
* CVM bank (CNPJ 98.765.432/0001-10): bank layout (3.05 = pre-tax result, equity in 2.07);
* SEC filer TESTCO INC (CIK 9999999): 10-K FY2025 accepted 2026-02-20 10:00 ET (-> same session), 10-Q Q1 2026
  accepted 2026-05-01 16:30 ET (after the 15:30 cut-off -> next session 2026-05-04).
"""

from __future__ import annotations

from lmf_quant.fundamentals.cvm import CVMOpenDataProvider
from lmf_quant.fundamentals.sec import SECEdgarProvider
from lmf_quant.services import fundamentals as svc
from tests import cvm_files as C
from tests import sec_files as S

BANK_CNPJ = "98.765.432/0001-10"
BS = "DF Consolidado - Balanço Patrimonial"
CF = "DF Consolidado - Demonstração do Fluxo de Caixa (Método Indireto)"
FY = dict(start="2025-01-01")
K10, Q1 = "0009999999-26-000010", "0009999999-26-000020"


def cvm_industrial(version=1, doc=9001, receb="2026-03-15", revenue=1_000.0, ebit=200.0):
    v, r = version, "2025-12-31"
    L = C.line
    dre = [L(r, v, "3.01", "Receita de Venda de Bens e/ou Serviços", revenue, r, **FY),
           L(r, v, "3.05", "Resultado Antes do Resultado Financeiro e dos Tributos", ebit, r, **FY),
           L(r, v, "3.07", "Resultado Antes dos Tributos sobre o Lucro", 150.0, r, **FY),
           L(r, v, "3.08", "Imposto de Renda e Contribuição Social sobre o Lucro", -45.0, r, **FY),
           L(r, v, "3.11", "Lucro/Prejuízo Consolidado do Período", 105.0, r, **FY)]
    bpa = [L(r, v, "1", "Ativo Total", 5_000.0, r, group=BS),
           L(r, v, "1.01.01", "Caixa e Equivalentes de Caixa", 300.0, r, group=BS),
           L(r, v, "1.01.02", "Aplicações Financeiras", 100.0, r, group=BS)]
    bpp = [L(r, v, "2.01.04.01", "Empréstimos e Financiamentos", 200.0, r, group=BS),
           L(r, v, "2.01.04.02", "Debêntures", 100.0, r, group=BS),
           L(r, v, "2.01.04.03", "Financiamento por Arrendamento", 999.0, r, group=BS),     # leases: excluded
           L(r, v, "2.02.01.01", "Empréstimos e Financiamentos", 500.0, r, group=BS),
           L(r, v, "2.02.01.02", "Debêntures", 200.0, r, group=BS),
           L(r, v, "2.03", "Patrimônio Líquido Consolidado", 2_000.0, r, group=BS)]
    dfc = [L(r, v, "6.01", "Caixa Líquido Atividades Operacionais", 250.0, r, group=CF, **FY),
           L(r, v, "6.01.01.02", "Depreciação e amortização", 80.0, r, group=CF, **FY),
           L(r, v, "6.02.01", "Aquisição de imobilizado", -120.0, r, group=CF, **FY),
           L(r, v, "6.02.02", "Aquisição de intangível", -30.0, r, group=CF, **FY),
           L(r, v, "6.02.03", "Venda de imobilizado", 40.0, r, group=CF, **FY)]              # not capex
    for rows in (bpa, bpp):
        for x in rows:
            x.pop("DT_INI_EXERC", None)
    return C.financials_zip(2025, [C.filing(doc, v, r, receb)], dre_con=dre, bpa_con=bpa,
                            more={"BPP_con": bpp, "DFC_MI_con": dfc})


def cvm_bank():
    r, L = "2025-12-31", C.line
    kw = dict(cnpj=BANK_CNPJ)
    dre = [L(r, 1, "3.01", "Receitas de Intermediação Financeira", 9_000.0, r, **FY, **kw),
           L(r, 1, "3.05", "Resultado antes dos Tributos sobre o Lucro", 3_000.0, r, **FY, **kw),
           L(r, 1, "3.06", "Imposto de Renda e Contribuição Social sobre o Lucro", -900.0, r, **FY, **kw),
           L(r, 1, "3.11", "Lucro ou Prejuízo Líquido Consolidado do Período", 2_100.0, r, **FY, **kw)]
    bpa = [L(r, 1, "1", "Ativo Total", 90_000.0, r, group=BS, **kw)]
    bpp = [L(r, 1, "2.07", "Patrimônio Líquido Consolidado", 12_000.0, r, group=BS, **kw)]
    for rows in (bpa, bpp):
        for x in rows:
            x.pop("DT_INI_EXERC", None)
    return C.financials_zip(2025, [C.filing(7001, 1, r, "2026-02-10", cnpj=BANK_CNPJ, name="BANCO TESTE S.A.",
                                            code="088888")], dre_con=dre, bpa_con=bpa, more={"BPP_con": bpp})


def sec_testco(q1=True, revenue=5_000_000.0):
    f = S.fact
    fy = dict(start="2025-01-01", accn=K10, form="10-K", filed="2026-02-20")
    at = dict(accn=K10, form="10-K", filed="2026-02-20")
    facts = {"Revenues": [f(revenue, "2025-12-31", **fy)],
             "OperatingIncomeLoss": [f(900_000.0, "2025-12-31", **fy)],
             "DepreciationDepletionAndAmortization": [f(100_000.0, "2025-12-31", **fy)],
             "NetIncomeLoss": [f(600_000.0, "2025-12-31", **fy)],
             "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest":
                 [f(800_000.0, "2025-12-31", **fy)],
             "IncomeTaxExpenseBenefit": [f(200_000.0, "2025-12-31", **fy)],
             "Assets": [f(10_000_000.0, "2025-12-31", **at)],
             "StockholdersEquity": [f(4_000_000.0, "2025-12-31", **at)],
             "LongTermDebt": [f(2_000_000.0, "2025-12-31", **at)],
             "CommercialPaper": [f(500_000.0, "2025-12-31", **at)],
             "CashAndCashEquivalentsAtCarryingValue": [f(700_000.0, "2025-12-31", **at)],
             "MarketableSecuritiesCurrent": [f(300_000.0, "2025-12-31", **at)],
             "NetCashProvidedByUsedInOperatingActivities": [f(1_000_000.0, "2025-12-31", **fy)],
             "PaymentsToAcquirePropertyPlantAndEquipment": [f(250_000.0, "2025-12-31", **fy)]}
    filings = [S.filing(K10, "10-K", "2026-02-20", "2025-12-31", "2026-02-20T15:00:00.000Z")]
    if q1:
        q = dict(accn=Q1, form="10-Q", filed="2026-05-01", fy=2026, fp="Q1")
        facts["Revenues"] += [f(1_400_000.0, "2026-03-31", start="2026-01-01", **q),
                              f(1_200_000.0, "2025-03-31", start="2025-01-01", **q)]
        filings.append(S.filing(Q1, "10-Q", "2026-05-01", "2026-03-31", "2026-05-01T20:30:00.000Z"))
    return S.bundle(filings, facts)


def ingest_all(session, data_dir) -> dict:
    cvm, sec = CVMOpenDataProvider(), SECEdgarProvider(user_agent="lmf-quant test test@example.org")
    svc.ingest_financials(session, cvm, cvm_industrial(), "DFP", data_dir=str(data_dir))
    svc.ingest_financials(session, cvm, cvm_bank(), "DFP", data_dir=str(data_dir))
    out = svc.ingest_sec_company(session, sec, raw=sec_testco(), data_dir=str(data_dir))
    ids = {"cvm": svc.company_by_tax_id(session, "12345678000195").id,
           "bank": svc.company_by_tax_id(session, "98765432000110").id, "sec": out["company_id"]}
    return ids


def sec_filer(cik: str, ein: str, name: str, years: list[dict], shares: list[tuple] = (), tickers=None):
    """A US filer with one 10-K per fiscal (calendar) year. ``years``: dicts with fy (int), accepted (ISO UTC),
    ebit, tax, pretax, equity, debt, cash (USD). ROIC = ebit x (1 - tax/pretax) / (equity + debt - cash).
    ``shares``: (count date, filed, accn, value) cover-page share counts."""
    f = S.fact
    facts: dict[str, list] = {k: [] for k in ("OperatingIncomeLoss", "IncomeTaxExpenseBenefit", "StockholdersEquity",
                                              "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                                              "LongTermDebt", "CashAndCashEquivalentsAtCarryingValue",
                                              "DepreciationDepletionAndAmortization")}
    filings = []
    for y in years:
        accn = y.get("accn") or f"{cik.zfill(10)}-{y['fy'] % 100 + 1:02d}-000010"
        fy, filed, form = y["fy"], y["accepted"][:10], y.get("form", "10-K")
        flow = dict(start=f"{fy}-01-01", accn=accn, form=form, filed=filed, fy=fy)
        pos = dict(accn=accn, form=form, filed=filed, fy=fy)
        end = f"{fy}-12-31"
        facts["OperatingIncomeLoss"].append(f(y["ebit"], end, **flow))
        facts["IncomeTaxExpenseBenefit"].append(f(y["tax"], end, **flow))
        facts["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"].append(
            f(y["pretax"], end, **flow))
        facts["DepreciationDepletionAndAmortization"].append(f(y.get("da", 10.0), end, **flow))
        facts["StockholdersEquity"].append(f(y["equity"], end, **pos))
        facts["LongTermDebt"].append(f(y["debt"], end, **pos))
        facts["CashAndCashEquivalentsAtCarryingValue"].append(f(y["cash"], end, **pos))
        filings.append(S.filing(accn, form, filed, end, y["accepted"]))
    dei = {"EntityCommonStockSharesOutstanding": [f(v, d, accn, "10-K", filed) for d, filed, accn, v in shares]}
    return S.bundle(filings, facts, cik=cik, name=name, ein=ein, dei=dei if shares else None, tickers=tickers)
