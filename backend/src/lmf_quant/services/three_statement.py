"""Three-statement model service (v2.0): the pre-filled spreadsheet of a company and the run of an uploaded one.

``prefill`` reads the company sheet as known on a date and returns what the template starts with. Every number is
either reported or a plain ratio of reported numbers of the past; what the statements cannot answer (discount rate,
terminal growth, cash yield, payout) is left BLANK for the user. Financial institutions are refused (as in the DCF).
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.services import valuation as val
from lmf_quant.valuation import three_statement as ts
from lmf_quant.valuation import workbook as wbk

HISTORY_ROWS = (("revenue", "Receita líquida"), ("ebitda", "EBITDA"), ("ebit", "EBIT"),
                ("depreciation_amortization", "Depreciação e amortização"),
                ("financial_expenses", "Despesas financeiras"), ("net_income", "Lucro líquido"),
                ("operating_cash_flow", "Caixa das operações"), ("capex", "Investimentos (capex)"),
                ("total_assets", "Ativo total"), ("current_assets", "Ativo circulante"),
                ("cash_and_investments", "Caixa e aplicações"), ("current_liabilities", "Passivo circulante"),
                ("short_term_debt", "Dívida de curto prazo"), ("gross_debt", "Dívida bruta"),
                ("total_equity", "Patrimônio líquido"))


def prefill(facts: pd.DataFrame, as_of: date) -> dict:
    """{base, yearly, history, currency, notes}; raises DataUnavailableError when there is no usable statement."""
    start = val.base(facts, as_of)
    if start["status"] != "available":
        raise DataUnavailableError(f"DATA NOT AVAILABLE: {start['reason']}")
    sheet = val.company_sheet(facts, as_of, 5)
    cols = sheet["columns"]
    first = cols[0]
    v = lambda k: first["cells"][k]["value"]                                         # noqa: E731
    rev, cash, debt = v("revenue"), v("cash_and_investments"), v("gross_debt")
    ca, cl, std, ta = v("current_assets"), v("current_liabilities"), v("short_term_debt"), v("total_assets")
    # non-cash working capital: current assets without cash, minus current liabilities without short-term debt
    nwc = None if None in (ca, cl, cash) else (ca - cash) - (cl - (std or 0.0))
    fixed = None if None in (ta, ca) else ta - ca
    base = {"revenue": rev, "cash": cash, "nwc": nwc, "fixed_assets": fixed, "debt": debt,
            "equity": v("total_equity"), "minority_interest": start["minority_interest"] or 0.0,
            "shares": start["shares"]}
    ref = start["history_reference"]
    margins = [c["cells"]["ebitda_margin"]["value"] for c in cols if c["basis"] == "fy"]
    fin = v("financial_expenses")
    yearly = {"growth": ref.get("growth"), "ebitda_margin": val._median(margins), "da_pct": ref.get("da_pct"),
              "capex_pct": ref.get("capex_pct"), "tax_rate": ref.get("tax_rate"),
              "nwc_pct": None if nwc is None or not rev else nwc / rev,
              # what the latest period paid on its closing debt (a description of the past)
              "interest_rate": None if fin is None or not debt or debt <= 0 or fin < 0 else fin / debt,
              "net_borrowing": 0.0, "cash_yield": None, "payout": None}
    history = [{"label": f"{c['period_end']}" + (" (12 meses)" if c["basis"] != "fy" else ""),
                "values": {label: c["cells"][k]["value"] for k, label in HISTORY_ROWS}} for c in cols]
    return {"base": base, "yearly": yearly, "history": history, "currency": sheet["currency"]}


def template(facts: pd.DataFrame, as_of: date, years: int, company: str) -> bytes:
    pre = prefill(facts, as_of)
    return wbk.template(pre["base"], years, pre["yearly"], pre["history"], company=company, as_of=as_of,
                        currency=pre["currency"])


def run(content: bytes) -> dict:
    """Result of an uploaded workbook; a problem in it is a ValidationError with the cell or the rule that failed."""
    try:
        return ts.run(wbk.read(content))
    except (wbk.WorkbookError, ts.ModelError) as e:
        raise ValidationError(str(e)) from None


def run_workbook(content: bytes) -> bytes:
    return wbk.with_results(content, run(content))
