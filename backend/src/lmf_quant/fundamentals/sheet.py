"""Company sheet (v2.0): financial history and issuer-credit ratios of one company, as known on a date.

One table: columns are the last fiscal years (``fy``) and, when an interim filing is more recent than the last fiscal
year, the last twelve months (``ttm``); rows are normalized lines and ratios. Every number comes from the point-in-time
facts known on ``as_of`` (``pit.select_as_of``) through the same recipes as ``normalization`` and carries the filings it
used. Nothing is estimated, filled or carried from another period: a cell that cannot be computed says why.

Lines taken from ``normalization.RULES`` (definitions there): revenue, ebit, depreciation_amortization, pretax_income,
income_tax, net_income, operating_cash_flow, capex, total_assets, cash_and_investments, gross_debt, total_equity.

Lines defined HERE for the credit view (rule ``sheet_v1``; ``normalization.MAPPING_VERSION`` is not touched):
* financial_expenses: CVM DRE 3.06.02 "Despesas Financeiras" as a positive number; SEC InterestExpense (or
  InterestExpenseNonoperating / InterestExpenseDebt). CVM financial expenses include FX and monetary variation on debt,
  so they are broader than interest paid: coverage computed with them is the conservative reading.
* current_assets: CVM BPA 1.01 "Ativo Circulante"; SEC AssetsCurrent.
* current_liabilities: CVM BPP 2.01 "Passivo Circulante"; SEC LiabilitiesCurrent.
* short_term_debt: CVM BPP 2.01.04.01 + 2.01.04.02 (loans and debentures due within a year, leases excluded); SEC
  LongTermDebtCurrent + CommercialPaper + ShortTermBorrowings (the last two when reported).

Derived (flows and positions of one column refer to the SAME period end):
  ebitda = ebit + depreciation_amortization          net_debt = gross_debt - cash_and_investments
  free_cash_flow = operating_cash_flow - capex       margins = line / revenue (revenue > 0)
  roe = net_income / total_equity (equity > 0)
  net_debt_to_ebitda = net_debt / ebitda (ebitda > 0)
  interest_coverage = ebitda / financial_expenses (financial_expenses > 0)
  debt_to_equity = gross_debt / total_equity (equity > 0)
  short_term_debt_share = short_term_debt / gross_debt (gross_debt > 0)
  cash_to_short_term_debt = cash_and_investments / short_term_debt (short_term_debt > 0)
  current_ratio = current_assets / current_liabilities (current_liabilities > 0)
  fcf_to_gross_debt = free_cash_flow / gross_debt (gross_debt > 0)
A ratio with a non-positive denominator is NOT AVAILABLE (never clamped, never shown as zero or infinity).

Historical columns show each year AS KNOWN ON ``as_of`` (a later restatement replaces the original figure); to see what
was known earlier, ask with an earlier ``as_of``.

Financial institutions: revenue, EBIT and loan debt do not exist in their statement layout, so those rows and every
debt / EBITDA ratio are not available; ``layout`` says ``financial`` and the reader is told why.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from lmf_quant.fundamentals.normalization import (
    _NA,
    MAPPING_VERSION,
    RULES,
    Concept,
    _candidates,
    _cvm,
    _one,
    _recipe,
    _sec,
)
from lmf_quant.fundamentals.pit import select_as_of

RULE = "sheet_v1"
MAX_YEARS = 10

EXTRA: dict[str, Concept] = {c.name: c for c in [
    Concept("financial_expenses", "flow", {
        "CVM": ((_one("financial_expenses", _cvm("3.06.02", "DRE", "Despesas Financeiras", sign=-1.0)),),),
        "SEC": ((_one("financial_expenses", *_sec("InterestExpense", "InterestExpenseNonoperating",
                                                  "InterestExpenseDebt")),),)}),
    Concept("current_assets", "position", {
        "CVM": ((_one("current_assets", _cvm("1.01", "BPA", "Ativo Circulante")),),),
        "SEC": ((_one("current_assets", *_sec("AssetsCurrent")),),)}),
    Concept("current_liabilities", "position", {
        "CVM": ((_one("current_liabilities", _cvm("2.01", "BPP", "Passivo Circulante")),),),
        "SEC": ((_one("current_liabilities", *_sec("LiabilitiesCurrent")),),)}),
    Concept("short_term_debt", "position", {
        "CVM": ((_one("loans_current", _cvm("2.01.04.01", "BPP", "Empréstimos e Financiamentos")),
                 _one("debentures_current", _cvm("2.01.04.02", "BPP", "Debêntures"))),),
        "SEC": ((_one("long_term_debt_current", *_sec("LongTermDebtCurrent")),
                 _one("commercial_paper", *_sec("CommercialPaper"), required=False),
                 _one("short_term_borrowings", *_sec("ShortTermBorrowings"), required=False)),)}),
]}
CONCEPTS = {**{k: RULES[k] for k in ("revenue", "ebit", "depreciation_amortization", "pretax_income", "income_tax",
                                     "net_income", "operating_cash_flow", "capex", "total_assets",
                                     "cash_and_investments", "gross_debt", "total_equity")}, **EXTRA}
AMOUNTS = ("revenue", "ebit", "depreciation_amortization", "ebitda", "financial_expenses", "pretax_income",
           "income_tax", "net_income", "operating_cash_flow", "capex", "free_cash_flow", "total_assets",
           "current_assets", "cash_and_investments", "current_liabilities", "short_term_debt", "gross_debt", "net_debt",
           "total_equity")
RATIOS = ("ebitda_margin", "ebit_margin", "net_margin", "roe", "net_debt_to_ebitda", "interest_coverage",
          "debt_to_equity", "short_term_debt_share", "cash_to_short_term_debt", "current_ratio", "fcf_to_gross_debt")
# rows that only exist in an industrial / commercial layout: missing in ALL columns => financial institution
INDUSTRIAL = ("revenue", "ebit", "gross_debt")


def _cell(value=None, reason=None, unit=None, docs=()) -> dict:
    return {"value": None if value is None else float(value), "reason": reason, "unit": unit, "documents": sorted(docs)}


def _line(known: pd.DataFrame, name: str, regulator: str, basis: str, end: date) -> dict:
    concept = CONCEPTS[name]
    recipes = concept.recipes.get(regulator)
    if not recipes:
        return _cell(reason=f"{name} has no {regulator} mapping")
    try:
        for start, e in _candidates(known, concept, recipes, basis):
            if e != end:
                continue
            for recipe in recipes:
                got = _recipe(known, concept, recipe, basis, start, e)
                if got is not None:
                    value, comps, unit = got
                    docs = {str(c["source_document"]) for c in comps if c.get("source_document")}
                    return _cell(value, None, unit, docs)
    except _NA as exc:
        return _cell(reason=str(exc))
    kind = "balance sheet" if concept.kind == "position" else ("fiscal year" if basis == "fy" else "twelve months")
    return _cell(reason=f"not reported for the {kind} ending {end} in the filings known on the date asked")


def _derive(cells: dict[str, dict]) -> None:
    def val(k):
        return cells[k]["value"]

    def unit(*ks):
        return next((cells[k]["unit"] for k in ks if cells[k]["unit"]), None)

    def docs(*ks):
        return {d for k in ks for d in cells[k]["documents"]}

    def need(*ks):
        return "; ".join(f"{k}: {cells[k]['reason']}" for k in ks if val(k) is None)

    def combine(name, parts, fn):
        missing = need(*parts)
        cells[name] = (_cell(reason=missing) if missing
                       else _cell(fn(*[val(p) for p in parts]), None, unit(*parts), docs(*parts)))

    def ratio(name, num, den, what):
        missing = need(num, den)
        if missing:
            cells[name] = _cell(reason=missing)
        elif val(den) <= 0:
            cells[name] = _cell(reason=f"{what} is {val(den):,.0f} (not positive): the ratio is undefined")
        else:
            cells[name] = _cell(val(num) / val(den), None, "ratio", docs(num, den))

    combine("ebitda", ("ebit", "depreciation_amortization"), lambda a, b: a + b)
    combine("net_debt", ("gross_debt", "cash_and_investments"), lambda a, b: a - b)
    combine("free_cash_flow", ("operating_cash_flow", "capex"), lambda a, b: a - b)
    ratio("ebitda_margin", "ebitda", "revenue", "revenue")
    ratio("ebit_margin", "ebit", "revenue", "revenue")
    ratio("net_margin", "net_income", "revenue", "revenue")
    ratio("roe", "net_income", "total_equity", "total equity")
    ratio("net_debt_to_ebitda", "net_debt", "ebitda", "EBITDA")
    ratio("interest_coverage", "ebitda", "financial_expenses", "financial expenses")
    ratio("debt_to_equity", "gross_debt", "total_equity", "total equity")
    ratio("short_term_debt_share", "short_term_debt", "gross_debt", "gross debt")
    ratio("cash_to_short_term_debt", "cash_and_investments", "short_term_debt", "short-term debt")
    ratio("current_ratio", "current_assets", "current_liabilities", "current liabilities")
    ratio("fcf_to_gross_debt", "free_cash_flow", "gross_debt", "gross debt")


def _ends(known: pd.DataFrame, regulator: str, basis: str) -> list[date]:
    out = set()
    for name in ("net_income", "revenue"):
        recipes = RULES[name].recipes.get(regulator)
        if recipes:
            out |= {e for _, e in _candidates(known, RULES[name], recipes, basis)}
    return sorted(out, reverse=True)


def _column(known: pd.DataFrame, regulator: str, basis: str, end: date) -> dict:
    cells = {name: _line(known, name, regulator, basis, end) for name in CONCEPTS}
    _derive(cells)
    docs = sorted({d for c in cells.values() for d in c["documents"]})
    return {"basis": basis, "period_end": end, "cells": {k: cells[k] for k in AMOUNTS + RATIOS}, "documents": docs}


def company_sheet(facts: pd.DataFrame, as_of: date, years: int = 5, regulator: str | None = None) -> dict:
    """Sheet of a company from a frame of its facts (``pit.load_company_facts``), as known on ``as_of``."""
    years = max(1, min(int(years), MAX_YEARS))
    base = {"rule": RULE, "mapping_version": MAPPING_VERSION, "as_of": as_of, "amounts": list(AMOUNTS),
            "ratios": list(RATIOS), "columns": [], "currency": None, "regulator": None, "layout": None, "filings": [],
            "status": "unavailable", "reason": None}
    known = select_as_of(facts, as_of, scope="con")
    regs = sorted(set(known["regulator"])) if len(known) else []
    reg = regulator or (regs[0] if len(regs) == 1 else None)
    if reg is None:
        base["reason"] = ("no consolidated filing of this company was public on the date asked" if not regs
                          else f"facts from several regulators {regs}; choose one")
        return base
    known = known[known["regulator"] == reg]
    fy = _ends(known, reg, "fy")[:years]
    ttm = _ends(known, reg, "ttm")
    columns = [_column(known, reg, "fy", e) for e in fy]
    if ttm and (not fy or ttm[0] > fy[0]):
        latest = _column(known, reg, "ttm", ttm[0])
        if latest["cells"]["net_income"]["value"] is not None or latest["cells"]["revenue"]["value"] is not None:
            columns.insert(0, latest)
    if not columns:
        base.update(regulator=reg, reason="no annual or twelve-month income statement was public on the date asked")
        return base
    units = {c["unit"] for col in columns for k, c in col["cells"].items() if k in AMOUNTS and c["unit"]}
    used = {d for col in columns for d in col["documents"]}
    filings = (known[known["document_id"].astype(str).isin(used)]
               [["document_id", "form_type", "period_end", "filing_date", "availability_date"]].copy())
    filings["document_id"] = filings["document_id"].astype(str)
    filings = (filings.sort_values("period_end").groupby("document_id", as_index=False)
               .agg(form_type=("form_type", "first"), report_period=("period_end", "max"),
                    filing_date=("filing_date", "first"), availability_date=("availability_date", "first"))
               .sort_values(["availability_date", "document_id"], ascending=False))
    industrial = any(col["cells"][k]["value"] is not None for col in columns for k in INDUSTRIAL)
    base.update(status="available", regulator=reg, columns=columns,
                currency=units.pop() if len(units) == 1 else None,
                layout="industrial" if industrial else "financial", filings=filings.to_dict("records"))
    if len(units) > 1:
        base["reason"] = f"amounts reported in several units {sorted(units)}: columns are not comparable"
    return base
