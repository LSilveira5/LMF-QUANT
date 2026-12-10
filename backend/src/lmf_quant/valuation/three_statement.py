"""Three-statement projection (rule ``three_statement_v1``): income statement, balance sheet and cash flow that
reconcile, and the DCF on top of them. Pure.

Base year 0 (reported, edited by the user in the spreadsheet):
    revenue, cash, nwc (non-cash working capital), fixed_assets (non-current assets), debt (gross), equity.
    other = equity - (cash + nwc + fixed_assets - debt): everything the model does not project (provisions, leases,
    deferred taxes, minorities...), kept CONSTANT. So the balance sheet closes at year 0 by construction.

Year t = 1..N, from the assumptions of that year:
    revenue      = revenue[t-1] x (1 + growth)
    ebitda       = revenue x ebitda_margin
    da           = revenue x da_pct                       (depreciation and amortization)
    ebit         = ebitda - da
    interest     = debt[t-1] x interest_rate              (on the opening debt)
    fin_income   = cash[t-1] x cash_yield                 (on the opening cash; 0 on negative cash)
    pretax       = ebit - interest + fin_income
    tax          = max(pretax, 0) x tax_rate              (a loss pays no tax; no tax credit is carried)
    net_income   = pretax - tax
    nwc          = revenue x nwc_pct                      (level, as a fraction of revenue)
    capex        = revenue x capex_pct
    cfo          = net_income + da - (nwc - nwc[t-1])
    cfi          = -capex
    dividends    = max(net_income, 0) x payout
    cff          = net_borrowing - dividends
    cash         = cash[t-1] + cfo + cfi + cff
    fixed_assets = fixed_assets[t-1] + capex - da
    debt         = debt[t-1] + net_borrowing
    equity       = equity[t-1] + net_income - dividends
Identity checked every year (``balance_check`` = 0 up to rounding): cash + nwc + fixed_assets - debt - other = equity.

The model does NOT invent financing: a negative cash balance is reported as a funding gap (warning), not covered by
an automatic revolver. Negative debt or negative fixed assets are refused.

Valuation: fcff = ebit x (1 - tax_rate) [tax only on positive ebit] + da - capex - delta nwc, discounted at ``wacc``
(end of year); Gordon terminal value on the last fcff; equity = EV - (debt0 - cash0) - minority_interest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

RULE = "three_statement_v1"
MAX_YEARS = 15
BASE_KEYS = ("revenue", "cash", "nwc", "fixed_assets", "debt", "equity")
YEAR_KEYS = ("growth", "ebitda_margin", "da_pct", "capex_pct", "nwc_pct", "interest_rate", "cash_yield", "tax_rate",
             "net_borrowing", "payout")
SCALAR_KEYS = ("wacc", "terminal_growth", "minority_interest", "shares")
LINES = {"income": ("revenue", "ebitda", "da", "ebit", "interest", "fin_income", "pretax", "tax", "net_income"),
         "cash_flow": ("net_income", "da", "delta_nwc", "cfo", "capex", "cfi", "net_borrowing", "dividends", "cff",
                       "delta_cash"),
         "balance": ("cash", "nwc", "fixed_assets", "debt", "other", "equity", "balance_check"),
         "credit": ("net_debt", "net_debt_to_ebitda", "interest_coverage"),
         "valuation": ("fcff", "discount_factor", "pv")}


class ModelError(ValueError):
    """An input the model refuses (user-facing message, in English; the workbook reader adds the cell)."""


@dataclass(frozen=True)
class Inputs:
    base: dict[str, float]
    years: list[dict[str, float]]
    wacc: float
    terminal_growth: float
    minority_interest: float = 0.0
    shares: float | None = None


def check(inp: Inputs) -> None:
    if not 1 <= len(inp.years) <= MAX_YEARS:
        raise ModelError(f"the projection needs between 1 and {MAX_YEARS} years")
    for k in BASE_KEYS:
        v = inp.base.get(k)
        if v is None or not math.isfinite(v):
            raise ModelError(f"base value '{k}' is missing")
    if inp.base["revenue"] <= 0:
        raise ModelError("base revenue must be positive")
    if inp.base["debt"] < 0 or inp.base["fixed_assets"] < 0:
        raise ModelError("base debt and fixed assets cannot be negative")
    for i, y in enumerate(inp.years, 1):
        for k in YEAR_KEYS:
            v = y.get(k)
            if v is None or not math.isfinite(v):
                raise ModelError(f"year {i}: '{k}' is missing")
        if y["growth"] <= -1:
            raise ModelError(f"year {i}: growth of -100% or less leaves no revenue")
        if not 0 <= y["tax_rate"] < 1:
            raise ModelError(f"year {i}: tax_rate must be in [0, 1)")
        if not 0 <= y["payout"] <= 1:
            raise ModelError(f"year {i}: payout must be between 0 and 1")
        if y["da_pct"] < 0 or y["capex_pct"] < 0 or y["interest_rate"] < 0 or y["cash_yield"] < 0:
            raise ModelError(f"year {i}: da_pct, capex_pct, interest_rate and cash_yield cannot be negative")
    for k, v in (("wacc", inp.wacc), ("terminal_growth", inp.terminal_growth),
                 ("minority_interest", inp.minority_interest)):
        if v is None or not math.isfinite(v):
            raise ModelError(f"'{k}' is missing")
    if inp.wacc <= inp.terminal_growth:
        raise ModelError(f"wacc ({inp.wacc:.2%}) must be above terminal growth ({inp.terminal_growth:.2%})")
    if inp.shares is not None and (not math.isfinite(inp.shares) or inp.shares <= 0):
        raise ModelError("shares must be positive when given")


def run(inp: Inputs) -> dict:
    check(inp)
    b = inp.base
    other = b["cash"] + b["nwc"] + b["fixed_assets"] - b["debt"] - b["equity"]
    prev = {**{k: float(b[k]) for k in BASE_KEYS}, "other": other}
    rows, warnings = [], []
    for t, a in enumerate(inp.years, 1):
        rev = prev["revenue"] * (1.0 + a["growth"])
        ebitda, da = rev * a["ebitda_margin"], rev * a["da_pct"]
        ebit = ebitda - da
        interest = prev["debt"] * a["interest_rate"]
        fin_income = max(prev["cash"], 0.0) * a["cash_yield"]
        pretax = ebit - interest + fin_income
        tax = max(pretax, 0.0) * a["tax_rate"]
        ni = pretax - tax
        nwc, capex = rev * a["nwc_pct"], rev * a["capex_pct"]
        d_nwc = nwc - prev["nwc"]
        cfo, cfi = ni + da - d_nwc, -capex
        dividends = max(ni, 0.0) * a["payout"]
        cff = a["net_borrowing"] - dividends
        cash = prev["cash"] + cfo + cfi + cff
        fixed = prev["fixed_assets"] + capex - da
        debt = prev["debt"] + a["net_borrowing"]
        equity = prev["equity"] + ni - dividends
        if debt < -1e-9:
            raise ModelError(f"year {t}: the repayment is larger than the debt outstanding ({prev['debt']:,.0f})")
        if fixed < -1e-9:
            raise ModelError(f"year {t}: depreciation exceeds the fixed assets (they would be negative)")
        fcff = ebit - max(ebit, 0.0) * a["tax_rate"] + da - capex - d_nwc
        df = (1.0 + inp.wacc) ** -t
        net_debt = debt - cash
        row = {"year": t, "revenue": rev, "ebitda": ebitda, "da": da, "ebit": ebit, "interest": interest,
               "fin_income": fin_income, "pretax": pretax, "tax": tax, "net_income": ni, "delta_nwc": d_nwc,
               "cfo": cfo, "capex": capex, "cfi": cfi, "net_borrowing": a["net_borrowing"], "dividends": dividends,
               "cff": cff, "delta_cash": cfo + cfi + cff, "cash": cash, "nwc": nwc, "fixed_assets": fixed,
               "debt": debt, "other": other, "equity": equity,
               "balance_check": cash + nwc + fixed - debt - other - equity, "net_debt": net_debt,
               "net_debt_to_ebitda": net_debt / ebitda if ebitda > 0 else None,
               "interest_coverage": ebitda / interest if interest > 0 else None,
               "fcff": fcff, "discount_factor": df, "pv": fcff * df}
        if cash < 0:
            warnings.append({"code": "cash_negative", "year": t, "amount": cash})
        rows.append(row)
        prev = {"revenue": rev, "cash": cash, "nwc": nwc, "fixed_assets": fixed, "debt": debt, "equity": equity,
                "other": other}
    last = rows[-1]
    val = {"status": "ok", "reason": None, "wacc": inp.wacc, "terminal_growth": inp.terminal_growth,
           "pv_explicit": sum(r["pv"] for r in rows), "terminal_value": None, "pv_terminal": None,
           "enterprise_value": None, "net_debt_base": b["debt"] - b["cash"],
           "minority_interest": inp.minority_interest, "equity_value": None, "shares": inp.shares,
           "value_per_share": None, "terminal_share": None}
    if last["fcff"] <= 0:
        val.update(status="refused", reason=f"the last projected free cash flow is {last['fcff']:,.0f} (not positive): "
                   "a perpetuity of it is not a valuation - extend or revise the projection")
    else:
        tv = last["fcff"] * (1.0 + inp.terminal_growth) / (inp.wacc - inp.terminal_growth)
        pv_tv = tv * last["discount_factor"]
        ev = val["pv_explicit"] + pv_tv
        eq = ev - val["net_debt_base"] - inp.minority_interest
        val.update(terminal_value=tv, pv_terminal=pv_tv, enterprise_value=ev, equity_value=eq,
                   value_per_share=eq / inp.shares if inp.shares else None,
                   terminal_share=pv_tv / ev if ev > 0 else None)
        if val["terminal_share"] is not None and val["terminal_share"] > 0.75:
            warnings.append({"code": "terminal_dominates", "share": val["terminal_share"]})
        if eq <= 0:
            warnings.append({"code": "equity_not_positive"})
    return {"rule": RULE, "base": {**{k: float(b[k]) for k in BASE_KEYS}, "other": other}, "years": rows,
            "valuation": val, "warnings": warnings, "lines": {k: list(v) for k, v in LINES.items()},
            "assumptions": {"years": inp.years, "wacc": inp.wacc, "terminal_growth": inp.terminal_growth,
                            "minority_interest": inp.minority_interest, "shares": inp.shares}}
