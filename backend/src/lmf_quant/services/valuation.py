"""Valuation service (rule ``valuation_v1``): the company's reported starting point and the DCF request.

``base`` reads the company sheet (``fundamentals.sheet``) as known on a date and returns the starting point of a DCF:
the base revenue, what the ratios WERE in the reported years, net debt, minority interest and the share count. The
``history_reference`` block is the median of the reported years - a description of the past offered as a starting
point for the user's assumptions, never a forecast. Financial institutions are refused: the free-cash-flow-to-firm
model does not describe a bank or an insurer.

``compute`` runs the user's assumption set through ``valuation.dcf``: base case, named scenarios (each a set of
overrides of the base), sensitivity grid, values implied by multiples the user typed, reverse DCF and Monte Carlo.
Nothing is stored. Every answer echoes the assumptions it used.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from lmf_quant.core.errors import ValidationError
from lmf_quant.fundamentals.normalization import normalized
from lmf_quant.fundamentals.sheet import company_sheet
from lmf_quant.valuation import dcf as m

RULE = "valuation_v1"
MAX_SCENARIOS = 6
MAX_GRID = 9

DISCLAIMER = ("A calculator of the assumptions typed in: growth, margins, discount rate and terminal value are the "
              "user's, not estimates of the platform. Not a forecast and not an investment recommendation.")


def _median(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else None


def base(facts: pd.DataFrame, as_of: date, years: int = 5) -> dict:
    """Starting point of a DCF from the reported statements as known on ``as_of``."""
    sheet = company_sheet(facts, as_of, years)
    out = {"rule": RULE, "as_of": as_of, "status": "unavailable", "reason": None, "currency": sheet["currency"],
           "regulator": sheet["regulator"], "base_period": None, "revenue0": None, "net_debt": None,
           "minority_interest": None, "shares": None, "history": [], "history_reference": {}, "notes": [],
           "documents": []}
    if sheet["status"] != "available":
        out["reason"] = sheet["reason"] or "no statements available on the date asked"
        return out
    if sheet["layout"] == "financial":
        out["reason"] = ("financial institution (bank or insurer): the free-cash-flow-to-firm DCF does not apply; "
                         "use the multiples (P / E, P / book) instead")
        return out
    cols = sheet["columns"]
    v = lambda col, k: col["cells"][k]["value"]                                      # noqa: E731
    first = cols[0]
    if v(first, "revenue") is None or v(first, "revenue") <= 0:
        out["reason"] = "the latest period has no positive revenue reported"
        return out
    hist = []
    for i, col in enumerate(cols):
        rev, ebit = v(col, "revenue"), v(col, "ebit")
        prev = next((v(c, "revenue") for c in cols[i + 1:] if c["basis"] == "fy" and v(c, "revenue")), None)
        pre, tax = v(col, "pretax_income"), v(col, "income_tax")
        ratio = lambda x: None if x is None or not rev or rev <= 0 else x / rev      # noqa: E731, B023
        hist.append({
            "basis": col["basis"], "period_end": col["period_end"], "revenue": rev,
            # growth against the previous FISCAL year; a twelve-month column overlaps it, so it has none
            "growth": None if col["basis"] != "fy" or not prev or rev is None else rev / prev - 1.0,
            "ebit_margin": ratio(ebit), "da_pct": ratio(v(col, "depreciation_amortization")),
            "capex_pct": ratio(v(col, "capex")),
            "tax_rate": None if pre is None or tax is None or pre <= 0 or not (0 <= tax / pre < 1) else tax / pre})
    fy = [h for h in hist if h["basis"] == "fy"]
    out.update(status="available", base_period={"basis": first["basis"], "period_end": first["period_end"]},
               revenue0=v(first, "revenue"), net_debt=v(first, "net_debt"), history=hist,
               documents=first["documents"],
               history_reference={k: _median([h[k] for h in fy]) for k in
                                  ("growth", "ebit_margin", "da_pct", "capex_pct", "tax_rate")})
    if out["net_debt"] is None:
        out["notes"].append("net debt is not available in the latest period: " +
                            (first["cells"]["net_debt"]["reason"] or "no reason given"))
    mi = normalized(facts, "minority_interest", as_of)
    sh = normalized(facts, "shares_outstanding", as_of)
    out["minority_interest"] = mi.value if mi.status == "available" else None
    out["shares"] = sh.value if sh.status == "available" and sh.value and sh.value > 0 else None
    if out["shares"] is None:
        out["notes"].append("share count not available: the result is the equity value, not a value per share")
    else:
        out["notes"].append(f"share count of {sh.period_end}: all classes together, treasury shares excluded; later "
                            "splits or issues are not applied")
    out["notes"].append("history_reference is the median of the reported fiscal years: a description of the past, "
                        "not a forecast")
    out["notes"].append("working capital is not derived from the statements: nwc_pct is the user's assumption")
    return out


class TerminalIn(BaseModel):
    method: Literal["gordon", "multiple"] = "gordon"
    growth: float | None = Field(None, ge=-0.2, le=0.5)
    exit_multiple: float | None = Field(None, gt=0, le=200)


class AssumptionsIn(BaseModel):
    revenue0: float = Field(..., gt=0)
    years: int = Field(5, ge=1, le=m.MAX_YEARS)
    growth: float | list[float]
    ebit_margin: float | list[float]
    tax_rate: float = Field(..., ge=0, lt=1)
    da_pct: float = Field(0.0, ge=0, le=5)
    capex_pct: float = Field(0.0, ge=0, le=5)
    nwc_pct: float = Field(0.0, ge=-5, le=5)
    wacc: float = Field(..., gt=-1, le=5)
    terminal: TerminalIn = TerminalIn()
    net_debt: float = 0.0
    minority_interest: float = 0.0
    shares: float | None = Field(None, gt=0)


class ScenarioIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=40)
    growth: float | list[float] | None = None
    ebit_margin: float | list[float] | None = None
    wacc: float | None = None
    terminal_growth: float | None = None
    exit_multiple: float | None = None
    tax_rate: float | None = None
    capex_pct: float | None = None
    da_pct: float | None = None
    nwc_pct: float | None = None


class SensitivityIn(BaseModel):
    wacc: list[float] = Field(..., min_length=1, max_length=MAX_GRID)
    second: list[float] = Field(..., min_length=1, max_length=MAX_GRID,
                                description="terminal growth (Gordon) or exit multiple")


class DistIn(BaseModel):
    kind: Literal["normal", "triangular"]
    mean: float | None = None
    sd: float | None = Field(None, ge=0)
    low: float | None = None
    mode: float | None = None
    high: float | None = None
    clip_low: float | None = None
    clip_high: float | None = None


class MonteCarloIn(BaseModel):
    draws: int = Field(5000, ge=100, le=m.MAX_DRAWS)
    seed: int = Field(12345, ge=0, le=2**31 - 1)
    dists: dict[str, DistIn]
    price: float | None = Field(None, gt=0, description="Compared with the value per share (or with the equity "
                                                        "value when no share count is given)")


class MultipleIn(BaseModel):
    label: str = Field(..., min_length=1, max_length=40)
    kind: Literal["ev", "equity"]
    metric_value: float
    multiple: float = Field(..., gt=0)


class ValuationRequest(BaseModel):
    assumptions: AssumptionsIn
    scenarios: list[ScenarioIn] = Field(default_factory=list, max_length=MAX_SCENARIOS)
    sensitivity: SensitivityIn | None = None
    monte_carlo: MonteCarloIn | None = None
    multiples: list[MultipleIn] = Field(default_factory=list, max_length=12)
    target_equity: float | None = Field(None, gt=0, description="Reverse DCF: the equity value (e.g. market "
                                                               "capitalization) whose implied growth is asked")


def _assumptions(a: AssumptionsIn) -> m.Assumptions:
    return m.assumptions(revenue0=a.revenue0, years=a.years, growth=a.growth, ebit_margin=a.ebit_margin,
                         tax_rate=a.tax_rate, da_pct=a.da_pct, capex_pct=a.capex_pct, nwc_pct=a.nwc_pct, wacc=a.wacc,
                         terminal=a.terminal.method, terminal_growth=a.terminal.growth,
                         exit_multiple=a.terminal.exit_multiple, net_debt=a.net_debt,
                         minority_interest=a.minority_interest, shares=a.shares)


def _echo(a: m.Assumptions) -> dict:
    return {**a.__dict__, "growth": list(a.growth), "ebit_margin": list(a.ebit_margin)}


def compute(req: ValuationRequest) -> dict:
    try:
        a = _assumptions(req.assumptions)
    except m.DCFError as exc:
        raise ValidationError(str(exc)) from None
    out = {"rule": RULE, "model": m.RULE, "disclaimer": DISCLAIMER, "assumptions": _echo(a),
           "base": m.dcf(a).to_dict(), "scenarios": [], "sensitivity": None, "monte_carlo": None, "multiples": [],
           "implied_growth": None, "warnings": []}
    b = out["base"]
    if b["status"] == "ok":
        if b["terminal_share"] is not None and b["terminal_share"] > 0.75:
            out["warnings"].append({"code": "terminal_dominates", "share": b["terminal_share"]})
        if b["equity_value"] <= 0:
            out["warnings"].append({"code": "equity_not_positive"})
    if a.terminal == "gordon" and a.terminal_growth is not None and a.terminal_growth > 0.06:
        out["warnings"].append({"code": "terminal_growth_high", "value": a.terminal_growth})
    names = [s.name for s in req.scenarios]
    if len(set(names)) != len(names):
        raise ValidationError("scenario names must be different")
    for s in req.scenarios:
        over = {k: v for k, v in s.model_dump(exclude={"name"}).items() if v is not None}
        try:
            sa = m._with(a, **over)
            out["scenarios"].append({"name": s.name, "overrides": over, "assumptions": _echo(sa),
                                     "result": m.dcf(sa).to_dict()})
        except m.DCFError as exc:
            out["scenarios"].append({"name": s.name, "overrides": over, "assumptions": None,
                                     "result": {"status": "refused", "reason": str(exc)}})
    if req.sensitivity is not None:
        out["sensitivity"] = m.sensitivity(a, req.sensitivity.wacc, req.sensitivity.second)
    for mu in req.multiples:
        try:
            val = m.multiples_value(mu.metric_value, mu.multiple, mu.kind, net_debt=a.net_debt,
                                    minority_interest=a.minority_interest, shares=a.shares)
            out["multiples"].append({**mu.model_dump(), "status": "ok", "reason": None, **val})
        except m.DCFError as exc:
            out["multiples"].append({**mu.model_dump(), "status": "refused", "reason": str(exc),
                                     "enterprise_value": None, "equity_value": None, "value_per_share": None})
    if req.target_equity is not None:
        out["implied_growth"] = {**m.implied_growth(a, req.target_equity), "target_equity": req.target_equity}
    if req.monte_carlo is not None:
        mc = req.monte_carlo
        try:
            out["monte_carlo"] = m.monte_carlo(a, {k: m.Dist(**d.model_dump()) for k, d in mc.dists.items()},
                                               mc.draws, mc.seed, mc.price)
        except m.DCFError as exc:
            raise ValidationError(f"Monte Carlo: {exc}") from None
        if out["monte_carlo"]["refused"]:
            out["warnings"].append({"code": "monte_carlo_refused_draws", "refused": out["monte_carlo"]["refused"],
                                    "draws": mc.draws})
    return out
