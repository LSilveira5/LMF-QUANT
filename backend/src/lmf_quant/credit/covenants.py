"""Covenant test (rule ``covenant_v1``): a rule typed by the user checked against the company sheet. Pure.

A covenant is ``metric  operator  threshold`` (e.g. ``net_debt_to_ebitda <= 3.5``) on one line of the sheet
(``fundamentals.sheet.AMOUNTS`` + ``RATIOS``), read from the latest column (twelve months when newer than the last
fiscal year) or from the last fiscal year (``basis``).

Outcome, for the chosen column and for every column of the sheet (the history):
  * ``ok``           the rule holds;
  * ``breach``       the rule does not hold;
  * ``unavailable``  the line has no value there - the reason of the sheet is passed on (missing account, or a ratio
                     that is undefined, e.g. net debt / EBITDA with EBITDA <= 0). An undefined ratio is NOT reported
                     as compliant nor as a breach: the reader sees why and decides (a negative EBITDA under a leverage
                     ceiling is a problem the number cannot express).
``headroom`` is the distance to the limit in the units of the metric, positive when inside the limit;
``headroom_pct`` divides it by ``|threshold|`` (``None`` when the threshold is 0). ``near`` marks a rule that holds
with less than ``NEAR`` (10%) of headroom.

What this is not: the legal test of an indenture. Contracts define their own EBITDA, debt and adjustments; the monitor
uses the platform's definitions (see ``fundamentals/sheet.py``) and says so. Point in time: the sheet given is the one
known on the date asked, so a past date shows what was known then.
"""

from __future__ import annotations

from lmf_quant.fundamentals.sheet import AMOUNTS, RATIOS

RULE = "covenant_v1"
OPERATORS = ("<=", "<", ">=", ">")
BASES = ("latest", "fy")
METRICS = tuple(AMOUNTS) + tuple(RATIOS)
NEAR = 0.10


def _test(value: float, operator: str, threshold: float) -> bool:
    return {"<=": value <= threshold, "<": value < threshold, ">=": value >= threshold,
            ">": value > threshold}[operator]


def _one(column: dict, metric: str, operator: str, threshold: float) -> dict:
    cell = column["cells"].get(metric)
    out = {"basis": column["basis"], "period_end": column["period_end"], "value": None, "status": "unavailable",
           "reason": None, "headroom": None, "headroom_pct": None, "near": False,
           "documents": [] if cell is None else list(cell["documents"])}
    if cell is None or cell["value"] is None:
        out["reason"] = (cell or {}).get("reason") or "no value reported for this line"
        return out
    v = float(cell["value"])
    ok = _test(v, operator, threshold)
    room = threshold - v if operator in ("<=", "<") else v - threshold
    pct = None if threshold == 0 else room / abs(threshold)
    out.update(value=v, status="ok" if ok else "breach", headroom=room, headroom_pct=pct,
               near=bool(ok and pct is not None and pct < NEAR))
    return out


def evaluate(sheet: dict, metric: str, operator: str, threshold: float, basis: str = "latest") -> dict:
    """Outcome of one covenant on a company sheet (``fundamentals.sheet.company_sheet``)."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}")
    if operator not in OPERATORS:
        raise ValueError(f"operator must be one of {OPERATORS}")
    if basis not in BASES:
        raise ValueError(f"basis must be one of {BASES}")
    out = {"rule": RULE, "as_of": sheet["as_of"], "current": None, "history": [], "status": "unavailable",
           "reason": None}
    if sheet["status"] != "available":
        out["reason"] = sheet["reason"] or "no statements available on the date asked"
        return out
    cols = sheet["columns"]
    history = [_one(c, metric, operator, threshold) for c in cols]
    pick = next((h for h in history if basis == "latest" or h["basis"] == "fy"), None)
    out["history"] = history
    if pick is None:
        out["reason"] = "no fiscal-year column available"
        return out
    out.update(current=pick, status=pick["status"], reason=pick["reason"])
    return out
