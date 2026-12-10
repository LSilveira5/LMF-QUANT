"""Covenant monitor service: the rules a user typed for issuers, each evaluated on the company sheet as known on a
date (``credit/covenants.py``, rule ``covenant_v1``). Rules are owned rows (``database/ownership.py``); outcomes are
computed on request and never stored."""

from __future__ import annotations

import math
from datetime import date

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from lmf_quant.core.errors import NotFoundError, ValidationError
from lmf_quant.credit import covenants as rule
from lmf_quant.database.models import Company, Covenant
from lmf_quant.fundamentals import pit
from lmf_quant.fundamentals.sheet import company_sheet

MAX_PER_ACCOUNT = 200
YEARS = 5


def _clean(name: str | None, metric: str | None, operator: str | None, threshold, basis: str | None,
           note: str | None) -> dict:
    out = {}
    if name is not None:
        name = " ".join(name.split())
        if not 1 <= len(name) <= 120:
            raise ValidationError("name must have between 1 and 120 characters")
        out["name"] = name
    if metric is not None:
        if metric not in rule.METRICS:
            raise ValidationError(f"metric must be one of {list(rule.METRICS)}")
        out["metric"] = metric
    if operator is not None:
        if operator not in rule.OPERATORS:
            raise ValidationError(f"operator must be one of {list(rule.OPERATORS)}")
        out["operator"] = operator
    if threshold is not None:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
            raise ValidationError("threshold must be a finite number")
        out["threshold"] = float(threshold)
    if basis is not None:
        if basis not in rule.BASES:
            raise ValidationError(f"basis must be one of {list(rule.BASES)}")
        out["basis"] = basis
    if note is not None:
        if len(note) > 2000:
            raise ValidationError("note must have at most 2000 characters")
        out["note"] = note.strip()
    return out


def _row(c: Covenant, company: Company) -> dict:
    return {"id": c.id, "name": c.name, "metric": c.metric, "operator": c.operator, "threshold": c.threshold,
            "basis": c.basis, "note": c.note, "created_at": c.created_at, "updated_at": c.updated_at,
            "company": {"id": company.id, "tax_id": company.tax_id, "tax_id_type": company.tax_id_type,
                        "legal_name": company.legal_name, "trade_name": company.trade_name}}


def create(session: Session, company: Company, *, name: str, metric: str, operator: str, threshold: float,
           basis: str = "latest", note: str = "") -> dict:
    fields = _clean(name, metric, operator, threshold, basis, note)
    if session.scalar(select(func.count()).select_from(Covenant)) >= MAX_PER_ACCOUNT:
        raise ValidationError(f"At most {MAX_PER_ACCOUNT} covenants per account.")
    c = Covenant(company_id=company.id, **fields)
    session.add(c)
    session.flush()
    session.refresh(c)
    return _row(c, company)


def _get(session: Session, covenant_id: int) -> Covenant:
    c = session.get(Covenant, covenant_id) if -2**63 <= covenant_id < 2**63 else None
    if c is None:
        raise NotFoundError(f"Covenant {covenant_id} not found")
    return c


def update(session: Session, covenant_id: int, **changes) -> dict:
    c = _get(session, covenant_id)
    fields = _clean(changes.get("name"), changes.get("metric"), changes.get("operator"), changes.get("threshold"),
                    changes.get("basis"), changes.get("note"))
    for k, v in fields.items():
        setattr(c, k, v)
    c.updated_at = func.now()
    session.flush()
    session.refresh(c)
    return _row(c, session.get(Company, c.company_id))


def remove(session: Session, covenant_id: int) -> None:
    _get(session, covenant_id)
    session.execute(delete(Covenant).where(Covenant.id == covenant_id))


def monitor(session: Session, as_of: date, company: Company | None = None) -> dict:
    """Every covenant of the account (of one company when given) with its outcome as known on ``as_of``."""
    q = select(Covenant).order_by(Covenant.company_id, Covenant.id)
    if company is not None:
        q = q.where(Covenant.company_id == company.id)
    rows = list(session.scalars(q))
    sheets: dict[int, dict] = {}
    items = []
    for c in rows:
        if c.company_id not in sheets:
            sheets[c.company_id] = company_sheet(pit.load_company_facts(session, c.company_id, as_of), as_of, YEARS)
        sheet = sheets[c.company_id]
        try:
            outcome = rule.evaluate(sheet, c.metric, c.operator, c.threshold, c.basis)
        except ValueError as exc:            # a metric removed from the sheet since the rule was typed
            outcome = {"rule": rule.RULE, "as_of": as_of, "current": None, "history": [], "status": "unavailable",
                       "reason": str(exc)}
        items.append({**_row(c, session.get(Company, c.company_id)), "outcome": outcome,
                      "currency": sheet["currency"], "layout": sheet["layout"]})
    counts = {s: sum(1 for i in items if i["outcome"]["status"] == s) for s in ("ok", "breach", "unavailable")}
    return {"rule": rule.RULE, "as_of": as_of, "near_threshold": rule.NEAR, "counts": counts, "items": items}
