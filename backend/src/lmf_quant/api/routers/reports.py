"""B4.4 U2 (read-only, additive): the self-contained HTML report of a stored backtest or study, generated server-side from stored
data only. Deterministic (same stored run -> same bytes; the generation timestamp exists only with ``stamp=true``, after the
marker that ends the hashed body). PDF: no library; the page carries print CSS ("Imprimir -> Salvar como PDF"). Semantics:
``reporting``, ``services.reports``, contract_report.md and docs/API.md "Relatório HTML"."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from lmf_quant.api import policy
from lmf_quant.database.session import get_session
from lmf_quant.reporting import REPORT_VERSION
from lmf_quant.services import reports as svc

router = APIRouter(tags=["reports"])
# Ownership (B4.4 U6, contract_org.md section 4): the object of the path is visible to the account or 404 before the handler runs;
# idempotent with the entries pre-declared in api/policy.py.
policy.declare("GET", "/backtests/{backtest_id}/report", policy.owned("backtest", "backtest_id"))
policy.declare("GET", "/research/{run_id}/report", policy.owned("research_run", "run_id"))

# defence in depth: the page has no script and loads nothing; the browser is told to refuse both even if escaping ever failed
CSP = "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"


def _html(doc: str, sha: str, filename: str) -> HTMLResponse:
    return HTMLResponse(doc, headers={
        "X-Report-Version": REPORT_VERSION, "X-Report-Sha256": sha, "Cache-Control": "no-store",
        "Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff",
        "Content-Disposition": f'inline; filename="{filename}"'})


@router.get("/backtests/{backtest_id}/report", response_class=HTMLResponse)
def backtest_report(backtest_id: UUID, stamp: bool = Query(False, description="append the generation instant (outside the "
                    "hashed body)"), session: Session = Depends(get_session)):
    """Report of a stored backtest: identification and hashes, configuration, metrics, charts (static SVG), warnings, data tier
    and licences, robustness panel, methodology, determinism statement. ``X-Report-Sha256`` = hash of the deterministic body."""
    return _html(*svc.backtest_report_html(session, backtest_id, stamp))


@router.get("/research/{run_id}/report", response_class=HTMLResponse)
def study_report(run_id: UUID, stamp: bool = Query(False, description="append the generation instant (outside the hashed body)"),
                 session: Session = Depends(get_session)):
    """Report of a stored study (sensitivity, walk-forward, Monte Carlo, factor, strategy / allocator comparison, cost x
    slippage): configuration, result, warnings, data tier and licences, methodology, determinism statement."""
    return _html(*svc.study_report_html(session, run_id, stamp))
