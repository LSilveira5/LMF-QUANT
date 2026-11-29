"""B4.3 robustness (read-only, additive): PSR / DSR (R5), Ulcer index and recovery, crisis windows (R1) and synthetic shocks,
causal regimes (R3), the start-year x horizon heatmap and the consolidated criteria panel (R4) of a stored backtest; PSR / DSR
of a walk-forward out-of-sample track; the versioned crisis-window catalog. Semantics: ``services.robustness``,
``analytics.robustness``, ``research.crisis_windows`` and docs/ROBUSTNESS.md. The cost x slippage study is a job kind
(``research.cost_sensitivity``)."""

from __future__ import annotations

from datetime import date
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from lmf_quant.api.routers.backtests import _get, _metrics, _timeseries
from lmf_quant.database.session import get_session
from lmf_quant.research import crisis_windows as cw
from lmf_quant.services import robustness as svc

router = APIRouter(tags=["robustness"])


@router.get("/robustness/crisis-windows")
def crisis_windows():
    """The versioned list of named crisis windows (dates and a source for each) used by the robustness payload."""
    return cw.catalog()


@router.get("/backtests/{backtest_id}/robustness")
def backtest_robustness(backtest_id: UUID, session: Session = Depends(get_session)):
    """PSR / DSR with the number of trials and where it comes from, max drawdown, Ulcer index and recovery, result in each
    crisis window (with coverage), metrics per causal regime, CAGR by start year x horizon (IPCA-deflated when covered) and the
    criteria panel (ok / attention / not available + reason; no score). From the stored run only."""
    bt = _get(session, backtest_id)
    return svc.robustness(session, bt, _timeseries(session, bt.id), _metrics(session, bt.id))


@router.get("/backtests/{backtest_id}/robustness/shock")
def backtest_shock(backtest_id: UUID, move: float = Query(..., ge=-1.0, le=1.0),
                   date_: date | None = Query(None, alias="date"),
                   override: list[str] | None = Query(None), session: Session = Depends(get_session)):
    """Instantaneous LINEAR shock on the positions recorded at a bar (default: the last bar): sum of weight x move. Not a
    re-simulation. ``override=SYMBOL:move`` (repeatable) replaces ``move`` for one symbol."""
    bt = _get(session, backtest_id)
    return svc.shock(session, bt, _timeseries(session, bt.id), date_, move, override)


@router.get("/research/{run_id}/robustness")
def research_robustness(run_id: UUID, session: Session = Depends(get_session)):
    """PSR of a walk-forward study's stitched out-of-sample track and its DSR across the walk-forward studies of the same
    strategy, assets and frequency (422 for other study kinds)."""
    return svc.walk_forward_robustness(session, run_id)
