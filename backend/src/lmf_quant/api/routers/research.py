"""Robustness studies: parameter sensitivity (walk-forward and Monte Carlo share this router)."""

import math
import time
from collections.abc import Callable
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy import String, cast, delete, select
from sqlalchemy.orm import Session

from lmf_quant.api.routers.backtests import _get as get_backtest
from lmf_quant.api.routers.backtests import _rows, _timeseries, backtest_data_tier
from lmf_quant.core.annualization import stored_periods_per_year
from lmf_quant.config import get_settings
from lmf_quant.core.errors import JobCancelled, NotFoundError, OperationTimeoutError, ValidationError
from lmf_quant.database.models import BacktestTrade, ResearchRun
from lmf_quant.database.session import get_session
from lmf_quant.research.monte_carlo import run_monte_carlo
from lmf_quant.research.requests import (
    FactorStudyRequest,
    MonteCarloRequest,
    SensitivityRequest,
    WalkForwardRequest,
)
from lmf_quant.research.sensitivity import run_sensitivity
from lmf_quant.research.store import save_study
from lmf_quant.research.study_warnings import in_study
from lmf_quant.services import org
from lmf_quant.research.walk_forward import run_walk_forward

router = APIRouter(prefix="/research", tags=["research"])


def _save(session: Session, kind: str, name: str | None, base_config: dict, study_params: dict, result: dict,
          seed: int | None, duration_ms: int, cells: list = ()) -> dict:
    run = save_study(session, kind, name, base_config, study_params, result, seed, duration_ms, cells)
    session.commit()
    return {**_summary(run), "result": run.result}


def sync_guard(grid: dict) -> Callable[[], bool]:
    """Limits of the SYNCHRONOUS studies (the request holds the API worker and the proxy's 300 s read timeout): refuse a
    grid above `research_sync_max_cells` (422: submit it as a job) and return the `cancelled()` callback that stops the
    study at `research_sync_max_seconds` (the study is then not saved: `OperationTimeoutError`, HTTP 504)."""
    s = get_settings()
    cells = math.prod(len(v) for v in grid.values() if isinstance(v, list)) if grid else 0
    if 0 < s.research_sync_max_cells < cells:
        raise ValidationError(f"Grid has {cells} combinations; the synchronous endpoint accepts up to "
                              f"{s.research_sync_max_cells}. Submit it as a background job (POST /jobs, kind "
                              "sensitivity or walk_forward), which has no time limit.")
    if s.research_sync_max_seconds <= 0:
        return lambda: False
    deadline = time.monotonic() + s.research_sync_max_seconds
    return lambda: time.monotonic() >= deadline


def _timed_out() -> OperationTimeoutError:
    return OperationTimeoutError(f"The study ran past the {get_settings().research_sync_max_seconds} s limit of the "
                                 "synchronous endpoint and was stopped; nothing was saved. Submit it as a background "
                                 "job (POST /jobs).")


def _summary(r: ResearchRun) -> dict:
    return {"id": str(r.id), "kind": r.kind, "name": r.name, "created_at": r.created_at,
            "strategy": r.base_config.get("strategy"), "assets": r.base_config.get("assets"),
            "study_params": r.study_params, "engine_version": r.engine_version, "duration_ms": r.duration_ms,
            # additive (policy 2026-10-09): tier of the study's data; None for studies stored before it
            "data_tier_level": (((r.result or {}).get("data_tier")) or {}).get("tier")}


@router.post("/sensitivity", status_code=201)
def sensitivity(body: SensitivityRequest, session: Session = Depends(get_session)):
    """Run the base backtest over a parameter grid and report stability diagnostics.
    Cells are not persisted as individual backtests; the whole study is stored."""
    cancelled = sync_guard(body.grid)
    try:
        res = run_sensitivity(session, body.config, body.grid, body.metric, cancelled=cancelled)
    except JobCancelled:
        raise _timed_out() from None
    return _save(session, "sensitivity", body.name, res.base_config, {"grid": res.values, "metric": res.metric},
                 res.to_dict(), body.config.random_seed, res.duration_ms, [(None, c) for c in res.cells])


@router.post("/factor", status_code=201)
def factor(body: FactorStudyRequest, session: Session = Depends(get_session)):
    """Factor study: IC, quantile returns, long-short factor return and Fama-MacBeth for a
    multi-factor score over the candidates (gross of costs). Stored as a research run."""
    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.research.factor_study import run_factor_study

    try:
        res = run_factor_study(BacktestRunner(session), body.config, body.study)
    except ValueError as exc:
        raise ValidationError(str(exc)) from None
    return _save(session, "factor", body.name, body.config.model_dump(mode="json"),
                 body.study.model_dump(mode="json"), res, None, res["duration_ms"])


@router.post("/walk-forward", status_code=201)
def walk_forward(body: WalkForwardRequest, session: Session = Depends(get_session)):
    """Optimize on each train window, test on the next unseen window, chain the tests."""
    cancelled = sync_guard(body.grid)
    try:
        res = run_walk_forward(session, body.config, body.grid, body.metric, body.train_months, body.test_months,
                               body.mode, cancelled=cancelled)
    except JobCancelled:
        raise _timed_out() from None
    return _save(session, "walk_forward", body.name, res.base_config, res.settings, res.to_dict(),
                 body.config.random_seed, res.duration_ms, [(k, c) for k, cells in res.cells_by_fold for c in cells])


@router.post("/monte-carlo", status_code=201)
def monte_carlo(body: MonteCarloRequest, session: Session = Depends(get_session)):
    """Resample a saved backtest's returns or trades. The seed is always recorded."""
    bt = get_backtest(session, body.backtest_id)
    ts = _timeseries(session, bt.id)
    returns = ts["equity"].pct_change().iloc[1:].to_numpy()
    trades = [t for t in _rows(session, BacktestTrade, bt.id, BacktestTrade.entry_ts) if not t["is_open"]]
    pnl = [t["pnl"] for t in trades if t["pnl"] is not None]
    res = run_monte_carlo(returns, pnl, bt.config["initial_capital"],
                          stored_periods_per_year(bt.config, bt.data_snapshot), body.method, body.n_sims,
                          body.block_size, body.seed, tuple(body.dd_thresholds))
    result = res.to_dict() | {"backtest_id": str(bt.id), "backtest_name": bt.name,
                              # the resampled backtest's data tier (same contract; derived for older snapshots)
                              "data_tier": backtest_data_tier(session, bt)}
    # B4.0.2: the resampled backtest's point-in-time warnings (code, level, rows) travel with the study, with their context
    result["warnings"] = [*result["warnings"], *in_study(bt.warnings, "monte_carlo", backtest_id=str(bt.id))]
    return _save(session, "monte_carlo", body.name, bt.config, res.settings | {"backtest_id": str(bt.id)},
                 result, res.settings["seed"], res.duration_ms)


@router.get("")
def list_runs(kind: str | None = None, limit: int = Query(100, le=500), tag: str | None = None,
              project_id: int | None = None, favorite: bool | None = None, session: Session = Depends(get_session)):
    q = select(ResearchRun).order_by(ResearchRun.created_at.desc()).limit(limit)
    if kind:
        q = q.where(ResearchRun.kind == kind)
    if (u3 := org.filter_clause("research_run", cast(ResearchRun.id, String), tag, project_id, favorite)) is not None:
        q = q.where(u3)              # B4.4 U3 filters (additive; absent = the previous query)
    return [_summary(r) for r in session.scalars(q)]


@router.get("/{run_id}")
def get_run(run_id: UUID, session: Session = Depends(get_session)):
    r = session.get(ResearchRun, run_id)
    if r is None:
        raise NotFoundError(f"Research run {run_id} not found")
    return {**_summary(r), "base_config": r.base_config, "result": r.result}


@router.get("/{run_id}/comparison")
def get_run_comparison(run_id: UUID, session: Session = Depends(get_session)):
    """B4.1.5 S5b: the comparison payload (``POST /backtests/comparison``) of a ``strategy_comparison`` study's backtests,
    in the order of its candidates. Read-only. Audit LOW-5: a cell whose backtest was deleted since is left out and listed in
    ``missing_backtest_ids`` (with a ``missing_note``); fewer than 2 remaining backtests -> 409. B4.2a (additive): the same for
    an ``allocator_comparison`` study (its methods' backtests, in method order)."""
    from fastapi.responses import JSONResponse

    from lmf_quant.api.routers.backtests import comparison_of
    from lmf_quant.database.models import Backtest
    from lmf_quant.research.allocator_comparison import KIND as ALLOCATOR_KIND
    from lmf_quant.research.strategy_comparison import KIND

    r = session.get(ResearchRun, run_id)
    if r is None:
        raise NotFoundError(f"Research run {run_id} not found")
    if r.kind not in (KIND, ALLOCATOR_KIND):
        raise ValidationError(f"Research run {run_id} is a '{r.kind}' study; only '{KIND}' and '{ALLOCATOR_KIND}' studies "
                              "have a comparison.")
    ids = [UUID(i) for i in r.result["backtest_ids"]]
    present = set(session.scalars(select(Backtest.id).where(Backtest.id.in_(ids))))
    missing = [str(i) for i in ids if i not in present]
    kept = [i for i in ids if i in present]
    if len(kept) < 2:
        return JSONResponse(status_code=409, content={
            "error": "StudyBacktestsDeleted", "research_run_id": str(r.id), "missing_backtest_ids": missing,
            "detail": f"Only {len(kept)} of the {len(ids)} backtests of this study still exist; a comparison needs at least 2. "
                      "The per-cell metrics stored with the study remain in GET /research/{id}."})
    out = {"research_run_id": str(r.id), "name": r.name, "missing_backtest_ids": missing,
           "missing_note": (f"{len(missing)} of the {len(ids)} backtests of this study were deleted; the comparison covers the "
                            "remaining ones." if missing else None)}
    return {**out, **comparison_of(session, kept)}


@router.delete("/{run_id}", status_code=204)
def delete_run(run_id: UUID, session: Session = Depends(get_session)):
    if session.get(ResearchRun, run_id) is None:
        raise NotFoundError(f"Research run {run_id} not found")
    session.execute(delete(ResearchRun).where(ResearchRun.id == run_id))
    session.commit()
