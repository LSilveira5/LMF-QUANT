"""What each job kind does. A handler receives the worker's session, the job parameters and the
job context (progress / cancellation), commits its own work and returns a small result dict
(ids of what it created) that is stored on the job."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta

from pydantic import ValidationError as PydanticValidationError
from sqlalchemy.orm import Session

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import NotFoundError, ValidationError
from lmf_quant.jobs.queue import JobContext
from lmf_quant.research.parallel import default_workers
from lmf_quant.research.requests import SensitivityRequest, WalkForwardRequest
from lmf_quant.research.store import save_study

Handler = Callable[[Session, dict, JobContext], dict]


def _sensitivity(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.research.sensitivity import run_sensitivity

    body = SensitivityRequest.model_validate(params)
    res = run_sensitivity(s, body.config, body.grid, body.metric, workers=default_workers(),
                          progress=ctx.progress, cancelled=ctx.cancelled, commit=s.commit)
    run = save_study(s, "sensitivity", body.name, res.base_config, {"grid": res.values, "metric": res.metric},
                     res.to_dict(), body.config.random_seed, res.duration_ms, [(None, c) for c in res.cells])
    s.commit()
    return {"research_run_id": str(run.id), "cells": len(res.cells)}


def _walk_forward(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.research.walk_forward import run_walk_forward

    body = WalkForwardRequest.model_validate(params)
    res = run_walk_forward(s, body.config, body.grid, body.metric, body.train_months, body.test_months, body.mode,
                           workers=default_workers(), progress=ctx.progress, cancelled=ctx.cancelled,
                           commit=s.commit)
    run = save_study(s, "walk_forward", body.name, res.base_config, res.settings, res.to_dict(),
                     body.config.random_seed, res.duration_ms,
                     [(k, c) for k, cells in res.cells_by_fold for c in cells])
    s.commit()
    return {"research_run_id": str(run.id), "folds": len(res.folds)}


def _backtest(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.jobs.backtest_job import run_backtest_job

    return run_backtest_job(s, params, ctx)      # stages, pinned knowledge instant, cancel, all-or-nothing commit


def _tesouro_sync(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.fixed_income.sync import sync_tesouro

    ctx.progress(0.05, "downloading the Tesouro Transparente dataset", force=True)
    out = sync_tesouro(s)
    s.commit()
    return out


def _curves_sync(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.data.service import _today
    from lmf_quant.fixed_income import curves as cv
    from lmf_quant.fixed_income.marking import remark_all

    ctx.progress(0.02, "downloading the Tesouro Transparente dataset", force=True)
    tesouro = cv.refresh_tesouro_quotes(s)
    ctx.progress(0.3, "building Brazilian curves (bootstrapping)", force=True)
    br = cv.build_br_curves(s)
    s.commit()
    ctx.progress(0.5, "downloading the US Treasury par curve", force=True)
    start = date.fromisoformat(params["us_start"]) if params.get("us_start") else date(_today().year - 5, 1, 1)
    us = cv.sync_us_treasury(s, start, _today() - timedelta(days=1))
    s.commit()
    ctx.progress(0.9, "re-marking model-priced instruments", force=True)
    remarked = remark_all(s)
    s.commit()
    return {"tesouro": tesouro, "curves": [x.__dict__ for x in [*br, us]], "remarked": len(remarked)}


def _twse_archive(s: Session, params: dict, ctx: JobContext) -> dict:
    import json

    from lmf_quant.data.twse_archive import archive_daily

    ctx.progress(0.05, "archiving the latest TWSE trading day", force=True)
    out = archive_daily(s, data_dir=params.get("data_dir"))
    s.commit()
    return json.loads(json.dumps(out, default=str))


def knowledge_targets(s: Session, index_changed: bool) -> list[int]:
    """Listings whose corporate-action knowledge must be recomputed after an IPE refresh (incremental): every listing
    with a CURRENT ledger event without a current knowledge row (events ingested since the last computation) and,
    when the index gained or changed filings, every Brazilian listing with ledger events (their matches may change).
    ``event_knowledge.ingest_knowledge`` is idempotent: an unchanged record writes nothing."""
    from sqlalchemy import and_, exists, select

    from lmf_quant.data.event_knowledge import BR_VENUES
    from lmf_quant.database.models import Asset, CorporateAction, CorporateActionKnowledge

    missing = select(CorporateAction.asset_id).where(
        CorporateAction.superseded_at.is_(None), CorporateAction.status != "cancelled",
        ~exists().where(and_(CorporateActionKnowledge.asset_id == CorporateAction.asset_id,
                             CorporateActionKnowledge.provider_id == CorporateAction.provider_id,
                             CorporateActionKnowledge.event_key == CorporateAction.event_key,
                             CorporateActionKnowledge.superseded_at.is_(None)))).distinct()
    ids = set(s.scalars(missing))
    if index_changed:
        ids |= set(s.scalars(select(CorporateAction.asset_id).join(Asset, Asset.id == CorporateAction.asset_id)
                             .where(CorporateAction.superseded_at.is_(None),
                                    Asset.exchange.in_(sorted(BR_VENUES))).distinct()))
    return sorted(ids)


def _ipe_provider(data_dir: str | None):
    from lmf_quant.data.providers.cvm_ipe import CVMIPEIndexProvider

    return CVMIPEIndexProvider(data_dir)


def _cvm_ipe_refresh(s: Session, params: dict, ctx: JobContext) -> dict:
    """Weekly (agenda ``cvm_ipe_refresh``): re-download the CVM IPE index of the CURRENT year (the file is rebuilt in
    place by the CVM; one GET per year, honest User-Agent, licence checked - ``providers.cvm_ipe``) - and in JANUARY
    the previous year's too (late filings of December land in a file the CVM still rebuilds) - append-only, a content
    already ingested writes nothing - then recompute the knowledge layer incrementally (``knowledge_targets``).
    ``params``: ``year`` (default: current UTC year), ``data_dir``, ``network`` (default true), ``today`` (tests)."""
    from datetime import UTC, datetime

    from lmf_quant.data import event_knowledge as ek

    today = date.fromisoformat(params["today"]) if params.get("today") else datetime.now(UTC).date()
    year = int(params.get("year") or today.year)
    years = [year - 1, year] if not params.get("year") and today.month == 1 else [year]
    network = bool(params.get("network", True))
    ctx.progress(0.05, f"refreshing the CVM IPE index {', '.join(map(str, years))}", force=True)
    prov = _ipe_provider(params.get("data_dir"))
    idx = ek.backfill_index(s, prov, years, network=network, refresh=tuple(years) if network else (),
                            data_dir=params.get("data_dir"), log=lambda m: None)
    reps = {y: idx["years"].get(str(y)) or {} for y in years}
    rep = reps[year]
    changed = any(r.get("inserted") or r.get("changed") for r in reps.values())
    ctx.progress(0.5, "recomputing the corporate-action knowledge (incremental)", force=True)
    targets = knowledge_targets(s, changed)
    know = None
    if targets:
        fca = ek.FcaTickerIndex.from_stored(s, params.get("data_dir"))
        know = ek.ingest_knowledge(s, asset_ids=targets, fca=fca)
    s.commit()
    import json
    keys = ("status", "origin", "sha256", "rows_in_file", "inserted", "changed", "absent_from_file", "classified")
    return json.loads(json.dumps({"year": year, "years": years, "index": {k: rep.get(k) for k in keys},
        "index_by_year": {str(y): {k: r.get(k) for k in keys} for y, r in reps.items()},
        "errors": idx["errors"], "knowledge_listings": len(targets),
        "knowledge": None if know is None else {k: know.get(k) for k in (
            "events", "inserted", "revised", "unchanged", "closed")}}, default=str))


def _crosscheck(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.data.service import MarketDataService, _today
    from lmf_quant.database import repositories as repo

    a = repo.get_asset_by_symbol(s, params["symbol"])
    if a is None:
        raise NotFoundError(f"Asset '{params['symbol']}' not found")
    end = date.fromisoformat(params["end_date"]) if params.get("end_date") else _today() - timedelta(days=1)
    start = date.fromisoformat(params["start_date"]) if params.get("start_date") else end - timedelta(days=365)
    ctx.progress(0.05, "downloading every source of the asset", force=True)
    out = MarketDataService(s).crosscheck(a, Frequency.D1, start, end)
    s.commit()
    return out


def _factor(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.research.factor_study import run_factor_study
    from lmf_quant.research.requests import FactorStudyRequest

    body = FactorStudyRequest.model_validate(params)
    ctx.progress(0.05, "loading data", force=True)
    res = run_factor_study(BacktestRunner(s), body.config, body.study)
    run = save_study(s, "factor", body.name, body.config.model_dump(mode="json"), body.study.model_dump(mode="json"),
                     res, None, res["duration_ms"])
    s.commit()
    return {"research_run_id": str(run.id), "periods": res.get("periods_used")}


def _paper_advance(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.services import paper

    until = date.fromisoformat(params["until"]) if params.get("until") else None
    ctx.progress(0.05, "loading data and processing sessions", force=True)
    out = paper.advance(s, params["account_id"], until)
    s.commit()
    return out


def _b3_register(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.data.registry import default_registry
    from lmf_quant.services.universes import register_b3_instruments

    out = register_b3_instruments(s, default_registry().get("b3_cotahist"), int(params["start_year"]),
                                  int(params["end_year"]), list(params.get("bdi") or ["02"]),
                                  int(params.get("min_sessions", 20)),
                                  progress=lambda f, m: ctx.progress(f, m, force=True))
    s.commit()
    return out


def _strategy_comparison(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.research.strategy_comparison import run_strategy_comparison

    return run_strategy_comparison(s, params, ctx)     # B4.1.5 S5b: N plain backtests, one commit (nothing partial)


def _allocator_comparison(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.research.allocator_comparison import run_allocator_comparison

    return run_allocator_comparison(s, params, ctx)     # B4.2a P3: N plain backtests, one commit (nothing partial)


def _cost_sensitivity(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.research.cost_sensitivity import run_cost_sensitivity

    return run_cost_sensitivity(s, params, ctx)     # B4.3 R2: commission x slippage grid, one commit (nothing partial)


def _delay_sensitivity(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.research.delay_sensitivity import run_delay_sensitivity

    return run_delay_sensitivity(s, params, ctx)    # V12: execution-delay axis, one commit (nothing partial)


def _experiment(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.services import experiments

    return experiments.run(s, params["experiment_id"], ctx)


HANDLERS: dict[str, Handler] = {
    "experiment": _experiment,
    "sensitivity": _sensitivity, "walk_forward": _walk_forward, "backtest": _backtest,
    "tesouro_sync": _tesouro_sync, "curves_sync": _curves_sync, "twse_archive": _twse_archive,
    "cvm_ipe_refresh": _cvm_ipe_refresh,
    "crosscheck": _crosscheck,
    "b3_register": _b3_register, "factor": _factor, "paper_advance": _paper_advance,
    "strategy_comparison": _strategy_comparison,
    "allocator_comparison": _allocator_comparison,
    "cost_sensitivity": _cost_sensitivity,
    "delay_sensitivity": _delay_sensitivity,
}


def validate(kind: str, params: dict) -> None:
    """Fail at submission time (HTTP 422) rather than in the worker."""
    if kind not in HANDLERS:
        raise ValidationError(f"Unknown job kind '{kind}'. Available: {sorted(HANDLERS)}")
    try:
        _validate_params(kind, params)
    except PydanticValidationError as exc:
        raise ValidationError(f"Invalid parameters for '{kind}': {exc}") from None


def _rule_tree_grid(body) -> None:
    """B4.1.3a: a RULE_BUILDER grid ("$name" free parameters, ``research.rule_grid``) is checked at submission, like its
    tree; the grids of the coded strategies keep being checked by the study itself, exactly as before."""
    from lmf_quant.research.rule_grid import grid_hook
    from lmf_quant.research.sensitivity import validate_grid

    if grid_hook(body.config.strategy) is not None:
        validate_grid(body.config, body.grid)


def _validate_params(kind: str, params: dict) -> None:
    if kind == "sensitivity":
        _rule_tree_grid(SensitivityRequest.model_validate(params))
    elif kind == "walk_forward":
        _rule_tree_grid(WalkForwardRequest.model_validate(params))
    elif kind == "backtest":
        from lmf_quant.jobs.backtest_job import parse_config

        parse_config(params)
    elif kind == "strategy_comparison":
        from lmf_quant.research.strategy_comparison import request_of

        request_of(params)
    elif kind == "allocator_comparison":
        from lmf_quant.research.allocator_comparison import request_of as allocator_request_of

        allocator_request_of(params)
    elif kind == "cost_sensitivity":
        from lmf_quant.research.cost_sensitivity import request_of as cost_request_of

        cost_request_of(params)
    elif kind == "delay_sensitivity":
        from lmf_quant.research.delay_sensitivity import request_of as delay_request_of

        delay_request_of(params)
    elif kind == "experiment" and not params.get("experiment_id"):
        raise ValidationError("experiment needs 'experiment_id'")
    elif kind == "paper_advance" and not params.get("account_id"):
        raise ValidationError("paper_advance needs 'account_id'")
    elif kind == "factor":
        from lmf_quant.research.requests import FactorStudyRequest

        FactorStudyRequest.model_validate(params)
    elif kind == "b3_register":
        from lmf_quant.data.providers.b3_cotahist import BDI_CLASS, FIRST_YEAR

        try:
            a, b = int(params["start_year"]), int(params["end_year"])
        except (KeyError, TypeError, ValueError):
            raise ValidationError("b3_register needs integer 'start_year' and 'end_year'") from None
        if not FIRST_YEAR <= a <= b:
            raise ValidationError(f"b3_register: need {FIRST_YEAR} <= start_year <= end_year")
        unknown = set(params.get("bdi") or ["02"]) - set(BDI_CLASS)
        if unknown:
            raise ValidationError(f"b3_register: unknown BDI code(s) {sorted(unknown)}; known: {sorted(BDI_CLASS)}")
    elif kind == "crosscheck" and not params.get("symbol"):
        raise ValidationError("crosscheck needs 'symbol'")
