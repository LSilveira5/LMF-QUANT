"""Reports of stored runs (B4.4 U2): the database side. Read-only: it loads what a backtest / study stored, hands it to the pure
renderers in ``lmf_quant.reporting`` and returns the document with the hash of its deterministic body.

Determinism and the generation stamp: see ``reporting.htmlkit`` and contract_report.md. ``generation_stamp`` is the ONLY clock read
of the whole report path (a function of its own so a test can pin it)."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.core.annualization import stored_periods_per_year
from lmf_quant.core.errors import LMFError
from lmf_quant.database.models import Backtest, ResearchCell, ResearchRun
from lmf_quant.reporting import REPORT_VERSION, backtest_report, htmlkit, study_report
from lmf_quant.services import robustness as robustness_svc
from lmf_quant.services.provenance import backtest_data_tier, backtest_source_providers, source_licenses
from lmf_quant.services.unified_comparison import load_backtest, load_study


def generation_stamp() -> str:
    """The instant of generation, UTC, whole seconds - printed only when the caller asks for it, outside the hashed body."""
    return datetime.now(UTC).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _iso(dt: datetime | None) -> str | None:
    return dt.astimezone(UTC).isoformat() if dt is not None else None


def backtest_input(session: Session, bt: Backtest) -> dict:
    from lmf_quant.api.routers.backtests import _metrics, _timeseries

    ts = _timeseries(session, bt.id)
    metrics = _metrics(session, bt.id)
    tier = backtest_data_tier(session, bt)
    rob, note = None, None
    try:
        rob = robustness_svc.robustness(session, bt, ts, metrics)
    except LMFError as exc:
        note = f"o painel de robustez falhou: {exc}"
    return {
        "id": str(bt.id), "name": bt.name, "config": bt.config or {}, "config_hash": bt.config_hash, "dataset_hash": bt.dataset_hash,
        "engine_version": bt.engine_version, "app_version": bt.app_version, "execution_model": bt.execution_model,
        "data_snapshot": bt.data_snapshot or {}, "warnings": bt.warnings or [], "created_at": _iso(bt.created_at),
        "random_seed": bt.random_seed, "metrics": metrics, "ts": ts, "ppy": stored_periods_per_year(bt.config, bt.data_snapshot),
        "data_tier": tier, "source_licenses": source_licenses(backtest_source_providers(tier, bt.data_snapshot)),
        "robustness": rob, "robustness_note": note}


def study_input(session: Session, run: ResearchRun) -> dict:
    cells = [{"index": i, "fold": c.fold, "params": c.params, "valid": bool(c.valid), "error": c.error, "metrics": c.metrics,
              "config_hash": c.config_hash or None, "dataset_hash": c.dataset_hash}
             for i, c in enumerate(session.scalars(select(ResearchCell).where(ResearchCell.research_run_id == run.id)
                                                   .order_by(ResearchCell.id)))]
    result = run.result or {}
    tier = result.get("data_tier")
    rob, note = None, None
    if run.kind == "walk_forward":
        try:
            rob = robustness_svc.walk_forward_robustness(session, run.id)
        except LMFError as exc:
            note = str(exc)
    return {"id": str(run.id), "kind": run.kind, "name": run.name, "created_at": _iso(run.created_at),
            "engine_version": run.engine_version, "app_version": run.app_version, "random_seed": run.random_seed,
            "duration_ms": run.duration_ms, "base_config": run.base_config or {}, "study_params": run.study_params or {},
            "result": result, "cells": cells, "source_licenses": source_licenses((tier or {}).get("providers") or []) if tier else [],
            "robustness": rob, "robustness_note": note}


def _served(body: str, stamp: bool) -> tuple[str, str]:
    return htmlkit.finish(body, generation_stamp() if stamp else None), htmlkit.body_sha256(body)


def backtest_report_html(session: Session, backtest_id: UUID, stamp: bool = False) -> tuple[str, str, str]:
    """(document, sha256 of the deterministic body, file name) of ``GET /backtests/{id}/report``."""
    bt = load_backtest(session, backtest_id)
    doc, sha = _served(backtest_report.render(backtest_input(session, bt)), stamp)
    return doc, sha, f"relatorio_backtest_{str(bt.id)[:8]}.html"


def study_report_html(session: Session, run_id: UUID, stamp: bool = False) -> tuple[str, str, str]:
    """(document, sha256 of the deterministic body, file name) of ``GET /research/{id}/report``."""
    run = load_study(session, run_id)
    doc, sha = _served(study_report.render(study_input(session, run)), stamp)
    return doc, sha, f"relatorio_estudo_{str(run.id)[:8]}.html"


__all__ = ["REPORT_VERSION", "backtest_report_html", "study_report_html", "generation_stamp"]
