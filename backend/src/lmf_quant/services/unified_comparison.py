"""Unified comparison of stored backtests and study cells (B4.4 U1): the database side. Read-only.

``list_cells`` makes a study's cells addressable (``research_cells`` was never exposed); ``unified`` resolves each reference to a
configuration + what the run recorded, calls ``analytics.comparison.comparability`` (the existing classes) and
``analytics.unified_comparison.config_diff`` (what differs, value by value). Resolution rules, error cases and the payload:
contract_report.md and docs/API.md "Comparação unificada".

A study cell is either a persisted backtest (``strategy_comparison`` / ``allocator_comparison`` / ``cost_sensitivity`` / ``delay_sensitivity``: the item IS
that backtest) or a recorded result without a run behind it (``sensitivity`` / ``walk_forward``: parameters, metrics, hashes).
For the latter the configuration is reconstructed by the rule the study used and VERIFIED against the recorded ``config_hash``;
whatever the cell did not record is reported as not recorded, never filled in.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from uuid import UUID

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.analytics.comparison import RunRecord, aligned_series, common_window, comparability, window_metrics
from lmf_quant.analytics.comparison import _within as within
from lmf_quant.analytics.unified_comparison import config_diff
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.annualization import stored_periods_per_year
from lmf_quant.core.errors import LMFError, NotFoundError, ValidationError
from lmf_quant.database.models import Backtest, ResearchCell, ResearchRun
from lmf_quant.research.rule_grid import cell_parameters
from lmf_quant.research.sensitivity import CELL_METRICS
from lmf_quant.services.provenance import backtest_data_tier

SCHEMA = "unified_comparison_v1"
BACKTEST_BACKED = ("strategy_comparison", "allocator_comparison", "cost_sensitivity", "delay_sensitivity")   # V12: + delay
RECONSTRUCTED = ("sensitivity", "walk_forward")
CELL_KINDS = (*RECONSTRUCTED, *BACKTEST_BACKED)
MAX_ITEMS = 10
# comparability dimensions whose extractor falls back to a CONVENTION for old backtests (rules_v0, by_date_v0, the frequency's
# annualization, no event-knowledge read): a reconstructed study cell has no snapshot, so it did NOT record them
UNRECORDED_BY_CELLS = ("execution_rules", "availability_rule", "annualization", "knowledge", "knowledge_instant")
NOTE = "Valores lado a lado; nenhum ranking ou nota é calculado."
CELL_NOT_RECORDED = [
    {"field": "data_snapshot", "reason": "a célula de um estudo de sensibilidade / walk-forward grava parâmetros, métricas e "
                                         "hashes; o snapshot de dados do run não foi gravado"},
    {"field": "execution_rules", "reason": "versão das regras de execução não gravada na célula"},
    {"field": "data_tier", "reason": "camada de dados não gravada na célula"},
    {"field": "strategy_implementation", "reason": "versão / hash de implementação da estratégia não gravados na célula"},
    {"field": "window_actual", "reason": "barras reais não gravadas na célula"},
    {"field": "series", "reason": "a célula não tem série de patrimônio gravada"},
]


# --- loaders: the single place of a per-object ownership check (cross-account -> NotFoundError) -----------------------------

def load_backtest(session: Session, backtest_id: UUID) -> Backtest:
    bt = session.get(Backtest, backtest_id)
    if bt is None:
        raise NotFoundError(f"Backtest {backtest_id} not found")
    return bt


def load_study(session: Session, run_id: UUID) -> ResearchRun:
    r = session.get(ResearchRun, run_id)
    if r is None:
        raise NotFoundError(f"Research run {run_id} not found")
    return r


# --- cells -----------------------------------------------------------------------------------------------------------------

def _cells(session: Session, run_id: UUID) -> list[ResearchCell]:
    return list(session.scalars(select(ResearchCell).where(ResearchCell.research_run_id == run_id).order_by(ResearchCell.id)))


def _require_cells_kind(study: ResearchRun) -> None:
    if study.kind not in CELL_KINDS:
        raise ValidationError(f"Research run {study.id} is a '{study.kind}' study; only {', '.join(CELL_KINDS)} studies have "
                              "cells to compare.")


def _backtest_ids(study: ResearchRun) -> list[str | None]:
    if study.kind not in BACKTEST_BACKED:
        return []
    return [c.get("backtest_id") for c in (study.result or {}).get("cells") or []]


def list_cells(session: Session, run_id: UUID) -> dict:
    """``GET /research/{id}/cells``: the cells of a study in insertion order, with the 0-based ``index`` a comparison refers to."""
    study = load_study(session, run_id)
    _require_cells_kind(study)
    rows = _cells(session, study.id)
    bt_ids = _backtest_ids(study)
    present = set()
    wanted = [UUID(b) for b in bt_ids if b]
    if wanted:
        present = {str(i) for i in session.scalars(select(Backtest.id).where(Backtest.id.in_(wanted)))}
    out = []
    for i, c in enumerate(rows):
        bid = bt_ids[i] if i < len(bt_ids) else None
        reason = None
        if study.kind in BACKTEST_BACKED and (not bid or bid not in present):
            reason = "o backtest desta célula foi apagado; as métricas da célula continuam gravadas no estudo"
        elif not c.valid or not c.config_hash:
            reason = "célula inválida: sem configuração verificável (hash não gravado)" + (f"; erro: {c.error}" if c.error else "")
        out.append({"index": i, "fold": c.fold, "strategy": c.strategy, "params": c.params, "valid": bool(c.valid),
                    "error": c.error, "config_hash": c.config_hash or None, "dataset_hash": c.dataset_hash,
                    "metrics": c.metrics, "backtest_id": bid, "comparable": reason is None, "comparable_reason": reason})
    return {"research_run_id": str(study.id), "kind": study.kind, "name": study.name, "count": len(out), "cells": out}


def reconstruct_cell_config(study: ResearchRun, cell: ResearchCell, index: int) -> dict:
    """The configuration a ``sensitivity`` / ``walk_forward`` cell ran, by the rule of ``research.sensitivity.run_sensitivity``
    (base configuration, ``parameters = cell_parameters(...)``, ``name = None``; walk-forward: the fold's TRAIN window and no
    ``out_of_sample_start``), verified against the recorded ``config_hash``. Never guessed: any mismatch is a 422."""
    where = f"célula {index} do estudo {study.id}"
    if not cell.valid or not cell.config_hash:
        raise ValidationError(f"{where}: célula inválida (sem hash de configuração gravado); a configuração não pode ser "
                              "verificada" + (f" (erro registrado: {cell.error})" if cell.error else ""))
    base = dict(study.base_config or {})
    if study.kind == "walk_forward":
        fold = next((f for f in (study.result or {}).get("folds") or [] if f.get("fold") == cell.fold), None)
        if fold is None or not fold.get("train_start") or not fold.get("train_end"):
            raise ValidationError(f"{where}: a janela de treino da dobra {cell.fold} não está gravada no estudo")
        base = {**base, "start_date": fold["train_start"], "end_date": fold["train_end"], "out_of_sample_start": None}
    try:
        cfg = BacktestConfig.model_validate({**base, "name": None})
        params = cell_parameters(cfg.strategy, cfg.parameters, cell.params or {})
        cell_cfg = BacktestConfig.model_validate(cfg.model_copy(update={"parameters": params, "name": None}).model_dump())
    except (LMFError, ValueError, TypeError, KeyError) as exc:
        raise ValidationError(f"{where}: a configuração não pôde ser reconstruída ({str(exc).splitlines()[0][:200]})") from None
    if cell_cfg.config_hash() != cell.config_hash:
        raise ValidationError(f"{where}: a configuração reconstruída tem outro config_hash que o gravado na célula; "
                              "a configuração não é mostrada para não ser inventada")
    return cell_cfg.model_dump(mode="json")


# --- items -----------------------------------------------------------------------------------------------------------------

@dataclass
class Item:
    ref: dict
    kind: str
    label: str
    config: dict
    record: RunRecord
    origin: str
    config_hash: str | None
    dataset_hash: str | None
    engine_version: str | None
    created_at: str | None
    backtest_id: str | None = None
    study: dict | None = None
    tier: dict | None = None
    metrics: dict | None = None
    ts: pd.DataFrame | None = None
    ppy: float | None = None
    rules_version: str | None = None
    snapshot: dict | None = None


def _compact(v, limit: int = 80) -> str:
    s = json.dumps(v, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)
    return s if len(s) <= limit else s[:limit - 1] + "…"


def _backtest_item(session: Session, bt: Backtest, ref: dict, study: dict | None = None) -> Item:
    from lmf_quant.api.routers.backtests import _metrics, _timeseries

    ts = _timeseries(session, bt.id)
    stored = _metrics(session, bt.id)
    snap = bt.data_snapshot or {}
    label = bt.name or str((bt.config or {}).get("strategy"))
    if study:
        label = f"{study['name'] or study['kind']} · célula {study['cell_index']}: {label}"
    return Item(
        ref=ref, kind="study_cell" if study else "backtest", label=label, config=bt.config,
        record=RunRecord.of(bt.id, bt.config, snap, bt.dataset_hash, bt.engine_version, ts.index), origin="recorded",
        config_hash=bt.config_hash, dataset_hash=bt.dataset_hash, engine_version=bt.engine_version,
        created_at=bt.created_at.isoformat() if bt.created_at else None, backtest_id=str(bt.id), study=study,
        tier=backtest_data_tier(session, bt), metrics=stored.get("strategy", {}).get("full", {}), ts=ts,
        ppy=stored_periods_per_year(bt.config, snap), rules_version=(snap.get("execution_rules") or {}).get("version"),
        snapshot=snap)


def _study_info(study: ResearchRun, index: int, cell: ResearchCell, backed: bool) -> dict:
    return {"id": str(study.id), "kind": study.kind, "name": study.name, "cell_index": index, "fold": cell.fold,
            "backtest_backed": backed}


def _cell_item(session: Session, ref: dict) -> Item:
    study = load_study(session, UUID(ref["study_id"]))
    _require_cells_kind(study)
    rows = _cells(session, study.id)
    index = ref["index"]
    if index >= len(rows):
        raise NotFoundError(f"Cell {index} not found: study {study.id} has {len(rows)} cells (0..{len(rows) - 1})")
    cell = rows[index]
    if study.kind in BACKTEST_BACKED:
        bt_ids = _backtest_ids(study)
        cells = (study.result or {}).get("cells") or []
        bid = bt_ids[index] if index < len(bt_ids) else None
        if not bid or (cells[index].get("config_hash") or None) != (cell.config_hash or None):
            raise ValidationError(f"célula {index} do estudo {study.id}: o registro da célula e o resultado do estudo não "
                                  "concordam (config_hash); a célula não é comparada")
        bt = session.get(Backtest, UUID(bid))
        if bt is None:
            raise NotFoundError(f"The backtest of cell {index} of study {study.id} was deleted; the cell's metrics remain in "
                                f"GET /research/{study.id}")
        if bt.config_hash != cell.config_hash:
            raise ValidationError(f"célula {index} do estudo {study.id}: o backtest {bt.id} tem outro config_hash que a célula")
        return _backtest_item(session, bt, ref, _study_info(study, index, cell, True))
    cfg = reconstruct_cell_config(study, cell, index)
    rid = f"{study.id}#{index}"
    label = f"{study.name or study.kind} · célula {index}" + (f" (dobra {cell.fold})" if cell.fold else "") + f": {_compact(cell.params)}"
    return Item(
        ref=ref, kind="study_cell", label=label, config=cfg,
        record=RunRecord(rid, cfg, {}, cell.dataset_hash, cell.engine_version, None, None, None), origin="reconstructed_verified",
        config_hash=cell.config_hash, dataset_hash=cell.dataset_hash, engine_version=cell.engine_version,
        created_at=cell.created_at.isoformat() if cell.created_at else None, study=_study_info(study, index, cell, False),
        tier=None, metrics=cell.metrics)


def resolve(session: Session, ref: dict) -> Item:
    if ref["kind"] == "backtest":
        return _backtest_item(session, load_backtest(session, UUID(ref["id"])), ref)
    return _cell_item(session, ref)


# --- the payload -----------------------------------------------------------------------------------------------------------

def _not_recorded(it: Item) -> list[dict]:
    if it.study and not it.study["backtest_backed"]:
        return list(CELL_NOT_RECORDED)
    out = []
    if not it.rules_version:
        out.append({"field": "execution_rules", "reason": "versão das regras de execução não gravada neste run (run anterior "
                    "ao registro; por convenção da plataforma segue rules_v0)"})
    if not it.tier:
        out.append({"field": "data_tier", "reason": "camada de dados não disponível para este run"})
    if it.ts is None or not len(it.ts):
        out.append({"field": "series", "reason": "o backtest não tem série temporal gravada"})
    if not ((it.snapshot or {}).get("strategy") or {}).get("implementation_hash"):
        out.append({"field": "strategy_implementation", "reason": "hash de implementação da estratégia não gravado neste run"})
    return out


def _item_block(i: int, it: Item) -> dict:
    cfg, snap = it.config, it.snapshot or {}
    ident = snap.get("strategy") if isinstance(snap.get("strategy"), dict) else {}
    has_series = it.ts is not None and len(it.ts) > 0
    r = it.record
    return {
        "index": i, "ref": it.ref, "kind": it.kind, "label": it.label, "backtest_id": it.backtest_id, "has_series": has_series,
        "study": it.study, "config_origin": it.origin, "config_hash": it.config_hash, "dataset_hash": it.dataset_hash,
        "engine_version": it.engine_version, "created_at": it.created_at,
        "strategy": {"code": cfg.get("strategy"), "parameters": cfg.get("parameters"), "version": ident.get("version"),
                     "implementation_hash": ident.get("implementation_hash")},
        "rules_version": it.rules_version, "data_tier": (it.tier or {}).get("tier"),
        "window": {"start_date": cfg.get("start_date"), "end_date": cfg.get("end_date"), "first_bar": r.first_bar,
                   "last_bar": r.last_bar, "bars": r.bars},
        "not_recorded": _not_recorded(it)}


def _metrics_block(items: list[Item], w) -> dict:
    values = [None if it.metrics is None else {k: it.metrics.get(k) for k in CELL_METRICS} for it in items]
    basis = [("backtest: métricas gravadas (amostra full)" if it.backtest_id else "célula: métricas gravadas na célula")
             for it in items]
    common = None
    if w is not None:
        common = [window_metrics(within(it.ts, *w), it.ppy) if it.ts is not None and len(it.ts) else None for it in items]
    return {"keys": list(CELL_METRICS), "basis": basis, "values": values, "common_window": common,
            "note": "Métricas como gravadas; na janela comum, recalculadas sobre a série gravada (somente itens com série)."}


def _series_block(items: list[Item]) -> tuple[dict | None, str | None, tuple | None]:
    idx = [i for i, it in enumerate(items) if it.ts is not None and len(it.ts)]
    left = [i for i in range(len(items)) if i not in idx]
    why = None
    if left:
        why = "sem série gravada: " + ", ".join(f"item {i} ({items[i].label})" for i in left)
    if len(idx) < 2:
        return None, (why + "; " if why else "") + "são necessárias ao menos 2 séries gravadas para a janela comum", None
    frames = [items[i].ts for i in idx]
    w = common_window(frames)
    series = aligned_series(frames)
    if series is None or w is None:
        return None, (why + "; " if why else "") + "as janelas dos itens com série não se sobrepõem", None
    return ({"items": idx, "common_window": {"start": w[0].isoformat(), "end": w[1].isoformat(),
                                             "bars": [int(((f.index >= w[0]) & (f.index <= w[1])).sum()) for f in frames]},
             **series}, why, w)


def unified(session: Session, refs: list[dict]) -> dict:
    """``POST /comparison/unified`` (contract_report.md)."""
    seen: dict[str, int] = {}
    items: list[Item] = []
    for i, ref in enumerate(refs):
        it = resolve(session, ref)
        key = f"backtest:{it.backtest_id}" if it.backtest_id else f"cell:{ref['study_id']}:{ref['index']}"
        if key in seen:
            raise ValidationError(f"items[{i}] repeats items[{seen[key]}] (the same "
                                  f"{'backtest' if it.backtest_id else 'study cell'}): each run can be compared once")
        seen[key] = i
        items.append(it)
    cells = frozenset(i for i, it in enumerate(items) if it.origin != "recorded")
    comp = comparability([it.record for it in items], {k: cells for k in UNRECORDED_BY_CELLS} if cells else None)
    labels = [it.label for it in items]
    tiers = [None if not it.tier else {k: it.tier.get(k) for k in ("tier", "providers", "exploratory_providers")}
             for it in items]
    from lmf_quant.analytics.comparison import normalized_configs

    diff = config_diff(normalized_configs([it.config for it in items]), comp, tiers, labels)
    series, series_note, w = _series_block(items)
    return {"schema": SCHEMA, "items": [_item_block(i, it) for i, it in enumerate(items)], "comparability": comp,
            "config_diff": diff, "metrics": _metrics_block(items, w), "series": series, "series_note": series_note,
            "note": NOTE}
