"""Study "N strategies over the same configuration" (B4.1.5, S5b).

N strategy candidates (strategy code + parameters, optional label) run on ONE common configuration: window, assets /
universe, costs, currency, price basis, frequency, execution, capital, benchmark, risk-free... The common configuration is
submitted ONCE without ``strategy`` / ``parameters`` / ``name``, and each cell's ``BacktestConfig`` is that same dict plus
the candidate's strategy, parameters and label (``name``), so the cells cannot differ in anything else: identical window
and conditions BY CONSTRUCTION.

Design (least invasive; no migration, no ``ResearchSpec`` / ``Study`` change, so no ``spec_hash`` moves):

* a job kind of its own, ``strategy_comparison`` (``POST /jobs``), stored as a ``research_runs`` row of kind
  ``strategy_comparison`` with one ``research_cells`` row per candidate (both tables have free-text kinds);
* submission (``prepare_submit``) validates the common configuration once (errors located under ``config``), every
  candidate (under ``strategies[i]``), refuses duplicates by RESOLVED parameters (``{}`` and the explicit defaults are the
  same candidate) and applies the strategy version gate to EVERY strategy (422 before anything is queued); the submit instant
  is pinned as the preferred knowledge instant (``jobs.backtest_job.PIN_KEY``);
* the job runs in two passes (audit H3):

  1. DOWNLOAD pass: every candidate runs once WITHOUT persisting, each on a transaction that holds nothing (rolled back
     before and after), so every download it needs - its own warm-up history, benchmarks, FX, risk-free, series - goes
     through the B4.1.0b isolated ingestion (never inside a write transaction, ``first_seen_at`` never back-dated);
  2. ONE knowledge instant is fixed after all downloads, as the ``backtest`` job does: the submit instant, unless a ledger
     row of the study's listings was first seen after it (then the database clock after the downloads);
  3. PERSISTED pass: every cell runs as a plain, persisted backtest with that instant
     (``BacktestRunner(session, MarketDataService(session), knowledge_as_of=<instant>).run(cfg)``) - bit for bit the
     standalone backtest of the same configuration and instant (tested);

  NOTHING is committed until every cell succeeded: a failure or a cancel leaves no backtest and no study (all-or-nothing). A
  failure names the candidate (``error`` text and ``error_detail.candidate``);
* cells run one after the other (a cell is a persisted backtest; pool children of ``research.parallel`` only read);
* ``prior_trials`` (cumulative Deflated Sharpe of sensitivity / walk-forward, review H10) counts only research runs of kind
  ``sensitivity`` / ``walk_forward``: the N backtests of this study count exactly as N standalone backtests do (not at all).
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any

import pandas as pd
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import text
from sqlalchemy.orm import Session

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.errors import JobCancelled, LMFError, ValidationError
from lmf_quant.jobs.backtest_job import CANCEL_TEXT, PIN_KEY, _pinned
from lmf_quant.strategies.rules.grammar import RuleValidationError

KIND = "strategy_comparison"
MIN_STRATEGIES, MAX_STRATEGIES = 2, 10
CELL_KEYS = ("strategy", "parameters", "name")       # the only keys in which the cells differ
PLACEHOLDER_STRATEGY = "BUY_AND_HOLD"                 # validates the common configuration alone (no parameters)


class StrategyCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategy: str = Field(..., min_length=1, description="Registered strategy code (GET /strategies)")
    parameters: dict[str, Any] = Field(default_factory=dict, description="The strategy's parameters (its JSON Schema)")
    label: str | None = Field(None, max_length=200, description="Name of this cell's backtest (enters its config_hash, "
                                                               "as the name of any backtest does)")


class StrategyComparisonRequest(BaseModel):
    """``config``: the common configuration - every ``BacktestConfig`` field EXCEPT ``strategy``, ``parameters`` and
    ``name``. ``strategies``: 2 to 10 distinct candidates. Structure only: ``validate_request`` checks the content."""

    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(None, max_length=200)
    config: dict[str, Any]
    strategies: list[StrategyCandidate] = Field(..., min_length=MIN_STRATEGIES, max_length=MAX_STRATEGIES)

    def cell_configs(self) -> list[BacktestConfig]:
        return [BacktestConfig.model_validate({**self.config, "strategy": c.strategy, "parameters": c.parameters,
                                               "name": c.label}) for c in self.strategies]


def request_of(params: dict) -> StrategyComparisonRequest:
    """The request of a job's stored params (the reserved pin key is not part of it). Structure only."""
    return StrategyComparisonRequest.model_validate({k: v for k, v in params.items() if k != PIN_KEY})


def _located(exc: PydanticValidationError, prefix: tuple, rename: dict | None = None) -> list[dict]:
    out = []
    for e in exc.errors(include_url=False):
        loc = tuple(e.get("loc", ()))
        if rename and loc and loc[0] in rename:
            loc = (rename[loc[0]], *loc[1:])
        out.append({**e, "loc": (*prefix, *loc)})
    return out


def validate_request(params: dict) -> StrategyComparisonRequest:
    """Content validation, in the formats of ``POST /backtests`` (audit LOW-3): a field error -> ``RequestValidationError``
    located at ``body.config.<field>`` (the common configuration, validated ONCE) or ``body.strategies.<i>.<field>`` (a
    candidate); an unknown strategy, invalid strategy parameters or a repeated candidate -> domain ``ValidationError``
    naming ``strategies[i]``."""
    from lmf_quant.strategies.registry import build_strategy

    try:
        body = request_of(params)
    except PydanticValidationError as exc:
        raise RequestValidationError(_located(exc, ("body",))) from None
    per_cell = sorted(set(body.config) & set(CELL_KEYS))
    if per_cell:
        raise RequestValidationError([{"type": "value_error", "loc": ("body", "config", k), "input": body.config[k],
                                       "msg": f"'{k}' is given per candidate in 'strategies', not in the common config"}
                                      for k in per_cell])
    try:
        BacktestConfig.model_validate({**body.config, "strategy": PLACEHOLDER_STRATEGY, "parameters": {}, "name": None})
    except PydanticValidationError as exc:
        raise RequestValidationError(_located(exc, ("body", "config"))) from None
    seen: dict[str, int] = {}
    for i, c in enumerate(body.strategies):
        try:
            cfg = BacktestConfig.model_validate({**body.config, "strategy": c.strategy, "parameters": c.parameters,
                                                 "name": c.label})
        except PydanticValidationError as exc:
            raise RequestValidationError(_located(exc, ("body", "strategies", i), {"name": "label"})) from None
        except RuleValidationError as exc:      # B4.1.3a: an invalid RULE_BUILDER tree, every error by path, located
            exc.location = f"strategies[{i}].parameters"
            if exc.args:
                exc.args = (f"strategies[{i}] ({c.strategy}): {exc.args[0]}", *exc.args[1:])
            raise
        try:
            resolved = build_strategy(cfg.strategy, cfg.parameters).params.model_dump(mode="json")
        except LMFError as exc:
            raise ValidationError(f"strategies[{i}] ({c.strategy}): {exc}") from None
        key = json.dumps([cfg.strategy, resolved], sort_keys=True, default=str)     # audit LOW-2: resolved parameters
        if key in seen:
            raise ValidationError(f"strategies[{i}] repeats strategies[{seen[key]}] (same strategy and resolved parameters)")
        seen[key] = i
    return body


def prepare_submit(session: Session, params: dict, now: datetime | None = None) -> dict:
    """Validate a submission (``validate_request``), apply the strategy version gate of EVERY candidate strategy
    (``StrategyVersionError``, 422) and return the params to store with the submit instant pinned (a client-supplied pin is
    discarded)."""
    from datetime import UTC

    from lmf_quant.strategies.identity import strategy_gate
    from lmf_quant.strategies.registry import get_strategy_class

    body = validate_request(params)
    for code in sorted({cfg.strategy for cfg in body.cell_configs()}):
        strategy_gate(session, get_strategy_class(code))
    stored = {k: v for k, v in params.items() if k != PIN_KEY}
    stored[PIN_KEY] = (now or session.scalar(text("SELECT clock_timestamp()"))).astimezone(UTC).isoformat()
    return stored


def common_config(cfg: BacktestConfig) -> dict:
    """The common configuration of the study (a cell's config without its per-cell keys)."""
    return {k: v for k, v in cfg.model_dump(mode="json").items() if k not in CELL_KEYS}


def _service(s: Session, ctx):
    from lmf_quant.data import service

    svc = service.MarketDataService(s)
    svc.cancel_check = ctx.cancelled
    return svc


def _named(exc: Exception, k: int, cfg: BacktestConfig) -> Exception:
    """The failing candidate named in the error text and in ``error_detail.candidate`` (audit LOW-4)."""
    if isinstance(exc, LMFError) and not isinstance(exc, JobCancelled) and not getattr(exc, "study_candidate", None):
        exc.study_candidate = {"index": k, "strategy": cfg.strategy, "label": cfg.name}
        if exc.args:
            exc.args = (f"strategies[{k}] ({cfg.name or cfg.strategy}): {exc.args[0]}", *exc.args[1:])
    return exc


def _utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


def download_pass(s: Session, cfgs: list[BacktestConfig], pin, ctx) -> set[int]:
    """Every candidate run once, NOT persisted, each on a transaction that holds nothing: all downloads happen through the
    isolated ingestion before the first persisted write. Returns the listing ids the candidates read."""
    from lmf_quant.backtest.runner import BacktestRunner

    ids: set[int] = set()
    n = len(cfgs)
    for k, cfg in enumerate(cfgs):
        if ctx.cancelled():
            raise JobCancelled(CANCEL_TEXT)
        ctx.progress(0.02 + 0.4 * k / n, f"downloading data {k + 1} of {n}: {cfg.name or cfg.strategy}", force=True)
        s.rollback()                     # nothing held: every download of this pass runs on its own ingestion session
        try:
            out = BacktestRunner(s, data=_service(s, ctx), knowledge_floor=pin).run(cfg, persist=False)
        except LMFError as exc:
            raise _named(exc, k, cfg)
        for a in out.backtest.data_snapshot.get("assets") or []:
            lid = (a.get("listing") or {}).get("listing_id")
            if lid is not None:
                ids.add(int(lid))
    s.rollback()
    return ids


def study_instant(s: Session, listing_ids: set[int], pin, ctx) -> pd.Timestamp:
    """ONE knowledge instant for every cell, fixed after the download pass: the submit instant unless a ledger row of the
    study's listings was first seen (or closed) after it - then the database clock now, after every download."""
    svc = _service(s, ctx)
    if pin is not None:
        newest = svc.newest_ledger_row(sorted(listing_ids))
        if newest is None or _utc(newest) <= _utc(pin):
            return _utc(pin)
    return _utc(svc.db_now())


class CellRuns(list):
    """The cells' ``RunOutput`` objects, in candidate order, with the ONE knowledge instant they all read."""

    def __init__(self, outs, knowledge_as_of: str):
        super().__init__(outs)
        self.knowledge_as_of = knowledge_as_of


def run_cells(s: Session, cfgs: list[BacktestConfig], pin, ctx) -> CellRuns:
    """Download pass, one knowledge instant, persisted pass (into ``s``, NOT committed). Cancel is checked before each run
    (and by the data service between provider calls)."""
    from lmf_quant.backtest.runner import BacktestRunner

    instant = study_instant(s, download_pass(s, cfgs, pin, ctx), pin, ctx)
    s.rollback()
    outs = []
    n = len(cfgs)
    for k, cfg in enumerate(cfgs):
        if ctx.cancelled():
            raise JobCancelled(CANCEL_TEXT)
        ctx.progress(0.45 + 0.5 * k / n, f"backtest {k + 1} of {n}: {cfg.name or cfg.strategy}", force=True)
        try:
            outs.append(BacktestRunner(s, data=_service(s, ctx), knowledge_as_of=instant).run(cfg))
        except LMFError as exc:
            raise _named(exc, k, cfg)
    return CellRuns(outs, instant.isoformat())


def study_result(body: StrategyComparisonRequest, cfgs: list[BacktestConfig], outs: list, duration_ms: int) -> dict:
    from lmf_quant.analytics.comparison import RunRecord, comparability
    from lmf_quant.core.version import ENGINE_VERSION
    from lmf_quant.data.data_tier import merge_data_tiers
    from lmf_quant.research.sensitivity import _pick

    records, cells = [], []
    for i, (c, cfg, out) in enumerate(zip(body.strategies, cfgs, outs, strict=True)):
        bt, rep = out.backtest, out.report["strategy"]
        records.append(RunRecord.of(bt.id, bt.config, bt.data_snapshot, bt.dataset_hash, bt.engine_version,
                                    out.engine.timeseries.index))
        cells.append({"index": i, "strategy": cfg.strategy, "params": cfg.parameters, "label": c.label,
                      "backtest_id": str(bt.id), "config_hash": bt.config_hash, "dataset_hash": bt.dataset_hash,
                      "valid": True, "error": None, "metrics": _pick(rep["full"]),
                      "in_sample": _pick(rep["in_sample"]) if "in_sample" in rep else None,
                      "out_of_sample": _pick(rep["out_of_sample"]) if "out_of_sample" in rep else None})
    return {"backtest_ids": [c["backtest_id"] for c in cells],
            "strategies": [c.model_dump(mode="json") for c in body.strategies],
            "common_config": common_config(cfgs[0]), "cells": cells,
            "knowledge_as_of": getattr(outs, "knowledge_as_of", None),
            "comparability": comparability(records),
            "data_tier": merge_data_tiers([out.backtest.data_snapshot.get("data_tier") for out in outs]),
            "engine_version": ENGINE_VERSION, "duration_ms": duration_ms,
            "note": "Values side by side; no ranking or score is computed."}


def save(s: Session, name: str | None, result: dict, seed: int | None):
    """One ``research_runs`` row (kind ``strategy_comparison``) and one ``research_cells`` row per candidate."""
    from lmf_quant.core.version import APP_VERSION, ENGINE_VERSION
    from lmf_quant.database.models import ResearchCell, ResearchRun

    run = ResearchRun(kind=KIND, name=name, base_config=result["common_config"],
                      study_params={"strategies": result["strategies"]}, result=result,
                      engine_version=ENGINE_VERSION, app_version=APP_VERSION, random_seed=seed,
                      duration_ms=result["duration_ms"])
    s.add(run)
    s.flush()
    s.add_all([ResearchCell(research_run_id=run.id, fold=None, strategy=c["strategy"], params=c["params"],
                            config_hash=c["config_hash"], dataset_hash=c["dataset_hash"], valid=True, error=None,
                            metrics=c["metrics"], in_sample=c["in_sample"], out_of_sample=c["out_of_sample"],
                            engine_version=ENGINE_VERSION) for c in result["cells"]])
    s.flush()
    return run


def run_strategy_comparison(s: Session, params: dict, ctx) -> dict:
    """The job handler: download pass, N persisted cells, the study row, ONE commit at the end (nothing partial)."""
    t0 = time.perf_counter()
    ctx.progress(0.01, "validating", force=True)
    body = request_of(params)
    cfgs = body.cell_configs()
    outs = run_cells(s, cfgs, _pinned(params), ctx)
    if ctx.cancelled(fresh=True):
        raise JobCancelled(CANCEL_TEXT)
    ctx.progress(0.96, "comparing", force=True)
    result = study_result(body, cfgs, outs, int((time.perf_counter() - t0) * 1000))
    run = save(s, body.name, result, cfgs[0].random_seed)
    if ctx.cancelled(fresh=True):
        raise JobCancelled(CANCEL_TEXT)
    s.commit()
    return {"research_run_id": str(run.id), "backtest_ids": result["backtest_ids"],
            "comparable": result["comparability"]["comparable"], "verdict": result["comparability"]["verdict"],
            "knowledge_as_of": result["knowledge_as_of"]}
