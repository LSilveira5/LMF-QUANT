"""Study "N allocation methods over the same configuration" (B4.2a, P3) - the pattern of ``research.strategy_comparison``.

2 to 10 portfolio methods (a ``PortfolioConfig`` each: method + its parameters, optional label) run on ONE common
configuration: strategy and its parameters, assets / universe, window, costs, currency, price basis, frequency, execution,
capital, benchmark, risk-free... The common configuration is submitted ONCE without ``portfolio`` / ``name``; each cell's
``BacktestConfig`` is that same dict plus the method's ``portfolio`` and label (``name``): identical conditions BY CONSTRUCTION.

Design (no migration, no ``ResearchSpec`` / ``Study`` / ``BacktestConfig`` change, no existing study or job kind modified):

* a job kind of its own, ``allocator_comparison`` (``POST /jobs``), stored as a ``research_runs`` row of kind
  ``allocator_comparison`` with one ``research_cells`` row per method (``params`` = ``{"portfolio": ...}``);
* submission (``prepare_submit``) validates the common configuration once (errors under ``config``), every method (under
  ``methods[i]``), refuses RULE_BUILDER outright (it sizes its own positions: ``BacktestConfig`` refuses any method other than
  ``strategy`` with it, and a study of >= 2 distinct methods always has one), refuses duplicates by RESOLVED portfolio
  configuration (defaults filled), applies the strategy version gate, and pins the submit instant;
* the job runs the passes of ``strategy_comparison`` (download pass on transactions that hold nothing, ONE knowledge instant
  ``strategy_comparison.study_instant``, persisted pass of plain backtests ``BacktestRunner(session, MarketDataService(session),
  knowledge_as_of=<instant>).run(cfg)``) and commits ONCE: a failure or a cancel leaves no backtest and no study; a failure names
  the method (``methods[k] (...)`` and ``error_detail.candidate``);
* the result is read through the SAME comparison payload and screen (``GET /research/{id}/comparison``); comparability classes a
  difference of allocator as ``allocation`` (dimension ``allocator``, ``analytics.comparison``) - the thing compared here, shown,
  never ranked;
* ``prior_trials`` (Deflated Sharpe, ``research.sensitivity``) counts only ``sensitivity`` / ``walk_forward`` research runs: the N
  backtests of this study count as N standalone backtests do (zero). Revisited in B4.3.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any

from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import text
from sqlalchemy.orm import Session

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.errors import JobCancelled, LMFError, ValidationError
from lmf_quant.jobs.backtest_job import CANCEL_TEXT, PIN_KEY, _pinned
from lmf_quant.research.strategy_comparison import CellRuns, _located, _service, study_instant

KIND = "allocator_comparison"
MIN_METHODS, MAX_METHODS = 2, 10
CELL_KEYS = ("portfolio", "name")           # the only keys in which the cells differ
RULE_BUILDER = "RULE_BUILDER"
PLACEHOLDER_PORTFOLIO = {"method": "equal_weight"}    # validates the common configuration alone (any assets / universe)


# B4.2a audit LOW-6: the fields each method USES (``portfolio.allocators``: ``build_allocator`` returns no allocator for
# "strategy"; ``schedule`` reads ``rebalance``; estimators read ``lookback`` - and only they need history; ``VolTargetPortfolio``
# ``target_vol``; ``FixedWeight`` ``weights``; optimizers ``covariance`` + ``constraints``, max_sharpe also ``expected_returns``; hrp
# ``covariance``). Two methods are duplicates when they would produce the same backtest: same method and same USED fields after
# defaults are filled (so explicit default constraints == omitted ones, an unused lookback is ignored).
USED_FIELDS: dict[str, tuple[str, ...]] = {
    "strategy": (),
    "equal_weight": ("rebalance",),
    "fixed_weight": ("rebalance", "weights"),
    "inverse_vol": ("rebalance", "lookback"),
    "risk_parity": ("rebalance", "lookback"),
    "momentum": ("rebalance", "lookback"),
    "vol_target": ("rebalance", "lookback", "target_vol"),
    "min_variance": ("rebalance", "lookback", "covariance", "constraints"),
    "max_diversification": ("rebalance", "lookback", "covariance", "constraints"),
    "max_sharpe": ("rebalance", "lookback", "covariance", "constraints", "expected_returns"),
    "hrp": ("rebalance", "lookback", "covariance"),
}


def method_key(p) -> str:
    """Identity of a resolved ``PortfolioConfig`` (or None = the strategy's own sizing) for the duplicate rule."""
    if p is None:
        return json.dumps({"method": "strategy"}, sort_keys=True)
    d = p.model_dump(mode="json")
    # B4.2b: a drift band (opt-in, absent when unset) changes the backtest of every allocation method
    band = {"drift_band": d["drift_band"]} if d.get("drift_band") is not None else {}
    return json.dumps({"method": p.method, **{k: d.get(k) for k in USED_FIELDS[p.method]}, **band}, sort_keys=True,
                      default=str)


class AllocatorCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    portfolio: dict[str, Any] = Field(..., description="A portfolio configuration (BacktestConfig.portfolio: method + parameters)")
    label: str | None = Field(None, max_length=200, description="Name of this cell's backtest (enters its config_hash, as the "
                                                               "name of any backtest does)")


class AllocatorComparisonRequest(BaseModel):
    """``config``: the common configuration - every ``BacktestConfig`` field EXCEPT ``portfolio`` and ``name`` (``strategy``
    and ``parameters`` included). ``methods``: 2 to 10 distinct portfolio configurations. Structure only."""

    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(None, max_length=200)
    config: dict[str, Any]
    methods: list[AllocatorCandidate] = Field(..., min_length=MIN_METHODS, max_length=MAX_METHODS)

    def cell_configs(self) -> list[BacktestConfig]:
        return [BacktestConfig.model_validate({**self.config, "portfolio": m.portfolio, "name": m.label}) for m in self.methods]


def request_of(params: dict) -> AllocatorComparisonRequest:
    return AllocatorComparisonRequest.model_validate({k: v for k, v in params.items() if k != PIN_KEY})


def _method(cfg: BacktestConfig) -> str:
    return cfg.portfolio.method if cfg.portfolio is not None else "strategy"


def validate_request(params: dict) -> AllocatorComparisonRequest:
    """Content validation in the formats of ``POST /backtests`` (as ``strategy_comparison.validate_request``)."""
    from lmf_quant.strategies.registry import build_strategy

    try:
        body = request_of(params)
    except PydanticValidationError as exc:
        raise RequestValidationError(_located(exc, ("body",))) from None
    per_cell = sorted(set(body.config) & set(CELL_KEYS))
    if per_cell:
        raise RequestValidationError([{"type": "value_error", "loc": ("body", "config", k), "input": body.config[k],
                                       "msg": f"'{k}' is given per method in 'methods', not in the common config"}
                                      for k in per_cell])
    if str(body.config.get("strategy") or "").upper() == RULE_BUILDER:
        raise ValidationError("RULE_BUILDER sizes its own positions (the tree's 'sizing'): a portfolio method other than "
                              "'strategy' would size them again, so an allocator comparison cannot run it (methods other than "
                              "'strategy' are refused with RULE_BUILDER); compare allocators with a coded strategy")
    try:
        common = BacktestConfig.model_validate({**body.config, "portfolio": PLACEHOLDER_PORTFOLIO, "name": None})
    except PydanticValidationError as exc:
        raise RequestValidationError(_located(exc, ("body", "config"))) from None
    try:
        build_strategy(common.strategy, common.parameters)
    except LMFError as exc:
        raise ValidationError(f"config ({common.strategy}): {exc}") from None
    seen: dict[str, int] = {}
    for i, m in enumerate(body.methods):
        try:
            cfg = BacktestConfig.model_validate({**body.config, "portfolio": m.portfolio, "name": m.label})
        except PydanticValidationError as exc:
            raise RequestValidationError(_located(exc, ("body", "methods", i), {"name": "label"})) from None
        key = method_key(cfg.portfolio)
        if key in seen:
            raise ValidationError(f"methods[{i}] repeats methods[{seen[key]}] (same method and the same parameters it uses, "
                                  "after defaults)")
        seen[key] = i
    return body


def prepare_submit(session: Session, params: dict, now: datetime | None = None) -> dict:
    """Validate (``validate_request``), apply the strategy version gate, pin the submit instant."""
    from datetime import UTC

    from lmf_quant.strategies.identity import strategy_gate
    from lmf_quant.strategies.registry import get_strategy_class

    body = validate_request(params)
    strategy_gate(session, get_strategy_class(body.cell_configs()[0].strategy))
    stored = {k: v for k, v in params.items() if k != PIN_KEY}
    stored[PIN_KEY] = (now or session.scalar(text("SELECT clock_timestamp()"))).astimezone(UTC).isoformat()
    return stored


def common_config(cfg: BacktestConfig) -> dict:
    return {k: v for k, v in cfg.model_dump(mode="json").items() if k not in CELL_KEYS}


def _label(cfg: BacktestConfig) -> str:
    return cfg.name or _method(cfg)


def _named(exc: Exception, k: int, cfg: BacktestConfig) -> Exception:
    if isinstance(exc, LMFError) and not isinstance(exc, JobCancelled) and not getattr(exc, "study_candidate", None):
        exc.study_candidate = {"index": k, "method": _method(cfg), "label": cfg.name}
        if exc.args:
            exc.args = (f"methods[{k}] ({_label(cfg)}): {exc.args[0]}", *exc.args[1:])
    return exc


def download_pass(s: Session, cfgs: list[BacktestConfig], pin, ctx) -> set[int]:
    from lmf_quant.backtest.runner import BacktestRunner

    ids: set[int] = set()
    n = len(cfgs)
    for k, cfg in enumerate(cfgs):
        if ctx.cancelled():
            raise JobCancelled(CANCEL_TEXT)
        ctx.progress(0.02 + 0.4 * k / n, f"downloading data {k + 1} of {n}: {_label(cfg)}", force=True)
        s.rollback()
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


def run_cells(s: Session, cfgs: list[BacktestConfig], pin, ctx) -> CellRuns:
    from lmf_quant.backtest.runner import BacktestRunner

    instant = study_instant(s, download_pass(s, cfgs, pin, ctx), pin, ctx)
    s.rollback()
    outs = []
    n = len(cfgs)
    for k, cfg in enumerate(cfgs):
        if ctx.cancelled():
            raise JobCancelled(CANCEL_TEXT)
        ctx.progress(0.45 + 0.5 * k / n, f"backtest {k + 1} of {n}: {_label(cfg)}", force=True)
        try:
            outs.append(BacktestRunner(s, data=_service(s, ctx), knowledge_as_of=instant).run(cfg))
        except LMFError as exc:
            raise _named(exc, k, cfg)
    return CellRuns(outs, instant.isoformat())


def study_result(body: AllocatorComparisonRequest, cfgs: list[BacktestConfig], outs: list, duration_ms: int) -> dict:
    from lmf_quant.analytics.comparison import RunRecord, comparability
    from lmf_quant.core.version import ENGINE_VERSION
    from lmf_quant.data.data_tier import merge_data_tiers
    from lmf_quant.research.sensitivity import _pick

    records, cells = [], []
    for i, (m, cfg, out) in enumerate(zip(body.methods, cfgs, outs, strict=True)):
        bt, rep = out.backtest, out.report["strategy"]
        records.append(RunRecord.of(bt.id, bt.config, bt.data_snapshot, bt.dataset_hash, bt.engine_version,
                                    out.engine.timeseries.index))
        cells.append({"index": i, "method": _method(cfg),
                      "portfolio": cfg.portfolio.model_dump(mode="json") if cfg.portfolio is not None else None,
                      "label": m.label, "strategy": cfg.strategy, "params": cfg.parameters,
                      "backtest_id": str(bt.id), "config_hash": bt.config_hash, "dataset_hash": bt.dataset_hash,
                      "valid": True, "error": None, "metrics": _pick(rep["full"]),
                      "in_sample": _pick(rep["in_sample"]) if "in_sample" in rep else None,
                      "out_of_sample": _pick(rep["out_of_sample"]) if "out_of_sample" in rep else None})
    return {"backtest_ids": [c["backtest_id"] for c in cells],
            "methods": [m.model_dump(mode="json") for m in body.methods],
            "common_config": common_config(cfgs[0]), "cells": cells,
            "knowledge_as_of": getattr(outs, "knowledge_as_of", None),
            "comparability": comparability(records),
            "data_tier": merge_data_tiers([out.backtest.data_snapshot.get("data_tier") for out in outs]),
            "engine_version": ENGINE_VERSION, "duration_ms": duration_ms,
            "note": "Values side by side; no ranking or score is computed."}


def save(s: Session, name: str | None, result: dict, seed: int | None):
    from lmf_quant.core.version import APP_VERSION, ENGINE_VERSION
    from lmf_quant.database.models import ResearchCell, ResearchRun

    run = ResearchRun(kind=KIND, name=name, base_config=result["common_config"],
                      study_params={"methods": result["methods"]}, result=result,
                      engine_version=ENGINE_VERSION, app_version=APP_VERSION, random_seed=seed,
                      duration_ms=result["duration_ms"])
    s.add(run)
    s.flush()
    s.add_all([ResearchCell(research_run_id=run.id, fold=None, strategy=c["strategy"], params={"portfolio": c["portfolio"]},
                            config_hash=c["config_hash"], dataset_hash=c["dataset_hash"], valid=True, error=None,
                            metrics=c["metrics"], in_sample=c["in_sample"], out_of_sample=c["out_of_sample"],
                            engine_version=ENGINE_VERSION) for c in result["cells"]])
    s.flush()
    return run


def run_allocator_comparison(s: Session, params: dict, ctx) -> dict:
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
