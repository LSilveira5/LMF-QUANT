"""Study "custo x slippage" (B4.3, R2 partial) - the pattern of ``research.allocator_comparison``.

The SAME configuration runs over a grid of commission x slippage values (1 to 6 values each, 2 to 25 cells). The common
configuration is submitted ONCE without ``commission`` / ``slippage`` / ``name``; each cell's ``BacktestConfig`` is that dict plus
its commission and slippage, ``name`` None: a cell is BY CONSTRUCTION the standalone backtest of that configuration
(``POST /backtests`` of the same body at the study's knowledge instant), with its own config_hash.

Design (no migration, no ``ResearchSpec`` / ``Study`` / ``BacktestConfig`` change, no existing study or job kind modified):

* a job kind of its own, ``cost_sensitivity`` (``POST /jobs``), stored as a ``research_runs`` row of kind ``cost_sensitivity``
  with one ``research_cells`` row per cell (``params`` = ``{"commission": c, "slippage": s}``);
* submission (``prepare_submit``) validates the common configuration once (errors under ``config``), the two value lists,
  applies the strategy version gate and pins the submit instant;
* the job runs the passes of ``strategy_comparison``: a download pass (the cells differ only in costs, so they read the same
  data; every cell still runs it - a cell is never assumed equal to another), ONE knowledge instant, the persisted pass of plain
  backtests, ONE commit: a failure or a cancel leaves no backtest and no study; a failure names the cell;
* the break-even cost is ONLY an interpolation between two computed cells (``analytics.robustness.break_even_axis``), labelled
  "interpolado" - never presented as a backtest;
* the execution-delay grid of R2 is NOT here: an execution other than the configured timing changes how a configuration
  executes and needs a rules version (out of this wave);
* ``prior_trials`` (``research.sensitivity``) is unchanged and does not count these cells; the R5 trial count of a single backtest
  (``services.robustness``) excludes them too: they vary costs only, not the strategy being selected.
"""

from __future__ import annotations

import itertools
import time
from datetime import datetime
from typing import Any, Literal

from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import text
from sqlalchemy.orm import Session

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.errors import JobCancelled, LMFError, ValidationError
from lmf_quant.jobs.backtest_job import CANCEL_TEXT, PIN_KEY, _pinned
from lmf_quant.research.strategy_comparison import CellRuns, _located, _service, study_instant

KIND = "cost_sensitivity"
CELL_KEYS = ("commission", "slippage", "name")
MAX_VALUES, MIN_CELLS, MAX_CELLS = 6, 2, 25
METRICS = ("excess_return", "cagr", "total_return", "sharpe")
CELL_METRICS = ("total_return", "cagr", "excess_return", "annualized_volatility", "sharpe", "sortino", "max_drawdown", "calmar",
                "number_of_trades", "annual_turnover", "time_in_market", "total_commission", "total_slippage")
BREAK_EVEN_DEFINITION = ("Custo de equilíbrio: ao longo de um eixo (o outro custo fixo), o primeiro par de células VIZINHAS "
                         "calculadas em que a métrica passa de positiva para zero ou negativa, interpolado linearmente entre "
                         "elas. É uma interpolação, não um backtest.")


class CostSensitivityRequest(BaseModel):
    """``config``: every ``BacktestConfig`` field EXCEPT ``commission``, ``slippage`` and ``name``. Structure only."""

    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(None, max_length=200)
    config: dict[str, Any]
    commissions: list[float] = Field(..., min_length=1, max_length=MAX_VALUES)
    slippages: list[float] = Field(..., min_length=1, max_length=MAX_VALUES)
    metric: Literal["excess_return", "cagr", "total_return", "sharpe"] = "excess_return"

    @field_validator("commissions", "slippages")
    @classmethod
    def _values(cls, v: list[float]) -> list[float]:
        if any(not (0.0 <= x <= 0.1) for x in v):
            raise ValueError("every value must be in [0, 0.1] (a fraction: 0.001 = 0.1%)")
        if len(set(v)) != len(v):
            raise ValueError("values must be distinct")
        return sorted(float(x) for x in v)

    def grid(self) -> list[tuple[float, float]]:
        """(commission, slippage) of each cell, row-major: slippage outer, commission inner."""
        return [(c, s) for s, c in itertools.product(self.slippages, self.commissions)]

    def cell_configs(self) -> list[BacktestConfig]:
        return [BacktestConfig.model_validate({**self.config, "commission": c, "slippage": s, "name": None})
                for c, s in self.grid()]


def request_of(params: dict) -> CostSensitivityRequest:
    return CostSensitivityRequest.model_validate({k: v for k, v in params.items() if k != PIN_KEY})


def validate_request(params: dict) -> CostSensitivityRequest:
    from lmf_quant.strategies.registry import build_strategy

    try:
        body = request_of(params)
    except PydanticValidationError as exc:
        raise RequestValidationError(_located(exc, ("body",))) from None
    per_cell = sorted(set(body.config) & set(CELL_KEYS))
    if per_cell:
        raise RequestValidationError([{"type": "value_error", "loc": ("body", "config", k), "input": body.config[k],
                                       "msg": f"'{k}' is set by the study grid ('commissions' / 'slippages'; cells have no "
                                              "name), not in the common config"} for k in per_cell])
    n = len(body.commissions) * len(body.slippages)
    if not MIN_CELLS <= n <= MAX_CELLS:
        raise RequestValidationError([{"type": "value_error", "loc": ("body", "commissions"), "input": n,
                                       "msg": f"the grid has {n} cells; it must have {MIN_CELLS} to {MAX_CELLS}"}])
    try:
        cfg = BacktestConfig.model_validate({**body.config, "commission": body.commissions[0],
                                             "slippage": body.slippages[0], "name": None})
    except PydanticValidationError as exc:
        raise RequestValidationError(_located(exc, ("body", "config"))) from None
    try:
        build_strategy(cfg.strategy, cfg.parameters)
    except LMFError as exc:
        raise ValidationError(f"config ({cfg.strategy}): {exc}") from None
    return body


def prepare_submit(session: Session, params: dict, now: datetime | None = None) -> dict:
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
    return f"comissão {cfg.commission:g}, slippage {cfg.slippage:g}"


def _named(exc: Exception, k: int, cfg: BacktestConfig) -> Exception:
    if isinstance(exc, LMFError) and not isinstance(exc, JobCancelled) and not getattr(exc, "study_candidate", None):
        exc.study_candidate = {"index": k, "commission": cfg.commission, "slippage": cfg.slippage}
        if exc.args:
            exc.args = (f"cells[{k}] ({_label(cfg)}): {exc.args[0]}", *exc.args[1:])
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


def break_even(commissions: list[float], slippages: list[float], values: list[list[float | None]]) -> dict:
    from lmf_quant.analytics.robustness import break_even_axis

    along_c, along_s = [], []
    for i, s_ in enumerate(slippages):
        r = break_even_axis(commissions, values[i])
        along_c.append({"slippage": s_, "status": r["status"], "commission": r["value"], "between": r["between"]})
    for j, c in enumerate(commissions):
        r = break_even_axis(slippages, [values[i][j] for i in range(len(slippages))])
        along_s.append({"commission": c, "status": r["status"], "slippage": r["value"], "between": r["between"]})
    return {"label": "interpolado", "definition": BREAK_EVEN_DEFINITION, "along_commission": along_c, "along_slippage": along_s}


def study_result(body: CostSensitivityRequest, cfgs: list[BacktestConfig], outs: list, duration_ms: int) -> dict:
    from lmf_quant.core.version import ENGINE_VERSION
    from lmf_quant.data.data_tier import merge_data_tiers

    cells = []
    for i, (cfg, out) in enumerate(zip(cfgs, outs, strict=True)):
        bt, full = out.backtest, out.report["strategy"]["full"]
        cells.append({"index": i, "commission": cfg.commission, "slippage": cfg.slippage, "strategy": cfg.strategy,
                      "backtest_id": str(bt.id), "config_hash": bt.config_hash, "dataset_hash": bt.dataset_hash,
                      "metrics": {k: full.get(k) for k in CELL_METRICS}})
    nc = len(body.commissions)
    values = [[cells[i * nc + j]["metrics"].get(body.metric) for j in range(nc)] for i in range(len(body.slippages))]
    return {"backtest_ids": [c["backtest_id"] for c in cells], "commissions": body.commissions, "slippages": body.slippages,
            "metric": body.metric, "common_config": common_config(cfgs[0]), "cells": cells,
            "matrix": {"rows": "slippage", "columns": "commission", "values": values},
            "break_even": {"metric": body.metric, **break_even(body.commissions, body.slippages, values)},
            "knowledge_as_of": getattr(outs, "knowledge_as_of", None),
            "data_tier": merge_data_tiers([out.backtest.data_snapshot.get("data_tier") for out in outs]),
            "engine_version": ENGINE_VERSION, "duration_ms": duration_ms,
            "note": "Valores lado a lado; nenhum ranking ou nota é calculado."}


def save(s: Session, name: str | None, body: CostSensitivityRequest, result: dict, seed: int | None):
    from lmf_quant.core.version import APP_VERSION, ENGINE_VERSION
    from lmf_quant.database.models import ResearchCell, ResearchRun

    run = ResearchRun(kind=KIND, name=name, base_config=result["common_config"],
                      study_params={"commissions": body.commissions, "slippages": body.slippages, "metric": body.metric},
                      result=result, engine_version=ENGINE_VERSION, app_version=APP_VERSION, random_seed=seed,
                      duration_ms=result["duration_ms"])
    s.add(run)
    s.flush()
    s.add_all([ResearchCell(research_run_id=run.id, fold=None, strategy=c["strategy"],
                            params={"commission": c["commission"], "slippage": c["slippage"]},
                            config_hash=c["config_hash"], dataset_hash=c["dataset_hash"], valid=True, error=None,
                            metrics=c["metrics"], in_sample=None, out_of_sample=None, engine_version=ENGINE_VERSION)
               for c in result["cells"]])
    s.flush()
    return run


def run_cost_sensitivity(s: Session, params: dict, ctx) -> dict:
    """The job handler: download pass, N persisted cells, the study row, ONE commit at the end (nothing partial)."""
    t0 = time.perf_counter()
    ctx.progress(0.01, "validating", force=True)
    body = request_of(params)
    cfgs = body.cell_configs()
    outs = run_cells(s, cfgs, _pinned(params), ctx)
    if ctx.cancelled(fresh=True):
        raise JobCancelled(CANCEL_TEXT)
    ctx.progress(0.96, "summarizing", force=True)
    result = study_result(body, cfgs, outs, int((time.perf_counter() - t0) * 1000))
    run = save(s, body.name, body, result, cfgs[0].random_seed)
    if ctx.cancelled(fresh=True):
        raise JobCancelled(CANCEL_TEXT)
    s.commit()
    return {"research_run_id": str(run.id), "backtest_ids": result["backtest_ids"], "knowledge_as_of": result["knowledge_as_of"]}
