"""Study "atraso de execução" (V12, B4.3 R2 second part) - the pattern of ``research.cost_sensitivity``, along ONE axis.

The SAME configuration runs with 2 to 6 execution delays (``BacktestConfig.execution_delay``, rules_v12 ``decision_bar_v1``: an order
decided at the close of t executes at bar t + k). The common configuration is submitted ONCE without ``execution_delay`` / ``name``;
each cell's ``BacktestConfig`` is that dict plus its delay (1 = unset, the T+1 default) and ``name`` None: a cell is BY CONSTRUCTION
the standalone backtest of that configuration (``POST /backtests`` of the same body at the study's knowledge instant).

Design (no migration, no ``ResearchSpec`` / ``Study`` change, no existing study or job kind modified): a job kind of its own,
``delay_sensitivity``, stored as a ``research_runs`` row of that kind with one ``research_cells`` row per cell
(``params`` = ``{"execution_delay": k}``); the passes of ``cost_sensitivity`` (download pass, ONE knowledge instant, persisted cells,
ONE commit - a failure or a cancel leaves nothing, a failure names the cell); the break-even delay is ONLY an interpolation between two
computed cells (``analytics.robustness.break_even_axis``), labelled "interpolado". The R5 trial count (``services.robustness``)
excludes these cells, like the cost cells: they vary the execution only, not the strategy being selected."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Literal

from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import text
from sqlalchemy.orm import Session

from lmf_quant.backtest.config import MAX_EXECUTION_DELAY, BacktestConfig
from lmf_quant.core.errors import JobCancelled, LMFError, ValidationError
from lmf_quant.jobs.backtest_job import CANCEL_TEXT, PIN_KEY, _pinned
from lmf_quant.research.cost_sensitivity import CELL_METRICS
from lmf_quant.research.strategy_comparison import CellRuns, _located, _service, study_instant

KIND = "delay_sensitivity"
CELL_KEYS = ("execution_delay", "name")
MIN_VALUES, MAX_VALUES = 2, 6
BREAK_EVEN_DEFINITION = ("Atraso de equilíbrio: o primeiro par de atrasos VIZINHOS calculados em que a métrica passa de positiva para "
                         "zero ou negativa, interpolado linearmente entre eles (em barras). É uma interpolação, não um backtest.")


class DelaySensitivityRequest(BaseModel):
    """``config``: every ``BacktestConfig`` field EXCEPT ``execution_delay`` and ``name``. Structure only."""

    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(None, max_length=200)
    config: dict[str, Any]
    delays: list[int] = Field(..., min_length=MIN_VALUES, max_length=MAX_VALUES)
    metric: Literal["excess_return", "cagr", "total_return", "sharpe"] = "excess_return"

    @field_validator("delays", mode="before")
    @classmethod
    def _whole(cls, v):
        if isinstance(v, list) and any(isinstance(x, bool) or not isinstance(x, int) for x in v):
            raise ValueError("every delay is a whole number of bars (1 = next bar)")
        return v

    @field_validator("delays")
    @classmethod
    def _values(cls, v: list[int]) -> list[int]:
        if any(not (1 <= x <= MAX_EXECUTION_DELAY) for x in v):
            raise ValueError(f"every delay must be in [1, {MAX_EXECUTION_DELAY}] bars")
        if len(set(v)) != len(v):
            raise ValueError("delays must be distinct")
        return sorted(int(x) for x in v)

    def cell_configs(self) -> list[BacktestConfig]:
        return [BacktestConfig.model_validate({**self.config, "execution_delay": None if d == 1 else d, "name": None})
                for d in self.delays]


def request_of(params: dict) -> DelaySensitivityRequest:
    return DelaySensitivityRequest.model_validate({k: v for k, v in params.items() if k != PIN_KEY})


def validate_request(params: dict) -> DelaySensitivityRequest:
    from lmf_quant.strategies.registry import build_strategy

    try:
        body = request_of(params)
    except PydanticValidationError as exc:
        raise RequestValidationError(_located(exc, ("body",))) from None
    per_cell = sorted(set(body.config) & set(CELL_KEYS))
    if per_cell:
        raise RequestValidationError([{"type": "value_error", "loc": ("body", "config", k), "input": body.config[k],
                                       "msg": f"'{k}' is set by the study ('delays'; cells have no name), not in the common "
                                              "config"} for k in per_cell])
    try:
        cfg = BacktestConfig.model_validate({**body.config, "execution_delay": None, "name": None})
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


def _delay(cfg: BacktestConfig) -> int:
    return cfg.execution_delay or 1


def _named(exc: Exception, k: int, cfg: BacktestConfig) -> Exception:
    if isinstance(exc, LMFError) and not isinstance(exc, JobCancelled) and not getattr(exc, "study_candidate", None):
        exc.study_candidate = {"index": k, "delay": _delay(cfg)}
        if exc.args:
            exc.args = (f"cells[{k}] (atraso {_delay(cfg)}): {exc.args[0]}", *exc.args[1:])
    return exc


def download_pass(s: Session, cfgs: list[BacktestConfig], pin, ctx) -> set[int]:
    from lmf_quant.backtest.runner import BacktestRunner

    ids: set[int] = set()
    n = len(cfgs)
    for k, cfg in enumerate(cfgs):
        if ctx.cancelled():
            raise JobCancelled(CANCEL_TEXT)
        ctx.progress(0.02 + 0.4 * k / n, f"downloading data {k + 1} of {n}: atraso {_delay(cfg)}", force=True)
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
        ctx.progress(0.45 + 0.5 * k / n, f"backtest {k + 1} of {n}: atraso {_delay(cfg)}", force=True)
        try:
            outs.append(BacktestRunner(s, data=_service(s, ctx), knowledge_as_of=instant).run(cfg))
        except LMFError as exc:
            raise _named(exc, k, cfg)
    return CellRuns(outs, instant.isoformat())


def study_result(body: DelaySensitivityRequest, cfgs: list[BacktestConfig], outs: list, duration_ms: int) -> dict:
    from lmf_quant.analytics.robustness import break_even_axis
    from lmf_quant.core.version import ENGINE_VERSION
    from lmf_quant.data.data_tier import merge_data_tiers

    cells = []
    for i, (cfg, out) in enumerate(zip(cfgs, outs, strict=True)):
        bt, full = out.backtest, out.report["strategy"]["full"]
        cells.append({"index": i, "delay": _delay(cfg), "strategy": cfg.strategy, "backtest_id": str(bt.id),
                      "config_hash": bt.config_hash, "dataset_hash": bt.dataset_hash,
                      "metrics": {k: full.get(k) for k in CELL_METRICS}})
    values = [c["metrics"].get(body.metric) for c in cells]
    r = break_even_axis([float(d) for d in body.delays], values)
    return {"backtest_ids": [c["backtest_id"] for c in cells], "delays": body.delays, "metric": body.metric,
            "common_config": common_config(cfgs[0]), "cells": cells, "values": values,
            "break_even": {"metric": body.metric, "label": "interpolado", "definition": BREAK_EVEN_DEFINITION,
                           "status": r["status"], "delay": r["value"], "between": r["between"]},
            "knowledge_as_of": getattr(outs, "knowledge_as_of", None),
            "data_tier": merge_data_tiers([out.backtest.data_snapshot.get("data_tier") for out in outs]),
            "engine_version": ENGINE_VERSION, "duration_ms": duration_ms,
            "note": "Valores lado a lado; nenhum ranking ou nota é calculado."}


def save(s: Session, name: str | None, body: DelaySensitivityRequest, result: dict, seed: int | None):
    from lmf_quant.core.version import APP_VERSION, ENGINE_VERSION
    from lmf_quant.database.models import ResearchCell, ResearchRun

    run = ResearchRun(kind=KIND, name=name, base_config=result["common_config"],
                      study_params={"delays": body.delays, "metric": body.metric},
                      result=result, engine_version=ENGINE_VERSION, app_version=APP_VERSION, random_seed=seed,
                      duration_ms=result["duration_ms"])
    s.add(run)
    s.flush()
    s.add_all([ResearchCell(research_run_id=run.id, fold=None, strategy=c["strategy"],
                            params={"execution_delay": c["delay"]},
                            config_hash=c["config_hash"], dataset_hash=c["dataset_hash"], valid=True, error=None,
                            metrics=c["metrics"], in_sample=None, out_of_sample=None, engine_version=ENGINE_VERSION)
               for c in result["cells"]])
    s.flush()
    return run


def run_delay_sensitivity(s: Session, params: dict, ctx) -> dict:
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
