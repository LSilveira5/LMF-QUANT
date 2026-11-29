"""Research experiments: the complete specification of a study and its execution.

``ResearchSpec`` is the whole methodological configuration of a piece of research:

* universe            (static list of symbols now; a dynamic universe type comes with block 2)
* ``config``          the backtest configuration: strategy and parameters, portfolio model and
                      its constraints, execution, costs, benchmark, risk-free, period, frequency,
                      currency, seed (see BacktestConfig)
* ``study``           what is run on it: a single backtest, a sensitivity grid, a walk-forward
                      (train/test windows) or a Monte Carlo of the backtest

``spec_hash`` is a deterministic hash of that content (name and notes excluded), so two
experiments with the same hash asked the same question. Whether they got the same answer also
depends on the data (the dataset snapshot) and on the engine version, all recorded on the
experiment.

``execute`` runs a spec against a data service (live recording or a snapshot) and returns
deterministic results: no ids, timestamps or durations, so results of two runs can be compared
value by value. Inputs fixed at run time that are not market data are returned in ``resolved``
(Monte Carlo seed when drawn, combinations tried before for the cumulative Deflated Sharpe) and
must be passed back when reproducing.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.annualization import stored_periods_per_year
from lmf_quant.data.attribute_pit import PIT_WARNING_CODES
from lmf_quant.research.factor_study import FactorStudy
from lmf_quant.research.fundamental_study import FundamentalStudy
from lmf_quant.research.sensitivity import CELL_METRICS, _pick
from lmf_quant.research.study_warnings import in_study


class StaticUniverse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["static"] = "static"
    symbols: list[str] = Field(..., min_length=1, max_length=1000)


class BacktestStudy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["backtest"] = "backtest"


class SensitivityStudy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["sensitivity"] = "sensitivity"
    grid: dict[str, list] = Field(..., description="1 or 2 strategy parameters -> values")
    metric: str = Field("sharpe", description=f"One of {CELL_METRICS}")


class WalkForwardStudy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["walk_forward"] = "walk_forward"
    grid: dict[str, list]
    metric: str = "sharpe"
    train_months: int = Field(36, ge=1, le=240)
    test_months: int = Field(12, ge=1, le=120)
    mode: Literal["rolling", "anchored"] = "rolling"


class MonteCarloStudy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["monte_carlo"] = "monte_carlo"
    method: Literal["bootstrap", "block_bootstrap", "trade_bootstrap", "trade_shuffle"] = "block_bootstrap"
    n_sims: int = Field(1000, ge=10, le=10_000)
    block_size: int = Field(20, ge=2, le=500)
    seed: int | None = Field(None, description="Drawn and recorded when omitted")
    dd_thresholds: list[float] = Field([0.2, 0.3, 0.5], max_length=6)


Study = Annotated[BacktestStudy | SensitivityStudy | WalkForwardStudy | MonteCarloStudy | FactorStudy
                  | FundamentalStudy, Field(discriminator="type")]


class ResearchSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    universe: StaticUniverse | None = Field(None, description="Defaults to the config's assets")
    config: BacktestConfig
    study: Study = Field(default_factory=BacktestStudy)

    @model_validator(mode="after")
    def _universe(self):
        symbols = [s.strip().upper() for s in (self.universe.symbols if self.universe else self.config.assets)]
        if self.universe is None:
            self.universe = StaticUniverse(symbols=symbols)
        if symbols != self.config.assets:
            raise ValueError("universe.symbols and config.assets differ; a static universe IS the asset list")
        self.universe.symbols = symbols
        return self

    @model_validator(mode="after")
    def _liquidity_needs_orders(self):
        """B4.2c: the participation cap acts on executed orders; a factor / fundamentals study has none (never ignored)."""
        if self.config.liquidity is not None and self.study.type in ("factor", "fundamentals"):
            raise ValueError(f"liquidity (participation cap) applies to executed orders: a {self.study.type} study has none - "
                             "remove it")
        if self.config.execution_delay is not None and self.study.type in ("factor", "fundamentals"):   # V12: idem
            raise ValueError(f"execution_delay applies to executed orders: a {self.study.type} study has none - remove it")
        return self

    def canonical(self) -> dict:
        d = self.model_dump(mode="json")
        # the config's own canonical form: fields added later are left out while unset (BacktestConfig.
        # UNSET_FIELDS_OUT_OF_HASH), so the hash of an experiment created before them does not change
        d["config"] = json.loads(self.config.canonical_json())
        d["config"].pop("name", None)          # a label, not methodology
        return d

    def spec_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.canonical(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# Presentation data stored WITH the results but OUTSIDE the compared record (decision 2026-10-15): derived from the
# compared values / the same draws, shown by the UI (Monte Carlo fan), never part of a reproduction verdict
# (``services.experiments.compared_results`` drops it before comparing).
DISPLAY_KEY = "display"


@dataclass
class ExperimentOutcome:
    results: dict
    resolved: dict
    backtest_id: str | None = None
    research_run_id: str | None = None
    dataset_hashes: list[str] = field(default_factory=list)


def _clean(v):
    """JSON-safe copy with NaN/inf -> None (results are compared value by value)."""
    import math

    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def _risk_headline(risk: dict | None) -> dict | None:
    if not risk:
        return None
    ante = risk.get("ex_ante") or {}
    return {"ex_ante_status": ante.get("status"), "ex_ante_volatility": ante.get("volatility"),
            "var_parametric": ante.get("var_parametric"), "var_historical": ante.get("var_historical"),
            "es_historical": ante.get("es_historical"), "confidence": ante.get("confidence")}


def _backtest_results(out) -> dict:
    rep = out.report
    res = {"strategy": _pick(rep["strategy"]["full"]),
           "benchmark": _pick(rep["benchmark"]["full"]) if rep.get("benchmark", {}).get("full") else None,
           "relative": {k: rep["relative"]["full"].get(k) for k in ("beta", "alpha", "correlation", "tracking_error",
                                                                    "information_ratio")}
           if rep.get("relative", {}).get("full") else None,
           "risk": _risk_headline(rep.get("risk", {}).get("full")),
           "dataset_hash": out.backtest.dataset_hash,
           "final_equity": float(out.engine.timeseries["equity"].iloc[-1])}
    if "out_of_sample" in rep["strategy"]:
        res["in_sample"] = _pick(rep["strategy"]["in_sample"])
        res["out_of_sample"] = _pick(rep["strategy"]["out_of_sample"])
    return res


def _with_pit_warnings(results: dict, warnings: list[dict], study: str, **where) -> dict:
    """B4 F0.3 / B4.0.2: the point-in-time warnings (``PIT_WARNING_CODES``) stay with the experiment itself, whatever the study,
    by code, with level, ``rows`` and ``context`` (a study's own warnings keep the context it gave them; those of a single run
    get ``study`` and ``where``). The numbers are the compared record; this is presentation: a reproduction states it again,
    under its own conditions."""
    for code in sorted(PIT_WARNING_CODES):
        found = [w if "context" in w else in_study([w], study, **where)[0] for w in warnings if w.get("code") == code]
        if found:
            results.setdefault(DISPLAY_KEY, {})[code] = found
    return results


def execute(session, spec: ResearchSpec, data, *, resolved: dict | None = None, workers: int = 1,
            progress: Callable[[float, str], None] | None = None, cancelled: Callable[[], bool] | None = None,
            commit: Callable[[], None] | None = None, name: str | None = None,
            availability_rule: str | None = None, reproduction: bool = False) -> ExperimentOutcome:
    """Run ``spec`` against ``data`` (RecordingMarketData or SnapshotMarketData). Backtests and
    studies are persisted as usual (their ids are returned, outside the compared results).
    ``availability_rule``: execution parameter (None: a snapshot's recorded rule, else the rule of new runs; a live
    reproduction passes the ORIGINAL's rule - decision D6). ``reproduction``: a reproduction of a stored experiment
    (grave data errors only warn - data-quality policy 2026-10-12)."""
    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.research.cache import CachedMarketData
    from lmf_quant.research.sensitivity import prior_trials, run_sensitivity
    from lmf_quant.research.store import save_study
    from lmf_quant.research.walk_forward import run_walk_forward

    resolved = dict(resolved or {})
    cfg = spec.config.model_copy(update={"name": name or spec.config.name})
    study = spec.study
    window = {"start": cfg.start_date.isoformat(), "end": cfg.end_date.isoformat()}     # context of a single run's PIT warnings

    if study.type in ("backtest", "monte_carlo"):
        runner = BacktestRunner(session, CachedMarketData(data), availability_rule=availability_rule,
                                reproduction=reproduction)
        out = runner.run(cfg, persist=True)
        results = {"backtest": _backtest_results(out)}
        outcome = ExperimentOutcome(results, resolved, backtest_id=str(out.backtest.id),
                                    dataset_hashes=[out.backtest.dataset_hash])
        if study.type == "monte_carlo":
            from lmf_quant.research.monte_carlo import run_monte_carlo

            seed = study.seed if study.seed is not None else resolved.get("mc_seed", secrets.randbelow(2**31))
            resolved["mc_seed"] = seed
            eq = out.engine.timeseries["equity"]
            trades = out.engine.trades
            pnl = [float(p) for p in trades.loc[~trades["is_open"].astype(bool), "pnl"]] if len(trades) else []
            mc = run_monte_carlo(eq.pct_change().iloc[1:].to_numpy(), pnl, cfg.initial_capital,
                                 stored_periods_per_year(out.backtest.config, out.backtest.data_snapshot),
                                 study.method, study.n_sims, study.block_size,
                                 seed, tuple(study.dd_thresholds))
            d = mc.to_dict()
            d.pop("duration_ms", None)
            fan = d.pop("fan", None)      # percentile bands of paths: derived from the same draws - kept APART
            results["monte_carlo"] = d
            if fan is not None:
                results[DISPLAY_KEY] = {"monte_carlo_fan": fan}
        outcome.results = _clean(_with_pit_warnings(results, out.warnings, study.type, **window))
        return outcome

    if study.type == "fundamentals":
        from lmf_quant.research.fundamental_study import run_fundamental_study

        res = run_fundamental_study(data, cfg.assets, study)
        return ExperimentOutcome(_clean({"fundamentals": res}), resolved)

    if study.type == "factor":
        from lmf_quant.research.factor_study import run_factor_study

        runner = BacktestRunner(session, CachedMarketData(data), availability_rule=availability_rule,
                                reproduction=reproduction)
        res = run_factor_study(runner, cfg, study)
        run = save_study(session, "factor", name, cfg.model_dump(mode="json"), study.model_dump(mode="json"), res,
                         None, res["duration_ms"])
        compared = {k: v for k, v in res.items() if k not in ("duration_ms", "dataset_hash")}
        return ExperimentOutcome(_clean(_with_pit_warnings({"factor": compared}, res["warnings"], "factor", **window)), resolved,
                                 research_run_id=str(run.id),
                                 dataset_hashes=[res["dataset_hash"]])

    if "prior_trials" not in resolved:
        resolved["prior_trials"] = prior_trials(session, cfg)
    if study.type == "sensitivity":
        res = run_sensitivity(session, cfg, study.grid, study.metric, data=data, workers=workers, progress=progress,
                              cancelled=cancelled, commit=commit, prior=resolved["prior_trials"],
                              availability_rule=availability_rule, reproduction=reproduction)
        run = save_study(session, "sensitivity", name, res.base_config, {"grid": res.values, "metric": res.metric},
                         res.to_dict(), cfg.random_seed, res.duration_ms, [(None, c) for c in res.cells])
        results = {"sensitivity": {
            "cells": [{"params": c["params"], "valid": c["valid"], "metrics": c["metrics"],
                       "in_sample": c["in_sample"], "out_of_sample": c["out_of_sample"], "error": c["error"],
                       "dataset_hash": c.get("dataset_hash")} for c in res.cells],
            "diagnostics": res.diagnostics}}
        hashes = sorted({c.get("dataset_hash") for c in res.cells if c.get("dataset_hash")})
    else:
        res = run_walk_forward(session, cfg, study.grid, study.metric, study.train_months, study.test_months,
                               study.mode, data=data, workers=workers, progress=progress, cancelled=cancelled,
                               commit=commit, prior=resolved["prior_trials"], availability_rule=availability_rule,
                               reproduction=reproduction)
        run = save_study(session, "walk_forward", name, res.base_config, res.settings, res.to_dict(),
                         cfg.random_seed, res.duration_ms, [(k, c) for k, cells in res.cells_by_fold for c in cells])
        results = {"walk_forward": {"folds": res.folds, "oos": res.oos, "oos_static": res.oos_static,
                                    "efficiency": res.efficiency, "equity": res.equity}}
        hashes = sorted({c.get("dataset_hash") for _, cells in res.cells_by_fold for c in cells
                         if c.get("dataset_hash")})
    return ExperimentOutcome(_clean(_with_pit_warnings(results, res.warnings, study.type, **window)), resolved,
                             research_run_id=str(run.id),
                             dataset_hashes=hashes)
