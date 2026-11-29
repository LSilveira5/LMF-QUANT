"""Walk-forward analysis.

For each fold: optimize the strategy parameters over a grid on the TRAIN window (by the chosen
metric), then run the chosen parameters on the following TEST window, which the optimization
never saw. Test windows are consecutive and non-overlapping; chaining their equity curves
gives an entirely out-of-sample track record.

* ``rolling``: the train window has a fixed length and moves forward with each fold.
* ``anchored``: the train window always starts at the backtest start (expanding).

Each test window starts from cash and pays its entry costs, as a re-optimized strategy would.
Warm-up history before a test window is allowed (it is the past).

Reported
--------
* per fold: train/test dates, chosen parameters, in-sample value of the metric, test metrics
* stitched out-of-sample metrics (full metric set on the chained test equity)
* the same stitched out-of-sample run with the BASE parameters (no re-optimization), so the
  benefit of optimizing can be judged
* walk-forward efficiency (WFE) = stitched OOS Sharpe / mean in-sample Sharpe of the chosen
  parameters. Values near 1 mean in-sample results carried over; near 0 or negative mean they
  did not (overfitting).
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

import pandas as pd
from dateutil.relativedelta import relativedelta

from lmf_quant.analytics.performance import performance_metrics
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.late_entry import study_warning
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.annualization import stored_periods_per_year
from lmf_quant.core.errors import JobCancelled, LMFError, ValidationError
from lmf_quant.core.version import ENGINE_VERSION
from lmf_quant.data.data_tier import merge_data_tiers
from lmf_quant.data.service import MarketDataService
from lmf_quant.diagnostics.checks import msg
from lmf_quant.research.cache import CachedMarketData
from lmf_quant.research.rule_grid import cell_parameters
from lmf_quant.research.sensitivity import CELL_METRICS, HIGHER_IS_BETTER, _pick, run_sensitivity, validate_grid
from lmf_quant.research.study_warnings import merge_study_warnings, pit_warnings, tagged

log = logging.getLogger(__name__)

MAX_RUNS = 600
WFE_MIN = 0.5
MIN_FOLDS = 3

Mode = Literal["rolling", "anchored"]


@dataclass
class Fold:
    train_start: date
    train_end: date
    test_start: date
    test_end: date


def make_folds(start: date, end: date, train_months: int, test_months: int, mode: Mode) -> list[Fold]:
    if train_months < 1 or test_months < 1:
        raise ValidationError("train_months and test_months must be >= 1")
    folds = []
    test_start = start + relativedelta(months=train_months)
    while test_start <= end - timedelta(days=7):  # a test window needs at least a week
        test_end = min(test_start + relativedelta(months=test_months) - timedelta(days=1), end)
        train_start = start if mode == "anchored" else test_start - relativedelta(months=train_months)
        folds.append(Fold(train_start, test_start - timedelta(days=1), test_start, test_end))
        test_start = test_end + timedelta(days=1)
    if not folds:
        raise ValidationError("The period is too short for one train + test window.")
    return folds


@dataclass
class WalkForwardResult:
    base_config: dict
    settings: dict
    folds: list[dict]
    oos: dict
    oos_static: dict | None
    efficiency: dict
    equity: dict
    warnings: list[dict] = field(default_factory=list)
    duration_ms: int = 0
    cells_by_fold: list = field(default_factory=list, repr=False)   # persisted as research_cells
    data_tier: dict | None = None   # additive (policy 2026-10-09): merged tier of the out-of-sample runs

    def to_dict(self) -> dict:
        return {"base_config": self.base_config, "settings": self.settings, "folds": self.folds,
                "oos": self.oos, "oos_static": self.oos_static, "efficiency": self.efficiency,
                "equity": self.equity, "warnings": self.warnings, "engine_version": ENGINE_VERSION,
                "duration_ms": self.duration_ms, "data_tier": self.data_tier}


def _stitch(pieces: list[pd.Series], capital: float) -> pd.Series:
    """Chain fold equity curves (each starting from ``capital``) into one track record."""
    level, out = 1.0, []
    for eq in pieces:
        rel = eq / capital
        out.append(rel * level)
        level = float(out[-1].iloc[-1])
    return pd.concat(out) * capital


def run_walk_forward(session, cfg: BacktestConfig, grid: dict[str, list], metric: str = "sharpe",
                     train_months: int = 36, test_months: int = 12, mode: Mode = "rolling",
                     data: MarketDataService | None = None, *, workers: int = 1,
                     progress: Callable[[float, str], None] | None = None,
                     cancelled: Callable[[], bool] | None = None,
                     commit: Callable[[], None] | None = None, prior: int | None = None,
                     availability_rule: str | None = None, reproduction: bool = False) -> WalkForwardResult:
    t0 = time.perf_counter()
    validate_grid(cfg, grid)
    if metric not in CELL_METRICS:
        raise ValidationError(f"metric must be one of {CELL_METRICS}")
    folds = make_folds(cfg.start_date, cfg.end_date, train_months, test_months, mode)
    n_cells = math.prod(len(v) for v in grid.values())
    runs = len(folds) * (n_cells + 2)
    if runs > MAX_RUNS:
        raise ValidationError(f"Walk-forward needs {runs} backtests ({len(folds)} folds x {n_cells} "
                              f"combinations + tests); the limit is {MAX_RUNS}.")
    cached = CachedMarketData(data or MarketDataService(session))
    runner = BacktestRunner(session, cached, availability_rule=availability_rule, reproduction=reproduction)
    runner.strategy_version_gate(cfg)    # a new study stops here, before fold 1
    rules = runner.resolve_execution_rules()
    higher = metric in HIGHER_IS_BETTER
    warnings: list[dict] = []
    from lmf_quant.research.sensitivity import prior_trials

    prior = prior_trials(session, cfg) if prior is None else prior
    # B3.2.1 / H1: a FIXED asset list is one set of instruments for the whole study. Resolve it ONCE over
    # [start_date, end_date] (AmbiguousSymbolError when the window crosses a change of carrier, DATA NOT AVAILABLE
    # when nobody carried it): a stitched out-of-sample track can never jump from one listing to another. Every
    # fold window is inside that window, so a fold resolves to the same listing or fails (a gap) - checked below.
    # A UNIVERSE keeps the per-fold resolution: its candidates are point-in-time by design.
    pinned = None
    if cfg.universe is None:
        pinned = {a.symbol: a.id for a in runner.resolve_assets(cfg, []) if getattr(a, "id", None) is not None}
    # data-quality gate of the STUDY, once, before fold 1 (policy 2026-10-12): a new study stops with the FULL list,
    # not at the first fold that crosses an error; override / reproduction / replay: one warning here. It is applied
    # PER FOLD WINDOW, exactly the configurations the folds run - train window x every grid combination (the fold's
    # sensitivity cells), test window x every grid combination (the chosen one is among them) + the base parameters
    # (static run) - each with its own warm-up. Never over the whole [start_date, end_date]: a symbol resolves PER
    # WINDOW (point in time; it may name different listings, or none, in different folds), and a resolution of the
    # whole period would be an instrument no fold uses - and an extra item in the study's snapshot. The precheck
    # reads through the folds' own data path (same resolution windows, same listings' bar keys), so whatever it
    # records is what the folds record. The folds' sensitivities skip their own gate; a fold run that still raises
    # propagates.
    names = list(grid)
    param_sets = [cell_parameters(cfg.strategy, cfg.parameters, dict(zip(names, vals, strict=True)))
                  for vals in itertools.product(*grid.values())]
    base_dump = cfg.model_dump()
    gate_cfgs = []
    for f in folds:
        for start, end, sets in ((f.train_start, f.train_end, param_sets),
                                 (f.test_start, f.test_end, [*param_sets, dict(cfg.parameters)])):
            for params in sets:
                try:
                    gate_cfgs.append(BacktestConfig.model_validate({
                        **base_dump, "name": None, "start_date": start, "end_date": end, "out_of_sample_start": None,
                        "parameters": params}))
                except (LMFError, ValueError):
                    continue
    runner.data_quality_precheck(gate_cfgs, warnings)

    def check_listings(out, k: int) -> None:
        if pinned is None:
            return
        used = {x["symbol"]: x["listing"]["listing_id"] for x in out.backtest.data_snapshot["assets"]
                if x["symbol"] in pinned}
        moved = {sym: (pinned[sym], lid) for sym, lid in used.items() if lid != pinned[sym]}
        if moved:
            raise ValidationError(f"Walk-forward fold {k} resolved {moved} (study listing -> fold listing): a fixed "
                                  "asset list must hold the same listings in every fold.")

    fold_rows, oos_pieces, static_pieces, rf_pieces, cells_by_fold, tiers = [], [], [], [], [], []
    pit_items: list = []
    n_gate = len(warnings)
    for k, f in enumerate(folds, 1):
        train_cfg = BacktestConfig.model_validate({**cfg.model_dump(), "name": None, "start_date": f.train_start,
                                                   "end_date": f.train_end, "out_of_sample_start": None})
        if cancelled and cancelled():
            raise JobCancelled("Cancelled by the user.")
        fold_progress = (lambda f, m, k=k: progress((k - 1 + 0.9 * f) / len(folds), f"fold {k}/{len(folds)}: {m}"))             if progress else None
        sens = run_sensitivity(session, train_cfg, grid, metric, data=cached, workers=workers,
                               progress=fold_progress, cancelled=cancelled, commit=commit, prior=prior,
                               availability_rule=availability_rule, reproduction=reproduction, gate=False)
        cells_by_fold.append((k, sens.cells))
        # late entry (engine 0.8.0): a fold without an asset's data leaves it out instead of failing - stated
        warnings.extend({**w, "message": f"Fold {k} (train): {w['message']}"} for w in sens.warnings
                        if w.get("code") == "late_entry_in_study")
        # B4.0.2: point-in-time warnings are never silent: kept whole (code, level, message, rows) with fold, phase, window, cell
        train_pit = pit_warnings(sens.warnings)
        pit_items += tagged(train_pit, fold=k, phase="train", start=f.train_start.isoformat(), end=f.train_end.isoformat())
        valid =[c for c in sens.cells if c["valid"] and isinstance((c["metrics"] or {}).get(metric), (int, float))]
        row = {"fold": k, "train_start": f.train_start.isoformat(), "train_end": f.train_end.isoformat(),
               "test_start": f.test_start.isoformat(), "test_end": f.test_end.isoformat(),
               "chosen_params": None, "in_sample": None, "out_of_sample": None, "static": None, "error": None}
        if not valid:
            row["error"] = "no valid parameter combination in the train window"
            skipped = msg("warning", "fold_skipped", f"Fold {k}: {row['error']}; skipped.")
            if xr.attribute_pit(rules):     # the skip names its cause and what the train window carried; v0..v9 as they were
                errors = sorted({c["error"] for c in sens.cells if c.get("error")})[:5]
                empty = [w["message"] for w in sens.warnings if w.get("code") == "universe_empty"]
                row["cause"] = (errors[0] if errors else empty[0] if empty else
                                f"every combination ran without a {metric}: its excess returns have no variance")
                skipped = msg("warning", "fold_skipped", f"Fold {k}: {row['error']}; skipped. Cause: {row['cause']}")
                skipped["context"] = {"fold": k, "phase": "train", "start": f.train_start.isoformat(),
                                      "end": f.train_end.isoformat(), "pit_codes": sorted({w["code"] for w in train_pit}),
                                      "cell_errors": errors}
            warnings.append(skipped)
            fold_rows.append(row)
            continue
        best = (max if higher else min)(valid, key=lambda c: c["metrics"][metric])
        chosen = cell_parameters(cfg.strategy, cfg.parameters, best["params"])
        row["chosen_params"] = best["params"]
        row["in_sample"] = best["metrics"]

        test_base = {**cfg.model_dump(), "name": None, "start_date": f.test_start, "end_date": f.test_end,
                     "out_of_sample_start": None}
        out = runner.run(BacktestConfig.model_validate({**test_base, "parameters": chosen}), persist=False)
        check_listings(out, k)
        pit_items += tagged(pit_warnings(out.warnings), fold=k, phase="test", start=f.test_start.isoformat(),
                            end=f.test_end.isoformat(), params=best["params"])
        w_late = study_warning(out.backtest.data_snapshot.get("late_entry"), f"Fold {k} (test)")
        if w_late is not None:
            warnings.append(w_late)
        row["out_of_sample"] = _pick(out.report["strategy"]["full"])
        oos_pieces.append(out.engine.timeseries["equity"])
        ppy = stored_periods_per_year(out.backtest.config, out.backtest.data_snapshot)   # listings' calendars
        rf_pieces.append(out.risk_free)
        static = runner.run(BacktestConfig.model_validate(test_base), persist=False)
        check_listings(static, k)
        pit_items += tagged(pit_warnings(static.warnings), fold=k, phase="static", start=f.test_start.isoformat(),
                            end=f.test_end.isoformat())
        tiers +=[out.backtest.data_snapshot.get("data_tier"), static.backtest.data_snapshot.get("data_tier")]
        row["static"] = _pick(static.report["strategy"]["full"])
        static_pieces.append(static.engine.timeseries["equity"])
        fold_rows.append(row)

    # the same condition in several windows is ONE entry: its count and every (fold, phase, window) it came from
    warnings[n_gate:n_gate] = merge_study_warnings(pit_items, "walk_forward")
    if not oos_pieces:
        if not xr.attribute_pit(rules):
            raise ValidationError("No fold produced an out-of-sample result.")
        causes = [r["cause"] for r in fold_rows if r.get("cause")]
        reason = f"no fold produced an out-of-sample result: {causes[0] if causes else 'no fold had a valid combination'}"
        warnings.append(msg("warning", "no_out_of_sample", f"Walk-forward: {reason}."))
        not_computable = {"status": "not computable", "reason": reason}
        return WalkForwardResult(
            base_config=cfg.model_dump(mode="json"),
            settings={"grid": {k: list(v) for k, v in grid.items()}, "metric": metric, "train_months": train_months,
                      "test_months": test_months, "mode": mode},
            folds=fold_rows, oos=not_computable, oos_static=not_computable,
            efficiency={"trials": len(folds) * n_cells, "trials_before": prior, "mean_in_sample_sharpe": None, "oos_sharpe": None,
                        "walk_forward_efficiency": None, "folds": len(folds), "folds_with_result": 0, "parameter_changes": 0,
                        "distinct_parameter_sets": 0},
            equity={"dates": [], "walk_forward": [], "static": [], "fold_starts": []},
            warnings=warnings, duration_ms=int((time.perf_counter() - t0) * 1000), cells_by_fold=cells_by_fold,
            data_tier=merge_data_tiers(tiers))
    rf = pd.concat(rf_pieces)
    rf = rf[~rf.index.duplicated()]
    oos_eq = _stitch(oos_pieces, cfg.initial_capital)
    static_eq = _stitch(static_pieces, cfg.initial_capital)
    oos = performance_metrics(oos_eq, ppy, rf)
    oos_static = performance_metrics(static_eq, ppy, rf)

    is_sharpes = [r["in_sample"]["sharpe"] for r in fold_rows
                  if r["in_sample"] and isinstance(r["in_sample"].get("sharpe"), (int, float))]
    mean_is = sum(is_sharpes) / len(is_sharpes) if is_sharpes else None
    wfe = (oos.get("sharpe") / mean_is) if (mean_is and mean_is > 0 and oos.get("sharpe") is not None) else None
    chosen_sets = [tuple(sorted(r["chosen_params"].items())) for r in fold_rows if r["chosen_params"]]
    changes = sum(1 for a, b in zip(chosen_sets, chosen_sets[1:], strict=False) if a != b)
    efficiency = {"trials": len(folds) * n_cells, "trials_before": prior, "mean_in_sample_sharpe": mean_is, "oos_sharpe": oos.get("sharpe"),
                  "walk_forward_efficiency": wfe, "folds": len(folds), "folds_with_result": len(oos_pieces),
                  "parameter_changes": changes, "distinct_parameter_sets": len(set(chosen_sets))}

    if len(folds) < MIN_FOLDS:
        warnings.append(msg("warning", "few_folds", f"Only {len(folds)} fold(s): too few to judge stability."))
    if wfe is not None and wfe < WFE_MIN:
        warnings.append(msg("warning", "low_wfe",
                            f"Walk-forward efficiency {wfe:.2f}: out-of-sample Sharpe is less than half of the "
                            "in-sample Sharpe of the chosen parameters. Overfitting is likely."))
    if mean_is is not None and mean_is <= 0:
        warnings.append(msg("warning", "negative_in_sample",
                            "The best in-sample parameters have a non-positive average Sharpe."))
    if len(chosen_sets) > 2 and changes / (len(chosen_sets) - 1) > 0.5:
        warnings.append(msg("warning", "unstable_parameters",
                            f"The chosen parameters changed in {changes} of {len(chosen_sets) - 1} fold transitions."))
    warnings.append(msg("info", "fold_restart",
                        "Each test window starts from cash and pays entry costs; results are chained."))

    dates = [d.date().isoformat() for d in oos_eq.index]
    return WalkForwardResult(
        base_config=cfg.model_dump(mode="json"),
        settings={"grid": {k: list(v) for k, v in grid.items()}, "metric": metric, "train_months": train_months,
                  "test_months": test_months, "mode": mode},
        folds=fold_rows, oos=oos, oos_static=oos_static, efficiency=efficiency,
        equity={"dates": dates, "walk_forward": [float(v) for v in oos_eq.to_numpy()],
                "static": [float(v) for v in static_eq.reindex(oos_eq.index).ffill().to_numpy()],
                "fold_starts": [r["test_start"] for r in fold_rows if r["out_of_sample"]]},
        warnings=warnings, duration_ms=int((time.perf_counter() - t0) * 1000), cells_by_fold=cells_by_fold,
        data_tier=merge_data_tiers(tiers),
    )
