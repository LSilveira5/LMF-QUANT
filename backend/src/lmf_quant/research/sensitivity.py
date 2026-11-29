"""Parameter sensitivity analysis.

Runs the same backtest over a grid of strategy parameters (1 or 2 dimensions) to show how
*stable* the result is - the goal is to check robustness, not to pick the best parameter.

Diagnostics
-----------
* dispersion of the metric across the grid (min / median / max / std, share with Sharpe > 0)
* plateau ratio: mean of the best cell's grid neighbours divided by the best value. A best
  cell surrounded by much worse neighbours is an isolated peak - a classic overfitting sign.
* in-sample vs out-of-sample (when ``out_of_sample_start`` is set): Spearman rank correlation
  of the metric across cells, and where the best in-sample cell ranks out-of-sample.
* selection bias: the best of N combinations is an optimistic estimate by construction. It is
  quantified with the Deflated Sharpe Ratio of the best cell (N = cells of this study, and N =
  all combinations tried in stored studies of the same strategy and assets) and with the
  Probability of Backtest Overfitting (CSCV) over the cells' return matrix (research/overfitting.py).

Warning thresholds (documented in BACKTEST_METHODOLOGY):
  isolated peak      (plateau ratio < PLATEAU_MIN and best - neighbours mean > NEIGHBOUR_GAP),
                     or best - median Sharpe > PEAK_GAP. The absolute gap guards against
                     ratios of small, noisy Sharpe values.
  mostly negative    share of cells with Sharpe > 0 below 50%
  unstable ranking   IS/OOS rank correlation < RANK_CORR_MIN
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.late_entry import study_warning
from lmf_quant.backtest.runner import BacktestRunner, ContinuousAsset
from lmf_quant.core.errors import JobCancelled, LMFError, ValidationError
from lmf_quant.core.version import ENGINE_VERSION
from lmf_quant.data.data_tier import merge_data_tiers
from lmf_quant.data.service import MarketDataService
from lmf_quant.diagnostics.checks import msg
from lmf_quant.research.cache import CachedMarketData
from lmf_quant.research.overfitting import deflated_sharpe, pbo_cscv
from lmf_quant.research.rule_grid import cell_parameters, grid_hook
from lmf_quant.research.study_warnings import merge_study_warnings, tagged

DSR_MIN = 0.95
PBO_MAX = 0.5
from lmf_quant.strategies.registry import build_strategy, get_strategy_class

log = logging.getLogger(__name__)

MAX_CELLS = 400
PLATEAU_MIN = 0.5
PEAK_GAP = 0.5
NEIGHBOUR_GAP = 0.2
RANK_CORR_MIN = 0.3

CELL_METRICS = ["total_return", "cagr", "annualized_volatility", "sharpe", "sortino", "max_drawdown",
                "calmar", "number_of_trades", "annual_turnover", "time_in_market"]
HIGHER_IS_BETTER = {"total_return", "cagr", "sharpe", "sortino", "calmar", "max_drawdown"}


@dataclass
class SensitivityResult:
    base_config: dict
    params: list[str]
    values: dict[str, list]
    metric: str
    cells: list[dict]
    diagnostics: dict
    warnings: list[dict] = field(default_factory=list)
    dataset_hashes: list[str] = field(default_factory=list)
    duration_ms: int = 0
    data_tier: dict | None = None   # additive (policy 2026-10-09): merged tier of the valid cells

    def to_dict(self) -> dict:
        return {
            "base_config": self.base_config, "params": self.params, "values": self.values,
            "metric": self.metric, "cells": self.cells, "diagnostics": self.diagnostics,
            "warnings": self.warnings, "engine_version": ENGINE_VERSION,
            "dataset_hashes": sorted(set(self.dataset_hashes)), "duration_ms": self.duration_ms,
            "data_tier": self.data_tier,
        }


def _pick(metrics: dict) -> dict:
    return {k: metrics.get(k) for k in CELL_METRICS}


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def validate_grid(cfg: BacktestConfig, grid: dict[str, list]) -> None:
    if not 1 <= len(grid) <= 2:
        raise ValidationError("Sensitivity grid must have 1 or 2 parameters.")
    hook = grid_hook(cfg.strategy)
    if hook is not None:        # B4.1.3a (H6): RULE_BUILDER's free parameters, addressed as "$name" (research.rule_grid)
        # the size limit FIRST on this route: the hook validates the tree of every cell, so an oversized grid would
        # cost CPU proportional to its size before being refused (pre-deploy audit M1)
        if all(isinstance(v, (list, tuple)) for v in grid.values()):
            n = math.prod(len(v) for v in grid.values())
            if n > MAX_CELLS:
                raise ValidationError(f"Grid has {n} combinations; the limit is {MAX_CELLS}.")
        hook.validate(cfg.parameters, grid)
    else:
        props = get_strategy_class(cfg.strategy).Params.model_json_schema().get("properties", {})
        for name, vals in grid.items():
            if name not in props:
                raise ValidationError(f"'{name}' is not a parameter of {cfg.strategy}. Available: {sorted(props)}")
            if not vals:
                raise ValidationError(f"No values given for '{name}'.")
            if len(set(map(str, vals))) != len(vals):
                raise ValidationError(f"Duplicate values for '{name}'.")
    n = math.prod(len(v) for v in grid.values())
    if n > MAX_CELLS:
        raise ValidationError(f"Grid has {n} combinations; the limit is {MAX_CELLS}.")


def run_sensitivity(runner_session, cfg: BacktestConfig, grid: dict[str, list], metric: str = "sharpe",
                    data: MarketDataService | None = None, *, workers: int = 1,
                    progress: Callable[[float, str], None] | None = None,
                    cancelled: Callable[[], bool] | None = None,
                    commit: Callable[[], None] | None = None, prior: int | None = None,
                    availability_rule: str | None = None, reproduction: bool = False,
                    gate: bool = True) -> SensitivityResult:
    """``workers`` > 1 runs the cells in a process pool; it needs ``commit`` (the first cell runs
    in this session and is committed so that child processes only read). ``progress(fraction,
    message)`` is called after each cell; ``cancelled()`` is polled and raises JobCancelled.
    ``prior``: combinations tried before (for the cumulative Deflated Sharpe); read from the stored
    studies when None. A reproduction passes the original value so the result does not depend
    on studies saved afterwards. ``availability_rule``: execution parameter of every cell (the runner's
    ``resolve_availability_rule``; parallel children get the RESOLVED rule, and their availability tables are
    recorded by this process - the one that owns the recording - as a union). ``gate``: apply the study's
    data-quality gate before the cells (``BacktestRunner.data_quality_precheck``); False only for a caller that
    already gated this window's cells (walk-forward: per fold window). A cell that still raises
    ``DataQualityError`` is never an invalid cell: it propagates (``parallel.evaluate``)."""
    t0 = time.perf_counter()
    validate_grid(cfg, grid)
    if metric not in CELL_METRICS:
        raise ValidationError(f"metric must be one of {CELL_METRICS}")
    names = list(grid)
    cached = CachedMarketData(data or MarketDataService(runner_session))
    runner = BacktestRunner(runner_session, cached, availability_rule=availability_rule, reproduction=reproduction)
    runner.strategy_version_gate(cfg)    # a new study stops here, not as N invalid cells

    # load the widest range once (largest warm-up in the grid); each cell is then sliced to the
    # warm-up it would have on its own, so results equal standalone backtests
    combos = [dict(zip(names, vals, strict=True)) for vals in itertools.product(*grid.values())]
    max_warm = 0
    for c in combos:
        try:
            max_warm = max(max_warm, build_strategy(cfg.strategy, cell_parameters(cfg.strategy, cfg.parameters, c))
                           .warmup_bars())
        except LMFError:
            continue
    if cfg.portfolio and cfg.portfolio.needs_history:
        max_warm = max(max_warm, cfg.portfolio.lookback + 1)
    # historical resolution for the window (the same listings every cell resolves); continuous futures are
    # built per cell from their contracts, nothing to warm
    assets = [a for a in runner.resolve_assets(cfg, []) if not isinstance(a, ContinuousAsset)]
    from lmf_quant.backtest import execution_rules as xr

    rules = runner.resolve_execution_rules()
    cached.warm(assets, cfg.frequency, cfg.start_date - timedelta(days=runner._warmup_days(max_warm, cfg.frequency)),
                cfg.end_date, suspension_calendars=xr.suspension_calendars(rules),
                closure_calendars=xr.closure_calendars(rules), **xr.bar_load_rules(rules))

    from lmf_quant.research.parallel import evaluate, run_parallel

    cfgs: list[BacktestConfig | None] = []
    results: list[dict | None] = []
    for c in combos:
        try:
            cfgs.append(BacktestConfig.model_validate(
                cfg.model_copy(update={"parameters": cell_parameters(cfg.strategy, cfg.parameters, c),
                                       "name": None}).model_dump()))
        except (LMFError, ValueError) as exc:
            cfgs.append(None)
            results.append({"valid": False, "error": str(exc).splitlines()[0][:300], "config_hash": None})
            continue
        results.append(None)
    # data-quality gate of the STUDY, once, before any cell (policy 2026-10-12): the grid varies only strategy
    # parameters (validate_grid), so assets / candidates and [start, end] are the base config's; the warm-up (load
    # start) may vary - the precheck takes the union over the cells' load starts. A new study stops here with the
    # full DataQualityError (the job fails with its structure) instead of N invalid cells; override / reproduction /
    # replay: the cells run and the warning is kept. Skipped when the caller already gated these cells
    # (walk-forward: per fold window). Same windows / assets as the cells: no snapshot item of its own.
    gate_warnings: list[dict] = []
    if gate:
        runner.data_quality_precheck([c for c in cfgs if c is not None], gate_warnings)
    todo = [i for i, r in enumerate(results) if r is None]
    total = len(combos)
    done = [total - len(todo)]      # invalid configurations count as done

    def _tick(i: int, r: dict) -> None:
        results[i] = r
        done[0] += 1
        if progress:
            progress(done[0] / total, f"{done[0]}/{total} combinations")

    def _check() -> None:
        if cancelled and cancelled():
            raise JobCancelled("Cancelled by the user.")

    if workers > 1 and len(todo) > 1 and commit is not None:
        first = todo.pop(0)
        _tick(first, evaluate(runner, cfgs[first]))      # downloads/creates what the children will read
        commit()
        url = runner_session.get_bind().url.render_as_string(hide_password=False)
        run_parallel([cfgs[i].model_dump(mode="json") for i in todo], min(workers, len(todo)), url,
                     on_done=lambda k, r: _tick(todo[k], r), cancelled=cancelled,
                     snapshot_path=getattr(data, "snapshot_path", None),
                     availability_rule=runner.resolve_availability_rule(), reproduction=reproduction,
                     execution_rules=runner.resolve_execution_rules(),
                     knowledge_as_of=runner.knowledge_as_of_iso())
        record = getattr(cached, "record_availability", None)
        for i in todo:          # the children's tables: recorded here (a recording) / verified (a snapshot replay)
            table = (results[i] or {}).get("availability")
            if table is not None and callable(record):
                record(table)
        _check()
    else:
        for i in todo:
            _check()
            _tick(i, evaluate(runner, cfgs[i]))

    cells, hashes, returns = [], [], {}
    for c, r in zip(combos, results, strict=True):
        cell = {"params": c, "valid": bool(r and r["valid"]), "metrics": None, "in_sample": None,
                "out_of_sample": None, "error": None if r and r["valid"] else (r or {}).get("error"),
                "config_hash": (r or {}).get("config_hash"), "dataset_hash": (r or {}).get("dataset_hash")}
        if r and r["valid"]:
            cell.update(metrics=r["metrics"], in_sample=r["in_sample"], out_of_sample=r["out_of_sample"])
            returns[len(cells)] = r["returns"]
            hashes.append(r["dataset_hash"])
        cells.append(cell)

    diagnostics, warnings = diagnose(cells, names, grid, metric)
    # data-source warnings of the cells (licence, Yahoo caveats, venue / calendar limits...), deduplicated, first
    valid = [r for r in results if r and r.get("valid")]
    # B4.0.2: a point-in-time warning of a cell is ONE entry with its count and the cells it came from (cell order, never
    # completion order); the other data warnings are merged as before
    warnings = merge_study_warnings(
        [*tagged(gate_warnings), *[t for c, r in zip(combos, results, strict=True) if r and (r.get("valid") or r.get("data_warnings"))
                                   for t in tagged(r.get("data_warnings"), cell=c)]],
        "sensitivity", window={"start": cfg.start_date.isoformat(), "end": cfg.end_date.isoformat()}) + warnings
    # late entry (engine 0.8.0): assets a cell left out / that entered late - one warning per distinct situation
    seen_late: set[str] = set()
    for r in valid:
        w = study_warning(r.get("late_entry"), "Grid cells")
        if w is not None and w["message"] not in seen_late:
            seen_late.add(w["message"])
            warnings.append(w)
    prior = prior_trials(runner_session, cfg) if prior is None else prior
    of, of_warn = overfitting_report(cells, returns, prior)
    diagnostics["overfitting"] = of
    warnings.extend(of_warn)
    return SensitivityResult(
        base_config=cfg.model_dump(mode="json"), params=names,
        values={k: list(v) for k, v in grid.items()}, metric=metric, cells=cells,
        diagnostics=diagnostics, warnings=warnings, dataset_hashes=hashes,
        duration_ms=int((time.perf_counter() - t0) * 1000),
        data_tier=merge_data_tiers([r.get("data_tier") for r in valid]),
    )


def _neighbours(pos: tuple[int, ...], shape: tuple[int, ...]) -> list[tuple[int, ...]]:
    out = []
    for delta in itertools.product(*[(-1, 0, 1)] * len(shape)):
        if any(delta):
            q = tuple(p + d for p, d in zip(pos, delta, strict=True))
            if all(0 <= q[i] < shape[i] for i in range(len(shape))):
                out.append(q)
    return out


def diagnose(cells: list[dict], names: list[str], grid: dict[str, list], metric: str) -> tuple[dict, list[dict]]:
    shape = tuple(len(grid[n]) for n in names)
    arr = np.full(shape, np.nan)
    for idx, cell in zip(itertools.product(*[range(s) for s in shape]), cells, strict=True):
        v = (cell["metrics"] or {}).get(metric)
        if _finite(v):
            arr[idx] = v
    valid = arr[np.isfinite(arr)]
    warnings: list[dict] = []
    d: dict = {"cells": int(arr.size), "valid_cells": int(valid.size), "metric": metric}
    if valid.size == 0:
        warnings.append(msg("warning", "no_valid_cells", "No parameter combination produced a valid result."))
        return d, warnings

    higher = metric in HIGHER_IS_BETTER
    best_flat = int(np.nanargmax(arr) if higher else np.nanargmin(arr))
    best_pos = np.unravel_index(best_flat, shape)
    best = float(arr[best_pos])
    neigh = [arr[q] for q in _neighbours(tuple(int(p) for p in best_pos), shape) if np.isfinite(arr[q])]
    d.update({
        "min": float(valid.min()), "median": float(np.median(valid)), "max": float(valid.max()),
        "std": float(valid.std(ddof=1)) if valid.size > 1 else None,
        "best": best, "best_params": {n: grid[n][int(best_pos[i])] for i, n in enumerate(names)},
        "neighbours_mean": float(np.mean(neigh)) if neigh else None,
    })
    d["plateau_ratio"] = (d["neighbours_mean"] / best) if neigh and best > 0 and higher else None

    sharpes = np.array([c["metrics"]["sharpe"] for c in cells if c["metrics"] and _finite(c["metrics"].get("sharpe"))])
    d["share_positive_sharpe"] = float((sharpes > 0).mean()) if sharpes.size else None

    if metric == "sharpe" and valid.size >= 3:
        gap = best - float(np.median(valid))
        isolated = (d["plateau_ratio"] is not None and d["plateau_ratio"] < PLATEAU_MIN
                    and best - d["neighbours_mean"] > NEIGHBOUR_GAP)
        if isolated or gap > PEAK_GAP:
            warnings.append(msg("warning", "isolated_peak",
                                f"Potential overfitting: the best combination (Sharpe {best:.2f}) stands out from "
                                f"the median ({np.median(valid):.2f}) and/or its neighbours "
                                f"({d['neighbours_mean'] if d['neighbours_mean'] is not None else float('nan'):.2f}). "
                                "Performance varies significantly across parameter combinations."))
    if d["share_positive_sharpe"] is not None and d["share_positive_sharpe"] < 0.5:
        warnings.append(msg("warning", "mostly_negative",
                            f"Only {d['share_positive_sharpe']:.0%} of combinations have a positive Sharpe ratio."))

    ins = [(c["in_sample"] or {}).get(metric) for c in cells]
    oos = [(c["out_of_sample"] or {}).get(metric) for c in cells]
    pairs = [(a, b) for a, b in zip(ins, oos, strict=True) if _finite(a) and _finite(b)]
    if len(pairs) >= 3:
        s_is, s_oos = pd.Series([p[0] for p in pairs]), pd.Series([p[1] for p in pairs])
        rho = s_is.rank().corr(s_oos.rank())
        best_is = int(s_is.idxmax() if higher else s_is.idxmin())
        oos_rank = int(s_oos.rank(ascending=not higher).iloc[best_is])
        d["is_oos_rank_correlation"] = float(rho) if math.isfinite(rho) else None
        d["best_in_sample_oos_rank"] = oos_rank
        d["ranked_cells"] = len(pairs)
        if d["is_oos_rank_correlation"] is not None and d["is_oos_rank_correlation"] < RANK_CORR_MIN:
            warnings.append(msg("warning", "unstable_ranking",
                                f"In-sample ranking does not carry over out-of-sample (Spearman {rho:.2f}); the best "
                                f"in-sample combination ranks {oos_rank} of {len(pairs)} out-of-sample."))

    warnings.append(msg("info", "selection_bias",
                        f"Choosing the best of {valid.size} combinations overstates expected performance "
                        "(selection bias). Confirm with out-of-sample or walk-forward testing."))
    return d, warnings


def prior_trials(session, cfg: BacktestConfig) -> int:
    """Parameter combinations already tried in stored studies of the same strategy, assets and frequency."""
    from sqlalchemy import select

    from lmf_quant.database.models import ResearchRun

    n = 0
    key = (cfg.strategy, tuple(sorted(cfg.assets)), cfg.frequency.value)
    for r in session.scalars(select(ResearchRun).where(ResearchRun.kind.in_(["sensitivity", "walk_forward"]))):
        b = r.base_config or {}
        if (b.get("strategy"), tuple(sorted(b.get("assets") or [])), b.get("frequency")) != key:
            continue
        grid = (r.study_params or {}).get("grid") or {}
        cells = math.prod(len(v) for v in grid.values()) if grid else 0
        folds = ((r.result or {}).get("efficiency") or {}).get("folds") or 1 if r.kind == "walk_forward" else 1
        n += cells * folds
    return n


def overfitting_report(cells: list[dict], returns: dict[int, pd.Series], prior: int) -> tuple[dict, list[dict]]:
    warnings: list[dict] = []
    if len(returns) < 2:
        return {"status": "needs at least 2 valid cells"}, warnings
    R = pd.DataFrame(returns).dropna()
    sr = R.mean() / R.std(ddof=1)
    if not np.isfinite(sr.to_numpy(dtype="float64")).any():     # it stopped the whole study here (idxmax on all NaN)
        return {"status": "not computable",
                "reason": "no cell has a Sharpe ratio: the excess returns of every valid cell have no variance (for example a universe "
                          "that stayed in cash on every date), so cells cannot be compared"}, warnings
    best = int(sr.idxmax())
    var = float(sr.var(ddof=1))
    n_study = len(returns)
    study = deflated_sharpe(R[best].to_numpy(), n_study, var)
    cumulative = deflated_sharpe(R[best].to_numpy(), n_study + prior, var) if prior else study
    pbo = pbo_cscv(R.to_numpy())
    out = {"best_cell_params": cells[best]["params"], "trials_in_study": n_study, "trials_before": prior,
           "dsr": study.get("dsr"), "dsr_cumulative": cumulative.get("dsr"),
           "sharpe_best_per_period": study.get("sharpe_per_period"),
           "expected_max_sharpe_per_period": study.get("expected_max_sharpe_per_period"),
           "expected_max_sharpe_per_period_cumulative": cumulative.get("expected_max_sharpe_per_period"),
           "sharpe_variance_across_cells": var, "pbo": pbo.get("pbo"), "pbo_detail": pbo}
    if out["dsr_cumulative"] is not None and out["dsr_cumulative"] < DSR_MIN:
        warnings.append(msg("warning", "deflated_sharpe",
                            f"Deflated Sharpe of the best cell is {out['dsr_cumulative']:.2f} after "
                            f"{n_study + prior} combinations tried for this strategy and assets: its Sharpe is not "
                            f"significant at 5% once the number of trials is accounted for."))
    if out["pbo"] is not None and out["pbo"] >= PBO_MAX:
        warnings.append(msg("warning", "pbo",
                            f"Probability of backtest overfitting (CSCV) is {out['pbo']:.0%}: picking the best "
                            "in-sample combination is no better than chance out-of-sample."))
    return out, warnings
