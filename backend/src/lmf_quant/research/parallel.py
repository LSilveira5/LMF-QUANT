"""Run independent backtests (grid cells) in a pool of worker PROCESSES.

Each process opens its own database session and market-data cache, runs the configurations it
receives with ``persist=False`` and returns plain results. Processes only READ: before the pool
starts, the caller runs one configuration in the parent and commits, so that the data (bars,
series, FX), the strategy record and the asset source rows already exist; a child never
downloads or inserts (concurrent inserts of the same keys would block each other).

Results are identical to a serial run (tested): every cell is an independent, deterministic
backtest over the same stored data.
"""

from __future__ import annotations

import json
import multiprocessing
import os
from collections.abc import Callable
from contextlib import contextmanager
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait

import pandas as pd

_CTX: dict = {}


def cpu_count() -> int:
    """CPUs this process may use (affinity-aware where the OS has it; a container CPU quota is NOT seen: cap it with
    LMF_RESEARCH_MAX_WORKERS)."""
    try:
        return len(os.sched_getaffinity(0)) or 1
    except AttributeError:      # Windows / macOS
        return os.cpu_count() or 2


def default_workers(cpus: int | None = None) -> int:
    """Pool processes for ONE study. Busy processes = worker_instances x this <= cpus - 1 (a job's parent only waits while its pool runs): with
    `research_workers` unset the budget (cpus - 1, one core left for the API/DB) is split among `worker_instances`;
    an explicit `research_workers` is taken as is. Both are capped by `research_max_workers` (memory and DB
    connections: each child holds a session)."""
    from lmf_quant.config import get_settings

    s = get_settings()
    if s.research_workers > 0:
        n = s.research_workers
    else:
        n = max(1, ((cpus or cpu_count()) - 1) // max(1, s.worker_instances))
    return max(1, min(n, s.research_max_workers) if s.research_max_workers > 0 else n)


BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


@contextmanager
def single_threaded_children():
    """Pool children inherit one BLAS/OpenMP thread each (unless the operator set them): N processes x T threads would
    oversubscribe the CPUs. The parent environment is restored on exit."""
    saved = {k: os.environ.get(k) for k in BLAS_THREAD_VARS}
    for k in BLAS_THREAD_VARS:
        os.environ.setdefault(k, "1")
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _init(db_url: str, snapshot_path: str | None = None, availability_rule: str | None = None,
          reproduction: bool = False, execution_rules: str | None = None, knowledge_as_of: str | None = None) -> None:
    from pathlib import Path

    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.data.service import MarketDataService
    from lmf_quant.database.session import _session_factory
    from lmf_quant.research.cache import CachedMarketData

    session = _session_factory(db_url)()
    if snapshot_path:   # a reproduction: the children read the snapshot, never live data
        from lmf_quant.data.snapshots import SnapshotData, SnapshotMarketData

        p = Path(snapshot_path)
        manifest_id = json.loads((p / "manifest.json").read_text(encoding="utf-8"))["snapshot_id"]
        data = SnapshotMarketData(SnapshotData(p.parent, manifest_id))
    else:
        data = MarketDataService(session)
    # the parent's RESOLVED rule (a live child would otherwise default to the rule of new runs); a snapshot child
    # checks it against the recorded one
    # the parent's RESOLVED execution rules too (backtest.execution_rules), for the same reason
    # and the parent's knowledge instant (rules_v7): every cell of a study reads one state of the knowledge layer
    _CTX["runner"] = BacktestRunner(session, CachedMarketData(data), availability_rule=availability_rule,
                                    reproduction=reproduction, execution_rules=execution_rules,
                                    knowledge_as_of=knowledge_as_of)


def evaluate(runner, cfg, isolated: bool = False) -> dict:
    """One grid cell. ``isolated`` (child processes): roll back whatever the run touched, so the
    process's session stays clean; never done on a caller's session."""
    from lmf_quant.core.errors import DataQualityError, LMFError, StrategyVersionError
    from lmf_quant.research.sensitivity import _pick

    try:
        out = runner.run(cfg, persist=False)
    except (LMFError, ValueError) as exc:
        if isolated:
            runner.session.rollback()
        if isinstance(exc, DataQualityError | StrategyVersionError):
            # a BLOCKED run is a stop of the whole study (policy 2026-10-12), never an invalid cell: it propagates
            # with its structure (picklable: DataQualityError.__reduce__) so the job fails with error_detail
            raise
        from lmf_quant.research.study_warnings import study_cell_warnings

        failed = {"valid": False, "error": str(exc).splitlines()[0][:300], "config_hash": cfg.config_hash()}
        gathered = study_cell_warnings(runner.warnings_of_failed_run())     # rules_v10: what it knew before it failed stays with the cell
        return {**failed, "data_warnings": gathered} if gathered else failed
    rep = out.report["strategy"]
    eq = out.engine.timeseries["equity"]
    excess = (eq.pct_change() - out.risk_free.reindex(eq.index).fillna(0.0)).iloc[1:]
    if isolated:
        runner.session.rollback()
    from lmf_quant.backtest import execution_rules as xr
    from lmf_quant.research.study_warnings import cell_warnings, empty_universe

    rules = getattr(runner, "_xr", xr.RULES_V0)
    # the run's availability table: a child cannot record into the parent's recording, so the parent records it.
    # data tier + data-source warnings of the cell (persist=False: kept only here, merged by the study)
    return {"valid": True, "availability": out.backtest.data_snapshot.get("availability"),
            "data_tier": out.backtest.data_snapshot.get("data_tier"),
            "late_entry": out.backtest.data_snapshot.get("late_entry"),     # engine 0.8.0 (backtest.late_entry)
            "data_warnings": cell_warnings(out.warnings) + (empty_universe(out.warnings) if xr.attribute_pit(rules) else []),
            "metrics": _pick(rep["full"]),
            "in_sample": _pick(rep["in_sample"]) if "in_sample" in rep else None,
            "out_of_sample": _pick(rep["out_of_sample"]) if "out_of_sample" in rep else None,
            "dataset_hash": out.backtest.dataset_hash, "config_hash": cfg.config_hash(), "returns": excess}


def run_cell(cfg_dict: dict) -> dict:
    from lmf_quant.backtest.config import BacktestConfig

    return evaluate(_CTX["runner"], BacktestConfig.model_validate(cfg_dict), isolated=True)


def run_parallel(cfg_dicts: list[dict], workers: int, db_url: str,
                 on_done: Callable[[int, dict], None] | None = None,
                 cancelled: Callable[[], bool] | None = None,
                 snapshot_path: str | None = None, availability_rule: str | None = None,
                 reproduction: bool = False, execution_rules: str | None = None,
                 knowledge_as_of: str | None = None) -> list[dict | None]:
    """Run configurations in ``workers`` processes; ``on_done(i, result)`` after each one.
    Returns results in input order (None for configurations skipped after a cancellation)."""
    out: list[dict | None] = [None] * len(cfg_dicts)
    # "spawn", not "fork": the job process has a heartbeat thread and open database connections,
    # which must not be duplicated into the children.
    ctx = multiprocessing.get_context("spawn")
    with single_threaded_children(), ProcessPoolExecutor(
            max_workers=workers, mp_context=ctx, initializer=_init,
            initargs=(db_url, snapshot_path, availability_rule, reproduction, execution_rules,
                      knowledge_as_of)) as pool:
        pending: dict[Future, int] = {pool.submit(run_cell, c): i for i, c in enumerate(cfg_dicts)}
        try:
            while pending:
                done, _ = wait(list(pending), timeout=1.0, return_when=FIRST_COMPLETED)
                for f in done:
                    i = pending.pop(f)
                    out[i] = f.result()     # a cell's DataQualityError is re-raised here (the study stops)
                    if on_done:
                        on_done(i, out[i])
                if cancelled and cancelled():
                    break
        finally:      # stop or error: cells not started yet are dropped (running ones finish; results ignored)
            for f in pending:
                f.cancel()
    return out


def returns_series(r: dict) -> pd.Series | None:
    return r.get("returns") if r and r.get("valid") else None
