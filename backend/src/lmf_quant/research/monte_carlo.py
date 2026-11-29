"""Monte Carlo robustness analysis of a completed backtest.

Methods
-------
* ``bootstrap``: resample per-bar strategy returns with replacement (i.i.d.). Destroys
  autocorrelation and volatility clustering, so it tends to understate drawdowns.
* ``block_bootstrap``: circular block bootstrap with blocks of ``block_size`` bars; keeps
  short-range dependence (volatility clusters, trends) inside each block.
* ``trade_bootstrap``: resample closed-trade P&L with replacement.
* ``trade_shuffle``: random permutation of the closed-trade sequence. The final result is
  unchanged by construction; only the path (and hence the drawdown) varies.

Return methods compound per-bar returns: path_t = prod(1 + r). Trade methods build an
ADDITIVE equity path: capital + cumulative trade P&L, i.e. the same trades at their actual
money size in a different order / sample, without compounding (documented approximation).

Every run records the seed; if none is given, one is drawn and recorded, so every simulation
is reproducible.

Outputs: percentiles (5/25/50/75/95) of CAGR, total return and maximum drawdown; probability
of loss (final < initial); probability that the maximum drawdown is worse than each threshold;
percentile bands of the equity path over time (from at most FAN_PATHS paths).
"""

from __future__ import annotations

import math
import secrets
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from lmf_quant.core.errors import ValidationError
from lmf_quant.core.version import ENGINE_VERSION

Method = Literal["bootstrap", "block_bootstrap", "trade_bootstrap", "trade_shuffle"]
PERCENTILES = [5, 25, 50, 75, 95]
MAX_SIMS = 10_000
CHUNK = 500
FAN_PATHS = 1000
FAN_POINTS = 250


@dataclass
class MonteCarloResult:
    settings: dict
    stats: dict
    probabilities: dict
    fan: dict
    histograms: dict
    original: dict
    warnings: list[dict] = field(default_factory=list)
    duration_ms: int = 0

    def to_dict(self) -> dict:
        return {"settings": self.settings, "stats": self.stats, "probabilities": self.probabilities,
                "fan": self.fan, "histograms": self.histograms, "original": self.original,
                "warnings": self.warnings, "engine_version": ENGINE_VERSION, "duration_ms": self.duration_ms}


def _max_drawdown(paths: np.ndarray) -> np.ndarray:
    peak = np.maximum.accumulate(paths, axis=1)
    return (paths / peak - 1.0).min(axis=1)


def _block_indices(rng: np.random.Generator, n: int, length: int, block: int) -> np.ndarray:
    n_blocks = math.ceil(length / block)
    starts = rng.integers(0, length, size=(n, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % length
    return idx.reshape(n, -1)[:, :length]


def _pct(values: np.ndarray) -> dict:
    return {f"p{p}": float(np.percentile(values, p)) for p in PERCENTILES} | {"mean": float(values.mean())}


def _hist(values: np.ndarray, bins: int = 40) -> dict:
    counts, edges = np.histogram(values, bins=bins)
    return {"counts": counts.tolist(), "edges": edges.tolist()}


def run_monte_carlo(returns: np.ndarray, trade_pnl: np.ndarray, capital: float, ppy: float,
                    method: Method = "block_bootstrap", n_sims: int = 1000, block_size: int = 20,
                    seed: int | None = None, dd_thresholds: tuple[float, ...] = (0.2, 0.3, 0.5)) -> MonteCarloResult:
    t0 = time.perf_counter()
    if not 10 <= n_sims <= MAX_SIMS:
        raise ValidationError(f"n_sims must be between 10 and {MAX_SIMS}.")
    if seed is None:
        seed = secrets.randbelow(2**31)
    rng = np.random.default_rng(seed)
    warnings: list[dict] = []
    trade_mode = method.startswith("trade")

    if trade_mode:
        base = np.asarray(trade_pnl, dtype=float)
        if base.size < 2:
            raise ValidationError("Trade-based Monte Carlo needs at least 2 closed trades.")
        if base.size < 30:
            warnings.append({"level": "warning", "code": "few_trades",
                             "message": f"Only {base.size} closed trades: the simulated distribution is coarse."})
        length = base.size
    else:
        base = np.asarray(returns, dtype=float)
        base = base[np.isfinite(base)]
        if base.size < 20:
            raise ValidationError("Return-based Monte Carlo needs at least 20 returns.")
        length = base.size
        if method == "block_bootstrap" and not 2 <= block_size <= length // 2:
            raise ValidationError(f"block_size must be between 2 and {length // 2}.")

    finals, mdds = np.empty(n_sims), np.empty(n_sims)
    fan_rows: list[np.ndarray] = []
    for start in range(0, n_sims, CHUNK):
        n = min(CHUNK, n_sims - start)
        if method == "bootstrap":
            paths = np.cumprod(1.0 + base[rng.integers(0, length, size=(n, length))], axis=1)
        elif method == "block_bootstrap":
            paths = np.cumprod(1.0 + base[_block_indices(rng, n, length, block_size)], axis=1)
        elif method == "trade_bootstrap":
            paths = 1.0 + np.cumsum(base[rng.integers(0, length, size=(n, length))], axis=1) / capital
        elif method == "trade_shuffle":
            perm = np.argsort(rng.random((n, length)), axis=1)
            paths = 1.0 + np.cumsum(base[perm], axis=1) / capital
        else:
            raise ValidationError(f"Unknown method '{method}'.")
        paths = np.concatenate([np.ones((n, 1)), paths], axis=1)  # start at 1.0
        finals[start:start + n] = paths[:, -1]
        # a path that reaches zero or below is a total loss from that point on
        mdds[start:start + n] = np.maximum(_max_drawdown(np.maximum(paths, 1e-12)), -1.0)
        if sum(len(r) for r in fan_rows) < FAN_PATHS:
            fan_rows.append(paths[: FAN_PATHS - sum(len(r) for r in fan_rows)])

    total = finals - 1.0
    if trade_mode:
        cagr = None  # trade paths have no calendar time axis
    else:
        years = length / ppy
        cagr = np.where(finals > 0, np.power(np.maximum(finals, 1e-12), 1.0 / years) - 1.0, -1.0)

    fan_paths = np.vstack(fan_rows)
    step = max(1, fan_paths.shape[1] // FAN_POINTS)
    cols = np.unique(np.r_[np.arange(0, fan_paths.shape[1], step), fan_paths.shape[1] - 1])
    bands = {f"p{p}": (np.percentile(fan_paths[:, cols], p, axis=0) * capital).tolist() for p in PERCENTILES}

    # the realized (original-order) path, for reference
    orig = (np.r_[1.0, np.cumprod(1.0 + base)] if not trade_mode else np.r_[1.0, 1.0 + np.cumsum(base) / capital])
    orig_mdd = float(np.maximum(_max_drawdown(np.maximum(orig[None, :], 1e-12))[0], -1.0))

    stats = {"total_return": _pct(total), "max_drawdown": _pct(mdds)}
    if cagr is not None:
        stats["cagr"] = _pct(cagr)
    probabilities = {"loss": float((finals < 1.0).mean())}
    probabilities |= {f"drawdown_worse_than_{int(round(t * 100))}pct": float((mdds < -t).mean()) for t in dd_thresholds}
    if method == "bootstrap":
        warnings.append({"level": "info", "code": "iid",
                         "message": "i.i.d. bootstrap ignores volatility clustering and tends to understate "
                                    "drawdowns; compare with block_bootstrap."})
    if method == "trade_shuffle":
        warnings.append({"level": "info", "code": "shuffle",
                         "message": "Shuffling keeps the final result fixed; only the path and drawdowns vary."})

    return MonteCarloResult(
        settings={"method": method, "n_sims": n_sims, "block_size": block_size if method == "block_bootstrap" else None,
                  "seed": seed, "dd_thresholds": list(dd_thresholds), "length": int(length)},
        stats=stats, probabilities=probabilities,
        fan={"x": cols.tolist(), "unit": "trade" if trade_mode else "bar", **bands},
        histograms={"max_drawdown": _hist(mdds), **({"cagr": _hist(cagr)} if cagr is not None else {}),
                    "total_return": _hist(total)},
        original={"total_return": float(orig[-1] - 1.0), "max_drawdown": orig_mdd,
                  **({"cagr": float(orig[-1] ** (ppy / length) - 1.0) if orig[-1] > 0 else -1.0} if not trade_mode else {})},
        warnings=warnings, duration_ms=int((time.perf_counter() - t0) * 1000),
    )
