"""FROZEN copy of RULE_BUILDER 1.0.0's evaluator (``strategies/rules/weights.py`` at main 5d1d467, B4.1.3a + audit
fixes), kept as a test reference for the B4.1.4 HARD REQUIREMENT: every tree with an EMPTY exits block gives bit-identical
states and weights under 1.1.0 and 1.0.0 (tests/unit/test_rule_builder_exits.py). Never edit this file to make a test
pass: it is what 1.0.0 computed. It reuses the grammar's condition evaluator (``rules.evaluate``, unchanged by B4.1.4)
and ``helpers.rebalance_mask`` (frozen with the 9 strategies)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from lmf_quant.strategies.helpers import rebalance_mask
from lmf_quant.strategies.rules.evaluate import _condition, _Ctx, _operand

STALE_ROWS = 21


def _sizes_equal(ctx, sizing, periods_per_year):
    return np.ones(ctx.present.shape, dtype="float64")


def _sizes_fixed(ctx, sizing, periods_per_year):
    return np.full(ctx.present.shape, float(sizing.fraction), dtype="float64")


def _sizes_volatility(ctx, sizing, periods_per_year):
    vol = _operand(ctx, sizing.volatility) * math.sqrt(float(periods_per_year))
    ok = np.isfinite(vol) & (vol > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        size = np.minimum(float(sizing.max_weight), float(sizing.target) / np.where(ok, vol, np.nan))
    return np.where(ok & ctx.present, size, np.nan)


_SIZES = {"equal_weight": _sizes_equal, "fixed_fraction": _sizes_fixed, "volatility_scaled": _sizes_volatility}


def _carry(values, present):
    rows = np.arange(values.shape[0])[:, None]
    last = np.maximum.accumulate(np.where(present, rows, -1), axis=0)
    picked = np.take_along_axis(values, np.maximum(last, 0), axis=0)
    return np.where(last >= 0, picked, np.nan)


def _symbol_rank(columns):
    order = sorted(range(len(columns)), key=lambda j: str(columns[j]))
    rank = np.empty(len(columns), dtype=np.int64)
    rank[order] = np.arange(len(columns))
    return rank


def held_state(entry, exit_, present, sizeable, cooldown, capacity, rank):
    n_rows, n_cols = entry.shape
    state = np.zeros(n_cols, dtype=bool)
    cool = np.zeros(n_cols, dtype=np.int64)
    idle = np.zeros(n_cols, dtype=np.int64)
    out = np.zeros((n_rows, n_cols), dtype=bool)
    for t in range(n_rows):
        bar = present[t]
        idle = np.where(bar, 0, idle + 1)
        absent = idle >= STALE_ROWS
        forced = (bar & ~sizeable[t]) | absent
        blocked = cool > 0
        leaving = state & (exit_[t] | forced)
        held = state & ~leaving
        entering = ~state & entry[t] & ~exit_[t] & ~blocked & ~forced
        if capacity is not None:
            free = max(capacity - int(held.sum()), 0)
            candidates = np.flatnonzero(entering)
            if len(candidates) > free:
                keep = candidates[np.argsort(rank[candidates], kind="stable")[:free]]
                entering = np.zeros(n_cols, dtype=bool)
                entering[keep] = True
        state = held | entering
        cool = np.where(leaving, cooldown, np.where(bar, np.maximum(cool - 1, 0), cool))
        out[t] = state
    return out


def _normalized(state, sizes, kind):
    held = np.where(state & ~np.isnan(sizes), sizes, 0.0)
    if kind == "equal_weight":
        count = state.sum(axis=1, keepdims=True)
        return np.where(state, 1.0 / np.maximum(count, 1), 0.0)
    total = held.sum(axis=1, keepdims=True)
    return np.where(total > 1.0, held / np.where(total > 1.0, total, 1.0), held)


def _rebalanced(weights, state, index, frequency):
    if frequency == "D" or len(weights) == 0:
        return weights
    mask = rebalance_mask(index, frequency).to_numpy(dtype=bool)
    out = weights.copy()
    for t in range(1, len(out)):
        if not mask[t] and np.array_equal(state[t], state[t - 1]):
            out[t] = out[t - 1]
    return out


def evaluate_v100(tree, panels, periods_per_year) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(state, weights) exactly as RULE_BUILDER 1.0.0 computed them; refuses an exits block like 1.0.0 did."""
    if tree.parameters:
        raise ValueError("a concrete tree is required")
    if tree.exits:
        raise NotImplementedError("RULE_BUILDER 1.0.0 refused a non-empty exits block")
    nodes = [tree.entry] + ([tree.exit] if tree.exit is not None else [])
    ctx = _Ctx(panels, *nodes)
    value, known, _ = _condition(ctx, tree.entry)
    entry = value & known
    if tree.exit is not None:
        value, known, _ = _condition(ctx, tree.exit)
        exit_ = value & known
    else:
        exit_ = np.zeros_like(entry)
    present = ctx.present
    sizes = _SIZES[tree.sizing.kind](ctx, tree.sizing, periods_per_year)
    sizeable = ~np.isnan(sizes)
    capacity = tree.sizing.max_positions
    state = held_state(entry, exit_, present, sizeable, int(tree.position.cooldown_bars),
                       None if capacity is None else int(capacity), _symbol_rank(panels.columns))
    weights = _normalized(state, _carry(sizes, present), tree.sizing.kind)
    weights = _rebalanced(weights, state, panels.index, tree.rebalance)
    idx, cols = panels.index.copy(), panels.columns.copy()
    return pd.DataFrame(state, index=idx, columns=cols), pd.DataFrame(weights, index=idx, columns=cols)
