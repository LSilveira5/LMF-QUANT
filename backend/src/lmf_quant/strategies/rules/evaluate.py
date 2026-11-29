"""Causal three-valued evaluation of a rule tree over ``RawPanels`` (B4.1.2).

Every condition becomes a ``Truth`` - three T x N boolean panels on the index and columns of the panels:

* ``known``: the value at the bar is determined; ``value``: it is true (``value`` implies ``known``: an UNKNOWN is
  never true); ``defined``: every operand of the subtree has a value at that bar (the warm-up of ``validate`` is the
  first bar where ``defined`` holds on a series without missing bars).

Causality: the value at bar t uses only data up to the close of t - indicators are causal (B4.1.1), lags and crosses
look BACK on the listing's own bars, persistence looks back, nothing looks forward. Every column is evaluated on its
own: results do not depend on the other columns or on their order.

Bars (the restart rule of the indicators, docs/INDICATORS.md): a row whose ``present`` is False is not a bar of that
listing - every condition is UNKNOWN there and it belongs to no lag, cross or persistence window (they count the
listing's own bars). A present row with a NaN input is a missing bar: its operands are NaN (indicators restart after
it), so conditions reading it are unknown.

Three-valued logic (Kleene's strong logic K3; U = unknown):

* comparison: U when either side is NaN (or the row is not a bar); otherwise the IEEE comparison;
* ``crosses_above`` at t: needs both sides known at t AND at the listing's previous bar (two consecutive known bars,
  else U); T iff ``left > right`` at t and ``left <= right`` before. ``crosses_below``: ``<`` at t and ``>=`` before;
* ``not``: T <-> F, U -> U;  ``and``: F if any child is F, else U if any is U, else T;  ``or``: T if any child is T,
  else U if any is U, else F;
* ``persist(N)``: F if the condition is F on any of the last N bars of the listing (the current one included), else T
  if it is T on all N (which requires N bars to exist), else U.

A scaled operand is its operand (with its lag) times the factor; NaN stays NaN and an overflow to +/-inf is NaN
(unknown). Indicator calls go through the static registry (``INDICATORS``) and are memoized per evaluation (one
computation per distinct code + parameters, whatever the number of occurrences, lags or scale factors; only the outputs
the tree reads are kept). Every node kind is dispatched by a static literal dict (review H7).

Position (``position_state``): long-only state machine of grammar v1 - long from a bar where the entry is TRUE, flat
from a bar where the exit is TRUE; an exit wins over an entry on the same bar; an unknown entry does not enter and an
unknown exit does not leave (unknown is never true); after leaving, entries are ignored on the next ``cooldown_bars``
bars of the listing; on a row that is not a bar of the listing the state carries. The exits block (stops, take profit,
time stop, reversal) and sizing are NOT evaluated by the grammar v1 engine: they raise ``NotEvaluatedInGrammarV1``
(B4.1.4 / B4.1.3a), never a silent ignore.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from lmf_quant.strategies.indicators.panels import RawPanels
from lmf_quant.strategies.indicators.registry import INDICATORS

from .grammar import RuleTree
from .validate import require_valid, substitute


class NotEvaluatedInGrammarV1(NotImplementedError):
    """A part of the tree that grammar v1 validates but its engine does not evaluate yet (exits block: B4.1.4; sizing:
    B4.1.3a)."""


@dataclass(frozen=True)
class Truth:
    """Three-valued T x N result (module notes)."""

    value: pd.DataFrame
    known: pd.DataFrame
    defined: pd.DataFrame


@dataclass(frozen=True)
class Evaluation:
    tree: RuleTree                 # the concrete tree evaluated (free parameters substituted)
    entry: Truth
    exit: Truth | None
    computations: int              # indicator computations actually run (after memoization)


class _Ctx:
    """Per-evaluation state: the panels, the packing of each column's own bars, the memo of indicator calls."""

    def __init__(self, panels: RawPanels, *nodes):
        if not isinstance(panels, RawPanels):
            raise TypeError(f"RawPanels are required, got {type(panels).__name__}")
        self.panels = panels
        self.present = np.asarray(panels.present_values(), dtype=bool)
        n_rows, n_cols = self.present.shape
        counts = self.present.sum(axis=0)
        self.depth = int(counts.max()) if n_cols and n_rows else 0
        # each column's present rows, in order, packed at the top of a depth x N block (the listing's own bar clock)
        self.order = np.argsort(~self.present, axis=0, kind="stable")[:self.depth]
        self.filled = np.arange(self.depth)[:, None] < counts[None, :]
        self.rows = self.order[self.filled]
        self.cols = np.broadcast_to(np.arange(n_cols), (self.depth, n_cols))[self.filled]
        self.memo: dict[tuple, dict[str, np.ndarray]] = {}
        self.computations = 0
        self.needed: dict[tuple, set[str]] = {}             # per call, the outputs the tree reads (audit L5)
        for node in nodes:
            _needed(node, self.needed)

    def pack(self, a: np.ndarray, fill) -> np.ndarray:
        return np.where(self.filled, np.take_along_axis(a, self.order, axis=0), fill)

    def unpack(self, block: np.ndarray, fill) -> np.ndarray:
        out = np.full(self.present.shape, fill, dtype=block.dtype)
        out[self.rows, self.cols] = block[self.filled]
        return out

    def lag(self, a: np.ndarray, k: int) -> np.ndarray:
        """``a`` k bars back on each listing's own bars; NaN where there is no such bar and on rows that are not
        bars."""
        a = np.where(self.present, a, np.nan)
        if k == 0 or self.depth == 0:
            return a
        block = self.pack(a, np.nan)
        shifted = np.full_like(block, np.nan)
        if k < self.depth:
            shifted[k:] = block[:-k]
        return self.unpack(shifted, np.nan)


# --- operands ---------------------------------------------------------------------------------------------------------


def _call_key(op) -> tuple:
    return (op.code, tuple(sorted(op.params.items())))


def _needed(node, out: dict[tuple, set[str]]) -> None:
    """The outputs read per indicator call in a condition (so the memo keeps only those)."""
    if node.kind == "compare":
        for side in (node.left, node.right):
            op = side.operand if side.kind == "scaled" else side
            if op.kind == "indicator":
                out.setdefault(_call_key(op), set()).add(op.output)
    elif node.kind in ("and", "or"):
        for c in node.conditions:
            _needed(c, out)
    else:
        _needed(node.condition, out)


def _operand_indicator(ctx: _Ctx, op) -> np.ndarray:
    key = _call_key(op)
    outputs = ctx.memo.get(key)
    if outputs is None or op.output not in outputs:
        frames = INDICATORS[op.code].compute(ctx.panels, dict(op.params))
        keep = ctx.needed.get(key, set()) | {op.output}
        outputs = ctx.memo[key] = {o: f.to_numpy(dtype="float64") for o, f in frames.items() if o in keep}
        ctx.computations += 1
    return ctx.lag(outputs[op.output], op.lag)


def _operand_price(ctx: _Ctx, op) -> np.ndarray:
    return ctx.lag(np.asarray(ctx.panels.values(op.field), dtype="float64"), op.lag)


def _operand_constant(ctx: _Ctx, op) -> np.ndarray:
    return np.where(ctx.present, float(op.value), np.nan)


def _operand_scaled(ctx: _Ctx, op) -> np.ndarray:
    with np.errstate(over="ignore"):
        out = _OPERANDS[op.operand.kind](ctx, op.operand) * float(op.factor)
    return np.where(np.isinf(out), np.nan, out)             # an overflow is not a value (the library's inf -> NaN)


_OPERANDS = {
    "indicator": _operand_indicator,
    "price": _operand_price,
    "constant": _operand_constant,
    "scaled": _operand_scaled,
}


def _operand(ctx: _Ctx, op) -> np.ndarray:
    return _OPERANDS[op.kind](ctx, op)


# --- comparisons (value at t, and for crosses the listing's previous bar) ---------------------------------------------


def _gt(a, b):
    return a > b


def _ge(a, b):
    return a >= b


def _lt(a, b):
    return a < b


def _le(a, b):
    return a <= b


_ORDER = {
    ">": _gt,
    ">=": _ge,
    "<": _lt,
    "<=": _le,
}

# cross: (relation at t, relation at the previous bar)
_CROSSES = {
    "crosses_above": (_gt, _le),
    "crosses_below": (_lt, _ge),
}

Tri = tuple[np.ndarray, np.ndarray, np.ndarray]          # value, known, defined


def _known(*arrays: np.ndarray) -> np.ndarray:
    k = ~np.isnan(arrays[0])
    for a in arrays[1:]:
        k &= ~np.isnan(a)
    return k


def _eval_compare(ctx: _Ctx, node) -> Tri:
    left, right = _operand(ctx, node.left), _operand(ctx, node.right)
    known = _known(left, right) & ctx.present
    cross = _CROSSES.get(node.op)
    if cross is None:
        value = known & _ORDER[node.op](left, right)
        return value, known, known.copy()
    now, before = cross
    lp, rp = ctx.lag(left, 1), ctx.lag(right, 1)
    known = known & _known(lp, rp)
    value = known & now(left, right) & before(lp, rp)
    return value, known, known.copy()


def _eval_and(ctx: _Ctx, node) -> Tri:
    parts = [_condition(ctx, c) for c in node.conditions]
    value = np.logical_and.reduce([p[0] for p in parts])
    any_false = np.logical_or.reduce([p[1] & ~p[0] for p in parts])
    known = any_false | np.logical_and.reduce([p[1] for p in parts])
    return value & known, known, np.logical_and.reduce([p[2] for p in parts])


def _eval_or(ctx: _Ctx, node) -> Tri:
    parts = [_condition(ctx, c) for c in node.conditions]
    any_true = np.logical_or.reduce([p[0] for p in parts])
    known = any_true | np.logical_and.reduce([p[1] for p in parts])
    return any_true, known, np.logical_and.reduce([p[2] for p in parts])


def _eval_not(ctx: _Ctx, node) -> Tri:
    value, known, defined = _condition(ctx, node.condition)
    return known & ~value, known, defined


def _window_count(block: np.ndarray, n: int) -> np.ndarray:
    """Per column, the number of True in the last ``n`` rows of ``block`` (rows before the first count as False)."""
    cs = np.cumsum(block, axis=0, dtype=np.int64)
    out = cs.copy()
    if n < len(block):
        out[n:] = cs[n:] - cs[:-n]
    return out


def _eval_persist(ctx: _Ctx, node) -> Tri:
    value, known, defined = _condition(ctx, node.condition)
    n = int(node.bars)
    if ctx.depth == 0:
        empty = np.zeros(ctx.present.shape, dtype=bool)
        return empty, empty.copy(), empty.copy()
    v, k, d = ctx.pack(value, False), ctx.pack(known, False), ctx.pack(defined, False)
    short = np.maximum(n - 1 - np.arange(ctx.depth), 0)[:, None]         # bars missing before the listing's first
    n_false = _window_count(k & ~v, n)
    n_unknown = _window_count(~k, n) + short
    n_undefined = _window_count(~d, n) + short
    value_b = (n_false == 0) & (n_unknown == 0)
    known_b = (n_false > 0) | value_b
    defined_b = n_undefined == 0
    return ctx.unpack(value_b, False), ctx.unpack(known_b, False), ctx.unpack(defined_b, False)


_CONDITIONS = {
    "compare": _eval_compare,
    "and": _eval_and,
    "or": _eval_or,
    "not": _eval_not,
    "persist": _eval_persist,
}


def _condition(ctx: _Ctx, node) -> Tri:
    return _CONDITIONS[node.kind](ctx, node)


def _truth(ctx: _Ctx, tri: Tri) -> Truth:
    idx, cols = ctx.panels.index, ctx.panels.columns
    value, known, defined = tri
    return Truth(*(pd.DataFrame(np.array(a, dtype=bool), index=idx.copy(), columns=cols.copy())
                   for a in (value & known, known, defined)))


# --- entry points -----------------------------------------------------------------------------------------------------


def concrete_tree(tree: RuleTree | Mapping[str, Any], assignment: Mapping[str, Any] | None = None) -> RuleTree:
    """Validated (``RuleValidationError`` otherwise), free parameters substituted, validated again."""
    report = require_valid(tree)
    concrete = substitute(report.tree, assignment)
    require_valid(concrete)
    return concrete


def evaluate(tree: RuleTree | Mapping[str, Any], panels: RawPanels,
             assignment: Mapping[str, Any] | None = None) -> Evaluation:
    """Entry and exit conditions of a tree over ``panels`` (module notes). The tree is validated first."""
    concrete = concrete_tree(tree, assignment)
    ctx = _Ctx(panels, *([concrete.entry] + ([concrete.exit] if concrete.exit is not None else [])))
    entry = _truth(ctx, _condition(ctx, concrete.entry))
    exit_ = _truth(ctx, _condition(ctx, concrete.exit)) if concrete.exit is not None else None
    return Evaluation(concrete, entry, exit_, ctx.computations)


def evaluate_condition(node, panels: RawPanels) -> Truth:
    """One CONCRETE condition node (already validated as part of a tree) over ``panels``."""
    ctx = _Ctx(panels, node)
    return _truth(ctx, _condition(ctx, node))


def position_state(tree: RuleTree | Mapping[str, Any], panels: RawPanels,
                   assignment: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """T x N bool: long (True) or flat at the close of each bar (module notes). Raises ``NotEvaluatedInGrammarV1`` when
    the tree has an exits block."""
    ev = evaluate(tree, panels, assignment)
    if ev.tree.exits:
        raise NotEvaluatedInGrammarV1(
            "the exits block (" + ", ".join(r.kind for r in ev.tree.exits) + ") is validated by grammar v1 but not "
            "evaluated by its engine (B4.1.4): it is never silently ignored")
    entry = ev.entry.value.to_numpy(dtype=bool)
    exit_ = ev.exit.value.to_numpy(dtype=bool) if ev.exit is not None else np.zeros_like(entry)
    present = np.asarray(panels.present_values(), dtype=bool)
    cooldown = int(ev.tree.position.cooldown_bars)
    n_rows, n_cols = entry.shape
    state = np.zeros(n_cols, dtype=bool)
    cool = np.zeros(n_cols, dtype=np.int64)
    out = np.zeros((n_rows, n_cols), dtype=bool)
    for t in range(n_rows):
        blocked = cool > 0
        leaving = state & exit_[t]
        entering = ~state & entry[t] & ~exit_[t] & ~blocked
        state = (state & ~exit_[t]) | entering
        cool = np.where(present[t], np.where(leaving, cooldown, np.maximum(cool - 1, 0)), cool)
        out[t] = state
    return pd.DataFrame(out, index=panels.index.copy(), columns=panels.columns.copy())


def evaluate_sizing(tree: RuleTree | Mapping[str, Any], panels: RawPanels, assignment=None):
    """Sizing is validated by grammar v1; its evaluation belongs to the interpreter (B4.1.3a)."""
    raise NotEvaluatedInGrammarV1("sizing is validated by grammar v1 but evaluated by the interpreter (B4.1.3a)")


def evaluate_exits(tree: RuleTree | Mapping[str, Any], panels: RawPanels, assignment=None):
    """The exits block is validated by grammar v1; its evaluation is B4.1.4."""
    raise NotEvaluatedInGrammarV1("the exits block is validated by grammar v1 but evaluated from B4.1.4")
