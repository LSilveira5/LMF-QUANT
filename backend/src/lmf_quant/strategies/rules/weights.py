"""Target weights of a CONCRETE rule tree (B4.1.3a; exits block B4.1.4): the interpreter part of grammar v1 that
``evaluate`` leaves out - the position state machine with a capacity (``max_positions`` / ``selection``) and the exits
block (stops, trailing, ATR, take profit, time stop, reversal), the sizing and the rebalance.

What a weight is (docs/STRATEGY_RULES.md, "Posição, saídas, dimensionamento, rebalanceamento"; the readings below are
the conservative ones where the text leaves room, pinned by tests/unit/test_rule_builder.py):

* State (long-only): the machine of ``evaluate.position_state`` - long from a bar where the entry is TRUE, flat from a
  bar where the exit is TRUE, the exit wins on the same bar, unknown never enters nor leaves, ``cooldown_bars`` own bars
  after leaving, the state carries on a row that is not a bar of the listing - plus two rules of the sizing:

  - capacity: with ``max_positions`` = K, at most K listings are long at a bar's close. ``held_then_symbol``: a listing
    long at the previous close that does not leave at this bar keeps its slot; slots freed by the exits of this bar are
    free; the new entries of the bar fill the free slots in ascending order of the symbol (code-point order of the
    column label: deterministic and independent of the column order). An entry refused for lack of a slot is NOT taken
    (no state, no cooldown); it is a candidate again on any later bar where its entry is still true (the machine is
    level-triggered, as ``position_state``);
  - ``volatility_scaled`` with ``when_undefined: zero_weight``: on a BAR of the listing where its volatility is unknown
    (NaN) or 0 the listing cannot enter and a held position is closed - a forced exit, counted as leaving (cooldown).
    On a row that is not a bar of the listing nothing is decided (state and volatility carry from its last bar);
  - absence (audit M1): a listing that has had NO bar of its own on the last ``STALE_ROWS`` consecutive rows of the
    run's index (its data ended, a long halt, a delisting) is ABSENT from that row on: a held position is closed (an
    exit: cooldown, counted in its own bars when it comes back), it holds no slot and no sizing counts it. It comes back
    only through an entry that is TRUE on a bar of its own. Causal: the decision at row t counts the rows <= t since the
    listing's last bar ("this was its last bar" is never known). ``STALE_ROWS`` is larger than any regular closure seen
    from a 24/7 index (a weekend: 2 rows; Christmas / New Year: up to 4-5; the Chinese Spring Festival or Golden Week: up
    to 10 rows) so that a mixed-calendar portfolio never loses a position to a holiday.

  With no capacity, no volatility sizing, no absence and no exits block the state is bit for bit
  ``evaluate.position_state`` (tested).

* Exits block (B4.1.4, decision D1 option A; docs/STRATEGY_RULES.md "Saídas automáticas"): every exit of the block is
  decided at the close of a BAR t of the listing with data up to t only, for a position held at the close of the
  previous row, and executed by the engine at T+1 like every other target change (no intrabar price, no new engine
  rule). Per held listing the machine keeps three numbers, set on the bar whose entry signal opened the position:

  - the entry reference = the close of that bar (``reference: entry_close``) - NOT the fill price, which the engine
    gets at T+1 (open or close): a gap between the signal close and the fill shows up in the fill, not in the stop;
  - the anchor = the highest close since that bar, that bar included (``anchor: highest_close``), updated with the
    close of every later bar of the listing (an unknown close changes nothing);
  - the bars held = the listing's own rows since that bar (missing bars included, rows that are not its bars not).

  ``stop_loss``: close <= reference x (1 - fraction); ``trailing_stop``: close <= anchor x (1 - fraction);
  ``atr_stop``: close <= (anchor if ``trailing`` else reference) - multiple x ATR(period) at t (``atr: current``);
  ``take_profit``: close >= reference x (1 + fraction); ``time_stop``: bars held >= bars (it fires on the ``bars``-th
  own row after the entry bar, even when that row's close is unknown - its input is the count, which is known);
  ``reversal``: the entry condition is KNOWN false at t. An unknown input never fires an exit and never fabricates one:
  an unknown close (a missing bar) fires no price exit, an unknown ATR (warm-up, or the bars after a missing bar - the
  library's restart rule) fires no ATR stop, and on a row that is not a bar of the listing nothing is decided.
  An entry is taken only where every exit of the block can be measured from it: with a price exit (stop / trailing /
  ATR / take profit) the close of the entry bar must be known, and positive when a fraction exit is in the block (a
  fraction of a level <= 0 - an additively adjusted futures series - has no meaning). Such an entry is refused like an
  entry without a slot: no state, no cooldown, a candidate again on a later bar.

  One exit per bar: the reason recorded is the first that fires in the order ``EXIT_REASONS`` - the exits block in
  ``EXIT_KINDS`` order, then the condition exit, then the interpreter's forced exits (volatility unknown, absence).
  Any exit is an exit: it frees the slot on that bar, starts the cooldown and the listing may re-enter on a later bar
  where its entry is TRUE (no cooldown: the very next bar).

* Size of a held listing: ``equal_weight`` 1 / (number of held listings); ``fixed_fraction`` ``fraction`` each, the
  total scaled down to 1 when it exceeds 1; ``volatility_scaled`` ``min(max_weight, target / (vol x sqrt(ppy)))`` each,
  ``ppy`` = the run's calendar (``MarketData.periods_per_year``: 252 exchanges, 365 crypto / mixed), the total scaled
  down to 1 when it exceeds 1. Never leverage, never short: every weight is in [0, 1] and their sum is at most 1 (up to
  one rounding of the division). A flat listing weighs 0.

* Rebalance (``D`` / ``W`` / ``M`` / ``Q``, ``helpers.rebalance_mask``: the first bar of each period of the run's
  index): the weights are recomputed from the current sizes on a rebalance bar AND on every bar where the set of held
  listings changes (an entry or an exit acts on the bar it fires, and the weights of the others are recomputed with it,
  so the sum never exceeds 1); on any other bar every weight is the previous bar's. For ``equal_weight`` and
  ``fixed_fraction`` the sizes only change with the set, so the rebalance changes nothing; for ``volatility_scaled`` it
  is when the volatility is read again. Whether the engine trades a drifted position back to an unchanged target is the
  engine's rule (``rebalance_threshold``), not the tree's.

Causality: every quantity at row t uses rows <= t only (the conditions and indicators are causal, the machine and the
carries walk forward, the rebalance mask is the first bar of a period). Each column depends on the others only through
the capacity and the normalization, both decided at the same row.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from lmf_quant.strategies.helpers import rebalance_mask
from lmf_quant.strategies.indicators.panels import RawPanels
from lmf_quant.strategies.indicators.registry import INDICATORS

from .evaluate import _condition, _Ctx, _operand
from .grammar import EXIT_KINDS, RuleTree

# rows of the run's index without a bar of the listing after which it is absent (module notes; audit M1)
STALE_ROWS = 21
# why a position was closed, in priority order (module notes): the exits block, the condition exit, the forced exits
EXIT_REASONS = (*EXIT_KINDS, "condition", "volatility_undefined", "absent")
# exits measured from a price (they need a known entry close); the fraction ones also need it positive
PRICE_EXITS = ("stop_loss", "atr_stop", "trailing_stop", "take_profit")
FRACTION_EXITS = ("stop_loss", "trailing_stop", "take_profit")


def _sizes_equal(ctx: _Ctx, sizing, periods_per_year: float) -> np.ndarray:
    """Equal weight: every held listing has the same size (1); the normalization divides by their number."""
    return np.ones(ctx.present.shape, dtype="float64")


def _sizes_fixed(ctx: _Ctx, sizing, periods_per_year: float) -> np.ndarray:
    return np.full(ctx.present.shape, float(sizing.fraction), dtype="float64")


def _sizes_volatility(ctx: _Ctx, sizing, periods_per_year: float) -> np.ndarray:
    """``min(max_weight, target / annualized vol)`` on the listing's bars; NaN where the volatility is unknown or 0 (the
    machine then refuses the entry / closes the position) and on rows that are not bars (carried by the caller)."""
    vol = _operand(ctx, sizing.volatility) * math.sqrt(float(periods_per_year))
    ok = np.isfinite(vol) & (vol > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        size = np.minimum(float(sizing.max_weight), float(sizing.target) / np.where(ok, vol, np.nan))
    return np.where(ok & ctx.present, size, np.nan)


_SIZES = {
    "equal_weight": _sizes_equal,
    "fixed_fraction": _sizes_fixed,
    "volatility_scaled": _sizes_volatility,
}


def _carry(values: np.ndarray, present: np.ndarray) -> np.ndarray:
    """On a row that is not a bar of the listing, the value of its last bar (NaN before its first bar)."""
    rows = np.arange(values.shape[0])[:, None]
    last = np.maximum.accumulate(np.where(present, rows, -1), axis=0)
    picked = np.take_along_axis(values, np.maximum(last, 0), axis=0)
    return np.where(last >= 0, picked, np.nan)


def _symbol_rank(columns: pd.Index) -> np.ndarray:
    """Rank of each column in ascending code-point order of its label (``held_then_symbol``)."""
    order = sorted(range(len(columns)), key=lambda j: str(columns[j]))
    rank = np.empty(len(columns), dtype=np.int64)
    rank[order] = np.arange(len(columns))
    return rank


# --- the exits block (B4.1.4) -----------------------------------------------------------------------------------------


class _Block:
    """What the exits of a CONCRETE tree read (module notes): the rules in tree order (= ``EXIT_KINDS`` order, enforced by
    validation), the close on the listing's bars (NaN elsewhere), the entry KNOWN false (reversal), the ATR of every
    ``atr_stop`` period, and where an entry can be measured (``ref_ok``)."""

    def __init__(self, ctx: _Ctx, rules: tuple, entry_value: np.ndarray, entry_known: np.ndarray):
        self.rules = rules
        self.close = np.where(ctx.present, np.asarray(ctx.panels.values("close"), dtype="float64"), np.nan)
        self.entry_false = entry_known & ~entry_value & ctx.present
        self.atr: dict[int, np.ndarray] = {}
        for rule in rules:
            if rule.kind == "atr_stop" and int(rule.period) not in self.atr:
                atr = INDICATORS["ATR"].compute(ctx.panels, {"period": int(rule.period)})["value"]
                self.atr[int(rule.period)] = np.where(ctx.present, atr.to_numpy(dtype="float64"), np.nan)
        kinds = {r.kind for r in rules}
        ok = np.ones(ctx.present.shape, dtype=bool)
        if kinds & set(PRICE_EXITS):
            ok = np.isfinite(self.close)
        if kinds & set(FRACTION_EXITS):
            ok = ok & (np.where(ok, self.close, 0.0) > 0.0)
        self.ref_ok = ok


def _x_stop_loss(rule, b: _Block, t: int, ref: np.ndarray, high: np.ndarray, bars: np.ndarray) -> np.ndarray:
    return b.close[t] <= ref * (1.0 - float(rule.fraction))


def _x_atr_stop(rule, b: _Block, t: int, ref: np.ndarray, high: np.ndarray, bars: np.ndarray) -> np.ndarray:
    base = high if rule.trailing else ref
    return b.close[t] <= base - float(rule.multiple) * b.atr[int(rule.period)][t]


def _x_trailing_stop(rule, b: _Block, t: int, ref: np.ndarray, high: np.ndarray, bars: np.ndarray) -> np.ndarray:
    return b.close[t] <= high * (1.0 - float(rule.fraction))


def _x_take_profit(rule, b: _Block, t: int, ref: np.ndarray, high: np.ndarray, bars: np.ndarray) -> np.ndarray:
    return b.close[t] >= ref * (1.0 + float(rule.fraction))


def _x_time_stop(rule, b: _Block, t: int, ref: np.ndarray, high: np.ndarray, bars: np.ndarray) -> np.ndarray:
    return bars >= int(rule.bars)


def _x_reversal(rule, b: _Block, t: int, ref: np.ndarray, high: np.ndarray, bars: np.ndarray) -> np.ndarray:
    return b.entry_false[t].copy()


_EXITS = {
    "stop_loss": _x_stop_loss,
    "atr_stop": _x_atr_stop,
    "trailing_stop": _x_trailing_stop,
    "take_profit": _x_take_profit,
    "time_stop": _x_time_stop,
    "reversal": _x_reversal,
}


def held_state(entry: np.ndarray, exit_: np.ndarray, present: np.ndarray, sizeable: np.ndarray, cooldown: int,
               capacity: int | None, rank: np.ndarray, block: _Block | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(T x N bool: long at the close of each row, T x N int8: the reason of each exit decided at that row - 1 +
    index in ``EXIT_REASONS``, 0 = none) (module notes). ``entry`` / ``exit_``: TRUE (known and true); ``sizeable``: the
    sizing defines a weight there (False on a bar forces the exit and refuses the entry); ``block``: the exits block
    (None when the tree has none: then the state is computed exactly as by RULE_BUILDER 1.0.0)."""
    n_rows, n_cols = entry.shape
    state = np.zeros(n_cols, dtype=bool)
    cool = np.zeros(n_cols, dtype=np.int64)
    idle = np.zeros(n_cols, dtype=np.int64)          # consecutive rows <= t without a bar of the listing
    out = np.zeros((n_rows, n_cols), dtype=bool)
    why = np.zeros((n_rows, n_cols), dtype=np.int8)
    code = {r: np.int8(i + 1) for i, r in enumerate(EXIT_REASONS)}
    ref = np.full(n_cols, np.nan)                    # entry reference: close of the entry signal bar
    high = np.full(n_cols, np.nan)                   # anchor: highest close since that bar (inclusive)
    bars = np.zeros(n_cols, dtype=np.int64)          # own rows since that bar
    for t in range(n_rows):
        bar = present[t]
        idle = np.where(bar, 0, idle + 1)
        absent = idle >= STALE_ROWS
        forced = (bar & ~sizeable[t]) | absent
        blocked = cool > 0
        fired: list[np.ndarray] = []
        if block is None:
            leaving = state & (exit_[t] | forced)
        else:
            on = state & bar                         # decided only on a bar of a listing held at the previous row
            bars = np.where(on, bars + 1, bars)
            close = block.close[t]
            high = np.where(on & ~np.isnan(close), np.fmax(high, close), high)
            with np.errstate(invalid="ignore"):
                fired = [_EXITS[rule.kind](rule, block, t, ref, high, bars) & on for rule in block.rules]
            leaving = state & (exit_[t] | forced | np.logical_or.reduce(fired))
        held = state & ~leaving
        entering = ~state & entry[t] & ~exit_[t] & ~blocked & ~forced
        if block is not None:
            entering = entering & block.ref_ok[t]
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
        if block is not None:
            ref = np.where(entering, block.close[t], ref)
            high = np.where(entering, block.close[t], high)
            bars = np.where(entering, 0, bars)
        # the reason: written from the lowest priority up, so the first in EXIT_REASONS order wins
        r = np.where(leaving & absent, code["absent"], np.int8(0))
        r = np.where(leaving & bar & ~sizeable[t], code["volatility_undefined"], r)
        r = np.where(leaving & exit_[t], code["condition"], r)
        for rule, f in reversed(list(zip(block.rules if block is not None else (), fired, strict=True))):
            r = np.where(f, code[rule.kind], r)
        why[t] = r
    return out, why


def _normalized(state: np.ndarray, sizes: np.ndarray, kind: str) -> np.ndarray:
    """Weights of the held listings at every row (module notes); 0 for the others."""
    held = np.where(state & ~np.isnan(sizes), sizes, 0.0)      # a held size is always defined; never a NaN weight
    if kind == "equal_weight":
        count = state.sum(axis=1, keepdims=True)
        return np.where(state, 1.0 / np.maximum(count, 1), 0.0)
    total = held.sum(axis=1, keepdims=True)
    return np.where(total > 1.0, held / np.where(total > 1.0, total, 1.0), held)


def _rebalanced(weights: np.ndarray, state: np.ndarray, index: pd.Index, frequency: str) -> np.ndarray:
    """The weights recomputed on rebalance bars and where the held set changes, held from the previous row elsewhere."""
    if frequency == "D" or len(weights) == 0:
        return weights
    mask = rebalance_mask(index, frequency).to_numpy(dtype=bool)
    out = weights.copy()
    for t in range(1, len(out)):
        if not mask[t] and np.array_equal(state[t], state[t - 1]):
            out[t] = out[t - 1]
    return out


def _evaluated(tree: RuleTree, panels: RawPanels, periods_per_year: float) -> tuple[np.ndarray, np.ndarray]:
    """(weights T x N, exit reasons T x N int8) of a CONCRETE, validated tree (module notes)."""
    if tree.parameters:
        raise ValueError("target_weights takes a concrete tree: substitute the free parameters first")
    if not (isinstance(periods_per_year, int | float) and math.isfinite(periods_per_year) and periods_per_year > 0):
        raise ValueError(f"periods_per_year must be a positive number, got {periods_per_year!r}")
    nodes = [tree.entry] + ([tree.exit] if tree.exit is not None else [])
    ctx = _Ctx(panels, *nodes)
    value, known, _ = _condition(ctx, tree.entry)
    entry = value & known
    block = _Block(ctx, tuple(tree.exits), value, known) if tree.exits else None
    if tree.exit is not None:
        value, known, _ = _condition(ctx, tree.exit)
        exit_ = value & known
    else:
        exit_ = np.zeros_like(entry)
    present = ctx.present
    sizes = _SIZES[tree.sizing.kind](ctx, tree.sizing, periods_per_year)
    sizeable = ~np.isnan(sizes)
    capacity = tree.sizing.max_positions
    state, why = held_state(entry, exit_, present, sizeable, int(tree.position.cooldown_bars),
                            None if capacity is None else int(capacity), _symbol_rank(panels.columns), block)
    weights = _normalized(state, _carry(sizes, present), tree.sizing.kind)
    weights = _rebalanced(weights, state, panels.index, tree.rebalance)
    return weights, why


def target_weights(tree: RuleTree, panels: RawPanels, periods_per_year: float) -> pd.DataFrame:
    """T x N target weights (fraction of equity, long-only, sum <= 1) of a CONCRETE, validated tree over ``panels``
    (module notes), the exits block included (B4.1.4)."""
    weights, _ = _evaluated(tree, panels, periods_per_year)
    return pd.DataFrame(weights, index=panels.index.copy(), columns=panels.columns.copy())


def exit_decisions(tree: RuleTree, panels: RawPanels, periods_per_year: float) -> pd.DataFrame:
    """T x N text: the reason (``EXIT_REASONS``) of every exit DECIDED at the close of each row, "" elsewhere - the same
    evaluation as ``target_weights`` (information: the engine executes the decision at T+1)."""
    _, why = _evaluated(tree, panels, periods_per_year)
    labels = np.array(("", *EXIT_REASONS), dtype=object)
    return pd.DataFrame(labels[why], index=panels.index.copy(), columns=panels.columns.copy())


__all__ = ["EXIT_REASONS", "exit_decisions", "held_state", "target_weights"]
