"""Semantic validation of a rule tree BEFORE execution, free-parameter substitution and the exact warm-up (B4.1.2).

``validate_definition(raw)`` reads the tree (``canonical.read_definition``: schema errors by path) and then checks its
meaning, every node through a static dispatch dict (review H7). Errors and warnings are ``Issue``s addressed by path
(``entry.conditions[1].right.params.period``) with a stable ``code``.

Errors: unknown indicator / output; indicator parameters incomplete or invalid (delegated to the indicator's own
``Params``, booleans refused) at the default AND at every corner of the box of the free parameters used in that call;
unit classes that differ between the two sides of a comparison (``price`` vs ``ratio`` ...); two constants compared;
free parameters undeclared, unused, reserved, of the wrong type or with a range outside what the position accepts;
duplicate exits; VOLATILITY sizing not annualized by the run; limits (nodes, depth, distinct indicator calls, warm-up).

Warnings (structured codes the interpreter surfaces according to the data of the run):

* ``scale_dependent_constant``: a non-ratio quantity compared with a constant other than 0. Not invariant under a
  dividend / split back-adjustment (the level of the past depends on later events; B4.1.0 §10 "Médios": constants in
  price units; also volume constants under a split);
* ``additive_unsafe``: an indicator output whose meaning changes under an additive back-adjustment of continuous futures
  (``additive_safe`` False: ROC, VOLATILITY, BOLLINGER.bandwidth) - "ratios over additively adjusted futures";
* ``additive_dependent``: the two sides do not move together under an additive adjustment (shift c): a price LEVEL
  (moves by c) vs a quantity that does not move (a constant, a price difference such as ATR or MACD), or a level scaled
  by k (moves by k x c) vs a level with another factor (``close > 1.02 x SMA``); same factor on both sides is fine;
* ``no_exit``: no exit condition and no exits block - a position, once entered, is never left.

Warm-up (``tree_warmup``, exposed as ``ValidationReport.warmup``): the number of bars of a listing before every operand
of the part is defined, on a series without missing bars and without undefined ratios: price ``lag``; indicator =
its output warm-up + ``lag``; constant 0; ``>``/``>=``/``<``/``<=`` = max of the sides; crosses = max + 1 (the previous
bar must be defined); and / or / not = max of the children; persist = child + bars - 1. Total = max over entry, exit,
exits block (ATR of an ATR stop) and sizing (its volatility). Before it the three-valued result may still be KNOWN by
absorption (false AND unknown = false) - see ``evaluate``. ``warmup_max``: at the upper bound of every free parameter
(the warm-up of every indicator is non-decreasing in each integer parameter - tested); ``MAX_WARMUP`` applies to it.
"""

from __future__ import annotations

import itertools
import types as types_module
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError as PydanticValidationError

from lmf_quant.strategies.indicators.registry import INDICATORS

from .canonical import definition_hash, read_definition
from .grammar import (
    ANY_NUMBER,
    ATR_MULTIPLE,
    CROSS_OPS,
    EXIT_KINDS,
    FRACTION,
    MAX_ATR_PERIOD,
    MAX_COOLDOWN,
    MAX_DEPTH,
    MAX_INDICATOR_CALLS,
    MAX_LAG,
    MAX_LITERAL_RANGE,
    MAX_NODES,
    MAX_PARAMETERS,
    MAX_PERSIST,
    MAX_POSITIONS,
    MAX_REFS_PER_CALL,
    MAX_TIME_STOP,
    MAX_WARMUP,
    RESERVED_NAMES,
    SCALE_FACTOR,
    TAKE_PROFIT,
    TARGET_VOL,
    WEIGHT,
    IndicatorOperand,
    Interval,
    Issue,
    RuleTree,
    RuleValidationError,
    is_ref,
    join_path,
    read_v1,
    ref_name,
)

Path = tuple[str | int, ...]


@dataclass(frozen=True)
class OperandInfo:
    """What a comparison needs to know about one side."""

    unit: str            # invariance class: price | ratio | volume | price_volume
    additive: str        # shift | invariant | unsafe (behaviour under an additive back-adjustment)
    constant: bool
    zero: bool           # the literal constant 0 (a sign test is invariant under any positive rescaling)
    label: str
    shift_factor: float | str = 1.0     # "shift": moves by shift_factor x c (a scaled level moves by k x c)


@dataclass(frozen=True)
class ValidationReport:
    tree: RuleTree | None
    errors: tuple[Issue, ...]
    warnings: tuple[Issue, ...]
    warmup: int | None = None                       # whole tree, free parameters at their defaults
    warmup_max: int | None = None                   # whole tree, free parameters at their upper bounds
    warmup_parts: Mapping[str, int] | None = None   # entry / exit / exits / sizing / total, at the defaults
    definition_hash: str | None = None
    indicator_calls: int | None = None              # distinct indicator calls, free parameters unresolved (a bound)

    @property
    def ok(self) -> bool:
        return not self.errors


class _Ctx:
    def __init__(self, tree: RuleTree):
        self.tree = tree
        self.errors: list[Issue] = []
        self.warnings: list[Issue] = []
        self.used: set[str] = set()
        self.nodes = 0

    def error(self, path: Path, code: str, message: str) -> None:
        issue = Issue(join_path(path), code, message)
        if issue not in self.errors:
            self.errors.append(issue)

    def warn(self, path: Path, code: str, message: str) -> None:
        issue = Issue(join_path(path), code, message)
        if issue not in self.warnings:
            self.warnings.append(issue)

    def use(self, path: Path, ref: str, kind: str, interval: Interval | None) -> None:
        """A free parameter in a numeric position: declared, of the right type, its whole range accepted there."""
        name = ref_name(ref)
        p = self.tree.parameters.get(name)
        if p is None:
            self.error(path, "param_undeclared", f"free parameter ${name} is not declared in 'parameters'")
            return
        self.used.add(name)
        if kind == "int" and p.type != "int":
            self.error(path, "param_type", f"${name} is a {p.type} parameter; this position takes an integer")
        if interval is not None and not (interval.contains(p.min) and interval.contains(p.max)):
            self.error(path, "param_bounds", f"${name} ranges over [{p.min!r}, {p.max!r}]; this position accepts "
                                             f"{interval.text()}")


def _slot_int(ctx: _Ctx, path: Path, value: int | str, lo: int, hi: int) -> None:
    if is_ref(value):
        ctx.use(path, value, "int", Interval(lo, hi))


def _slot_num(ctx: _Ctx, path: Path, value: float | str, interval: Interval) -> None:
    if is_ref(value):
        ctx.use(path, value, "number", interval)


def _assignments(ctx: _Ctx, names: list[str]) -> list[dict[str, Any]]:
    """The defaults, then every corner of the box of ``names`` (declared ones only)."""
    params = ctx.tree.parameters
    names = [n for n in dict.fromkeys(names) if n in params]
    out = [{n: params[n].default for n in names}]
    for corner in itertools.product(*[(params[n].min, params[n].max) for n in names]):
        a = dict(zip(names, corner, strict=True))
        if a not in out:
            out.append(a)
    return out


def _annotation_args(annotation) -> tuple[set[type], list]:
    """(plain types, literal values) an indicator field annotation admits (``X | None`` and ``Literal[...]``
    flattened)."""
    types: set[type] = set()
    literals: list = []
    stack = [annotation]
    while stack:
        a = stack.pop()
        origin = typing.get_origin(a)
        if origin is Literal:
            literals.extend(typing.get_args(a))
        elif origin in (typing.Union, types_module.UnionType):
            stack.extend(typing.get_args(a))
        elif isinstance(a, type):
            types.add(a)
    return types, literals


def _slot_types(ctx: _Ctx, path: Path, spec, given: Mapping[str, Any]) -> bool:
    """Strict type of every free parameter used in an indicator call against the field it feeds (audit M2b): a float
    parameter only in a field that takes a real; an int parameter in a ``Literal`` field only when EVERY value of its
    range is one of the literals (the corners alone would not prove it)."""
    ok = True
    for k, v in given.items():
        f = spec.Params.model_fields.get(k)
        if not is_ref(v) or f is None:
            continue
        p = ctx.tree.parameters[ref_name(v)]
        plain, literals = _annotation_args(f.annotation)
        if p.type == "float" and float not in plain:
            ctx.error((*path, k), "param_type", f"{v} is a float parameter; {spec.code}.{k} takes "
                                                f"{'one of ' + repr(literals) if literals else 'an integer'}")
            ok = False
        elif p.type == "int" and literals and int not in plain:
            if p.max - p.min > MAX_LITERAL_RANGE or any(x not in literals for x in range(p.min, p.max + 1)):
                ctx.error((*path, k), "param_bounds", f"{v} ranges over [{p.min}, {p.max}]; {spec.code}.{k} accepts "
                                                      f"only {literals}")
                ok = False
    return ok


def _params_errors(ctx: _Ctx, path: Path, spec, given: Mapping[str, Any]) -> bool:
    """Validate ``given`` (values or ``$refs``) against the indicator's ``Params`` at the defaults and at every corner
    of the free parameters it uses. True when valid everywhere."""
    names = [ref_name(v) for v in given.values() if is_ref(v)]
    if len(set(names)) > MAX_REFS_PER_CALL:
        ctx.error(path, "limit_refs", f"at most {MAX_REFS_PER_CALL} free parameters in one indicator call")
        return False
    if any(n not in ctx.tree.parameters for n in names):
        return False                                         # reported as param_undeclared
    if not _slot_types(ctx, path, spec, given):
        return False
    ok = True
    for a in _assignments(ctx, names):
        concrete = {k: (a[ref_name(v)] if is_ref(v) else v) for k, v in given.items()}
        try:
            spec.parse(concrete)
        except (PydanticValidationError, ValueError, TypeError) as exc:
            ok = False
            where = f"with {', '.join(f'${n}={v!r}' for n, v in a.items())}: " if a else ""
            errors = exc.errors(include_url=False) if isinstance(exc, PydanticValidationError) else [
                {"loc": (), "msg": str(exc)}]
            for e in errors:
                loc = [x for x in e["loc"] if isinstance(x, str)]
                msg = str(e["msg"]).removeprefix("Value error, ")
                ctx.error((*path, *loc[:1]), "invalid_params", f"{spec.code}: {where}{msg}")
            break
    return ok


# --- operands ---------------------------------------------------------------------------------------------------------


def _check_indicator(ctx: _Ctx, path: Path, op: IndicatorOperand) -> OperandInfo | None:
    ctx.nodes += 1
    _slot_int(ctx, (*path, "lag"), op.lag, 0, MAX_LAG)
    for k, v in op.params.items():
        if is_ref(v):
            ctx.use((*path, "params", k), v, "number", None)
    spec = INDICATORS.get(op.code)
    if spec is None:
        ctx.error((*path, "code"), "unknown_indicator",
                  f"unknown indicator {op.code!r}; available: {', '.join(sorted(INDICATORS))}")
        return None
    info = None
    if op.output not in spec.outputs:
        ctx.error((*path, "output"), "unknown_output",
                  f"{op.code} has no output {op.output!r}; outputs: {', '.join(spec.outputs)}")
    else:
        info = OperandInfo(spec.invariance[op.output], spec.additive[op.output], False, False, f"{op.code}.{op.output}")
        if spec.additive[op.output] == "unsafe":
            ctx.warn(path, "additive_unsafe", f"{op.code}.{op.output} is built from price ratios: its meaning changes "
                                              "over continuous futures adjusted additively")
        if op.output in spec.history_dependent:
            ctx.warn(path, "history_dependent", f"{op.code}.{op.output}: its LEVEL depends on how much history was "
                                                "loaded before the bar (it accumulates from the first bar and restarts "
                                                "after a missing bar), not only on the data at the bar")
    missing = [f for f in spec.Params.model_fields if f not in op.params]
    if missing:
        ctx.error((*path, "params"), "missing_params",
                  f"{op.code}: missing parameter(s) {', '.join(missing)} - every parameter is written in the tree "
                  "(a tree never relies on a library default)")
    _params_errors(ctx, (*path, "params"), spec, op.params)
    return info


def _check_price(ctx: _Ctx, path: Path, op) -> OperandInfo:
    ctx.nodes += 1
    _slot_int(ctx, (*path, "lag"), op.lag, 0, MAX_LAG)
    if op.field == "volume":
        return OperandInfo("volume", "invariant", False, False, "volume")
    return OperandInfo("price", "shift", False, False, op.field)


def _check_constant(ctx: _Ctx, path: Path, op) -> OperandInfo:
    ctx.nodes += 1
    _slot_num(ctx, (*path, "value"), op.value, ANY_NUMBER)
    zero = not is_ref(op.value) and op.value == 0
    return OperandInfo(op.unit, "invariant", True, zero, f"constant ({op.unit})")


def _check_scaled(ctx: _Ctx, path: Path, op) -> OperandInfo | None:
    ctx.nodes += 1
    _slot_num(ctx, (*path, "factor"), op.factor, SCALE_FACTOR)
    inner = _OPERAND_CHECKS[op.operand.kind](ctx, (*path, "operand"), op.operand)
    if inner is None:
        return None
    # unit class preserved (a dimensionless factor); a scaled LEVEL moves by factor x c under an additive adjustment
    return OperandInfo(inner.unit, inner.additive, False, False, f"{op.factor} x {inner.label}", op.factor)


_OPERAND_CHECKS = {
    "indicator": _check_indicator,
    "price": _check_price,
    "constant": _check_constant,
    "scaled": _check_scaled,
}


def _check_operand(ctx: _Ctx, path: Path, op) -> OperandInfo | None:
    return _OPERAND_CHECKS[op.kind](ctx, path, op)


# --- conditions -------------------------------------------------------------------------------------------------------


def _check_compare(ctx: _Ctx, path: Path, node, depth: int) -> None:
    left = _check_operand(ctx, (*path, "left"), node.left)
    right = _check_operand(ctx, (*path, "right"), node.right)
    if left is None or right is None:
        return
    if left.constant and right.constant:
        ctx.error(path, "constant_comparison", "both sides are constants: the comparison never depends on the data")
        return
    if left.unit != right.unit:
        ctx.error(path, "unit_mismatch", f"left is {left.label} ({left.unit}), right is {right.label} ({right.unit}): "
                                         "only operands of the same unit class are comparable")
        return
    if node.left == node.right:
        ctx.warn(path, "degenerate_condition", f"both sides are the same operand: '{node.op}' is "
                                               f"{'true wherever known' if node.op in ('>=', '<=') else 'never true'}")
    const, other = (left, right) if left.constant else ((right, left) if right.constant else (None, None))
    if const is not None and not const.zero and other.unit != "ratio":
        ctx.warn(path, "scale_dependent_constant",
                 f"{other.label} ({other.unit}) compared with a constant: not invariant under a back-adjustment by "
                 "dividends or splits (the past level depends on later events)")
    if "unsafe" not in (left.additive, right.additive) and not _additive_invariant(left, right):
        ctx.warn(path, "additive_dependent", f"{left.label} vs {right.label}: the two sides do not move together "
                                             "under an additive futures adjustment (a price level vs a quantity that "
                                             "does not shift, or a level scaled by a different factor)")


def _additive_invariant(a: OperandInfo, b: OperandInfo) -> bool:
    """Under an additive shift c of every price: both sides unchanged, or both moved by the same amount (two levels
    with the same scale factor - a literal factor or the same ``$parameter``)."""
    if a.additive == b.additive == "invariant":
        return True
    return a.additive == b.additive == "shift" and a.shift_factor == b.shift_factor


def _check_and(ctx: _Ctx, path: Path, node, depth: int) -> None:
    for i, child in enumerate(node.conditions):
        _check_condition(ctx, (*path, "conditions", i), child, depth + 1)


def _check_or(ctx: _Ctx, path: Path, node, depth: int) -> None:
    for i, child in enumerate(node.conditions):
        _check_condition(ctx, (*path, "conditions", i), child, depth + 1)


def _check_not(ctx: _Ctx, path: Path, node, depth: int) -> None:
    _check_condition(ctx, (*path, "condition"), node.condition, depth + 1)


def _check_persist(ctx: _Ctx, path: Path, node, depth: int) -> None:
    _slot_int(ctx, (*path, "bars"), node.bars, 1, MAX_PERSIST)
    _check_condition(ctx, (*path, "condition"), node.condition, depth + 1)


_CONDITION_CHECKS = {
    "compare": _check_compare,
    "and": _check_and,
    "or": _check_or,
    "not": _check_not,
    "persist": _check_persist,
}


def _check_condition(ctx: _Ctx, path: Path, node, depth: int) -> None:
    ctx.nodes += 1
    if depth > MAX_DEPTH:
        ctx.error(path, "limit_depth", f"conditions are nested deeper than {MAX_DEPTH} levels")
        return
    _CONDITION_CHECKS[node.kind](ctx, path, node, depth)


# --- exits block and sizing -------------------------------------------------------------------------------------------


def _check_stop_loss(ctx: _Ctx, path: Path, node) -> None:
    _slot_num(ctx, (*path, "fraction"), node.fraction, FRACTION)


def _check_trailing_stop(ctx: _Ctx, path: Path, node) -> None:
    _slot_num(ctx, (*path, "fraction"), node.fraction, FRACTION)


def _check_atr_stop(ctx: _Ctx, path: Path, node) -> None:
    _slot_int(ctx, (*path, "period"), node.period, 1, MAX_ATR_PERIOD)
    _slot_num(ctx, (*path, "multiple"), node.multiple, ATR_MULTIPLE)
    _params_errors(ctx, path, INDICATORS["ATR"], {"period": node.period})      # the ATR's own bounds, at path.period


def _check_take_profit(ctx: _Ctx, path: Path, node) -> None:
    _slot_num(ctx, (*path, "fraction"), node.fraction, TAKE_PROFIT)


def _check_time_stop(ctx: _Ctx, path: Path, node) -> None:
    _slot_int(ctx, (*path, "bars"), node.bars, 1, MAX_TIME_STOP)


def _check_reversal(ctx: _Ctx, path: Path, node) -> None:
    return None


_EXIT_CHECKS = {
    "stop_loss": _check_stop_loss,
    "atr_stop": _check_atr_stop,
    "trailing_stop": _check_trailing_stop,
    "take_profit": _check_take_profit,
    "time_stop": _check_time_stop,
    "reversal": _check_reversal,
}


def _check_equal_weight(ctx: _Ctx, path: Path, node) -> None:
    _slot_int(ctx, (*path, "max_positions"), node.max_positions, 1, MAX_POSITIONS)


def _check_fixed_fraction(ctx: _Ctx, path: Path, node) -> None:
    _slot_num(ctx, (*path, "fraction"), node.fraction, WEIGHT)
    _slot_int(ctx, (*path, "max_positions"), node.max_positions, 1, MAX_POSITIONS)


def _check_volatility_scaled(ctx: _Ctx, path: Path, node) -> None:
    _slot_num(ctx, (*path, "target"), node.target, TARGET_VOL)
    _slot_int(ctx, (*path, "max_positions"), node.max_positions, 1, MAX_POSITIONS)
    _slot_num(ctx, (*path, "max_weight"), node.max_weight, WEIGHT)
    vol = node.volatility
    _check_indicator(ctx, (*path, "volatility"), vol)
    if vol.code != "VOLATILITY":
        ctx.error((*path, "volatility", "code"), "sizing_volatility",
                  "volatility sizing reads the VOLATILITY indicator (per-bar return volatility)")
    elif "periods_per_year" in vol.params and vol.params["periods_per_year"] is not None:
        ctx.error((*path, "volatility", "params", "periods_per_year"), "sizing_volatility",
                  "periods_per_year must be null: the interpreter annualizes with the run's calendar (252 for "
                  "exchanges, 365 for crypto / mixed), never with a number written in the tree")


_SIZING_CHECKS = {
    "equal_weight": _check_equal_weight,
    "fixed_fraction": _check_fixed_fraction,
    "volatility_scaled": _check_volatility_scaled,
}


def _check_tree(ctx: _Ctx) -> None:
    tree = ctx.tree
    ctx.nodes += 1 + len(tree.parameters) + 1 + len(tree.exits) + 1        # root, parameters, position, exits, sizing
    if len(tree.parameters) > MAX_PARAMETERS:
        ctx.error(("parameters",), "limit_parameters", f"at most {MAX_PARAMETERS} free parameters")
    for name in tree.parameters:
        if name in RESERVED_NAMES:
            ctx.error(("parameters", name), "param_reserved", f"'{name}' is a reserved name")
    _check_condition(ctx, ("entry",), tree.entry, 1)
    if tree.exit is not None:
        _check_condition(ctx, ("exit",), tree.exit, 1)
    _slot_int(ctx, ("position", "cooldown_bars"), tree.position.cooldown_bars, 0, MAX_COOLDOWN)
    seen: set[str] = set()
    last = -1
    for i, rule in enumerate(tree.exits):
        rank = EXIT_KINDS.index(rule.kind)
        if rule.kind in seen:
            ctx.error(("exits", i), "duplicate_exit", f"a second '{rule.kind}' exit (each kind at most once)")
        elif rank < last:
            ctx.error(("exits", i), "exits_order", f"'{rule.kind}' is written after '{EXIT_KINDS[last]}': the exits "
                                                   f"block follows the order {', '.join(EXIT_KINDS)} (one spelling, "
                                                   "one hash)")
        seen.add(rule.kind)
        last = max(last, rank)
        _EXIT_CHECKS[rule.kind](ctx, ("exits", i), rule)
    if tree.exit is None and not tree.exits:
        ctx.warn(("exit",), "no_exit", "no exit condition and no exits block: a position, once entered, is never left")
    if tree.exit is not None and tree.exit == tree.entry:
        ctx.warn(("exit",), "entry_equals_exit", "the exit is the entry condition: the exit wins every bar where both "
                                                 "are true, so the tree is never long")
    _SIZING_CHECKS[tree.sizing.kind](ctx, ("sizing",), tree.sizing)
    for name in tree.parameters:
        if name not in ctx.used:
            ctx.error(("parameters", name), "param_unused", f"free parameter ${name} is declared but never used")
    if ctx.nodes > MAX_NODES:
        ctx.error((), "limit_nodes", f"the tree has {ctx.nodes} nodes (at most {MAX_NODES})")


# --- free-parameter substitution --------------------------------------------------------------------------------------


def _replace(value: Any, values: Mapping[str, Any]) -> Any:
    if isinstance(value, Mapping):
        return {k: _replace(v, values) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_replace(v, values) for v in value]
    if is_ref(value):
        v = values[ref_name(value)]
        # an integral real is written as an integer (the canonical spelling; what indicator params require)
        return int(v) if isinstance(v, float) and v.is_integer() and abs(v) < 2.0 ** 53 else v
    return value


def check_assignment(tree: RuleTree, assignment: Mapping[str, Any] | None) -> dict[str, int | float]:
    """Every free parameter's value: its default, overridden by ``assignment`` (bare names), type- and range-checked."""
    values: dict[str, int | float] = {n: p.default for n, p in tree.parameters.items()}
    issues = []
    for name, v in (assignment or {}).items():
        p = tree.parameters.get(name) if isinstance(name, str) else None
        path = join_path(("parameters", str(name)))
        if p is None:
            issues.append(Issue(path, "assignment_unknown", f"no free parameter named {name!r}"))
            continue
        if isinstance(v, bool) or not isinstance(v, int | float) or (p.type == "int" and not isinstance(v, int)):
            issues.append(Issue(path, "assignment_type", f"${name} is a {p.type} parameter, got {v!r}"))
            continue
        if not (p.min <= v <= p.max) or v != v:
            issues.append(Issue(path, "assignment_bounds", f"${name} must be in [{p.min!r}, {p.max!r}], got {v!r}"))
            continue
        values[name] = int(v) if p.type == "int" else float(v)
    if issues:
        raise RuleValidationError(issues)
    return values


def substitute(tree: RuleTree, assignment: Mapping[str, Any] | None = None) -> RuleTree:
    """The tree with every ``"$name"`` replaced by its value (defaults overridden by ``assignment``) and no parameters
    declared: a concrete tree of the same grammar version."""
    values = check_assignment(tree, assignment)
    data = tree.model_dump(mode="python")
    data = {k: (_replace(v, values) if k != "parameters" else {}) for k, v in data.items()}
    return read_v1(data)


# --- warm-up (of a concrete tree: no free parameter left) -------------------------------------------------------------


def _w_indicator(op) -> int:
    return INDICATORS[op.code].output_warmups(op.params)[op.output] + op.lag


def _w_price(op) -> int:
    return op.lag


def _w_constant(op) -> int:
    return 0


def _w_scaled(op) -> int:
    return _WARMUP_OPERANDS[op.operand.kind](op.operand)


_WARMUP_OPERANDS = {
    "indicator": _w_indicator,
    "price": _w_price,
    "constant": _w_constant,
    "scaled": _w_scaled,
}


def _w_compare(node) -> int:
    w = max(_WARMUP_OPERANDS[node.left.kind](node.left), _WARMUP_OPERANDS[node.right.kind](node.right))
    return w + 1 if node.op in CROSS_OPS else w


def _w_and(node) -> int:
    return max(condition_warmup(c) for c in node.conditions)


def _w_or(node) -> int:
    return max(condition_warmup(c) for c in node.conditions)


def _w_not(node) -> int:
    return condition_warmup(node.condition)


def _w_persist(node) -> int:
    return condition_warmup(node.condition) + node.bars - 1


_WARMUP_CONDITIONS = {
    "compare": _w_compare,
    "and": _w_and,
    "or": _w_or,
    "not": _w_not,
    "persist": _w_persist,
}


def condition_warmup(node) -> int:
    """Bars before every operand of a CONCRETE condition is defined (module notes)."""
    return _WARMUP_CONDITIONS[node.kind](node)


def _concrete(tree: RuleTree) -> None:
    if tree.parameters:
        raise ValueError("the warm-up is defined on a concrete tree: substitute the free parameters first")


def tree_warmup(tree: RuleTree) -> dict[str, int]:
    """``{entry, exit, exits, sizing, total}`` of a concrete tree (module notes)."""
    _concrete(tree)
    parts = {"entry": condition_warmup(tree.entry),
             "exit": condition_warmup(tree.exit) if tree.exit is not None else 0,
             "exits": max([INDICATORS["ATR"].warmup({"period": r.period}) for r in tree.exits if r.kind == "atr_stop"],
                          default=0),
             "sizing": (_w_indicator(tree.sizing.volatility) if tree.sizing.kind == "volatility_scaled" else 0)}
    parts["total"] = max(parts.values())
    return parts


def _calls_condition(node, out: set) -> None:
    """Distinct (code, params) keys, ``$references`` UNRESOLVED: substituting can only merge two keys, never split one,
    so the count bounds the distinct calls of EVERY assignment (audit M2a)."""
    if node.kind == "compare":
        for side in (node.left, node.right):
            op = side.operand if side.kind == "scaled" else side
            if op.kind == "indicator":
                out.add((op.code, tuple(sorted(op.params.items()))))
    elif node.kind in ("and", "or"):
        for c in node.conditions:
            _calls_condition(c, out)
    else:
        _calls_condition(node.condition, out)


def indicator_calls(tree: RuleTree) -> set[tuple[str, tuple]]:
    """Distinct indicator calls (code, parameters) of a tree, free parameters unresolved (an upper bound over every
    assignment; the exact count for a concrete tree)."""
    out: set = set()
    _calls_condition(tree.entry, out)
    if tree.exit is not None:
        _calls_condition(tree.exit, out)
    for r in tree.exits:
        if r.kind == "atr_stop":
            out.add(("ATR", (("period", r.period),)))
    if tree.sizing.kind == "volatility_scaled":
        out.add((tree.sizing.volatility.code, tuple(sorted(tree.sizing.volatility.params.items()))))
    return out


# --- entry points -----------------------------------------------------------------------------------------------------


def validate_definition(raw: Mapping[str, Any] | RuleTree) -> ValidationReport:
    """Read and validate a tree; never raises for an invalid tree (the report holds the errors)."""
    try:
        tree = read_definition(raw)
    except RuleValidationError as exc:
        return ValidationReport(None, exc.issues, ())
    ctx = _Ctx(tree)
    _check_tree(ctx)
    calls = len(indicator_calls(tree))
    if calls > MAX_INDICATOR_CALLS:
        ctx.error((), "limit_indicators", f"{calls} distinct indicator calls (at most {MAX_INDICATOR_CALLS}, counted "
                                          "with free parameters unresolved: a bound for every assignment)")
    if ctx.errors:
        return ValidationReport(tree, tuple(ctx.errors), tuple(ctx.warnings))
    try:
        parts = tree_warmup(substitute(tree))
        w_max = tree_warmup(substitute(tree, {n: p.max for n, p in tree.parameters.items()}))["total"]
    except RuleValidationError as exc:                      # defensive: the report holds it, never raised
        return ValidationReport(tree, exc.issues, tuple(ctx.warnings))
    if w_max > MAX_WARMUP:
        ctx.error((), "limit_warmup", f"the tree needs {w_max} bars of warm-up at the upper bounds of its free "
                                      f"parameters (at most {MAX_WARMUP})")
    return ValidationReport(tree, tuple(ctx.errors), tuple(ctx.warnings), parts["total"], w_max, parts,
                            definition_hash(tree), calls)


def require_valid(raw: Mapping[str, Any] | RuleTree) -> ValidationReport:
    """``validate_definition`` that raises ``RuleValidationError`` (every error, by path) when the tree is invalid."""
    report = validate_definition(raw)
    if report.errors:
        raise RuleValidationError(report.errors)
    return report


__all__ = ["OperandInfo", "ValidationReport", "check_assignment", "condition_warmup", "indicator_calls",
           "require_valid", "substitute", "tree_warmup", "validate_definition"]
