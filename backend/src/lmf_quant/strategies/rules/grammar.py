"""Rule grammar, version 1 (B4.1.2): closed, frozen pydantic models of a strategy rule tree.

A tree is plain JSON (it travels in ``config.parameters`` of the future RULE_BUILDER run). Every node is an object with
a ``kind`` discriminator (``type`` for a free parameter); models are closed (``extra="forbid"``) and frozen.

NO DEFAULTS (review H5). Every field of every node is required - a nullable field (``exit``, ``max_positions``) must be
written as ``null``. The reader never injects a value, so the canonical text of a tree (``canonical``) is a pure
function of what its author wrote. Indicator parameters must also be complete (``validate``): a tree never relies on a
default of the indicator library either. An editor may pre-fill defaults when a tree is AUTHORED; a reader never does.
Every choice that a later phase must implement is written as an explicit field even when v1 allows a single value
(``side: "long"``, ``on_conflict: "exit"``, the ``reference`` / ``trigger`` / ``anchor`` / ``atr`` of the exits, the
``basis`` / ``when_undefined`` / ``selection`` of the sizing), so a future value is an additive change, never v2.

Numbers: integers are Python ``int`` (never ``bool``, never a numpy integer), real numbers are finite floats (an
integer is accepted where a real is expected). Inside indicator ``params`` an integral value must be written as an
integer (``2``, not ``2.0``): the canonical text writes both alike, so a refused ``period: 20.0`` could otherwise share
the text of the valid ``period: 20``. A free parameter is referenced as the string ``"$name"`` wherever a number is
accepted (indicator parameters, constants, scale factors, lags, persistence, cooldown, exits, sizing). The only
arithmetic is the ``scaled`` operand (operand x positive dimensionless factor).

Frozen (H5): the JSON schema of every node, the limits and intervals below and the parameters of every indicator are
pinned literally (tests/unit/test_rules_freeze.py); changing any of them needs a new grammar version.

Structural limits (``MAX_*``) bound the cost of parsing, validating and evaluating a tree; the raw JSON is pre-scanned
iteratively before pydantic sees it, so a hostile nesting cannot exhaust the recursion limit.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainValidator,
    StringConstraints,
    WithJsonSchema,
    field_validator,
    model_validator,
)
from pydantic import ValidationError as PydanticValidationError

from lmf_quant.core.errors import ValidationError

GRAMMAR_VERSION = 1

PRICE_FIELDS = ("open", "high", "low", "close", "volume")
UNIT_CLASSES = ("price", "ratio", "volume", "price_volume")
ORDER_OPS = (">", ">=", "<", "<=")
CROSS_OPS = ("crosses_above", "crosses_below")
COMPARISON_OPS = ORDER_OPS + CROSS_OPS
REBALANCE_FREQUENCIES = ("D", "W", "M", "Q")          # the values of strategies.helpers.RebalanceFreq
# the exits block is written in this order (one exit per kind); it is also the priority of the recorded exit reason
EXIT_KINDS = ("stop_loss", "atr_stop", "trailing_stop", "take_profit", "time_stop", "reversal")

# --- limits (frozen with grammar v1: pinned in tests/unit/test_rules_freeze.py) ---------------------------------------
MAX_NODES = 256                # model nodes of the whole tree (conditions, operands, exits, sizing, parameters, root)
MAX_DEPTH = 16                 # nesting of conditions (the root condition is depth 1)
MAX_GROUP = 64                 # children of one and / or
MAX_PARAMETERS = 16            # free parameters
MAX_REFS_PER_CALL = 4          # free parameters in one indicator call (its parameter box is checked at every corner)
MAX_INDICATOR_CALLS = 32       # distinct indicator calls, references unresolved (a bound for EVERY assignment)
MAX_LAG = 1000                 # bars
MAX_PERSIST = 1000             # bars
MAX_COOLDOWN = 1000            # bars
MAX_TIME_STOP = 10_000         # bars
MAX_ATR_PERIOD = 10_000        # bars (the ATR parameters bound it further)
MAX_POSITIONS = 10_000         # sizing.max_positions
MAX_WARMUP = 5000              # bars before the whole tree can be defined (at the upper bounds of the free parameters)
MAX_LITERAL_RANGE = 1000       # an int parameter in a Literal slot: every value of its range is checked (at most)
MAX_RAW_DEPTH = 2 * MAX_DEPTH + 12     # JSON nesting accepted by the pre-scan
MAX_RAW_CONTAINERS = 4 * MAX_NODES     # JSON objects + arrays accepted by the pre-scan
MAX_RAW_WIDTH = 4 * MAX_GROUP          # entries of one JSON object / array accepted by the pre-scan
MAX_RAW_TEXT = 256                     # characters of any key or string accepted by the pre-scan
MAX_TEXT = 64                          # characters of a string value of an indicator parameter / code
MAX_MESSAGE = 300                      # characters of an issue message / path (longer ones are cut)

NAME_PATTERN = r"^[a-z][a-z0-9_]{0,31}$"
REF_PATTERN = r"^\$[a-z][a-z0-9_]{0,31}$"
CODE_PATTERN = r"^[A-Z][A-Z0-9]*(_[A-Z0-9]+)*$"
_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
_REF = re.compile(r"\$[a-z][a-z0-9_]{0,31}")          # used with fullmatch: no "$" anchor (it accepts a final newline)

# Free parameters are addressed by the grids of sensitivity / walk-forward as "$name" (review H6, decided in B4.1.2), a
# key no strategy schema field can have: no parameter name needs reserving. Final and pinned.
RESERVED_NAMES: frozenset[str] = frozenset()


# --- issues -----------------------------------------------------------------------------------------------------------


def _cut(text: str) -> str:
    return text if len(text) <= MAX_MESSAGE else text[:MAX_MESSAGE - 3] + "..."


@dataclass(frozen=True)
class Issue:
    """A validation error or warning: ``path`` addresses the node in the JSON (``entry.conditions[1].right``; "" is the
    root), ``code`` is stable and machine-readable, ``message`` is for people. Path and message are cut at
    ``MAX_MESSAGE`` characters."""

    path: str
    code: str
    message: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", _cut(str(self.path)))
        object.__setattr__(self, "message", _cut(str(self.message)))

    def as_dict(self) -> dict[str, str]:
        return {"path": self.path, "code": self.code, "message": self.message}


class RuleValidationError(ValidationError):
    """A rule tree that cannot be read or is semantically invalid. ``issues``: every error, by path."""

    def __init__(self, issues: list[Issue] | tuple[Issue, ...]):
        self.issues = tuple(issues)
        shown = "; ".join(f"{i.path or '<root>'}: {i.message}" for i in self.issues[:10])
        more = len(self.issues) - 10
        super().__init__(f"Invalid rule tree: {shown}" + (f" (and {more} more)" if more > 0 else ""))

    def __reduce__(self):
        return type(self), (list(self.issues),)

    def payload(self) -> dict:
        return {"error_type": type(self).__name__, "rule_errors": [i.as_dict() for i in self.issues]}


def join_path(path: tuple[str | int, ...]) -> str:
    out = ""
    for p in path:
        out += f"[{p}]" if isinstance(p, int) else (f".{p}" if out else str(p))
    return out


def issues_from_pydantic(exc: PydanticValidationError, raw: Any, prefix: tuple[str | int, ...] = ()) -> list[Issue]:
    """Pydantic errors re-addressed by the path in the JSON: discriminator tags and union member labels (which pydantic
    puts in ``loc``) are dropped by walking ``raw`` alongside; a missing field is addressed by its name. One issue per
    path and message."""
    out: list[Issue] = []
    seen: set[tuple[str, str]] = set()
    for e in exc.errors(include_url=False):
        path, node, loc = list(prefix), raw, list(e["loc"])
        for k, el in enumerate(loc):
            if isinstance(node, Mapping) and isinstance(el, str) and el in node:
                path.append(el)
                node = node[el]
            elif isinstance(node, list | tuple) and isinstance(el, int) and 0 <= el < len(node):
                path.append(el)
                node = node[el]
            elif e["type"] == "missing" and k == len(loc) - 1 and isinstance(el, str):
                path.append(el)
        msg = str(e["msg"])
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, "):]
        key = (join_path(tuple(path)), msg)
        if key not in seen:
            seen.add(key)
            out.append(Issue(key[0], f"schema.{e['type']}", msg))
    # a group whose children all failed is also reported "too short" by pydantic: keep only the children's errors
    return [i for i in out if not (i.code == "schema.too_short"
                                   and any(o.path.startswith(i.path + "[") for o in out))]


# --- scalar types (no silent coercion) --------------------------------------------------------------------------------


def is_ref(value: Any) -> bool:
    """True for a free-parameter reference ``"$name"``."""
    return isinstance(value, str) and _REF.fullmatch(value) is not None


def ref_name(value: str) -> str:
    return value[1:]


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{what} is required, got {type(value).__name__}")
    try:
        out = float(value)
    except OverflowError:                       # a JSON integer of 309+ digits
        raise ValueError("must be a finite number") from None
    if not math.isfinite(out):
        raise ValueError("must be a finite number")
    return out


def _strict_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"an integer is required, got {type(value).__name__}")
    return int(value)


def _strict_float(value: Any) -> float:
    return _number(value, "a number")


def _strict_bool(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"true or false is required, got {type(value).__name__}")
    return bool(value)


def _ref_or_raise(value: str) -> str:
    if not _REF.fullmatch(value):
        raise ValueError("a free parameter is referenced as '$name' (lower_snake, at most 32 characters)")
    return str(value)


_REF_SCHEMA = {"type": "string", "pattern": REF_PATTERN}


def int_or_ref(lo: int, hi: int, *, nullable: bool = False):
    """Type of an integer slot: an integer in [lo, hi], a ``"$parameter"`` (its range is checked by ``validate``), or
    null when ``nullable``."""

    def check(value: Any) -> int | str | None:
        if value is None and nullable:
            return None
        if isinstance(value, str):
            return _ref_or_raise(value)
        v = _strict_int(value)
        if not lo <= v <= hi:
            raise ValueError(f"must be between {lo} and {hi}, got {v}")
        return v

    schema = {"anyOf": [{"type": "integer", "minimum": lo, "maximum": hi}, _REF_SCHEMA]
              + ([{"type": "null"}] if nullable else [])}
    return Annotated[int | str | None if nullable else int | str, PlainValidator(check), WithJsonSchema(schema)]


@dataclass(frozen=True)
class Interval:
    """Range of a real-valued slot; ``lo_open`` / ``hi_open``: the bound itself is excluded. None: unbounded."""

    lo: float | None
    hi: float | None
    lo_open: bool = False
    hi_open: bool = False

    def contains(self, v: float) -> bool:
        if self.lo is not None and (v < self.lo or (self.lo_open and v == self.lo)):
            return False
        return not (self.hi is not None and (v > self.hi or (self.hi_open and v == self.hi)))

    def text(self) -> str:
        lo = "-inf" if self.lo is None else f"{self.lo:g}"
        hi = "inf" if self.hi is None else f"{self.hi:g}"
        left = "(" if self.lo_open or self.lo is None else "["
        right = ")" if self.hi_open or self.hi is None else "]"
        return f"{left}{lo}, {hi}{right}"

    def schema(self) -> dict:
        out: dict[str, Any] = {"type": "number"}
        if self.lo is not None:
            out["exclusiveMinimum" if self.lo_open else "minimum"] = self.lo
        if self.hi is not None:
            out["exclusiveMaximum" if self.hi_open else "maximum"] = self.hi
        return out


ANY_NUMBER = Interval(None, None)
FRACTION = Interval(0.0, 1.0, lo_open=True, hi_open=True)          # stop / trailing distance: 0 < f < 1
WEIGHT = Interval(0.0, 1.0, lo_open=True)                          # 0 < w <= 1
TAKE_PROFIT = Interval(0.0, 10.0, lo_open=True)                    # 0 < f <= 10 (+1000 %)
ATR_MULTIPLE = Interval(0.0, 50.0, lo_open=True)
TARGET_VOL = Interval(0.0, 5.0, lo_open=True)                      # annualized
SCALE_FACTOR = Interval(0.0, 1000.0, lo_open=True)                 # scaled operand: 0 < factor <= 1000


def num_or_ref(interval: Interval):
    """Type of a real slot: a finite real in ``interval`` or a ``"$parameter"``."""

    def check(value: Any) -> float | str:
        if isinstance(value, str):
            return _ref_or_raise(value)
        v = _number(value, "a number or a '$parameter'")
        if not interval.contains(v):
            raise ValueError(f"must be in {interval.text()}, got {v!r}")
        return v

    return Annotated[float | str, PlainValidator(check), WithJsonSchema({"anyOf": [interval.schema(), _REF_SCHEMA]})]


def _scalar(value: Any) -> int | float | str | None:
    """Value of an indicator parameter: a number, a string, null or a ``"$parameter"`` - validated against the
    indicator's own ``Params`` by ``validate``. An integral float (below 2**53) is refused: write the integer."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("a boolean is not a valid value")
    if isinstance(value, str):
        if value.startswith("$"):
            return _ref_or_raise(value)
        if len(value) > MAX_TEXT:
            raise ValueError(f"at most {MAX_TEXT} characters")
        return str(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        v = _number(value, "a number")
        if v.is_integer() and abs(v) < 2.0 ** 53:
            raise ValueError(f"an integral value is written as an integer ({int(v)}, not {v!r})")
        return v
    raise ValueError(f"a number, a string, null or a '$parameter' is required, got {type(value).__name__}")


Int = Annotated[int, PlainValidator(_strict_int), WithJsonSchema({"type": "integer"})]
Real = Annotated[float, PlainValidator(_strict_float), WithJsonSchema({"type": "number"})]
Bool = Annotated[bool, PlainValidator(_strict_bool), WithJsonSchema({"type": "boolean"})]
Scalar = Annotated[Any, PlainValidator(_scalar),
                   WithJsonSchema({"anyOf": [{"type": "number"}, {"type": "string", "maxLength": MAX_TEXT},
                                             {"type": "null"}]})]
Code = Annotated[str, StringConstraints(strict=True, pattern=CODE_PATTERN, max_length=MAX_TEXT)]
Name = Annotated[str, StringConstraints(strict=True, pattern=NAME_PATTERN)]


class _Node(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, revalidate_instances="never")


# --- free parameters (review H6) -------------------------------------------------------------------------------------


class IntParameter(_Node):
    """Integer free parameter: ``default`` and the closed range [``min``, ``max``] a sensitivity / walk-forward grid may
    vary it over (the grid addresses it as ``"$name"``)."""

    type: Literal["int"]
    default: Int
    min: Int
    max: Int

    @model_validator(mode="after")
    def _ordered(self) -> IntParameter:
        if not self.min <= self.default <= self.max:
            raise ValueError(f"min <= default <= max is required (got {self.min}, {self.default}, {self.max})")
        return self


class FloatParameter(_Node):
    """Real free parameter (finite bounds)."""

    type: Literal["float"]
    default: Real
    min: Real
    max: Real

    @model_validator(mode="after")
    def _ordered(self) -> FloatParameter:
        if not self.min <= self.default <= self.max:
            raise ValueError(f"min <= default <= max is required (got {self.min!r}, {self.default!r}, {self.max!r})")
        return self


Parameter = Annotated[IntParameter | FloatParameter, Field(discriminator="type")]


# --- operands ---------------------------------------------------------------------------------------------------------


class IndicatorOperand(_Node):
    """One output of a registered indicator (strategies/indicators/registry.py), ``lag`` bars back on the listing's own
    bars. ``params`` must give EVERY parameter of the indicator (values or ``"$parameter"``)."""

    kind: Literal["indicator"]
    code: Code
    params: dict[Name, Scalar]
    output: Name
    lag: int_or_ref(0, MAX_LAG)

    @field_validator("params", mode="before")
    @classmethod
    def _object(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            raise ValueError("params must be an object {name: value}")
        return value


class PriceOperand(_Node):
    """A raw bar field of the listing, ``lag`` bars back on its own bars (never forward: lag >= 0)."""

    kind: Literal["price"]
    field: Literal["open", "high", "low", "close", "volume"]
    lag: int_or_ref(0, MAX_LAG)


class ConstantOperand(_Node):
    """A number (or ``"$parameter"``) with its declared unit class, so that a constant in price units is distinguishable
    from a dimensionless one: ``price`` | ``ratio`` | ``volume`` | ``price_volume`` (the indicators' invariance
    classes)."""

    kind: Literal["constant"]
    value: num_or_ref(ANY_NUMBER)
    unit: Literal["price", "ratio", "volume", "price_volume"]


class ScaledOperand(_Node):
    """``operand x factor``: an indicator or price operand times a DIMENSIONLESS factor (0 < factor <= 1000, or
    ``"$parameter"``) - ``close > 1.02 x SMA``. The unit class of the result is the operand's; its lag is the operand's.
    Only an indicator or a price operand can be scaled: a scaled scaled operand is refused (write one factor) and so is
    a scaled constant (write the constant). The only arithmetic of grammar v1 (no add / subtract / divide)."""

    kind: Literal["scaled"]
    operand: Annotated[IndicatorOperand | PriceOperand, Field(discriminator="kind")]
    factor: num_or_ref(SCALE_FACTOR)


Operand = Annotated[IndicatorOperand | PriceOperand | ConstantOperand | ScaledOperand, Field(discriminator="kind")]


# --- conditions -------------------------------------------------------------------------------------------------------


class Compare(_Node):
    """``left op right``. ``>``, ``>=``, ``<``, ``<=`` at the bar; ``crosses_above``: ``left > right`` at the bar and
    ``left <= right`` at the listing's previous bar (``crosses_below``: ``<`` now, ``>=`` before)."""

    kind: Literal["compare"]
    op: Literal[">", ">=", "<", "<=", "crosses_above", "crosses_below"]
    left: Operand
    right: Operand


class And(_Node):
    kind: Literal["and"]
    conditions: Annotated[tuple[Condition, ...], Field(min_length=1, max_length=MAX_GROUP)]


class Or(_Node):
    kind: Literal["or"]
    conditions: Annotated[tuple[Condition, ...], Field(min_length=1, max_length=MAX_GROUP)]


class Not(_Node):
    kind: Literal["not"]
    condition: Condition


class Persist(_Node):
    """True at a bar when ``condition`` is true on that bar and on the ``bars - 1`` previous bars of the listing."""

    kind: Literal["persist"]
    condition: Condition
    bars: int_or_ref(1, MAX_PERSIST)


Condition = Annotated[Compare | And | Or | Not | Persist, Field(discriminator="kind")]


# --- position, exits, sizing ------------------------------------------------------------------------------------------
# Signal level (B4.1.0 decision D1, option A; review H9): every exit is decided on closes up to the bar t and executed
# T+1 by the existing engine. The single-valued fields below name that choice explicitly.


class Position(_Node):
    """Long-only state machine (v1): flat -> long on a bar where ``entry`` is true; long -> flat on a bar where ``exit``
    (or an exit of the exits block) is true. ``on_conflict``: entry and exit true on the same bar - the exit wins (the
    only value of v1, written explicitly). ``cooldown_bars``: after leaving a position (by any exit), entries are
    ignored on the next ``cooldown_bars`` bars of the listing."""

    side: Literal["long"]
    on_conflict: Literal["exit"]
    cooldown_bars: int_or_ref(0, MAX_COOLDOWN)


class StopLoss(_Node):
    """Leave when the ``trigger`` price (``close``) falls ``fraction`` below the ``reference`` price (``entry_close``:
    the close of the bar whose entry signal opened the position)."""

    kind: Literal["stop_loss"]
    fraction: num_or_ref(FRACTION)
    reference: Literal["entry_close"]
    trigger: Literal["close"]


class AtrStop(_Node):
    """Leave when the ``trigger`` price (``close``) falls ``multiple`` x ATR(``period``) below the ``reference`` price
    (``entry_close``), or below the ``anchor`` (``highest_close`` since entry) when ``trailing``. ``atr``: ``current`` -
    the ATR at the bar being evaluated (closes up to t), not the one at entry."""

    kind: Literal["atr_stop"]
    period: int_or_ref(1, MAX_ATR_PERIOD)
    multiple: num_or_ref(ATR_MULTIPLE)
    trailing: Bool
    reference: Literal["entry_close"]
    anchor: Literal["highest_close"]
    atr: Literal["current"]
    trigger: Literal["close"]


class TrailingStop(_Node):
    """Leave when the ``trigger`` price (``close``) falls ``fraction`` below the ``anchor`` (``highest_close``: the
    highest close since the entry signal bar, that bar included)."""

    kind: Literal["trailing_stop"]
    fraction: num_or_ref(FRACTION)
    anchor: Literal["highest_close"]
    trigger: Literal["close"]


class TakeProfit(_Node):
    """Leave when the ``trigger`` price (``close``) rises ``fraction`` above the ``reference`` price
    (``entry_close``)."""

    kind: Literal["take_profit"]
    fraction: num_or_ref(TAKE_PROFIT)
    reference: Literal["entry_close"]
    trigger: Literal["close"]


class TimeStop(_Node):
    """Leave on the ``bars``-th bar of the listing after the entry signal bar (own bars, missing bars included)."""

    kind: Literal["time_stop"]
    bars: int_or_ref(1, MAX_TIME_STOP)


class Reversal(_Node):
    """Leave when the entry condition is known to be false (signal reversal)."""

    kind: Literal["reversal"]


ExitRule = Annotated[StopLoss | AtrStop | TrailingStop | TakeProfit | TimeStop | Reversal, Field(discriminator="kind")]

# sizing: ``max_positions`` (null: no cap) caps the number of positions held; ``selection`` decides who gets a slot:
# ``held_then_symbol`` - positions already held keep theirs, new entries of the same bar fill the free ones in
# ascending order of the listing's symbol (deterministic, independent of the column order).


class EqualWeight(_Node):
    """Equal weight among the listings with an active position (``basis: "active"``: 1 / number of active positions;
    with one active listing out of N it weighs 100 %)."""

    kind: Literal["equal_weight"]
    basis: Literal["active"]
    max_positions: int_or_ref(1, MAX_POSITIONS, nullable=True)
    selection: Literal["held_then_symbol"]


class FixedFraction(_Node):
    """Each active position weighs ``fraction`` (the total scaled down to 1 when it exceeds 1: no leverage in v1)."""

    kind: Literal["fixed_fraction"]
    fraction: num_or_ref(WEIGHT)
    max_positions: int_or_ref(1, MAX_POSITIONS, nullable=True)
    selection: Literal["held_then_symbol"]


class VolatilityScaled(_Node):
    """Each active position weighs ``min(max_weight, target / annualized volatility)`` (the total scaled down to 1).
    ``volatility``: a VOLATILITY output with ``periods_per_year`` null - the interpreter annualizes with the run's
    calendar (never a hard-coded 252). ``when_undefined``: ``zero_weight`` - where the volatility is unknown (NaN) or 0
    the listing's target weight is 0 (no entry; a held position is closed): a weight is never invented."""

    kind: Literal["volatility_scaled"]
    target: num_or_ref(TARGET_VOL)
    volatility: IndicatorOperand
    max_weight: num_or_ref(WEIGHT)
    when_undefined: Literal["zero_weight"]
    max_positions: int_or_ref(1, MAX_POSITIONS, nullable=True)
    selection: Literal["held_then_symbol"]


Sizing = Annotated[EqualWeight | FixedFraction | VolatilityScaled, Field(discriminator="kind")]


# --- the root ---------------------------------------------------------------------------------------------------------


class RuleTree(_Node):
    """A rule tree of grammar version 1 (docs/STRATEGY_RULES.md). ``exit`` is the condition exit (null: none);
    ``exits`` is the exits block (one per kind, in ``EXIT_KINDS`` order; evaluated from B4.1.4)."""

    grammar_version: Literal[1]
    parameters: dict[Name, Parameter]
    entry: Condition
    exit: Condition | None
    position: Position
    exits: Annotated[tuple[ExitRule, ...], Field(max_length=len(EXIT_KINDS))]
    sizing: Sizing
    rebalance: Literal["D", "W", "M", "Q"]

    @field_validator("parameters", mode="before")
    @classmethod
    def _object(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            raise ValueError("parameters must be an object {name: parameter}")
        return value


And.model_rebuild()
Or.model_rebuild()
Not.model_rebuild()
Persist.model_rebuild()
RuleTree.model_rebuild()


# --- pre-scan of the raw JSON -----------------------------------------------------------------------------------------


def prescan(raw: Any) -> list[Issue]:
    """Iterative bound on the raw JSON before pydantic reads it (depth, number and width of containers, length of every
    key and string)."""
    stack: list[tuple[Any, tuple[str | int, ...]]] = [(raw, ())]
    containers = 0
    while stack:
        node, path = stack.pop()
        if isinstance(node, Mapping):
            items = [(k, v) for k, v in node.items()]
        elif isinstance(node, list | tuple):
            items = list(enumerate(node))
        else:
            continue
        containers += 1
        if len(path) > MAX_RAW_DEPTH:
            return [Issue(join_path(path), "limit_depth",
                          f"the tree is nested deeper than {MAX_RAW_DEPTH} JSON levels")]
        if containers > MAX_RAW_CONTAINERS:
            return [Issue("", "limit_nodes", f"the tree has more than {MAX_RAW_CONTAINERS} JSON objects and arrays")]
        if len(items) > MAX_RAW_WIDTH:
            return [Issue(join_path(path), "limit_width", f"more than {MAX_RAW_WIDTH} entries in one object or array")]
        for k, v in items:
            if (isinstance(k, str) and len(k) > MAX_RAW_TEXT) or (isinstance(v, str) and len(v) > MAX_RAW_TEXT):
                return [Issue(join_path(path), "limit_text",
                              f"a key or a string longer than {MAX_RAW_TEXT} characters")]
            if isinstance(v, Mapping | list | tuple):
                stack.append((v, (*path, k if isinstance(k, int) else str(k))))
    return []


def read_v1(raw: Mapping[str, Any]) -> RuleTree:
    """The frozen reader of grammar version 1: pre-scan, then the v1 models - never a default injected."""
    issues = prescan(raw)
    if issues:
        raise RuleValidationError(issues)
    try:
        return RuleTree.model_validate(raw)
    except PydanticValidationError as exc:
        raise RuleValidationError(issues_from_pydantic(exc, raw)) from None
