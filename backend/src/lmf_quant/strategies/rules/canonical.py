"""FROZEN canonical form of a rule tree, ``definition_hash`` and the reader registry (B4.1.2, review H5).

Policy (never to be changed for a released grammar version):

* the tree carries ``grammar_version``; ``READERS`` maps each version to its frozen reader and ``WRITERS`` to its frozen
  writer (static literal dicts). A new grammar is a new version with a new reader/writer pair; a tree of version 1 is
  read and written by the version-1 pair forever, so its canonical text and hash never change;
* the reader injects nothing (grammar v1 has no defaults: every field is written by the author), so the canonical text
  is a pure function of the validated tree;
* canonical text of version 1: JSON, objects with keys sorted by code point, no whitespace, ASCII only; strings as JSON
  strings (``json.dumps`` escaping); ``true`` / ``false`` / ``null``; an ``int`` in decimal; a finite float with an
  integral value below 2**53 in magnitude written as an integer (``2.0`` -> ``2``, ``-0.0`` -> ``0``), any other float
  as Python's shortest round-trip ``repr`` (``0.1``, ``1e-05``, ``1e+16``). Arrays keep their order;
* the version-1 writer emits exactly the fields of a frozen table per node type (``_V1_FIELDS``) and refuses a model
  whose fields differ from it: adding a field to a v1 model cannot silently change the text of stored trees;
* ``definition_hash`` = SHA-256 of the canonical text (ASCII). It identifies the definition; by design it enters no
  stored hash by itself (the tree is inside ``config.parameters``, hence inside ``config_hash``; B4.1.0 §6.2.4);
* round trip: ``read_definition(json.loads(canonical_text(t))) == t`` for every valid tree ``t`` (Python equality; an
  integral float of a real slot reads back as the same value);
* VALIDATE BEFORE CANONICALIZING: the text is defined for valid trees (``validate.validate_definition``); the reader
  refuses an integral float inside indicator ``params`` (``period: 20.0``), so a refused tree cannot share the text of
  a valid one.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from .grammar import (
    And,
    AtrStop,
    Compare,
    ConstantOperand,
    EqualWeight,
    FixedFraction,
    FloatParameter,
    IndicatorOperand,
    IntParameter,
    Issue,
    Not,
    Or,
    Persist,
    Position,
    PriceOperand,
    Reversal,
    RuleTree,
    RuleValidationError,
    ScaledOperand,
    StopLoss,
    TakeProfit,
    TimeStop,
    TrailingStop,
    VolatilityScaled,
    read_v1,
)

CANONICAL_SCHEME = "rules_canonical_v1"

# node type -> exact field set of grammar version 1 (frozen)
_V1_FIELDS: dict[type[BaseModel], tuple[str, ...]] = {
    RuleTree: ("entry", "exit", "exits", "grammar_version", "parameters", "position", "rebalance", "sizing"),
    IntParameter: ("default", "max", "min", "type"),
    FloatParameter: ("default", "max", "min", "type"),
    IndicatorOperand: ("code", "kind", "lag", "output", "params"),
    PriceOperand: ("field", "kind", "lag"),
    ConstantOperand: ("kind", "unit", "value"),
    ScaledOperand: ("factor", "kind", "operand"),
    Compare: ("kind", "left", "op", "right"),
    And: ("conditions", "kind"),
    Or: ("conditions", "kind"),
    Not: ("condition", "kind"),
    Persist: ("bars", "condition", "kind"),
    Position: ("cooldown_bars", "on_conflict", "side"),
    StopLoss: ("fraction", "kind", "reference", "trigger"),
    TrailingStop: ("anchor", "fraction", "kind", "trigger"),
    AtrStop: ("anchor", "atr", "kind", "multiple", "period", "reference", "trailing", "trigger"),
    TakeProfit: ("fraction", "kind", "reference", "trigger"),
    TimeStop: ("bars", "kind"),
    Reversal: ("kind",),
    EqualWeight: ("basis", "kind", "max_positions", "selection"),
    FixedFraction: ("fraction", "kind", "max_positions", "selection"),
    VolatilityScaled: ("kind", "max_positions", "max_weight", "selection", "target", "volatility", "when_undefined"),
}


def _v1_number(x: int | float) -> str:
    if isinstance(x, bool):
        raise TypeError("a boolean is not a number")
    if isinstance(x, int):
        return str(int(x))
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("canonical text: a number must be finite")
    if x == 0.0:
        return "0"
    if x.is_integer() and abs(x) < 2.0 ** 53:
        return str(int(x))
    return repr(x)


def _v1_string(s: str) -> str:
    return json.dumps(str(s), ensure_ascii=True)


def _v1_value(v: Any) -> str:
    if isinstance(v, BaseModel):
        return _v1_node(v)
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return _v1_number(v)
    if isinstance(v, str):
        return _v1_string(v)
    if isinstance(v, Mapping):
        keys = sorted(v)
        if not all(isinstance(k, str) for k in keys):
            raise TypeError("canonical text: object keys must be strings")
        return "{" + ",".join(f"{_v1_string(k)}:{_v1_value(v[k])}" for k in keys) + "}"
    if isinstance(v, list | tuple):
        return "[" + ",".join(_v1_value(x) for x in v) + "]"
    raise TypeError(f"canonical text: unsupported value {type(v).__name__}")


def _v1_node(node: BaseModel) -> str:
    fields = _V1_FIELDS.get(type(node))
    if fields is None:
        raise TypeError(f"canonical text v1: {type(node).__name__} is not a node of grammar version 1")
    if tuple(sorted(type(node).model_fields)) != fields:
        raise RuntimeError(f"canonical text v1: {type(node).__name__} has fields "
                           f"{sorted(type(node).model_fields)}, the "
                           f"frozen version-1 table has {list(fields)}; a changed node needs a new grammar version")
    return "{" + ",".join(f"{_v1_string(f)}:{_v1_value(getattr(node, f))}" for f in fields) + "}"


def write_v1(tree: RuleTree) -> str:
    if tree.grammar_version != 1:
        raise ValueError("write_v1: not a tree of grammar version 1")
    return _v1_node(tree)


READERS = {1: read_v1}
WRITERS = {1: write_v1}


def read_definition(raw: Any) -> RuleTree:
    """The tree of a JSON object, read by the frozen reader of its ``grammar_version``. A ``RuleTree`` instance is read
    again from its fields: a copy made with ``model_copy(update=...)`` is never trusted unread (audit L2)."""
    if isinstance(raw, RuleTree):
        raw = raw.model_dump(mode="python")
    if not isinstance(raw, Mapping):
        raise RuleValidationError([Issue("", "schema.type", "a rule tree is a JSON object")])
    version = raw.get("grammar_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise RuleValidationError([Issue("grammar_version", "grammar_version",
                                         f"grammar_version must be an integer (known: {sorted(READERS)})")])
    reader = READERS.get(version)
    if reader is None:
        raise RuleValidationError([Issue("grammar_version", "grammar_version",
                                         f"unknown grammar_version {version} (known: {sorted(READERS)})")])
    return reader(raw)


def canonical_text(tree: RuleTree | Mapping[str, Any]) -> str:
    """The frozen canonical JSON text of a tree (module notes)."""
    t = read_definition(tree)
    return WRITERS[t.grammar_version](t)


def canonical_json(tree: RuleTree | Mapping[str, Any]) -> dict:
    """The canonical form as a JSON object (what is stored)."""
    return json.loads(canonical_text(tree))


def definition_hash(tree: RuleTree | Mapping[str, Any]) -> str:
    """SHA-256 of the canonical text."""
    return hashlib.sha256(canonical_text(tree).encode("ascii")).hexdigest()
