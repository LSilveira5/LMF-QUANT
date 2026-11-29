"""Grid hook of the RULE_BUILDER free parameters (B4.1.3a, review H6) for sensitivity and walk-forward.

A grid of a coded strategy names top-level fields of its ``Params`` schema and a cell's parameters are
``{**base, **values}`` (unchanged here, bit for bit). A RULE_BUILDER tree is ONE parameter object; its tunable values
are the free parameters it declares, addressed by the grid as ``"$name"`` (a key no schema field can have). This module
is the route ``research.sensitivity`` / ``research.walk_forward`` take for that strategy code (``grid_hook``);
``strategies/base.py`` and the coded strategies are untouched.

* ``validate``: every key is ``"$name"`` of a DECLARED free parameter; every value has the parameter's type (an ``int``
  parameter takes a Python ``int`` - a numpy integer is converted, a boolean or a real is refused; a ``float`` one a finite
  number) and lies in its declared [min, max]; no value repeats (as numbers: ``10`` and ``10.0`` are one value of a real
  parameter); and the tree of EVERY cell validates (grammar v1 + interpreter) - so each value is checked against every slot
  that uses the parameter, alone and combined with the other grid key.
* ``cell``: the cell's tree is the base tree with that free parameter's DEFAULT set to the cell value (declaration and
  range kept): a complete, standalone RULE_BUILDER configuration with its own canonical tree and ``config_hash``,
  reproducible as a plain backtest of that configuration. Every other part of the tree is the base's.

``prior_trials`` (review H10) is not affected: its key stays (strategy, assets, frequency), so every tree of RULE_BUILDER
on the same assets and frequency shares one counter of combinations tried.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import numbers
from typing import Any

from lmf_quant.core.errors import ValidationError


def _problem(name: str, spec: dict, value: Any) -> tuple[str, str] | None:
    """(code, message) when ``value`` is not a valid grid value of the parameter (module notes), else None."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return "grid_type", f"Grid values of ${name} must be numbers ({spec['type']} parameter), got {value!r}."
    if spec["type"] == "int":
        if not isinstance(value, numbers.Integral):
            return "grid_type", f"${name} is an int parameter: grid value {value!r} is not an integer."
        v: int | float = int(value)
    else:
        v = float(value)
        if not math.isfinite(v):
            return "grid_type", f"${name}: grid value {value!r} is not a finite number."
    if not spec["min"] <= v <= spec["max"]:
        return "grid_bounds", (f"${name}: grid value {value!r} is outside its declared range [{spec['min']!r}, "
                               f"{spec['max']!r}].")
    return None


def _value(name: str, spec: dict, value: Any) -> int | float:
    """The grid value as the parameter's type (module notes); ``ValidationError`` otherwise."""
    problem = _problem(name, spec, value)
    if problem is not None:
        raise ValidationError(problem[1])
    return int(value) if spec["type"] == "int" else float(value)


def _path(key: str, index: int | None = None) -> str:
    """``grid["$fast"]`` / ``grid["$fast"][2]``: where in the request's grid an issue is (L12)."""
    return f"grid[{json.dumps(str(key))}]" + ("" if index is None else f"[{index}]")


class RuleTreeGrid:
    """The grid hook of RULE_BUILDER (module notes)."""

    @staticmethod
    def _declared(parameters: dict) -> dict:
        declared = parameters.get("parameters") if isinstance(parameters, dict) else None
        return declared if isinstance(declared, dict) else {}

    def cell(self, parameters: dict, combo: dict) -> dict:
        """The cell's tree: the base tree with each grid parameter's default set to the cell value."""
        declared = self._declared(parameters)
        out = copy.deepcopy(parameters)
        for key, value in combo.items():
            name = key[1:]
            out["parameters"][name]["default"] = _value(name, declared[name], value)
        return out

    def validate(self, parameters: dict, grid: dict[str, list]) -> None:
        """Every problem of the grid, by path (``grid["$fast"][2]``), as a ``RuleValidationError`` (422 with
        ``rule_errors``, ``location: "grid"``); the cells' trees are checked once the keys and values are valid."""
        from lmf_quant.strategies.rule_builder import interpreter_report
        from lmf_quant.strategies.rules.grammar import Issue, RuleValidationError, is_ref

        declared = self._declared(parameters)
        available = sorted(f"${n}" for n in declared)
        issues: list[Issue] = []
        for key, values in grid.items():
            if not is_ref(key):
                issues.append(Issue(_path(key), "grid_key", f"'{key}' is not a free parameter of the RULE_BUILDER tree: "
                                                            f"a grid addresses a free parameter as '$name'. Available: "
                                                            f"{available}"))
                continue
            name = key[1:]
            if name not in declared:
                issues.append(Issue(_path(key), "grid_undeclared",
                                    f"'{key}' is not declared in the tree's 'parameters'. Available: {available}"))
                continue
            if not values:
                issues.append(Issue(_path(key), "grid_empty", f"No values given for '{key}'."))
                continue
            seen: dict[float, int] = {}
            for i, v in enumerate(values):
                problem = _problem(name, declared[name], v)
                if problem is not None:
                    issues.append(Issue(_path(key, i), *problem))
                    continue
                number = _value(name, declared[name], v)
                if number in seen:                                   # as numbers: 1 and 1.0 are one value
                    issues.append(Issue(_path(key, i), "grid_duplicate",
                                        f"Duplicate values for '{key}': {v!r} repeats position {seen[number]}."))
                else:
                    seen[number] = i
        if not issues:
            for vals in itertools.product(*grid.values()):
                combo = dict(zip(grid, vals, strict=True))
                report = interpreter_report(self.cell(parameters, combo))
                if report.errors:
                    shown = "; ".join(f"{i.path or '<root>'}: {i.message}" for i in report.errors[:5])
                    issues.append(Issue("grid", "grid_cell",
                                        f"Grid cell {combo}: the tree is invalid with these values: {shown}"))
                    break
        if issues:
            exc = RuleValidationError(issues)
            exc.location = "grid"
            raise exc


RULE_TREE_GRID = RuleTreeGrid()


def grid_hook(strategy: str) -> RuleTreeGrid | None:
    """The grid hook of a strategy code: RULE_BUILDER's, or None (a coded strategy: top-level schema fields)."""
    from lmf_quant.strategies.rule_builder import RuleBuilder

    return RULE_TREE_GRID if strategy == RuleBuilder.code else None


def cell_parameters(strategy: str, parameters: dict, combo: dict) -> dict:
    """A grid cell's parameters: ``{**parameters, **combo}`` for a coded strategy (as always), the hook's cell for
    RULE_BUILDER."""
    hook = grid_hook(strategy)
    return {**parameters, **combo} if hook is None else hook.cell(parameters, combo)
