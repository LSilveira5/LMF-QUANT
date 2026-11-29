"""``IndicatorSpec``: what an indicator is, declares and computes (B4.1.1, shared interface).

Declared per indicator: ``code`` (UPPER_SNAKE), ``name``, ``description`` (the formula in words), ``Params`` (pydantic,
validated, extra=forbid, strict), ``inputs`` (subset of open/high/low/close/volume), ``outputs`` (>= 1 named output),
``invariance`` per output, ``additive`` per output (and the derived ``additive_safe``), the exact warm-up per output, the
missing-data rule and the reference source.

Invariance classes (how an output changes when the units of the inputs change; proven by tests):

* ``price``: scales with the price unit (a dividend back-adjustment multiplies a whole window by a constant k: x k);
* ``ratio``: dimensionless, unchanged by any rescaling of prices or volume;
* ``volume``: scales with the share volume (a split multiplies volume by the ratio);
* ``price_volume``: financial volume, scales with price x volume.

Additive behaviour (continuous futures back-adjusted additively: a whole window shifted by a constant c):

* ``shift``: the output moves by exactly c (a price LEVEL: comparisons with the price keep their meaning);
* ``invariant``: the output does not change (built from price differences);
* ``unsafe``: the output changes meaning (built from price ratios) - ``additive_safe`` False.

``history_dependent`` (B4.1.2, audit M4): outputs whose LEVEL depends on how much history was loaded before the bar (a
cumulative sum from the first bar, restarted after a missing bar - OBV), not only on the data in a window ending at the
bar: two runs that load different warm-ups see different levels on the same date. Recursive averages (EMA, RSI, ATR) are
not listed: their seed is forgotten geometrically and they converge.

``compute`` runs the kernel ONCE on a block where each column's present rows are packed in order (skipped rows are not
bars; columns with different masks cost nothing extra); a present row where any of ``inputs`` is NaN is a missing bar for this indicator (all its
inputs are treated as missing there). Outputs are NaN on skipped rows; +/-inf becomes NaN. Nothing is filled.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator

from .panels import FIELDS, RawPanels

InvarianceClass = Literal["price", "ratio", "volume", "price_volume"]
AdditiveRule = Literal["shift", "invariant", "unsafe"]
INVARIANCE_CLASSES = ("price", "ratio", "volume", "price_volume")
ADDITIVE_RULES = ("shift", "invariant", "unsafe")
_CODE = re.compile(r"^[A-Z][A-Z0-9]*(_[A-Z0-9]+)*$")
_OUTPUT = re.compile(r"^[a-z][a-z0-9_]*$")

Kernel = Callable[[dict[str, np.ndarray], Any], dict[str, np.ndarray]]


class IndicatorParams(BaseModel):
    """Base of every indicator's parameters: closed (extra=forbid), strict (no "20" -> 20, no 20.0 -> 20, no True -> 1),
    no NaN/inf, immutable."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def _no_booleans(cls, data: Any) -> Any:
        """Strict mode still lets True / False through a ``Literal[0, 1]`` (True == 1): refuse a boolean for every field
        that is not itself declared ``bool``."""
        if isinstance(data, Mapping):
            for key, value in data.items():
                f = cls.model_fields.get(key)
                if isinstance(value, bool | np.bool_) and f is not None and f.annotation is not bool:
                    raise ValueError(f"{key}: a boolean is not a valid value")
        return data


@dataclass(frozen=True, eq=False)
class IndicatorSpec:
    code: str
    name: str
    description: str
    Params: type[IndicatorParams]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    invariance: Mapping[str, InvarianceClass]
    additive: Mapping[str, AdditiveRule]
    warmups: Callable[[Any], dict[str, int]]
    kernel: Kernel
    missing_data: str
    reference: str
    history_dependent: frozenset[str] = frozenset()
    additive_safe: Mapping[str, bool] = field(init=False)

    def __post_init__(self) -> None:
        if not _CODE.match(self.code):
            raise ValueError(f"indicator code {self.code!r} must be UPPER_SNAKE")
        if not self.inputs or not set(self.inputs) <= set(FIELDS) or len(set(self.inputs)) != len(self.inputs):
            raise ValueError(f"{self.code}: inputs must be distinct names among {FIELDS}")
        if (not self.outputs or len(set(self.outputs)) != len(self.outputs)
                or not all(_OUTPUT.match(o) for o in self.outputs)):
            raise ValueError(f"{self.code}: at least one output, distinct lower_snake names")
        for what, mapping, allowed in (("invariance", self.invariance, INVARIANCE_CLASSES),
                                       ("additive", self.additive, ADDITIVE_RULES)):
            if set(mapping) != set(self.outputs) or not all(v in allowed for v in mapping.values()):
                raise ValueError(f"{self.code}: {what} must give one of {allowed} for every output")
        for o in self.outputs:
            if self.additive[o] == "shift" and self.invariance[o] != "price":
                raise ValueError(f"{self.code}.{o}: only a price-level output can shift with an additive adjustment")
        if not isinstance(self.history_dependent, frozenset) or not self.history_dependent <= set(self.outputs):
            raise ValueError(f"{self.code}: history_dependent must be a frozenset of its outputs")
        if not (isinstance(self.Params, type) and issubclass(self.Params, IndicatorParams)):
            raise TypeError(f"{self.code}: Params must subclass IndicatorParams")
        object.__setattr__(self, "invariance", dict(self.invariance))
        object.__setattr__(self, "additive", dict(self.additive))
        object.__setattr__(self, "additive_safe", {o: self.additive[o] != "unsafe" for o in self.outputs})

    def parse(self, params: IndicatorParams | Mapping[str, Any] | None = None) -> IndicatorParams:
        """Validated parameters: None -> defaults, a mapping -> validated, an instance of ``Params`` -> itself."""
        if params is None:
            return self.Params()
        if isinstance(params, self.Params):
            return params
        if isinstance(params, Mapping):
            return self.Params.model_validate(dict(params))
        raise TypeError(f"{self.code}: params must be a mapping or {self.Params.__name__}, got {type(params).__name__}")

    def output_warmups(self, params: IndicatorParams | Mapping[str, Any] | None = None) -> dict[str, int]:
        """Per output: the number of bars before its first value on a series with no missing bar (and no undefined
        ratio): the first value is at row ``warmup`` of the series, or of the bars after a missing bar."""
        w = self.warmups(self.parse(params))
        return {o: int(w[o]) for o in self.outputs}

    def warmup(self, params: IndicatorParams | Mapping[str, Any] | None = None) -> int:
        """Bars before EVERY output has its first value (the largest per-output warm-up)."""
        return max(self.output_warmups(params).values())

    def compute(self, panels: RawPanels, params: IndicatorParams | Mapping[str, Any] | None = None
                ) -> dict[str, pd.DataFrame]:
        """``{output: DataFrame}`` on the index and columns of ``panels`` (module notes)."""
        if not isinstance(panels, RawPanels):
            raise TypeError(f"{self.code}: RawPanels are required, got {type(panels).__name__}")
        p = self.parse(params)
        index, columns = panels.index, panels.columns
        present = panels.present_values()
        n_rows, n_cols = present.shape
        out = {o: np.full((n_rows, n_cols), np.nan) for o in self.outputs}
        counts = present.sum(axis=0)
        depth = int(counts.max()) if n_cols else 0
        if depth > 0:
            # one pass for every column: each column's present rows, in their order, packed at the top of a depth x N
            # block (stable sort puts present rows first); below its own rows a column is NaN padding. Kernels are
            # causal and elementwise per column, so a column's values do not depend on the padding or on the others.
            order = np.argsort(~present, axis=0, kind="stable")[:depth]
            filled = np.arange(depth)[:, None] < counts[None, :]
            block = {f: np.where(filled, np.take_along_axis(panels.values(f), order, axis=0), np.nan)
                     for f in self.inputs}
            missing = np.zeros((depth, n_cols), dtype=bool)
            for f in self.inputs:
                missing |= np.isnan(block[f])
            for f in self.inputs:
                block[f] = np.where(missing, np.nan, block[f])
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):     # inf / NaN handled below
                result = self.kernel(block, p)
            if set(result) != set(self.outputs):
                raise RuntimeError(f"{self.code}: the kernel returned {sorted(result)}, expected {list(self.outputs)}")
            rows = order[filled]
            cols = np.broadcast_to(np.arange(n_cols), (depth, n_cols))[filled]
            for o in self.outputs:
                values = np.asarray(result[o], dtype="float64")
                if values.shape != (depth, n_cols):
                    raise RuntimeError(f"{self.code}.{o}: the kernel returned shape {values.shape}")
                out[o][rows, cols] = values[filled]
        frames = {}
        for o in self.outputs:
            values = out[o]
            values[np.isinf(values)] = np.nan
            frames[o] = pd.DataFrame(values, index=index.copy(), columns=columns.copy())
        return frames
