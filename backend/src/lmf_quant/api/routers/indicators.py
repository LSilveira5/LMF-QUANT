"""Indicator catalog (B4.1.1): read-only, no database. What each indicator of ``strategies.indicators.registry.INDICATORS``
declares - formula in words, validated parameters (JSON Schema + the cross-field rules a JSON Schema cannot express),
inputs, outputs with their invariance class, additive behaviour and warm-up for the default parameters. Drives the future
condition editor; computes nothing.

``describe`` is THE catalog serializer (one shape, outside the strategy identity scope: a change of presentation never
changes a strategy's identity). ``CONSTRAINTS``: the cross-field rules of the parameter models (pydantic model validators,
invisible in ``model_json_schema``), keyed by indicator code; tests prove each entry against the validator itself
(violating values are refused, satisfying ones accepted) and that every Params with a model validator has an entry."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from lmf_quant.strategies.indicators.registry import INDICATORS

router = APIRouter(prefix="/indicators", tags=["indicators"])


class IndicatorOutputOut(BaseModel):
    name: str
    invariance: str          # price | ratio | volume | price_volume
    additive: str            # shift | invariant | unsafe (continuous futures, additive back-adjustment)
    additive_safe: bool
    history_dependent: bool  # the LEVEL depends on how much history was loaded (cumulative: OBV)
    warmup: int              # bars before the first value, default parameters, series without a missing bar


class ConstraintOut(BaseModel):
    kind: str                # less_than: params[left] < params[right]
    left: str
    right: str
    message: str


# indicator code -> the cross-field rules of its Params (module notes)
CONSTRAINTS: dict[str, list[dict]] = {
    "MACD": [{"kind": "less_than", "left": "fast", "right": "slow", "message": "fast must be smaller than slow"}],
}


class IndicatorOut(BaseModel):
    code: str
    name: str
    description: str
    param_schema: dict[str, Any]
    constraints: list[ConstraintOut]
    inputs: list[str]
    outputs: list[IndicatorOutputOut]
    warmup: int              # bars before EVERY output has a value (default parameters)
    missing_data: str
    reference: str


def describe(spec) -> dict:
    warmups = spec.output_warmups()
    return {"code": spec.code, "name": spec.name, "description": spec.description,
            "param_schema": spec.Params.model_json_schema(), "constraints": list(CONSTRAINTS.get(spec.code, [])),
            "inputs": list(spec.inputs),
            "outputs": [{"name": o, "invariance": spec.invariance[o], "additive": spec.additive[o],
                         "additive_safe": spec.additive_safe[o],
                         "history_dependent": o in spec.history_dependent, "warmup": warmups[o]} for o in spec.outputs],
            "warmup": spec.warmup(), "missing_data": spec.missing_data, "reference": spec.reference}


@router.get("", response_model=list[IndicatorOut])
def list_indicators():
    """Every registered indicator, in the registry's order."""
    return [describe(spec) for spec in INDICATORS.values()]
