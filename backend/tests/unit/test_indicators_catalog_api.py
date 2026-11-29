"""B4.1.1: ``GET /indicators`` - read-only catalog of ``strategies.indicators.registry.INDICATORS``, no database."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError as PydanticValidationError

from lmf_quant.api import main as api_main
from lmf_quant.api.routers.indicators import CONSTRAINTS, describe
from lmf_quant.database.session import get_session
from lmf_quant.strategies.indicators.registry import INDICATORS
from lmf_quant.strategies.indicators.spec import IndicatorParams

pytestmark = pytest.mark.strategy_research


@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture(scope="module")
def body():
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _no_db():
        raise AssertionError("the indicator catalog must not open a database session")
        yield  # pragma: no cover

    app.dependency_overrides[get_session] = _no_db
    with TestClient(app) as c:
        r = c.get("/indicators")
        assert r.status_code == 200, r.text
        return r.json()


def test_every_registered_indicator_in_registry_order(body):
    assert [i["code"] for i in body] == list(INDICATORS)
    assert len(body) == len(INDICATORS) >= 1


def test_each_entry_is_what_the_spec_declares(body):
    for item in body:
        spec = INDICATORS[item["code"]]
        assert set(item) == {"code", "name", "description", "param_schema", "constraints", "inputs", "outputs", "warmup",
                             "missing_data", "reference"}
        assert item == json.loads(json.dumps(describe(spec), allow_nan=False))       # one serializer, strict JSON
        assert item["name"] == spec.name and item["description"] == spec.description and item["description"]
        assert item["param_schema"] == spec.Params.model_json_schema()
        assert item["inputs"] == list(spec.inputs)
        assert set(item["inputs"]) <= {"open", "high", "low", "close", "volume"}
        assert [o["name"] for o in item["outputs"]] == list(spec.outputs)
        warm = spec.output_warmups()
        for o in item["outputs"]:
            n = o["name"]
            assert o["invariance"] == spec.invariance[n] in ("price", "ratio", "volume", "price_volume")
            assert o["additive"] == spec.additive[n]
            assert o["additive_safe"] is spec.additive_safe[n] is (spec.additive[n] != "unsafe")
            assert o["history_dependent"] is (n in spec.history_dependent)
            assert o["warmup"] == warm[n] and isinstance(o["warmup"], int)
        assert item["warmup"] == spec.warmup() == max(o["warmup"] for o in item["outputs"])


def test_known_entries(body):
    by = {i["code"]: i for i in body}
    macd = by["MACD"]
    assert [o["name"] for o in macd["outputs"]] == ["line", "signal", "hist"]
    assert {o["invariance"] for o in macd["outputs"]} == {"price"}
    obv = by["OBV"]
    assert obv["inputs"] == ["close", "volume"] and obv["outputs"][0]["invariance"] == "volume"
    assert obv["outputs"][0]["history_dependent"] is True
    assert not any(o["history_dependent"] for i in body if i["code"] != "OBV" for o in i["outputs"])
    rsi = by["RSI"]
    assert rsi["outputs"][0]["invariance"] == "ratio" and "period" in rsi["param_schema"]["properties"]
    assert rsi["warmup"] == INDICATORS["RSI"].Params().period


# --- audit B4.1.1 L5: the cross-field rules a JSON Schema cannot express are published, and proven against the validator ----

def test_every_params_model_with_a_cross_field_validator_publishes_its_rules():
    for code, spec in INDICATORS.items():
        # the cross-field validators of THIS model (the base IndicatorParams' own checks are per value, not cross-field)
        validators = {k for k in spec.Params.__pydantic_decorators__.model_validators
                      if k not in IndicatorParams.__pydantic_decorators__.model_validators}
        assert bool(validators) == bool(CONSTRAINTS.get(code)), (
            f"{code}: Params has model validators {sorted(validators)} - publish their rule in api/routers/indicators.CONSTRAINTS"
            if validators else f"{code}: a published constraint without a validator")
    assert set(CONSTRAINTS) <= set(INDICATORS)


def test_each_published_rule_is_the_validators_rule():
    for code, rules in CONSTRAINTS.items():
        Params = INDICATORS[code].Params
        fields = Params.model_fields
        d = Params().model_dump()
        for r in rules:
            assert r["kind"] == "less_than" and r["left"] in fields and r["right"] in fields and r["message"]
            left, right = r["left"], r["right"]
            for bad in (d[right], d[right] + 1):                    # left >= right: refused
                with pytest.raises(PydanticValidationError):
                    Params.model_validate({**d, left: bad})
            Params.model_validate({**d, left: d[right] - 1})        # left < right: accepted
            Params.model_validate({**d, right: d[left] + 1})


def test_macd_rule_is_in_the_catalog_and_absent_from_its_json_schema(body):
    macd = next(i for i in body if i["code"] == "MACD")
    assert macd["constraints"] == [{"kind": "less_than", "left": "fast", "right": "slow",
                                    "message": "fast must be smaller than slow"}]
    assert "allOf" not in macd["param_schema"]                      # why the list is needed
    assert all(i["constraints"] == [] for i in body if i["code"] != "MACD")
