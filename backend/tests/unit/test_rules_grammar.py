"""B4.1.2 rule grammar v1: closed, frozen models without defaults; schema errors by exact path; limits.

* every field of every node is required: removing any key of a complete tree is an error AT THAT KEY (no default is
  ever injected - review H5) and adding an unknown key is an error at that key (closed models);
* no silent coercion: booleans, numpy integers, strings for numbers, negative lags, malformed ``$refs`` are refused;
* ``grammar_version`` is read first; unknown versions are refused;
* structural limits: the raw JSON is pre-scanned (a 10 000-deep nesting is refused without recursion), and the semantic
  limits (depth, nodes, parameters, group size, indicator calls, warm-up) are enforced with their path.
"""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest

from lmf_quant.core.errors import ValidationError
from lmf_quant.strategies.rules import grammar as g
from lmf_quant.strategies.rules.canonical import _V1_FIELDS, read_definition
from lmf_quant.strategies.rules.validate import validate_definition
from tests import rules_trees as rt

pytestmark = pytest.mark.strategy_research


def errors(raw) -> list[tuple[str, str]]:
    return [(i.path, i.code) for i in validate_definition(raw).errors]


def _walk(node, path=()):
    """Every (path, dict) of the JSON, except the free mappings (indicator ``params``, ``parameters``)."""
    if isinstance(node, dict):
        yield path, node
        for k, v in node.items():
            if k in ("params", "parameters") and isinstance(v, dict):
                for name, sub in v.items():
                    if isinstance(sub, dict):
                        yield from _walk(sub, (*path, k, name))
                continue
            yield from _walk(v, (*path, k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, (*path, i))


def _get(node, path):
    for p in path:
        node = node[p]
    return node


def test_the_complete_tree_is_valid():
    assert validate_definition(rt.full_tree()).ok
    assert validate_definition(rt.sma_cross_tree()).ok


BUILDERS = {"full": rt.full_tree, "sma_cross": rt.sma_cross_tree, "scaled": rt.scaled_tree}


@pytest.mark.parametrize("which", sorted(BUILDERS))
def test_every_field_is_required_and_a_missing_one_is_reported_at_its_exact_path(which):
    base = BUILDERS[which]()
    count = 0
    for path, node in list(_walk(base)):
        for key in list(node):
            t = copy.deepcopy(base)
            del _get(t, path)[key]
            want = g.join_path((*path, key))
            got = errors(t)
            if key == "grammar_version":
                assert got == [("grammar_version", "grammar_version")]
            elif (key == "kind" and path[-1:] != ("volatility",)) or (key == "type" and "parameters" in path):
                # without its discriminator a node of a union cannot be read: the error is on the node itself
                assert (g.join_path(path), "schema.union_tag_not_found") in got, (want, got)
            else:
                assert (want, "schema.missing") in got, (want, got)
            count += 1
    assert count >= {"full": 60, "sma_cross": 20, "scaled": 30}[which]


def test_every_model_field_is_declared_without_default():
    for model in _V1_FIELDS:
        for name, f in model.model_fields.items():
            assert f.is_required(), f"{model.__name__}.{name} has a default: grammar v1 never injects a value"


def test_nullable_fields_must_be_written_explicitly():
    t = rt.tree(rt.cmp(rt.price(), ">", rt.ind("SMA", period=20)))
    del t["exit"]
    assert ("exit", "schema.missing") in errors(t)
    t["exit"] = None
    assert validate_definition(t).ok


@pytest.mark.parametrize("which", sorted(BUILDERS))
def test_unknown_keys_are_refused_at_their_exact_path(which):
    base = BUILDERS[which]()
    for path, _node in list(_walk(base)):
        t = copy.deepcopy(base)
        _get(t, path)["surplus"] = 1
        assert (g.join_path((*path, "surplus")), "schema.extra_forbidden") in errors(t), path


def test_scaled_operands_scale_only_an_indicator_or_a_price_once():
    sma = rt.ind("SMA", period=20)
    assert validate_definition(rt.tree(rt.cmp(rt.price(), ">", rt.scaled(sma, 1.02)))).ok
    nested = rt.tree(rt.cmp(rt.price(), ">", rt.scaled(rt.scaled(sma, 1.02), 2)))
    assert errors(nested) == [("entry.right.operand", "schema.union_tag_invalid")]
    constant = rt.tree(rt.cmp(rt.price(), ">", rt.scaled(rt.const(50.0, "price"), 2)))
    assert errors(constant) == [("entry.right.operand", "schema.union_tag_invalid")]


@pytest.mark.parametrize("factor", [0, 0.0, -1.02, float("inf"), float("nan"), True, "1.02", "$Band", None, [2]])
def test_scale_factor_is_a_finite_positive_number_or_a_parameter(factor):
    t = rt.tree(rt.cmp(rt.price(), ">", rt.scaled(rt.ind("SMA", period=20), factor)))
    assert errors(t) == [("entry.right.factor", "schema.value_error")]


def test_models_are_frozen():
    tree = read_definition(rt.full_tree())
    with pytest.raises(Exception, match="frozen"):
        tree.rebalance = "M"
    with pytest.raises(Exception, match="frozen"):
        tree.entry.conditions[0].left.lag = 3


@pytest.mark.parametrize("path, value, code", [
    (("entry", "left", "lag"), True, "schema.value_error"),
    (("entry", "left", "lag"), np.int64(1), "schema.value_error"),
    (("entry", "left", "lag"), -1, "schema.value_error"),
    (("entry", "left", "lag"), 1.0, "schema.value_error"),
    (("entry", "left", "lag"), "1", "schema.value_error"),
    (("entry", "left", "lag"), "$Fast", "schema.value_error"),
    (("entry", "left", "lag"), 1001, "schema.value_error"),
    (("entry", "right", "params", "period"), True, "schema.value_error"),
    (("entry", "right", "params", "period"), [20], "schema.value_error"),
    (("entry", "right", "params", "period"), float("nan"), "schema.value_error"),
    (("entry", "right", "params", "period"), "$", "schema.value_error"),
    (("entry", "right", "code"), "sma", "schema.string_pattern_mismatch"),
    (("entry", "right", "output"), "Value", "schema.string_pattern_mismatch"),
    (("entry", "op"), "==", "schema.literal_error"),
    (("entry", "left", "field"), "vwap", "schema.literal_error"),
    (("position", "side"), "short", "schema.literal_error"),
    (("position", "on_conflict"), "entry", "schema.literal_error"),
    (("position", "cooldown_bars"), -1, "schema.value_error"),
    (("rebalance",), "daily", "schema.literal_error"),
])
def test_scalars_are_never_coerced(path, value, code):
    t = rt.tree(rt.cmp(rt.price(), ">", rt.ind("SMA", period=20)))
    _get(t, path[:-1])[path[-1]] = value
    assert (g.join_path(path), code) in errors(t)


def test_constant_unit_value_and_persist_bars_are_checked_at_their_path():
    t = rt.tree(rt.persist(rt.cmp(rt.ind("RSI", period=14), ">", rt.const(True)), 0))
    got = errors(t)
    assert ("entry.condition.right.value", "schema.value_error") in got
    assert ("entry.bars", "schema.value_error") in got
    t = rt.tree(rt.cmp(rt.ind("RSI", period=14), ">", {"kind": "constant", "value": 1, "unit": "percent"}))
    assert ("entry.right.unit", "schema.literal_error") in errors(t)
    t = rt.tree(rt.cmp(rt.ind("RSI", period=14), ">", rt.const(float("inf"))))
    assert ("entry.right.value", "schema.value_error") in errors(t)


def test_exits_and_sizing_ranges_are_checked_at_their_path():
    t = rt.tree(rt.cmp(rt.price(), ">", rt.ind("SMA", period=20)),
                exits=[rt.stop_loss(1.0), {**rt.atr_stop(14, 0, True), "trailing": 1}, rt.take_profit(0),
                       rt.time_stop(0)],
                sizing=rt.fixed_fraction(1.5, max_positions=0))
    got = errors(t)
    for want in ("exits[0].fraction", "exits[1].multiple", "exits[1].trailing", "exits[2].fraction", "exits[3].bars",
                 "sizing.fraction", "sizing.max_positions"):
        assert (want, "schema.value_error") in got, want


@pytest.mark.parametrize("path, value", [
    (("exits", 0, "reference"), "fill_price"), (("exits", 0, "trigger"), "low"),
    (("exits", 1, "anchor"), "highest_high"),
    (("exits", 1, "atr"), "at_entry"), (("exits", 2, "anchor"), "highest_high"), (("sizing", "basis"), "all"),
    (("sizing", "selection"), "random"), (("sizing", "when_undefined"), "hold"), (("position", "side"), "short"),
])
def test_single_valued_fields_of_v1_accept_only_their_value(path, value):
    vol = rt.ind("VOLATILITY", period=20, returns="simple", ddof=1, periods_per_year=None)
    t = rt.tree(rt.cmp(rt.price(), ">", rt.ind("SMA", period=20)),
                exits=[rt.stop_loss(0.05), rt.atr_stop(14, 3, False), rt.trailing_stop(0.1)],
                sizing=rt.volatility_scaled(0.1, vol, 1) if path[-1] == "when_undefined" else rt.equal_weight())
    assert validate_definition(t).ok
    _get(t, path[:-1])[path[-1]] = value
    assert errors(t) == [(g.join_path(path), "schema.literal_error")]


def test_unknown_node_kinds_are_refused_at_the_node():
    t = rt.tree({"kind": "xor", "conditions": []})
    assert ("entry", "schema.union_tag_invalid") in errors(t)
    t = rt.tree(rt.cmp({"kind": "series", "lag": 0}, ">", rt.price()))
    assert ("entry.left", "schema.union_tag_invalid") in errors(t)
    t = rt.tree(rt.cmp(rt.price(), ">", rt.price("open")), exits=[{"kind": "margin_call"}])
    assert ("exits[0]", "schema.union_tag_invalid") in errors(t)


@pytest.mark.parametrize("version, message", [(None, "integer"), ("1", "integer"), (True, "integer"), (1.0, "integer"),
                                              (2, "unknown grammar_version 2"), (0, "unknown")])
def test_grammar_version_is_read_first(version, message):
    t = rt.tree(rt.cmp(rt.price(), ">", rt.ind("SMA", period=20)))
    if version is None:
        del t["grammar_version"]
    else:
        t["grammar_version"] = version
    rep = validate_definition(t)
    assert [(i.path, i.code) for i in rep.errors] == [("grammar_version", "grammar_version")]
    assert message in rep.errors[0].message


def test_a_tree_is_a_json_object():
    assert errors([1, 2]) == [("", "schema.type")]
    assert errors("tree") == [("", "schema.type")]


def test_rule_validation_error_is_a_domain_validation_error_and_pickles():
    with pytest.raises(g.RuleValidationError) as info:
        g.read_v1(rt.tree({"kind": "xor"}))
    assert isinstance(info.value, ValidationError)
    back = pickle.loads(pickle.dumps(info.value))
    assert back.issues == info.value.issues
    assert info.value.payload()["rule_errors"][0]["path"] == "entry"


# --- limits -----------------------------------------------------------------------------------------------------------


def _deep(n: int) -> dict:
    node = rt.cmp(rt.price(), ">", rt.price("open"))
    for _ in range(n - 1):
        node = rt.neg(node)
    return node


def test_raw_nesting_is_refused_by_the_prescan_without_recursion():
    node: dict = {"kind": "not"}
    cur = node
    for _ in range(10_000):
        cur["condition"] = {"kind": "not"}
        cur = cur["condition"]
    rep = validate_definition(rt.tree(node))
    assert [i.code for i in rep.errors] == ["limit_depth"]


def test_raw_width_and_container_count_are_bounded():
    wide = rt.tree(rt.all_of(*[rt.cmp(rt.price(), ">", rt.price("open"))] * (g.MAX_RAW_WIDTH + 1)))
    assert [i.code for i in validate_definition(wide).errors] == ["limit_width"]
    assert validate_definition(wide).errors[0].path == "entry.conditions"


def test_semantic_depth_limit_reports_the_first_node_too_deep():
    ok = rt.tree(_deep(g.MAX_DEPTH))
    assert validate_definition(ok).ok
    deep = rt.tree(_deep(g.MAX_DEPTH + 1))
    path = "entry" + ".condition" * g.MAX_DEPTH
    assert errors(deep) == [(path, "limit_depth")]


def test_group_size_limit():
    c = rt.cmp(rt.price(), ">", rt.price("open"))
    assert validate_definition(rt.tree(rt.all_of(*[c] * g.MAX_GROUP))).ok
    assert ("entry.conditions", "schema.too_long") in errors(rt.tree(rt.all_of(*[c] * (g.MAX_GROUP + 1))))
    assert ("entry.conditions", "schema.too_short") in errors(rt.tree(rt.all_of()))


def test_node_limit():
    c = rt.cmp(rt.price(), ">", rt.price("open"))            # 3 nodes
    group = rt.all_of(*[c] * 40)                              # 121 nodes
    t = rt.tree(rt.any_of(group, group, c, c, c))             # 1 + 242 + 9 + root/position/sizing 3 = 255
    assert validate_definition(t).ok
    t = rt.tree(rt.any_of(group, group, c, c, c, c))          # 258 > 256
    assert errors(t) == [("", "limit_nodes")]


def test_parameter_count_limit():
    params = {f"p{i}": rt.int_param(1, 0, 3) for i in range(g.MAX_PARAMETERS + 1)}
    entry = rt.all_of(*[rt.cmp(rt.price("close", f"$p{i}"), ">", rt.price("open")) for i in range(len(params))])
    assert ("parameters", "limit_parameters") in errors(rt.tree(entry, parameters=params))


def test_distinct_indicator_call_limit():
    calls = [rt.cmp(rt.price(), ">", rt.ind("SMA", period=p)) for p in range(1, g.MAX_INDICATOR_CALLS + 2)]
    assert errors(rt.tree(rt.all_of(*calls))) == [("", "limit_indicators")]
    assert validate_definition(rt.tree(rt.all_of(*calls[:g.MAX_INDICATOR_CALLS]))).ok


def test_warmup_limit_uses_the_upper_bounds_of_the_free_parameters():
    def nested(bars):
        node = rt.cmp(rt.price("close", 1000), ">", rt.ind("SMA", period=1000, lag=1000))      # 1999
        for _ in range(4):
            node = rt.persist(node, bars)
        return node
    assert validate_definition(rt.tree(nested(750))).ok                                           # 1999 + 4*749
    assert errors(rt.tree(nested(1000))) == [("", "limit_warmup")]                               # 5995 > 5000
    t = rt.tree(nested("$n"), parameters={"n": rt.int_param(10, 1, 1000)})
    rep = validate_definition(t)
    assert [(i.path, i.code) for i in rep.errors] == [("", "limit_warmup")]
