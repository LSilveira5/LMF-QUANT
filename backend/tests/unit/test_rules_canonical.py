"""B4.1.2 FROZEN canonical form of grammar v1 (review H5).

* literal pins: the canonical text AND the definition hash of representative trees, written out here - they must never
  change (a tree serialized today hashes the same forever);
* round trip ``read(json.loads(canonical(t))) == t`` and idempotence, on the pinned trees and on generated trees;
* independent of key order and of int/float spelling of the same number; sensitive to every field;
* the number format of version 1; the reader / writer registries are static literal dicts; the writer refuses a node
  whose fields changed; nothing is injected (a missing field is an error, never a default).
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest
from hypothesis import given, settings

from lmf_quant.strategies.rules import canonical as cn
from lmf_quant.strategies.rules import grammar as g
from lmf_quant.strategies.rules.canonical import canonical_json, canonical_text, definition_hash, read_definition
from tests import rules_trees as rt
from tests.rules_trees import cmp, const, ind, price

pytestmark = pytest.mark.strategy_research


def minimal_tree():
    return rt.tree(cmp(price(), ">", ind("SMA", period=20)))


def numbers_tree():
    rsi = ind("RSI", period=14)
    return rt.tree(rt.any_of(cmp(rsi, ">", const(0.1)), cmp(rsi, ">", const(1e-05)), cmp(rsi, ">", const(2.0)),
                             cmp(rsi, ">", const(-0.0)), cmp(rsi, ">", const(1e16)),
                             cmp(rsi, ">", const(123456789.125)),
                             cmp(rsi, ">", const(-2.5)), cmp(rsi, ">", const(1e300)), cmp(rsi, "<", const("$x"))),
                   None, parameters={"x": rt.float_param(0.1, -1.5, 1e3)},
                   sizing=rt.fixed_fraction(0.333))


def nested_tree():
    vol = ind("VOLATILITY", period="$w", returns="log", ddof=0, periods_per_year=None)
    return rt.tree(
        rt.any_of(rt.all_of(rt.neg(cmp(vol, ">", const(0.03))),
                            rt.persist(cmp(price("close"), ">=", ind("DONCHIAN", "upper", lag=1, period=20)), "$k")),
                  cmp(ind("MACD", "line", fast=12, slow=26, signal=9), "crosses_above",
                      ind("MACD", "signal", fast=12, slow=26, signal=9))),
        rt.persist(cmp(price("volume"), "<=", ind("VOLUME_SMA", period=10)), 2),
        parameters={"w": rt.int_param(20, 5, 60), "k": rt.int_param(3, 1, 10)},
        exits=[rt.time_stop("$k")], cooldown=1, rebalance="M")


TREES = {"minimal": minimal_tree, "sma_cross": rt.sma_cross_tree, "full": rt.full_tree, "numbers": numbers_tree,
         "nested": nested_tree, "scaled": rt.scaled_tree}

# canonical text and definition hash, frozen (B4.1.2, 2026-11-18; regenerated once before the freeze for the
# lead's audit decisions, nothing persisted yet). NEVER update these to make a test pass: a change
# means stored trees would hash differently (docs/STRATEGY_RULES.md, "Canonicalization and versioning").
PINS: dict[str, tuple[str, str]] = {
    'full': (
        '{"entry":{"conditions":[{"kind":"compare","left":{"field":"close","kind":"price","lag":0},"op":">","righ'
        't":{"code":"SMA","kind":"indicator","lag":0,"output":"value","params":{"period":50}}},{"bars":2,"conditi'
        'on":{"kind":"compare","left":{"code":"RSI","kind":"indicator","lag":0,"output":"value","params":{"period'
        '":14}},"op":"<","right":{"kind":"constant","unit":"ratio","value":"$oversold"}},"kind":"persist"},{"cond'
        'ition":{"kind":"compare","left":{"code":"VOLUME_SMA","kind":"indicator","lag":0,"output":"value","params'
        '":{"period":20}},"op":"<","right":{"kind":"constant","unit":"volume","value":1000}},"kind":"not"}],"kind'
        '":"and"},"exit":{"conditions":[{"kind":"compare","left":{"code":"RSI","kind":"indicator","lag":0,"output'
        '":"value","params":{"period":14}},"op":">","right":{"kind":"constant","unit":"ratio","value":70}},{"kind'
        '":"compare","left":{"field":"close","kind":"price","lag":0},"op":"crosses_below","right":{"field":"low",'
        '"kind":"price","lag":1}}],"kind":"or"},"exits":[{"fraction":"$stop","kind":"stop_loss","reference":"entr'
        'y_close","trigger":"close"},{"anchor":"highest_close","atr":"current","kind":"atr_stop","multiple":3,"pe'
        'riod":14,"reference":"entry_close","trailing":true,"trigger":"close"},{"anchor":"highest_close","fractio'
        'n":0.1,"kind":"trailing_stop","trigger":"close"},{"fraction":0.25,"kind":"take_profit","reference":"entr'
        'y_close","trigger":"close"},{"bars":60,"kind":"time_stop"},{"kind":"reversal"}],"grammar_version":1,"par'
        'ameters":{"oversold":{"default":30,"max":40,"min":10,"type":"float"},"stop":{"default":0.05,"max":0.2,"m'
        'in":0.01,"type":"float"}},"position":{"cooldown_bars":3,"on_conflict":"exit","side":"long"},"rebalance":'
        '"W","sizing":{"kind":"volatility_scaled","max_positions":10,"max_weight":0.5,"selection":"held_then_symb'
        'ol","target":0.15,"volatility":{"code":"VOLATILITY","kind":"indicator","lag":0,"output":"value","params"'
        ':{"ddof":1,"period":20,"periods_per_year":null,"returns":"simple"}},"when_undefined":"zero_weight"}}'
        , '663d41faf443749c53ae869389a17562c4019abf955a4d09dad6ecea65d68f7a'),
    'minimal': (
        '{"entry":{"kind":"compare","left":{"field":"close","kind":"price","lag":0},"op":">","right":{"code":"SMA'
        '","kind":"indicator","lag":0,"output":"value","params":{"period":20}}},"exit":null,"exits":[],"grammar_v'
        'ersion":1,"parameters":{},"position":{"cooldown_bars":0,"on_conflict":"exit","side":"long"},"rebalance":'
        '"D","sizing":{"basis":"active","kind":"equal_weight","max_positions":null,"selection":"held_then_symbol"'
        '}}'
        , 'b3c2abf342d146cd039ef19b98dbff0abf85d3d9d29bb20d067b5952d076a40d'),
    'nested': (
        '{"entry":{"conditions":[{"conditions":[{"condition":{"kind":"compare","left":{"code":"VOLATILITY","kind"'
        ':"indicator","lag":0,"output":"value","params":{"ddof":0,"period":"$w","periods_per_year":null,"returns"'
        ':"log"}},"op":">","right":{"kind":"constant","unit":"ratio","value":0.03}},"kind":"not"},{"bars":"$k","c'
        'ondition":{"kind":"compare","left":{"field":"close","kind":"price","lag":0},"op":">=","right":{"code":"D'
        'ONCHIAN","kind":"indicator","lag":1,"output":"upper","params":{"period":20}}},"kind":"persist"}],"kind":'
        '"and"},{"kind":"compare","left":{"code":"MACD","kind":"indicator","lag":0,"output":"line","params":{"fas'
        't":12,"signal":9,"slow":26}},"op":"crosses_above","right":{"code":"MACD","kind":"indicator","lag":0,"out'
        'put":"signal","params":{"fast":12,"signal":9,"slow":26}}}],"kind":"or"},"exit":{"bars":2,"condition":{"k'
        'ind":"compare","left":{"field":"volume","kind":"price","lag":0},"op":"<=","right":{"code":"VOLUME_SMA","'
        'kind":"indicator","lag":0,"output":"value","params":{"period":10}}},"kind":"persist"},"exits":[{"bars":"'
        '$k","kind":"time_stop"}],"grammar_version":1,"parameters":{"k":{"default":3,"max":10,"min":1,"type":"int'
        '"},"w":{"default":20,"max":60,"min":5,"type":"int"}},"position":{"cooldown_bars":1,"on_conflict":"exit",'
        '"side":"long"},"rebalance":"M","sizing":{"basis":"active","kind":"equal_weight","max_positions":null,"se'
        'lection":"held_then_symbol"}}'
        , '18b4ef6bc4b4eaeda6361a18bd84af643a5b270591a92aa1e0e81db1249a0e3a'),
    'numbers': (
        '{"entry":{"conditions":[{"kind":"compare","left":{"code":"RSI","kind":"indicator","lag":0,"output":"valu'
        'e","params":{"period":14}},"op":">","right":{"kind":"constant","unit":"ratio","value":0.1}},{"kind":"com'
        'pare","left":{"code":"RSI","kind":"indicator","lag":0,"output":"value","params":{"period":14}},"op":">",'
        '"right":{"kind":"constant","unit":"ratio","value":1e-05}},{"kind":"compare","left":{"code":"RSI","kind":'
        '"indicator","lag":0,"output":"value","params":{"period":14}},"op":">","right":{"kind":"constant","unit":'
        '"ratio","value":2}},{"kind":"compare","left":{"code":"RSI","kind":"indicator","lag":0,"output":"value","'
        'params":{"period":14}},"op":">","right":{"kind":"constant","unit":"ratio","value":0}},{"kind":"compare",'
        '"left":{"code":"RSI","kind":"indicator","lag":0,"output":"value","params":{"period":14}},"op":">","right'
        '":{"kind":"constant","unit":"ratio","value":1e+16}},{"kind":"compare","left":{"code":"RSI","kind":"indic'
        'ator","lag":0,"output":"value","params":{"period":14}},"op":">","right":{"kind":"constant","unit":"ratio'
        '","value":123456789.125}},{"kind":"compare","left":{"code":"RSI","kind":"indicator","lag":0,"output":"va'
        'lue","params":{"period":14}},"op":">","right":{"kind":"constant","unit":"ratio","value":-2.5}},{"kind":"'
        'compare","left":{"code":"RSI","kind":"indicator","lag":0,"output":"value","params":{"period":14}},"op":"'
        '>","right":{"kind":"constant","unit":"ratio","value":1e+300}},{"kind":"compare","left":{"code":"RSI","ki'
        'nd":"indicator","lag":0,"output":"value","params":{"period":14}},"op":"<","right":{"kind":"constant","un'
        'it":"ratio","value":"$x"}}],"kind":"or"},"exit":null,"exits":[],"grammar_version":1,"parameters":{"x":{"'
        'default":0.1,"max":1000,"min":-1.5,"type":"float"}},"position":{"cooldown_bars":0,"on_conflict":"exit","'
        'side":"long"},"rebalance":"D","sizing":{"fraction":0.333,"kind":"fixed_fraction","max_positions":null,"s'
        'election":"held_then_symbol"}}'
        , 'de22a076248e6184e85d4bbbc67ee442daeda88b7488f41c1687bfbb1c4ad6cb'),
    'scaled': (
        '{"entry":{"conditions":[{"kind":"compare","left":{"field":"close","kind":"price","lag":0},"op":">","righ'
        't":{"factor":1.02,"kind":"scaled","operand":{"code":"SMA","kind":"indicator","lag":0,"output":"value","p'
        'arams":{"period":50}}}},{"kind":"compare","left":{"field":"volume","kind":"price","lag":0},"op":">","rig'
        'ht":{"factor":2,"kind":"scaled","operand":{"code":"VOLUME_SMA","kind":"indicator","lag":0,"output":"valu'
        'e","params":{"period":20}}}},{"kind":"compare","left":{"code":"SMA","kind":"indicator","lag":0,"output":'
        '"value","params":{"period":10}},"op":">","right":{"factor":"$band","kind":"scaled","operand":{"code":"SM'
        'A","kind":"indicator","lag":0,"output":"value","params":{"period":50}}}}],"kind":"and"},"exit":{"kind":"'
        'compare","left":{"field":"close","kind":"price","lag":0},"op":"crosses_below","right":{"factor":0.99,"ki'
        'nd":"scaled","operand":{"field":"low","kind":"price","lag":1}}},"exits":[],"grammar_version":1,"paramete'
        'rs":{"band":{"default":1.05,"max":1.2,"min":1,"type":"float"}},"position":{"cooldown_bars":0,"on_conflic'
        't":"exit","side":"long"},"rebalance":"D","sizing":{"basis":"active","kind":"equal_weight","max_positions'
        '":null,"selection":"held_then_symbol"}}'
        , '6a8c1b7040fa0da35815e25544a3c07f5a751cd97673653872da7e778d6a3a47'),
    'sma_cross': (
        '{"entry":{"kind":"compare","left":{"code":"SMA","kind":"indicator","lag":0,"output":"value","params":{"p'
        'eriod":"$fast"}},"op":"crosses_above","right":{"code":"SMA","kind":"indicator","lag":0,"output":"value",'
        '"params":{"period":"$slow"}}},"exit":{"kind":"compare","left":{"code":"SMA","kind":"indicator","lag":0,"'
        'output":"value","params":{"period":"$fast"}},"op":"crosses_below","right":{"code":"SMA","kind":"indicato'
        'r","lag":0,"output":"value","params":{"period":"$slow"}}},"exits":[],"grammar_version":1,"parameters":{"'
        'fast":{"default":10,"max":50,"min":2,"type":"int"},"slow":{"default":30,"max":200,"min":20,"type":"int"}'
        '},"position":{"cooldown_bars":0,"on_conflict":"exit","side":"long"},"rebalance":"D","sizing":{"basis":"a'
        'ctive","kind":"equal_weight","max_positions":null,"selection":"held_then_symbol"}}'
        , '1d7118c7824836f34d8007b8e8f0946a50b009f38abeec0139ce399b11ef1d33'),
}


@pytest.mark.parametrize("name", sorted(TREES))
def test_canonical_text_and_hash_are_pinned_literally(name):
    text = canonical_text(TREES[name]())
    assert text == PINS[name][0]
    assert definition_hash(TREES[name]()) == PINS[name][1]
    assert hashlib.sha256(PINS[name][0].encode("ascii")).hexdigest() == PINS[name][1]


def test_the_pinned_texts_are_read_back_by_the_frozen_reader():
    """The pins themselves (not the builders) parse, validate and re-serialize to the same bytes."""
    for name, (text, h) in PINS.items():
        tree = read_definition(json.loads(text))
        assert canonical_text(tree) == text and definition_hash(tree) == h, name


@pytest.mark.parametrize("name", sorted(TREES))
def test_round_trip_and_idempotence(name):
    tree = read_definition(TREES[name]())
    text = canonical_text(tree)
    back = read_definition(json.loads(text))
    assert back == tree
    assert canonical_text(back) == text
    assert canonical_json(tree) == json.loads(text)


@settings(derandomize=True, max_examples=150, deadline=None)
@given(rt.trees(depth=4))
def test_round_trip_of_generated_trees(raw):
    tree = read_definition(raw)
    text = canonical_text(tree)
    assert read_definition(json.loads(text)) == tree
    assert canonical_text(json.loads(text)) == text
    assert canonical_text(_reversed_keys(raw)) == text


def _reversed_keys(node):
    if isinstance(node, dict):
        return {k: _reversed_keys(node[k]) for k in reversed(list(node))}
    if isinstance(node, list):
        return [_reversed_keys(v) for v in node]
    return node


def test_key_order_does_not_matter_array_order_does():
    t = rt.full_tree()
    assert definition_hash(_reversed_keys(t)) == definition_hash(t)
    swapped = copy.deepcopy(t)
    swapped["entry"]["conditions"].reverse()
    assert definition_hash(swapped) != definition_hash(t)


def test_the_same_number_hashes_the_same_whatever_its_spelling():
    """In real slots 1 and 1.0 are the same value and the same text; inside indicator params an integral float is
    refused at read, so a refused tree (period 20.0) can never share the text of a valid one (period 20)."""
    a = rt.tree(cmp(ind("BOLLINGER", "percent_b", period=20, num_std=2, ddof=0), ">", const(1)))
    b = rt.tree(cmp(ind("BOLLINGER", "percent_b", period=20, num_std=2, ddof=0), ">", const(1.0)))
    assert canonical_text(a) == canonical_text(b)
    assert read_definition(a) == read_definition(b)
    with pytest.raises(g.RuleValidationError):
        canonical_text(rt.tree(cmp(price(), ">", ind("SMA", period=20.0))))


@pytest.mark.parametrize("value, text", [
    (0, "0"), (7, "7"), (-3, "-3"), (2.0, "2"), (-0.0, "0"), (0.0, "0"), (0.1, "0.1"), (1e-05, "1e-05"),
    (2.5e-07, "2.5e-07"), (1e16, "1e+16"), (2.0 ** 53, "9007199254740992.0"), (2.0 ** 53 - 1, "9007199254740991"),
    (123456789.125, "123456789.125"), (1 / 3, "0.3333333333333333"), (-1e300, "-1e+300"), (10 ** 20, str(10 ** 20)),
])
def test_number_format_of_version_1(value, text):
    assert cn._v1_number(value) == text
    assert json.loads(text) == value


def test_non_finite_numbers_and_booleans_are_not_numbers():
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            cn._v1_number(bad)
    with pytest.raises(TypeError):
        cn._v1_number(True)
    assert cn._v1_value(True) == "true" and cn._v1_value(None) == "null"


def test_strings_are_ascii_json():
    assert cn._v1_string('a"b\\c') == '"a\\"b\\\\c"'
    assert cn._v1_string("é") == '"\\u00e9"'


def test_every_field_change_changes_the_hash():
    base = rt.full_tree()
    h0 = definition_hash(base)
    seen = {h0}
    changes = 0

    def leaves(node, path=()):
        if isinstance(node, dict):
            for k, v in node.items():
                yield from leaves(v, (*path, k))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                yield from leaves(v, (*path, i))
        else:
            yield path, node

    alternatives = {int: lambda v: v + 1, float: lambda v: v / 2, bool: lambda v: not v}
    for path, value in list(leaves(base)):
        if type(value) not in alternatives or path[-1] in ("grammar_version",):
            continue
        t = copy.deepcopy(base)
        node = t
        for p in path[:-1]:
            node = node[p]
        node[path[-1]] = alternatives[type(value)](value)
        if not validate_ok(t):
            continue
        h = definition_hash(t)
        assert h not in seen, path
        seen.add(h)
        changes += 1
    assert changes >= 15


def validate_ok(t) -> bool:
    from lmf_quant.strategies.rules.validate import validate_definition

    return validate_definition(t).ok


def test_nothing_is_injected_on_read():
    """No model field has a default, the reader refuses an incomplete tree, and the canonical text holds exactly the
    keys the author wrote."""
    for model in cn._V1_FIELDS:
        assert all(f.is_required() for f in model.model_fields.values()), model.__name__
    t = minimal_tree()
    del t["entry"]["left"]["lag"]
    with pytest.raises(g.RuleValidationError) as info:
        read_definition(t)
    assert [(i.path, i.code) for i in info.value.issues] == [("entry.left.lag", "schema.missing")]
    for factory in TREES.values():
        raw = factory()
        assert _keys(json.loads(canonical_text(raw))) == _keys(raw)


def _keys(node, path=()):
    out = set()
    if isinstance(node, dict):
        for k, v in node.items():
            out.add((*path, k))
            out |= _keys(v, (*path, k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out |= _keys(v, (*path, i))
    return out


def test_the_writer_refuses_a_node_whose_fields_changed(monkeypatch):
    fields = dict(cn._V1_FIELDS)
    fields[g.PriceOperand] = ("field", "kind")                       # as if "lag" had been added after v1
    monkeypatch.setattr(cn, "_V1_FIELDS", fields)
    with pytest.raises(RuntimeError, match="new grammar version"):
        canonical_text(minimal_tree())


def test_the_v1_field_table_matches_the_models_exactly():
    for model, fields in cn._V1_FIELDS.items():
        assert tuple(sorted(model.model_fields)) == fields, model.__name__


def test_reader_and_writer_registries_are_static_literal_dicts():
    tree = ast.parse(Path(cn.__file__).read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in (
                "READERS", "WRITERS"):
            assert isinstance(node.value, ast.Dict)
            found[node.targets[0].id] = [(k.value, v.id) for k, v in zip(node.value.keys, node.value.values,
                                                                         strict=True)]
    assert found == {"READERS": [(1, "read_v1")], "WRITERS": [(1, "write_v1")]}
    assert cn.READERS == {1: g.read_v1} and cn.WRITERS == {1: cn.write_v1}


def test_unknown_versions_cannot_be_written_or_read():
    with pytest.raises(g.RuleValidationError):
        read_definition({**minimal_tree(), "grammar_version": 2})
    tree = read_definition(minimal_tree())
    with pytest.raises(ValueError):
        cn.write_v1(tree.model_copy(update={"grammar_version": 2}))


def test_definition_hash_is_the_sha256_of_the_canonical_text():
    for factory in TREES.values():
        assert definition_hash(factory()) == hashlib.sha256(canonical_text(factory()).encode("ascii")).hexdigest()
