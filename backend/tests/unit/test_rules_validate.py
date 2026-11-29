"""B4.1.2 semantic validation: every rule with its exact path and code, the unit-class matrix, the structured warnings,
free parameters (declared / used / typed / bounded / substituted), and the exact warm-up of whole trees.
"""

from __future__ import annotations

import itertools

import pytest

from lmf_quant.strategies.indicators.registry import INDICATORS
from lmf_quant.strategies.rules import grammar as g
from lmf_quant.strategies.rules.canonical import definition_hash, read_definition
from lmf_quant.strategies.rules.validate import (
    check_assignment,
    require_valid,
    substitute,
    tree_warmup,
    validate_definition,
)
from tests import rules_trees as rt
from tests.rules_trees import cmp, const, ind, price, scaled

pytestmark = pytest.mark.strategy_research
CLOSE = price("close")


def errors(raw):
    return [(i.path, i.code) for i in validate_definition(raw).errors]


def warnings(raw):
    return [(i.path, i.code) for i in validate_definition(raw).warnings]


def entry(condition, **kw):
    return rt.tree(condition, rt.cmp(price(), "<", price("open")), **kw)


# --- indicators -------------------------------------------------------------------------------------------------------


def test_unknown_indicator_and_output():
    assert errors(entry(cmp(CLOSE, ">", ind("SMAX", period=20)))) == [("entry.right.code", "unknown_indicator")]
    assert errors(entry(cmp(CLOSE, ">", ind("SMA", "upper", period=20)))) == [("entry.right.output", "unknown_output")]


def test_indicator_parameters_must_be_complete():
    assert errors(entry(cmp(CLOSE, ">", ind("SMA")))) == [("entry.right.params", "missing_params")]
    rep = validate_definition(entry(cmp(CLOSE, ">", ind("MACD", "line", fast=12, slow=26))))
    assert [(i.path, i.code) for i in rep.errors] == [("entry.right.params", "missing_params")]
    assert "signal" in rep.errors[0].message
    vol = ind("VOLATILITY", period=20, returns="simple", ddof=1)       # periods_per_year: null must be written
    assert ("entry.left.params", "missing_params") in errors(entry(cmp(vol, ">", const(0.2))))


@pytest.mark.parametrize("params, path", [
    ({"period": 0}, "entry.right.params.period"),
    ({"period": 1001}, "entry.right.params.period"),
    ({"period": "20"}, "entry.right.params.period"),
    ({"period": None}, "entry.right.params.period"),
    ({"period": 20, "window": 3}, "entry.right.params.window"),
])
def test_indicator_parameters_are_validated_by_the_indicator(params, path):
    assert (path, "invalid_params") in errors(entry(cmp(CLOSE, ">", {**ind("SMA"), "params": params})))


def test_cross_field_indicator_constraints_are_enforced():
    t = entry(cmp(ind("MACD", "line", fast=26, slow=12, signal=9), ">", const(0, "price")))
    assert ("entry.left.params", "invalid_params") in errors(t)


def test_literal_parameters_refuse_booleans_and_wrong_strings():
    bad = ind("VOLATILITY", period=20, returns="arith", ddof=1, periods_per_year=None)
    assert ("entry.left.params.returns", "invalid_params") in errors(entry(cmp(bad, ">", const(0.1))))
    t = entry(cmp(ind("BOLLINGER", "percent_b", period=20, num_std=2, ddof=1), ">", const(0.5)))
    assert validate_definition(t).ok                                              # int 2 is a real, ddof 1 valid


# --- unit classes -----------------------------------------------------------------------------------------------------

OPERANDS = {
    "price": [price("close"), price("high", 1), ind("SMA", period=5), ind("ATR", period=5), ind("MACD", "line", fast=2,
                                                                                               slow=4, signal=2),
              ind("BOLLINGER", "upper", period=5, num_std=2, ddof=0), scaled(price("close"), 1.02),
              scaled(ind("SMA", period=5, lag=1), 0.5), const(50.0, "price")],
    "ratio": [ind("RSI", period=5), ind("ROC", period=3), ind("BOLLINGER", "percent_b", period=5, num_std=2, ddof=0),
              ind("STOCHASTIC", "k", k_period=5, d_period=3), ind("RELATIVE_VOLUME", period=5),
              scaled(ind("RSI", period=5), 2), const(30)],
    "volume": [price("volume"), ind("VOLUME_SMA", period=5), ind("OBV"), scaled(ind("VOLUME_SMA", period=5), 2),
               const(1e5, "volume")],
    "price_volume": [const(1e7, "price_volume")],
}
FLAT = [(unit, op) for unit, ops in OPERANDS.items() for op in ops]


@pytest.mark.parametrize("op_name", ["<", "crosses_above"])
def test_unit_class_matrix(op_name):
    """Every pair of operands: valid iff same unit class (and not two constants)."""
    for (ua, a), (ub, b) in itertools.product(FLAT, FLAT):
        got = errors(entry(cmp(a, op_name, b)))
        if a["kind"] == "constant" and b["kind"] == "constant":
            assert got == [("entry", "constant_comparison")], (a, b)
        elif ua != ub:
            assert got == [("entry", "unit_mismatch")], (a, b, got)
        else:
            assert got == [], (a, b, got)


def test_unit_mismatch_message_names_both_sides():
    rep = validate_definition(entry(cmp(ind("RSI", period=14), ">", ind("SMA", period=20))))
    assert "RSI.value (ratio)" in rep.errors[0].message and "SMA.value (price)" in rep.errors[0].message


# --- warnings ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cond, expected", [
    (cmp(CLOSE, ">", const(50.0, "price")), [("entry", "scale_dependent_constant"), ("entry", "additive_dependent")]),
    (cmp(CLOSE, ">", const(0, "price")), [("entry", "additive_dependent")]),                 # sign test: scale-free
    (cmp(ind("MACD", "hist", fast=2, slow=4, signal=2), ">", const(0, "price")), []),       # difference vs 0: both
    (cmp(ind("MACD", "line", fast=2, slow=4, signal=2), ">", const(1.5, "price")),
     [("entry", "scale_dependent_constant")]),
    (cmp(ind("RSI", period=14), "<", const(30)), []),
    (cmp(price("volume"), ">", const(1e5, "volume")), [("entry", "scale_dependent_constant")]),
    (cmp(price("volume"), ">", ind("VOLUME_SMA", period=20)), []),
    (cmp(CLOSE, "crosses_above", ind("SMA", period=20)), []),                                # both shift
    (cmp(CLOSE, ">", ind("ATR", period=14)), [("entry", "additive_dependent")]),              # level vs difference
    (cmp(ind("ROC", period=10), ">", const(0)), [("entry.left", "additive_unsafe")]),
    (cmp(ind("BOLLINGER", "bandwidth", period=20, num_std=2, ddof=0), "<", const(0.05)), [("entry.left",
                                                                                              "additive_unsafe")]),
    (cmp(ind("BOLLINGER", "percent_b", period=20, num_std=2, ddof=0), "<", const(0.05)), []),
    # scaled operands: unit class preserved; a level scaled by k moves by k x c under an additive adjustment
    (cmp(CLOSE, ">", scaled(ind("SMA", period=20), 1.02)), [("entry", "additive_dependent")]),
    (cmp(ind("SMA", period=10), ">", scaled(ind("SMA", period=50), 1.05)), [("entry", "additive_dependent")]),
    (cmp(scaled(ind("SMA", period=10), 1.02), ">", scaled(ind("EMA", period=50), 1.02)), []),       # same factor
    (cmp(scaled(ind("SMA", period=10), 1.0), ">", CLOSE), []),                                     # factor 1
    (cmp(price("volume"), ">", scaled(ind("VOLUME_SMA", period=20), 2)), []),
    (cmp(scaled(ind("ATR", period=14), 1.5), "<", ind("TRUE_RANGE")), []),                        # both invariant
    (cmp(CLOSE, ">", scaled(ind("ATR", period=14), 3)), [("entry", "additive_dependent")]),
    (cmp(scaled(ind("ROC", period=10), 2), ">", const(0)), [("entry.left.operand", "additive_unsafe")]),
    (cmp(scaled(CLOSE, 2), ">", const(50.0, "price")), [("entry", "scale_dependent_constant"),
                                                         ("entry", "additive_dependent")]),
])
def test_structured_warnings(cond, expected):
    rep = validate_definition(entry(cond))
    assert rep.ok, rep.errors
    assert sorted((i.path, i.code) for i in rep.warnings) == sorted(expected)


def test_scaled_operands_with_a_free_factor():
    params = {"k": rt.float_param(1.05, 1.0, 1.2)}
    same = entry(cmp(scaled(ind("SMA", period=10), "$k"), ">", scaled(ind("EMA", period=50), "$k")), parameters=params)
    assert validate_definition(same).ok and warnings(same) == []
    other = entry(cmp(ind("SMA", period=10), ">", scaled(ind("SMA", period=50), "$k")), parameters=params)
    assert warnings(other) == [("entry", "additive_dependent")]
    zero = entry(cmp(CLOSE, ">", scaled(ind("SMA", period=50), "$k")), parameters={"k": rt.float_param(1.0, 0.0, 2.0)})
    assert errors(zero) == [("entry.right.factor", "param_bounds")]
    undeclared = entry(cmp(CLOSE, ">", scaled(ind("SMA", period=50), "$k")))
    assert errors(undeclared) == [("entry.right.factor", "param_undeclared")]
    concrete = substitute(read_definition(other), {"k": 1.1})
    assert concrete.entry.right.factor == 1.1 and concrete.entry.right.operand.params == {"period": 50}
    t = entry(cmp(scaled(ind("RSI", period=14), 2), ">", ind("SMA", period=20)))
    assert errors(t) == [("entry", "unit_mismatch")]
    t = entry(cmp(CLOSE, ">", scaled(ind("SMAX", period=20), 2)))
    assert errors(t) == [("entry.right.operand.code", "unknown_indicator")]
    rep = validate_definition(rt.scaled_tree())          # SMA(50), VOLUME_SMA(20), SMA(10): scaled ones count
    assert rep.ok and rep.indicator_calls == 3 and rep.warmup == 49


def test_no_exit_warning():
    assert warnings(rt.tree(cmp(CLOSE, ">", ind("SMA", period=20)))) == [("exit", "no_exit")]
    t = rt.tree(cmp(CLOSE, ">", ind("SMA", period=20)), exits=[rt.time_stop(5)])
    assert warnings(t) == []


def test_sizing_volatility_must_be_annualized_by_the_run():
    vol = ind("VOLATILITY", period=20, returns="simple", ddof=1, periods_per_year=252)
    t = entry(cmp(CLOSE, ">", ind("SMA", period=20)),
              sizing=rt.volatility_scaled(0.1, vol, 1))
    assert errors(t) == [("sizing.volatility.params.periods_per_year", "sizing_volatility")]
    t["sizing"]["volatility"] = ind("SMA", period=20)
    assert errors(t) == [("sizing.volatility.code", "sizing_volatility")]
    t["sizing"]["volatility"] = ind("VOLATILITY", period=0, returns="simple", ddof=1, periods_per_year=None)
    assert errors(t) == [("sizing.volatility.params.period", "invalid_params")]


def test_integral_floats_in_indicator_params_are_refused_at_read():
    got = errors(entry(cmp(CLOSE, ">", ind("SMA", period=20.0))))
    assert got == [("entry.right.params.period", "schema.value_error")]
    assert validate_definition(entry(cmp(CLOSE, ">", ind("BOLLINGER", "upper", period=20, num_std=2.5, ddof=0)))).ok


def test_free_parameter_types_against_literal_and_integer_indicator_fields():
    boll = ind("BOLLINGER", "upper", period=20, num_std=2, ddof="$d")
    for param, code in ((rt.float_param(0.0, 0.0, 1.0), "param_type"), (rt.int_param(0, 0, 2), "param_bounds"),
                        (rt.int_param(1, 1, 1), None), (rt.int_param(0, 0, 1), None)):
        got = errors(entry(cmp(CLOSE, ">", boll), parameters={"d": param}))
        assert got == ([] if code is None else [("entry.right.params.ddof", code)]), (param, got)
    t = entry(cmp(CLOSE, ">", ind("BOLLINGER", "upper", period=20, num_std="$k", ddof=0)),
              parameters={"k": rt.int_param(2, 1, 3)})
    assert validate_definition(t).ok                                 # an int parameter may feed a real field


def test_exits_block_is_written_in_exit_kinds_order():
    base = cmp(CLOSE, ">", ind("SMA", period=20))
    assert validate_definition(entry(base, exits=[rt.stop_loss(0.05), rt.take_profit(0.2), rt.reversal()])).ok
    t = entry(base, exits=[rt.take_profit(0.2), rt.stop_loss(0.05)])
    assert errors(t) == [("exits[1]", "exits_order")]
    t = entry(base, exits=[rt.stop_loss(0.05), rt.reversal(), rt.time_stop(5)])
    assert errors(t) == [("exits[2]", "exits_order")]


def test_max_positions_slot():
    t = entry(cmp(CLOSE, ">", ind("SMA", period=20)), sizing=rt.equal_weight("$m"),
              parameters={"m": rt.int_param(5, 1, 20)})
    assert validate_definition(t).ok
    t["parameters"]["m"] = rt.int_param(5, 0, 20)
    assert errors(t) == [("sizing.max_positions", "param_bounds")]
    t["parameters"]["m"] = rt.float_param(5.0, 1.0, 20.0)
    assert errors(t) == [("sizing.max_positions", "param_type")]
    assert validate_definition(entry(cmp(CLOSE, ">", ind("SMA", period=20)), sizing=rt.fixed_fraction(0.1, 3))).ok


def test_degenerate_trees_warn():
    c = cmp(CLOSE, ">", ind("SMA", period=20))
    assert ("exit", "entry_equals_exit") in warnings(rt.tree(c, c))
    for op in (">", "crosses_above", ">="):
        assert ("entry", "degenerate_condition") in warnings(entry(cmp(CLOSE, op, CLOSE)))
    assert ("entry", "degenerate_condition") not in warnings(entry(cmp(CLOSE, ">", price("close", 1))))


def test_history_dependent_output_warns_wherever_compared():
    obv = ind("OBV")
    assert ("entry.left", "history_dependent") in warnings(entry(cmp(obv, ">", const(0, "volume"))))
    assert ("entry.left", "history_dependent") in warnings(entry(cmp(obv, ">", ind("OBV", lag=5))))
    assert ("entry.left.operand", "history_dependent") in warnings(entry(cmp(scaled(obv, 2), ">", price("volume"))))
    assert not [w for w in warnings(entry(cmp(price("volume"), ">", ind("VOLUME_SMA", period=5))))
                if w[1] == "history_dependent"]


def test_exits_block_validation():
    base = cmp(CLOSE, ">", ind("SMA", period=20))
    t = entry(base, exits=[rt.stop_loss(0.05), rt.stop_loss(0.1)])
    assert errors(t) == [("exits[1]", "duplicate_exit")]
    t = entry(base, exits=[rt.atr_stop(600, 2, False)])
    assert errors(t) == [("exits[0].period", "invalid_params")]
    assert validate_definition(rt.full_tree()).ok


# --- free parameters --------------------------------------------------------------------------------------------------


def test_free_parameters_declared_used_and_not_reserved():
    t = entry(cmp(CLOSE, ">", ind("SMA", period="$n")))
    assert errors(t) == [("entry.right.params.period", "param_undeclared")]
    t = entry(cmp(CLOSE, ">", ind("SMA", period=20)), parameters={"n": rt.int_param(5, 1, 9)})
    assert errors(t) == [("parameters.n", "param_unused")]
    # grids address free parameters as "$name": no name is reserved (M5, final)
    t = entry(cmp(CLOSE, ">", ind("SMA", period="$entry")), parameters={"entry": rt.int_param(5, 1, 9)})
    assert validate_definition(t).ok
    t = entry(cmp(CLOSE, ">", ind("SMA", period=20)), parameters={"Bad": rt.int_param(5, 1, 9)})
    assert ("parameters.Bad", "schema.string_pattern_mismatch") in errors(t)


def test_parameter_declarations():
    t = entry(cmp(CLOSE, ">", ind("SMA", period="$n")), parameters={"n": rt.int_param(50, 1, 9)})
    assert errors(t) == [("parameters.n", "schema.value_error")]
    t = entry(cmp(CLOSE, ">", ind("SMA", period="$n")), parameters={"n": rt.int_param(5.0, 1, 9)})
    assert ("parameters.n.default", "schema.value_error") in errors(t)
    t = entry(cmp(CLOSE, ">", ind("SMA", period="$n")), parameters={"n": {"type": "int", "default": 5, "min": 1}})
    assert ("parameters.n.max", "schema.missing") in errors(t)


@pytest.mark.parametrize("where, param, path, code", [
    ("lag", rt.float_param(1.0, 0.0, 2.0), "entry.left.lag", "param_type"),
    ("lag", rt.int_param(1, -1, 2), "entry.left.lag", "param_bounds"),
    ("persist", rt.int_param(2, 0, 5), "entry.bars", "param_bounds"),
    ("persist", rt.float_param(2.0, 1.0, 5.0), "entry.bars", "param_type"),
    ("cooldown", rt.int_param(2, 0, 2000), "position.cooldown_bars", "param_bounds"),
    ("stop", rt.float_param(0.05, 0.01, 1.0), "exits[0].fraction", "param_bounds"),
    ("stop", rt.int_param(0, 0, 0), "exits[0].fraction", "param_bounds"),
    ("sma", rt.float_param(20.0, 10.0, 30.0), "entry.right.params.period", "param_type"),
    ("sma", rt.int_param(20, 0, 30), "entry.right.params.period", "invalid_params"),
    ("sma", rt.int_param(20, 10, 1001), "entry.right.params.period", "invalid_params"),
])
def test_free_parameters_typed_and_bounded_by_their_position(where, param, path, code):
    left = price("close", "$p" if where == "lag" else 0)
    right = ind("SMA", period="$p" if where == "sma" else 20)
    c = cmp(left, ">", right)
    if where == "persist":
        c = rt.persist(c, "$p")
    t = entry(c, parameters={"p": param}, cooldown="$p" if where == "cooldown" else 0,
              exits=[rt.stop_loss("$p")] if where == "stop" else ())
    assert (path, code) in errors(t), errors(t)


def test_indicator_parameter_box_is_checked_at_every_corner():
    macd = ind("MACD", "line", fast="$f", slow="$s", signal=9)
    params = {"f": rt.int_param(12, 2, 30), "s": rt.int_param(26, 20, 40)}
    rep = validate_definition(entry(cmp(macd, ">", const(0, "price")), parameters=params))
    assert [(i.path, i.code) for i in rep.errors] == [("entry.left.params", "invalid_params")]
    assert "$f=30, $s=20" in rep.errors[0].message
    params["s"] = rt.int_param(40, 31, 60)
    assert validate_definition(entry(cmp(macd, ">", const(0, "price")), parameters=params)).ok


def test_too_many_free_parameters_in_one_call(monkeypatch):
    from lmf_quant.strategies.rules import validate as v

    params = {"a": rt.int_param(5, 2, 9), "b": rt.int_param(20, 10, 30)}
    t = entry(cmp(ind("MACD", "line", fast="$a", slow="$b", signal=9), ">", const(0, "price")), parameters=params)
    assert validate_definition(t).ok
    monkeypatch.setattr(v, "MAX_REFS_PER_CALL", 1)          # no indicator of the library has more than 4 numeric params
    assert errors(t) == [("entry.left.params", "limit_refs")]


def test_substitution_replaces_every_reference_and_keeps_types():
    tree = read_definition(rt.full_tree())
    concrete = substitute(tree, {"oversold": 25})
    assert concrete.parameters == {}
    assert concrete.entry.conditions[1].condition.right.value == 25.0
    assert concrete.exits[0].fraction == 0.05
    s = substitute(read_definition(rt.sma_cross_tree()), {"slow": 40})
    assert s.entry.left.params == {"period": 10} and s.entry.right.params == {"period": 40}
    assert type(s.entry.right.params["period"]) is int
    assert validate_definition(s).ok


@pytest.mark.parametrize("assignment, code", [
    ({"nope": 3}, "assignment_unknown"), ({"fast": 2.0}, "assignment_type"), ({"fast": True}, "assignment_type"),
    ({"fast": 51}, "assignment_bounds"), ({"fast": 1}, "assignment_bounds"), ({"fast": "5"}, "assignment_type"),
])
def test_assignment_is_checked(assignment, code):
    tree = read_definition(rt.sma_cross_tree())
    with pytest.raises(g.RuleValidationError) as info:
        check_assignment(tree, assignment)
    assert [(i.path, i.code) for i in info.value.issues] == [(f"parameters.{next(iter(assignment))}", code)]


def test_float_parameters_accept_integers():
    t = read_definition(rt.full_tree())
    assert check_assignment(t, {"oversold": 20})["oversold"] == 20.0


# --- warm-up ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cond, w", [
    (cmp(price("close", 3), ">", price("open")), 3),
    (cmp(CLOSE, ">", ind("SMA", period=20)), 19),
    (cmp(CLOSE, ">", ind("SMA", period=20, lag=2)), 21),
    (cmp(ind("SMA", period=5), "crosses_above", ind("SMA", period=20)), 20),
    (cmp(ind("RSI", period=14), "crosses_below", const(70)), 15),
    (rt.persist(cmp(ind("RSI", period=14), "<", const(30)), 3), 16),
    (rt.persist(rt.persist(cmp(price("close", 1), ">", price("open")), 2), 3), 4),
    (rt.all_of(cmp(CLOSE, ">", ind("EMA", period=10)), rt.neg(cmp(ind("ROC", period=12), "<", const(0)))), 12),
    (rt.any_of(cmp(ind("MACD", "signal", fast=12, slow=26, signal=9), "<",
                   ind("MACD", "line", fast=12, slow=26, signal=9)), cmp(CLOSE, ">", const(0, "price"))), 33),
    (cmp(ind("STOCHASTIC", "d", k_period=14, d_period=3), ">", const(80)), 15),
    (cmp(price("volume"), ">", ind("RELATIVE_VOLUME", period=20, lag=1)), None),
    (cmp(CLOSE, ">", scaled(ind("SMA", period=20, lag=2), 1.5)), 21),
    (cmp(scaled(price("close", 3), 0.5), "crosses_above", ind("EMA", period=2)), 4),
])
def test_warmup_of_conditions_by_hand(cond, w):
    rep = validate_definition(rt.tree(cond, cmp(price(), "<", price("open"))))
    if w is None:
        assert not rep.ok                                 # volume vs ratio: refused
        return
    assert rep.ok, rep.errors
    assert rep.warmup == rep.warmup_parts["entry"] == w


def test_warmup_of_the_whole_tree_is_the_max_over_its_parts():
    rep = validate_definition(rt.full_tree())
    # entry: SMA(50) 49, persist(RSI14 < x, 2) 15, VOLUME_SMA(20) 19 -> 49; exit: RSI 14, cross close/low lag1 -> 2;
    # exits: ATR(14) 14; sizing: VOLATILITY(20) 20
    assert dict(rep.warmup_parts) == {"entry": 49, "exit": 14, "exits": 14, "sizing": 20, "total": 49}
    assert rep.warmup == rep.warmup_max == 49
    rep = validate_definition(rt.sma_cross_tree())
    assert (rep.warmup, rep.warmup_max) == (30, 200)                 # SMA(30) cross: 29 + 1; at slow = 200: 199 + 1
    t = rt.tree(cmp(CLOSE, ">", ind("SMA", period=20)), exits=[rt.atr_stop("$a", 2, True)],
                parameters={"a": rt.int_param(14, 5, 100)})
    rep = validate_definition(t)
    assert rep.warmup_parts["exits"] == 14 and rep.warmup == 19 and rep.warmup_max == 100


def test_warmup_requires_a_concrete_tree():
    with pytest.raises(ValueError, match="concrete"):
        tree_warmup(read_definition(rt.sma_cross_tree()))


def test_indicator_warmups_are_non_decreasing_in_every_integer_parameter():
    """Justifies ``warmup_max`` (all free parameters at their upper bound) as the maximum over the parameter box."""
    for code, spec in INDICATORS.items():
        base = spec.Params().model_dump()
        for name, f in spec.Params.model_fields.items():
            if f.annotation is not int:
                continue
            lo = next((m.ge for m in f.metadata if hasattr(m, "ge")), 1)
            hi = min(next((m.le for m in f.metadata if hasattr(m, "le")), 50), 60)
            prev = None
            for v in range(lo, hi + 1):
                try:
                    w = spec.output_warmups({**base, name: v})
                except Exception:
                    continue                       # e.g. MACD fast >= slow
                if prev is not None:
                    assert all(w[o] >= prev[o] for o in w), (code, name, v)
                prev = w


def test_report_carries_the_definition_hash_and_require_valid_raises():
    t = rt.full_tree()
    assert validate_definition(t).definition_hash == definition_hash(t)
    with pytest.raises(g.RuleValidationError) as info:
        require_valid(entry(cmp(CLOSE, ">", ind("SMAX", period=2))))
    assert info.value.issues[0].path == "entry.right.code"
