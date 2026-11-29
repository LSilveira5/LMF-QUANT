"""B4.1.4: signal-level exits of RULE_BUILDER 1.1.0 (DB-free).

* every exit kind by hand on small worlds (stop loss, trailing stop, ATR stop fixed / trailing, take profit, time stop,
  reversal), decided at the close of t on data up to t; the priority of the reason when several fire; exit vs entry,
  cooldown and re-entry after a stop; unknown inputs never fire and never fabricate an exit; an entry that cannot be
  measured is refused; the forced exits (volatility unknown, absence) still work and are reported; capacity;
* the gap: the stop decides at the close, the engine fills at T+1 - the realised loss exceeds the stop on a gap down;
* corporate actions: on the total-return basis a dividend or a split never fires an exit by itself, on unadjusted prices a
  split does (why the runner hands the strategy adjusted prices and states a price-only basis);
* HARD REQUIREMENT: every tree with an EMPTY exits block gives bit-identical states and weights under 1.1.0 and the
  frozen 1.0.0 evaluator (``tests/rule_builder_v100.py``), on generated trees and three worlds;
* generated trees WITH exits: equal to an independent loop evaluator (``rules_trees.naive_exit_state``), truncation bit
  for bit at every cut and both future perturbations (scale / additive), deterministic, bounded;
* warm-up includes the ATR of an ATR stop; free parameters inside exits ("$stop") in grids; structured warnings; the
  per-run exit reasons (``runner.rule_tree_exit_reasons``).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lmf_quant.backtest.engine import EngineInputs, EngineSettings, run_engine
from lmf_quant.core.enums import ExecutionTiming
from lmf_quant.research.rule_grid import cell_parameters
from lmf_quant.research.sensitivity import validate_grid
from lmf_quant.strategies.indicators.registry import INDICATORS
from lmf_quant.strategies.registry import get_strategy_class
from lmf_quant.strategies.rule_builder import RuleBuilder, interpreter_report
from lmf_quant.strategies.rules.evaluate import concrete_tree
from lmf_quant.strategies.rules.grammar import RuleValidationError
from lmf_quant.strategies.rules.validate import validate_definition
from lmf_quant.strategies.rules.weights import EXIT_REASONS, STALE_ROWS, exit_decisions, target_weights
from tests import ohlcv_world as ow
from tests import rules_trees as rt
from tests.rule_builder_v100 import evaluate_v100
from tests.unit.test_rule_builder import (
    BUSINESS,
    MIXED,
    SIZINGS,
    _absence_world,
    _bits,
    _perturbed,
    config,
    raw_market_data,
    strategy_trees,
    world_frames,
)

pytestmark = pytest.mark.strategy_research
UP = rt.cmp(rt.price("close"), ">", rt.const(10, "price"))
DOWN = rt.cmp(rt.price("close"), "<", rt.const(5, "price"))
NAN = float("nan")


def run(tree, panels, ppy=252.0):
    t = concrete_tree(tree)
    return target_weights(t, panels, ppy).to_numpy(), exit_decisions(t, panels, ppy).to_numpy()


def reasons(why, col=0) -> dict[int, str]:
    return {i: r for i, r in enumerate(why[:, col]) if r}


# --- version and validation ------------------------------------------------------------------------------------------


def test_version_1_1_0_accepts_every_exit_kind():
    cls = get_strategy_class("RULE_BUILDER")
    assert cls is RuleBuilder and cls.version == "1.1.0"
    t = rt.full_tree()                                                   # every exit kind once, "$stop" inside
    rep = interpreter_report(t)
    assert rep.ok, rep.errors
    assert not any(i.code == "exit_not_evaluated" for i in rep.errors + rep.warnings)
    RuleBuilder(t)
    config(t)
    assert EXIT_REASONS == ("stop_loss", "atr_stop", "trailing_stop", "take_profit", "time_stop", "reversal",
                            "condition", "volatility_undefined", "absent")


def test_fraction_exits_warn_about_additive_futures_and_the_atr_stop_does_not():
    t = rt.tree(UP, None, exits=[rt.stop_loss(0.05), rt.atr_stop(14, 3, True), rt.trailing_stop(0.1),
                                 rt.take_profit(0.2), rt.time_stop(9), rt.reversal()])
    ws = [i for i in interpreter_report(t).warnings if i.code == "additive_exit_fraction"]
    assert {(i.path, i.code) for i in ws} == {("exits[0]", "additive_exit_fraction"),
                                              ("exits[2]", "additive_exit_fraction"),
                                              ("exits[3]", "additive_exit_fraction")}
    # the validate warning states the consequence (audit M1): such a backtest is refused, and why
    for w in ws:
        assert "is refused" in w.message and "changes with every later roll" in w.message
        assert w.message.endswith("unadjusted series")             # not cut at MAX_MESSAGE
    # an invalid exits block is still refused by grammar v1, by path
    bad = rt.tree(UP, None, exits=[rt.take_profit(0.1), rt.stop_loss(0.05)])
    with pytest.raises(RuleValidationError) as e:
        RuleBuilder(bad)
    assert ("exits[1]", "exits_order") in {(i.path, i.code) for i in e.value.issues}


def test_run_warnings_for_exits_follow_the_data_of_the_run():
    from lmf_quant.backtest.runner import rule_tree_warnings

    t = rt.tree(UP, None, exits=[rt.stop_loss(0.05), rt.time_stop(3)])
    s = RuleBuilder(t)
    codes = lambda c: {w["code"] for w in rule_tree_warnings(s, c, ["XNYS"])}     # noqa: E731
    assert "rule_tree_additive_exit_fraction" not in codes(config(t))             # no continuous futures in the run
    assert "rule_tree_exit_price_only_basis" not in codes(config(t))              # total_return (default)
    for basis in ("split_only", "cash_income"):
        assert "rule_tree_exit_price_only_basis" in codes(config(t, price_adjustment=basis)), basis
    only_time = RuleBuilder(rt.tree(UP, None, exits=[rt.time_stop(3)]))
    assert "rule_tree_exit_price_only_basis" not in {
        w["code"] for w in rule_tree_warnings(only_time, config(t, price_adjustment="split_only"), ["XNYS"])}
    # audit M3: RAW (not split-adjusted) listings under total_return - a split fires the stop
    raw = rule_tree_warnings(s, config(t), ["XNYS"], ["Y"])
    w = next(w for w in raw if w["code"] == "rule_tree_exit_price_only_basis")
    assert "Y" in w["message"] and "split" in w["message"] and "does not reinvest" not in w["message"]
    assert "rule_tree_exit_price_only_basis" not in {
        w["code"] for w in rule_tree_warnings(only_time, config(t), ["XNYS"], ["Y"])}
    # audit L7: a run never repeats additive_exit_fraction (ratio-adjusted / unadjusted futures: it does not apply)
    for adj in ("ratio_adjusted", "unadjusted"):
        c = config(t, continuous_futures={"X": _spec(adj)})
        assert "rule_tree_additive_exit_fraction" not in {w["code"] for w in rule_tree_warnings(s, c, ["XNYS"])}


def _spec(adjustment=None):
    out = {"underlying": "CL", "venue": "XNYM"}
    return out if adjustment is None else {**out, "price_adjustment": adjustment}


@pytest.mark.parametrize("adjustment", [None, "back_adjusted"])              # None: the spec's default is additive
def test_fraction_exits_with_an_additively_adjusted_continuous_future_are_refused_by_path(adjustment):
    t = rt.tree(UP, None, exits=[rt.stop_loss(0.05), rt.atr_stop(14, 3, False), rt.trailing_stop(0.1),
                                 rt.take_profit(0.2), rt.time_stop(9), rt.reversal()])
    with pytest.raises(RuleValidationError) as e:
        config(t, continuous_futures={"X": _spec(adjustment)})
    assert [(i.path, i.code) for i in e.value.issues] == [("exits[0]", "exit_additive_adjustment"),
                                                         ("exits[2]", "exit_additive_adjustment"),
                                                         ("exits[3]", "exit_additive_adjustment")]
    assert e.value.location == "parameters"
    for i in e.value.issues:                                     # the whole sentence, never cut at MAX_MESSAGE
        assert "changes with every later roll" in i.message and i.message.endswith("unadjusted series")


@pytest.mark.parametrize("exits, adjustment", [
    ([rt.atr_stop(14, 3, False), rt.time_stop(9), rt.reversal()], "back_adjusted"),     # invariant exits: allowed
    ([rt.atr_stop(5, 2, True)], None),
    ([rt.stop_loss(0.05), rt.take_profit(0.2)], "ratio_adjusted"),                      # fraction exits elsewhere
    ([rt.stop_loss(0.05), rt.trailing_stop(0.1)], "unadjusted"),
])
def test_allowed_exits_and_continuous_futures(exits, adjustment):
    c = config(rt.tree(UP, None, exits=exits), continuous_futures={"X": _spec(adjustment)})
    assert c.parameters["exits"] == exits
    config(rt.tree(UP, None, exits=[rt.stop_loss(0.05)]))                              # no future at all: allowed


ENTRY_SHIFT_SAFE = rt.cmp(rt.price("close"), "crosses_above", rt.ind("SMA", period=5))
EXIT_SHIFT_SAFE = rt.cmp(rt.price("close"), "crosses_below", rt.ind("SMA", period=10))


def _shifted(frames, c, end=None):
    """Every price at or before ``end`` (all when None) moved by ``c`` - what a later roll does to an additively
    back-adjusted series; volume unchanged."""
    out = {}
    for s, f in frames.items():
        g = f if end is None else f.loc[:end]
        g = g.copy()
        for k in ("open", "high", "low", "close"):
            g[k] = g[k] + c
        out[s] = g
    return out


@pytest.mark.parametrize("exits", [[rt.atr_stop(3, 1.5, False)], [rt.atr_stop(4, 2, True)], [rt.time_stop(6)],
                                   [rt.reversal()], [rt.atr_stop(3, 1, True), rt.time_stop(8), rt.reversal()]])
def test_atr_time_and_reversal_exits_are_invariant_to_an_additive_shift_of_every_price_up_to_t(exits):
    """Audit M1 (the missing test): shifting EVERY price at or before t by c (a later roll of an additive back
    adjustment) leaves every decision at or before t unchanged for the exits a run allows with such a series."""
    tree = rt.tree(ENTRY_SHIFT_SAFE, EXIT_SHIFT_SAFE, exits=exits)
    md = raw_market_data(BUSINESS)
    full_w = RuleBuilder(tree).generate_signals(md)
    full_r = RuleBuilder(tree).exit_decisions(md)
    assert (full_r.to_numpy() != "").sum() > 3
    for c in (25.0, -30.0):
        whole = raw_market_data(_shifted(BUSINESS, c))
        assert RuleBuilder(tree).exit_decisions(whole).equals(full_r)
        assert _bits(RuleBuilder(tree).generate_signals(whole)) == _bits(full_w)
        for t in md.index[5::9]:
            part = raw_market_data(_shifted(BUSINESS, c, t))
            assert RuleBuilder(tree).exit_decisions(part).equals(full_r.loc[:t]), (c, t)


@pytest.mark.parametrize("exits", [[rt.stop_loss(0.02)], [rt.trailing_stop(0.03)], [rt.take_profit(0.03)]])
def test_fraction_exits_are_not_invariant_to_it_which_is_why_such_runs_are_refused(exits):
    tree = rt.tree(ENTRY_SHIFT_SAFE, EXIT_SHIFT_SAFE, exits=exits)
    md = raw_market_data(BUSINESS)
    full_r = RuleBuilder(tree).exit_decisions(md)
    assert not RuleBuilder(tree).exit_decisions(raw_market_data(_shifted(BUSINESS, 25.0))).equals(full_r)


def test_warmup_includes_the_atr_of_an_atr_stop():
    t = rt.tree(rt.cmp(rt.price("close"), ">", rt.ind("SMA", period=5)), None, exits=[rt.atr_stop(50, 2, False)])
    assert RuleBuilder(t).warmup_bars() == 50 == validate_definition(t).warmup
    assert validate_definition(t).warmup_parts["exits"] == 50


# --- each exit kind by hand ------------------------------------------------------------------------------------------


def test_stop_loss_from_the_entry_signal_close_and_re_entry_on_the_next_bar():
    # bar 1: entry (close 11 = reference); level 11 x 0.95 = 10.45; bar 4: 10.4 <= 10.45 -> exit; bar 5: entry TRUE
    # again (no cooldown) -> re-entry, new reference 12 (level 11.4); bar 7: 11.3 -> exit
    w, why = run(rt.tree(UP, None, exits=[rt.stop_loss(0.05)]), rt.one([9, 11, 11.5, 10.5, 10.4, 12, 12, 11.3]))
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 1, 0, 1, 1, 0])
    assert reasons(why) == {4: "stop_loss", 7: "stop_loss"}


def test_stop_loss_and_take_profit_boundaries_are_inclusive():
    w, _ = run(rt.tree(UP, None, exits=[rt.stop_loss(0.5)]), rt.one([9, 12, 6.0, 7]))   # 12 x 0.5 = 6 exactly
    np.testing.assert_array_equal(w[:, 0], [0, 1, 0, 0])
    w, _ = run(rt.tree(UP, None, exits=[rt.take_profit(0.5)]), rt.one([9, 12, 15, 18.0, 9]))   # 12 x 1.5 = 18 exactly
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 0, 0])


def test_trailing_stop_from_the_highest_close_since_entry():
    # high 13 -> level 11.7; bar 5: 11.6 -> exit; a fixed stop at 10 % from 11 (9.9) would not have fired
    w, why = run(rt.tree(UP, None, exits=[rt.trailing_stop(0.1)]), rt.one([9, 11, 12, 13, 12.4, 11.6, 11.8]))
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 1, 1, 0, 1])
    assert reasons(why) == {5: "trailing_stop"}
    w2, _ = run(rt.tree(UP, None, exits=[rt.stop_loss(0.1)]), rt.one([9, 11, 12, 13, 12.4, 11.6, 11.8]))
    assert (w2[1:, 0] == 1).all()


def test_take_profit():
    w, why = run(rt.tree(UP, None, exits=[rt.take_profit(0.1)]), rt.one([9, 11, 11.5, 12.2, 12.5, 13]))
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 0, 1, 1])                # 12.2 >= 12.1; then reference 12.5
    assert reasons(why) == {3: "take_profit"}


ATR_CLOSE = [9, 11, 11.2, 10.6, 9.9, 9.7]


def _atr_panels():
    c = np.array(ATR_CLOSE)
    return rt.one(list(c), high=list(c + 0.5), low=list(c - 0.5))


def test_atr_stop_fixed_and_trailing_by_hand():
    """ATR(1) = true range (H = C + .5, L = C - .5): bar 3: 1.1, bar 4: 1.2, bar 5: 1.0. Fixed (reference 11): bar 4
    9.9 > 11 - 1.2; bar 5 9.7 <= 11 - 1.0 -> exit. Trailing (anchor 11.2): bar 4 9.9 <= 11.2 - 1.2 -> exit."""
    p = _atr_panels()
    tr = INDICATORS["ATR"].compute(p, {"period": 1})["value"]["X"].to_numpy()
    np.testing.assert_allclose(tr[3:], [1.1, 1.2, 1.0], rtol=1e-12)
    w, why = run(rt.tree(UP, None, exits=[rt.atr_stop(1, 1, False)]), p)
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 1, 1, 0])
    assert reasons(why) == {5: "atr_stop"}
    w, why = run(rt.tree(UP, None, exits=[rt.atr_stop(1, 1, True)]), p)
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 1, 0, 0])
    assert reasons(why) == {4: "atr_stop"}


def test_an_unknown_atr_never_fires_and_a_stop_loss_would_have():
    """ATR(3) is first known at bar 3: the collapse on bar 2 fires no ATR stop (unknown), bar 3 does
    (5.1 <= 11 - 0.5 x (2.5 + 6.5 + 1) / 3)."""
    c = np.array([9, 11, 5, 5.1, 5.2])
    p = rt.one(list(c), high=list(c + 0.5), low=list(c - 0.5))
    w, why = run(rt.tree(UP, None, exits=[rt.atr_stop(3, 0.5, False)]), p)
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 0, 0])
    assert reasons(why) == {3: "atr_stop"}
    w, why = run(rt.tree(UP, None, exits=[rt.stop_loss(0.05)]), p)
    assert reasons(why) == {2: "stop_loss"}


def test_time_stop_counts_own_rows_missing_bars_included_and_fires_on_a_missing_bar():
    # row 3 is not a bar of X (not counted, state carried); row 5 is a missing bar (counted): 3rd own row after entry
    close = [9, 11, 11, NAN, 11, NAN, 11, 11]
    p = rt.one(close, present=[1, 1, 1, 0, 1, 1, 1, 1])
    w, why = run(rt.tree(UP, None, exits=[rt.time_stop(3)]), p)
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 1, 1, 0, 1, 1])
    assert reasons(why) == {5: "time_stop"}


def test_reversal_needs_the_entry_known_false():
    p = rt.one([9, 11, NAN, 10, 11], present=[1, 1, 1, 1, 1])                 # bar 2: missing -> entry unknown
    w, why = run(rt.tree(UP, None, exits=[rt.reversal()]), p)
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 0, 1])
    assert reasons(why) == {3: "reversal"}


def test_an_unknown_close_fires_no_price_exit():
    p = rt.one([9, 11, NAN, NAN, 10.0, 12], present=[1] * 6)                    # far below every level while unknown
    w, why = run(rt.tree(UP, None, exits=[rt.stop_loss(0.01), rt.trailing_stop(0.01), rt.take_profit(0.01)]), p)
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 1, 0, 1])
    assert reasons(why) == {4: "stop_loss"}


# --- priority and interplay ------------------------------------------------------------------------------------------


CRASH = [rt.stop_loss(0.05), rt.atr_stop(1, 0.5, False), rt.trailing_stop(0.1), rt.time_stop(2), rt.reversal()]


@pytest.mark.parametrize("drop", range(len(CRASH) + 1))
def test_one_exit_per_bar_and_the_reason_is_the_first_in_priority_order(drop):
    """Bar 3 (close 4): stop (4 <= 10.45), ATR stop (4 <= 11 - 0.5 x 8), trailing (4 <= 10.8), time stop (2nd own
    row), reversal (4 <= 10) and the condition exit (4 < 5) all fire; dropping the first ones in turn walks down the
    priority order stop_loss > atr_stop > trailing_stop > time_stop > reversal > condition."""
    exits = CRASH[drop:]
    w, why = run(rt.tree(UP, DOWN, exits=exits), rt.one([9, 11, 12, 4, 4]))
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 0, 0])
    assert reasons(why) == {3: exits[0]["kind"] if exits else "condition"}


RISE = [rt.take_profit(0.2), rt.time_stop(2), rt.reversal()]


@pytest.mark.parametrize("drop", range(len(RISE) + 1))
def test_take_profit_comes_before_time_stop_reversal_and_condition(drop):
    """Buy the dip (close < 12), exit condition close > 14; bar 3 (close 15): take profit (15 >= 13.2), time stop,
    reversal (15 < 12 known false) and the condition all fire. (A take profit cannot fire with a stop: the stops need a
    close at or below a level the take profit's level is above, and a trailing anchor above the close was itself a
    close at which the take profit had fired.)"""
    dip = rt.cmp(rt.price("close"), "<", rt.const(12, "price"))
    rise = rt.cmp(rt.price("close"), ">", rt.const(14, "price"))
    exits = RISE[drop:]
    w, why = run(rt.tree(dip, rise, exits=exits), rt.one([13, 11, 11.5, 15, 15]))
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 0, 0])
    assert reasons(why) == {3: exits[0]["kind"] if exits else "condition"}


def test_condition_comes_before_the_forced_volatility_exit():
    """Bar 5 is a missing bar: the volatility is unknown (forced exit) AND the condition exit (yesterday's close above
    11.7, a lagged operand known on a missing bar) is TRUE: one exit, reason 'condition'. absent never shares a bar with
    another reason (it happens on rows that are not bars, where nothing else is decided) - pinned in
    test_forced_exits_keep_working_and_are_reported."""
    vol = rt.ind("VOLATILITY", period=2, returns="simple", ddof=1, periods_per_year=None)
    close = [10.0, 11.0, 11.5, 11.6, 12.0, NAN, 12.5]
    entry = rt.cmp(rt.price("close"), ">", rt.const(10.5, "price"))
    cond = rt.cmp(rt.price("close", 1), ">", rt.const(11.8, "price"))
    p = rt.one(close, present=[1] * len(close))
    w, why = run(rt.tree(entry, cond, exits=[rt.time_stop(100)], sizing=rt.volatility_scaled(0.1, vol, 0.5)), p)
    assert w[4, 0] > 0 and reasons(why) == {5: "condition"}
    w, why = run(rt.tree(entry, None, exits=[rt.time_stop(100)], sizing=rt.volatility_scaled(0.1, vol, 0.5)), p)
    assert reasons(why) == {5: "volatility_undefined"}


def test_cooldown_after_a_stop_and_exit_wins_over_entry():
    p = rt.one([9, 11, 10.4, 12, 12, 12])
    w, why = run(rt.tree(UP, None, exits=[rt.stop_loss(0.05)], cooldown=2), p)
    np.testing.assert_array_equal(w[:, 0], [0, 1, 0, 0, 0, 1])                 # the entry is TRUE on bar 2: exit wins
    w, _ = run(rt.tree(UP, None, exits=[rt.stop_loss(0.05)]), p)
    np.testing.assert_array_equal(w[:, 0], [0, 1, 0, 1, 1, 1])


def test_an_entry_on_an_unknown_close_is_refused_when_a_price_exit_needs_its_reference():
    lagged = rt.cmp(rt.price("close", 1), ">", rt.const(10, "price"))
    p = rt.one([9, 11, NAN, 12, 12], present=[1] * 5)                           # row 2: entry TRUE, close unknown
    w, _ = run(rt.tree(lagged, None, exits=[rt.stop_loss(0.05)]), p)
    np.testing.assert_array_equal(w[:, 0], [0, 0, 0, 0, 1])
    w, _ = run(rt.tree(lagged, None, exits=[rt.time_stop(50)]), p)             # no price exit: nothing to measure
    np.testing.assert_array_equal(w[:, 0], [0, 0, 1, 1, 1])


def test_a_fraction_exit_needs_a_positive_reference_an_atr_stop_does_not():
    above = rt.cmp(rt.price("close"), ">", rt.const(-5, "price"))
    p = rt.one([-6, -2, -1, -1.5])
    w, _ = run(rt.tree(above, None, exits=[rt.stop_loss(0.05)]), p)
    assert (w == 0).all()
    w, _ = run(rt.tree(above, None, exits=[rt.atr_stop(1, 1, False)]), p)
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 1])


@pytest.mark.parametrize("trailing", [False, True])
def test_an_atr_only_block_refuses_an_entry_on_an_unknown_close(trailing):
    """Audit B28: a fixed ATR stop measures from the entry close - with it unknown the stop could never fire; the entry
    is refused like with every price exit (a trailing ATR stop too: its anchor starts at the entry close)."""
    lagged = rt.cmp(rt.price("close", 1), ">", rt.const(10, "price"))
    p = rt.one([9, 11, NAN, 12, 12], present=[1] * 5)
    w, _ = run(rt.tree(lagged, None, exits=[rt.atr_stop(1, 1, trailing)]), p)
    np.testing.assert_array_equal(w[:, 0], [0, 0, 0, 0, 1])


def test_an_entry_close_of_exactly_zero_is_refused_with_a_fraction_exit():
    """Audit B20: the reference must be > 0 (a fraction of 0 is 0); the ATR stop accepts it."""
    above = rt.cmp(rt.price("close"), ">", rt.const(-5, "price"))
    p = rt.one([-6, 0.0, 1.0, 1.0])
    w, _ = run(rt.tree(above, None, exits=[rt.take_profit(0.5)]), p)
    np.testing.assert_array_equal(w[:, 0], [0, 0, 1, 1])
    w, _ = run(rt.tree(above, None, exits=[rt.atr_stop(1, 1, False)]), p)
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 1])


def test_thresholds_are_compared_in_floating_point_without_tolerance():
    """Audit L1, pinned so it cannot change silently: 6.0 x 0.99 = 5.9399999999999995 in binary floating point, so a
    close of 5.94 (exactly the 1 % level in decimal) does NOT fire the stop; 6.0 x 1.01 = 6.0600000000000005, so 6.06
    does not fire the take profit. A level is compared as computed, with no tolerance."""
    assert 6.0 * (1 - 0.01) < 5.94 and 6.0 * (1 + 0.01) > 6.06
    entry = rt.cmp(rt.price("close"), ">", rt.const(5.5, "price"))
    w, why = run(rt.tree(entry, None, exits=[rt.stop_loss(0.01)]), rt.one([5, 6.0, 5.94, 5.93]))
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 0])
    assert reasons(why) == {3: "stop_loss"}
    w, why = run(rt.tree(entry, None, exits=[rt.take_profit(0.01)]), rt.one([5, 6.0, 6.06, 6.07]))
    np.testing.assert_array_equal(w[:, 0], [0, 1, 1, 0])
    assert reasons(why) == {3: "take_profit"}


def test_a_stop_frees_the_slot_on_its_bar():
    p = rt.panels_from({"A": {"close": [9, 11, 11, 10.4, 12]}, "B": {"close": [9, 11, 11, 11, 11]}})
    w, why = run(rt.tree(UP, None, exits=[rt.stop_loss(0.05)], sizing=rt.equal_weight(max_positions=1)), p)
    np.testing.assert_array_equal(w, [[0, 0], [1, 0], [1, 0], [0, 1], [0, 1]])
    assert reasons(why, 0) == {3: "stop_loss"} and reasons(why, 1) == {}


def test_forced_exits_keep_working_and_are_reported():
    vol = rt.ind("VOLATILITY", period=2, returns="simple", ddof=1, periods_per_year=None)
    close = [10.0, 11.0, 11.5, 12.0, 11.8, NAN, 12.5, 12.9, 13.1, 13.4]
    t = rt.tree(rt.cmp(rt.price("close"), ">", rt.const(10.5, "price")), None, exits=[rt.time_stop(100)],
                sizing=rt.volatility_scaled(0.1, vol, 0.5))
    w, why = run(t, rt.one(close, present=[1] * len(close)))
    assert w[5, 0] == 0 and reasons(why) == {5: "volatility_undefined"}
    n = 40
    present = [1] * 10 + [0] * 25 + [1] * 5
    p = rt.panels_from({"X": {"close": [11.0] * n}, "Y": {"close": [11.0 if b else NAN for b in present]}},
                       present={"X": [1] * n, "Y": present})
    w, why = run(rt.tree(UP, None, exits=[rt.stop_loss(0.05)]), p)
    assert reasons(why, 1) == {10 + STALE_ROWS - 1: "absent"}


# --- the gap: decided at the close, filled at T+1 by the engine ------------------------------------------------------


def test_the_realised_loss_exceeds_the_stop_on_a_gap_down():
    close = [9, 11, 11, 10.3, 10.0, 10.0]
    opn = [9, 9.5, 11, 11, 9.0, 10.0]                                           # bar 4 opens 9.0: the gap after the stop
    w, why = run(rt.tree(UP, None, exits=[rt.stop_loss(0.05)]), rt.one(close))
    assert reasons(why) == {3: "stop_loss"}                                       # 10.3 <= 11 x 0.95 at the close of 3
    idx = pd.bdate_range("2021-01-04", periods=len(close), tz="UTC")
    for timing, buy, sell in ((ExecutionTiming.NEXT_OPEN, 11.0, 9.0), (ExecutionTiming.NEXT_CLOSE, 11.0, 10.0)):
        res = run_engine(EngineInputs(idx, ["X"], np.array(opn, float)[:, None], np.array(close, float)[:, None], w),
                         EngineSettings(initial_capital=1000.0, commission=0.0, slippage=0.0, execution=timing,
                                        fractional_shares=True))
        o = res.orders
        b, s = o[o.side == "buy"].iloc[0], o[o.side == "sell"].iloc[0]
        assert b.exec_ts == idx[2] and s.exec_ts == idx[4] and s.signal_ts == idx[3]   # T+1, never at the decision
        assert (b.fill_price, s.fill_price) == (buy, sell)
        realised = s.fill_price / b.fill_price - 1
        assert realised < -0.05, timing                                           # worse than the 5 % stop
    # the stop is measured from the SIGNAL close (11), not the fill: a fill at 11.0 here, another price in general


def test_costs_are_paid_on_the_exit_trade():
    close = [9, 11, 11, 10.3, 10.0, 10.0]
    w, _ = run(rt.tree(UP, None, exits=[rt.stop_loss(0.05)]), rt.one(close))
    idx = pd.bdate_range("2021-01-04", periods=len(close), tz="UTC")
    res = run_engine(EngineInputs(idx, ["X"], np.array(close, float)[:, None], np.array(close, float)[:, None], w),
                     EngineSettings(initial_capital=1000.0, commission=0.01, slippage=0.001, fractional_shares=True))
    sell = res.orders[res.orders.side == "sell"].iloc[0]
    assert sell.commission > 0 and sell.fill_price < sell.ref_price                # adverse slippage on the sell
    assert res.timeseries["trading_costs"].iloc[4] > 0


# --- corporate actions -----------------------------------------------------------------------------------------------


def test_dividends_and_splits_never_fire_an_exit_on_the_total_return_basis_but_a_split_does_on_raw_prices():
    eco = ow._frame(ow.economic_path(ow.N_BUSINESS, 1), ow.business_index())
    raw = ow.raw_with_events(ow.economic_path(ow.N_BUSINESS, 1), ow.business_index())
    adjusted = ow.adjust(raw)                                                      # = a constant multiple of eco
    t = rt.tree(rt.cmp(rt.price("close"), ">", rt.const(0, "price")), None, exits=[rt.stop_loss(0.3)])
    cols = ["open", "high", "low", "close", "volume"]
    dec = {k: RuleBuilder(t).exit_decisions(raw_market_data({"A": f[cols]})).to_numpy()[:, 0]
           for k, f in (("eco", eco), ("adjusted", adjusted), ("raw", raw))}
    np.testing.assert_array_equal(dec["adjusted"] != "", dec["eco"] != "")       # total return: the economic path's
    assert dec["raw"][ow.SPLIT_BAR] == "stop_loss" and dec["adjusted"][ow.SPLIT_BAR] == ""   # the 2:1 split halves
    assert dec["adjusted"][ow.DIVIDEND_BAR] == dec["eco"][ow.DIVIDEND_BAR]


# --- HARD REQUIREMENT: empty exits block -> 1.1.0 == 1.0.0 bit for bit -----------------------------------------------

ABSENCE = _absence_world()


@settings(derandomize=True, max_examples=60, deadline=None)
@given(strategy_trees())
def test_empty_exits_trees_are_bit_identical_to_the_frozen_1_0_0_evaluator(raw):
    tree = concrete_tree(raw)
    assert not tree.exits
    for frames, ppy in ((BUSINESS, 252.0), (MIXED, 365.0), (ABSENCE, 252.0)):
        md = raw_market_data(frames, ppy)
        state10, w10 = evaluate_v100(tree, md.raw, ppy)
        w11 = target_weights(tree, md.raw, ppy)
        assert _bits(w11) == _bits(w10)
        np.testing.assert_array_equal(w11.to_numpy() > 0, state10.to_numpy())
        assert _bits(RuleBuilder(raw).generate_signals(md)) == _bits(w10)


def test_empty_exits_keep_the_1_0_0_entry_on_a_missing_bar():
    """The 'entry must be measurable' rule belongs to the exits block only: an empty-exits tree whose lagged entry is TRUE
    on a missing bar enters there exactly as 1.0.0 did."""
    lagged = rt.cmp(rt.price("close", 1), ">", rt.const(10, "price"))
    p = rt.one([9, 11, NAN, 12, 4, 12], present=[1] * 6)
    tree = concrete_tree(rt.tree(lagged, DOWN))
    state10, w10 = evaluate_v100(tree, p, 252.0)
    w11, why = run(rt.tree(lagged, DOWN), p)
    np.testing.assert_array_equal(w11, w10.to_numpy())
    np.testing.assert_array_equal(w11[:, 0], [0, 0, 1, 1, 0, 0])
    assert reasons(why) == {4: "condition"}


def test_the_pinned_1_0_0_trees_are_bit_identical_too():
    from tests.unit.test_rule_builder_pins import TREES

    for name, raw in TREES.items():
        if raw["exits"]:
            continue
        for frames, ppy in ((world_frames("business"), 252.0), (world_frames("mixed"), 365.0), (ABSENCE, 252.0)):
            md = raw_market_data(frames, ppy)
            _, w10 = evaluate_v100(concrete_tree(raw), md.raw, ppy)
            assert _bits(RuleBuilder(raw).generate_signals(md)) == _bits(w10), name


# --- generated trees WITH exits ----------------------------------------------------------------------------------------


def _naive(raw, panels):
    tree = concrete_tree(raw).model_dump()
    ref = rt.Reference(panels)
    entry, entry_known = ref.truth(tree["entry"])
    exit_ = ref.truth(tree["exit"])[0] if tree["exit"] is not None else np.zeros_like(entry)
    atr = {r["period"]: INDICATORS["ATR"].compute(panels, {"period": r["period"]})["value"].to_numpy()
           for r in tree["exits"] if r["kind"] == "atr_stop"}
    return rt.naive_exit_state(tree, panels, entry, exit_, entry_known & ~entry, atr)


@settings(derandomize=True, max_examples=60, deadline=None)
@given(rt.trees_with_exits())
def test_generated_trees_with_exits_equal_the_independent_loop_evaluator(raw):
    assert interpreter_report(raw).ok, interpreter_report(raw).errors
    for frames, ppy in ((BUSINESS, 252.0), (MIXED, 365.0), (ABSENCE, 252.0)):
        md = raw_market_data(frames, ppy)
        held, why = _naive(raw, md.raw)
        strat = RuleBuilder(raw)
        w = strat.generate_signals(md).to_numpy()
        np.testing.assert_array_equal(w > 0, held)
        np.testing.assert_array_equal(strat.exit_decisions(md).to_numpy(), why)
        k = held.sum(axis=1, keepdims=True)
        np.testing.assert_array_equal(w, np.where(held, 1.0 / np.maximum(k, 1), 0.0))


def test_the_naive_comparison_sees_every_exit_kind_fire():
    """The generator is not vacuous: on the world, each kind fires somewhere for a representative tree."""
    md = raw_market_data(BUSINESS)
    seen = set()
    for exits in ([rt.stop_loss(0.02)], [rt.atr_stop(3, 1, False)], [rt.atr_stop(3, 1, True)], [rt.trailing_stop(0.03)],
                  [rt.take_profit(0.04)], [rt.time_stop(5)], [rt.reversal()]):
        raw = rt.tree(rt.cmp(rt.price("close"), ">", rt.ind("SMA", period=5)), None, exits=exits)
        held, why = _naive(raw, md.raw)
        got = RuleBuilder(raw).exit_decisions(md).to_numpy()
        np.testing.assert_array_equal(got, why)
        seen |= set(got.ravel()) - {""}
    assert seen == {"stop_loss", "atr_stop", "trailing_stop", "take_profit", "time_stop", "reversal"}


@st.composite
def strategy_trees_with_exits(draw):
    t = draw(rt.trees_with_exits())
    t["sizing"] = draw(SIZINGS)
    t["rebalance"] = draw(st.sampled_from(["D", "W", "M"]))
    return t


@settings(derandomize=True, max_examples=40, deadline=None)
@given(strategy_trees_with_exits())
def test_generated_trees_with_exits_truncation_and_future_perturbations_are_bit_for_bit(raw):
    assert interpreter_report(raw).ok, interpreter_report(raw).errors
    strat = RuleBuilder(raw)
    for frames, ppy in ((BUSINESS, 252.0), (MIXED, 365.0)):
        md = raw_market_data(frames, ppy)
        full = strat.generate_signals(md)
        reasons_full = strat.exit_decisions(md)
        assert _bits(full) == _bits(RuleBuilder(raw).generate_signals(md))          # deterministic
        w = full.to_numpy()
        assert np.isfinite(w).all() and (w >= 0).all() and (w <= 1).all() and (w.sum(axis=1) <= 1 + 1e-12).all()
        idx = md.index
        for k in list(range(0, len(idx), 9)) + [len(idx) - 1]:
            cut = idx[k]
            part = md.truncate(cut)
            assert _bits(strat.generate_signals(part)) == _bits(full.loc[:cut]), f"look-ahead at {cut}"
            assert strat.exit_decisions(part).equals(reasons_full.loc[:cut])
            if k % 27 == 0:
                for how in ("scale", "additive"):
                    other = strat.generate_signals(raw_market_data(_perturbed(frames, cut, how), ppy))
                    assert _bits(other.loc[:cut]) == _bits(full.loc[:cut]), f"{how} perturbation after {cut}"


@settings(derandomize=True, max_examples=30, deadline=None)
@given(strategy_trees_with_exits())
def test_warmup_of_trees_with_exits_is_the_validated_one(raw):
    assert RuleBuilder(raw).warmup_bars() == validate_definition(raw).warmup


# --- free parameters inside exits, per-run exit reasons --------------------------------------------------------------


def _stop_tree(lo=0.01, hi=0.2):
    return rt.tree(rt.cmp(rt.price("close"), ">", rt.ind("SMA", period=5)), None,
                   parameters={"stop": rt.float_param(0.05, lo, hi), "days": rt.int_param(10, 2, 40)},
                   exits=[rt.stop_loss("$stop"), rt.time_stop("$days")])


def test_a_grid_over_free_parameters_used_inside_exits():
    cfg = config(_stop_tree())
    validate_grid(cfg, {"$stop": [0.02, 0.05, 0.1], "$days": [5, 20]})
    cell = cell_parameters("RULE_BUILDER", cfg.parameters, {"$stop": 0.1, "$days": 20})
    assert cell["parameters"]["stop"]["default"] == 0.1 and config(cell).config_hash() != cfg.config_hash()
    md = raw_market_data(BUSINESS)
    a = RuleBuilder(cell).generate_signals(md)
    b = RuleBuilder(rt.tree(cell["entry"], None, exits=[rt.stop_loss(0.1), rt.time_stop(20)])).generate_signals(md)
    assert _bits(a) == _bits(b)                                                      # the cell is the literal tree
    with pytest.raises(RuleValidationError) as e:                                   # a range the slot cannot take
        config(_stop_tree(0.01, 1.0))
    assert ("exits[0].fraction", "param_bounds") in {(i.path, i.code) for i in e.value.issues}
    with pytest.raises(RuleValidationError):
        validate_grid(cfg, {"$stop": [0.5]})                                          # outside the declared [min, max]


def test_rule_tree_exit_reasons_counts_the_decisions_of_the_period():
    from lmf_quant.backtest.runner import rule_tree_exit_reasons

    md = raw_market_data(BUSINESS)
    s = RuleBuilder(rt.tree(rt.cmp(rt.price("close"), ">", rt.ind("SMA", period=5)), DOWN,
                            exits=[rt.stop_loss(0.02), rt.time_stop(5)]))
    dec = s.exit_decisions(md)
    period = md.index[20:]
    info = rule_tree_exit_reasons(s, md, period)
    assert list(info["counts"]) == list(EXIT_REASONS)
    window = dec.loc[period[1:]].to_numpy()                       # the period's first bar is left out (audit M2a)
    for r in EXIT_REASONS:
        assert info["counts"][r] == int((window == r).sum())
    assert info["counts"]["stop_loss"] > 0 and info["counts"]["time_stop"] > 0
    assert sum(sum(v.values()) for v in info["by_symbol"].values()) == sum(info["counts"].values())
    assert all(n > 0 for v in info["by_symbol"].values() for n in v.values())          # non-zero only (audit B14)
    assert math.isfinite(sum(info["counts"].values()))
    # honest basis (audit M2b): the rules' decisions, which may have no trade - never "executed by the engine"
    assert "executed" not in info["basis"] and "may have no trade" in info["basis"]


def test_rule_tree_exit_reasons_on_last_bar_counts_the_last_row():
    """Audit B13: on_last_bar is the number of decisions on the period's LAST bar (never executed in the run)."""
    from lmf_quant.backtest.runner import rule_tree_exit_reasons

    md = raw_market_data(BUSINESS)
    s = RuleBuilder(rt.tree(ALWAYS_X, None, exits=[rt.time_stop(4)]))
    dec = s.exit_decisions(md).to_numpy()
    rows = np.flatnonzero((dec != "").any(axis=1))
    last = int(rows[3])                                          # a row with decisions; the period ends there
    period = md.index[: last + 1]
    info = rule_tree_exit_reasons(s, md, period)
    assert info["on_last_bar"] == int((dec[last] != "").sum()) > 0
    assert int((dec[1] != "").sum()) == 0                         # the first rows decide nothing (not a lucky equality)


ALWAYS_X = rt.cmp(rt.price("close"), ">", rt.const(0, "price"))


def test_an_exit_on_the_periods_first_bar_of_a_warm_up_position_is_not_counted():
    """Audit M2a repro: the entry is TRUE from the first loaded row (warm-up), the time stop closes those positions
    exactly on the period's first bar - the engine starts flat there and never held them: not counted. Later exits of
    the same listings (after re-entry, inside the period) are counted."""
    from lmf_quant.backtest.runner import rule_tree_exit_reasons

    md = raw_market_data(BUSINESS)
    s = RuleBuilder(rt.tree(ALWAYS_X, None, exits=[rt.time_stop(5)], cooldown=3))
    dec = s.exit_decisions(md).to_numpy()
    assert (dec[5] == "time_stop").sum() == 3                    # every listing entered on row 0 leaves on row 5
    period = md.index[5:]                                         # rows 0-4: the warm-up
    info = rule_tree_exit_reasons(s, md, period)
    assert info["counts"]["time_stop"] == int((dec[6:] == "time_stop").sum()) > 0
    assert info["counts"]["time_stop"] == int((dec[5:] == "time_stop").sum()) - 3


def test_exit_reasons_count_a_decision_that_cannot_trade_and_the_basis_says_so():
    """Audit M2 repro A: a listing whose data END is closed by the absence rule 21 rows later - counted as a decision
    of the rules (there is no bar left to trade it); the basis says a decision may have no trade."""
    from lmf_quant.backtest.runner import rule_tree_exit_reasons

    md = raw_market_data(ABSENCE)
    s = RuleBuilder(rt.tree(ALWAYS_X, None, exits=[rt.time_stop(10_000)]))
    info = rule_tree_exit_reasons(s, md, md.index[10:])
    assert info["counts"]["absent"] == 1 and info["by_symbol"] == {"A": {"absent": 1}}
    assert "data that ended" in info["basis"]
