"""B4.1.2 causal three-valued evaluation of rule trees.

* hand-computed truth tables: the four order comparisons at their boundaries, crosses (including equality, a missing
  bar, a non-session row and the first bar), persistence (short history, unknowns, falses), and / or / not over every
  pair of T / F / U;
* the restart rule of the indicators and the listing's own bar clock (lags and windows skip non-session rows);
* the position state machine (exit wins ties, unknown never acts, cooldown on own bars, no exit);
* NOT evaluated parts (exits block, sizing) raise ``NotEvaluatedInGrammarV1``, never a silent ignore;
* property tests over GENERATED trees (hypothesis, derandomize=True): truncation invariance bit for bit at every bar
  (value, known, defined and position), equality with an independent loop reference evaluator, column order / subset
  independence, unknown never true, and the exact warm-up of the whole tree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings

from lmf_quant.strategies.indicators.panels import FIELDS, RawPanels
from lmf_quant.strategies.indicators.spec import IndicatorSpec
from lmf_quant.strategies.rules import grammar as g
from lmf_quant.strategies.rules.evaluate import (
    NotEvaluatedInGrammarV1,
    concrete_tree,
    evaluate,
    evaluate_condition,
    evaluate_exits,
    evaluate_sizing,
    position_state,
)
from lmf_quant.strategies.rules.validate import validate_definition
from tests import rules_trees as rt
from tests.rules_trees import F, T, U, cmp, const, ind, price, scaled
from tests.unit.test_indicators_core import world_panels

pytestmark = pytest.mark.strategy_research
NAN = float("nan")


def sym(truth, col=0):
    """T / F / U per row of one column."""
    v, k = truth.value.iloc[:, col].to_numpy(), truth.known.iloc[:, col].to_numpy()
    return "".join(T if a else (F if b else U) for a, b in zip(v, k, strict=True))


def run(cond, panels):
    """Evaluate one condition as the entry of a minimal valid tree."""
    return evaluate(rt.tree(cond, cmp(price(), "<", price("open"))), panels).entry


# --- truth tables -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("op, expected", [(">", "FFUFTT"), (">=", "FTUTTT"), ("<", "TFUFFF"), ("<=", "TTUTFF")])
def test_order_comparisons(op, expected):
    p = rt.one([1.0, 2.0, NAN, 2.0, 3.0, 2.5])
    assert sym(run(cmp(price(), op, const(2.0, "price")), p)) == expected


def test_scaled_operands_by_hand():
    p = rt.one([1.0, 2.0, 3.0, 4.0, NAN], open=[1.0, 1.5, 2.0, 2.0, 2.0], present=[True] * 5)
    assert sym(run(cmp(price(), ">", scaled(price("open"), 1.5)), p)) == "FFFTU"          # 1.5, 2.25, 3, 3
    assert sym(run(cmp(price(), ">=", scaled(price("open"), 1.5)), p)) == "FFTTU"
    assert sym(run(cmp(scaled(price("open"), 2), "<", price()), p)) == "FFFFU"            # 2, 3, 4, 4
    p = rt.one([1.0, 3.0, 5.0, 6.0])
    assert sym(run(cmp(price(), ">", scaled(price("close", 1), 2)), p)) == "UTFF"        # lag of the operand kept
    p = rt.one([10.0, 10.0, 10.0, 12.0, 9.0])
    sma = ind("SMA", period=2)                                                             # NaN, 10, 10, 11, 10.5
    assert sym(run(cmp(price(), "crosses_above", scaled(sma, 1.05)), p)) == "UUFTF"       # 12 > 11.55 after 10 <= 10.5


def test_crosses_need_two_consecutive_known_bars():
    #          0    1    2    3    4    5    6    7    8    9    10
    close = [1.0, 3.0, 3.0, 1.0, 3.0, NAN, 3.0, 1.0, 3.0, 2.0, 3.0]
    p = rt.one(close, present=[True] * len(close))                 # bar 5 is a MISSING bar (a session without data)
    above = sym(run(cmp(price(), "crosses_above", const(2.0, "price")), p))
    below = sym(run(cmp(price(), "crosses_below", const(2.0, "price")), p))
    # bar 0: no previous bar; 5: missing; 6: previous missing; 9: equal (not above); 10: previous equal counts as "<="
    assert above == "UTFFTUUFTFT"
    assert below == "UFFTFUUTFFF"
    skipped = sym(run(cmp(price(), "crosses_above", const(2.0, "price")), rt.one(close)))   # bar 5 not a bar
    assert skipped == "UTFFTUFFTFT"                                # bar 6 compares with bar 4
    # equality at the bar is not a cross; "<=" before / ">" now
    p = rt.one([2.0, 2.0, 2.5, 2.0, 1.5])
    assert sym(run(cmp(price(), "crosses_above", const(2.0, "price")), p)) == "UFTFF"
    assert sym(run(cmp(price(), "crosses_below", const(2.0, "price")), p)) == "UFFFT"


def test_crosses_between_two_series():
    p = rt.one(close=[1.0, 2.0, 3.0, 2.0, 1.0], open=[2.0, 2.0, 2.0, 2.5, 0.5])
    assert sym(run(cmp(price(), "crosses_above", price("open")), p)) == "UFTFT"
    assert sym(run(cmp(price(), "crosses_below", price("open")), p)) == "UFFTF"


def test_a_cross_spans_a_row_that_is_not_a_bar():
    p = rt.one([1.0, 1.0, NAN, 3.0], present=[True, True, False, True])
    assert sym(run(cmp(price(), "crosses_above", const(2.0, "price")), p)) == "UFUT"
    p = rt.one([1.0, 1.0, NAN, 3.0], present=[True, True, True, True])            # a MISSING bar breaks it
    assert sym(run(cmp(price(), "crosses_above", const(2.0, "price")), p)) == "UFUU"


def test_persistence_truth_table():
    close = [3.0, 3.0, NAN, 3.0, 3.0, 3.0, 1.0, 3.0]                              # child: T T U T T T F T
    base = cmp(price(), ">", const(2.0, "price"))
    p = rt.one(close, present=[True] * len(close))                 # bar 2 is a MISSING bar
    assert sym(run(base, p)) == "TTUTTTFT"
    assert sym(run(rt.persist(base, 1), p)) == "TTUTTTFT"
    assert sym(run(rt.persist(base, 2), p)) == "UTUUTTFF"
    assert sym(run(rt.persist(base, 3), p)) == "UUUUUTFF"
    # the same row as a NON-session row (present False: not a bar) is skipped instead of breaking the run
    p = rt.one(close)
    assert sym(run(rt.persist(base, 2), p)) == "UTUTTTFF"
    assert sym(run(rt.persist(base, 3), p)) == "UUUTTTFF"


def test_persistence_counts_the_listings_own_bars():
    p = rt.one([3.0, NAN, 3.0, NAN, 3.0], present=[True, False, True, False, True])
    assert sym(run(rt.persist(cmp(price(), ">", const(2.0, "price")), 3), p)) == "UUUUT"


def test_kleene_and_or_not_over_every_pair():
    a = [3.0, 3.0, 3.0, 1.0, 1.0, 1.0, NAN, NAN, NAN]                 # close > 2: T T T F F F U U U
    b = [3.0, 1.0, NAN] * 3                                           # open > 2:  T F U  x3
    p = rt.one(a, open=b, high=[NAN] * 9, low=[NAN] * 9)
    x, y = cmp(price(), ">", const(2.0, "price")), cmp(price("open"), ">", const(2.0, "price"))
    assert sym(run(x, p)) == "TTTFFFUUU" and sym(run(y, p)) == "TFUTFUTFU"
    assert sym(run(rt.all_of(x, y), p)) == "TFUFFFUFU"
    assert sym(run(rt.any_of(x, y), p)) == "TTTTFUTUU"
    assert sym(run(rt.neg(x), p)) == "FFFTTTUUU"
    assert sym(run(rt.neg(rt.all_of(x, y)), p)) == sym(run(rt.any_of(rt.neg(x), rt.neg(y)), p))     # De Morgan in K3


def test_unknown_is_never_true_and_defined_means_every_operand_has_a_value():
    p = rt.one([3.0, NAN, 1.0], open=[NAN, NAN, NAN])
    x, y = cmp(price(), ">", const(2.0, "price")), cmp(price("open"), ">", const(2.0, "price"))
    r = run(rt.any_of(x, y), p)
    assert sym(r) == "TUU"
    assert r.defined.iloc[:, 0].tolist() == [False, False, False]      # known by absorption, not defined
    r = run(rt.all_of(x, rt.neg(y)), p)
    assert sym(r) == "UUF"


def test_restart_after_a_missing_bar():
    close = [1.0, 2.0, 3.0, 4.0, 5.0, NAN, 7.0, 8.0, 9.0, 1.0]
    p = rt.one(close, present=[True] * 10)
    r = run(cmp(price(), ">", ind("SMA", period=3)), p)
    # SMA(3) defined at rows 2-4; missing bar 5 restarts it: rows 6, 7 have fewer than 3 bars after the hole
    assert sym(r) == "UUTTTUUUTF"
    assert r.defined.iloc[:, 0].tolist() == [False, False, True, True, True, False, False, False, True, True]


def test_non_session_rows_are_unknown_and_skipped_by_lags():
    close = [1.0, 2.0, NAN, NAN, 3.0, 2.5]
    p = rt.one(close, present=[True, True, False, False, True, True])
    r = run(cmp(price(), ">", price("close", 1)), p)
    assert sym(r) == "UTUUTF"                 # bar 4 compares with bar 1 (the listing's previous bar)


def test_lag_on_a_mixed_calendar_uses_the_equitys_own_sessions():
    p = world_panels("mixed")
    tr = run(cmp(price(), ">", price("close", 1)), p)
    eq = p.close["EQ_A"].dropna()
    expected = (eq > eq.shift(1)).where(eq.shift(1).notna())
    got = tr.value["EQ_A"][tr.known["EQ_A"]]
    assert got.index.equals(expected.dropna().index)
    assert (got == expected.dropna().astype(bool)).all()
    assert not tr.known["EQ_A"][~p.present["EQ_A"]].any()


# --- memoization, substitution, validation first ----------------------------------------------------------------------


def test_identical_indicator_calls_are_computed_once(monkeypatch):
    calls = []
    original = IndicatorSpec.compute

    def counting(self, panels, params=None):
        calls.append((self.code, tuple(sorted(dict(params).items()))))
        return original(self, panels, params)

    monkeypatch.setattr(IndicatorSpec, "compute", counting)
    sma = ind("SMA", period=5)
    t = rt.tree(rt.all_of(cmp(price(), ">", sma), cmp(price(), "crosses_above", ind("SMA", period=5, lag=2)),
                          cmp(price(), "<", scaled(ind("SMA", period=5, lag=1), 1.02)),
                          cmp(ind("BOLLINGER", "upper", period=5, num_std=2, ddof=0), ">",
                              ind("BOLLINGER", "lower", period=5, num_std=2, ddof=0))),
                cmp(sma, ">", ind("SMA", period=6)))
    ev = evaluate(t, world_panels("business"))
    assert sorted(calls) == [("BOLLINGER", (("ddof", 0), ("num_std", 2.0), ("period", 5))), ("SMA", (("period", 5),)),
                             ("SMA", (("period", 6),))]
    assert ev.computations == 3
    # the two outputs of one memoized call are kept apart: upper > lower wherever both are defined
    bands = run(cmp(ind("BOLLINGER", "upper", period=5, num_std=2, ddof=0), ">",
                    ind("BOLLINGER", "lower", period=5, num_std=2, ddof=0)), world_panels("business"))
    assert bands.known.to_numpy().sum() > 500 and (bands.value == bands.known).all().all()


def test_free_parameters_are_substituted_before_evaluation():
    p = world_panels("business", sessions=True)
    a = evaluate(rt.sma_cross_tree(), p, {"fast": 5, "slow": 25})
    concrete = rt.tree(cmp(ind("SMA", period=5), "crosses_above", ind("SMA", period=25)),
                       cmp(ind("SMA", period=5), "crosses_below", ind("SMA", period=25)))
    b = evaluate(concrete, p)
    for x, y in ((a.entry, b.entry), (a.exit, b.exit)):
        for f in ("value", "known", "defined"):
            assert getattr(x, f).equals(getattr(y, f))
    assert a.tree == read_concrete(concrete)
    c = evaluate(rt.sma_cross_tree(), p)                                       # defaults 10 / 30
    assert not c.entry.value.equals(a.entry.value)


def read_concrete(raw):
    return concrete_tree(raw)


def test_an_invalid_tree_is_refused_before_any_computation(monkeypatch):
    monkeypatch.setattr(IndicatorSpec, "compute", lambda *a, **k: pytest.fail("computed an invalid tree"))
    with pytest.raises(g.RuleValidationError) as info:
        evaluate(rt.tree(cmp(ind("RSI", period=14), ">", ind("SMA", period=20))), world_panels("business"))
    assert info.value.issues[0].code == "unit_mismatch"
    with pytest.raises(g.RuleValidationError):
        evaluate(rt.sma_cross_tree(), world_panels("business"), {"fast": 99})


# --- position state machine -------------------------------------------------------------------------------------------


def _state(close_entry, close_exit, cooldown=0, present=None, exit_=True):
    """Entry: close > 2; exit: open > 2 (values chosen per bar)."""
    p = rt.one(close_entry, open=close_exit, present=present)
    t = rt.tree(cmp(price(), ">", const(2.0, "price")),
                cmp(price("open"), ">", const(2.0, "price")) if exit_ else None, cooldown=cooldown)
    return "".join("L" if x else "." for x in position_state(t, p).iloc[:, 0])


def test_state_machine_enter_hold_leave():
    en = [1, 3, 1, 1, 1, 3, 1]
    ex = [1, 1, 1, 3, 1, 1, 1]
    assert _state(en, ex) == ".LL..LL"


def test_exit_wins_ties():
    #            flat: both true -> stays flat; long: both true -> leaves
    en = [3, 3, 3, 1]
    ex = [3, 1, 3, 1]
    assert _state(en, ex) == ".L.."


def test_unknown_never_acts():
    en = [NAN, 3, 3, 1, 1]
    ex = [1, 1, NAN, NAN, 3]
    assert _state(en, ex) == ".LLL."


def test_cooldown_counts_the_listings_own_bars():
    en = [3, 3, 3, 3, 3, 3, 3]
    ex = [1, 3, 1, 1, 1, 1, 1]
    assert _state(en, ex, cooldown=0) == "L.LLLLL"
    assert _state(en, ex, cooldown=2) == "L...LLL"
    pres = [True, True, False, True, True, True, True]
    en2 = [3, 3, NAN, 3, 3, 3, 3]
    ex2 = [1, 3, NAN, 1, 1, 1, 1]
    assert _state(en2, ex2, cooldown=2, present=pres) == "L....LL"      # the non-session row 2 does not count


def test_without_exit_the_position_is_never_left():
    assert _state([1, 3, 1, 1], [3, 3, 3, 3], exit_=False) == ".LLL"


def test_exits_block_and_sizing_are_not_silently_ignored():
    p = world_panels("business")
    t = rt.full_tree()
    ev = evaluate(t, p)                                     # the conditions themselves are evaluated
    assert ev.entry.value.shape == p.close.shape
    with pytest.raises(NotEvaluatedInGrammarV1, match="exits block"):
        position_state(t, p)
    with pytest.raises(NotImplementedError):
        evaluate_sizing(t, p)
    with pytest.raises(NotImplementedError):
        evaluate_exits(t, p)


# --- property tests over generated trees ------------------------------------------------------------------------------


def _slice(panels: RawPanels, start: int, stop: int) -> RawPanels:
    return RawPanels(**{f: panels.field(f).iloc[start:stop] for f in FIELDS}, present=panels.present.iloc[start:stop])


SESSIONS = _slice(world_panels("business", sessions=True), 40, 120)      # EQ_B missing bars 60, 61 (present, NaN)
MIXED = _slice(world_panels("mixed"), 0, 70)                             # EQ_A not present on weekends


def _clean():
    p = world_panels("business", sessions=True)
    return RawPanels(**{f: p.field(f)[["EQ_A", "EQ_C"]].iloc[:90] for f in FIELDS},
                     present=p.present[["EQ_A", "EQ_C"]].iloc[:90])


def _bits(truth):
    return tuple(np.ascontiguousarray(getattr(truth, f).to_numpy()).tobytes() for f in ("value", "known", "defined"))


def _cut(truth, n):
    return tuple(np.ascontiguousarray(getattr(truth, f).to_numpy()[:n]).tobytes()
                 for f in ("value", "known", "defined"))


@settings(derandomize=True, max_examples=60, deadline=None)
@given(rt.trees())
def test_generated_trees_are_valid_and_truncation_invariant_bit_for_bit_at_every_bar(raw):
    rep = validate_definition(raw)
    assert rep.ok, rep.errors
    tree = concrete_tree(raw)
    for panels in (SESSIONS, MIXED):
        full = evaluate_condition(tree.entry, panels)
        state = position_state(tree, panels)
        for t in range(len(panels.index)):
            cut = panels.truncate(panels.index[t])
            part = evaluate_condition(tree.entry, cut)
            assert _bits(part) == _cut(full, t + 1), f"look-ahead at row {t}"
            if t % 7 == 0 or t == len(panels.index) - 1:
                assert position_state(tree, cut).equals(state.iloc[:t + 1])


@settings(derandomize=True, max_examples=100, deadline=None)
@given(rt.conditions(3))
def test_engine_equals_the_independent_reference_on_generated_conditions(cond):
    tree = concrete_tree(rt.tree(cond, None))
    for panels in (SESSIONS, MIXED):
        got = evaluate_condition(tree.entry, panels)
        value, known = rt.Reference(panels).truth(cond)
        assert np.array_equal(got.value.to_numpy(), value), "value differs from the reference"
        assert np.array_equal(got.known.to_numpy(), known), "known differs from the reference"
        assert not (got.value.to_numpy() & ~got.known.to_numpy()).any()            # unknown is never true


@settings(derandomize=True, max_examples=40, deadline=None)
@given(rt.conditions(3))
def test_column_order_and_subset_do_not_matter(cond):
    tree = concrete_tree(rt.tree(cond, None))
    p = SESSIONS
    full = evaluate_condition(tree.entry, p)
    rev = list(reversed(p.columns))
    perm = RawPanels(**{f: p.field(f)[rev] for f in FIELDS}, present=p.present[rev])
    permuted = evaluate_condition(tree.entry, perm)
    for f in ("value", "known", "defined"):
        assert getattr(permuted, f).equals(getattr(full, f)[rev])
    for col in p.columns:
        alone = RawPanels(**{f: p.field(f)[[col]] for f in FIELDS}, present=p.present[[col]])
        single = evaluate_condition(tree.entry, alone)
        for f in ("value", "known", "defined"):
            assert getattr(single, f).equals(getattr(full, f)[[col]])


@settings(derandomize=True, max_examples=80, deadline=None)
@given(rt.trees())
def test_warmup_of_generated_trees_is_exact(raw):
    """On a series without missing bars or undefined ratios, every operand of the entry is defined exactly from the
    warm-up row on, never before."""
    rep = validate_definition(raw)
    panels = _clean()
    tree = concrete_tree(raw)
    defined = evaluate_condition(tree.entry, panels).defined.to_numpy()
    w = rep.warmup_parts["entry"]
    assert w < len(panels.index)
    assert not defined[:w].any(), f"defined before the warm-up {w}"
    assert defined[w:].all(), f"not defined from the warm-up {w} on"
    if tree.exit is not None:
        d = evaluate_condition(tree.exit, panels).defined.to_numpy()
        we = rep.warmup_parts["exit"]
        assert not d[:we].any() and d[we:].all()


def test_empty_and_single_row_panels():
    t = concrete_tree(rt.sma_cross_tree())
    p = world_panels("business")
    for n in (0, 1):
        sub = RawPanels(**{f: p.field(f).iloc[:n] for f in FIELDS}, present=p.present.iloc[:n])
        r = evaluate_condition(t.entry, sub)
        assert r.value.shape == (n, 3) and not r.known.to_numpy().any()
        assert position_state(t, sub).shape == (n, 3)


def test_requires_raw_panels():
    with pytest.raises(TypeError, match="RawPanels"):
        evaluate(rt.sma_cross_tree(), pd.DataFrame({"X": [1.0]}))
