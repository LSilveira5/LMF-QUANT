"""B4.1.3a: the RULE_BUILDER interpreter strategy (DB-free).

* registration, parameters = the FROZEN canonical tree (two spellings, one config_hash; only for this code; idempotent),
  every invalid tree refused by path, refused combinations (the exits block runs since 1.1.0:
  tests/unit/test_rule_builder_exits.py);
* tree -> weights by hand on small worlds: state machine, capacity and ``held_then_symbol``, the three sizings, the
  volatility rule (no entry / forced exit where unknown), rebalance, rows that are not bars;
* properties over GENERATED trees through the strategy: deterministic, long-only, bounded, state = ``position_state``
  without capacity / volatility, truncation bit for bit at every cut and both adjustment perturbations of the future
  (scale and additive), exact warm-up;
* cross-check: trees that reproduce SMA_CROSSOVER / BREAKOUT / RSI logic against an independent loop evaluator
  (``tests.rules_trees.Reference`` + a loop state machine and sizing written here) on the OHLCV world, and the differences
  from the coded strategies stated (not "fixed");
* the grid hook of free parameters ("$name") and the prior_trials key (H10).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import statistics
import typing

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError as PydanticValidationError

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.errors import DataQualityError, ValidationError, structured_error
from lmf_quant.portfolio.allocators import Method
from lmf_quant.research.rule_grid import cell_parameters, grid_hook
from lmf_quant.research.sensitivity import prior_trials, validate_grid
from lmf_quant.strategies.base import MarketData
from lmf_quant.strategies.indicators.panels import FIELDS, RawPanels
from lmf_quant.strategies.indicators.raw_strategy import RawMarketData, RawPanelStrategy
from lmf_quant.strategies.indicators.registry import INDICATORS
from lmf_quant.strategies.registry import build_strategy, get_strategy_class
from lmf_quant.strategies.rule_builder import RuleBuilder, canonical_parameters, interpreter_report
from lmf_quant.strategies.rules.canonical import canonical_json, canonical_text, definition_hash
from lmf_quant.strategies.rules.evaluate import NotEvaluatedInGrammarV1, concrete_tree, position_state
from lmf_quant.strategies.rules.grammar import RuleValidationError
from lmf_quant.strategies.rules.validate import substitute, validate_definition
from lmf_quant.strategies.rules.weights import STALE_ROWS, target_weights
from tests import ohlcv_world as ow
from tests import rules_trees as rt

pytestmark = pytest.mark.strategy_research
CODE = "RULE_BUILDER"
VOL = rt.ind("VOLATILITY", period=2, returns="simple", ddof=1, periods_per_year=None)


def config(tree, **kw) -> BacktestConfig:
    return BacktestConfig(**{"assets": ["X", "Y"], "strategy": CODE, "parameters": tree, "start_date": "2020-01-02",
                             "end_date": "2021-12-30", "initial_capital": 100_000, "commission": 0.0,
                             "slippage": 0.0, **kw})


def weights(tree, panels, ppy=252.0) -> np.ndarray:
    return target_weights(concrete_tree(tree), panels, ppy).to_numpy()


def raw_market_data(frames: dict[str, pd.DataFrame], ppy: float = 252.0) -> RawMarketData:
    """MarketData exactly as the runner builds it (forward-filled union) plus the raw panels of the same frames."""
    index = None
    for f in frames.values():
        index = f.index if index is None else index.union(f.index)
    md = MarketData({s: f.reindex(index).ffill() for s, f in frames.items()}, ppy)
    return RawMarketData.attach(md, frames)


def world_frames(kind: str = "business") -> dict[str, pd.DataFrame]:
    """The OHLCV world on each listing's OWN bars (EQ_A back-adjusted; EQ_B's NaN bars are served rows: missing bars)."""
    w = ow.world()
    w["EQ_A"] = ow.adjust(w["EQ_A"])
    names = {"business": ("EQ_A", "EQ_B", "EQ_C"), "mixed": ("EQ_A", "EQ_B", "CRY")}[kind]
    return {s: w[s][["open", "high", "low", "close", "volume"]] for s in names}


# --- registration and parameters ----------------------------------------------------------------------------------------


def test_registered_as_a_raw_panel_strategy_with_a_small_schema():
    cls = get_strategy_class(CODE)
    assert cls is RuleBuilder and cls.version == "1.1.0" and issubclass(cls, RawPanelStrategy)     # B4.1.4: exits
    d = cls.describe()
    schema = d["param_schema"]
    assert schema["type"] == "object"
    assert sorted(schema["properties"]) == ["entry", "exit", "exits", "grammar_version", "parameters", "position",
                                            "rebalance", "sizing"]
    assert schema["x-lmf-rule-tree"]["validate"] == "POST /strategies/rules/validate"
    assert len(json.dumps(d)) < 3000                    # GET /strategies stays a light list (the grammar is elsewhere)


def test_the_parameters_are_the_canonical_tree_and_nothing_else():
    tree = rt.sma_cross_tree()
    p = RuleBuilder(tree).params.model_dump()
    assert p == canonical_json(tree) and json.dumps(p, sort_keys=True) == json.dumps(canonical_json(tree), sort_keys=True)
    assert sorted(p) == sorted(tree)                    # no key injected
    # stored in the canonical SPELLING too (key order, integral reals as integers), not only an equal dict
    other = RuleBuilder(_respelled(SPELLED)).params.model_dump()
    canonical = canonical_json(SPELLED)
    for key in canonical:                               # (the model's own field order is not the canonical key order)
        assert json.dumps(other[key], separators=(",", ":")) == json.dumps(canonical[key], separators=(",", ":"))
    assert type(other["sizing"]["fraction"]) is int


def _respelled(tree):
    """The same tree written differently: every object's keys reversed, every number of a REAL slot as a float."""
    def rev(v):
        if isinstance(v, dict):
            return {k: rev(v[k]) for k in reversed(list(v))}
        if isinstance(v, list):
            return [rev(x) for x in v]
        return v
    t = rev(copy.deepcopy(tree))
    t["sizing"]["fraction"] = float(t["sizing"]["fraction"])
    t["entry"]["conditions"][1]["right"]["value"] = float(t["entry"]["conditions"][1]["right"]["value"])
    t["entry"]["conditions"][0]["right"]["factor"] = float(t["entry"]["conditions"][0]["right"]["factor"])
    return t


SPELLED = rt.tree(rt.all_of(rt.cmp(rt.price("close"), ">", rt.scaled(rt.ind("SMA", period=5), 2)),
                            rt.cmp(rt.ind("RSI", period=3), "<", rt.const(70))),
                  rt.cmp(rt.price("close"), "<", rt.ind("SMA", period=5)), sizing=rt.fixed_fraction(1))


def test_two_spellings_of_one_tree_give_one_config_hash():
    a, b = SPELLED, _respelled(SPELLED)
    assert json.dumps(a) != json.dumps(b) and isinstance(b["sizing"]["fraction"], float)
    ca, cb = config(a), config(b)
    assert ca.parameters == cb.parameters == canonical_json(a)
    assert ca.config_hash() == cb.config_hash() and ca.canonical_json() == cb.canonical_json()
    assert definition_hash(a) == definition_hash(b) == RuleBuilder(b).definition_hash
    # idempotent: a stored canonical config re-read gives the same hash (reruns, children of the parallel path)
    again = BacktestConfig.model_validate(ca.model_dump(mode="json"))
    assert again.config_hash() == ca.config_hash() and again.parameters == ca.parameters


def test_canonicalization_is_applied_only_for_rule_builder():
    params = {"slow_period": 30.0, "fast_period": 10}
    c = BacktestConfig(assets=["X"], strategy="SMA_CROSSOVER", parameters=params, start_date="2020-01-02",
                       end_date="2021-12-30", initial_capital=1, commission=0, slippage=0)
    assert list(c.parameters) == ["slow_period", "fast_period"] and isinstance(c.parameters["slow_period"], float)
    d = c.model_dump(mode="json")
    for k in ("continuous_futures", "extra_benchmarks", "event_knowledge_bases", "attributes_pit_override",
              "data_quality_override"):
        if d.get(k) is None:
            d.pop(k, None)
    assert c.config_hash() == hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_an_invalid_tree_is_refused_by_path_everywhere():
    bad = copy.deepcopy(rt.sma_cross_tree())
    del bad["exit"]
    bad["entry"]["left"]["code"] = "NO_SUCH"
    for make in (lambda: RuleBuilder(bad), lambda: build_strategy(CODE, bad), lambda: config(bad)):
        with pytest.raises(RuleValidationError) as e:
            make()
        assert isinstance(e.value, ValidationError)                       # domain error: a 422, never a 500
        paths = {(i.path, i.code) for i in e.value.issues}
        assert ("exit", "schema.missing") in paths, paths
    with pytest.raises(RuleValidationError) as e:
        config(bad)
    assert e.value.location == "parameters"
    unknown = copy.deepcopy(rt.sma_cross_tree())
    unknown["entry"]["left"]["code"] = "NO_SUCH"
    with pytest.raises(RuleValidationError) as e:
        RuleBuilder(unknown)
    assert ("entry.left.code", "unknown_indicator") in {(i.path, i.code) for i in e.value.issues}
    with pytest.raises(RuleValidationError):
        RuleBuilder()                                                     # no default tree exists


def test_a_non_empty_exits_block_is_run_since_1_1_0_and_never_ignored():
    """B4.1.4: RULE_BUILDER 1.1.0 runs the exits block (1.0.0 refused it with ``exit_not_evaluated``); the grammar's own
    condition machine (``evaluate.position_state``) still refuses it - it never ignores it either."""
    t = rt.tree(rt.cmp(rt.price("close"), ">", rt.ind("SMA", period=3)), None,
                exits=[rt.stop_loss(0.05), rt.time_stop(10)])
    assert validate_definition(t).ok
    rep = interpreter_report(t)
    assert rep.ok and not [i for i in rep.errors if i.code == "exit_not_evaluated"]
    assert canonical_parameters(t) == canonical_json(t) == RuleBuilder(t).params.model_dump() == config(t).parameters
    w = target_weights(substitute(validate_definition(t).tree), rt.one([1.0, 2.0, 3.0, 1.0, 5.0]), 252.0)
    assert w.shape == (5, 1)
    with pytest.raises(NotEvaluatedInGrammarV1):
        position_state(t, rt.one([1.0, 2.0, 3.0]))


UNIVERSE = {"rebalance": "M", "filters": [{"criterion": "adv", "op": ">=", "value": 0.0, "window": 20}]}
ALLOCATOR_METHODS = [m for m in typing.get_args(Method) if m != "strategy"]       # the real list (audit L4)


def _portfolio(method: str) -> dict:
    return {"method": method, "rebalance": "M", "lookback": 63,
            **({"weights": {"X": 0.5, "Y": 0.5}} if method == "fixed_weight" else {})}


def test_every_allocator_method_is_known_to_the_refusal_test():
    assert len(ALLOCATOR_METHODS) == 10 and "fixed_weight" in ALLOCATOR_METHODS and "hrp" in ALLOCATOR_METHODS


@pytest.mark.parametrize("extra, refused", [
    ({}, False),
    ({"portfolio": {"method": "strategy"}}, False),
    *[({"portfolio": _portfolio(m)}, True) for m in ALLOCATOR_METHODS],
    ({"portfolio": {"method": "equal_weight", "rebalance": "M"}, "universe": UNIVERSE}, True),
], ids=lambda x: x if isinstance(x, bool) else (x.get("portfolio") or {}).get("method", "none") + (
    "+universe" if "universe" in x else ""))
def test_combinations_that_contradict_the_trees_own_state_are_refused(extra, refused):
    if not refused:
        assert config(rt.sma_cross_tree(), **extra).strategy == CODE
        return
    reason = "dynamic universe" if "universe" in extra else "sizes its own positions"
    with pytest.raises(PydanticValidationError, match=f"RULE_BUILDER.*{reason}"):
        config(rt.sma_cross_tree(), **extra)


# --- tree -> weights, by hand ---------------------------------------------------------------------------------------------

UP = rt.cmp(rt.price("close"), ">", rt.const(10, "price"))
DOWN = rt.cmp(rt.price("close"), "<", rt.const(5, "price"))


def test_equal_weight_is_one_over_the_held_listings():
    p = rt.panels_from({"X": {"close": [1, 11, 12, 12, 4, 6]}, "Y": {"close": [1, 1, 11, 12, 12, 3]}})
    w = weights(rt.tree(UP, DOWN), p)
    np.testing.assert_array_equal(w, [[0, 0], [1, 0], [0.5, 0.5], [0.5, 0.5], [0, 1], [0, 0]])


def test_capacity_held_then_symbol_and_level_triggered_entries():
    # columns written B, A: the slot goes to A (code-point order of the symbol, not the column order)
    p = rt.panels_from({"B": {"close": [1, 11, 11, 11, 11, 11]}, "A": {"close": [1, 11, 11, 4, 1, 11]},
                        "C": {"close": [1, 1, 11, 11, 11, 11]}})
    t = rt.tree(UP, DOWN, sizing=rt.equal_weight(max_positions=1))
    w = weights(t, p)
    # t1: A and B enter together -> A; t2: C's entry refused (A holds the slot); t3: A leaves, B (entry still true) takes
    # the free slot on that very bar; t4 / t5: B holds it
    np.testing.assert_array_equal(w, [[0, 0, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]])
    two = weights(rt.tree(UP, DOWN, sizing=rt.equal_weight(max_positions=2)), p)
    np.testing.assert_array_equal(two, [[0, 0, 0], [.5, .5, 0], [.5, .5, 0], [.5, 0, .5], [.5, 0, .5], [.5, 0, .5]])
    # a refused entry starts no cooldown: with cooldown 2, B (refused at t1, t2) still takes the slot at t3
    cooled = weights(rt.tree(UP, DOWN, sizing=rt.equal_weight(max_positions=1), cooldown=2), p)
    np.testing.assert_array_equal(cooled[:, 0], [0, 0, 0, 1, 1, 1])
    # and the order of the columns does not matter
    swapped = rt.panels_from({"A": {"close": [1, 11, 11, 4, 1, 11]}, "C": {"close": [1, 1, 11, 11, 11, 11]},
                              "B": {"close": [1, 11, 11, 11, 11, 11]}})
    ws = target_weights(concrete_tree(t), swapped, 252.0)
    pd.testing.assert_frame_equal(ws[["B", "A", "C"]], target_weights(concrete_tree(t), p, 252.0)[["B", "A", "C"]])


def test_fixed_fraction_is_scaled_down_only_above_one():
    p = rt.panels_from({"X": {"close": [1, 11, 11, 11]}, "Y": {"close": [1, 11, 11, 11]},
                        "Z": {"close": [1, 1, 1, 11]}})
    w = weights(rt.tree(UP, DOWN, sizing=rt.fixed_fraction(0.4)), p)
    np.testing.assert_allclose(w, [[0, 0, 0], [0.4, 0.4, 0], [0.4, 0.4, 0], [1 / 3, 1 / 3, 1 / 3]], rtol=0, atol=1e-15)


def _vol(closes: list[float]) -> float:
    """Sample std (ddof 1) of the last two simple returns, written independently."""
    r = [closes[-2] / closes[-3] - 1, closes[-1] / closes[-2] - 1]
    return statistics.stdev(r)


def test_volatility_scaled_by_hand_with_no_entry_and_a_forced_exit_where_unknown():
    close = [10.0, 11.0, 11.5, 12.0, 11.8, float("nan"), 12.5, 12.9, 13.1, 13.4]
    p = rt.one(close, present=[1] * len(close))                        # row 5: present, NaN -> missing bar
    t = rt.tree(rt.cmp(rt.price("close"), ">", rt.const(10.5, "price")), None,
                sizing=rt.volatility_scaled(0.1, VOL, 0.5), cooldown=1)
    w = weights(t, p, ppy=252.0)[:, 0]
    # rows 1: entry true but the volatility is unknown (needs 2 returns) -> no entry; rows 2-4: weight by hand
    assert w[0] == 0 and w[1] == 0
    for r in (2, 3, 4):
        assert w[r] == pytest.approx(min(0.5, 0.1 / (_vol(close[:r + 1]) * math.sqrt(252))), rel=1e-12)
    # row 5: missing bar -> volatility unknown -> the held position is CLOSED (forced exit), cooldown 1 blocks row 6;
    # rows 6-7: the volatility restarts after the hole (2 returns needed) -> no entry; row 8 on: back in
    assert w[5] == 0 and w[6] == 0 and w[7] == 0
    assert w[8] == pytest.approx(min(0.5, 0.1 / (_vol(close[6:9]) * math.sqrt(252))), rel=1e-12)
    assert 0 < w[9] <= 0.5
    # annualized with the RUN's calendar: 365 gives smaller weights than 252 where the cap does not bind
    # the forced exit is an exit: with cooldown 3, rows 6-8 are blocked although the volatility is back on row 8
    t3 = rt.tree(rt.cmp(rt.price("close"), ">", rt.const(10.5, "price")), None,
                 sizing=rt.volatility_scaled(0.1, VOL, 0.5), cooldown=3)
    w3 = weights(t3, p)[:, 0]
    assert w3[8] == 0 and w3[9] > 0
    w365 = weights(t, p, ppy=365.0)[:, 0]
    assert w365[2] == pytest.approx(min(0.5, 0.1 / (_vol(close[:3]) * math.sqrt(365))), rel=1e-12)


def test_volatility_weights_are_scaled_down_above_one_in_total():
    a = [10.0, 10.1, 10.0, 10.1, 10.0, 10.1]
    p = rt.panels_from({"X": {"close": a}, "Y": {"close": [v * 2 for v in a]}})
    t = rt.tree(rt.cmp(rt.price("close"), ">", rt.const(1, "price")), None, sizing=rt.volatility_scaled(1.0, VOL, 0.9))
    w = weights(t, p)
    assert (w[2:] == 0.5).all() and (w[:2] == 0).all()                 # each capped at 0.9, total 1.8 -> 1


@pytest.mark.parametrize("freq, periods, enter_row", [("W", 15, 8), ("M", 70, 30), ("Q", 140, 70)])
def test_rebalance_reads_the_volatility_again_only_on_the_first_bar_of_a_period_or_on_a_set_change(freq, periods,
                                                                                                    enter_row):
    """W: weeks Saturday-Friday (helpers.rebalance_mask, W-FRI) - in a business-day index the first bar of a week is
    the Monday; M / Q: calendar months / quarters. Y enters mid-period: that bar recomputes every weight."""
    idx = pd.bdate_range("2021-01-04", periods=periods, tz="UTC")        # Monday 4 Jan 2021 on
    rng = np.random.default_rng(1)
    x = list(20 * np.exp(np.cumsum(rng.normal(0, 0.02, periods))))
    y = list(30 * np.exp(np.cumsum(rng.normal(0, 0.02, periods))))
    y = [1.0 if i < enter_row else v + 40 for i, v in enumerate(y)]
    frames = {s: pd.DataFrame({f: c for f in FIELDS}, index=idx) for s, c in (("X", x), ("Y", y))}
    p = RawPanels(**{f: pd.DataFrame({s: frames[s][f] for s in frames}) for f in FIELDS})
    base = dict(sizing=rt.volatility_scaled(0.05, VOL, 1.0))
    t_d = rt.tree(rt.cmp(rt.price("close"), ">", rt.const(5, "price")), None, rebalance="D", **base)
    t_f = rt.tree(rt.cmp(rt.price("close"), ">", rt.const(5, "price")), None, rebalance=freq, **base)
    wd, ww = weights(t_d, p), weights(t_f, p)
    held = ww > 0
    period = idx.tz_localize(None).to_period({"W": "W-FRI", "M": "M", "Q": "Q"}[freq])
    first = np.r_[True, period[1:] != period[:-1]]                      # written here, independently
    change = np.r_[True, (held[1:] != held[:-1]).any(axis=1)]
    assert first.sum() >= 3 and (~first).sum() > first.sum()
    for r in range(len(idx)):
        if first[r] or change[r]:
            np.testing.assert_array_equal(ww[r], wd[r])                  # recomputed
        else:
            np.testing.assert_array_equal(ww[r], ww[r - 1])              # held
    assert change[enter_row] and not first[enter_row] and not np.array_equal(ww[enter_row], ww[enter_row - 1])
    assert (wd != ww).any()                                            # the rebalance does change something


def test_a_row_that_is_not_a_bar_carries_state_and_weight():
    p = rt.panels_from({"X": {"close": [1, 11, 11, 11, 11]}, "Y": {"close": [1, 1, 11, np.nan, 11]}},
                       present={"X": [1, 1, 1, 1, 1], "Y": [1, 1, 1, 0, 1]})
    w = weights(rt.tree(UP, DOWN), p)
    np.testing.assert_array_equal(w, [[0, 0], [1, 0], [.5, .5], [.5, .5], [.5, .5]])


def test_volatility_size_carries_on_rows_that_are_not_bars():
    """Y has no bar on row 6 (another listing's session): its state AND its volatility size carry from its last bar, so
    Y keeps its weight (nothing is decided on a row that is not a bar of the listing, nothing invented)."""
    rng = np.random.default_rng(5)
    x = list(20 * np.exp(np.cumsum(rng.normal(0, 0.02, 9))))
    y = list(30 * np.exp(np.cumsum(rng.normal(0, 0.03, 9))))
    y[6] = np.nan
    p = rt.panels_from({"X": {"close": x}, "Y": {"close": y}}, present={"X": [1] * 9, "Y": [1] * 6 + [0] + [1] * 2})
    t = rt.tree(rt.cmp(rt.price("close"), ">", rt.const(1, "price")), None, sizing=rt.volatility_scaled(0.01, VOL, 1.0))
    w = weights(t, p)
    assert (w[2:] > 0).all() and (w.sum(axis=1) < 1).all()             # no scaling down: sizes are the weights
    assert w[6, 1] == w[5, 1] and w[6, 0] != w[5, 0]                    # Y carried, X (a bar) read again
    assert w[7, 1] != w[6, 1]                                           # Y's next bar: read again


def test_cooldown_counts_the_listings_own_bars_only():
    p = rt.one([11, 11, 4, np.nan, np.nan, 11, 11, 11], present=[1, 1, 1, 0, 0, 1, 1, 1])
    w = weights(rt.tree(UP, DOWN, cooldown=2), p)[:, 0]
    np.testing.assert_array_equal(w, [1, 1, 0, 0, 0, 0, 0, 1])      # rows 3-4 are not bars: rows 5-6 are the cooldown


def test_unknown_never_enters_nor_leaves():
    p = rt.one([1, np.nan, 11, np.nan, 3, 11], present=[1, 1, 1, 1, 1, 1])
    w = weights(rt.tree(UP, DOWN), p)[:, 0]
    np.testing.assert_array_equal(w, [0, 0, 1, 1, 0, 1])


# --- properties over generated trees, through the strategy ---------------------------------------------------------------

SIZINGS = st.one_of(
    st.builds(rt.equal_weight, st.one_of(st.none(), st.integers(1, 3))),
    st.builds(rt.fixed_fraction, st.sampled_from([0.2, 0.5, 1]), st.one_of(st.none(), st.integers(1, 3))),
    st.builds(lambda p, lag, mp: rt.volatility_scaled(0.15, rt.ind("VOLATILITY", lag=lag, period=p, returns="simple",
                                                                    ddof=1, periods_per_year=None), 0.6, mp),
              st.integers(2, 6), st.integers(0, 1), st.one_of(st.none(), st.integers(1, 2))),
)


@st.composite
def strategy_trees(draw):
    t = draw(rt.trees())
    t["sizing"] = draw(SIZINGS)
    t["rebalance"] = draw(st.sampled_from(["D", "W", "M"]))
    return t


def _window(frames, start, stop):
    return {s: f.iloc[start:stop] for s, f in frames.items()}


BUSINESS = _window(world_frames("business"), 40, 130)                     # EQ_B's missing bars 60, 61 inside
MIXED = {s: f.loc[:pd.Timestamp("2020-04-30", tz="UTC")] for s, f in world_frames("mixed").items()}


def _perturbed(frames, cut, how):
    """The frames with every row AFTER ``cut`` changed as a future corporate action / roll would: prices x 2 and
    volume / 2 (``scale``) or prices + 7 (``additive``)."""
    out = {}
    for s, f in frames.items():
        g = f.copy()
        after = g.index > cut
        for c in ("open", "high", "low", "close"):
            g.loc[after, c] = g.loc[after, c] * 2.0 if how == "scale" else g.loc[after, c] + 7.0
        if how == "scale":
            g.loc[after, "volume"] = g.loc[after, "volume"] / 2.0
        out[s] = g
    return out


def _bits(frame: pd.DataFrame) -> bytes:
    return np.ascontiguousarray(frame.to_numpy(dtype="float64")).tobytes()


@settings(derandomize=True, max_examples=40, deadline=None)
@given(strategy_trees())
def test_generated_trees_truncation_and_future_perturbations_are_bit_for_bit(raw):
    assert interpreter_report(raw).ok, interpreter_report(raw).errors
    strat = RuleBuilder(raw)
    for frames, ppy in ((BUSINESS, 252.0), (MIXED, 365.0)):
        md = raw_market_data(frames, ppy)
        full = strat.generate_signals(md)
        assert _bits(full) == _bits(RuleBuilder(raw).generate_signals(md))          # deterministic
        w = full.to_numpy()
        assert np.isfinite(w).all() and (w >= 0).all() and (w <= 1).all()
        assert (w.sum(axis=1) <= 1 + 1e-12).all()
        idx = md.index
        for k in list(range(0, len(idx), 9)) + [len(idx) - 1]:
            cut = idx[k]
            assert _bits(strat.generate_signals(md.truncate(cut))) == _bits(full.loc[:cut]), f"look-ahead at {cut}"
            if k % 27 == 0:
                for how in ("scale", "additive"):
                    other = strat.generate_signals(raw_market_data(_perturbed(frames, cut, how), ppy))
                    assert _bits(other.loc[:cut]) == _bits(full.loc[:cut]), f"{how} perturbation after {cut}"


@settings(derandomize=True, max_examples=40, deadline=None)
@given(rt.trees(), st.sampled_from([rt.equal_weight(), rt.fixed_fraction(0.3)]))
def test_without_capacity_or_volatility_the_state_is_position_state(raw, sizing):
    raw = {**raw, "sizing": sizing}
    panels = raw_market_data(BUSINESS).raw
    w = RuleBuilder(raw).generate_signals(raw_market_data(BUSINESS))
    state = position_state(raw, panels)
    np.testing.assert_array_equal(w.to_numpy() > 0, state.to_numpy())


@settings(derandomize=True, max_examples=40, deadline=None)
@given(strategy_trees())
def test_warmup_bars_is_the_exact_tree_warmup(raw):
    assert RuleBuilder(raw).warmup_bars() == validate_definition(raw).warmup


def test_warmup_with_free_parameters_and_sizing_is_the_substituted_tree():
    t = rt.sma_cross_tree()
    assert RuleBuilder(t).warmup_bars() == 30                         # SMA(30) warm-up 29 + 1 for the cross
    t["sizing"] = rt.volatility_scaled(0.1, rt.ind("VOLATILITY", lag=3, period=40, returns="simple", ddof=1,
                                                   periods_per_year=None), 0.5)
    assert RuleBuilder(t).warmup_bars() == 43                         # the sizing's volatility: 40 + lag 3


# --- cross-check against an independent loop evaluator ---------------------------------------------------------------------


def naive_weights(tree: dict, panels: RawPanels) -> np.ndarray:
    """Equal weight, no capacity, no cooldown: conditions by ``rules_trees.Reference`` (independent K3 loops), then a
    per-listing loop over its own bars - enter on TRUE entry when flat, leave on TRUE exit (exit wins), carry on rows
    that are not bars, flat once 21 rows in a row passed without a bar of its own (absence) - and 1 / (held count)."""
    ref = rt.Reference(panels)
    entry, _ = ref.truth(tree["entry"])
    exit_ = ref.truth(tree["exit"])[0] if tree["exit"] is not None else np.zeros_like(entry)
    n_rows, n_cols = entry.shape
    held = np.zeros((n_rows, n_cols), dtype=bool)
    for j in range(n_cols):
        state, since_bar = False, 0
        for t in range(n_rows):
            if panels.present_values()[t, j]:
                since_bar = 0
                if state and exit_[t, j]:
                    state = False
                elif not state and entry[t, j] and not exit_[t, j]:
                    state = True
            else:
                since_bar += 1
                if since_bar >= 21:
                    state = False
            held[t, j] = state
    out = np.zeros((n_rows, n_cols))
    for t in range(n_rows):
        k = int(held[t].sum())
        for j in range(n_cols):
            out[t, j] = 1.0 / k if held[t, j] else 0.0
    return out


SMA_LIKE = rt.tree(rt.cmp(rt.ind("SMA", period=5), ">", rt.ind("SMA", period=20)),
                   rt.cmp(rt.ind("SMA", period=5), "<=", rt.ind("SMA", period=20)))
BREAKOUT_LIKE = rt.tree(rt.cmp(rt.price("close"), ">", rt.ind("DONCHIAN", "upper", lag=1, period=10)),
                        rt.cmp(rt.price("close"), "<", rt.ind("DONCHIAN", "lower", lag=1, period=5)))
RSI_LIKE = rt.tree(rt.cmp(rt.ind("RSI", period=5), "<", rt.const(35)), rt.cmp(rt.ind("RSI", period=5), ">", rt.const(55)))


@pytest.mark.parametrize("name, tree", [("sma", SMA_LIKE), ("breakout", BREAKOUT_LIKE), ("rsi", RSI_LIKE)])
@pytest.mark.parametrize("kind", ["business", "mixed"])
def test_trees_equal_the_independent_loop_evaluator_on_the_world(name, tree, kind):
    md = raw_market_data(world_frames(kind), 252.0 if kind == "business" else 365.0)
    got = RuleBuilder(tree).generate_signals(md).to_numpy()
    expected = naive_weights(concrete_tree(tree).model_dump(), md.raw)
    np.testing.assert_array_equal(got, expected)
    assert (got > 0).sum() > 30                                        # it trades


def test_differences_from_the_coded_strategies_are_stated_not_fixed():
    """On ONE clean listing (EQ_C: no missing bar, business days) with the coded strategies' long-only reading:

    * SMA_CROSSOVER(5, 20): same state on every bar (its 1/N over every symbol is 1 with one symbol);
    * BREAKOUT(10, 5): same state (an entry and an exit can never fire together: upper(t-1) >= lower(t-1));
    * RSI(5, 35, 55): the coded RSI seeds Wilder's average with the FIRST change (helpers.wilder_rsi) and gives 50 on a flat
      window; the library seeds with the mean of the first n changes and gives NaN: the states differ early and may
      differ later through the hysteresis path. Where several listings are held, the tree's equal weight is 1 / HELD
      (the coded ones 1 / N over every symbol), and on raw panels a missing bar restarts every indicator (the coded
      strategies read forward-filled data)."""
    frames = {"EQ_C": world_frames("business")["EQ_C"]}
    md = raw_market_data(frames)
    filled = MarketData({"EQ_C": frames["EQ_C"]}, 252.0)
    for tree, code, params in ((SMA_LIKE, "SMA_CROSSOVER", {"fast_period": 5, "slow_period": 20}),
                               (BREAKOUT_LIKE, "BREAKOUT", {"entry_window": 10, "exit_window": 5})):
        ours = RuleBuilder(tree).generate_signals(md)["EQ_C"].to_numpy() > 0
        theirs = build_strategy(code, params).generate_signals(filled)["EQ_C"].to_numpy() > 0
        np.testing.assert_array_equal(ours, theirs, err_msg=code)
    ours = RuleBuilder(RSI_LIKE).generate_signals(md)["EQ_C"].to_numpy() > 0
    theirs = build_strategy("RSI", {"period": 5, "oversold": 35, "exit_level": 55}).generate_signals(filled)[
        "EQ_C"].to_numpy() > 0
    assert (ours == theirs).mean() > 0.8          # same rule; any difference comes from the seed (none on this series)
    from lmf_quant.strategies.helpers import wilder_rsi

    lib = INDICATORS["RSI"].compute(md.raw, {"period": 5})["value"]["EQ_C"].to_numpy()
    coded = wilder_rsi(filled.close, 5)["EQ_C"].to_numpy()
    both = ~np.isnan(lib) & ~np.isnan(coded)
    first = int(np.flatnonzero(both)[0])
    assert np.abs(lib - coded)[first:first + 5].max() > 1e-3          # the seed difference shows early ...
    assert np.nanmax(np.abs(lib - coded)[first + 100:]) < 1e-6        # ... and is forgotten (Wilder converges)
    # several listings: 1 / held vs the coded 1 / N
    many = raw_market_data(world_frames("business"))
    w = RuleBuilder(SMA_LIKE).generate_signals(many).to_numpy()
    one_held = (w > 0).sum(axis=1) == 1
    assert one_held.any() and (w[one_held].max(axis=1) == 1.0).all()


# --- grid hook of free parameters (H6) and prior_trials (H10) ---------------------------------------------------------


def test_grid_of_free_parameters_is_validated_and_each_cell_is_a_standalone_tree():
    cfg = config(rt.sma_cross_tree())
    assert grid_hook(CODE) is not None and grid_hook("SMA_CROSSOVER") is None
    validate_grid(cfg, {"$fast": [5, 10, np.int64(15)], "$slow": [30, 60]})
    cell = cell_parameters(CODE, cfg.parameters, {"$fast": np.int64(15), "$slow": 60})
    assert cell["parameters"]["fast"] == {"type": "int", "default": 15, "min": 2, "max": 50}
    assert type(cell["parameters"]["fast"]["default"]) is int
    assert cell["parameters"]["slow"]["default"] == 60 and cell["entry"] == cfg.parameters["entry"]
    c2 = config(cell)
    assert c2.config_hash() != cfg.config_hash() and RuleBuilder(cell).warmup_bars() == 60
    assert cfg.parameters["parameters"]["fast"]["default"] == 10                     # the base is untouched
    bad = [({"fast": [5]}, "free parameter", 'grid["fast"]', "grid_key"),
           ({"$nope": [5]}, "not declared", 'grid["$nope"]', "grid_undeclared"),
           ({"$fast": []}, "No values", 'grid["$fast"]', "grid_empty"),
           ({"$fast": [5, 5]}, "Duplicate", 'grid["$fast"][1]', "grid_duplicate"),
           ({"$fast": [1]}, "outside", 'grid["$fast"][0]', "grid_bounds"),
           ({"$fast": [5.0]}, "not an integer", 'grid["$fast"][0]', "grid_type"),
           ({"$fast": [True]}, "must be numbers", 'grid["$fast"][0]', "grid_type"),
           ({"$fast": [10, "5"]}, "must be numbers", 'grid["$fast"][1]', "grid_type")]
    for grid, text, path, code in bad:
        with pytest.raises(RuleValidationError, match=text) as e:     # path-addressed (audit L12)
            validate_grid(cfg, grid)
        assert [(i.path, i.code) for i in e.value.issues] == [(path, code)] and e.value.location == "grid"
    with pytest.raises(RuleValidationError) as e:                       # every problem, each at its own path
        validate_grid(cfg, {"$fast": [5, "x", 5, 99], "$slow": [10]})
    assert [(i.path, i.code) for i in e.value.issues] == [('grid["$fast"][1]', "grid_type"),
                                                         ('grid["$fast"][2]', "grid_duplicate"),
                                                         ('grid["$fast"][3]', "grid_bounds"),
                                                         ('grid["$slow"][0]', "grid_bounds")]
    with pytest.raises(ValidationError, match="1 or 2"):
        validate_grid(cfg, {"$fast": [5], "$slow": [30], "$x": [1]})
    # a real parameter takes integers and reals; 0.1 and 0.10 are one value
    t = rt.scaled_tree()
    validate_grid(config(t), {"$band": [1, 1.05, 1.1]})
    with pytest.raises(ValidationError, match="Duplicate"):
        validate_grid(config(t), {"$band": [1, 1.0]})                   # compared as numbers, not as text (L3)


def test_every_grid_cell_tree_is_validated_against_every_slot(monkeypatch):
    """Two free parameters feed MACD fast and slow (fast < slow). The grammar already refuses a tree whose declared box
    holds an invalid corner (so every in-range cell of a VALID tree is valid); the hook still validates the tree of every
    cell (defensive), and an invalid cell is refused before anything runs."""
    from lmf_quant.strategies import rule_builder

    def macd(f_hi):
        return rt.tree(rt.cmp(rt.ind("MACD", "line", fast="$f", slow="$s", signal=3), ">", rt.const(0, "price")), None,
                       parameters={"f": rt.int_param(3, 2, f_hi), "s": rt.int_param(8, 6, 12)})
    with pytest.raises(RuleValidationError, match="slow"):
        config(macd(8))                                                 # corner f=8, s=6 is invalid: tree refused
    cfg = config(macd(5))
    validate_grid(cfg, {"$f": [2, 5], "$s": [6, 12]})
    seen = []
    real = rule_builder.interpreter_report

    def spy(raw):
        seen.append((raw["parameters"]["f"]["default"], raw["parameters"]["s"]["default"]))
        rep = real(raw)
        if seen[-1] == (5, 6):                                          # pretend this cell's tree is invalid
            return type(rep)(rep.tree, (rt_issue(),), rep.warnings)
        return rep
    monkeypatch.setattr(rule_builder, "interpreter_report", spy)
    with pytest.raises(ValidationError, match=r"Grid cell \{'\$f': 5, '\$s': 6\}"):
        validate_grid(cfg, {"$f": [2, 5], "$s": [6, 12]})
    assert sorted(seen) == [(2, 6), (2, 12), (5, 6)]                    # every cell, in grid order, until the bad one


def test_oversized_rule_builder_grid_is_refused_before_any_cell_is_validated(monkeypatch):
    """Pre-deploy audit M1: the hook validates the tree of every cell, so the size limit comes first."""
    from lmf_quant.strategies import rule_builder

    cfg = config(rt.sma_cross_tree())
    seen = []
    real = rule_builder.interpreter_report
    monkeypatch.setattr(rule_builder, "interpreter_report", lambda raw: (seen.append(1), real(raw))[1])
    with pytest.raises(ValidationError, match="limit is"):
        validate_grid(cfg, {"$fast": list(range(2, 51)), "$slow": list(range(20, 201))})   # 49 x 181 cells
    assert seen == []


def rt_issue():
    from lmf_quant.strategies.rules.grammar import Issue

    return Issue("entry.left.params", "invalid_params", "MACD: fast must be smaller than slow")


def test_coded_strategy_grids_are_untouched():
    c = BacktestConfig(assets=["X"], strategy="SMA_CROSSOVER", parameters={"fast_period": 10, "slow_period": 50},
                       start_date="2020-01-02", end_date="2021-12-30", initial_capital=1, commission=0, slippage=0)
    validate_grid(c, {"fast_period": [5, 10]})
    with pytest.raises(ValidationError, match="'\\$fast' is not a parameter of SMA_CROSSOVER"):
        validate_grid(c, {"$fast": [5]})
    assert cell_parameters("SMA_CROSSOVER", {"fast_period": 10, "slow_period": 50}, {"fast_period": 5}) == {
        "fast_period": 5, "slow_period": 50}


class _Runs:
    def __init__(self, rows):
        self.rows = rows

    def scalars(self, _query):
        return self.rows


class _Run:
    def __init__(self, kind, base, grid, folds=None):
        self.kind, self.base_config, self.study_params = kind, base, {"grid": grid}
        self.result = {"efficiency": {"folds": folds}} if folds else {}


def test_prior_trials_key_is_strategy_assets_frequency_for_every_tree():
    """H10 (decision D6): every tree of RULE_BUILDER on the same assets and frequency shares ONE counter - editing the tree
    does not reset the Deflated Sharpe's number of trials."""
    a = config(rt.sma_cross_tree())
    b = config(RSI_LIKE)
    base_a, base_b = a.model_dump(mode="json"), b.model_dump(mode="json")
    other_assets = {**base_b, "assets": ["X", "Z"]}
    rows = [_Run("sensitivity", base_a, {"$fast": [5, 10, 15]}), _Run("walk_forward", base_b, {"$x": [1, 2]}, folds=3),
            _Run("sensitivity", other_assets, {"$x": [1, 2, 3, 4]}),
            _Run("sensitivity", {**base_a, "strategy": "SMA_CROSSOVER"}, {"fast_period": [1, 2]})]
    assert prior_trials(_Runs(rows), a) == prior_trials(_Runs(rows), b) == 3 + 2 * 3
    assert a.parameters != b.parameters


# --- audit B4.1.3a fixes ---------------------------------------------------------------------------------------------------

ALWAYS = rt.cmp(rt.price("close"), ">", rt.const(0, "price"))


def test_stale_rows_value_is_pinned():
    assert STALE_ROWS == 21


def _absence_world():
    """The auditor's repro (M1): A = EQ_C rows 0-99 (its data END), B = EQ_A rows 0-199."""
    w = world_frames("business")
    return {"A": w["EQ_C"].iloc[:100], "B": w["EQ_A"].iloc[:200]}


def test_m1_a_listing_whose_data_ends_is_absent_after_stale_rows_and_frees_its_slot():
    frames = _absence_world()
    md = raw_market_data(frames)
    capped = RuleBuilder(rt.tree(ALWAYS, None, sizing=rt.equal_weight(max_positions=1))).generate_signals(md).to_numpy()
    last = 99                                                         # A's last bar
    gone = last + STALE_ROWS                                          # 21 rows without a bar of A: absent there
    assert (capped[:gone, 0] == 1).all() and (capped[:gone, 1] == 0).all()     # A holds the slot, B waits
    assert (capped[gone:, 0] == 0).all() and (capped[gone:, 1] == 1).all()     # A absent: B takes the slot
    free = RuleBuilder(rt.tree(ALWAYS, None)).generate_signals(md).to_numpy()
    assert (free[:gone] == 0.5).all() and (free[gone:, 0] == 0).all() and (free[gone:, 1] == 1).all()
    # causal: every prefix of the run gives the prefix of the weights, bit for bit (no "last bar" knowledge)
    full = RuleBuilder(rt.tree(ALWAYS, None, sizing=rt.equal_weight(max_positions=1))).generate_signals(md)
    for cut in md.index[90:140]:
        part = RuleBuilder(rt.tree(ALWAYS, None, sizing=rt.equal_weight(max_positions=1))).generate_signals(
            md.truncate(cut))
        assert _bits(part) == _bits(full.loc[:cut])


@pytest.mark.parametrize("gap, closed", [(STALE_ROWS - 1, False), (STALE_ROWS, True), (35, True)])
def test_m1_a_halt_shorter_than_stale_rows_keeps_the_position_a_longer_one_closes_it(gap, closed):
    n = 70
    present = [1] * 10 + [0] * gap + [1] * (n - 10 - gap)
    p = rt.panels_from({"X": {"close": [11.0] * n}, "Y": {"close": [11.0 if b else np.nan for b in present]}},
                       present={"X": [1] * n, "Y": present})
    w = weights(rt.tree(UP, DOWN), p)
    back = 10 + gap                                                   # Y's first bar after the halt
    if not closed:
        np.testing.assert_array_equal(w[:, 1], [0.5] * n)            # held through the halt, the slot kept
        return
    off = 10 + STALE_ROWS - 1                                         # the row where Y has missed 21 rows
    assert (w[:off, 1] == 0.5).all() and (w[off:back, 1] == 0).all() and (w[off:back, 0] == 1).all()
    assert (w[back:, 1] == 0.5).all()                                 # re-enters on a TRUE entry on its own bar
    # the absence close is an exit: with cooldown 2 the first 2 bars back are blocked
    wc = weights(rt.tree(UP, DOWN, cooldown=2), p)
    assert (wc[back:back + 2, 1] == 0).all() and (wc[back + 2:, 1] == 0.5).all()


def test_m1_weekends_holidays_and_the_closure_of_a_mixed_calendar_never_close_a_position():
    """EQ_A in a 24/7 index (weekends: 2 rows; the world's 8-session closure: 12 rows) keeps its position from its first
    entry to the end of its data."""
    md = raw_market_data(world_frames("mixed"), 365.0)
    w = RuleBuilder(rt.tree(ALWAYS, None)).generate_signals(md)
    present = md.raw.present
    own = present.index[present["EQ_A"]]
    span = w.loc[own[1]:own[-1], "EQ_A"]
    assert (span > 0).all() and len(span) > len(own)                  # held on every non-bar row in its span too
    idle = (~present["EQ_A"]).astype(int).groupby(present["EQ_A"].cumsum()).cumsum()
    assert idle.loc[own[0]:own[-1]].max() < STALE_ROWS                # (the longest closure is shorter than the rule)


def _vol_tree(period, cooldown=0, **sizing):
    return rt.tree(ALWAYS, None, cooldown=cooldown,
                   sizing=rt.volatility_scaled(0.1, rt.ind("VOLATILITY", period=period, returns="simple", ddof=1,
                                                           periods_per_year=None), 0.5, **sizing))


def test_l6_zero_volatility_never_enters():
    w = weights(_vol_tree(2), rt.one([10.0] * 8))                     # flat closes: volatility exactly 0
    assert (w == 0).all()


def test_l7_no_entry_while_the_volatility_is_unknown():
    """VOLATILITY(4) is unknown on rows 0-3 although the entry is TRUE: no entry there (an entry at row 0 would be
    closed at row 1 by the unknown volatility and its cooldown of 5 bars would still block row 4)."""
    w = weights(_vol_tree(4, cooldown=5), rt.one([10.0, 10.4, 10.1, 10.6, 10.2, 10.7, 10.3]))[:, 0]
    assert (w[:4] == 0).all() and (w[4:] > 0).all()


def test_l9_held_then_symbol_is_code_point_order_not_letter_order():
    p = rt.panels_from({s: {"close": [1, 11, 11]} for s in ("b", "a9", "B", "a10")})
    w = target_weights(concrete_tree(rt.tree(UP, DOWN, sizing=rt.equal_weight(max_positions=2))), p, 252.0)
    assert sorted(w.columns[w.iloc[1] > 0]) == ["B", "a10"]            # "B" < "a10" < "a9" < "b" (code points)


def test_m2_mixed_calendar_volatility_sizing_is_stated_in_the_run():
    from lmf_quant.backtest.runner import rule_tree_warnings

    vol = RuleBuilder(_vol_tree(10))
    eq = RuleBuilder(rt.tree(ALWAYS, None))
    c = config(rt.tree(ALWAYS, None))
    codes = lambda s, cals: {w["code"] for w in rule_tree_warnings(s, c, cals)}     # noqa: E731
    assert "rule_tree_volatility_mixed_calendars" in codes(vol, ["XNYS", "24/7"])
    msg = next(w["message"] for w in rule_tree_warnings(vol, c, ["XNYS", "24/7"])
               if w["code"] == "rule_tree_volatility_mixed_calendars")
    assert "sqrt(365/252)" in msg
    for strat, cals in ((vol, ["XNYS", "BVMF"]), (vol, ["24/7"]), (eq, ["XNYS", "24/7"])):
        assert "rule_tree_volatility_mixed_calendars" not in codes(strat, cals)
    # the convention itself: the same exchange listing gets sqrt(365/252) less weight next to a 24/7 listing
    t = _vol_tree(10)
    p = rt.one(list(20 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.02, 30)))))
    a, b = weights(t, p, 252.0)[:, 0], weights(t, p, 365.0)[:, 0]
    ok = (a > 0) & (a < 0.5)
    assert ok.sum() > 5 and np.allclose(a[ok] / b[ok], math.sqrt(365 / 252), rtol=1e-12)


def test_l12_a_failed_job_stores_the_rule_issues_and_other_shapes_do_not_change():
    from lmf_quant.strategies.rules.grammar import Issue

    exc = RuleValidationError([Issue('grid["$f"][0]', "grid_bounds", "outside")])
    assert structured_error(exc) == {"error_type": "RuleValidationError",
                                     "rule_errors": [{"path": 'grid["$f"][0]', "code": "grid_bounds",
                                                      "message": "outside"}]}
    exc.location = "grid"
    assert structured_error(exc)["location"] == "grid"
    dq = DataQualityError("x", {"S": [{"type": "t"}]})
    assert structured_error(dq) == dq.payload()                        # unchanged
    assert structured_error(ValidationError("plain")) is None           # unchanged
