"""B4.1.5 S5a: ``analytics.comparison.comparability`` - one case per dimension (true and false), exact reasons, and the
classification of every difference (strategy / data / execution) so a data or execution difference is never reported as a
strategy difference. DB-free."""

from __future__ import annotations

import copy

import pytest

from lmf_quant.analytics.comparison import DIMENSION_KEYS, DIMENSIONS, RunRecord, comparability

pytestmark = pytest.mark.strategy_research

CFG = {"assets": ["AAA", "BBB"], "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 50},
       "start_date": "2020-01-02", "end_date": "2021-12-30", "frequency": "1d", "initial_capital": 100_000.0,
       "currency": "BRL", "commission": 0.0005, "slippage": 0.0005, "risk_free": 0.0}
ASSET = {"symbol": "AAA", "provider": "csv", "currency": "BRL", "first_bar": "2020-01-02T00:00:00+00:00",
         "last_bar": "2021-12-30T00:00:00+00:00", "bars": 500, "missing_sessions": 0, "dividend_events": 0,
         "return_decomposition": {"price": 0.1, "total": 0.12}, "listing": {"listing_id": 7}, "source": "x"}
SNAP = {"strategy": {"code": "SMA_CROSSOVER", "version": 1, "implementation_hash": "impl1", "warmup_bars": 50},
        "warmup_bars_loaded": 50, "annualization": {"periods_per_year": 252.0, "basis": "exchange"},
        "execution_rules": {"version": "rules_v10", "late_entry": "x"}, "availability_rule": "instant_v1",
        "assets": [ASSET, {**ASSET, "symbol": "BBB", "listing": {"listing_id": 8}}],
        "event_knowledge": {"rule_version": "k1", "rule_revision": 1, "accepted_bases": ["a"], "as_of": "2026-11-01T00:00:00+00:00",
                            "listings": {"AAA": {"events": 2}}},
        "period_data": {"version": 1, "inputs": {"AAA": {"hash": "pa", "rows": 501}, "BBB": {"hash": "pb", "rows": 501}}}}
REC = {"dataset_hash": "d" * 64, "engine_version": "0.16.2", "first_bar": "2020-01-02T00:00:00+00:00",
       "last_bar": "2021-12-30T00:00:00+00:00", "bars": 500}
TAX = {"name": "IR renda fixa", "brackets": [{"max_days": 180, "rate": 0.225}, {"max_days": None, "rate": 0.15}]}


def run(id_="b", cfg=None, snap=None, **rec) -> RunRecord:
    return RunRecord(id_, cfg if cfg is not None else copy.deepcopy(CFG), snap if snap is not None else copy.deepcopy(SNAP),
                     **{**REC, **rec})


def pair(cfg: dict | None = None, snap=None, **rec) -> dict:
    """Reference ``a`` (base) against ``b`` (base with the changes)."""
    c = {**copy.deepcopy(CFG), **(cfg or {})}
    s = copy.deepcopy(SNAP)
    if callable(snap):
        snap(s)
    return comparability([run("a"), run("b", c, s, **rec)])


def dim(out: dict, key: str) -> dict:
    return next(d for d in out["dimensions"] if d["key"] == key)


def _assets_bars(s):
    s["assets"][0]["bars"] = 499


def _knowledge(s):
    s["event_knowledge"]["listings"] = {"AAA": {"events": 3}}


def _as_of(s):
    s["event_knowledge"]["as_of"] = "2026-11-02T00:00:00+00:00"


def _impl(s):
    s["strategy"]["implementation_hash"] = "impl2"


def _warmup(s):
    s["strategy"]["warmup_bars"] = 200


def _history(s):
    s["warmup_bars_loaded"] = 30


def _both_warmups(s):
    _warmup(s)
    s["warmup_bars_loaded"] = 200


def _period(s):
    s["period_data"]["inputs"]["AAA"]["hash"] = "pa2"


def _ppy(s):
    s["annualization"]["periods_per_year"] = 365.0


def _rules(s):
    s["execution_rules"]["version"] = "rules_v9"


def _avail(s):
    s["availability_rule"] = "by_date_v0"


# (dimension, cfg change, snapshot change, record change, class, effect, exact reason)
CASES = [
    ("strategy", {"strategy": "MOMENTUM", "parameters": {}}, None, {}, "strategy", "info", "strategy differs (parameters, strategy)"),
    ("strategy_implementation", {}, _impl, {}, "strategy", "info", "strategy_implementation differs (implementation_hash)"),
    ("warmup", {}, _warmup, {}, "strategy", "info", "warmup differs"),
    ("warmup_history", {}, _history, {}, "data", "blocking", "warmup_history differs"),
    ("window_requested", {"end_date": "2021-12-29"}, None, {}, "execution", "blocking", "window_requested differs (end_date)"),
    ("window_actual", {}, None, {"first_bar": "2020-01-03T00:00:00+00:00", "bars": 499}, "data", "blocking",
     "window_actual differs (bars, first_bar)"),
    ("assets", {"assets": ["AAA", "CCC"]}, None, {}, "execution", "blocking", "assets differs (assets)"),
    ("costs", {"commission": 0.001}, None, {}, "execution", "blocking", "costs differs (commission)"),
    ("financing", {"financing_spread": 0.01}, None, {}, "execution", "blocking", "financing differs (financing_spread)"),
    ("tax_model", {"tax_model": TAX}, None, {}, "execution", "caveat", "tax_model differs"),
    ("currency", {"currency": "USD"}, None, {}, "execution", "blocking", "currency differs"),
    ("price_basis", {"price_adjustment": "split_only"}, None, {}, "execution", "blocking", "price_basis differs"),
    ("frequency", {"frequency": "1w"}, None, {}, "execution", "blocking", "frequency differs"),
    ("annualization", {}, _ppy, {}, "data", "blocking", "annualization differs"),
    ("execution_timing", {"execution": "next_close"}, None, {}, "execution", "blocking", "execution_timing differs"),
    ("trading_rules", {"fractional_shares": True}, None, {}, "execution", "blocking", "trading_rules differs (fractional_shares)"),
    ("execution_rules", {}, _rules, {}, "execution", "blocking", "execution_rules differs (version)"),
    ("availability_rule", {}, _avail, {}, "execution", "blocking", "availability_rule differs"),
    ("initial_capital", {"initial_capital": 50_000.0}, None, {}, "execution", "blocking", "initial_capital differs"),
    ("benchmark", {"benchmark": "IBOV"}, None, {}, "execution", "caveat", "benchmark differs (benchmark)"),
    ("risk_free", {"risk_free": 0.05}, None, {}, "execution", "blocking", "risk_free differs"),
    ("period_data", {}, _period, {}, "data", "blocking", "period_data differs (AAA)"),
    ("dataset", {}, None, {"dataset_hash": "e" * 64}, "data", "blocking", "dataset differs"),
    ("data_evidence", {}, _assets_bars, {}, "data", "info", "data_evidence differs (AAA)"),
    ("knowledge", {}, _knowledge, {}, "data", "blocking", "knowledge differs (read)"),
    ("knowledge_instant", {}, _as_of, {}, "data", "info", "knowledge_instant differs"),
    ("engine_version", {}, None, {"engine_version": "0.16.1"}, "execution", "blocking", "engine_version differs"),
    ("samples", {"out_of_sample_start": "2021-01-04"}, None, {}, "execution", "caveat", "samples differs"),
    ("risk_report", {"risk": {"lookback": 126}}, None, {}, "execution", "info", "risk_report differs"),
    ("other_config", {"random_seed": 7}, None, {}, "execution", "blocking", "other_config differs (random_seed)"),
]


PAIRED = ("portfolio", "allocator")      # B4.2a: one value, two dimensions (test_allocator_difference_is_its_own_class)


def test_every_dimension_has_a_case():
    assert sorted([c[0] for c in CASES] + list(PAIRED)) == sorted(DIMENSION_KEYS)
    assert {d.cls for d in DIMENSIONS} == {"strategy", "data", "execution", "allocation"}
    assert all(d.effect == "info" for d in DIMENSIONS if d.cls in ("strategy", "allocation"))   # neither ever blocks
    assert DIMENSION_KEYS[-1] == "allocator"                  # appended last: a pure addition to every payload


def test_allocator_difference_is_its_own_class():
    """B4.2a P3: a different portfolio configuration is an ``allocation`` difference (dimension ``allocator``); the older
    ``portfolio`` dimension (class strategy) carries the same value and follows from it - never a strategy difference alone."""
    out = pair({"portfolio": {"method": "equal_weight"}})
    a, p = dim(out, "allocator"), dim(out, "portfolio")
    assert a["status"] == "different" and a["class"] == "allocation" and a["effect"] == "info" and a["explained_by"] == []
    assert a["reason"] == "allocator differs" and a["values"][0] is None and a["values"][1]["method"] == "equal_weight"
    assert p["status"] == "different" and p["explained_by"] == ["allocator"]
    assert p["reason"] == "portfolio differs; follows from allocator"
    assert out["differences"] == {"strategy": ["portfolio"], "data": [], "execution": [], "allocation": ["allocator"]}
    assert out["comparable"] is True and out["verdict"] == "comparable" and out["blocking"] == out["caveats"] == []
    assert out["reasons"] == ["portfolio differs; follows from allocator", "allocator differs"]
    assert [x["key"] for x in out["dimensions"] if x["status"] != "equal"] == list(PAIRED)
    two = comparability([run("a", {**copy.deepcopy(CFG), "portfolio": {"method": "inverse_vol", "lookback": 63}}),
                         run("b", {**copy.deepcopy(CFG), "portfolio": {"method": "inverse_vol", "lookback": 126}})])
    assert dim(two, "allocator")["differing_fields"] == ["lookback"] and two["verdict"] == "comparable"
    # an allocator's lookback sets the history loaded before the start: that data difference follows from it (not blocking)
    hist = comparability([run("a", {**copy.deepcopy(CFG), "portfolio": {"method": "inverse_vol", "lookback": 63}},
                              {**copy.deepcopy(SNAP), "warmup_bars_loaded": 66}),
                          run("b", {**copy.deepcopy(CFG), "portfolio": {"method": "inverse_vol", "lookback": 126}},
                              {**copy.deepcopy(SNAP), "warmup_bars_loaded": 131}, dataset_hash="e" * 64)])
    assert dim(hist, "warmup_history")["explained_by"] == ["allocator"] and hist["verdict"] == "comparable"
    same = pair({}, _history)                                   # the same allocator: a shorter history still blocks (H2)
    assert same["blocking"] == ["warmup_history"]


# B4.2a audit M1 repro pairs: the allocators differ but their warm-up REQUIREMENT does not (strategy warm-up 50 in both); run b
# loaded only 30 bars (a shorter history: a data fact) -> blocking, exactly as at 6bc4b6b
M1_PAIRS = [({"method": "equal_weight", "rebalance": "M"}, {"method": "equal_weight", "rebalance": "W"}),
            ({"method": "inverse_vol", "lookback": 63, "rebalance": "M"}, {"method": "inverse_vol", "lookback": 63, "rebalance": "W"}),
            (None, {"method": "equal_weight"})]


@pytest.mark.parametrize("pa,pb", M1_PAIRS, ids=["equal_weight_M_vs_W", "inverse_vol_63_M_vs_W", "none_vs_equal_weight"])
def test_m1_a_shorter_history_is_not_excused_by_an_allocator_that_needs_the_same_history(pa, pb):
    loaded_a = 64 if pa and pa.get("lookback") else 50
    a = run("a", {**copy.deepcopy(CFG), "portfolio": pa}, {**copy.deepcopy(SNAP), "warmup_bars_loaded": loaded_a})
    b = run("b", {**copy.deepcopy(CFG), "portfolio": pb}, {**copy.deepcopy(SNAP), "warmup_bars_loaded": 30}, dataset_hash="e" * 64)
    out = comparability([a, b])
    d = dim(out, "warmup_history")
    assert d["status"] == "different" and d["explained_by"] == [] and out["blocking"] == ["warmup_history"], out["reasons"]
    assert out["verdict"] == "not_comparable"


def test_m1_requirement_differs_but_a_run_loaded_less_than_its_own_requirement():
    a = run("a", {**copy.deepcopy(CFG), "portfolio": {"method": "inverse_vol", "lookback": 63}}, {**copy.deepcopy(SNAP), "warmup_bars_loaded": 66})
    b = run("b", {**copy.deepcopy(CFG), "portfolio": {"method": "inverse_vol", "lookback": 126}},
            {**copy.deepcopy(SNAP), "warmup_bars_loaded": 100}, dataset_hash="e" * 64)      # needs 127, loaded 100: history short
    out = comparability([a, b])
    assert dim(out, "warmup_history")["explained_by"] == [] and out["blocking"] == ["warmup_history"]


def test_m1_allocator_needs_differ_but_the_strategy_warmup_dominates_the_requirement():
    """inverse_vol 63 vs 126 (needs 64 vs 127) under a strategy warm-up of 200: the requirement is 200 for both, so a history
    difference cannot follow from the allocator."""
    snap = {**copy.deepcopy(SNAP), "strategy": {**SNAP["strategy"], "warmup_bars": 200}}
    a = run("a", {**copy.deepcopy(CFG), "portfolio": {"method": "inverse_vol", "lookback": 63}}, {**snap, "warmup_bars_loaded": 205})
    b = run("b", {**copy.deepcopy(CFG), "portfolio": {"method": "inverse_vol", "lookback": 126}},
            {**copy.deepcopy(snap), "warmup_bars_loaded": 210}, dataset_hash="e" * 64)
    out = comparability([a, b])
    assert dim(out, "warmup_history")["explained_by"] == [] and out["blocking"] == ["warmup_history"]


def test_m1_requirement_rule_matches_the_runner():
    from lmf_quant.analytics.comparison import _history_requirement
    from lmf_quant.backtest.config import BacktestConfig
    from lmf_quant.backtest.runner import BacktestRunner

    for p in (None, {"method": "equal_weight"}, {"method": "inverse_vol", "lookback": 126}, {"method": "momentum", "lookback": 20},
              {"method": "hrp", "lookback": 300}):
        cfg = BacktestConfig.model_validate({**CFG, "portfolio": p})
        r = run("a", cfg.model_dump(mode="json"))
        assert _history_requirement(cfg.model_dump(mode="json"), r) == BacktestRunner.warmup_bars(cfg), p


def test_identical_backtests_are_comparable_on_every_dimension():
    out = comparability([run("a"), run("b")])
    assert out["comparable"] is True and out["verdict"] == "comparable"
    assert out["blocking"] == out["caveats"] == out["reasons"] == []
    assert out["differences"] == {"strategy": [], "data": [], "execution": [], "allocation": []}
    assert [d["status"] for d in out["dimensions"]] == ["equal"] * len(DIMENSION_KEYS)
    assert out["ids"] == ["a", "b"] and out["reference"] == "a"


@pytest.mark.parametrize("key,cfg,snap,rec,cls,effect,reason", CASES, ids=[c[0] for c in CASES])
def test_one_dimension_differs(key, cfg, snap, rec, cls, effect, reason):
    out = pair(cfg, snap, **rec)
    d = dim(out, key)
    assert d["status"] == "different" and d["class"] == cls and d["effect"] == effect
    assert d["reason"] == reason and d["explained_by"] == []
    assert d["values"][0] != d["values"][1]
    # the difference is reported in ITS class only - a data / execution difference is never a strategy difference
    assert [k for c, keys in out["differences"].items() for k in keys if k == key] == [key]
    assert key in out["differences"][cls]
    assert out["blocking"] == ([key] if effect == "blocking" else [])
    assert out["caveats"] == ([key] if effect == "caveat" else [])
    assert out["comparable"] is (effect != "blocking")
    assert out["verdict"] == {"blocking": "not_comparable", "caveat": "comparable_with_caveats", "info": "comparable"}[effect]
    assert out["reasons"] == [reason]
    # nothing else moved
    assert [x["key"] for x in out["dimensions"] if x["status"] != "equal"] == [key]


def test_strategy_differences_alone_keep_the_backtests_comparable_and_classified_as_strategy():
    out = pair({"strategy": "MOMENTUM", "parameters": {"lookback": 60}}, lambda s: (_impl(s), _both_warmups(s)),
               dataset_hash="f" * 64)
    assert out["comparable"] is True and out["verdict"] == "comparable"
    assert out["differences"]["strategy"] == ["strategy", "strategy_implementation", "warmup"]
    # the loaded history follows from the declared warm-up; the dataset hash covers the warm-up bars and period_data PROVES
    # the in-period inputs equal: neither is a data difference by itself
    assert dim(out, "warmup_history")["explained_by"] == ["warmup"]
    d = dim(out, "dataset")
    assert d["status"] == "different" and d["class"] == "data" and d["explained_by"] == ["warmup", "warmup_history"]
    assert d["reason"] == "dataset differs; follows from warmup, warmup_history"
    assert out["differences"]["data"] == ["warmup_history", "dataset"] and out["blocking"] == [] and out["caveats"] == []


def test_a_dataset_difference_without_explanation_is_a_blocking_data_difference():
    out = pair({"strategy": "MOMENTUM", "parameters": {}}, None, dataset_hash="f" * 64)
    assert out["blocking"] == ["dataset"] and out["verdict"] == "not_comparable"
    assert out["differences"] == {"strategy": ["strategy"], "data": ["dataset"], "execution": [], "allocation": []}


def test_a_requested_window_explains_the_actual_window_and_blocks_once():
    out = pair({"start_date": "2020-02-03"}, None, first_bar="2020-02-03T00:00:00+00:00", bars=480)
    assert dim(out, "window_actual")["explained_by"] == ["window_requested"]
    assert dim(out, "window_actual")["reason"] == "window_actual differs (bars, first_bar); follows from window_requested"
    assert out["blocking"] == ["window_requested"]
    assert out["differences"] == {"strategy": [], "data": ["window_actual"], "execution": ["window_requested"], "allocation": []}


def test_assets_in_another_order_are_named_as_such():
    out = pair({"assets": ["BBB", "AAA"]})
    assert dim(out, "assets")["reason"] == "assets differs (assets (same set, different order))"
    assert out["blocking"] == ["assets"]


def test_conventions_of_absent_records():
    """Absent execution_rules = rules_v0, absent availability rule = by_date_v0, absent annualization = the frequency's
    factor (the conventions of reruns and of stored_periods_per_year): equal to the explicit values."""
    from lmf_quant.backtest import execution_rules as xr

    old = copy.deepcopy(SNAP)
    for k in ("execution_rules", "availability_rule", "annualization"):
        old.pop(k)
    new = copy.deepcopy(SNAP)
    new["execution_rules"] = xr.record("rules_v0")             # audit LOW-1: the FULL record of rules_v0
    new["availability_rule"] = "by_date_v0"
    new["annualization"] = {"periods_per_year": 252}
    out = comparability([run("a", snap=old), run("b", snap=new)])
    for key in ("execution_rules", "availability_rule", "annualization"):
        assert dim(out, key)["status"] == "equal", key


def test_values_not_recorded_are_unknown_never_equal():
    old = copy.deepcopy(SNAP)
    old["strategy"] = {"code": "SMA_CROSSOVER", "version": 1}          # recorded before the implementation hash
    out = comparability([run("a"), run("b", snap=old, engine_version=None, dataset_hash=None)])
    assert dim(out, "strategy_implementation")["status"] == "unknown"          # info: not a caveat
    assert dim(out, "engine_version")["status"] == "unknown" and dim(out, "engine_version")["missing"] == [1]
    assert dim(out, "dataset")["reason"] == "dataset not recorded by backtest(s) b"
    assert out["comparable"] is True and out["verdict"] == "comparable_with_caveats"
    assert out["caveats"] == ["dataset", "engine_version"]


def test_a_config_key_no_dimension_knows_is_blocking():
    """Completeness: a field added to BacktestConfig later is compared (other_config), never ignored."""
    a = {**copy.deepcopy(CFG), "new_methodology_field": 1}
    b = {**copy.deepcopy(CFG), "new_methodology_field": 2}
    out = comparability([run("a", a), run("b", b)])
    assert out["blocking"] == ["other_config"]
    assert dim(out, "other_config")["reason"] == "other_config differs (new_methodology_field)"


def test_labels_and_execution_permissions_are_not_compared():
    out = pair({"name": "outro rótulo", "data_quality_override": True})
    assert out["verdict"] == "comparable" and out["reasons"] == []


def test_three_backtests_list_every_value_in_order():
    c = {**copy.deepcopy(CFG), "commission": 0.002}
    out = comparability([run("a"), run("b"), run("c", c)])
    d = dim(out, "costs")
    assert [v["commission"] for v in d["values"]] == [0.0005, 0.0005, 0.002]
    assert out["blocking"] == ["costs"] and out["ids"] == ["a", "b", "c"]


def test_data_evidence_shows_digests_and_the_differing_assets():
    out = pair({}, _assets_bars)
    d = dim(out, "data_evidence")
    assert [v["assets"] for v in d["values"]] == [2, 2] and d["values"][0]["digest"] != d["values"][1]["digest"]
    assert d["differing_fields"] == ["AAA"]


def test_mixed_differences_land_in_their_own_classes():
    out = pair({"strategy": "MOMENTUM", "parameters": {}, "commission": 0.001}, _assets_bars)
    assert out["differences"] == {"strategy": ["strategy"], "data": ["data_evidence"], "execution": ["costs"], "allocation": []}
    assert out["blocking"] == ["costs"]                    # data_evidence: supporting info only (audit H1)


def test_one_legacy_configuration_makes_every_configuration_compared_as_stored():
    """A legacy config that no longer validates is compared AS STORED, and so is the other one: normalizing only the valid
    one would report its filled-in defaults (fixed_fee, financing...) as differences."""
    legacy = {**copy.deepcopy(CFG), "legacy_field": 1}
    out = comparability([run("a", legacy), run("b")])
    assert out["blocking"] == ["other_config"]
    assert [d["key"] for d in out["dimensions"] if d["status"] != "equal"] == ["other_config"]
    assert dim(out, "other_config")["reason"] == "other_config differs (legacy_field)"


# --- audit B4.1.5 regressions (H1, H2, M1, LOW-1): the audit repros, inverted -------------------------------------------

def _other_strategy(s):
    s["strategy"] = {"code": "BUY_AND_HOLD", "version": 1, "implementation_hash": "impl9", "warmup_bars": 0}
    s["warmup_bars_loaded"] = 0


BH = {"strategy": "BUY_AND_HOLD", "parameters": {}}


def test_h1_a_warmup_difference_explains_the_dataset_only_when_period_data_proves_the_period_equal():
    out = pair(BH, _other_strategy, dataset_hash="e" * 64)
    assert dim(out, "dataset")["explained_by"] == ["warmup", "warmup_history"] and out["verdict"] == "comparable"


def test_h1_an_in_period_difference_is_blocking_whatever_the_warmups():
    out = pair(BH, lambda s: (_other_strategy(s), _period(s)), dataset_hash="e" * 64)
    assert out["blocking"] == ["period_data"] and out["verdict"] == "not_comparable"
    assert dim(out, "period_data")["reason"] == "period_data differs (AAA)"
    assert dim(out, "dataset")["explained_by"] == ["period_data"]          # the cause blocks
    assert dim(out, "data_evidence")["status"] == "equal"                  # counts / extremes could not see it


def test_h1_without_period_data_the_in_period_equality_is_not_proven():
    old = copy.deepcopy(SNAP)
    old.pop("period_data")
    b = copy.deepcopy(SNAP)
    _other_strategy(b)
    out = comparability([run("a", snap=old), run("b", {**copy.deepcopy(CFG), **BH}, b, dataset_hash="e" * 64)])
    assert dim(out, "period_data")["status"] == "unknown"
    d = dim(out, "dataset")
    assert d["explained_by"] == [] and d["unattributed"] == ["period_data"]
    assert d["reason"] == "dataset differs; cannot be attributed (period_data not recorded)"
    assert out["comparable"] is True and out["verdict"] == "comparable_with_caveats"     # never plain comparable
    assert out["caveats"] == ["period_data", "dataset"]


def test_h1_without_period_data_and_the_same_warmups_a_dataset_difference_still_blocks():
    old = copy.deepcopy(SNAP)
    old.pop("period_data")
    out = comparability([run("a", snap=old), run("b", snap=copy.deepcopy(old), dataset_hash="e" * 64)])
    assert out["blocking"] == ["dataset"] and out["caveats"] == ["period_data"]


def test_h1_inputs_read_by_one_backtest_only_follow_from_the_benchmark():
    def bench(s):
        s["period_data"]["inputs"]["benchmark:IBOV"] = {"hash": "pi", "rows": 501}
    out = pair({"benchmark": "IBOV"}, bench)
    d = dim(out, "period_data")
    assert d["differing_fields"] == ["benchmark:IBOV (not read by every backtest)"] and d["explained_by"] == ["benchmark"]
    assert out["blocking"] == [] and out["caveats"] == ["benchmark"]
    unexplained = pair({}, bench)
    assert unexplained["blocking"] == ["period_data"]


def test_h2_a_shorter_history_of_the_same_strategy_is_a_blocking_data_difference():
    out = pair({}, _history, dataset_hash="e" * 64)
    assert out["differences"] == {"strategy": [], "data": ["warmup_history", "dataset"], "execution": [], "allocation": []}
    assert out["blocking"] == ["warmup_history"] and out["verdict"] == "not_comparable"
    assert dim(out, "dataset")["explained_by"] == ["warmup_history"]      # follows from the (blocking) history
    assert dim(out, "warmup_history")["class"] == "data" and dim(out, "warmup")["status"] == "equal"


def test_m1_an_unknown_explainer_never_explains():
    old = copy.deepcopy(SNAP)
    old["strategy"].pop("warmup_bars")             # the declared warm-up not recorded
    out = comparability([run("a"), run("b", snap=old, first_bar="2020-01-03T00:00:00+00:00")])
    d = dim(out, "window_actual")
    assert d["explained_by"] == [] and out["blocking"] == ["window_actual"]
    hist = copy.deepcopy(old)
    hist["warmup_bars_loaded"] = 30
    out = comparability([run("a"), run("b", snap=hist)])
    d = dim(out, "warmup_history")
    assert dim(out, "warmup")["status"] == "unknown" and d["explained_by"] == [] and d["unattributed"] == ["warmup"]
    assert out["caveats"] == ["warmup_history"] and out["blocking"] == []


def test_low1_an_absent_execution_rules_record_equals_the_full_rules_v0_record():
    from lmf_quant.backtest import execution_rules as xr

    old, new = copy.deepcopy(SNAP), copy.deepcopy(SNAP)
    old.pop("execution_rules")
    new["execution_rules"] = xr.record("rules_v0")
    assert dim(comparability([run("a", snap=old), run("b", snap=new)]), "execution_rules")["status"] == "equal"
