"""B4.4 U1 - the unified comparison, DB-free: the config diff value by value in the classification of the existing comparability
(hand-built worlds with known differences), the guard that every covered configuration key feeds a dimension, the additive
``unrecorded`` argument of ``comparability`` (default behaviour untouched), the reconstruction of a sensitivity / walk-forward cell
configuration verified against its recorded ``config_hash``, and the absence of any ranking vocabulary.

Every value is synthetic. The cell configuration rule tested here is the one of ``research.sensitivity.run_sensitivity`` /
``research.walk_forward.run_walk_forward`` (read: base config, ``parameters`` from ``cell_parameters``, ``name = None``; walk-forward:
the fold's TRAIN window and no ``out_of_sample_start``)."""

from __future__ import annotations

import copy
import json
import uuid

import pytest

from lmf_quant.analytics import comparison as cmp
from lmf_quant.analytics import unified_comparison as uc
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.errors import ValidationError
from lmf_quant.database.models import ResearchCell, ResearchRun
from lmf_quant.services import unified_comparison as svc

pytestmark = pytest.mark.strategy_research

CFG = {"assets": ["AAA", "BBB"], "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 50},
       "start_date": "2020-01-02", "end_date": "2021-12-30", "frequency": "1d", "initial_capital": 100_000.0,
       "currency": "BRL", "commission": 0.0005, "slippage": 0.0005, "risk_free": 0.0}
SNAP = {"strategy": {"code": "SMA_CROSSOVER", "version": 1, "implementation_hash": "impl1", "warmup_bars": 50},
        "warmup_bars_loaded": 50, "annualization": {"periods_per_year": 252.0, "basis": "exchange"},
        "execution_rules": {"version": "rules_v10"}, "availability_rule": "instant_v1"}
REC = {"engine_version": "0.16.2", "first_bar": "2020-01-02T00:00:00+00:00", "last_bar": "2021-12-30T00:00:00+00:00", "bars": 500}


def run(id_, cfg_over=None, snap=None, dataset_hash="d" * 64, **rec):
    cfg = {**copy.deepcopy(CFG), **(cfg_over or {})}
    return cmp.RunRecord(id_, cfg, copy.deepcopy(SNAP) if snap is None else snap, dataset_hash=dataset_hash, **{**REC, **rec})


def diff_of(runs, tiers=None, unrecorded=None):
    comp = cmp.comparability(runs, unrecorded)
    configs = cmp.normalized_configs([r.config for r in runs])
    return comp, uc.config_diff(configs, comp, tiers or [None] * len(runs), [r.id for r in runs])


def entry(diff, path):
    return next(e for e in diff["entries"] if e["path"] == path)


# --- the guard -------------------------------------------------------------------------------------------------------------

def test_every_covered_config_key_feeds_a_dimension():
    """A key comparability covers but this table does not map would silently land in other_config: fail instead."""
    assert set(uc.KEY_DIMENSION) == set(cmp.COVERED_KEYS)
    assert set(uc.KEY_DIMENSION.values()) <= set(cmp.DIMENSION_KEYS)
    assert uc.CONFIG_DIMENSIONS | {"portfolio"} >= set(uc.KEY_DIMENSION.values())


# --- the diff, in the classification of comparability ---------------------------------------------------------------------

def test_parameter_cost_and_asset_differences_by_leaf_with_the_comparability_classes():
    a = run("a")
    b = run("b", {"parameters": {"fast_period": 5, "slow_period": 50}, "commission": 0.002, "assets": ["BBB", "CCC"]})
    comp, d = diff_of([a, b])
    p = entry(d, "parameters.fast_period")
    assert (p["values"], p["class"], p["dimension"], p["effect"], p["status"]) == ([10, 5], "strategy", "strategy", "info", "different")
    assert "parameters.slow_period" not in {e["path"] for e in d["entries"]}            # equal leaf: not an entry
    c = entry(d, "commission")
    assert (c["values"], c["class"], c["dimension"], c["effect"]) == ([0.0005, 0.002], "execution", "costs", "blocking")
    assert "slippage" not in {e["path"] for e in d["entries"]}
    s = entry(d, "assets")
    assert s["dimension"] == "assets" and s["list_diff"] == {"1": {"added": ["CCC"], "removed": ["AAA"], "order_only": False}}
    # the class / effect are the ones of the SAME comparability call, not a second classification
    for e in d["entries"]:
        if e["source"] == "config":
            dim = next(x for x in comp["dimensions"] if x["key"] == e["dimension"])
            assert (e["class"], e["effect"], e["explained_by"]) == (dim["class"], dim["effect"], dim["explained_by"])
    assert d["equal"] is False and d["by_class"]["strategy"] >= 1 and d["by_class"]["execution"] >= 2


def test_identical_runs_have_no_difference_and_only_what_neither_recorded():
    """Same configuration, same snapshot: nothing differs; the only entries are dimensions NEITHER run recorded (no per-input
    data digest in this synthetic snapshot), said as not recorded - never as equal."""
    _, d = diff_of([run("a"), run("b")])
    assert d["equal"] is True and set(d["by_class"].values()) == {0}
    assert d["entries"] and all(e["status"] == "not_recorded" and e["missing_items"] == [0, 1] for e in d["entries"])
    assert {e["path"] for e in d["entries"]} == {"period_data", "data_evidence"}


def test_asset_order_only_is_said_so():
    _, d = diff_of([run("a"), run("b", {"assets": ["BBB", "AAA"]})])
    assert entry(d, "assets")["list_diff"] == {"1": {"added": [], "removed": [], "order_only": True}}


def test_recorded_dimension_flattened_and_not_recorded_dimension():
    a = run("a")
    b = run("b", snap={**copy.deepcopy(SNAP), "execution_rules": {"version": "rules_v11"},
                       "strategy": {"code": "SMA_CROSSOVER", "version": 2, "implementation_hash": "impl2", "warmup_bars": 50}})
    comp, d = diff_of([a, b])
    v = entry(d, "execution_rules.version")
    assert (v["values"], v["class"], v["effect"], v["source"], v["dimension"]) == (["rules_v10", "rules_v11"], "execution", "blocking",
                                                                                  "recorded", "execution_rules")
    assert entry(d, "strategy_implementation.version")["values"] == [1, 2]
    assert entry(d, "strategy_implementation.implementation_hash")["values"] == ["impl1", "impl2"]
    assert "execution_rules" in comp["blocking"]
    # a run that recorded nothing: not_recorded, naming who did not record it
    _, d2 = diff_of([a, run("c", snap={})])
    nr = {e["path"]: e for e in d2["entries"] if e["status"] == "not_recorded" and e["missing_items"] == [1]}
    assert "strategy_implementation" in nr and all(e["reason"] == "não gravado por: c" for e in nr.values())
    si = nr["strategy_implementation"]                       # what the run that DID record it says stays in the entry
    assert si["values"][0]["implementation_hash"] == "impl1" and si["values"][1] is None


def test_unrecorded_argument_turns_convention_fallbacks_into_unknown_and_is_additive():
    """A study cell has no snapshot: comparability's extractors would read it as rules_v0 / by_date_v0 / the frequency's
    annualization (conventions for OLD BACKTESTS). ``unrecorded`` makes those dimensions unknown for that run; without it nothing
    changes (the existing callers)."""
    a, cell = run("a"), run("cell", snap={}, first_bar=None, last_bar=None, bars=None)
    plain = cmp.comparability([a, cell])
    assert _dim(plain, "execution_rules")["status"] == "different" and plain["verdict"] == "not_comparable"   # the fallback
    assert cmp.comparability([a, cell], None) == plain and cmp.comparability([a, cell], {}) == plain
    skip = {k: frozenset({1}) for k in svc.UNRECORDED_BY_CELLS}
    fixed = cmp.comparability([a, cell], skip)
    for k in svc.UNRECORDED_BY_CELLS:
        assert _dim(fixed, k)["status"] == "unknown" and _dim(fixed, k)["missing"] == [1], k
    assert "execution_rules" not in fixed["blocking"] and "execution_rules" in fixed["caveats"]
    assert fixed["verdict"] == "comparable_with_caveats"


def _dim(out, key):
    return next(d for d in out["dimensions"] if d["key"] == key)


def test_tier_entries_are_informational_and_missing_tiers_are_not_recorded():
    t1 = {"tier": "A", "providers": ["csv"], "exploratory_providers": []}
    t2 = {"tier": "C", "providers": ["csv", "yahoo"], "exploratory_providers": ["yahoo"]}
    _, d = diff_of([run("a"), run("b")], [t1, t2])
    tier = entry(d, "data_tier.tier")
    assert (tier["values"], tier["class"], tier["effect"], tier["source"]) == (["A", "C"], "data", "info", "derived")
    assert entry(d, "data_tier.providers")["values"] == [["csv"], ["csv", "yahoo"]]
    _, d2 = diff_of([run("a"), run("b")], [t1, None])
    miss = entry(d2, "data_tier")
    assert miss["status"] == "not_recorded" and miss["missing_items"] == [1] and miss["values"] == ["A", None]
    # an item that recorded no tier is not "a different tier": the leaves are compared among the recording items only
    assert not [e for e in d2["entries"] if e["path"].startswith("data_tier.")]
    _, d4 = diff_of([run("a"), run("b"), run("c")], [t1, t2, None])
    assert entry(d4, "data_tier.tier")["values"] == ["A", "C", None] and entry(d4, "data_tier.tier")["missing_items"] == [2]
    _, d3 = diff_of([run("a"), run("b")], [None, None])
    assert not [e for e in d3["entries"] if e["path"].startswith("data_tier")]


def test_metrics_block_keeps_missing_values_missing():
    """Side by side exactly as stored: a metric the run did not record (None, or no key) stays null - never 0."""
    def item(metrics):
        return svc.Item(ref={}, kind="study_cell", label="x", config=CFG, record=run("x"), origin="reconstructed_verified",
                        config_hash="h", dataset_hash=None, engine_version="e", created_at=None, metrics=metrics)

    out = svc._metrics_block([item({"sharpe": None, "cagr": 0.1}), item(None), item({"sharpe": 0.0, "total_return": -0.2})], None)
    assert out["keys"] == list(svc.CELL_METRICS) and out["common_window"] is None
    v = out["values"]
    assert v[0]["sharpe"] is None and v[0]["cagr"] == 0.1 and v[0]["calmar"] is None and v[1] is None
    assert v[2]["sharpe"] == 0.0 and v[2]["total_return"] == -0.2 and v[2]["cagr"] is None
    assert out["basis"] == ["célula: métricas gravadas na célula"] * 3


def test_execution_delay_is_in_the_diff_when_it_differs():
    """V12: ``execution_delay`` (absent while unset) is not a covered key: it lands in other_config like every uncovered key (so a
    difference is never silent), as a leaf entry with the absent side null."""
    comp, d = diff_of([run("a"), run("b", {"execution_delay": 3})])
    e = entry(d, "execution_delay")
    assert (e["values"], e["absent_in"], e["dimension"], e["class"], e["effect"], e["source"]) == (
        [None, 3], [0], "other_config", "execution", "blocking", "config")
    assert "other_config" in comp["blocking"] and "execution_delay" not in cmp.COVERED_KEYS
    _, d2 = diff_of([run("a", {"execution_delay": 2}), run("b", {"execution_delay": 3})])
    assert entry(d2, "execution_delay")["values"] == [2, 3] and entry(d2, "execution_delay")["absent_in"] == []


def test_delay_sensitivity_cells_are_backtest_backed():
    assert "delay_sensitivity" in svc.BACKTEST_BACKED and "delay_sensitivity" in svc.CELL_KINDS


def test_explained_by_travels_with_the_entry():
    """A recorded difference that FOLLOWS from another (the dataset hash from the window) says so, as comparability does."""
    comp, d = diff_of([run("a"), run("b", {"end_date": "2021-06-30"}, dataset_hash="e" * 64)])
    e = entry(d, "dataset")
    assert e["source"] == "recorded" and e["explained_by"] == _dim(comp, "dataset")["explained_by"] and "window_requested" in e["explained_by"]
    assert entry(d, "end_date")["explained_by"] == [] and "dataset" not in comp["blocking"]


def test_a_run_that_recorded_nothing_is_not_a_difference_in_the_leaves():
    a, b = run("a"), run("b", snap={**copy.deepcopy(SNAP), "execution_rules": {"version": "rules_v11"}})
    skip = {"execution_rules": frozenset({2})}            # c is a study cell: it did not record the rules (see unrecorded above)
    _, d = diff_of([a, b, run("c", snap={})], unrecorded=skip)
    v = entry(d, "execution_rules.version")
    assert v["values"] == ["rules_v10", "rules_v11", None] and v["missing_items"] == [2] and v["absent_in"] == []
    same = run("s", snap={**copy.deepcopy(SNAP), "execution_rules": {"version": "rules_v10", "extra": 1}})
    _, d2 = diff_of([a, same, run("c", snap={})], unrecorded=skip)
    assert [e["path"] for e in d2["entries"] if e["path"].startswith("execution_rules") and e["status"] == "different"] == [
        "execution_rules.extra"]                              # the only leaf the recording items disagree on
    assert uc.walk_present([1, uc.ABSENT, 1], [1], ("x",)) == [] and uc.walk_present([{"k": 1}, None, {"k": 2}], [1], ("x",)) == [
        (("x", "k"), [1, uc.ABSENT, 2])]


def test_walk_semantics():
    A = uc.ABSENT
    assert uc.walk([{"x": 1}, {"x": 1}]) == []
    assert uc.walk([{"x": {"y": 1, "z": 2}}, {"x": {"y": 1, "z": 3}}]) == [(("x", "z"), [2, 3])]
    # a key present in one item only: leaves under it, ABSENT where the key does not exist
    assert uc.walk([A, {"m": 0.1, "n": 20}], ("liquidity",)) == [(("liquidity", "m"), [A, 0.1]), (("liquidity", "n"), [A, 20])]
    # a dict against a non-dict: ONE leaf at that path, whole values
    assert uc.walk([None, {"method": "equal_weight"}], ("portfolio",)) == [(("portfolio",), [None, {"method": "equal_weight"}])]
    assert uc.walk([[1, 2], [1, 2]], ("l",)) == [] and uc.walk([[1, 2], [2, 1]], ("l",)) == [(("l",), [[1, 2], [2, 1]])]


def test_entries_are_ordered_and_without_ranking_vocabulary():
    a = run("a")
    b = run("b", {"parameters": {"fast_period": 5, "slow_period": 60}, "commission": 0.002},
            snap={**copy.deepcopy(SNAP), "execution_rules": {"version": "rules_v11"}}, dataset_hash="e" * 64)
    _, d = diff_of([a, b], [{"tier": "A", "providers": [], "exploratory_providers": []},
                            {"tier": "B", "providers": [], "exploratory_providers": []}])
    order = [(uc.CLASS_ORDER.index(e["class"]), uc.SOURCE_ORDER.index(e["source"]), e["path"]) for e in d["entries"]]
    assert order == sorted(order)
    _, d2 = diff_of([a, b], [{"tier": "A", "providers": [], "exploratory_providers": []},
                             {"tier": "B", "providers": [], "exploratory_providers": []}])
    assert json.dumps(d, sort_keys=True) == json.dumps(d2, sort_keys=True)                       # deterministic

    def keys(o):
        if isinstance(o, dict):
            for k, v in o.items():
                yield str(k).lower()
                yield from keys(v)
        elif isinstance(o, list):
            for v in o:
                yield from keys(v)
    banned = ("rank", "score", "best", "winner", "worse", "better")
    assert not [k for k in keys(d) if any(b_ in k for b_ in banned)]


# --- reconstruction of a sensitivity / walk-forward cell, verified against its recorded hash -------------------------------

BASE = {**CFG, "initial_capital": 100000.0, "name": None}


def _cell_hash(base: dict, params: dict, **over) -> str:
    cfg = BacktestConfig.model_validate({**base, **over, "name": None})
    return BacktestConfig.model_validate(cfg.model_copy(update={"parameters": {**cfg.parameters, **params}, "name": None})
                                         .model_dump()).config_hash()


def _study(kind="sensitivity", base=None, result=None):
    base = BacktestConfig.model_validate(base or BASE).model_dump(mode="json")
    return ResearchRun(id=uuid.uuid4(), kind=kind, name="s", base_config=base, study_params={}, result=result or {},
                       engine_version="0.17.0", app_version="0.1.0")


def _cell(study, params, h, fold=None, valid=True):
    return ResearchCell(research_run_id=study.id, fold=fold, strategy="SMA_CROSSOVER", params=params, config_hash=h, dataset_hash="d" * 64,
                        valid=valid, error=None if valid else "boom", metrics={"sharpe": 1.0}, engine_version="0.17.0")


def test_sensitivity_cell_configuration_is_reconstructed_and_verified():
    s = _study()
    params = {"fast_period": 5}
    cell = _cell(s, params, _cell_hash(s.base_config, params))
    cfg = svc.reconstruct_cell_config(s, cell, 0)
    assert cfg["parameters"] == {"fast_period": 5, "slow_period": 50} and cfg["name"] is None
    assert BacktestConfig.model_validate(cfg).config_hash() == cell.config_hash
    assert cfg["commission"] == CFG["commission"] and cfg["assets"] == CFG["assets"]


def test_walk_forward_cell_uses_the_fold_train_window_and_no_oos_start():
    base = {**BASE, "out_of_sample_start": "2021-06-01"}
    folds = [{"fold": 1, "train_start": "2020-01-02", "train_end": "2020-12-31", "test_start": "2021-01-04", "test_end": "2021-06-30"},
             {"fold": 2, "train_start": "2020-07-01", "train_end": "2021-06-30", "test_start": "2021-07-01", "test_end": "2021-12-30"}]
    s = _study("walk_forward", base, {"folds": folds})
    h2 = _cell_hash(s.base_config, {"fast_period": 7}, start_date="2020-07-01", end_date="2021-06-30", out_of_sample_start=None)
    cfg = svc.reconstruct_cell_config(s, _cell(s, {"fast_period": 7}, h2, fold=2), 3)
    assert (cfg["start_date"], cfg["end_date"], cfg["out_of_sample_start"]) == ("2020-07-01", "2021-06-30", None)
    # the same cell under the wrong fold: the hash does not verify -> 422, never a guess
    with pytest.raises(ValidationError, match="outro config_hash"):
        svc.reconstruct_cell_config(s, _cell(s, {"fast_period": 7}, h2, fold=1), 3)
    with pytest.raises(ValidationError, match="janela de treino"):
        svc.reconstruct_cell_config(s, _cell(s, {"fast_period": 7}, h2, fold=9), 3)


def test_unverifiable_cells_are_refused_not_guessed():
    s = _study()
    good = _cell_hash(s.base_config, {"fast_period": 5})
    with pytest.raises(ValidationError, match="outro config_hash"):
        svc.reconstruct_cell_config(s, _cell(s, {"fast_period": 6}, good), 0)             # params do not match the hash
    with pytest.raises(ValidationError, match="inválida"):
        svc.reconstruct_cell_config(s, _cell(s, {"fast_period": 5}, "", valid=False), 0)  # invalid cell: no hash to verify
    with pytest.raises(ValidationError, match="inválida"):
        svc.reconstruct_cell_config(s, _cell(s, {"fast_period": 5}, ""), 0)                # no recorded hash
