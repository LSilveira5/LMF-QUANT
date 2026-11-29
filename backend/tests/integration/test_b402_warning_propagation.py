"""B4.0.2 / A2 - a warning born of a point-in-time condition survives every derived study.

Every code of ``attribute_pit.PIT_WARNING_CODES`` (attributes_not_pit, attribute_value_incompatible, asset_class_unknown,
attribute_value_nonfinite, price_bar_nonfinite) must stay identifiable - code, level, rows, context (study kind, cell, fold + phase, window) - through
sensitivity (serial and parallel workers), walk-forward (train, test, static), factor study, experiment wrappers (display,
provenance, reproduction), standalone Monte Carlo and the backtest export. Identical warnings of many cells are ONE entry with
their count and every place; a condition present in one window only is listed there only.

Two sources of conditions: the REAL ones (``attributes_not_pit`` and ``attribute_value_incompatible`` through the real runner on
an attribute ledger) and STUBS for the other two (and for window-selective cases): a patched ``BacktestRunner.run`` appends a
warning to the run's own list, which is exactly where the runner puts its warnings. Every value is SYNTHETIC."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import date

import pandas as pd
import pytest

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner, collapse_warnings
from lmf_quant.data import attribute_pit as ap
from lmf_quant.data.attribute_pit import PIT_WARNING_CODES
from lmf_quant.data.data_tier import DATA_WARNING_CODES, merge_warnings
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Experiment
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.research.factor_study import run_factor_study
from lmf_quant.research.sensitivity import run_sensitivity
from lmf_quant.research.study_warnings import cell_warnings, merge_study_warnings, pit_warnings, tagged
from lmf_quant.research.walk_forward import make_folds, run_walk_forward
from lmf_quant.services import experiments as svc
from lmf_quant.services.provenance import experiment_provenance
from lmf_quant.services.universes import import_attributes
from tests.integration.test_attributes_pit_runs import (  # noqa: F401  (fixtures and helpers)
    SYMS,
    TODAY,
    _study,
    cfg,
    csv,
    evidenced,
    execute,
    run_queued,
    runner,
    unknown,
)
from tests.integration.test_attributes_pit_runs import world as pit_world  # noqa: F401
from tests.integration.test_research_execution_integrity import (  # noqa: F401
    SMA_GRID,
    WF_GRID,
    _norm_json,
    committed_world,
)
from tests.integration.test_research_execution_integrity import world as syn_world  # noqa: F401

pytestmark = pytest.mark.integration
# NOTE: the parallel block (committed_world, module scoped) stays LAST: it commits a "csv" provider the transactional worlds above create
CODES = sorted(PIT_WARNING_CODES)
LEVELS = {ap.NOT_PIT_CODE: "warning", ap.INCOMPATIBLE_CODE: "warning", ap.ASSET_CLASS_UNKNOWN_CODE: "info",
          ap.NONFINITE_CODE: "warning"}                      # stubs: one level of each kind, to see it preserved


def stub_warning(code: str) -> dict:
    return {"level": LEVELS.get(code, "warning"), "code": code, "message": f"stub text of {code}",
            "rows": [{"symbol": "ZZZ3", "attribute": "x", "version": 1, "code": code}]}


@pytest.fixture
def inject(monkeypatch):
    """``inject(predicate(cfg) -> bool, codes, tweak=None)``: every run whose config satisfies the predicate gets the stub
    warnings of ``codes`` in its own warning list (``RunOutput.warnings``)."""
    rules: list = []
    real = BacktestRunner.run

    def run(self, config, *a, **kw):
        out = real(self, config, *a, **kw)
        for pred, codes, tweak in rules:
            if pred(config):
                out.warnings.extend(stub_warning(c) for c in codes)
                if tweak:
                    tweak(out)
        return out

    monkeypatch.setattr(BacktestRunner, "run", run)
    return lambda pred, codes, tweak=None: rules.append((pred, list(codes), tweak))


def of(warnings: list[dict], code: str) -> list[dict]:
    return [w for w in warnings if w["code"] == code]


def only(warnings: list[dict], code: str) -> dict:
    found = of(warnings, code)
    assert len(found) == 1, (code, found)
    return found[0]


def data(world) -> MarketDataService:
    return MarketDataService(world.s) if not hasattr(world, "root") else MarketDataService(world.s, ProviderRegistry([]), today=TODAY)


# --- the single list and the helper (no database) ------------------------------------------------------------------------------

def test_every_pit_code_is_in_the_one_list_a_cell_keeps():
    assert {ap.NOT_PIT_CODE, ap.INCOMPATIBLE_CODE, ap.ASSET_CLASS_UNKNOWN_CODE, ap.NONFINITE_CODE} <= PIT_WARNING_CODES
    assert PIT_WARNING_CODES <= DATA_WARNING_CODES
    ws = [stub_warning(c) for c in CODES] + [{"level": "info", "code": "execution_model", "message": "x"}]
    assert [w["code"] for w in cell_warnings(ws)] == CODES
    assert [w["code"] for w in pit_warnings(ws)] == CODES


def test_merge_keeps_level_rows_count_places_and_first_seen_order():
    a, b = stub_warning(ap.NOT_PIT_CODE), stub_warning(ap.INCOMPATIBLE_CODE)
    other_rows = {**a, "rows": [{"symbol": "YYY3"}]}
    other_level = {**a, "level": "info"}
    items = [*tagged([a, b], cell={"p": 1}), *tagged([b, a], cell={"p": 2}), *tagged([other_rows], cell={"p": 3}),
             *tagged([other_level], cell={"p": 4})]
    out = merge_study_warnings(items, "sensitivity", window={"start": "s", "end": "e"})
    assert [(w["code"], w["level"], w["rows"]) for w in out] == [
        (a["code"], "warning", a["rows"]), (b["code"], "warning", b["rows"]), (a["code"], "warning", other_rows["rows"]),
        (a["code"], "info", a["rows"])]
    assert out[0]["context"] == {"study": "sensitivity", "count": 2, "where": [{"cell": {"p": 1}}, {"cell": {"p": 2}}],
                                 "window": {"start": "s", "end": "e"}}
    assert [w["context"]["count"] for w in out] == [2, 2, 1, 1]
    assert "context" not in a                                              # the input is not mutated


def test_a_non_pit_warning_is_merged_as_before_without_context():
    w = {"level": "warning", "code": "calendar_library_bound", "message": "m"}
    out = merge_study_warnings([*tagged([w], cell={"p": 1}), *tagged([dict(w)], cell={"p": 2})], "sensitivity")
    assert out == [w] and "context" not in out[0]


def test_places_of_a_lower_study_are_extended_not_replaced():
    inner = merge_study_warnings(tagged([stub_warning(ap.NOT_PIT_CODE)], cell={"fast": 3}), "sensitivity")
    out = merge_study_warnings(tagged(inner, fold=2, phase="train"), "walk_forward")
    assert out[0]["context"] == {"study": "walk_forward", "count": 1, "where": [{"fold": 2, "phase": "train", "cell": {"fast": 3}}]}


@pytest.mark.parametrize("code", CODES)
def test_collapse_warnings_never_folds_a_pit_warning(code):
    """Four assets, the same text: collapse_warnings would fold them into '4 assets (...)' and drop their rows."""
    ws = [{"level": "warning", "code": code, "message": f"{s}: same text", "rows": [{"symbol": s}]} for s in SYMS]
    assert collapse_warnings(ws) == ws
    ws2 = ws[:2]
    assert collapse_warnings(ws2) == ws2                                   # below the group size they used to lose rows too


def test_merge_warnings_keeps_the_same_text_over_other_rows():
    a = stub_warning(ap.INCOMPATIBLE_CODE)
    b = {**a, "rows": [{"symbol": "YYY3"}]}
    assert merge_warnings([a], [b], [dict(a)]) == [a, b]


# --- stubs on a synthetic world: sensitivity and walk-forward, all four codes ----------------------------------------------------

def sma_cfg(w, **kw) -> BacktestConfig:
    return w.cfg(start=date(2021, 1, 4), end=date(2022, 12, 30), parameters={"fast_period": 5, "slow_period": 20}, **kw)


@pytest.mark.parametrize("code", CODES)
def test_sensitivity_serial_keeps_code_level_rows_and_lists_every_cell_in_grid_order(syn_world, inject, code):
    inject(lambda c: True, [code])
    res = run_sensitivity(syn_world.s, sma_cfg(syn_world), SMA_GRID, "sharpe", data=syn_world.svc())
    w = only(res.warnings, code)
    assert (w["level"], w["rows"]) == (LEVELS.get(code, "warning"), stub_warning(code)["rows"])
    valid = [c["params"] for c in res.cells if c["valid"]]
    assert len(valid) == 5 and [p["cell"] for p in w["context"]["where"]] == valid
    assert w["context"]["count"] == 5 and w["context"]["study"] == "sensitivity"
    assert w["context"]["window"] == {"start": "2021-01-04", "end": "2022-12-30"}


def test_a_condition_in_one_cell_shows_only_that_cell(syn_world, inject):
    inject(lambda c: c.parameters["fast_period"] == 8 and c.parameters["slow_period"] == 40, CODES)
    res = run_sensitivity(syn_world.s, sma_cfg(syn_world), SMA_GRID, "sharpe", data=syn_world.svc())
    for code in CODES:
        w = only(res.warnings, code)
        assert w["context"]["where"] == [{"cell": {"fast_period": 8, "slow_period": 40}}] and w["context"]["count"] == 1


def wf_folds(w) -> list:
    return make_folds(date(2021, 1, 4), date(2022, 12, 30), 12, 4, "rolling")


def wf(w, **kw):
    return run_walk_forward(w.s, w.cfg(start=date(2021, 1, 4), end=date(2022, 12, 30)), WF_GRID, "sharpe", 12, 4,
                            data=w.svc(), **kw)


@pytest.mark.parametrize("code", CODES)
def test_walk_forward_keeps_train_test_and_static_with_fold_phase_window(syn_world, inject, code):
    inject(lambda c: True, [code])
    res = wf(syn_world)
    w = only(res.warnings, code)
    folds = wf_folds(syn_world)
    assert len(folds) == 3 and (w["level"], w["rows"]) == (LEVELS.get(code, "warning"), stub_warning(code)["rows"])
    places = w["context"]["where"]
    assert w["context"]["study"] == "walk_forward" and w["context"]["count"] == len(places) == 3 * 4 + 3 + 3
    for k, f in enumerate(folds, 1):
        train = [p for p in places if p["fold"] == k and p["phase"] == "train"]
        assert [(p["start"], p["end"]) for p in train] == [(f.train_start.isoformat(), f.train_end.isoformat())] * 4
        assert [p["cell"] for p in train] == [{"fast_period": a, "slow_period": b} for a in (3, 8) for b in (15, 40)]
        test = [p for p in places if p["fold"] == k and p["phase"] == "test"]
        static = [p for p in places if p["fold"] == k and p["phase"] == "static"]
        assert [(p["start"], p["end"]) for p in test + static] == [(f.test_start.isoformat(), f.test_end.isoformat())] * 2
        assert test[0]["params"] == res.folds[k - 1]["chosen_params"]


def test_a_condition_in_one_window_shows_only_there_and_the_static_run_is_not_filtered_out(syn_world, inject):
    f2, f3 = wf_folds(syn_world)[1], wf_folds(syn_world)[2]
    inject(lambda c: (c.start_date, c.end_date) == (f2.test_start, f2.test_end), CODES)         # test AND static of fold 2
    inject(lambda c: (c.start_date, c.end_date) == (f3.train_start, f3.train_end) and c.parameters["fast_period"] == 3, [ap.NOT_PIT_CODE])
    res = wf(syn_world)
    for code in CODES:
        w = only(res.warnings, code)
        places = w["context"]["where"]
        in_f2 = [p for p in places if p["fold"] == 2]
        assert [(p["phase"], p["start"], p["end"]) for p in in_f2] == [("test", f2.test_start.isoformat(), f2.test_end.isoformat()),
                                                                       ("static", f2.test_start.isoformat(), f2.test_end.isoformat())]
        if code != ap.NOT_PIT_CODE:
            assert places == in_f2
    third = [p for p in only(res.warnings, ap.NOT_PIT_CODE)["context"]["where"] if p["fold"] == 3]
    assert [(p["phase"], p["cell"]["fast_period"]) for p in third] == [("train", 3), ("train", 3)]     # slow 15 and 40
    assert all(p["fold"] != 1 for w in res.warnings if w["code"] in PIT_WARNING_CODES for p in w["context"]["where"])


def test_a_skipped_fold_names_the_condition_that_came_with_it(syn_world, inject):
    f1 = wf_folds(syn_world)[0]

    def no_number(out):
        out.report["strategy"]["full"]["sharpe"] = None

    inject(lambda c: (c.start_date, c.end_date) == (f1.train_start, f1.train_end), [ap.INCOMPATIBLE_CODE], no_number)
    res = wf(syn_world)
    assert res.folds[0]["error"] and res.folds[0]["chosen_params"] is None
    skipped = only(res.warnings, "fold_skipped")
    assert skipped["context"]["fold"] == 1 and skipped["context"]["pit_codes"] == [ap.INCOMPATIBLE_CODE]
    assert {(p["fold"], p["phase"]) for p in only(res.warnings, ap.INCOMPATIBLE_CODE)["context"]["where"]} == {(1, "train")}


def test_without_a_pit_condition_nothing_is_added_to_the_warnings(syn_world):
    """rules_v0..v9 runs and any run without the condition: no context anywhere, same keys as before."""
    res = wf(syn_world)
    assert not any("context" in w or "rows" in w for w in res.warnings)
    assert {w["code"] for w in res.warnings} <= {"fold_restart", "selection_bias", "deflated_sharpe", "pbo", "low_wfe",
                                                  "negative_in_sample", "unstable_parameters", "few_folds", "isolated_peak",
                                                  "mostly_negative", "unstable_ranking", "late_entry_in_study"}
    sens = run_sensitivity(syn_world.s, sma_cfg(syn_world), {"fast_period": [3, 8], "slow_period": [30]}, "sharpe", data=syn_world.svc())
    assert not any("context" in w or "rows" in w for w in sens.warnings)


# --- real conditions through the real runner: attribute ledger ----------------------------------------------------------------
# AAA3 and BBB3 are 'energy' (rows without verifiable availability: attributes_not_pit under the override); ratings are known from
# 2016; BBB3 gets a TEXT rating from 2019-06-03, known 2019-06-20: attribute_value_incompatible from then on.

BOTH = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "sector", "op": "in", "value": ["energy"]},
                                                            {"criterion": "rating", "op": ">", "value": 3}]}
GRID = {"fast_period": [5, 10]}


def both_conditions(world) -> BacktestConfig:
    s = world.s
    import_attributes(s, csv(unknown("AAA3", "sector", "2015-01-05", "Energy"), unknown("BBB3", "sector", "2015-01-05", "Energy"),
                             *[evidenced(t, "rating", "2016-01-04", v, "2016-01-04")
                               for t, v in (("AAA3", "5"), ("BBB3", "7"), ("CCC3", "2"), ("DDD3", "4"))]), "registry")
    import_attributes(s, csv(evidenced("BBB3", "rating", "2019-06-03", "AA", "2019-06-20")), "registry")
    base = cfg(BOTH, attributes_pit_override=True).model_dump(mode="json")
    base.update(strategy="SMA_CROSSOVER", parameters={"fast_period": 10, "slow_period": 60})
    return BacktestConfig.model_validate(base)


def test_real_conditions_through_sensitivity_serial(pit_world):
    base = both_conditions(pit_world)
    res = run_sensitivity(pit_world.s, base, GRID, "sharpe", data=data(pit_world))
    for code in (ap.NOT_PIT_CODE, ap.INCOMPATIBLE_CODE):
        w = only(res.warnings, code)
        assert w["level"] == "warning" and w["context"]["count"] == 2
        assert [p["cell"] for p in w["context"]["where"]] == [{"fast_period": 5}, {"fast_period": 10}]
    rows = only(res.warnings, ap.INCOMPATIBLE_CODE)["rows"]
    assert [(r["symbol"], r["attribute"], r["value"]) for r in rows] == [("BBB3", "rating", "AA")]


def test_real_incompatible_condition_of_one_window_shows_only_in_the_windows_that_read_it(pit_world):
    base = both_conditions(pit_world)
    res = wf_real(pit_world, base)
    entries = of(res.warnings, ap.INCOMPATIBLE_CODE)       # the text names the first decision it cost: one entry per distinct text
    places = [p for w in entries for p in w["context"]["where"]]
    assert all(w["context"]["count"] == len(w["context"]["where"]) for w in entries)
    seen = {(p["fold"], p["phase"]) for p in places}
    folds = make_folds(base.start_date, base.end_date, 24, 12, "rolling")
    known = date(2019, 6, 20)
    expected = set()
    for k, f in enumerate(folds, 1):
        if f.train_end > known:
            expected.add((k, "train"))
        if f.test_end > known:
            expected |= {(k, "test"), (k, "static")}
    assert seen == expected and (1, "train") not in seen and (1, "test") not in seen
    assert all(p["end"] > "2019-06-20" for p in places)
    nopit = only(res.warnings, ap.NOT_PIT_CODE)["context"]["where"]                       # present in every window
    assert {(p["fold"], p["phase"]) for p in nopit} == {(k, ph) for k in range(1, len(folds) + 1) for ph in ("train", "test", "static")}


def wf_real(world, base, **kw):
    return run_walk_forward(world.s, base, GRID, "sharpe", 24, 12, data=data(world), **kw)


def test_real_conditions_through_the_factor_study_and_the_experiment_display(pit_world):
    s = pit_world.s
    rows = [unknown(t, "signal", "2016-01-04", str(k + 1)) for k, t in enumerate(SYMS)]
    rows += [evidenced(t, "sector", "2016-01-04", v, "2016-01-04") for t, v in zip(SYMS, ("A", "A", "B", "9"), strict=True)]
    import_attributes(s, csv(*rows), "registry")
    score = {"factors": [{"name": "attribute:signal", "orientation": 1}], "neutralize_groups": "sector", "min_assets": 3}
    base = cfg(None, attributes_pit_override=True)
    res = run_factor_study(runner(s), base, _study(score))
    by = {w["code"]: w for w in res["warnings"]}
    assert by[ap.NOT_PIT_CODE]["level"] == "warning" and by[ap.INCOMPATIBLE_CODE]["rows"][0]["symbol"] == "DDD3"
    assert not any("context" in w for w in res["warnings"])             # the compared record is the run's own, untouched
    sp = ResearchSpec.model_validate({"config": base.model_dump(mode="json"), "study": {"type": "factor", "quantiles": 2, "score": score}})
    orig = execute(s, svc.create(s, sp, "factor"))
    assert orig.status == "succeeded", orig.error
    assert not any("context" in w for w in orig.results["factor"]["warnings"])
    for code in (ap.NOT_PIT_CODE, ap.INCOMPATIBLE_CODE):
        w = only(orig.results["display"][code], code)
        assert w["level"] == "warning" and w["context"] == {"study": "factor", "count": 1, "where": [
            {"start": "2016-01-04", "end": "2021-12-30"}]}
    assert only(orig.results["display"][ap.INCOMPATIBLE_CODE], ap.INCOMPATIBLE_CODE)["rows"][0]["symbol"] == "DDD3"
    rep = run_queued(s, s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id))
    assert rep.status == "succeeded" and rep.reproduction["exact"], rep.reproduction["result_differences"][:3]
    prov = experiment_provenance(s, orig)
    shown = {w["code"]: w for w in prov["warnings"]}
    assert shown[ap.INCOMPATIBLE_CODE]["context"]["study"] == "factor" and shown[ap.INCOMPATIBLE_CODE]["rows"][0]["symbol"] == "DDD3"
    assert shown[ap.NOT_PIT_CODE]["level"] == "warning" and prov["restrictions"]["attributes_not_pit"] is True


@pytest.mark.parametrize("code", CODES)
def test_factor_study_keeps_a_warning_that_looks_like_a_per_asset_line(pit_world, monkeypatch, code):
    """The factor study's own list goes through collapse_warnings: four 'SYM: text' lines of a PIT code stay four lines."""
    s = pit_world.s
    import_attributes(s, csv(*[evidenced(t, "signal", "2016-01-04", str(k + 1), "2016-01-04") for k, t in enumerate(SYMS)]), "registry")
    real = BacktestRunner.universe_inputs

    def ui(self, *a, **kw):
        warnings = a[8] if len(a) > 8 else kw["warnings"]
        warnings.extend({"level": LEVELS.get(code, "warning"), "code": code, "message": f"{t}: per asset text", "rows": [{"symbol": t}]} for t in SYMS)
        return real(self, *a, **kw)

    monkeypatch.setattr(BacktestRunner, "universe_inputs", ui)
    res = run_factor_study(runner(s), cfg(None), _study({"factors": [{"name": "attribute:signal", "orientation": 1}], "min_assets": 3}))
    found = of(res["warnings"], code)
    assert [w["rows"] for w in found] == [[{"symbol": t}] for t in SYMS] and {w["level"] for w in found} == {LEVELS.get(code, "warning")}


def spec_of(base: BacktestConfig, study: dict) -> ResearchSpec:
    return ResearchSpec.model_validate({"config": base.model_dump(mode="json"), "study": study})


@pytest.mark.parametrize("study", [
    {"type": "backtest"},
    {"type": "monte_carlo", "n_sims": 20, "seed": 3},
    {"type": "sensitivity", "grid": GRID, "metric": "sharpe"},
    {"type": "walk_forward", "grid": GRID, "train_months": 24, "test_months": 12},
], ids=lambda x: x["type"])
def test_real_conditions_in_every_experiment_study_display_provenance_and_reproduction(pit_world, study):
    s = pit_world.s
    base = both_conditions(pit_world)
    orig = execute(s, svc.create(s, spec_of(base, study), "x"))
    assert orig.status == "succeeded", orig.error
    shown = orig.results["display"]
    kind = study["type"]
    prov = experiment_provenance(s, orig)["warnings"]
    for code in (ap.NOT_PIT_CODE, ap.INCOMPATIBLE_CODE):
        entries = of(shown[code], code)         # a study lists one entry per distinct text (a window-specific text is its own)
        assert entries and all(w["level"] == "warning" and w["context"]["study"] == kind for w in entries)
        if kind in ("sensitivity", "walk_forward"):
            assert all(w["context"]["count"] == len(w["context"]["where"]) for w in entries)
            assert sum(w["context"]["count"] for w in entries) >= 2
        else:
            assert [w["context"]["where"] for w in entries] == [[{"start": "2016-01-04", "end": "2021-12-30"}]]
        assert of(prov, code) == [{**w, "category": next(p["category"] for p in of(prov, code))} for w in entries]
    assert of(shown[ap.INCOMPATIBLE_CODE], ap.INCOMPATIBLE_CODE)[0]["rows"][0]["symbol"] == "BBB3"
    rep = run_queued(s, s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id))
    assert rep.status == "succeeded" and rep.reproduction["exact"], rep.reproduction["result_differences"][:3]
    assert rep.results["display"][ap.INCOMPATIBLE_CODE] == shown[ap.INCOMPATIBLE_CODE]


@pytest.mark.parametrize("kind", ["sensitivity", "walk_forward", "backtest", "monte_carlo"])
def test_stubbed_codes_reach_the_display_and_provenance_of_every_experiment_study(syn_world, inject, tmp_path, monkeypatch, kind):
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    inject(lambda c: True, CODES)
    study = {"backtest": {"type": "backtest"}, "monte_carlo": {"type": "monte_carlo", "n_sims": 20, "seed": 3},
             "sensitivity": {"type": "sensitivity", "grid": {"fast_period": [3, 8], "slow_period": [30]}, "metric": "sharpe"},
             "walk_forward": {"type": "walk_forward", "grid": {"fast_period": [3, 8], "slow_period": [15]}, "train_months": 12,
                              "test_months": 4}}[kind]
    s = syn_world.s
    orig = execute(s, svc.create(s, spec_of(sma_cfg(syn_world), study), "stub"))
    assert orig.status == "succeeded", orig.error
    prov = {w["code"]: w for w in experiment_provenance(s, orig)["warnings"]}
    for code in CODES:
        w = only(orig.results["display"][code], code)
        assert (w["level"], w["rows"], w["context"]["study"]) == (LEVELS.get(code, "warning"), stub_warning(code)["rows"], kind)
        assert prov[code]["level"] == LEVELS.get(code, "warning") and prov[code]["rows"] == stub_warning(code)["rows"]
        assert prov[code]["context"] == w["context"] and prov[code]["category"] in ("restriction", "quality")
    rep = run_queued(s, s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id))
    assert rep.status == "succeeded" and rep.reproduction["exact"], rep.reproduction["result_differences"][:3]
    assert rep.results["display"] == orig.results["display"] or kind == "monte_carlo"      # the fan is drawn again, same seed


# --- standalone Monte Carlo and the export ------------------------------------------------------------------------------------------

def _client(world):
    from contextlib import asynccontextmanager

    from fastapi.testclient import TestClient

    from lmf_quant.api import main as api_main
    from lmf_quant.database.session import get_session

    @asynccontextmanager
    async def no_lifespan(app):
        yield

    app = api_main.create_app()
    app.router.lifespan_context = no_lifespan

    def session():
        yield world.s

    app.dependency_overrides[get_session] = session
    return TestClient(app)


def test_standalone_monte_carlo_and_the_backtest_export_keep_the_rows_and_the_level(pit_world):
    base = both_conditions(pit_world).model_copy(update={"strategy": "BUY_AND_HOLD", "parameters": {}})
    out = runner(pit_world.s).run(base, persist=True)
    pit_world.s.flush()
    with _client(pit_world) as c:
        r = c.post("/research/monte-carlo", json={"backtest_id": str(out.backtest.id), "method": "bootstrap", "n_sims": 20, "seed": 5})
        assert r.status_code == 201, r.text
        mc = {w["code"]: w for w in r.json()["result"]["warnings"] if w["code"] in PIT_WARNING_CODES}
        assert mc[ap.INCOMPATIBLE_CODE]["rows"][0]["symbol"] == "BBB3" and mc[ap.NOT_PIT_CODE]["level"] == "warning"
        assert mc[ap.INCOMPATIBLE_CODE]["context"] == {"study": "monte_carlo", "count": 1, "where": [{"backtest_id": str(out.backtest.id)}]}
        bid = out.backtest.id
        js = json.loads(c.get(f"/backtests/{bid}/export?format=json").content)
        assert next(w for w in js["warnings"] if w["code"] == ap.INCOMPATIBLE_CODE)["rows"][0]["symbol"] == "BBB3"
        z = zipfile.ZipFile(io.BytesIO(c.get(f"/backtests/{bid}/export?format=csv").content))
        table = pd.read_csv(io.BytesIO(z.read("warnings.csv")))
        row = table[table["code"] == ap.INCOMPATIBLE_CODE].iloc[0]
        assert row["level"] == "warning" and json.loads(row["rows"])[0]["symbol"] == "BBB3"
        xl = c.get(f"/backtests/{bid}/export?format=xlsx")
        assert xl.status_code == 200, xl.text
        sheet = pd.read_excel(io.BytesIO(xl.content), sheet_name="warnings")
        assert json.loads(sheet[sheet["code"] == ap.INCOMPATIBLE_CODE].iloc[0]["rows"])[0]["attribute"] == "rating"


def test_a_backtest_without_rows_exports_its_warnings_table_exactly_as_before(syn_world):
    from lmf_quant.api.routers.backtests import _warnings_table

    ws = [{"level": "info", "code": "a", "message": "m"}, {"level": "warning", "code": "b", "message": "n"}]
    pd.testing.assert_frame_equal(_warnings_table(ws), pd.DataFrame(ws))




# --- the other real codes (asset_class_unknown, attribute_value_nonfinite) through the real runner ----------------------------------

def _scenario_asset_class(world) -> tuple[dict, str]:
    import_attributes(world.s, csv(evidenced("AAA3", "asset_class", "2016-01-04", "equity", "2016-01-04")), "registry")
    return {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "asset_class", "op": "in", "value": ["equity"]}]}, \
        ap.ASSET_CLASS_UNKNOWN_CODE


def _scenario_nonfinite(world) -> tuple[dict, str]:
    from datetime import UTC, datetime

    from lmf_quant.database.models import AssetAttributeVersion

    import_attributes(world.s, csv(evidenced("AAA3", "rating", "2016-01-04", "5", "2016-01-04")), "registry")
    world.s.add(AssetAttributeVersion(
        asset_id=world.assets["BBB3"].id, attribute="rating", valid_from=date(2019, 6, 3), version=1, value_num=float("inf"),
        available_at=datetime(2019, 6, 20, tzinfo=UTC), availability_status="evidenced", availability_evidence="doc (synthetic)",
        source="old feed (synthetic)", source_kind="legacy_import", imported_at=datetime(2016, 1, 4, tzinfo=UTC)))
    world.s.flush()
    return {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "rating", "op": ">", "value": 3}]}, ap.NONFINITE_CODE


@pytest.mark.parametrize("scenario", [_scenario_asset_class, _scenario_nonfinite], ids=["asset_class_unknown", "nonfinite"])
def test_real_asset_class_and_nonfinite_conditions_through_sensitivity_walk_forward_and_experiment(pit_world, scenario):
    universe, code = scenario(pit_world)
    base = cfg(universe).model_dump(mode="json")
    base.update(strategy="SMA_CROSSOVER", parameters={"fast_period": 10, "slow_period": 60})
    base = BacktestConfig.model_validate(base)
    sens = run_sensitivity(pit_world.s, base, GRID, "sharpe", data=data(pit_world))
    entries = of(sens.warnings, code)
    assert entries and all(w["level"] == "warning" and w["rows"] and w["context"]["study"] == "sensitivity" for w in entries)
    assert sum(w["context"]["count"] for w in entries) == 2
    res = wf_real(pit_world, base)
    places = [p for w in of(res.warnings, code) for p in w["context"]["where"]]
    assert {p["phase"] for p in places} == {"train", "test", "static"} or code == ap.NONFINITE_CODE and places
    assert all(w["context"]["study"] == "walk_forward" and w["rows"] for w in of(res.warnings, code))
    orig = execute(pit_world.s, svc.create(pit_world.s, spec_of(base, {"type": "sensitivity", "grid": GRID, "metric": "sharpe"}), "x"))
    assert orig.status == "succeeded", orig.error
    assert of(orig.results["display"][code], code)
    assert of(experiment_provenance(pit_world.s, orig)["warnings"], code)


# --- parallel workers (real processes, committed data) ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def committed_attrs(committed_world, shared_seed, request):
    """Committed attribute ledger of the parallel world (removed with it by ``committed_world``'s teardown): a row without
    verifiable availability (attributes_not_pit under the override) and a numeric rating that turns TEXT late in the window
    (attribute_value_incompatible from 2022-06-20)."""
    f, w = committed_world
    with f() as s:
        import_attributes(s, csv(unknown("RPAR3", "sector", "2020-06-01", "Energy"),
                                 evidenced("RPAR3", "rating", "2020-06-01", "5", "2020-06-01")), "registry")
        import_attributes(s, csv(evidenced("RPAR3", "rating", "2022-06-01", "AA", "2022-06-20")), "registry")
        s.commit()
    release = shared_seed("b402: RPAR3 attribute ledger (on top of committed_world)", request)
    yield f, w
    release()


PAR_UNI = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "sector", "op": "in", "value": ["energy"]},
                                                              {"criterion": "rating", "op": ">", "value": 3}]}


def par_cfg(w) -> BacktestConfig:
    base = w.cfg(start=date(2021, 1, 4), end=date(2022, 12, 30)).model_dump()
    return BacktestConfig.model_validate({**base, "universe": PAR_UNI, "attributes_pit_override": True,
                                          "portfolio": {"method": "equal_weight", "rebalance": "M"}})


@pytest.mark.parametrize("workers", [2, 3])
def test_parallel_workers_give_the_same_pit_warnings_in_the_same_order_as_serial(committed_attrs, workers):
    f, w = committed_attrs
    cfg_ = par_cfg(w)
    grid = {"fast_period": [3, 5, 8], "slow_period": [20, 30]}
    with f() as s:
        serial = run_sensitivity(s, cfg_, grid, "sharpe", data=MarketDataService(s), workers=1)
        s.rollback()
        par = run_sensitivity(s, cfg_, grid, "sharpe", data=MarketDataService(s), workers=workers, commit=s.commit)
    for code in (ap.NOT_PIT_CODE, ap.INCOMPATIBLE_CODE):
        sw, pw = only(serial.warnings, code), only(par.warnings, code)
        assert _norm_json(sw) == _norm_json(pw), code
        valid = [c["params"] for c in par.cells if c["valid"]]
        assert [p["cell"] for p in pw["context"]["where"]] == valid and pw["context"]["count"] == len(valid) == 6
    assert _norm_json(serial.warnings) == _norm_json(par.warnings)
    assert only(par.warnings, ap.INCOMPATIBLE_CODE)["rows"][0]["symbol"] == "RPAR3"


def test_parallel_walk_forward_keeps_train_test_and_static(committed_attrs):
    f, w = committed_attrs
    cfg_ = par_cfg(w)
    with f() as s:
        serial = run_walk_forward(s, cfg_, WF_GRID, "sharpe", 12, 4, data=MarketDataService(s), workers=1)
        s.rollback()
        par = run_walk_forward(s, cfg_, WF_GRID, "sharpe", 12, 4, data=MarketDataService(s), workers=2, commit=s.commit)
    assert _norm_json(serial.warnings) == _norm_json(par.warnings)
    places = only(par.warnings, ap.NOT_PIT_CODE)["context"]["where"]
    assert {p["phase"] for p in places} == {"train", "test", "static"} and len(places) == 3 * 4 + 3 + 3
    late = [p for w in of(par.warnings, ap.INCOMPATIBLE_CODE) for p in w["context"]["where"]]    # one entry per distinct text
    assert late and all(p["end"] > "2022-06-20" for p in late) and 1 not in {p["fold"] for p in late}




