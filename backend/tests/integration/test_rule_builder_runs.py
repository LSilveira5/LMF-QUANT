"""B4.1.3a: RULE_BUILDER through the real paths, on an isolated test database (committed CSV-provider world: stored bars,
no download, SYNTHETIC prices).

* POST /backtests end to end: canonical config, ``definition_hash`` recorded outside every hash, the registry row created
  by the first run (version lock), the tree's warnings stated; rerun (same config_hash and dataset_hash); snapshot replay
  identical; the backtest job path;
* sensitivity and walk-forward over ``"$name"`` free parameters; serial = parallel children (workers=2); a cell rerun as a
  standalone backtest equals the cell; prior_trials shared by every tree of the same assets / frequency (H10);
* strategy_comparison with a RULE_BUILDER candidate (cells = standalone backtests; two spellings of one tree = duplicate);
* experiments: a RULE_BUILDER experiment and its snapshot reproduction (exact);
* paper trading on the same prepare (reconciles);
* every refusal is a 422 with the structured, path-addressed issues BEFORE any data is read or any job / experiment row
  exists; POST /strategies/rules/validate.
"""

from __future__ import annotations

import copy
from contextlib import asynccontextmanager
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import main as api_main
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import (
    Asset,
    Backtest,
    DataProvider,
    Experiment,
    Job,
    ResearchRun,
    StrategyRecord,
)
from lmf_quant.database.session import get_session
from lmf_quant.jobs.worker import run_pending
from lmf_quant.research.rule_grid import cell_parameters
from lmf_quant.research.sensitivity import prior_trials, run_sensitivity
from lmf_quant.research.store import save_study
from lmf_quant.research.walk_forward import run_walk_forward
from lmf_quant.strategies.identity import implementation_identity
from lmf_quant.strategies.rule_builder import RuleBuilder
from lmf_quant.strategies.rules.canonical import canonical_json, definition_hash
from tests import rules_trees as rt

pytestmark = pytest.mark.integration
A, B = "RBTA", "RBTB"
SYMS = (A, B)
RAW, RAW_SPLIT = "RBTR", pd.Timestamp("2021-09-01", tz="UTC")

TREE = rt.tree(rt.cmp(rt.ind("SMA", period="$fast"), "crosses_above", rt.ind("SMA", period=40)),
               rt.any_of(rt.cmp(rt.ind("SMA", period="$fast"), "crosses_below", rt.ind("SMA", period=40)),
                         rt.cmp(rt.price("close"), "<", rt.const(20, "price"))),
               parameters={"fast": rt.int_param(10, 3, 30)}, sizing=rt.equal_weight(max_positions=2))
VOL_TREE = rt.tree(rt.cmp(rt.ind("RSI", period=10), "<", rt.const("$level")), rt.cmp(rt.ind("RSI", period=10), ">", rt.const(60)),
                   parameters={"level": rt.float_param(40.0, 30.0, 50.0)},
                   sizing=rt.volatility_scaled(0.2, rt.ind("VOLATILITY", period=20, returns="simple", ddof=1,
                                                           periods_per_year=None), 0.7), rebalance="W")
COMMON = {"assets": [A, B], "start_date": "2020-01-02", "end_date": "2022-12-29", "initial_capital": 100_000.0,
          "commission": 0.0005, "slippage": 0.0005, "risk_free": 0.0, "fractional_shares": True}


def body(tree=TREE, **kw) -> dict:
    return {**COMMON, "strategy": "RULE_BUILDER", "parameters": tree, **kw}


def cfg(tree=TREE, **kw) -> BacktestConfig:
    return BacktestConfig(**body(tree, **kw))


def spelled(tree):
    """Same tree, another spelling (keys reversed at every level, integral reals of real slots as floats)."""
    def rev(v):
        if isinstance(v, dict):
            out = {k: rev(v[k]) for k in reversed(list(v))}
            if out.get("kind") == "constant" and type(out["value"]) is int:       # a real slot: 20 -> 20.0
                out["value"] = float(out["value"])
            return out
        if isinstance(v, list):
            return [rev(x) for x in v]
        return v
    return rev(copy.deepcopy(tree))


@pytest.fixture(scope="module")
def factory(db_engine, shared_seed, request):
    f = sessionmaker(bind=db_engine, expire_on_commit=False)
    with f() as s:
        prov = repo.get_provider(s, "csv")
        if prov is None:
            prov = DataProvider(code="csv", name="CSV import")
            s.add(prov)
            s.flush()
        days = pd.bdate_range("2019-01-01", "2024-12-31", tz="UTC")
        for k, sym in enumerate(SYMS):
            a = Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id,
                      provider_symbol=sym)
            s.add(a)
            s.flush()
            rng = np.random.default_rng(411 + k)
            c = 40 * np.exp(np.cumsum(rng.normal(0.0002, 0.018, len(days))) + 0.25 * np.sin(np.arange(len(days)) / 45))
            bars = pd.DataFrame({"open": c * (1 + rng.normal(0, 0.003, len(days))), "high": c * 1.012,
                                 "low": c * 0.988, "close": c, "adj_close": c, "volume": 1e5 + 1e4 * k,
                                 "dividends": 0.0, "split_ratio": 1.0}, index=days)
            repo.upsert_bars(s, a.id, "1d", prov.id, bars)
        # B4.1.4 audit M3: a listing with RAW source prices (not split-adjusted) and a 2:1 split on 2021-09-01
        c = 100.0 * (1 + 0.0005 * np.random.default_rng(7).standard_normal(len(days)))
        k = days.get_loc(RAW_SPLIT)
        c[k:] = c[k:] / 2.0
        split = np.ones(len(days))
        split[k] = 2.0
        a = Asset(symbol=RAW, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id,
                  provider_symbol=RAW, metadata_={"price_basis": "raw_unadjusted"})
        s.add(a)
        s.flush()
        repo.upsert_bars(s, a.id, "1d", prov.id, pd.DataFrame({
            "open": c, "high": c * 1.004, "low": c * 0.996, "close": c, "adj_close": c, "volume": 1e5,
            "dividends": 0.0, "split_ratio": split}, index=days))
        s.commit()
    release = shared_seed("test_rule_builder_runs: RBT csv world", request)
    yield f
    release()


@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture
def client(factory):
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c


def count(factory, model) -> int:
    with factory() as s:
        return s.scalar(select(func.count()).select_from(model))


# --- backtest end to end -----------------------------------------------------------------------------------------------


def test_backtest_end_to_end_canonical_config_definition_hash_and_registry_row(client, factory):
    r = client.post("/backtests", json=body(spelled(TREE)))
    assert r.status_code == 201, r.text
    bt = r.json()
    assert bt["config"]["parameters"] == canonical_json(TREE)                   # stored canonical
    assert bt["config_hash"] == cfg(TREE).config_hash() == cfg(spelled(TREE)).config_hash()
    strat = bt["data_snapshot"]["strategy"]
    assert strat["code"] == "RULE_BUILDER" and strat["version"] == "1.1.0"
    assert strat["definition_hash"] == definition_hash(TREE)                    # information, outside every hash
    assert strat["implementation_hash"] == implementation_identity(RuleBuilder)["implementation_hash"]
    assert strat["warmup_bars"] == RuleBuilder(TREE).warmup_bars() == 40       # SMA(40): 39, + 1 for the cross
    codes = {w["code"] for w in bt["warnings"]}
    assert "rule_tree_scale_dependent_constant" in codes                        # close < 20 (price constant)
    assert not any(c.startswith("rule_tree_additive") for c in codes)           # no continuous future in the run
    with factory() as s:                                                        # version lock: registered by the run
        rec = s.scalar(select(StrategyRecord).where(StrategyRecord.code == "RULE_BUILDER"))
        assert rec.version == "1.1.0" and rec.source_hash == strat["implementation_hash"]
        n_trades = s.get(Backtest, bt["id"]).data_snapshot["trading_bars"]
    assert n_trades > 500
    perf = client.get(f"/backtests/{bt['id']}/trades").json()
    assert len(perf) > 5                                                        # it trades
    rerun = client.post(f"/backtests/{bt['id']}/rerun").json()
    assert rerun["config_identical"] and rerun["dataset_identical"] and rerun["metrics_identical"], rerun
    assert rerun["strategy_implementation"]["identical"] is True
    # a second new run passes the gate (same implementation registered)
    assert client.post("/backtests", json=body(VOL_TREE)).status_code == 201


def test_weights_respect_the_tree_and_the_engine_executes_them_t_plus_1(factory):
    with factory() as s:
        runner = BacktestRunner(s)
        p = runner.prepare(cfg(VOL_TREE), False, [])
        w = p.targets.to_numpy()
        assert np.isfinite(w).all() and (w >= 0).all() and (w.sum(axis=1) <= 1 + 1e-12).all()
        # the signals ARE the weights; the late-entry rule only zeroes a listing before it is investable (warm-up)
        t, sig = p.targets.to_numpy(), p.signals.to_numpy()
        assert ((t == sig) | (t == 0)).all()
        run = p.full_index >= pd.Timestamp("2020-02-03", tz="UTC")
        np.testing.assert_array_equal(t[run], sig[run])
        pd.testing.assert_frame_equal(p.signals, RuleBuilder(VOL_TREE).generate_signals(p.md), check_exact=True)
        s.rollback()


def test_snapshot_replay_is_identical(factory, tmp_path):
    from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData, write_snapshot

    with factory() as s:
        rec = RecordingMarketData(s)
        orig = BacktestRunner(s, rec).run(cfg(VOL_TREE), persist=False)
        sid, _, _ = write_snapshot(rec.recording, tmp_path)
        rep = BacktestRunner(s, SnapshotMarketData(SnapshotData(tmp_path, sid))).run(cfg(VOL_TREE), persist=False)
        pd.testing.assert_frame_equal(orig.engine.timeseries, rep.engine.timeseries, check_exact=True)
        assert orig.backtest.dataset_hash == rep.backtest.dataset_hash
        assert orig.backtest.config_hash == rep.backtest.config_hash == cfg(VOL_TREE).config_hash()
        assert orig.backtest.data_snapshot["strategy"]["definition_hash"] == definition_hash(VOL_TREE)
        assert len(orig.engine.trades) > 5
        s.rollback()


def test_backtest_job_path_equals_the_synchronous_run(client, factory):
    r = client.post("/jobs", json={"kind": "backtest", "params": body()})
    assert r.status_code == 202, r.text
    assert run_pending(factory, "w", max_jobs=1) == 1
    job = client.get(f"/jobs/{r.json()['id']}").json()
    assert job["status"] == "succeeded", job
    via_job = client.get(f"/backtests/{job['result']['backtest_id']}").json()
    sync = client.post("/backtests", json=body()).json()
    assert via_job["config_hash"] == sync["config_hash"] and via_job["dataset_hash"] == sync["dataset_hash"]
    assert via_job["metrics"] == sync["metrics"]


# --- studies over free parameters --------------------------------------------------------------------------------------

GRID = {"$fast": [5, 10, 20]}


def test_sensitivity_over_a_free_parameter_serial_equals_parallel_and_cells_are_standalone(factory):
    with factory() as s:
        serial = run_sensitivity(s, cfg(), GRID, workers=1, prior=0)
        par = run_sensitivity(s, cfg(), GRID, workers=2, commit=s.commit, prior=0)
        assert [c["params"] for c in serial.cells] == [{"$fast": v} for v in GRID["$fast"]]
        assert all(c["valid"] for c in serial.cells), serial.cells
        for a, b in zip(serial.cells, par.cells, strict=True):
            assert a == b                                              # every key: metrics, hashes, params
        assert len({c["config_hash"] for c in serial.cells}) == 3
        for c in serial.cells:
            alone_cfg = BacktestConfig.model_validate(cfg().model_copy(update={
                "parameters": cell_parameters("RULE_BUILDER", cfg().parameters, c["params"]), "name": None}).model_dump())
            assert alone_cfg.parameters["parameters"]["fast"]["default"] == c["params"]["$fast"]
            alone = BacktestRunner(s).run(alone_cfg, persist=False)
            assert alone.backtest.config_hash == c["config_hash"] and alone.backtest.dataset_hash == c["dataset_hash"]
            assert {k: alone.report["strategy"]["full"].get(k) for k in c["metrics"]} == c["metrics"]
        s.rollback()


def test_walk_forward_over_a_free_parameter_chooses_cells_and_tests_them_standalone(factory):
    with factory() as s:
        res = run_walk_forward(s, cfg(start_date="2019-06-03", end_date="2023-12-29"), {"$fast": [5, 20]}, "sharpe",
                               12, 6, prior=0)
        chosen = [f for f in res.folds if f["chosen_params"]]
        assert len(chosen) >= 3 and all(set(f["chosen_params"]) == {"$fast"} for f in chosen)
        f = chosen[0]
        test_cfg = BacktestConfig.model_validate({**cfg().model_dump(), "name": None, "start_date": f["test_start"],
                                                  "end_date": f["test_end"], "out_of_sample_start": None,
                                                  "parameters": cell_parameters("RULE_BUILDER", cfg().parameters,
                                                                                f["chosen_params"])})
        alone = BacktestRunner(s).run(test_cfg, persist=False)
        from lmf_quant.research.sensitivity import _pick

        assert _pick(alone.report["strategy"]["full"]) == f["out_of_sample"]
        s.rollback()


def test_prior_trials_count_every_tree_of_the_same_assets_and_frequency(factory):
    with factory() as s:
        assert prior_trials(s, cfg(VOL_TREE)) == 0
        res = run_sensitivity(s, cfg(), GRID, workers=1, prior=0)
        save_study(s, "sensitivity", "rb", res.base_config, {"grid": res.values, "metric": res.metric}, res.to_dict(),
                   None, res.duration_ms, [(None, c) for c in res.cells])
        s.flush()
        assert prior_trials(s, cfg(VOL_TREE)) == 3                       # another tree, same key: shared counter
        assert prior_trials(s, cfg(VOL_TREE, assets=[A])) == 0           # other assets: another key
        s.rollback()


# --- comparison study, experiments, paper ------------------------------------------------------------------------------


def test_strategy_comparison_with_a_rule_builder_candidate(client, factory):
    cands = [{"strategy": "RULE_BUILDER", "parameters": TREE, "label": "árvore"},
             {"strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 40}}]
    dup = client.post("/jobs", json={"kind": "strategy_comparison", "params": {
        "config": COMMON, "strategies": [cands[0], {"strategy": "RULE_BUILDER", "parameters": spelled(TREE)}]}})
    assert dup.status_code == 422 and "strategies[1] repeats strategies[0]" in dup.text      # one canonical tree
    r = client.post("/jobs", json={"kind": "strategy_comparison", "params": {"config": COMMON, "strategies": cands}})
    assert r.status_code == 202, r.text
    assert run_pending(factory, "w", max_jobs=1) == 1
    job = client.get(f"/jobs/{r.json()['id']}").json()
    assert job["status"] == "succeeded", job
    cell = client.get(f"/backtests/{job['result']['backtest_ids'][0]}").json()
    alone = client.post("/backtests", json={**body(), "name": "árvore"}).json()
    assert cell["config_hash"] == alone["config_hash"] and cell["dataset_hash"] == alone["dataset_hash"]
    assert cell["metrics"] == alone["metrics"]
    assert cell["data_snapshot"]["strategy"]["definition_hash"] == definition_hash(TREE)


def test_experiment_with_rule_builder_and_its_exact_snapshot_reproduction(client, factory, tmp_path, monkeypatch):
    from lmf_quant.services import experiments as svc

    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    r = client.post("/experiments", json={"name": "rb", "spec": {"config": body(spelled(VOL_TREE))}})
    assert r.status_code == 201, r.text
    exp = r.json()
    assert exp["spec"]["config"]["parameters"] == canonical_json(VOL_TREE)
    assert run_pending(factory, "w", max_jobs=1) == 1
    done = client.get(f"/experiments/{exp['id']}").json()
    assert done["status"] == "succeeded", done
    assert done["resolved"]["strategy_implementation"]["code"] == "RULE_BUILDER"
    rep = client.post(f"/experiments/{exp['id']}/reproduce", json={"mode": "snapshot"}).json()
    assert run_pending(factory, "w", max_jobs=1) == 1
    again = client.get(f"/experiments/{rep['id']}").json()
    assert again["status"] == "succeeded" and again["reproduction"]["exact"] is True, again["reproduction"]
    assert again["spec_hash"] == exp["spec_hash"]
    # the same experiment written with another spelling of the tree is the same question (same spec_hash)
    other = client.post("/experiments", json={"name": "rb2", "run": False, "spec": {"config": body(VOL_TREE)}}).json()
    assert other["spec_hash"] == exp["spec_hash"]


def test_paper_trading_runs_the_same_targets_and_reconciles(factory):
    from lmf_quant.data.service import MarketDataService
    from lmf_quant.services import paper

    with factory() as s:
        acct = paper.create_account(s, "rule builder", cfg(VOL_TREE, end_date="2021-06-30",
                                                           price_adjustment="cash_income"))
        d = MarketDataService(s, today=date(2021, 7, 1))
        out = paper.advance(s, acct.id, None, d)
        assert out["bars"] > 100
        rec = paper.reconcile(s, acct.id, d)
        assert rec["status"] == "ok", rec["checks"]
        s.rollback()


# --- refusals: 422 with the structured issues, before any data or row ------------------------------------------------------


@pytest.fixture
def no_data(monkeypatch):
    """Any attempt to read market data or run fails loudly: a refusal must come first."""
    from lmf_quant.data.service import MarketDataService

    def boom(*a, **k):
        raise AssertionError("market data was read before the request was refused")

    monkeypatch.setattr(MarketDataService, "get_bars", boom)
    monkeypatch.setattr(BacktestRunner, "prepare", boom)


def _bad_tree():
    t = copy.deepcopy(TREE)
    t["entry"]["left"]["code"] = "NOPE"
    del t["position"]["cooldown_bars"]
    return t


def _issues(r) -> set[tuple[str, str]]:
    return {(i["path"], i["code"]) for i in r.json()["rule_errors"]}


def test_every_entry_point_refuses_an_invalid_tree_with_the_issues_by_path(client, factory, no_data):
    want = {("entry.left.code", "unknown_indicator")}
    r = client.post("/backtests", json=body(_bad_tree()))
    assert r.status_code == 422 and r.json()["error"] == "RuleValidationError" and r.json()["location"] == "parameters"
    assert ("position.cooldown_bars", "schema.missing") in _issues(r)          # a schema error stops before semantics
    r = client.post("/backtests", json=body({**TREE, "entry": {**TREE["entry"], "left": {
        **TREE["entry"]["left"], "code": "NOPE"}}}))
    assert r.status_code == 422 and want <= _issues(r), r.text
    # B4.1.4: an exits block runs (1.1.0); an INVALID one is refused by path like any other node
    exits = client.post("/backtests", json=body({**TREE, "exits": [rt.time_stop(5), rt.stop_loss(0.1)]}))
    assert exits.status_code == 422 and _issues(exits) == {("exits[1]", "exits_order")}
    exits = client.post("/backtests", json=body({**TREE, "exits": [rt.stop_loss(1.5)]}))
    assert exits.status_code == 422 and {p for p, _ in _issues(exits)} == {"exits[0].fraction"}
    for kind, extra in (("backtest", {}), ("sensitivity", {"grid": GRID}), ("walk_forward", {"grid": GRID})):
        params = body(_bad_tree()) if kind == "backtest" else {"config": body(_bad_tree()), **extra}
        r = client.post("/jobs", json={"kind": kind, "params": params})
        assert r.status_code == 422 and r.json()["error"] == "RuleValidationError", (kind, r.text)
    r = client.post("/jobs", json={"kind": "strategy_comparison", "params": {"config": COMMON, "strategies": [
        {"strategy": "BUY_AND_HOLD"}, {"strategy": "RULE_BUILDER", "parameters": _bad_tree()}]}})
    assert r.status_code == 422 and r.json()["location"] == "strategies[1].parameters", r.text
    assert "strategies[1] (RULE_BUILDER)" in r.json()["detail"]
    for study in ({"type": "backtest"}, {"type": "monte_carlo", "n_sims": 10}, {"type": "sensitivity", "grid": GRID},
                  {"type": "walk_forward", "grid": GRID}):
        r = client.post("/experiments", json={"spec": {"config": body(_bad_tree()), "study": study}})
        assert r.status_code == 422 and r.json()["error"] == "RuleValidationError", (study, r.text)
    for path, extra in (("sensitivity", {"grid": GRID}), ("walk-forward", {"grid": GRID})):
        r = client.post(f"/research/{path}", json={"config": body(_bad_tree()), **extra})
        assert r.status_code == 422 and r.json()["error"] == "RuleValidationError", (path, r.text)
    assert count(factory, Job) == count(factory, Experiment) == count(factory, Backtest) == 0


def test_invalid_grids_and_combinations_are_refused_before_any_row(client, factory, no_data):
    cases = [({"fast": [5]}, 'grid["fast"]', "grid_key"), ({"$nope": [1]}, 'grid["$nope"]', "grid_undeclared"),
             ({"$fast": [5, 2]}, 'grid["$fast"][1]', "grid_bounds"), ({"$fast": [5.5]}, 'grid["$fast"][0]', "grid_type")]
    for grid, path, code in cases:                    # path-addressed, the rule_errors shape (audit L12)
        responses = [client.post("/jobs", json={"kind": kind, "params": {"config": body(), "grid": grid}})
                     for kind in ("sensitivity", "walk_forward")]
        responses += [client.post("/experiments", json={"spec": {"config": body(), "study": {"type": study,
                                                                                             "grid": grid}}})
                      for study in ("sensitivity", "walk_forward")]
        responses += [client.post(f"/research/{path_}", json={"config": body(), "grid": grid})
                      for path_ in ("sensitivity", "walk-forward")]
        for r in responses:
            assert r.status_code == 422 and r.json()["error"] == "RuleValidationError", (grid, r.text)
            assert r.json()["location"] == "grid" and _issues(r) == {(path, code)}, (grid, r.text)
    for extra in ({"portfolio": {"method": "inverse_vol", "rebalance": "M", "lookback": 63}},
                  {"portfolio": {"method": "fixed_weight", "weights": {A: 0.5, B: 0.5}}},
                  {"portfolio": {"method": "equal_weight", "rebalance": "M"},
                   "universe": {"rebalance": "M", "filters": [{"criterion": "adv", "op": ">=", "value": 0.0,
                                                               "window": 20}]}}):
        r = client.post("/backtests", json=body(**extra))
        assert r.status_code == 422 and "RULE_BUILDER" in r.text, r.text
        r = client.post("/jobs", json={"kind": "backtest", "params": body(**extra)})
        assert r.status_code == 422 and "RULE_BUILDER" in r.text, r.text
    assert count(factory, Job) == count(factory, Experiment) == count(factory, Backtest) == 0


def test_validate_endpoint_and_the_catalog(client):
    ok = client.post("/strategies/rules/validate", json=spelled(TREE)).json()
    assert ok["ok"] is True and ok["errors"] == [] and ok["canonical"] == canonical_json(TREE)
    assert ok["definition_hash"] == definition_hash(TREE) and ok["warmup"] == 40 and ok["warmup_max"] == 40
    assert ok["free_parameters"] == [{"name": "fast", "grid_key": "$fast", "type": "int", "default": 10, "min": 3,
                                      "max": 30}]
    assert ok["indicator_calls"] == 2 and ok["interpreter"] == {"code": "RULE_BUILDER", "version": "1.1.0"}
    wide = copy.deepcopy(TREE)                         # $fast up to 80: SMA(80) needs more history than SMA(40)
    wide["parameters"]["fast"]["max"] = 80
    w = client.post("/strategies/rules/validate", json=wide).json()
    assert (w["warmup"], w["warmup_max"]) == (40, 80)
    assert {w["code"] for w in ok["warnings"]} >= {"scale_dependent_constant"}
    bad = client.post("/strategies/rules/validate", json=_bad_tree())
    assert bad.status_code == 200 and bad.json()["ok"] is False and bad.json()["canonical"] is None
    assert ("position.cooldown_bars", "schema.missing") in {(i["path"], i["code"]) for i in bad.json()["errors"]}
    ex = client.post("/strategies/rules/validate", json={**TREE, "exits": [rt.time_stop(5)]}).json()
    assert ex["ok"] is True and ex["errors"] == [] and ex["canonical"]["exits"] == [rt.time_stop(5)]   # B4.1.4
    atr = client.post("/strategies/rules/validate", json={**TREE, "exits": [rt.atr_stop(60, 2, True)]}).json()
    assert atr["ok"] is True and atr["warmup"] == 60                     # the ATR of the stop is in the warm-up
    frac = client.post("/strategies/rules/validate", json={**TREE, "exits": [rt.stop_loss(0.05)]}).json()
    assert ("exits[0]", "additive_exit_fraction") in {(i["path"], i["code"]) for i in frac["warnings"]}
    assert client.post("/strategies/rules/validate", json=[1, 2]).json()["ok"] is False
    listed = {s["code"]: s for s in client.get("/strategies").json()}
    assert "RULE_BUILDER" in listed and len(listed) == 10
    assert client.get("/strategies/RULE_BUILDER").json()["version"] == "1.1.0"


def test_l1_the_widest_warm_up_of_the_grid_is_loaded_once_and_the_widest_cell_equals_its_standalone_run(factory,
                                                                                                         monkeypatch):
    from lmf_quant.research.cache import CachedMarketData

    tree = copy.deepcopy(TREE)
    tree["entry"]["right"]["params"]["period"] = "$slow"
    tree["exit"]["conditions"][0]["right"]["params"]["period"] = "$slow"
    tree["parameters"]["slow"] = rt.int_param(40, 30, 150)
    starts = []
    real = CachedMarketData.warm

    def spy(self, assets, frequency, start, end, **kw):
        starts.append(start)
        return real(self, assets, frequency, start, end, **kw)
    monkeypatch.setattr(CachedMarketData, "warm", spy)
    with factory() as s:
        base = cfg(tree)
        res = run_sensitivity(s, base, {"$slow": [40, 150]}, workers=1, prior=0)
        widest = RuleBuilder(cell_parameters("RULE_BUILDER", base.parameters, {"$slow": 150})).warmup_bars()
        assert widest == 150 > RuleBuilder(tree).warmup_bars() == 40
        assert starts == [base.start_date - timedelta(days=BacktestRunner._warmup_days(widest, base.frequency))]
        cell = res.cells[1]
        alone = BacktestRunner(s).run(BacktestConfig.model_validate({**base.model_dump(), "name": None, "parameters":
                                      cell_parameters("RULE_BUILDER", base.parameters, {"$slow": 150})}), persist=False)
        assert alone.backtest.config_hash == cell["config_hash"] and alone.backtest.dataset_hash == cell["dataset_hash"]
        assert {k: alone.report["strategy"]["full"].get(k) for k in cell["metrics"]} == cell["metrics"]
        s.rollback()


def test_l12_a_job_that_fails_with_an_invalid_tree_stores_the_issues_by_path(client, factory):
    """Bypassing the submission checks (a job row written directly, as an older or foreign client could leave it): the
    worker's failure detail carries the issues like the 422 body; the text error is unchanged."""
    from lmf_quant.jobs.queue import enqueue

    with factory() as s:
        sens = enqueue(s, "sensitivity", {"config": body(), "grid": {"$fast": [5, 99]}}).id
        bt = enqueue(s, "backtest", body(_bad_tree())).id
        s.commit()
    assert run_pending(factory, "w", max_jobs=2) == 2
    js = client.get(f"/jobs/{sens}").json()
    assert js["status"] == "failed" and js["error"].startswith("Invalid rule tree")
    assert js["error_detail"]["error_type"] == "RuleValidationError" and js["error_detail"]["location"] == "grid"
    assert js["error_detail"]["rule_errors"][0]["path"] == 'grid["$fast"][1]'
    jb = client.get(f"/jobs/{bt}").json()
    d = jb["error_detail"]
    assert jb["status"] == "failed" and d["error"] == d["error_type"] == "RuleValidationError" and d["http_status"] == 422
    assert d["location"] == "parameters"
    assert ("position.cooldown_bars", "schema.missing") in {(i["path"], i["code"]) for i in d["rule_errors"]}


# --- B4.1.4: the exits block through the real paths ---------------------------------------------------------------------

EXITS_TREE = rt.tree(rt.cmp(rt.ind("SMA", period="$fast"), "crosses_above", rt.ind("SMA", period=40)),
                     rt.cmp(rt.ind("SMA", period="$fast"), "crosses_below", rt.ind("SMA", period=40)),
                     parameters={"fast": rt.int_param(10, 3, 30), "stop": rt.float_param(0.05, 0.02, 0.15)},
                     exits=[rt.stop_loss("$stop"), rt.atr_stop(14, 3, True), rt.trailing_stop(0.1), rt.time_stop(60)],
                     sizing=rt.equal_weight(max_positions=2))
STOP_GRID = {"$stop": [0.03, 0.08]}


def test_exits_end_to_end_reasons_recorded_t_plus_1_rerun_and_replay(client, factory, tmp_path):
    from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData, write_snapshot

    r = client.post("/backtests", json=body(EXITS_TREE))
    assert r.status_code == 201, r.text
    bt = r.json()
    strat = bt["data_snapshot"]["strategy"]
    info = strat["exit_reasons"]
    assert strat["version"] == "1.1.0" and strat["warmup_bars"] == 40
    assert info["counts"]["stop_loss"] + info["counts"]["trailing_stop"] + info["counts"]["atr_stop"] > 0, info
    assert set(info["by_symbol"]) <= set(SYMS)
    assert bt["config_hash"] == cfg(EXITS_TREE).config_hash()
    assert not any(w["code"].startswith("rule_tree_additive") for w in bt["warnings"])   # no continuous future
    # every exit the tree decided at a close inside the period is a sell order signalled at that close, filled T+1
    with factory() as s:
        p = BacktestRunner(s).prepare(cfg(EXITS_TREE), False, [])
        dec = p.strategy.exit_decisions(p.md)
        s.rollback()
    orders = client.get(f"/backtests/{bt['id']}/orders").json()
    sells = {(o["symbol"], pd.Timestamp(o["signal_ts"])) for o in orders if o["side"] == "sell"}
    period = dec.index[(dec.index >= pd.Timestamp(COMMON["start_date"], tz="UTC"))][1:-1]   # first bar: engine flat
    decided = {(sym, t) for t in period for sym in dec.columns if dec.at[t, sym] != ""}
    assert decided and decided <= sells
    assert all(pd.Timestamp(o["exec_ts"]) > pd.Timestamp(o["signal_ts"]) for o in orders)
    assert sum(info["counts"].values()) >= len(decided)
    rerun = client.post(f"/backtests/{bt['id']}/rerun").json()
    assert rerun["config_identical"] and rerun["dataset_identical"] and rerun["metrics_identical"], rerun
    with factory() as s:
        rec = RecordingMarketData(s)
        orig = BacktestRunner(s, rec).run(cfg(EXITS_TREE), persist=False)
        sid, _, _ = write_snapshot(rec.recording, tmp_path)
        rep = BacktestRunner(s, SnapshotMarketData(SnapshotData(tmp_path, sid))).run(cfg(EXITS_TREE), persist=False)
        pd.testing.assert_frame_equal(orig.engine.timeseries, rep.engine.timeseries, check_exact=True)
        assert orig.backtest.data_snapshot["strategy"]["exit_reasons"] == rep.backtest.data_snapshot["strategy"][
            "exit_reasons"] == info
        s.rollback()


def test_a_rerun_of_a_stored_1_0_0_run_on_1_1_0_code(client, factory):
    """What a rerun of a run recorded by RULE_BUILDER 1.0.0 does now (policy unchanged, read in api/routers/backtests.py
    and strategies/identity.py): never refused; the same config (1.0.0 trees have an empty exits block) gives the same
    metrics bit for bit; the rerun records 1.1.0 and states the implementation divergence."""
    r = client.post("/backtests", json=body(TREE))
    assert r.status_code == 201, r.text
    bt_id = r.json()["id"]
    with factory() as s:                                    # make it look exactly like a stored 1.0.0 record
        bt = s.get(Backtest, bt_id)
        snap = dict(bt.data_snapshot)
        snap["strategy"] = {**snap["strategy"], "version": "1.0.0",
                            "implementation_hash": "56ea1f7b7a1a58184c333909ed9f7036069761f4f54f002c2cc5f09841838de5",
                            "components": [c for c in snap["strategy"]["components"]
                                           if not c["component"].startswith("lmf_quant.strategies.rules.weights")]}
        snap["strategy"].pop("exit_reasons", None)
        bt.data_snapshot = snap
        s.commit()
    rerun = client.post(f"/backtests/{bt_id}/rerun").json()
    assert rerun["config_identical"] and rerun["dataset_identical"] and rerun["metrics_identical"], rerun
    impl = rerun["strategy_implementation"]
    assert impl["identical"] is False and impl["original"]["version"] == "1.0.0" and impl["current"]["version"] == "1.1.0"
    new = client.get(f"/backtests/{rerun['new_backtest_id']}").json()
    assert "strategy_implementation_diverged" in {w["code"] for w in new["warnings"]}
    assert new["data_snapshot"]["strategy"]["version"] == "1.1.0"
    comp = client.post("/backtests/comparison", json={"ids": [bt_id, rerun["new_backtest_id"]]}).json()
    dims = {d["key"]: d for d in comp["comparability"]["dimensions"]}
    assert dims["strategy"]["status"] == "equal" and dims["strategy_implementation"]["status"] == "different"


def test_sensitivity_over_a_free_parameter_inside_the_exits_serial_equals_parallel(factory):
    with factory() as s:
        serial = run_sensitivity(s, cfg(EXITS_TREE), STOP_GRID, workers=1, prior=0)
        par = run_sensitivity(s, cfg(EXITS_TREE), STOP_GRID, workers=2, commit=s.commit, prior=0)
        assert all(c["valid"] for c in serial.cells), serial.cells
        for a, b in zip(serial.cells, par.cells, strict=True):
            assert a == b
        assert len({c["config_hash"] for c in serial.cells}) == 2
        assert serial.cells[0]["metrics"] != serial.cells[1]["metrics"]           # the stop matters
        c = serial.cells[1]
        alone = BacktestRunner(s).run(BacktestConfig.model_validate({**cfg(EXITS_TREE).model_dump(), "name": None,
                                      "parameters": cell_parameters("RULE_BUILDER", cfg(EXITS_TREE).parameters,
                                                                    c["params"])}), persist=False)
        assert alone.backtest.config_hash == c["config_hash"] and alone.backtest.dataset_hash == c["dataset_hash"]
        assert {k: alone.report["strategy"]["full"].get(k) for k in c["metrics"]} == c["metrics"]
        s.rollback()


def test_walk_forward_over_a_free_parameter_inside_the_exits(factory):
    from lmf_quant.research.sensitivity import _pick

    with factory() as s:
        base = cfg(EXITS_TREE, start_date="2019-06-03", end_date="2023-12-29")
        res = run_walk_forward(s, base, STOP_GRID, "sharpe", 12, 6, prior=0)
        chosen = [f for f in res.folds if f["chosen_params"]]
        assert len(chosen) >= 3 and all(set(f["chosen_params"]) == {"$stop"} for f in chosen)
        f = chosen[0]
        test_cfg = BacktestConfig.model_validate({**base.model_dump(), "name": None, "start_date": f["test_start"],
                                                  "end_date": f["test_end"], "out_of_sample_start": None,
                                                  "parameters": cell_parameters("RULE_BUILDER", base.parameters,
                                                                                f["chosen_params"])})
        assert _pick(BacktestRunner(s).run(test_cfg, persist=False).report["strategy"]["full"]) == f["out_of_sample"]
        s.rollback()


def test_strategy_comparison_with_and_without_exits(client, factory):
    no_exits = {**EXITS_TREE, "exits": [], "parameters": {"fast": EXITS_TREE["parameters"]["fast"]}}
    cands = [{"strategy": "RULE_BUILDER", "parameters": EXITS_TREE, "label": "com saídas"},
             {"strategy": "RULE_BUILDER", "parameters": no_exits, "label": "sem saídas"}]
    r = client.post("/jobs", json={"kind": "strategy_comparison", "params": {"config": COMMON, "strategies": cands}})
    assert r.status_code == 202, r.text
    assert run_pending(factory, "w", max_jobs=1) == 1
    job = client.get(f"/jobs/{r.json()['id']}").json()
    assert job["status"] == "succeeded", job
    a, b = (client.get(f"/backtests/{i}").json() for i in job["result"]["backtest_ids"])
    assert a["data_snapshot"]["strategy"]["definition_hash"] == definition_hash(EXITS_TREE)
    assert sum(a["data_snapshot"]["strategy"]["exit_reasons"]["counts"][k]
               for k in ("stop_loss", "atr_stop", "trailing_stop", "time_stop")) > 0
    assert sum(b["data_snapshot"]["strategy"]["exit_reasons"]["counts"][k]
               for k in ("stop_loss", "atr_stop", "trailing_stop", "time_stop")) == 0
    alone = client.post("/backtests", json={**body(EXITS_TREE), "name": "com saídas"}).json()
    assert a["config_hash"] == alone["config_hash"] and a["metrics"] == alone["metrics"]
    comp = client.post("/backtests/comparison", json={"ids": [a["id"], b["id"]]}).json()
    assert {d["key"]: d["status"] for d in comp["comparability"]["dimensions"]}["strategy"] == "different"


def test_a_split_of_a_raw_listing_fires_the_stop_and_the_run_says_so(client, factory):
    """Audit M3 repro: RAW (not split-adjusted) source prices under the default total_return basis - the 2:1 split
    fires the stop on its bar, and the run states it in rule_tree_exit_price_only_basis (not only the generic
    raw_prices warning)."""
    tree = rt.tree(rt.cmp(rt.price("close"), ">", rt.const(0, "price")), None, exits=[rt.stop_loss(0.05)])
    r = client.post("/backtests", json=body(tree, assets=[RAW]))
    assert r.status_code == 201, r.text
    bt = r.json()
    w = {x["code"]: x["message"] for x in bt["warnings"]}
    assert "raw_prices" in w and "rule_tree_exit_price_only_basis" in w and RAW in w["rule_tree_exit_price_only_basis"]
    with factory() as s:
        p = BacktestRunner(s).prepare(cfg(tree, assets=[RAW]), False, [])
        assert p.strategy.exit_decisions(p.md).at[RAW_SPLIT, RAW] == "stop_loss"
        s.rollback()
    adjusted = client.post("/backtests", json=body(tree, assets=[A])).json()             # adjusted listing: no warning
    assert "rule_tree_exit_price_only_basis" not in {x["code"] for x in adjusted["warnings"]}


def test_fraction_exits_with_an_additive_continuous_future_are_a_422_before_any_data(client, factory, no_data):
    """Audit M1: refused at the configuration (the adjustment is in continuous_futures[*].price_adjustment, default
    back_adjusted), on every creation path, before any download or row."""
    fut = {"underlying": "CL", "venue": "XNYM", "price_adjustment": "back_adjusted"}
    want = {("exits[0]", "exit_additive_adjustment"), ("exits[2]", "exit_additive_adjustment")}
    r = client.post("/backtests", json=body(EXITS_TREE, continuous_futures={A: fut}))
    assert r.status_code == 422 and r.json()["error"] == "RuleValidationError" and r.json()["location"] == "parameters"
    assert _issues(r) == want, r.text
    r = client.post("/jobs", json={"kind": "backtest", "params": body(EXITS_TREE, continuous_futures={A: fut})})
    assert r.status_code == 422 and _issues(r) == want, r.text
    r = client.post("/jobs", json={"kind": "sensitivity", "params": {
        "config": body(EXITS_TREE, continuous_futures={A: fut}), "grid": STOP_GRID}})
    assert r.status_code == 422 and _issues(r) == want, r.text
    assert count(factory, Job) == count(factory, Backtest) == 0
    # the invariant exits pass the configuration (they are not refused; the run itself is not attempted here)
    atr_only = {**EXITS_TREE, "parameters": {"fast": EXITS_TREE["parameters"]["fast"]},
                "exits": [rt.atr_stop(14, 3, True), rt.time_stop(60)]}
    assert cfg(atr_only, continuous_futures={A: fut}).parameters["exits"][0]["kind"] == "atr_stop"
    assert cfg(EXITS_TREE, continuous_futures={A: {**fut, "price_adjustment": "ratio_adjusted"}})


def test_paper_trading_with_exits_makes_the_backtests_decisions(factory):
    from lmf_quant.data.service import MarketDataService
    from lmf_quant.services import paper

    with factory() as s:
        c = cfg(EXITS_TREE, end_date="2021-06-30", price_adjustment="cash_income")
        acct = paper.create_account(s, "rule builder exits", c)
        d1 = MarketDataService(s, today=date(2021, 1, 4))
        paper.advance(s, acct.id, None, d1)                                    # in two steps, like a real account
        d = MarketDataService(s, today=date(2021, 7, 1))
        out = paper.advance(s, acct.id, None, d)
        assert out["bars"] > 50
        rec = paper.reconcile(s, acct.id, d)
        assert rec["status"] == "ok", rec["checks"]
        p = BacktestRunner(s).prepare(c, False, [])
        assert (p.strategy.exit_decisions(p.md) != "").to_numpy().sum() > 0      # exits did happen in the window
        s.rollback()
