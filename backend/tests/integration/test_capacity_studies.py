"""B4.2c audit (not-verified items closed): rules_v11 runs WITH and WITHOUT ``liquidity`` through the reproducibility and study
machinery, over the CSV world of ``test_experiments`` (two assets, CDI, PTAX; volume recorded, no downloads).

(a) a snapshot REPLAY of a rules_v11 experiment reproduces exactly (with and without liquidity);
(b) a paper account created under rules_v11 reconciles with the engine ("paper = backtest", the existing reconciliation);
(c) studies that ACCEPT liquidity in their base configuration - sensitivity, walk-forward, Monte Carlo (and, in
    test_capacity_runs, strategy / allocator comparison) - run every cell with it: each cell equals the standalone run of its
    configuration; factor / fundamentals studies refuse it (422 at validation: test_liquidity_capacity)."""

from __future__ import annotations

from datetime import date

import pytest

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Experiment, PaperEvent
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.research.sensitivity import run_sensitivity
from lmf_quant.research.walk_forward import run_walk_forward
from lmf_quant.services import experiments as svc
from lmf_quant.services import paper
from tests.integration import test_experiments as tx

world = tx.world          # function fixture of test_experiments (BRLX in BRL, USDX in USD, CDI, PTAX)
pytestmark = pytest.mark.integration

LIQ = {"max_participation": 0.002, "adv_lookback": 10}     # ~8 000 BRL of a ~4 000 000 BRL ADV: binds on the SMA entries
BASE = {"assets": ["BRLX", "USDX"], "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 60},
        "start_date": "2020-01-02", "end_date": "2022-12-30", "initial_capital": 100000, "commission": 0.0005,
        "slippage": 0.0005, "currency": "BRL", "risk_free": "CDI", "fractional_shares": True}


def _spec(cfg: dict, **study) -> ResearchSpec:
    return ResearchSpec.model_validate({"config": cfg, "study": study or {"type": "backtest"}})


def _reproduce(s, orig, mode):
    rep = s.get(Experiment, svc.reproduce(s, orig.id, mode).id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    return rep


@pytest.mark.parametrize("liquidity", [None, LIQ], ids=["no_liquidity", "liquidity"])
def test_a_snapshot_replay_of_a_rules_v11_run_reproduces(world, liquidity):
    s = world
    orig = tx.run(s, svc.create(s, _spec({**BASE, "liquidity": liquidity}), "v11"))
    assert svc.original_execution_rules(s, orig) == xr.RULES_V12            # V12: new runs on rules_v12
    from lmf_quant.database.models import Backtest

    bt = s.get(Backtest, orig.backtest_id)
    cap = bt.data_snapshot["capacity"]
    assert (cap["orders_capped"] > 0) is (liquidity is not None)
    for mode in ("snapshot", "live"):
        rep = _reproduce(s, orig, mode)
        assert rep.reproduction["exact"], (mode, rep.reproduction["result_differences"][:3])
        again = s.get(Backtest, rep.backtest_id)
        assert again.dataset_hash == bt.dataset_hash and again.data_snapshot["capacity"] == cap


def test_b_a_rules_v11_paper_account_reconciles_with_the_engine(world):
    s = world
    cfg = BacktestConfig.model_validate({**BASE, "assets": ["BRLX"], "risk_free": 0.0, "price_adjustment": "cash_income",
                                         "start_date": "2022-01-03", "end_date": "2022-12-30", "slippage": 0.01,
                                         "rebalance_threshold": 0.01, "fractional_shares": False})
    d = MarketDataService(s, today=date(2023, 1, 3))
    acct = paper.create_account(s, "v11", cfg)
    assert paper.execution_rules(s, acct) == xr.RULES_V12                   # V12: NEW accounts on rules_v12
    assert paper.settings_of(cfg, xr.RULES_V11).slippage_side == "sized_side_v1"
    out = paper.advance(s, acct.id, None, d)
    assert out["bars"] > 200 and out["fills"] > 0
    rec = paper.reconcile(s, acct.id, d)
    by = {c["check"]: c for c in rec["checks"]}
    assert by["paper = backtest"]["ok"], by["paper = backtest"]
    assert by["book = event log"]["ok"] and by["NAV identity"]["ok"] and rec["status"] == "ok", rec["checks"]
    types = [e.type for e in s.query(PaperEvent).filter(PaperEvent.account_id == acct.id)]
    assert "fill" in types


def _cfg(**kw) -> BacktestConfig:
    return BacktestConfig.model_validate({**BASE, "liquidity": LIQ, **kw})


def test_c_sensitivity_cells_with_liquidity_equal_standalone_runs(world):
    s = world
    base, grid = _cfg(), {"fast_period": [5, 10], "slow_period": [40, 60]}
    data = MarketDataService(s)
    res = run_sensitivity(s, base, grid, data=data)
    assert len(res.cells) == 4 and all(c["valid"] for c in res.cells)
    for cell in res.cells:
        alone = BacktestRunner(s, data).run(BacktestConfig.model_validate({**base.model_dump(), "parameters": cell["params"]}),
                                            persist=False)
        assert cell["config_hash"] == alone.backtest.config_hash and cell["dataset_hash"] == alone.backtest.dataset_hash
        for k in ("sharpe", "cagr", "max_drawdown", "number_of_trades", "total_return"):
            assert cell["metrics"][k] == alone.report["strategy"]["full"][k], (cell["params"], k)
        assert alone.backtest.data_snapshot["capacity"]["max_participation"] == LIQ["max_participation"]


@pytest.mark.parametrize("liquidity", [LIQ, None], ids=["liquidity", "control_without"])
def test_c_walk_forward_train_cells_with_liquidity_equal_standalone_runs(world, liquidity):
    s = world
    base, grid = _cfg(start_date="2020-01-02", end_date="2023-12-29", liquidity=liquidity), {"fast_period": [5, 10]}
    data = MarketDataService(s)
    res = run_walk_forward(s, base, grid, train_months=24, test_months=12, mode="anchored", data=data)
    assert res.folds and res.cells_by_fold
    k, cells = res.cells_by_fold[0]
    fold = res.folds[k - 1]
    for cell in cells:
        alone = BacktestRunner(s, data).run(BacktestConfig.model_validate(
            {**base.model_dump(), "name": None, "start_date": fold["train_start"], "end_date": fold["train_end"],
             "out_of_sample_start": None, "parameters": {**base.parameters, **cell["params"]}}), persist=False)
        assert cell["config_hash"] == alone.backtest.config_hash and cell["dataset_hash"] == alone.backtest.dataset_hash
        for m in ("sharpe", "cagr", "max_drawdown", "number_of_trades", "total_return"):
            assert cell["metrics"][m] == alone.report["strategy"]["full"][m], (cell["params"], m)


def test_c_monte_carlo_base_run_with_liquidity_is_the_standalone_run(world):
    s = world
    mc = tx.run(s, svc.create(s, _spec({**BASE, "liquidity": LIQ}, type="monte_carlo", n_sims=100, seed=3), "MC"))
    alone = BacktestRunner(s, MarketDataService(s)).run(_cfg(), persist=False)
    assert mc.results["backtest"]["final_equity"] == float(alone.engine.timeseries["equity"].iloc[-1])
    assert mc.results["backtest"]["dataset_hash"] == alone.backtest.dataset_hash
    assert alone.backtest.data_snapshot["capacity"]["orders_capped"] > 0
