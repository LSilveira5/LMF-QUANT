from datetime import date

import pandas as pd
import pydantic
import pytest
from sqlalchemy import func, select

from lmf_quant.analytics.performance import rf_per_bar
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass
from lmf_quant.core.errors import ValidationError
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import (
    Asset,
    BacktestMetrics,
    BacktestOrder,
    BacktestTimeseries,
    BacktestTrade,
)
from lmf_quant.database.models import (
    DataProvider as ProviderRow,
)
from tests.integration.test_data_service import FakeProvider

pytestmark = pytest.mark.integration


@pytest.fixture
def runner(db_session):
    prov = ProviderRow(code="fake", name="Fake")
    db_session.add(prov)
    db_session.flush()
    for sym in ("AAA3", "BENCH", "BENCH2"):
        db_session.add(Asset(symbol=sym, asset_class=AssetClass.EQUITY.value, currency="BRL",
                             exchange="BVMF", provider_id=prov.id, provider_symbol=sym))
    db_session.flush()
    svc = MarketDataService(db_session, ProviderRegistry([FakeProvider()]), today=date(2025, 1, 1))
    return BacktestRunner(db_session, svc)


def cfg(**kw):
    base = dict(assets=["AAA3"], strategy="SMA_CROSSOVER",
                parameters={"fast_period": 5, "slow_period": 20},
                start_date=date(2023, 1, 2), end_date=date(2024, 6, 28),
                initial_capital=100_000, commission=0.0005, slippage=0.0005,
                risk_free=0.10, benchmark="BENCH")
    base.update(kw)
    return BacktestConfig(**base)


def test_rf_per_bar_constant_annual_compounds_to_rate():
    idx = pd.date_range("2021-01-01", "2022-01-01", freq="D", tz="UTC")
    rf = rf_per_bar(idx, annual_rate=0.10)
    assert (1 + rf).prod() == pytest.approx(1.10 ** (365 / 365.25))


def test_rf_per_bar_compounds_daily_rates_between_bars():
    daily = pd.Series(0.001, index=pd.bdate_range("2024-01-01", periods=10, tz="UTC"))
    weekly_idx = daily.index[[0, 4, 9]]
    rf = rf_per_bar(weekly_idx, daily_rates=daily)
    assert rf.tolist() == pytest.approx([0, 1.001**4 - 1, 1.001**5 - 1])


def test_costs_are_required():
    with pytest.raises(pydantic.ValidationError, match="commission"):
        BacktestConfig(assets=["X"], strategy="BUY_AND_HOLD", start_date=date(2020, 1, 1),
                       end_date=date(2021, 1, 1), initial_capital=1000)


def test_full_run_persists_everything(runner, db_session):
    out = runner.run(cfg())
    bt = out.backtest
    s = db_session
    n_ts = s.scalar(select(func.count()).select_from(BacktestTimeseries).where(BacktestTimeseries.backtest_id == bt.id))
    assert n_ts == len(pd.bdate_range("2023-01-02", "2024-06-28"))
    assert s.scalar(select(func.count()).select_from(BacktestOrder).where(BacktestOrder.backtest_id == bt.id)) == len(out.engine.orders)
    assert s.scalar(select(func.count()).select_from(BacktestTrade).where(BacktestTrade.backtest_id == bt.id)) == len(out.engine.trades)
    scopes = {(m.scope, m.sample) for m in s.scalars(select(BacktestMetrics).where(BacktestMetrics.backtest_id == bt.id))}
    assert {("strategy", "full"), ("benchmark", "full"), ("relative", "full")} <= scopes
    assert len(bt.dataset_hash) == 64 and len(bt.config_hash) == 64
    assert bt.data_snapshot["strategy"]["code"] == "SMA_CROSSOVER"
    # warm-up loaded before start: first trading bar already has a valid signal
    assert bt.data_snapshot["warmup_bars_loaded"] >= 20
    m = out.report["strategy"]["full"]
    for k in ("cagr", "sharpe", "sortino", "max_drawdown", "calmar", "annualized_volatility"):
        assert k in m
    codes = {w["code"] for w in out.warnings}
    assert "execution_model" in codes and "survivorship" in codes


def test_rerun_is_identical(runner):
    a = runner.run(cfg(), persist=False)
    b = runner.run(cfg(), persist=False)
    assert a.backtest.dataset_hash == b.backtest.dataset_hash
    assert a.backtest.config_hash == b.backtest.config_hash
    pd.testing.assert_series_equal(a.engine.timeseries["equity"], b.engine.timeseries["equity"])


def test_first_trade_executes_after_start(runner):
    out = runner.run(cfg(strategy="BUY_AND_HOLD", parameters={}))
    first = out.engine.orders["exec_ts"].iloc[0]
    assert first > pd.Timestamp("2023-01-02", tz="UTC")  # signal on first bar, fill on the next
    assert out.engine.orders["signal_ts"].iloc[0] == pd.Timestamp("2023-01-02", tz="UTC")


def test_in_and_out_of_sample_are_separate(runner):
    out = runner.run(cfg(out_of_sample_start=date(2024, 1, 2)), persist=False)
    ins, oos = out.report["strategy"]["in_sample"], out.report["strategy"]["out_of_sample"]
    assert ins["end"] < "2024-01-02" <= oos["end"]
    full_growth = 1 + out.report["strategy"]["full"]["total_return"]
    assert (1 + ins["total_return"]) * (1 + oos["total_return"]) == pytest.approx(full_growth)


def test_zero_cost_warning(runner):
    out = runner.run(cfg(commission=0, slippage=0), persist=False)
    assert any(w["code"] == "zero_costs" for w in out.warnings)


def test_costs_reduce_returns(runner):
    cheap = runner.run(cfg(commission=0, slippage=0), persist=False).report["strategy"]["full"]
    dear = runner.run(cfg(commission=0.005, slippage=0.005), persist=False).report["strategy"]["full"]
    assert dear["total_return"] < cheap["total_return"]


def test_unknown_asset(runner):
    with pytest.raises(ValidationError):
        runner.run(cfg(assets=["NOPE3"]), persist=False)


def test_portfolio_allocator_in_runner(runner, db_session):
    fixed = runner.run(cfg(assets=["AAA3", "BENCH"], strategy="BUY_AND_HOLD", parameters={}, benchmark=None,
                           portfolio={"method": "fixed_weight", "weights": {"AAA3": 0.6, "BENCH": 0.3},
                                      "rebalance": "M"}), persist=False)
    w = fixed.engine.weights.iloc[25]  # after the first fills
    assert w["AAA3"] == pytest.approx(0.6, abs=0.02) and w["BENCH"] == pytest.approx(0.3, abs=0.02)
    assert fixed.engine.timeseries["cash"].iloc[25] / fixed.engine.timeseries["equity"].iloc[25] == pytest.approx(0.1, abs=0.02)
    assert fixed.backtest.data_snapshot["portfolio"]["method"] == "fixed_weight"
    rp = runner.run(cfg(assets=["AAA3", "BENCH"], strategy="BUY_AND_HOLD", parameters={}, benchmark=None,
                        portfolio={"method": "risk_parity", "lookback": 20}), persist=False)
    # the fake provider gives both assets the same price path: equal vols -> risk parity = 50/50
    w = rp.engine.weights.iloc[-1]
    assert w["AAA3"] == pytest.approx(0.5, abs=0.02) and w["BENCH"] == pytest.approx(0.5, abs=0.02)


def test_extra_benchmarks_add_comparisons_without_changing_anything_else(runner, db_session):
    base = runner.run(cfg())
    out = runner.run(cfg(extra_benchmarks=["bench2"]))
    # the strategy and the primary benchmark are untouched
    assert out.report["strategy"] == base.report["strategy"]
    assert out.report["benchmark"] == base.report["benchmark"]
    assert out.report["relative"] == base.report["relative"]
    # the fake provider gives BENCH2 the same prices as BENCH: its figures must match the primary's
    extra = out.report["benchmarks"]["full"]["BENCH2"]
    assert extra["benchmark"] == base.report["benchmark"]["full"]
    assert extra["relative"] == base.report["relative"]["full"]
    assert out.backtest.data_snapshot["extra_benchmarks"]["BENCH2"]["symbol"] == "BENCH2"
    assert "extra_benchmarks" not in base.backtest.data_snapshot
    # persisted: metrics scope and per-bar equity
    scopes = {m.scope for m in db_session.scalars(select(BacktestMetrics).where(
        BacktestMetrics.backtest_id == out.backtest.id))}
    assert "benchmarks" in scopes
    rows = db_session.scalars(select(BacktestTimeseries).where(
        BacktestTimeseries.backtest_id == out.backtest.id).order_by(BacktestTimeseries.ts)).all()
    assert all(r.extra_benchmarks["BENCH2"] == pytest.approx(r.benchmark_equity) for r in rows)
    assert all(r.extra_benchmarks is None for r in db_session.scalars(select(BacktestTimeseries).where(
        BacktestTimeseries.backtest_id == base.backtest.id)))


def test_extra_benchmarks_config_rules_and_hash():
    assert cfg().config_hash() == cfg(extra_benchmarks=[]).config_hash()      # unset: old hashes hold
    assert cfg().config_hash() != cfg(extra_benchmarks=["BENCH2"]).config_hash()
    for bad in (["BENCH"], ["X", "x"], ["A", "B", "C", "D", "E", "F"]):
        with pytest.raises(pydantic.ValidationError):
            cfg(extra_benchmarks=bad)
    with pytest.raises(pydantic.ValidationError, match="primary benchmark"):
        cfg(benchmark=None, extra_benchmarks=["BENCH2"])
