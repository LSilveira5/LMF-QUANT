"""Engine scenarios with hand-computed expected values."""

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.engine import EngineInputs, EngineSettings, run_engine
from lmf_quant.core.enums import ExecutionTiming


def inputs(open_, close, w, symbols=("X",), rf=None):
    open_, close, w = (np.asarray(a, dtype=float) for a in (open_, close, w))
    if open_.ndim == 1:
        open_, close, w = open_[:, None], close[:, None], w[:, None]
    idx = pd.bdate_range("2024-01-01", periods=len(close), tz="UTC")
    return EngineInputs(idx, list(symbols), open_, close, w,
                        None if rf is None else np.asarray(rf, dtype=float))


def settings(**kw):
    base = dict(initial_capital=1000.0, commission=0.0, slippage=0.0)
    base.update(kw)
    return EngineSettings(**base)


def test_buy_next_open_no_costs():
    # decide at close0 (target 1000/10 = 100 sh), fill at open1 = 10
    r = run_engine(inputs([10, 10, 11, 12], [10, 11, 12, 13], [1, 1, 1, 1]), settings())
    assert r.timeseries["equity"].tolist() == pytest.approx([1000, 1100, 1200, 1300])
    assert r.timeseries["cash"].tolist() == pytest.approx([1000, 0, 0, 0])
    (o,) = r.orders.to_dict("records")
    assert (o["side"], o["quantity"], o["fill_price"]) == ("buy", 100, 10)
    assert o["signal_ts"] == r.timeseries.index[0] and o["exec_ts"] == r.timeseries.index[1]
    (t,) = r.trades.to_dict("records")
    assert t["is_open"] and t["pnl"] == pytest.approx(300) and t["exit_price"] == 13
    assert r.warnings == []


def test_costs_and_slippage():
    # fill = 10 * 1.01 = 10.1; per-share incl. commission = 10.1101 -> floor(1000/10.1101) = 98
    r = run_engine(inputs([10, 10], [10, 11], [1, 1]),
                   settings(commission=0.001, slippage=0.01))
    (o,) = r.orders.to_dict("records")
    assert o["quantity"] == 98 and o["fill_price"] == pytest.approx(10.1)
    assert o["commission"] == pytest.approx(0.001 * 98 * 10.1)
    assert o["slippage_cost"] == pytest.approx(98 * 10 * 0.01)
    cash = 1000 - 98 * 10.1 - 0.001 * 98 * 10.1
    assert r.timeseries["equity"].iloc[1] == pytest.approx(cash + 98 * 11)
    assert r.warnings == []  # 2% trim to pay costs is not material


def test_fixed_fee():
    r = run_engine(inputs([10, 10], [10, 10], [0.5, 0.5]), settings(fixed_fee=5.0))
    # target 50 sh; cost 500 + 5 fee
    assert r.timeseries["cash"].iloc[1] == pytest.approx(1000 - 500 - 5)


def test_exit_uses_next_bar_not_signal_bar_price():
    # next_close: exit decided at close2 (price 12) must fill at close3 (price 9)
    r = run_engine(inputs([0, 0, 0, 0], [10, 10, 12, 9], [1, 1, 0, 0]),
                   settings(execution=ExecutionTiming.NEXT_CLOSE))
    assert r.timeseries["equity"].tolist() == pytest.approx([1000, 1000, 1200, 900])
    (t,) = r.trades.to_dict("records")
    assert (t["entry_price"], t["exit_price"], t["pnl"], t["holding_bars"]) == (10, 9, pytest.approx(-100), 2)
    assert t["return_pct"] == pytest.approx(-0.10) and not t["is_open"]


def test_short_position():
    r = run_engine(inputs([10, 10, 8], [10, 9, 8], [-1, -1, -1]), settings())
    assert r.timeseries["equity"].tolist() == pytest.approx([1000, 1100, 1200])
    assert r.timeseries["net_exposure"].iloc[1] == pytest.approx(-900 / 1100)
    (t,) = r.trades.to_dict("records")
    assert t["direction"] == "short" and t["pnl"] == pytest.approx(200)


def test_sign_flip_closes_and_reopens():
    # long 100 @10, then target -1 at close2 -> sell 200 @ open3 = 12
    r = run_engine(inputs([10, 10, 11, 12, 12], [10, 11, 12, 12, 12], [1, 1, -1, -1, -1]), settings())
    trades = r.trades.to_dict("records")
    assert trades[0]["direction"] == "long" and trades[0]["pnl"] == pytest.approx(200)
    assert trades[1]["direction"] == "short" and trades[1]["is_open"]
    assert r.orders["quantity"].tolist() == [100, 200]


def test_pending_order_waits_for_symbol_bar():
    # symbol B has no bar at t1 (NaN open/close) -> its buy fills at t2
    o = [[10, 20], [10, np.nan], [10, 20]]
    c = [[10, 20], [10, np.nan], [10, 20]]
    w = [[0.5, 0.5]] * 3
    r = run_engine(inputs(o, c, w, symbols=("A", "B")), settings())
    execs = r.orders.set_index("symbol")["exec_ts"]
    idx = r.timeseries.index
    assert execs["A"] == idx[1] and execs["B"] == idx[2]
    # B is valued at its last known close while it has no bar
    assert r.timeseries["equity"].tolist() == pytest.approx([1000, 1000, 1000])


def test_interest_on_cash():
    r = run_engine(inputs([10] * 3, [10] * 3, [0, 0, 0], rf=[0, 0.01, 0.01]),
                   settings(interest_on_cash=True))
    assert r.timeseries["equity"].tolist() == pytest.approx([1000, 1010, 1020.1])


def test_buy_and_hold_does_not_rebalance_without_threshold():
    o = c = [[10, 10], [10, 10], [20, 10], [20, 10]]
    r = run_engine(inputs(o, c, [[0.5, 0.5]] * 4, symbols=("A", "B")), settings())
    assert len(r.orders) == 2  # initial buys only
    r2 = run_engine(inputs(o, c, [[0.5, 0.5]] * 4, symbols=("A", "B")), settings(rebalance_threshold=0.05))
    assert len(r2.orders) == 4  # drift to 2/3 - 1/3 triggers a rebalance


def test_leverage_cap_scales_targets():
    r = run_engine(inputs([10, 10], [10, 10], [2, 2]), settings())
    assert r.orders["quantity"].iloc[0] == 100
    assert any("max_leverage" in w for w in r.warnings)


def test_fractional_shares():
    r = run_engine(inputs([3, 3], [3, 3], [1, 1]), settings(fractional_shares=True))
    assert r.orders["quantity"].iloc[0] == pytest.approx(1000 / 3)
    assert r.timeseries["cash"].iloc[1] == pytest.approx(0, abs=1e-9)


def test_turnover():
    r = run_engine(inputs([10, 10, 10], [10, 10, 10], [1, 1, 1]), settings())
    assert r.timeseries["turnover"].tolist() == pytest.approx([0, 1.0, 0])


def test_notional_order_absorbs_price_gaps():
    # target value 1000 decided at close 10; the quantity is fixed at the fill price
    up = run_engine(inputs([10, 12], [10, 12], [1, 1]), settings())
    assert up.orders["quantity"].iloc[0] == 83 and up.warnings == []  # floor(1000/12)
    down = run_engine(inputs([10, 8], [10, 8], [1, 1]), settings())
    assert down.orders["quantity"].iloc[0] == 125  # fully invested, no idle cash
    assert down.timeseries["cash"].iloc[1] == pytest.approx(0)


def test_material_cash_shortfall_is_reported():
    # A is sold at open 6 (not 10 as at decision) -> B's buy can only use the cash raised
    r = run_engine(inputs([[10, 10], [10, 10], [6, 10]], [[10, 10], [10, 10], [6, 10]],
                          [[0.5, 0.5], [0.0, 1.0], [0.0, 1.0]], symbols=("A", "B")), settings())
    # t1: hold 50 A + 50 B, equity 1000. decide A->0, B->1000. t2: sell 50 A @6 -> cash 300;
    # B needs +50 sh (500) but only 300 cash -> buys 30 (40% short of target)
    assert r.orders["quantity"].tolist() == [50, 50, 50, 30]
    assert any("missed" in w for w in r.warnings)


def test_accounting_identity_random():
    """equity == cash + sum(qty * close) and cash never negative without leverage."""
    rng = np.random.default_rng(3)
    T, N = 400, 3
    c = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0))
    o = c * np.exp(rng.normal(0, 0.005, (T, N)))
    w = np.round(rng.uniform(-0.1, 0.5, (T, N)) * (rng.random((T, N)) > 0.9), 2)
    w = pd.DataFrame(w).replace(0, np.nan).ffill().fillna(0).clip(lower=0).to_numpy()
    r = run_engine(inputs(o, c, w, symbols=("A", "B", "C")),
                   settings(commission=0.0005, slippage=0.001, max_leverage=1.0))
    recon = r.timeseries["cash"] + (r.quantities * c).sum(axis=1)
    assert np.allclose(recon, r.timeseries["equity"])
    assert (r.timeseries["cash"] >= -1e-6).all()
    # total fees paid == sum of order commissions and PnL identity for closed+open trades
    fees = r.orders["commission"].sum()
    assert fees > 0
    total_pnl = r.trades["pnl"].sum()
    assert total_pnl == pytest.approx(r.timeseries["equity"].iloc[-1] - 1000, rel=1e-9, abs=1e-6)


def test_entry_is_funded_by_full_rebalance():
    # t0: A and B targets 0.5/0.5 but only B is signalled (A=0). B doubles, then A enters.
    o = c = [[10, 10], [10, 10], [10, 20], [10, 20], [10, 20]]
    w = [[0, 0.5], [0, 0.5], [0, 0.5], [0.5, 0.5], [0.5, 0.5]]
    full = run_engine(inputs(o, c, w, symbols=("A", "B")), settings())
    # t1: buy 50 B (500). t2: B=20 -> equity 1500 (cash 500, B 1000). t3 decide A->0.5:
    # full rebalance: A 750, B 750 -> sell 12 B (floor rounding keeps 38 B = 760), buy 75 A
    assert full.warnings == []
    wa, wb = full.weights.iloc[-1]
    assert wa == pytest.approx(0.5, abs=0.01) and wb == pytest.approx(0.5, abs=0.01)
    partial = run_engine(inputs(o, c, w, symbols=("A", "B")), settings(full_rebalance_on_change=False))
    # without full rebalance, A can only use the 500 of cash: weight 1/3, B stays 2/3
    assert partial.weights.iloc[-1]["A"] == pytest.approx(500 / 1500, abs=0.01)
    assert any("missed" in x for x in partial.warnings)


def test_single_asset_unaffected_by_full_rebalance():
    args = (inputs([10, 10, 11, 12, 12], [10, 11, 12, 12, 12], [1, 1, 0.5, 0.5, 1]),)
    a = run_engine(*args, settings())
    b = run_engine(*args, settings(full_rebalance_on_change=False))
    pd.testing.assert_frame_equal(a.orders, b.orders)


def test_scheduled_rebalance_restores_constant_targets():
    # constant 50/50 targets; A doubles. Without a schedule no trade happens after entry.
    o = c = [[10, 10], [10, 10], [20, 10], [20, 10], [20, 10]]
    w = [[0.5, 0.5]] * 5
    base = inputs(o, c, w, symbols=("A", "B"))
    no_sched = run_engine(base, settings())
    assert len(no_sched.orders) == 2
    base.rebalance_bars = np.array([False, False, True, False, False])
    sched = run_engine(base, settings())
    # decided at t2 (A = 2/3 of equity), executed at t3 -> back to ~50/50
    assert len(sched.orders) == 4
    assert sched.weights.iloc[-1].tolist() == pytest.approx([0.5, 0.5], abs=0.01)
