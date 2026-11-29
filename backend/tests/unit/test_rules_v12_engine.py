"""V12 - rules_v12 ``decision_bar_v1``: the execution delay (``backtest.engine_delay.run_engine_delayed``).

1. ``run_engine`` (the T+1 path of every rules version) is NOT edited: ``backtest/engine.py`` is byte-identical to main @ 67f5ef5.
2. delay = 1 is ``run_engine`` BIT FOR BIT on random worlds that combine every feature (the queue degenerates to the T+1 pending
   order, dict order included) - the proof that the queue generalises the engine instead of replacing it.
3. Hand worlds: an order decided at the close of t executes at bar t + k (open / close), a symbol without a bar executes at its
   next bar, the most recent DUE decision wins (older due ones superseded, counted), an order in flight is not recalled by a later
   "no trade needed", forced liquidations are NOT delayed, decisions still queued at the end are reported.
4. Properties on random worlds (k in 2..5): every strategy order executes >= k bars after its decision, every forced order at the
   first bar after it with a price; the accounting identity holds bar by bar; causality: bars and targets after t change nothing up
   to t (truncation / corruption test)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.engine import EngineInputs, EngineSettings, run_engine
from lmf_quant.backtest.engine_delay import RULE, run_engine_delayed
from lmf_quant.core.enums import ExecutionTiming
from tests.unit.test_rules_v11_engine import _cur, assert_results_identical

pytestmark = pytest.mark.strategy_research

SRC = Path(__file__).resolve().parents[2] / "src" / "lmf_quant"
ENGINE_AT_67F5EF5 = "d8eeb7af2223514ed975b347dc6f858c37716086d45373b4364e2b769e700227"   # git show 67f5ef5:.../engine.py
N_WORLDS = 400


def test_the_t_plus_1_engine_is_byte_identical_to_67f5ef5():
    text = (SRC / "backtest" / "engine.py").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(text).hexdigest() == ENGINE_AT_67F5EF5, "backtest/engine.py must stay the 67f5ef5 code (the T+1 path)"
    assert RULE == "decision_bar_v1"


def test_delay_1_is_run_engine_bit_for_bit_on_random_worlds():
    orders = 0
    for seed in range(N_WORLDS):
        inp, st = _cur(seed)
        a, b = run_engine(inp, st), run_engine_delayed(inp, st, 1)
        assert_results_identical(b, a)
        assert b.liquidity == a.liquidity and b.side_undefined == a.side_undefined
        assert b.delay == {"bars": 1, "orders_superseded": 0, "orders_not_executed": b.delay["orders_not_executed"]}
        orders += len(a.orders)
    print(f"\nDELAY=1 vs run_engine: {N_WORLDS} worlds bit-identical, {orders} orders")
    assert orders > 5000


def test_delay_is_validated():
    inp, st = _cur(0)
    for bad in (0, -1, 1.5, True, "2"):
        with pytest.raises(ValueError, match="whole number of bars"):
            run_engine_delayed(inp, st, bad)


# --- hand worlds ------------------------------------------------------------------------------------------------------------------

def _one(T=12, weights=None, close=None, opens=None, **settings):
    idx = pd.bdate_range("2024-01-01", periods=T, tz="UTC")
    c = np.full((T, 1), 100.0) if close is None else np.asarray(close, dtype=float).reshape(T, 1)
    o = c.copy() if opens is None else np.asarray(opens, dtype=float).reshape(T, 1)
    W = np.zeros((T, 1)) if weights is None else np.asarray(weights, dtype=float).reshape(T, 1)
    inp = EngineInputs(idx, ["X"], o, c, W, None, None)
    st = EngineSettings(**{"initial_capital": 10_000.0, "commission": 0.0, "slippage": 0.0, "fractional_shares": True,
                           "full_rebalance_on_change": False, **settings})
    return inp, st


def test_hand_world_an_order_decided_at_t_executes_at_t_plus_k():
    W = np.zeros(12)
    W[2:] = 0.5                                       # decided at the close of bar 2
    px = 100.0 + np.arange(12)                        # a distinct price per bar: the fill shows the execution bar
    for k in (1, 2, 3, 5):
        for timing, col in ((ExecutionTiming.NEXT_OPEN, "open"), (ExecutionTiming.NEXT_CLOSE, "close")):
            inp, st = _one(weights=W, close=px, opens=px - 0.5, execution=timing)
            r = run_engine_delayed(inp, st, k)
            o = r.orders
            assert len(o) == 1 and o["signal_ts"].iloc[0] == inp.index[2] and o["exec_ts"].iloc[0] == inp.index[2 + k]
            want = (px - 0.5)[2 + k] if col == "open" else px[2 + k]
            assert o["fill_price"].iloc[0] == want
            # sized on the target VALUE decided at t (0.5 x equity of bar 2 = 5000), at the fill of bar t + k
            assert o["quantity"].iloc[0] == pytest.approx(5000.0 / want, rel=1e-14)
            assert (r.quantities["X"].iloc[:2 + k] == 0).all() and r.quantities["X"].iloc[2 + k] > 0


def test_hand_world_a_symbol_without_a_bar_executes_at_its_next_bar():
    W = np.zeros(12)
    W[2:] = 0.5
    px = np.full(12, 100.0)
    px[5] = np.nan                                    # due at bar 5 (k = 3): no bar -> bar 6
    inp, st = _one(weights=W, close=px)
    r = run_engine_delayed(inp, st, 3)
    assert list(r.orders["exec_ts"]) == [inp.index[6]] and list(r.orders["signal_ts"]) == [inp.index[2]]


def test_hand_world_the_most_recent_due_decision_wins_and_in_flight_orders_are_not_recalled():
    # k = 2. bar 2: target 0.5 (due 4); bar 3: target 0.2 (due 5); bar 4 has no bar -> at bar 5 both are due: the most recent
    # (decided at 3) executes, the one decided at 2 is superseded
    W = np.zeros(12)
    W[2], W[3:] = 0.5, 0.2
    px = np.full(12, 100.0)
    px[4] = np.nan
    inp, st = _one(weights=W, close=px)
    r = run_engine_delayed(inp, st, 2)
    assert list(r.orders["signal_ts"]) == [inp.index[3]] and list(r.orders["exec_ts"]) == [inp.index[5]]
    assert r.orders["quantity"].iloc[0] == pytest.approx(0.2 * 10_000.0 / 100.0, rel=1e-14)
    assert r.delay["orders_superseded"] == 1
    # with every bar present the two orders execute in turn, each when due (the later decision does not recall the first)
    inp2, st2 = _one(weights=W)
    r2 = run_engine_delayed(inp2, st2, 2)
    assert list(r2.orders["signal_ts"]) == [inp2.index[2], inp2.index[3]]
    assert list(r2.orders["exec_ts"]) == [inp2.index[4], inp2.index[5]] and r2.delay["orders_superseded"] == 0


def test_hand_world_no_trade_needed_does_not_recall_an_order_in_flight():
    # k = 3. bar 2: target 0.5 (due 5); bar 3: target back to 0 while flat -> "no trade needed"... it is a CHANGED target, so it is
    # an order (target 0, due 6): the buy executes at 5 and the exit at 6 - the exit never recalls the buy before it is due
    W = np.zeros(12)
    W[2] = 0.5
    inp, st = _one(weights=W)
    r = run_engine_delayed(inp, st, 3)
    assert list(r.orders["side"]) == ["buy", "sell"]
    assert list(r.orders["exec_ts"]) == [inp.index[5], inp.index[6]]
    # the T+1 engine on the same world: buy at 3, sell at 4
    t1 = run_engine(inp, st)
    assert list(t1.orders["exec_ts"]) == [inp.index[3], inp.index[4]]


def test_hand_world_forced_liquidation_is_not_delayed():
    # long 180% at bar 1 (k = 3: executes at 4, cash -8000); the price falls 60% at bar 6: equity -800 -> halt at the close of 6
    # (ruin), forced sell at bar 7 (NOT 6 + 3), every queued decision cancelled
    T = 14
    W = np.zeros(T)
    W[1:] = 1.8
    W[5:] = 1.7                                       # a decision in flight (due 8) when the halt comes: cancelled
    px = np.full(T, 100.0)
    px[6:] = 40.0
    inp, st = _one(T=T, weights=W, close=px, max_leverage=2.0, maintenance_margin=0.5)
    r = run_engine_delayed(inp, st, 3)
    sells = r.orders[r.orders["side"] == "sell"]
    assert any("Trading stopped" in w for w in r.warnings)
    assert list(sells["signal_ts"]) == [inp.index[6]] and list(sells["exec_ts"]) == [inp.index[7]]
    assert (r.quantities["X"].iloc[7:] == 0).all()


def test_hand_world_decisions_queued_at_the_end_are_reported():
    W = np.zeros(10)
    W[8:] = 0.5                                       # decided at bar 8, due at 11 > last bar 9
    inp, st = _one(T=10, weights=W)
    r = run_engine_delayed(inp, st, 3)
    assert r.orders.empty and r.delay["orders_not_executed"] == 1
    # V12 audit L2: delay > 1 is reported by the runner under its own code (orders_not_executed_delay), not as an engine text
    assert not any("not executed" in w for w in r.warnings)


# --- properties on random worlds ------------------------------------------------------------------------------------------------

def _bar(inp, ts):
    return inp.index.get_loc(ts)


def test_property_orders_execute_k_bars_or_more_after_their_decision_and_forced_ones_are_not_delayed():
    checked = forced = 0
    for seed in range(200):
        k = 2 + seed % 4
        inp, st = _cur(seed, **({"maintenance_margin": 0.999} if seed % 3 == 0 else {}))     # halts happen
        r = run_engine_delayed(inp, st, k)
        halt = next((w for w in r.warnings if "Trading stopped" in w), None)
        exec_px = inp.open if st.execution == ExecutionTiming.NEXT_OPEN else inp.close
        for o in r.orders.itertuples():
            if "roll" in str(o.side):
                continue
            d, e = _bar(inp, o.signal_ts), _bar(inp, o.exec_ts)
            j = inp.symbols.index(o.symbol)
            if halt is not None and inp.index[d].date().isoformat() in halt:
                forced += 1                         # forced: the first bar after the halt with a price
                first = next(i for i in range(d + 1, len(inp.index)) if np.isfinite(exec_px[i, j]) and exec_px[i, j] > 0)
                assert e == first, (seed, o)
            else:
                assert e >= d + k, (seed, k, o)
                # and it executed at the first bar >= d + k with a price, unless a newer due decision superseded it
                checked += 1
    assert checked > 500 and forced >= 1, (checked, forced)


def test_property_accounting_identity_holds_bar_by_bar_with_a_delay():
    for seed in range(120):
        inp, st = _cur(seed)
        r = run_engine_delayed(inp, st, 2 + seed % 4)
        ts = r.timeseries
        eq = np.r_[st.initial_capital, ts["equity"].to_numpy()]
        lhs = np.diff(eq)
        rhs = (r.asset_pnl.sum(axis=1).to_numpy() + ts["interest"].to_numpy() + ts["financing"].to_numpy()
               + ts["borrow_fee"].to_numpy() - ts["trading_costs"].to_numpy())
        np.testing.assert_allclose(lhs, rhs, rtol=0, atol=1e-6 * max(1.0, float(np.nanmax(np.abs(eq)))), err_msg=str(seed))


def test_property_bars_and_targets_after_t_change_nothing_up_to_t():
    for seed in range(80):
        k = 2 + seed % 3
        inp, st = _cur(seed)
        T = len(inp.index)
        t = int(np.random.default_rng(seed).integers(T // 3, T - 2))
        base = run_engine_delayed(inp, st, k)
        rng = np.random.default_rng(10_000 + seed)
        bumped = {f: getattr(inp, f).copy() for f in ("open", "close", "target_weights")}
        bumped["open"][t + 1:] *= rng.uniform(0.5, 1.5, bumped["open"][t + 1:].shape)
        bumped["close"][t + 1:] *= rng.uniform(0.5, 1.5, bumped["close"][t + 1:].shape)
        bumped["target_weights"][t + 1:] = rng.uniform(0, 1, bumped["target_weights"][t + 1:].shape) / max(1, len(inp.symbols))
        for f in ("bid", "ask"):
            if getattr(inp, f) is not None:
                arr = getattr(inp, f).copy()
                arr[t + 1:] *= 1.1
                bumped[f] = arr
        other = run_engine_delayed(EngineInputs(**{**inp.__dict__, **bumped}), st, k)
        pd.testing.assert_frame_equal(base.timeseries.iloc[:t + 1], other.timeseries.iloc[:t + 1], check_exact=True)
        pd.testing.assert_frame_equal(base.quantities.iloc[:t + 1], other.quantities.iloc[:t + 1], check_exact=True)
        cut = base.orders[base.orders["exec_ts"] <= inp.index[t]].reset_index(drop=True)
        cut2 = other.orders[other.orders["exec_ts"] <= inp.index[t]].reset_index(drop=True)
        pd.testing.assert_frame_equal(cut, cut2, check_exact=True)


def test_a_delay_changes_results_on_trading_worlds():
    differ = 0
    for seed in range(40):
        inp, st = _cur(seed)
        a, b = run_engine(inp, st), run_engine_delayed(inp, st, 3)
        differ += not a.timeseries["equity"].equals(b.timeseries["equity"])
    assert differ >= 30


def test_hand_world_no_trade_needed_does_not_recall_an_order_in_flight_drift_case():
    """k = 2, whole shares, rebalance_threshold 0.1%: the drift at bar 4 decides a sell of 2 shares (due 6); at bar 5 the price is
    back near the entry: the drift is above the threshold but the corrective order rounds to 0 shares - "no trade needed". That
    decision does NOT recall the order decided at bar 4: it executes at bar 6 (the T+1 engine's ``pending.pop`` would have dropped
    it, there it was still unexecuted only for lack of a bar)."""
    px = np.array([100.0, 100.0, 100.0, 100.0, 110.0, 101.0, 101.0, 101.0, 101.0, 101.0])
    inp, st = _one(T=10, weights=np.full(10, 0.5), close=px, fractional_shares=False, rebalance_threshold=0.001)
    r = run_engine_delayed(inp, st, 2)
    o = r.orders
    assert o["signal_ts"].iloc[0] == inp.index[0] and o["exec_ts"].iloc[0] == inp.index[2]       # the entry
    late = o[o["signal_ts"] == inp.index[4]]
    assert len(late) == 1 and late["exec_ts"].iloc[0] == inp.index[6]
    assert not (o["signal_ts"] == inp.index[5]).any()


def test_hand_world_a_halt_cancels_queued_decisions_of_symbols_it_does_not_liquidate():
    """X levered long, Y flat with a decision in flight (decided at bar 5, due 8) when the account halts at the close of 6: the
    forced sell of X fills at bar 7 and Y is NEVER bought (no trading after a halt)."""
    T = 14
    idx = pd.bdate_range("2024-01-01", periods=T, tz="UTC")
    cx = np.full(T, 100.0)
    cx[6:] = 40.0
    c = np.column_stack([cx, np.full(T, 50.0)])
    W = np.zeros((T, 2))
    W[1:, 0] = 1.8
    W[5:, 1] = 0.1
    inp = EngineInputs(idx, ["X", "Y"], c.copy(), c.copy(), W, None, None)
    st = EngineSettings(initial_capital=10_000.0, commission=0.0, slippage=0.0, fractional_shares=True,
                        full_rebalance_on_change=False, max_leverage=2.0, maintenance_margin=0.5)
    r = run_engine_delayed(inp, st, 3)
    assert any("Trading stopped" in w for w in r.warnings)
    assert (r.orders["symbol"] == "Y").sum() == 0 and (r.quantities["Y"] == 0).all()
    assert r.orders[r.orders["exec_ts"] > idx[6]]["symbol"].tolist() == ["X"]


# --- V12 audit M1: futures settled AFTER the close of their last-trade-date bar (``redeem_after_close``) -----------------------------

def _lookahead_world(fut_close_r: float, after: bool | None):
    """The auditor's world: a contract (5x notional) exits and a stock is bought (100%, decided at r-1) at the OPEN of bar r, the
    contract's last-trade-date bar; only the contract's CLOSE of r differs between the two worlds."""
    T, r = 8, 5
    idx = pd.bdate_range("2024-02-12", periods=T, tz="UTC")
    close = np.array([[100.0, 50.0]] * T)
    close[r, 0] = fut_close_r
    opn = close.copy()
    opn[r, 0] = 100.0
    W = np.zeros((T, 2))
    W[:, 0] = 5.0
    W[r - 1:, 1] = 1.0
    W[r - 1:, 0] = 0.0
    inp = EngineInputs(idx, ["F", "S"], opn, close, W, None, None, multiplier=np.array([1.0, 1.0]),
                       margined=np.array([True, False]), redemption=np.array([r if after is not None else -1, -1]),
                       redemption_value=np.array([np.nan, np.nan]))
    st = EngineSettings(initial_capital=100_000.0, commission=0.0, slippage=0.0, fractional_shares=True, max_leverage=1.0,
                        execution=ExecutionTiming.NEXT_OPEN, full_rebalance_on_change=False)
    flags = np.array([True, False]) if after else None
    return run_engine_delayed(inp, st, 1, redeem_after_close=flags), idx[r]


def test_settlement_after_the_close_puts_no_close_margin_in_the_cash_of_the_open():
    """At start-of-bar settlement (the rules_v11 mechanism, step 1c) the cash available at the open of r already holds the margin
    of r's CLOSE; after the close (rules_v12) the open-time purchase is the same whatever that close is - and identical to never
    settling on r, with the same contract P&L (the margin is conserved: the final settlement adds 0)."""
    def bought(e, at):
        o = e.orders[(e.orders["symbol"] == "S") & (e.orders["exec_ts"] == at)]
        return float(o["quantity"].sum())

    for close_r in (110.0, 90.0):
        start, at = _lookahead_world(close_r, False)
        late, _ = _lookahead_world(close_r, True)
        never, _ = _lookahead_world(close_r, None)
        assert bought(late, at) == bought(never, at)
        # the exit decided at r-1 executes at the open of r (rules_v12: that bar is not skipped any more): the contract's P&L is
        # the one of never redeeming it on r; at start-of-bar settlement it was held through r's close instead (and cancelled)
        pnl = [float(e.asset_pnl["F"].sum()) for e in (start, late, never)]
        assert pnl[1] == pnl[2] and abs(pnl[0] - pnl[1]) > 0
        assert (late.quantities["F"].loc[at:] == 0).all()
        assert late.events[late.events["type"] == "redemption"].empty     # exited at the open: nothing left to settle at the close
    up, _ = _lookahead_world(110.0, True)
    down, at = _lookahead_world(90.0, True)
    assert bought(up, at) == bought(down, at)
    s_up, _ = _lookahead_world(110.0, False)
    s_down, _ = _lookahead_world(90.0, False)
    assert bought(s_up, at) != bought(s_down, at)          # the look-ahead of the start-of-bar timing (kept for rules <= v11)


def test_after_close_flags_off_is_run_engine_and_identity_holds_with_them_on():
    flagged = 0
    for seed in range(200):
        inp, st = _cur(seed)
        N = len(inp.symbols)
        a, b = run_engine(inp, st), run_engine_delayed(inp, st, 1, redeem_after_close=np.zeros(N, dtype=bool))
        assert_results_identical(b, a)
        if inp.redemption is None:
            continue
        flags = inp.redemption >= 0
        flagged += int(flags.sum())
        r = run_engine_delayed(inp, st, 1 + seed % 3, redeem_after_close=flags)
        ts = r.timeseries
        eq = np.r_[st.initial_capital, ts["equity"].to_numpy()]
        rhs = (r.asset_pnl.sum(axis=1).to_numpy() + ts["interest"].to_numpy() + ts["financing"].to_numpy()
               + ts["borrow_fee"].to_numpy() - ts["trading_costs"].to_numpy())
        np.testing.assert_allclose(np.diff(eq), rhs, rtol=0, atol=1e-6 * max(1.0, float(np.nanmax(np.abs(eq)))), err_msg=str(seed))
        for j in np.flatnonzero(flags):          # redeemed at that bar's close: nothing held after it
            assert (r.quantities.iloc[int(inp.redemption[j]):, j] == 0).all(), seed
    assert flagged >= 20


def test_orders_not_executed_counts_every_order_decision_still_queued():
    """V12 audit L2: the order decided at bar 4 (due 6) finds no bar at 6 (the last bar) and the LATER decision at bar 5 is "no trade
    needed": that order was never executed - it counts (the count is not of symbols whose latest decision is an order)."""
    px = np.array([100.0, 100.0, 100.0, 100.0, 110.0, 101.0, np.nan])
    inp, st = _one(T=7, weights=np.full(7, 0.5), close=px, fractional_shares=False, rebalance_threshold=0.001)
    r = run_engine_delayed(inp, st, 2)
    assert r.delay["orders_not_executed"] == 1
