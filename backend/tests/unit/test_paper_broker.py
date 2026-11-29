"""Paper broker (B6): incremental, event-sourced accounting that must agree with the batch
engine on the same bars (real shares with splits and cash dividends vs the engine's
split-adjusted cash_income basis)."""

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.engine import EngineInputs, EngineSettings, run_engine
from lmf_quant.core.enums import ExecutionTiming
from lmf_quant.paper.broker import Settings, State, decide, new_order, process_bar


def scenario(seed=0, T=160, N=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=T, tz="UTC")
    traded_close = 40 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0))
    traded_open = traded_close * np.exp(rng.normal(0, 0.004, (T, N)))
    split = np.ones((T, N))
    split[60, 0] = 2.0                       # 2-for-1 on bar 60: traded prices halve from then on
    traded_close[60:, 0] /= 2.0
    traded_open[60:, 0] /= 2.0
    div_traded = np.zeros((T, N))
    div_traded[[30, 90], 1] = [0.8, 0.9]
    div_traded[100, 0] = 0.3
    # provider (split-adjusted) basis = traded / cumulative splits after the bar
    after = np.ones((T, N))
    for j in range(N):
        cum = 1.0
        for i in range(T - 1, -1, -1):
            after[i, j] = cum
            cum *= split[i, j]
    adj_close, adj_open, adj_div = traded_close / after, traded_open / after, div_traded / after
    W = np.zeros((T, N))
    for t in range(5, T, 9):
        W[t:] = rng.dirichlet(np.ones(N)) * rng.uniform(0.6, 1.0)
    rf = np.r_[0.0, np.full(T - 1, 0.0004)]
    return idx, traded_open, traded_close, div_traded, split, adj_open, adj_close, adj_div, after, W, rf


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("fractional", [False, True])
def test_paper_equals_engine(seed, fractional):
    idx, t_open, t_close, t_div, split, a_open, a_close, a_div, after, W, rf = scenario(seed)
    T, N = t_close.shape
    syms = ["A", "B", "C"]
    s = Settings(commission=0.001, slippage=0.0007, fixed_fee=2.0, execution="next_open",
                 fractional_shares=fractional, rebalance_threshold=0.05 if seed % 2 else None)
    eng = run_engine(
        EngineInputs(idx, syms, a_open, a_close, W, rf, None, income=a_div, share_scale=1.0 / after),
        EngineSettings(initial_capital=100_000.0, commission=s.commission, slippage=s.slippage,
                       fixed_fee=s.fixed_fee, execution=ExecutionTiming.NEXT_OPEN, fractional_shares=fractional,
                       rebalance_threshold=s.rebalance_threshold, interest_on_cash=True))
    state = State(cash=100_000.0)
    equity, log = [], []
    for i, t in enumerate(idx):
        bars = {sym: {"open": t_open[i, j], "high": max(t_open[i, j], t_close[i, j]),
                      "low": min(t_open[i, j], t_close[i, j]), "close": t_close[i, j],
                      "dividend": t_div[i, j], "split": split[i, j]} for j, sym in enumerate(syms)}
        log += process_bar(state, t.isoformat(), bars, s, rf=rf[i])
        equity.append(state.equity())
        log += decide(state, t.isoformat(), dict(zip(syms, W[i], strict=True)), False, s)
    assert np.allclose(equity, eng.timeseries["equity"].to_numpy(), rtol=1e-10, atol=1e-6)
    fills = [e for e in log if e["type"] == "fill"]
    assert len(fills) == len(eng.orders)
    # real shares: after the split the paper holds twice the engine's adjusted units of A
    q_engine_traded = eng.quantities["A"].iloc[-1] * after[-1, 0]
    assert state.qty.get("A", 0.0) == pytest.approx(q_engine_traded, abs=1e-6)
    assert any(e["type"] == "split" for e in log) and any(e["type"] == "dividend" for e in log)


def test_manual_limit_and_day_expiry():
    s = Settings(commission=0.0, slippage=0.0)
    st = State(cash=10_000.0)
    bar = {"open": 10.0, "high": 10.5, "low": 9.5, "close": 10.2, "dividend": 0.0, "split": 1.0}
    process_bar(st, "2024-01-01", {"X": bar}, s)
    o, _ = new_order(st, "2024-01-01", "X", "manual", quantity=100, limit=9.0, tif="DAY")
    st.pending.append(o)
    ev = process_bar(st, "2024-01-02", {"X": bar}, s)                  # low 9.5 > 9.0: not reached
    assert any(e["type"] == "order_expired" for e in ev) and not st.pending
    o, _ = new_order(st, "2024-01-02", "X", "manual", quantity=100, limit=9.8, tif="GTC")
    st.pending.append(o)
    ev = process_bar(st, "2024-01-03", {"X": bar}, s)                  # reached: fills at the limit
    f = next(e for e in ev if e["type"] == "fill")
    assert f["fill_price"] == pytest.approx(9.8) and st.qty["X"] == 100
    o, _ = new_order(st, "2024-01-03", "X", "manual", quantity=-50, limit=10.3, tif="GTC")
    st.pending.append(o)
    ev = process_bar(st, "2024-01-04", {"X": {**bar, "open": 10.4}}, s)  # sell limit below the open
    assert next(e for e in ev if e["type"] == "fill")["fill_price"] == pytest.approx(10.4)


def test_orders_never_fill_on_their_decision_bar_and_cash_is_respected():
    s = Settings(commission=0.001, slippage=0.001)
    st = State(cash=1_000.0)
    bar = {"open": 100.0, "high": 101, "low": 99, "close": 100.0, "dividend": 0.0, "split": 1.0}
    process_bar(st, "2024-01-01", {"X": bar}, s)
    decide(st, "2024-01-01", {"X": 1.0}, False, s)
    assert st.pending and st.qty.get("X", 0) == 0
    o, _ = new_order(st, "2024-01-01", "X", "manual", quantity=50)       # far more than the cash
    st.pending.append(o)
    ev = process_bar(st, "2024-01-02", {"X": bar}, s)
    assert st.cash >= -1e-9 and st.qty["X"] <= 9
    assert any(e["type"] in ("order_rejected",) or (e["type"] == "fill" and e["cash_limited"]) for e in ev)


def test_state_round_trips_through_json():
    import json

    st = State(cash=5.0, qty={"A": 3.0}, last_close={"A": 2.0}, prev_target={"A": 0.5}, last_ts="2024-01-01")
    o, _ = new_order(st, "2024-01-01", "A", "manual", quantity=1)
    st.pending.append(o)
    again = State.from_dict(json.loads(json.dumps(st.to_dict())))
    assert again == st and again.equity() == pytest.approx(11.0)
