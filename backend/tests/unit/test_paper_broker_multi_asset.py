"""P7 - paper model multi_asset_v1: the paper broker (``process_bar_multi`` / ``decide_multi``) against the batch engine
(``run_engine``, the reference) on the same bars: futures (multiplier, daily variation margin in the contract currency
converted at the day's fixing, final settlement), bonds (executable bid/ask, coupons, redemption at maturity), listings in
another currency (prices / income converted like the engine), splits, shorts, leverage, maintenance margin / ruin.

The paper bars are the engine's arrays divided by the engine's share scale k (real units) - what
``services.paper._multi_bars`` does with the runner's arrays. Equity, cash, quantities and costs are compared bar by bar."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.engine import SLIPPAGE_SIDE_V1, EngineInputs, EngineSettings, run_engine
from lmf_quant.core.enums import ExecutionTiming
from lmf_quant.paper import broker as pb
from lmf_quant.paper.broker import Instrument, Settings, State, decide_multi, process_bar_multi
from lmf_quant.services.paper import replay_book

SYMS = ["EQ", "US", "BOND", "FUT"]
MULT = 50.0


def _after(split: np.ndarray) -> np.ndarray:
    """Cumulative split ratio AFTER each bar (provider basis = traded / after)."""
    T = len(split)
    out, cum = np.ones(T), 1.0
    for i in range(T - 1, -1, -1):
        out[i] = cum
        cum *= split[i]
    return out


def world(seed: int, T: int = 140):
    """Seeded synthetic world (nothing here is market data): BRL account; EQ (BRL stock, split + dividends), US (USD stock,
    split + dividends), BOND (BRL bond: bid/ask, coupons, matures inside the window), FUT (USD contract, multiplier 50,
    last trade inside the window on odd seeds)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=T, tz="UTC")
    fx_c = 5.0 * np.exp(np.cumsum(rng.normal(0, 0.006, T)))          # BRL per USD known at each close
    fx_o = np.r_[fx_c[0], fx_c[:-1]]                                  # the fixing known before the bar (fills at the open)
    N = len(SYMS)
    t_close, t_open = np.full((T, N), np.nan), np.full((T, N), np.nan)
    split, div_t = np.ones((T, N)), np.zeros((T, N))
    for j, start in ((0, 40.0), (1, 120.0)):
        c = start * np.exp(np.cumsum(rng.normal(0.0003, 0.02, T)))
        o = c * np.exp(rng.normal(0, 0.005, T))
        sb = int(rng.integers(30, T - 30))
        split[sb, j] = 2.0 if j == 0 else 3.0
        c[sb:] /= split[sb, j]
        o[sb:] /= split[sb, j]
        t_close[:, j], t_open[:, j] = c, o
        for d in rng.choice(np.arange(5, T - 1), 3, replace=False):
            div_t[d, j] = c[d] * 0.01
    mb = int(rng.integers(T // 2, T - 10))                            # bond maturity bar
    bond = 1000.0 * np.exp(np.cumsum(np.full(T, 0.0004) + rng.normal(0, 0.0005, T)))
    bond[mb + 1:] = np.nan
    t_close[:, 2] = bond
    t_open[:, 2] = bond
    for d in (mb // 3, 2 * mb // 3):
        div_t[d, 2] = 30.0
    ltd = int(rng.integers(T // 2, T - 5)) if seed % 2 else None      # futures last trade bar
    fut = 80.0 * np.exp(np.cumsum(rng.normal(0, 0.02, T)))
    fut_o = fut * np.exp(rng.normal(0, 0.006, T))
    if ltd is not None:
        fut[ltd + 1:] = np.nan
        fut_o[ltd + 1:] = np.nan
    t_close[:, 3], t_open[:, 3] = fut, fut_o
    W = np.zeros((T, N))
    for t in range(3, T, int(rng.integers(5, 12))):
        W[t:] = [rng.uniform(-0.3, 0.5), rng.uniform(-0.3, 0.5), rng.uniform(0.0, 0.4), rng.uniform(-1.0, 1.0)]
    rf = np.r_[0.0, np.full(T - 1, 0.0004)]
    fin = rf + np.r_[0.0, np.full(T - 1, 0.0002)]                     # risk-free + financing spread
    borrow = np.r_[0.0, np.full(T - 1, 0.0001)]
    return dict(idx=idx, fx_c=fx_c, fx_o=fx_o, t_close=t_close, t_open=t_open, split=split, div_t=div_t, mb=mb, ltd=ltd,
                W=W, rf=rf, fin=fin, borrow=borrow)


def engine_inputs(w: dict, execution: str, fractional: bool, fut_delisted: bool = True):
    """Engine arrays the runner would build (portfolio currency BRL, provider basis = traded / after)."""
    idx, T, N = w["idx"], len(w["idx"]), len(SYMS)
    after = np.column_stack([_after(w["split"][:, j]) for j in range(N)])
    loc_c, loc_o, loc_d = w["t_close"] / after, w["t_open"] / after, w["div_t"] / after
    fx_c, fx_o = w["fx_c"][:, None], w["fx_o"][:, None]
    usd = np.array([False, True, False, True])
    close = np.where(usd, loc_c * fx_c, loc_c)
    open_ = np.where(usd, loc_o * fx_o, loc_o)
    income = np.where(usd, loc_d * fx_c, loc_d)
    k = 1.0 / after                                                    # share scale = local adjusted / local traded
    k[:, 3] = 1.0                                                      # contracts
    bid, ask = np.full((T, N), np.nan), np.full((T, N), np.nan)
    bid[:, 2], ask[:, 2] = close[:, 2] - 1.5, close[:, 2] + 2.0        # executable quotes of the bond
    redemption = np.full(N, -1)
    redemption[2] = w["mb"]
    if w["ltd"] is not None and fut_delisted:     # the backtest converts only a contract recorded as delisted
        redemption[3] = w["ltd"]
    mult = np.array([1.0, 1.0, 1.0, MULT])
    marg = np.array([False, False, False, True])
    # the runner's arrays: the contract's fixings only on its own bars (NaN elsewhere; the engine forward-fills fx_close)
    has = np.isfinite(close[:, 3])
    fx_close = np.ones((T, N))
    fx_close[:, 3] = np.where(has, w["fx_c"], np.nan)
    fx_exec = np.ones((T, N))
    fx_exec[:, 3] = np.where(has, w["fx_o"] if execution == "next_open" else w["fx_c"], np.nan)
    inp = EngineInputs(idx, SYMS, open_, close, w["W"], w["rf"], None, bid=bid, ask=ask, income=income,
                       redemption=redemption, financing_per_bar=w["fin"], share_scale=None if fractional else k,
                       borrow_per_bar=w["borrow"], multiplier=mult, margined=marg, fx_close=fx_close, fx_exec=fx_exec)
    return inp, k


def paper_bars(w: dict, inp: EngineInputs, k: np.ndarray, i: int) -> dict[str, dict]:
    """``_multi_bars``: engine arrays / k, splits as traded, fx of the contract; a symbol without a bar is absent."""
    out = {}
    for j, s in enumerate(SYMS):
        c = inp.close[i, j]
        if not np.isfinite(c):
            continue
        b = {"open": inp.open[i, j] / k[i, j], "close": c / k[i, j], "dividend": inp.income[i, j] / k[i, j],
             "split": w["split"][i, j]}
        b["high"], b["low"] = max(b["open"], b["close"]), min(b["open"], b["close"])
        if s == "BOND":
            b["bid"], b["ask"] = inp.bid[i, j], inp.ask[i, j]
        if s == "FUT":
            b["fx_close"], b["fx_exec"] = inp.fx_close[i, j], inp.fx_exec[i, j]
        out[s] = {key: float(v) for key, v in b.items()}      # the service hands the broker Python floats
    return out


def instruments(w: dict, fut_delisted: bool = True) -> dict[str, Instrument]:
    out = {"EQ": Instrument(), "US": Instrument(),
           "BOND": Instrument(kind="fixed_income", redeem_on=w["idx"][w["mb"]].date().isoformat(), redeem_reason="maturity"),
           "FUT": Instrument(kind="future", multiplier=MULT, margined=True,
                             redeem_on=w["idx"][w["ltd"]].date().isoformat() if w["ltd"] is not None else None,
                             redeem_reason="last_trade_date", redeem_at="open" if fut_delisted else "close")}
    return out


def run_paper(w, inp, k, s: Settings, mm=None, stop_at=None, state=None, start=0, fut_delisted=True):
    state = state or State(cash=100_000.0)
    inst = instruments(w, fut_delisted)
    eq, cash, qty, log = [], [], [], []
    for i in range(start, len(w["idx"]) if stop_at is None else stop_at):
        t = w["idx"][i].isoformat()
        log += process_bar_multi(state, t, paper_bars(w, inp, k, i), s, inst, rf=float(w["rf"][i]),
                                 financing=float(w["fin"][i]), borrow=float(w["borrow"][i]))
        eq.append(state.equity())
        cash.append(state.cash)
        qty.append([state.qty.get(x, 0.0) for x in SYMS])
        log += decide_multi(state, t, dict(zip(SYMS, w["W"][i], strict=True)), False, s, maintenance_margin=mm)
    return state, np.array(eq), np.array(cash), np.array(qty), log


def settings(seed: int):
    rng = np.random.default_rng(1000 + seed)
    execution = "next_open" if seed % 3 else "next_close"
    fractional = bool(seed % 4 == 1)
    lev = float(rng.choice([1.0, 1.5, 2.5]))
    s = Settings(commission=0.0007, slippage=0.0009, fixed_fee=1.5, execution=execution, fractional_shares=fractional,
                 max_leverage=lev, rebalance_threshold=0.04 if seed % 5 == 2 else None, interest_on_cash=True,
                 short_rebate=0.3, slippage_side=pb.SIZED_SIDE_V1)
    mm = 0.6 if seed % 6 == 5 else None
    es = EngineSettings(initial_capital=100_000.0, commission=s.commission, slippage=s.slippage, fixed_fee=s.fixed_fee,
                        execution=ExecutionTiming(execution), fractional_shares=fractional, max_leverage=lev,
                        rebalance_threshold=s.rebalance_threshold, interest_on_cash=True, short_rebate=0.3,
                        maintenance_margin=mm, slippage_side=SLIPPAGE_SIDE_V1)
    return s, es, mm


def check_against_engine(w, s, es, mm, fut_delisted: bool, label):
    inp, k = engine_inputs(w, s.execution, s.fractional_shares, fut_delisted)
    eng = run_engine(inp, es)
    state, eq, cash, qty, log = run_paper(w, inp, k, s, mm, fut_delisted=fut_delisted)
    np.testing.assert_allclose(eq, eng.timeseries["equity"].to_numpy(), rtol=1e-9, atol=1e-6, err_msg=label)
    np.testing.assert_allclose(cash, eng.timeseries["cash"].to_numpy(), rtol=1e-9, atol=1e-6, err_msg=label)
    # real units: the engine holds provider-basis units (price = traded / after), the paper real ones: shares = engine
    # quantity x k (k = local adjusted / traded; 1 for the bond and the contracts) - quantity x price is the same value
    eq_q = eng.quantities[SYMS].to_numpy() * k
    if not fut_delisted and w["ltd"] is not None:
        # a contract the register does not record as delisted: the backtest never settles it - after its last trade date it
        # keeps a DEAD quantity (no bar, no margin, nothing in equity) that paper has settled to 0
        dead = eq_q[w["ltd"]:, 3]
        assert np.all(dead == dead[0]) and np.all(qty[w["ltd"]:, 3] == 0.0), label
        eq_q[w["ltd"]:, 3] = 0.0
    np.testing.assert_allclose(qty, eq_q, rtol=1e-9, atol=1e-7, err_msg=label)
    fills = [e for e in log if e["type"] == "fill"]
    assert len(fills) == len(eng.orders), label
    paid = sum(f["commission"] + f["slippage_cost"] for f in fills)
    assert paid == pytest.approx(float(eng.timeseries["trading_costs"].sum()), rel=1e-9, abs=1e-6)
    # every redemption of the engine is a redemption event of the paper (same bar, same amount)
    red_e = eng.events[eng.events["type"] == "redemption"]
    red_p = [e for e in log if e["type"] == "redemption" and (fut_delisted or e["symbol"] != "FUT")]
    assert [(e["symbol"], e["ts"]) for e in red_p] == [(r.symbol, r.ts.isoformat()) for r in red_e.itertuples()], label
    for e, r in zip(red_p, red_e.itertuples(), strict=True):
        if not e["margined"]:
            assert e["amount"] == pytest.approx(r.amount, rel=1e-9)
    halted = [e for e in log if e["type"] == "halted"]
    assert bool(halted) == any("Trading stopped" in x for x in eng.warnings), label
    # the event log alone rebuilds the book
    c, q = replay_book(100_000.0, ((e["type"], e) for e in log))
    assert c == pytest.approx(state.cash, rel=1e-12, abs=1e-6)
    assert all(abs(q.get(x, 0.0) - state.qty.get(x, 0.0)) < 1e-9 for x in SYMS)
    return eng, log


@pytest.mark.parametrize("seed", range(24))
def test_paper_multi_asset_equals_the_engine_on_random_worlds(seed):
    w = world(seed)
    s, es, mm = settings(seed)
    check_against_engine(w, s, es, mm, True, f"seed {seed}")


@pytest.mark.parametrize("seed", range(24))
def test_a_contract_not_recorded_as_delisted_reconciles_through_and_after_its_last_trade_date(seed):
    """audit H1: the backtest neither converts nor settles a contract without delisted_at; it FILLS orders pending into its last
    trade date. Paper fills them too, then settles the contract after that close: equity, cash, live positions, fills and costs
    agree on every bar (maintenance margin off - that combination is refused at creation, see the integration test)."""
    w = world(seed)
    s, es, _ = settings(seed)
    es = EngineSettings(**{**es.__dict__, "maintenance_margin": None})
    eng, log = check_against_engine(w, s, es, None, False, f"not delisted seed {seed}")
    if w["ltd"] is not None:
        ltd_ts = w["idx"][w["ltd"]].isoformat()
        red = [e for e in log if e["type"] == "redemption" and e["symbol"] == "FUT"]
        assert len(red) <= 1 and all(e["ts"] == ltd_ts and e["amount"] == 0.0 for e in red)


def test_the_random_worlds_exercise_every_mechanism():
    seen = set()
    for seed in range(24):
        w = world(seed)
        s, es, mm = settings(seed)
        inp, k = engine_inputs(w, s.execution, s.fractional_shares)
        _, _, _, _, log = run_paper(w, inp, k, s, mm)
        seen |= {e["type"] for e in log}
        seen |= {("short", sym) for e in log if e["type"] == "mark" for sym, v in e["positions"].items() if v < 0}
        seen |= {("redeemed", e["symbol"]) for e in log if e["type"] == "redemption"}
        seen |= {("leverage", True) for e in log if e["type"] == "mark" and e["cash"] < 0}
    assert {"coupon", "variation_margin", "redemption", "split", "dividend", "fill", "halted", "financing",
            "borrow_fee"} <= seen
    assert ("redeemed", "BOND") in seen and ("redeemed", "FUT") in seen
    assert {("short", "EQ"), ("short", "US"), ("short", "FUT"), ("leverage", True)} <= seen


def test_hand_world_futures_margin_in_another_currency():
    """One contract, multiplier 10, USD, account BRL, fractional, no costs. Target 50% decided at bar 0, filled at bar 1's
    open (101 USD x 5.0 = 505 BRL -> 50 000 / 5 050 = 9.900990099 contracts; basis 101 USD). Close 1: 102 USD at 5.0 ->
    +9.900990099 x 1 x 10 x 5.0 = +495.0495; close 2: 101 USD at 5.5 -> -544.5545; close 3: 105 USD at 5.5 -> +2 178.2178.
    Cash moves only by the margin (no notional), equity = cash."""
    idx = pd.bdate_range("2024-01-01", periods=4, tz="UTC")
    usd_close, usd_open = np.array([100.0, 102.0, 101.0, 105.0]), np.array([100.0, 101.0, 103.0, 104.0])
    fx_c, fx_x = np.array([5.0, 5.0, 5.5, 5.5]), np.array([5.0, 5.0, 5.0, 5.5])
    s = Settings(commission=0.0, slippage=0.0, fractional_shares=True, max_leverage=2.0, interest_on_cash=False,
                 slippage_side=pb.SIZED_SIDE_V1)
    inst = {"F": Instrument(kind="future", multiplier=10.0, margined=True)}
    st = State(cash=100_000.0)
    cash = []
    for i, t in enumerate(idx):
        b = {"open": usd_open[i] * fx_x[i], "close": usd_close[i] * fx_c[i], "high": 1e9, "low": 0.0, "dividend": 0.0,
             "split": 1.0, "fx_close": fx_c[i], "fx_exec": fx_x[i]}
        ev = process_bar_multi(st, t.isoformat(), {"F": b}, s, inst)
        cash.append(st.cash)
        assert st.equity() == st.cash                      # a future adds nothing beyond its settled margin
        decide_multi(st, t.isoformat(), {"F": 0.5}, False, s)
        if i == 1:
            f = next(e for e in ev if e["type"] == "fill")
            assert f["quantity"] == pytest.approx(50_000 / 5_050) and f["margined"] and f["multiplier"] == 10.0
            assert st.basis["F"] == pytest.approx(102.0)    # re-based at the close settlement
    n = 50_000 / 5_050
    expected = [100_000.0, 100_000.0 + n * 10 * 5.0, 100_000.0 + n * 10 * 5.0 - n * 10 * 5.5,
                100_000.0 + n * 10 * 5.0 - n * 10 * 5.5 + n * 4 * 10 * 5.5]
    assert cash == pytest.approx(expected, rel=1e-12)
    assert expected[1] - expected[0] == pytest.approx(495.0495, abs=1e-4)
    assert expected[2] - expected[1] == pytest.approx(-544.5545, abs=1e-4)
    assert expected[3] - expected[2] == pytest.approx(2178.2178, abs=1e-4)
    # the same world through the engine
    eng = run_engine(EngineInputs(idx, ["F"], (usd_open * fx_x)[:, None], (usd_close * fx_c)[:, None],
                                  np.full((4, 1), 0.5), None, None, multiplier=np.array([10.0]),
                                  margined=np.array([True]), fx_close=fx_c[:, None], fx_exec=fx_x[:, None]),
                     EngineSettings(initial_capital=100_000.0, commission=0.0, slippage=0.0, fractional_shares=True,
                                    max_leverage=2.0, slippage_side=SLIPPAGE_SIDE_V1))
    assert eng.timeseries["cash"].to_numpy() == pytest.approx(expected, rel=1e-12)


def test_hand_world_bond_quotes_coupon_and_redemption():
    """Tesouro-like bond: buy at the ask (PU Compra) 1 003 on bar 1 -> 30 000 / 1 003 = 29.910269 bonds; coupon 30 per bond
    on bar 2 (cash +897.31); redemption at maturity (bar 3) at its close 1 005 -> cash += 29.910269 x 1 005; the order
    decided at bar 2 for bar 3 is cancelled by the redemption; nothing is traded afterwards."""
    idx = pd.bdate_range("2024-01-01", periods=5, tz="UTC")
    close = [1000.0, 1001.0, 1002.0, 1005.0]
    s = Settings(commission=0.0, slippage=0.0, fractional_shares=True, interest_on_cash=False, slippage_side=pb.SIZED_SIDE_V1)
    inst = {"B": Instrument(kind="fixed_income", redeem_on=idx[3].date().isoformat(), redeem_reason="maturity")}
    st = State(cash=100_000.0)
    log = []
    targets = [0.3, 0.3, 0.5, 0.5, 0.7]                    # the target moves again after the maturity
    for i, t in enumerate(idx):
        bars = {} if i == 4 else {"B": {"open": close[i], "close": close[i], "high": close[i], "low": close[i],
                                        "dividend": 30.0 if i == 2 else 0.0, "split": 1.0, "bid": close[i] - 2,
                                        "ask": close[i] + 2}}
        log += process_bar_multi(st, t.isoformat(), bars, s, inst)
        log += decide_multi(st, t.isoformat(), {"B": targets[i]}, False, s)
    n = 30_000 / 1_003
    fill = next(e for e in log if e["type"] == "fill")
    assert fill["ref_price"] == 1003.0 and fill["quantity"] == pytest.approx(n)
    cp = next(e for e in log if e["type"] == "coupon")
    assert cp["amount"] == pytest.approx(30.0 * n) and cp["per_unit"] == 30.0
    red = next(e for e in log if e["type"] == "redemption")
    assert red["reason"] == "maturity" and red["amount"] == pytest.approx(n * 1005.0) and red["cancelled_orders"]
    assert any(e["type"] == "order_cancelled" and e["reason"] == "redeemed" for e in log)
    assert st.cash == pytest.approx(100_000.0 - 30_000.0 + 30.0 * n + n * 1005.0)
    assert st.qty["B"] == 0.0 and "B" in st.redeemed and not st.pending
    assert sum(1 for e in log if e["type"] == "fill") == 1     # never traded after its maturity
    assert not any(e["type"] == "order_created" and e["ts"] >= red["ts"] for e in log)    # nor ordered


def test_restart_mid_history_gives_the_same_state_and_log():
    """An account advanced in two steps (its state saved as JSON in between) = advanced at once."""
    for seed in (1, 3, 5, 8):
        w = world(seed)
        s, es, mm = settings(seed)
        inp, k = engine_inputs(w, s.execution, s.fractional_shares)
        full_state, eq_full, _, _, log_full = run_paper(w, inp, k, s, mm)
        cut = int(np.random.default_rng(seed).integers(20, len(w["idx"]) - 20))
        st1, eq1, _, _, log1 = run_paper(w, inp, k, s, mm, stop_at=cut)
        saved = State.from_dict(json.loads(json.dumps(st1.to_dict())))
        st2, eq2, _, _, log2 = run_paper(w, inp, k, s, mm, state=saved, start=cut)
        assert json.dumps(log1 + log2, sort_keys=True) == json.dumps(log_full, sort_keys=True), seed
        assert st2.to_dict() == full_state.to_dict()
        assert np.array_equal(np.r_[eq1, eq2], eq_full)


def test_an_equity_v0_state_keeps_its_saved_form():
    """The P7 fields never appear in the state of an account that does not use them (equity_v0 states byte for byte)."""
    st = State(cash=5.0, qty={"A": 3.0}, last_close={"A": 2.0}, prev_target={"A": 0.5}, last_ts="2024-01-01")
    assert set(st.to_dict()) == {"cash", "qty", "last_close", "prev_target", "pending", "last_ts", "next_order"}
    assert st.equity() == pytest.approx(11.0) and st.exposure("A") == st.market_value("A") == 6.0
    fut = State(cash=5.0, qty={"F": 2.0}, last_close={"F": 10.0}, futures={"F": 50.0}, basis={"F": 10.0})
    assert fut.equity() == 5.0 and fut.exposure("F") == 1000.0 and fut.market_value("F") == 0.0
    assert State.from_dict(json.loads(json.dumps(fut.to_dict()))) == fut


def test_halt_liquidates_with_forced_orders_and_stops_deciding():
    """Leveraged long future that crashes: below the maintenance margin at a close -> ``halted``; the next bar closes the
    position with a forced order (never cut to cash); no decision afterwards (the engine's rule)."""
    idx = pd.bdate_range("2024-01-01", periods=8, tz="UTC")
    px = np.array([100.0, 100.0, 99.0, 80.0, 60.0, 61.0, 62.0, 63.0])
    s = Settings(commission=0.001, slippage=0.0, fractional_shares=False, max_leverage=3.0, interest_on_cash=False,
                 slippage_side=pb.SIZED_SIDE_V1)
    inst = {"F": Instrument(kind="future", multiplier=100.0, margined=True)}
    st = State(cash=100_000.0)
    log, eq = [], []
    for i, t in enumerate(idx):
        b = {"open": px[i], "close": px[i], "high": px[i], "low": px[i], "dividend": 0.0, "split": 1.0}
        log += process_bar_multi(st, t.isoformat(), {"F": b}, s, inst)
        eq.append(st.equity())
        log += decide_multi(st, t.isoformat(), {"F": 2.5}, False, s, maintenance_margin=0.25)
    h = [e for e in log if e["type"] == "halted"]
    assert len(h) == 1 and "maintenance margin" in h[0]["reason"]
    forced = [e for e in log if e["type"] == "fill" and e["forced"]]
    assert len(forced) == 1 and st.qty["F"] == 0.0
    assert not any(e["type"] == "decision" and e["ts"] > h[0]["ts"] for e in log)
    eng = run_engine(EngineInputs(idx, ["F"], px[:, None], px[:, None], np.full((8, 1), 2.5), None, None,
                                  multiplier=np.array([100.0]), margined=np.array([True])),
                     EngineSettings(initial_capital=100_000.0, commission=0.001, slippage=0.0, max_leverage=3.0,
                                    maintenance_margin=0.25, slippage_side=SLIPPAGE_SIDE_V1))
    assert eq == pytest.approx(eng.timeseries["equity"].to_numpy().tolist(), rel=1e-12)
    assert any("Trading stopped" in x for x in eng.warnings)


def test_a_futures_gap_smaller_than_one_contract_creates_no_order():
    """Sizing on price x multiplier (the engine's ``order_qty(target, mark x mult)``): on a scheduled rebalance the gap to target
    is 1 500 = 0.14 of a contract's notional (above MIN_REBALANCE of equity): NO order - sized per unit of price it would be one."""
    s = Settings(commission=0.0, slippage=0.0, fractional_shares=False, max_leverage=2.0, interest_on_cash=False,
                 slippage_side=pb.SIZED_SIDE_V1)
    inst = {"F": Instrument(kind="future", multiplier=100.0, margined=True)}
    st = State(cash=100_000.0)
    bar = {"open": 100.0, "close": 100.0, "high": 100.0, "low": 100.0, "dividend": 0.0, "split": 1.0}
    process_bar_multi(st, "2024-01-01", {"F": bar}, s, inst)
    decide_multi(st, "2024-01-01", {"F": 0.5}, False, s)                       # 50 000 / (100 x 100) = 5 contracts
    process_bar_multi(st, "2024-01-02", {"F": bar}, s, inst)
    process_bar_multi(st, "2024-01-03", {"F": {**bar, "close": 106.0}}, s, inst)   # +3 000 margin; exposure 53 000
    assert st.qty["F"] == 5.0 and st.equity() == 103_000.0
    ev = decide_multi(st, "2024-01-03", {"F": 0.5}, True, s)                  # target 51 500: gap 0.14 contract
    assert not any(e["type"] == "order_created" for e in ev) and not st.pending


def test_hand_world_order_pending_into_the_last_trade_date_is_filled_then_settled():
    """audit H1 (hand world): contract x10, not recorded as delisted, LTD = bar 3. The target changes at bar 2 (0.5 -> 0.8): the
    order is FILLED at bar 3's open like the backtest, the close settles the margin, then the contract is settled (amount 0)."""
    idx = pd.bdate_range("2024-01-01", periods=6, tz="UTC")
    px = np.array([100.0, 100.0, 102.0, 104.0, np.nan, np.nan])
    s = Settings(commission=0.0, slippage=0.0, fractional_shares=True, max_leverage=2.0, interest_on_cash=False,
                 slippage_side=pb.SIZED_SIDE_V1)
    inst = {"F": Instrument(kind="future", multiplier=10.0, margined=True, redeem_on=idx[3].date().isoformat(),
                            redeem_reason="last_trade_date", redeem_at="close")}
    w_ = np.array([0.5, 0.5, 0.8, 0.8, 0.8, 0.8])
    st, log, eq = State(cash=100_000.0), [], []
    for i, t_ in enumerate(idx):
        bars = {} if not np.isfinite(px[i]) else {"F": {"open": px[i], "close": px[i], "high": px[i], "low": px[i],
                                                        "dividend": 0.0, "split": 1.0}}
        log += process_bar_multi(st, t_.isoformat(), bars, s, inst)
        eq.append(st.equity())
        log += decide_multi(st, t_.isoformat(), {"F": w_[i]}, False, s)
    fills = [e for e in log if e["type"] == "fill"]
    assert [f["ts"][:10] for f in fills] == ["2024-01-02", "2024-01-04"]
    red = next(e for e in log if e["type"] == "redemption")
    assert red["ts"][:10] == "2024-01-04" and red["amount"] == 0.0 and not red["stale_price"] and st.qty["F"] == 0.0
    eng = run_engine(EngineInputs(idx, ["F"], px[:, None], px[:, None], w_[:, None], None, None,
                                  multiplier=np.array([10.0]), margined=np.array([True])),
                     EngineSettings(initial_capital=100_000.0, commission=0.0, slippage=0.0, fractional_shares=True,
                                    max_leverage=2.0, slippage_side=SLIPPAGE_SIDE_V1))
    assert len(eng.orders) == 2 and eq == pytest.approx(eng.timeseries["equity"].to_numpy().tolist(), rel=1e-12)
    assert eng.quantities["F"].iloc[-1] != 0.0          # the backtest's dead quantity (never settled)


@pytest.mark.parametrize("delisted", [False, True])
def test_a_contract_without_a_bar_on_its_last_trade_date_never_blocks_the_account(delisted):
    """audit M3: the contract has no bar on its LTD while the other asset trades. Paper settles it on that bar at its last close
    (``stale_price``, no further margin) and goes on. Not recorded as delisted, the backtest keeps it marked at that close:
    equity and cash identical. Recorded as delisted, the backtest converts it at the START of its last bar instead (an order
    pending into that bar is cancelled there and filled here: documented difference) - without such an order: identical."""
    w = world(3)                                      # odd seed: the contract has a last trade bar
    ltd = w["ltd"]
    w["t_close"][ltd, 3] = w["t_open"][ltd, 3] = np.nan
    w["W"][ltd - 3:, 3] = w["W"][ltd - 3, 3]          # no target change around the end: nothing pending into it
    s, es, _ = settings(3)
    es = EngineSettings(**{**es.__dict__, "maintenance_margin": None})
    inp, k = engine_inputs(w, s.execution, s.fractional_shares, fut_delisted=False)
    if delisted:
        inp.redemption[3] = ltd - 1                     # the engine: last data bar of a delisted listing
    eng = run_engine(inp, es)
    inst = instruments(w, fut_delisted=delisted)
    st, eq, log = State(cash=100_000.0), [], []
    for i in range(len(w["idx"])):
        t_ = w["idx"][i].isoformat()
        log += process_bar_multi(st, t_, paper_bars(w, inp, k, i), s, inst, rf=float(w["rf"][i]),
                                 financing=float(w["fin"][i]), borrow=float(w["borrow"][i]))
        eq.append(st.equity())
        log += decide_multi(st, t_, dict(zip(SYMS, w["W"][i], strict=True)), False, s)
    red = [e for e in log if e["type"] == "redemption" and e["symbol"] == "FUT"]
    assert len(red) == 1 and red[0]["ts"] == w["idx"][ltd].isoformat() and red[0]["stale_price"] and red[0]["amount"] == 0.0
    np.testing.assert_allclose(eq, eng.timeseries["equity"].to_numpy(), rtol=1e-9)


def test_a_bond_maturing_on_a_non_session_day_is_flagged_and_not_orderable():
    """audit M4: maturity 2026-08-15 (a Saturday). Like the backtest (runner._redemptions: exact date, warning
    redemption_missing) it is not redeemed; paper now SAYS so (``redemption_missing``), keeps the position marked, never orders
    it again and refuses manual orders (``paper_matured``). Equity = engine (no redemption there either)."""
    days = pd.bdate_range("2026-08-10", "2026-08-21", tz="UTC")
    inst = {"B": Instrument(kind="fixed_income", redeem_on="2026-08-15", redeem_reason="maturity")}
    s = Settings(commission=0.0, slippage=0.0, fractional_shares=True, interest_on_cash=False, slippage_side=pb.SIZED_SIDE_V1)
    px = 4000.0 + np.arange(len(days), dtype=float)
    targets = np.where(np.arange(len(days)) < 7, 0.5, 0.7)
    st, log, eq = State(cash=100_000.0), [], []
    for i, t_ in enumerate(days):
        log += process_bar_multi(st, t_.isoformat(), {"B": {"open": px[i], "close": px[i], "high": px[i], "low": px[i],
                                                             "dividend": 0.0, "split": 1.0}}, s, inst)
        eq.append(st.equity())
        log += decide_multi(st, t_.isoformat(), {"B": float(targets[i])}, False, s)
    miss = [e for e in log if e["type"] == "redemption_missing"]
    assert len(miss) == 1 and miss[0]["ts"][:10] == "2026-08-17" and miss[0]["maturity"] == "2026-08-15"
    assert st.matured == {"B": "2026-08-15"} and st.qty["B"] > 0 and not st.redeemed
    assert not any(e["type"] == "order_created" and e["ts"] >= miss[0]["ts"] for e in log)
    assert pb.manual_order_refusal(st, "B", 1.0, s).startswith("paper_matured")
    assert "matured" in st.to_dict() and State.from_dict(json.loads(json.dumps(st.to_dict()))) == st
    eng = run_engine(EngineInputs(days, ["B"], px[:, None], px[:, None], targets[:, None], None, None),
                     EngineSettings(initial_capital=100_000.0, commission=0.0, slippage=0.0, fractional_shares=True,
                                    slippage_side=SLIPPAGE_SIDE_V1))
    # the engine keeps deciding the matured bond; its orders after the maturity only fill on bars it still has - here the
    # bond still has bars in this synthetic world, so compare up to the maturity (the real bond has no bar after it)
    assert eq[:5] == pytest.approx(eng.timeseries["equity"].to_numpy()[:5].tolist(), rel=1e-12)


def test_manual_futures_orders_obey_leverage_and_whole_units():
    """audit M5: max_leverage 1, whole units, 100 000 of equity, contract x100 at 100 (10 000 of notional each): a manual buy
    of 5 000 contracts is CUT to 9 (gross exposure <= 1 x equity after its commission), 0.5 contract is refused before it is logged, an equity buy
    of 5 000 shares at 100 is cut to the cash (999); a second buy of the contract is rejected (no room left)."""
    s = Settings(commission=0.0005, slippage=0.0, fractional_shares=False, max_leverage=1.0, interest_on_cash=False,
                 slippage_side=pb.SIZED_SIDE_V1)
    inst = {"F": Instrument(kind="future", multiplier=100.0, margined=True), "E": Instrument()}
    b = {"open": 100.0, "close": 100.0, "high": 100.0, "low": 100.0, "dividend": 0.0, "split": 1.0}
    st = State(cash=100_000.0)
    process_bar_multi(st, "2024-01-01T00:00:00+00:00", {"F": dict(b)}, s, inst)
    assert pb.manual_order_refusal(st, "F", 0.5, s).startswith(pb.MANUAL_FRACTION_CODE)
    assert pb.manual_order_refusal(st, "F", 5000.0, s) is None
    o, _ = pb.new_order(st, st.last_ts, "F", "manual", quantity=5000.0)
    st.pending.append(o)
    ev = process_bar_multi(st, "2024-01-02T00:00:00+00:00", {"F": dict(b)}, s, inst)
    f = next(e for e in ev if e["type"] == "fill")
    assert f["quantity"] == 9.0 and f["cash_limited"]["reason"] == "max_leverage" and st.qty["F"] == 9.0
    assert sum(abs(st.exposure(k)) for k in st.qty) <= 1.0 * st.equity() + 1e-6
    o, _ = pb.new_order(st, st.last_ts, "F", "manual", quantity=3.0)     # room left: < 1 contract
    st.pending.append(o)
    ev = process_bar_multi(st, "2024-01-03T00:00:00+00:00", {"F": dict(b)}, s, inst)
    assert any(e["type"] == "order_rejected" and e["reason"].startswith(pb.MANUAL_LEVERAGE_CODE) for e in ev)
    st2 = State(cash=100_000.0)
    process_bar_multi(st2, "2024-01-01T00:00:00+00:00", {"E": dict(b)}, s, inst)
    o, _ = pb.new_order(st2, st2.last_ts, "E", "manual", quantity=5000.0)
    st2.pending.append(o)
    ev = process_bar_multi(st2, "2024-01-02T00:00:00+00:00", {"E": dict(b)}, s, inst)
    assert next(e for e in ev if e["type"] == "fill")["quantity"] == 999.0


def test_a_halted_account_refuses_new_orders():
    st = State(cash=1.0, halted={"ts": "2024-01-05T00:00:00+00:00", "reason": "ruin"})
    s = Settings(commission=0.0, slippage=0.0)
    assert pb.manual_order_refusal(st, "X", 1.0, s).startswith("paper_halted")


def test_a_payment_plan_is_followed_for_a_listing_of_fixed_income_kind():
    """audit L2: a listing of kind fixed_income for which the service supplies a payment plan (the engine treats it as a
    listing, not as a bond) is paid on the plan, as the engine does - not as an immediate coupon."""
    idx = pd.bdate_range("2024-01-01", periods=8, tz="UTC")
    inc = np.zeros(8)
    inc[3] = 2.0
    s = Settings(commission=0.0, slippage=0.0, fractional_shares=True, interest_on_cash=True, ledger_accounting=True,
                 slippage_side=pb.SIZED_SIDE_V1)
    st, cash = State(cash=100_000.0), []
    for i, t_ in enumerate(idx):
        b = {"open": 100.0, "close": 100.0, "high": 100.0, "low": 100.0, "dividend": inc[i], "split": 1.0}
        if i == 3:
            b["dividend_pay"] = [[1.0, idx[6].date().isoformat()]]
        process_bar_multi(st, t_.isoformat(), {"X": b}, s, {"X": Instrument(kind="fixed_income")}, rf=0.001)
        cash.append(st.cash)
        decide_multi(st, t_.isoformat(), {"X": 0.5}, False, s)
    eng = run_engine(EngineInputs(idx, ["X"], np.full((8, 1), 100.0), np.full((8, 1), 100.0), np.full((8, 1), 0.5),
                                  np.full(8, 0.001), None, income=inc[:, None], income_settlement={(3, 0): [(1.0, 6)]}),
                     EngineSettings(initial_capital=100_000.0, commission=0.0, slippage=0.0, fractional_shares=True,
                                    interest_on_cash=True, slippage_side=SLIPPAGE_SIDE_V1))
    assert cash == pytest.approx(eng.timeseries["cash"].to_numpy().tolist(), rel=1e-12)
    assert st.equity() == pytest.approx(float(eng.timeseries["equity"].iloc[-1]), rel=1e-12)


def test_bands_with_an_instrument_redeemable_later_are_detected():
    """audit L1: the advance flags (once) drift bands + an instrument still to be redeemed (terms registered after creation)."""
    from lmf_quant.backtest.config import BacktestConfig
    from lmf_quant.services.paper import bands_redeemable_conflict

    base = dict(assets=["A", "B"], strategy="BUY_AND_HOLD", parameters={}, start_date="2024-01-02", end_date="2024-12-30",
                price_adjustment="cash_income", initial_capital=100_000, commission=0.0, slippage=0.0)
    banded = BacktestConfig(**base, portfolio={"method": "equal_weight", "rebalance": "M", "drift_band": {"relative": 0.2}})
    plain = BacktestConfig(**base, portfolio={"method": "equal_weight", "rebalance": "M"})
    inst = {"A": Instrument(), "B": Instrument(kind="fixed_income", redeem_on="2024-08-15", redeem_reason="maturity")}
    assert bands_redeemable_conflict(banded, inst, State(cash=1.0)) == ["B"]
    assert bands_redeemable_conflict(plain, inst, State(cash=1.0)) == []
    assert bands_redeemable_conflict(banded, inst, State(cash=1.0, redeemed={"B": "2024-08-15"})) == []
