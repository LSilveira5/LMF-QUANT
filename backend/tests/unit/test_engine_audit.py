"""Engine audit: invariants re-derived independently of the engine's internals, on random
scenarios that combine every feature (longs/shorts, leverage, slippage, commission, fixed fee,
bid/ask quotes, cash income, redemption, missing bars, interest on cash).

1. Cash conservation, bar by bar: cash_t = cash_{t-1} + carry_t + income_t + redemptions_t
   - sum over fills at t of (delta x fill + commission), where carry is: rf on positive cash net
   of short collateral (collateral earns rebate x rf), financing on negative cash, borrow fee on
   the short market value at the previous close.
2. Mark-to-market: equity_t = cash_t + sum_j qty_{t,j} x last known close_{t,j}.
3. P&L attribution: sum of trade P&L (closed + open, marked) + income + interest = equity_T - C_0.
4. Causality: every fill happens on a bar strictly after its decision bar, at that bar's
   open (or its ask/bid when quoted), moved against the trader by the slippage.
"""

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.engine import EngineInputs, EngineSettings, run_engine
from lmf_quant.core.enums import ExecutionTiming


def scenario(seed: int):
    rng = np.random.default_rng(seed)
    T, N = 120, 3
    idx = pd.bdate_range("2024-01-01", periods=T, tz="UTC")
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.005, (T, N)))
    miss = rng.random((T, N)) < 0.05
    miss[0] = False
    close[miss] = np.nan
    open_[miss] = np.nan
    W = np.zeros((T, N))
    for t in range(0, T, 7):
        W[t:] = rng.uniform(-0.6, 0.9, N)
    bid = np.full((T, N), np.nan)
    ask = np.full((T, N), np.nan)
    bid[:, 2] = open_[:, 2] * 0.995    # asset 2 has executable quotes
    ask[:, 2] = open_[:, 2] * 1.005
    income = np.zeros((T, N))
    income[40, 0] = 0.8
    income[80, 1] = 1.1
    redemption = np.array([-1, -1, 100])
    close[100, 2], open_[100, 2] = 60.0, 60.0
    rf = np.r_[0.0, np.full(T - 1, 0.0004)]
    fin = rf + 0.0002
    borrow = np.r_[0.0, np.full(T - 1, 0.0001)]
    inp = EngineInputs(idx, ["A", "B", "C"], open_, close, W, rf, None, bid=bid, ask=ask, income=income,
                       redemption=redemption, financing_per_bar=fin, borrow_per_bar=borrow)
    st = EngineSettings(initial_capital=100_000.0, commission=0.001, slippage=0.0007, fixed_fee=2.5,
                        execution=ExecutionTiming.NEXT_OPEN, fractional_shares=bool(seed % 2),
                        max_leverage=1.5 if seed % 3 == 0 else 1.0, interest_on_cash=True,
                        short_rebate=0.5 if seed % 2 else 0.0, maintenance_margin=0.3 if seed % 4 == 0 else None)
    return inp, st


@pytest.mark.parametrize("seed", range(12))
def test_cash_mark_to_market_and_pnl_attribution(seed):
    inp, st = scenario(seed)
    r = run_engine(inp, st)
    ts, orders, ev = r.timeseries, r.orders, r.events
    T = len(inp.index)

    # 1. cash conservation, re-derived bar by bar
    cash, carry_total = st.initial_capital, 0.0
    mark_all = pd.DataFrame(inp.close, index=inp.index).ffill().fillna(0.0).to_numpy()
    for i, t in enumerate(inp.index):
        if i > 0:
            val = r.quantities.iloc[i - 1].to_numpy() * mark_all[i - 1]
            short_mv = -val[val < 0].sum()
            carry = -short_mv * inp.borrow_per_bar[i]
            if cash > 0:
                coll = min(cash, short_mv)
                carry += (cash - coll) * inp.rf_per_bar[i] + coll * inp.rf_per_bar[i] * st.short_rebate
            elif cash < 0:
                carry += cash * inp.financing_per_bar[i]
            carry_total += carry
            cash += carry
        e = ev[ev["ts"] == t]
        cash += e["amount"].sum()
        o = orders[orders["exec_ts"] == t]
        signed = np.where(o["side"] == "buy", 1.0, -1.0) * o["quantity"]
        cash -= float((signed * o["fill_price"]).sum() + o["commission"].sum())
        assert ts["cash"].iloc[i] == pytest.approx(cash, rel=1e-9, abs=1e-6)

    # 2. mark to market with the last known close
    mark = pd.DataFrame(inp.close, index=inp.index).ffill().fillna(0.0).to_numpy()
    eq = ts["cash"].to_numpy() + (r.quantities.to_numpy() * mark).sum(axis=1)
    assert np.allclose(ts["equity"].to_numpy(), eq, rtol=1e-12)

    # 3. P&L attribution: trades (incl. costs and redemption) + income + interest
    income = ev.loc[ev["type"] == "income", "amount"].sum()
    carry_engine = ts[["interest", "financing", "borrow_fee"]].sum().sum()
    assert carry_engine == pytest.approx(carry_total, rel=1e-9, abs=1e-6)
    assert r.trades["pnl"].sum() + income + carry_total == pytest.approx(ts["equity"].iloc[-1] - st.initial_capital,
                                                                            rel=1e-9, abs=1e-6)

    # 4. causality and fill prices
    pos = {t: k for k, t in enumerate(inp.index)}
    for o in orders.itertuples():
        i, j = pos[o.exec_ts], inp.symbols.index(o.symbol)
        assert pos[o.exec_ts] > pos[o.signal_ts]
        halt = next((w for w in r.warnings if w.startswith("Trading stopped")), None)
        if halt:  # after a margin call only liquidations happen
            stop = pd.Timestamp(halt.split(" at ")[1][:10], tz="UTC")
            if o.signal_ts.normalize() >= stop:
                assert r.quantities.iloc[i, j] == pytest.approx(0.0, abs=1e-9)
        side = 1 if o.side == "buy" else -1
        quote = (inp.ask if side > 0 else inp.bid)[i, j]
        ref = quote if np.isfinite(quote) else inp.open[i, j]
        assert o.ref_price == pytest.approx(ref) and o.fill_price == pytest.approx(ref * (1 + side * st.slippage))
        assert i != inp.redemption[j] and not (0 <= inp.redemption[j] < i)   # nothing trades on/after maturity

    # income is paid on the position held at the previous close (shorts pay)
    for e in ev[ev["type"] == "income"].itertuples():
        i, j = pos[e.ts], inp.symbols.index(e.symbol)
        assert e.quantity == pytest.approx(r.quantities.iloc[i - 1, j])
        assert e.amount == pytest.approx(r.quantities.iloc[i - 1, j] * inp.income[i, j])
    assert T > 0


def test_long_only_never_spends_cash_it_does_not_have():
    for seed in range(1, 12, 3):  # max_leverage = 1
        inp, st = scenario(seed)
        r = run_engine(inp, st)
        assert (r.timeseries["cash"] > -1e-6).all()


def _flat(T=6, price=100.0, w=1.0):
    idx = pd.bdate_range("2024-01-01", periods=T, tz="UTC")
    px = np.full((T, 1), price)
    return idx, px, np.full((T, 1), w)


def test_leverage_pays_financing_hand_computed():
    idx, px, W = _flat(w=2.0)
    rf = np.r_[0.0, np.full(5, 0.001)]
    fin = rf + 0.0005
    r = run_engine(EngineInputs(idx, ["A"], px, px, W, rf, financing_per_bar=fin),
                   EngineSettings(1000.0, 0.0, 0.0, fractional_shares=True, max_leverage=2.0, interest_on_cash=True))
    # bar 1: cash 1000 earns rf, then buys 2000 of A (target = 2 x equity of bar 0) -> cash -999;
    # from bar 2 on the debt compounds at rf + spread
    expected_cash = (1000.0 * 1.001 - 2000.0) * (1 + 0.0015) ** 4
    assert r.timeseries["cash"].iloc[-1] == pytest.approx(expected_cash)
    assert r.timeseries["financing"].sum() == pytest.approx(expected_cash + 999.0)
    assert r.timeseries["equity"].iloc[-1] == pytest.approx(2000.0 + expected_cash)
    assert any("financing" in w for w in r.warnings)


def test_short_proceeds_are_collateral_and_pay_borrow_hand_computed():
    idx, px, W = _flat(w=-1.0)
    rf = np.r_[0.0, np.full(5, 0.001)]
    borrow = np.r_[0.0, np.full(5, 0.0002)]
    st = EngineSettings(1000.0, 0.0, 0.0, fractional_shares=True, interest_on_cash=True, short_rebate=0.25)
    r = run_engine(EngineInputs(idx, ["A"], px, px, W, rf, borrow_per_bar=borrow), st)
    # bar 1: own cash earns rf, then the short (sized on equity of bar 0) adds 1000 of proceeds;
    # from bar 2: own cash earns rf, the collateral earns 25% of rf, the short pays the borrow fee
    cash = 1000.0 * 1.001 + 1000.0
    for _ in range(4):
        own, coll = cash - 1000.0, 1000.0
        cash += own * 0.001 + coll * 0.001 * 0.25 - 1000.0 * 0.0002
    assert r.timeseries["cash"].iloc[-1] == pytest.approx(cash)
    assert r.timeseries["borrow_fee"].sum() == pytest.approx(-4 * 1000.0 * 0.0002)


def test_margin_call_liquidates_and_stops_trading():
    idx = pd.bdate_range("2024-01-01", periods=8, tz="UTC")
    px = np.array([100, 100, 100, 80, 70, 90, 120, 130], float)[:, None]
    W = np.full((8, 1), 2.0)
    r = run_engine(EngineInputs(idx, ["A"], px, px, W),
                   EngineSettings(1000.0, 0.0, 0.0, fractional_shares=True, max_leverage=2.0, maintenance_margin=0.3))
    # bar 3: position 20 x 80 = 1600, equity 600 >= 480 ok; bar 4: 1400, equity 400 < 420 -> liquidate at bar 5
    assert r.quantities["A"].iloc[5:].eq(0).all()
    assert r.orders.iloc[-1]["exec_ts"] == idx[5] and r.orders.iloc[-1]["side"] == "sell"
    assert len(r.orders) == 2 and any("maintenance margin" in w for w in r.warnings)
    assert r.timeseries["equity"].iloc[-1] == pytest.approx(1000 - 20 * 100 + 20 * 90)


def test_ruin_liquidates_even_without_margin_setting():
    idx = pd.bdate_range("2024-01-01", periods=6, tz="UTC")
    px = np.array([100, 100, 100, 40, 45, 200], float)[:, None]
    r = run_engine(EngineInputs(idx, ["A"], px, px, np.full((6, 1), 2.0)),
                   EngineSettings(1000.0, 0.0, 0.0, fractional_shares=True, max_leverage=2.0))
    assert r.quantities["A"].iloc[4:].eq(0).all() and any("ruin" in w for w in r.warnings)


def test_whole_shares_are_rounded_as_traded():
    idx = pd.bdate_range("2024-01-01", periods=5, tz="UTC")
    adj = np.full((5, 1), 5.0)                  # adjusted price 5 = traded price 10 x factor 0.5
    scale = np.full((5, 1), 0.5)
    W = np.full((5, 1), 0.333)
    r = run_engine(EngineInputs(idx, ["A"], adj, adj, W, share_scale=scale),
                   EngineSettings(1000.0, 0.0, 0.0, fractional_shares=False))
    traded_shares = r.quantities["A"].iloc[-1] * 0.5
    assert traded_shares == 33.0                # 333 / 10 -> 33 whole shares as traded
    assert r.timeseries["cash"].iloc[-1] == pytest.approx(1000 - 33 * 10)


@pytest.mark.parametrize("seed", range(12))
def test_asset_pnl_attribution_is_exact(seed):
    """Engine 0.5.0: per-bar identity  Δequity = Σ asset P&L + carry - trading costs, and each
    asset's P&L re-derived from marks, fills (at reference prices), income and redemptions."""
    inp, st = scenario(seed)
    r = run_engine(inp, st)
    ts, pnl = r.timeseries, r.asset_pnl
    d_eq = np.diff(np.r_[st.initial_capital, ts["equity"].to_numpy()])
    carry = ts[["interest", "financing", "borrow_fee"]].sum(axis=1).to_numpy()
    assert np.allclose(d_eq, pnl.sum(axis=1).to_numpy() + carry - ts["trading_costs"].to_numpy(),
                       rtol=1e-10, atol=1e-6)
    # trading costs = commissions + slippage reported on the orders
    assert ts["trading_costs"].sum() == pytest.approx(r.orders["commission"].sum() + r.orders["slippage_cost"].sum(),
                                                      rel=1e-9)
    # independent re-derivation per asset
    mark = pd.DataFrame(inp.close, index=inp.index).ffill().fillna(0.0).to_numpy()
    val = r.quantities.to_numpy() * mark
    for j, sym in enumerate(inp.symbols):
        o = r.orders[r.orders["symbol"] == sym]
        signed = np.where(o["side"] == "buy", 1.0, -1.0) * o["quantity"] * o["ref_price"]
        flows = pd.Series(signed.to_numpy(), index=o["exec_ts"]).groupby(level=0).sum().reindex(inp.index, fill_value=0.0)
        e = r.events[r.events["symbol"] == sym]
        cash_in = e.groupby("ts")["amount"].sum().reindex(inp.index, fill_value=0.0)
        expected = np.diff(np.r_[0.0, val[:, j]]) - flows.to_numpy() + cash_in.to_numpy()
        assert np.allclose(pnl[sym].to_numpy(), expected, rtol=1e-10, atol=1e-6)
