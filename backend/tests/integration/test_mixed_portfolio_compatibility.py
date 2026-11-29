"""BACKTEST COMPATIBILITY OF A MIXED PORTFOLIO (multi-asset block 15).

What it guarantees
------------------
One backtest in BRL holds, at the same time, a B3 stock (BRL, dividends paid to cash), a US stock (USD,
structured CSV), a crypto pair on a 24/7 venue (USD) and a continuous future (USD, multiplier 1000,
margined). Cash, costs and currencies of the four kinds must not conflict. Checked on EVERY bar:

  I1  equity identity: equity_t - equity_{t-1} = sum_j asset_pnl + interest + financing + borrow_fee
      - trading_costs.
  I2  cash identity, rebuilt from the orders alone: stocks and crypto pay/receive quantity x fill price
      plus commission; futures move cash ONLY by their costs and by the variation margin they settle;
      dividends and interest arrive in cash.
  I3  futures notional is not cash: equity - cash = market value of the non-futures positions (the
      future's notional exposure is in the weights, not in the cash balance).
  I4  costs: trading_costs of each bar = commissions + slippage of its orders (futures rolls included).
  I5  currency of a stock: a USD stock's reference price = local close x USD/BRL fixing of that day.
  I6  currency of a future: on a bar without trades, the future's P&L = contracts x (price change in USD)
      x 1000 x USD/BRL fixing of that day - NOT the change of the converted price (no FX on the notional).
  I7  annualization: 365 periods per year (a 24/7 listing is present).
  I8  futures trade P&L = the margin settled while the trade was open, net of its costs.

How to run it locally (LMF)
---------------------------
With the database container up (``docker compose up -d db``), from ``backend/``:

    uv run pytest tests/integration/test_mixed_portfolio_compatibility.py -v

It creates its own synthetic data inside a rolled-back transaction of the test database
(``lmf_quant_test``); nothing is downloaded and nothing is left behind. All prices and rates are
SYNTHETIC (seeded random walks), not market data.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.data.fx import FXService
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset
from tests.integration.multi_asset_world import SPEC_CF, build_world

pytestmark = pytest.mark.integration
ASSETS = ["TSTB3:BVMF", "TSTUS:XNYS", "BTCUSD:COINBASE", "TCL.C"]
FUT, US = "TCL.C", "TSTUS:XNYS"
MULT = 1000.0
TOL = 1e-6


@pytest.fixture(scope="module")
def out_and_session(db_engine, tmp_path_factory):
    """One mixed backtest, shared by the checks (built in a transaction rolled back at the end)."""
    from sqlalchemy.orm import Session

    conn = db_engine.connect()
    trans = conn.begin()
    s = Session(bind=conn, join_transaction_mode="create_savepoint", expire_on_commit=False)
    build_world(s, tmp_path_factory.mktemp("imports"))
    cfg = BacktestConfig(
        assets=ASSETS, strategy="SMA_CROSSOVER", parameters={"fast_period": 5, "slow_period": 20},
        start_date=date(2023, 3, 1), end_date=date(2024, 6, 28), initial_capital=1_000_000, currency="BRL",
        commission=0.001, slippage=0.0005, fixed_fee=2.0, risk_free="CDI", fractional_shares=True,
        execution="next_close", price_adjustment="cash_income", continuous_futures={FUT: SPEC_CF})
    out = BacktestRunner(s, MarketDataService(s, today=date(2026, 9, 24))).run(cfg, persist=False)
    yield out, s
    s.close()
    trans.rollback()
    conn.close()


def _signed(side: pd.Series) -> np.ndarray:
    return np.where(side.str.startswith("buy"), 1.0, -1.0)


def test_every_asset_traded_and_the_future_rolled(out_and_session):
    out, _ = out_and_session
    orders = out.engine.orders
    assert set(orders["symbol"]) == set(ASSETS)
    assert orders["side"].str.contains("roll_out").any()
    assert out.engine.events["type"].eq("income").any(), "B3 dividends must be paid to cash"


def test_I1_equity_identity(out_and_session):
    out, _ = out_and_session
    ts, pnl = out.engine.timeseries, out.engine.asset_pnl
    rhs = (pnl.sum(axis=1) + ts["interest"] + ts["financing"] + ts["borrow_fee"] - ts["trading_costs"]).iloc[1:]
    assert np.allclose(ts["equity"].diff().iloc[1:], rhs, rtol=0, atol=TOL * ts["equity"].max())


def test_I2_cash_identity_rebuilt_from_orders(out_and_session):
    out, _ = out_and_session
    ts, pnl, orders = out.engine.timeseries, out.engine.asset_pnl, out.engine.orders
    by_bar = orders.groupby("exec_ts")
    expected = ts["interest"] + ts["financing"] + ts["borrow_fee"] + ts["income"] + pnl[FUT]
    for t, g in by_bar:
        spot = g[g["symbol"] != FUT]
        fut = g[g["symbol"] == FUT]
        flow = -(_signed(spot["side"]) * spot["quantity"] * spot["fill_price"]).sum() - spot["commission"].sum()
        flow -= (_signed(fut["side"]) * fut["quantity"] * (fut["fill_price"] - fut["ref_price"]) * MULT).sum()
        flow -= fut["commission"].sum()
        expected.loc[t] += flow
    got = ts["cash"].diff().iloc[1:]
    assert np.allclose(got, expected.iloc[1:], rtol=0, atol=TOL * ts["equity"].max())


def test_I3_futures_notional_is_not_cash(out_and_session):
    out, _ = out_and_session
    ts, w = out.engine.timeseries, out.engine.weights
    spot_value = w.drop(columns=[FUT]).sum(axis=1) * ts["equity"]
    assert np.allclose(ts["equity"] - ts["cash"], spot_value, rtol=0, atol=TOL * ts["equity"].max())
    held = out.engine.quantities[FUT].abs() > 0
    assert held.any() and (w.loc[held, FUT].abs() > 0.05).any()     # a real notional exposure...
    assert out.backtest.data_snapshot["futures"][FUT]["multiplier"] == MULT     # ...of contracts x 1000


def test_I4_costs_equal_commissions_plus_slippage(out_and_session):
    out, _ = out_and_session
    ts, orders = out.engine.timeseries, out.engine.orders
    per_bar = (orders["commission"] + orders["slippage_cost"]).groupby(orders["exec_ts"]).sum()
    assert np.allclose(ts["trading_costs"].loc[per_bar.index], per_bar, rtol=1e-12, atol=1e-9)
    assert ts["trading_costs"].drop(per_bar.index).abs().max() == 0.0
    assert (orders["commission"] >= 2.0 - 1e-12).all()          # fixed fee on every order, futures included


def _fx(s, index):
    rate = FXService(MarketDataService(s, today=date(2026, 9, 24))).rate("USD", "BRL", date(2022, 12, 1),
                                                                         date(2024, 6, 28))
    return rate.as_of(index)[0]


def test_I5_usd_stock_is_converted_at_the_day_fixing(out_and_session):
    out, s = out_and_session
    orders = out.engine.orders
    us = orders[orders["symbol"] == US]
    listing = s.query(Asset).filter(Asset.symbol == "TSTUS", Asset.exchange == "XNYS").one()
    local = repo.load_bars(s, listing.id, "1d")["close"]
    exec_ts = pd.DatetimeIndex(us["exec_ts"])
    fx = _fx(s, exec_ts)
    assert np.allclose(us["ref_price"].to_numpy(), local.reindex(exec_ts).to_numpy() * fx.to_numpy(), rtol=1e-12)


def test_I6_future_pnl_has_no_fx_on_the_notional(out_and_session):
    out, s = out_and_session
    info = out.backtest.data_snapshot["futures"][FUT]
    q = out.engine.quantities[FUT]
    pnl = out.engine.asset_pnl[FUT]
    idx = pnl.index
    # contract held over (t-1, t]: the one rolled FROM up to and including its roll date
    rolls = [(pd.Timestamp(r["date"], tz="UTC"), r["from"], r["to"]) for r in info["rolls"]]
    held = pd.Series(rolls[0][1] if rolls else info["method"]["contracts"][0], index=idx)
    for d, _frm, to in rolls:
        held[idx > d] = to
    closes = {}
    for code in held.unique():
        a = s.query(Asset).filter(Asset.symbol == code, Asset.exchange == "XNYM").one()
        closes[code] = repo.load_bars(s, a.id, "1d")["close"]
    traded = set(pd.DatetimeIndex(out.engine.orders["exec_ts"]))
    fx = _fx(s, idx)
    checked = fx_moves = 0
    for k in range(1, len(idx)):
        t, p = idx[k], idx[k - 1]
        if t in traded or abs(q.iloc[k - 1]) == 0 or not (np.isfinite(closes[held[t]].get(t, np.nan))):
            continue
        c = closes[held[t]]
        if p not in c.index:
            continue
        expected = q.iloc[k - 1] * (c[t] - c[p]) * MULT * fx.iloc[k]
        assert pnl.iloc[k] == pytest.approx(expected, rel=1e-9, abs=1e-6)
        checked += 1
        fx_moves += fx.iloc[k] != fx.iloc[k - 1]
    assert checked > 50 and fx_moves > 0.8 * checked        # the FX moved on most of the checked days


def test_I7_annualization_is_365_with_a_24_7_listing(out_and_session):
    out, _ = out_and_session
    ann = out.backtest.data_snapshot["annualization"]
    assert ann["periods_per_year"] == 365.0


def test_I8_futures_trade_pnl_is_the_settled_margin(out_and_session):
    out, _ = out_and_session
    trades = out.engine.trades
    fut = trades[trades["symbol"] == FUT]
    assert len(fut) > 5
    # total over the future's trades = its P&L in the equity curve - its trading costs
    orders = out.engine.orders
    fut_costs = (orders.loc[orders["symbol"] == FUT, "commission"] + orders.loc[orders["symbol"] == FUT,
                                                                                "slippage_cost"]).sum()
    total_pnl = out.engine.asset_pnl[FUT].sum() - fut_costs
    assert fut["pnl"].sum() == pytest.approx(total_pnl, rel=1e-9, abs=1e-4)
