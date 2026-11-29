"""Futures (blocks 8-9): ContinuousFutureBuilder and the engine's multiplier / variation margin /
rolls. SYNTHETIC contracts and prices."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.engine import EngineInputs, EngineSettings, run_engine
from lmf_quant.core.enums import ExecutionTiming
from lmf_quant.data.continuous import ChainContract, ContinuousBuildError, ContinuousFutureSpec, build_continuous
from lmf_quant.data.schema import BAR_COLUMNS


def bars(days, closes, volume=None, oi=None):
    idx = pd.DatetimeIndex([pd.Timestamp(d, tz="UTC") for d in days], name="ts")
    c = np.asarray(closes, dtype=float)
    df = pd.DataFrame({"open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "adj_close": np.nan,
                       "volume": volume if volume is not None else 1000.0, "dividends": 0.0, "split_ratio": 1.0},
                      index=idx)[BAR_COLUMNS]
    if oi is not None:
        df["open_interest"] = oi
    return df


SESS = pd.bdate_range("2024-11-01", "2025-01-21")
JAN_LTD, FEB_LTD = date(2024, 12, 19), date(2025, 1, 21)


def chain(gap=2.0, jan_vol=None, feb_vol=None):
    jan_days = [d.date() for d in SESS if d.date() <= JAN_LTD]
    jan = ChainContract("CLF2025", JAN_LTD, None, bars(jan_days, [70 + 0.1 * i for i in range(len(jan_days))],
                                                       volume=jan_vol))
    feb_days = [d.date() for d in SESS]
    feb = ChainContract("CLG2025", FEB_LTD, date(2025, 1, 15),
                        bars(feb_days, [70 + gap + 0.1 * i for i in range(len(feb_days))], volume=feb_vol))
    return [jan, feb]


def spec(**kw):
    return ContinuousFutureSpec(underlying="CL", venue="XNYM", **kw)


def test_calendar_roll_back_adjusted_has_no_jump():
    res = build_continuous(chain(), spec(roll_days=5))
    roll = res.rolls[0]
    jan_sessions = [d for d in SESS if d.date() <= JAN_LTD]
    assert roll["date"] == jan_sessions[-6].date().isoformat()          # 5 sessions before the last trade date
    assert (roll["from"], roll["to"], roll["gap"]) == ("CLF2025", "CLG2025", pytest.approx(2.0))
    e = pd.Timestamp(roll["date"], tz="UTC")
    # real prices: Jan up to the roll close, Feb afterwards
    assert res.active[e] == "CLF2025" and res.active.iloc[-1] == "CLG2025"
    # adjusted: every daily change is a real price change of the contract held (0.1), no gap on the roll
    diffs = res.signal_bars["close"].diff().dropna()
    assert np.allclose(diffs, 0.1)
    # unadjusted concatenation would show the 2.0 gap the day after the roll
    raw = build_continuous(chain(), spec(roll_days=5, price_adjustment="unadjusted"))
    assert raw.signal_bars["close"].diff().max() == pytest.approx(2.1)
    ratio = build_continuous(chain(), spec(roll_days=5, price_adjustment="ratio_adjusted"))
    assert ratio.signal_bars["close"].iloc[-1] == pytest.approx(res.signal_bars["close"].iloc[-1])


def test_volume_roll_is_decided_after_the_close_and_capped_by_the_deadline():
    n = len(SESS)
    jan_n = sum(d.date() <= JAN_LTD for d in SESS)
    cross = 20                                   # Feb volume exceeds Jan's from session 20
    jan_vol = [5000.0 if i < cross else 100.0 for i in range(jan_n)]
    feb_vol = [100.0 if i < cross else 5000.0 for i in range(n)]
    res = build_continuous(chain(jan_vol=jan_vol, feb_vol=feb_vol), spec(roll_rule="volume", roll_days=5))
    assert res.rolls[0]["date"] == SESS[cross + 1].date().isoformat()   # signal on 20, roll at 21's close
    assert "volume" in res.rolls[0]["trigger"]
    never = build_continuous(chain(jan_vol=[5000.0] * jan_n, feb_vol=[1.0] * n), spec(roll_rule="volume", roll_days=5))
    assert "deadline" in never.rolls[0]["trigger"]


def test_missing_data_is_explicit():
    with pytest.raises(ContinuousBuildError, match="open_interest"):
        build_continuous(chain(), spec(roll_rule="open_interest"))
    with pytest.raises(ContinuousBuildError, match="first_notice_date not given"):
        build_continuous(chain(), spec(roll_reference="first_notice_date"))
    c = chain()
    e = [d for d in SESS if d.date() <= JAN_LTD][-6]
    c[1].bars = c[1].bars.drop(pd.Timestamp(e.date(), tz="UTC"))
    with pytest.raises(ContinuousBuildError, match="no close that day"):
        build_continuous(c, spec(roll_days=5))


# --- engine ------------------------------------------------------------------------------------

def run(closes, mult, weights, roll=None, commission=0.0, rf=None, fractional=True):
    T = len(closes)
    idx = pd.date_range("2024-01-01", periods=T, freq="D", tz="UTC")
    c = np.asarray(closes, dtype=float)[:, None]
    inp = EngineInputs(idx, ["FUT"], c, c, np.asarray(weights, dtype=float)[:, None],
                       rf_per_bar=np.asarray(rf if rf is not None else np.zeros(T)),
                       multiplier=np.array([mult]), margined=np.array([True]),
                       roll_price=(None if roll is None else np.asarray(roll, dtype=float)[:, None]))
    st = EngineSettings(initial_capital=100_000, commission=commission, slippage=0.0,
                        execution=ExecutionTiming.NEXT_CLOSE, fractional_shares=fractional, interest_on_cash=True)
    return run_engine(inp, st)


def test_multiplier_sets_contracts_and_notional_exposure():
    px = [80.0, 80.0, 81.0, 79.0, 80.0]
    w = [1.0] * 5
    a = run(px, 1000, w)
    q = a.quantities["FUT"].iloc[1]
    assert q == pytest.approx(100_000 / (80 * 1000))                # 1.25 contracts of 80,000 notional
    assert a.timeseries["gross_exposure"].iloc[1] == pytest.approx(1.0)
    b = run(px, 500, w)
    assert b.quantities["FUT"].iloc[1] == pytest.approx(2 * q)       # half the multiplier: twice the contracts
    assert np.allclose(a.timeseries["equity"], b.timeseries["equity"])  # same notional, same P&L
    # the price moved +1 on bar 2: P&L = 1.25 contracts x 1 x 1000 (rebalancing trades are costless here)
    assert a.timeseries["equity"].iloc[2] - a.timeseries["equity"].iloc[1] == pytest.approx(1250.0)
    whole = run(px, 1000, w, fractional=False)
    assert whole.quantities["FUT"].iloc[1] == 1.0                    # whole contracts


def test_variation_margin_keeps_cash_and_earns_rf_on_all_of_it():
    px = [80.0, 80.0, 80.0, 80.0]
    rf = [0.0, 0.001, 0.001, 0.001]
    r = run(px, 1000, [1.0] * 4, rf=rf)
    ts = r.timeseries
    assert np.allclose(ts["cash"], ts["equity"])                      # buying futures costs no cash
    assert ts["equity"].iloc[-1] == pytest.approx(100_000 * 1.001 ** 3)   # the whole cash earns rf
    identity = ts["equity"].diff().iloc[1:] - (r.asset_pnl.sum(axis=1) + ts["interest"] + ts["financing"]
                                                + ts["borrow_fee"] - ts["trading_costs"]).iloc[1:]
    assert np.allclose(identity, 0.0, atol=1e-6)


def test_roll_moves_the_mark_without_pnl_and_charges_both_legs():
    # held contract: 80, 80, 81 (roll after this close: next contract closes 83), then next contract 83.5
    closes = [80.0, 80.0, 81.0, 83.5]
    roll = [np.nan, np.nan, 83.0, np.nan]
    r = run(closes, 1000, [1.0] * 4, roll=roll, commission=0.0001)
    eq = r.timeseries["equity"]
    q = r.quantities["FUT"].iloc[2]
    roll_cost = 0.0001 * abs(q) * 1000 * (81.0 + 83.0)
    # bar 2: +1 on the old contract, minus the roll's two legs; bar 3: +0.5 on the NEW contract (83 -> 83.5)
    assert eq.iloc[2] - eq.iloc[1] == pytest.approx(q * 1.0 * 1000 - roll_cost, rel=1e-9)
    q3 = r.quantities["FUT"].iloc[3]
    assert eq.iloc[3] - eq.iloc[2] == pytest.approx(q3 * 0.5 * 1000 - (
        r.timeseries["trading_costs"].iloc[3]), rel=1e-9)
    assert any("roll_out" in s for s in r.orders["side"]) and any("roll_in" in s for s in r.orders["side"])
    # no false P&L: a jump of +2.5 in the held series (81 -> 83.5) is never booked
    assert (r.asset_pnl["FUT"].abs() < 2 * 1000 * q).all()


# --- engine 0.6.1: futures in another currency, end of the run -------------------------------------

def test_foreign_currency_future_has_no_fx_pnl_on_its_notional():
    """A USD future held in a BRL portfolio: flat USD price, moving USD/BRL -> zero P&L. Then a USD price
    move is converted at that day's rate."""
    idx = pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC")
    usd = np.array([80.0, 80.0, 80.0, 80.0, 81.0, 81.0])
    fx = np.array([5.0, 5.0, 5.2, 4.9, 5.1, 5.1])
    w = np.zeros((6, 1))
    w[0:] = 1.0
    res = run_engine(EngineInputs(idx, ["CL"], (usd * fx)[:, None], (usd * fx)[:, None], w,
                                  multiplier=np.array([1000.0]), margined=np.array([True]),
                                  fx_close=fx[:, None], fx_exec=fx[:, None]),
                     EngineSettings(initial_capital=1_000_000, commission=0.0, slippage=0.0, fractional_shares=True,
                                    execution=ExecutionTiming.NEXT_CLOSE))
    q = res.quantities["CL"]
    pnl = res.asset_pnl["CL"]
    assert q.iloc[1] > 0
    assert pnl.iloc[2] == pytest.approx(0.0, abs=1e-9) and pnl.iloc[3] == pytest.approx(0.0, abs=1e-9)
    assert pnl.iloc[4] == pytest.approx(q.iloc[3] * 1.0 * 1000 * 5.1, rel=1e-12)
    # without the conversion rule (0.6.0) the FX move alone would have been P&L on the whole notional
    old = run_engine(EngineInputs(idx, ["CL"], (usd * fx)[:, None], (usd * fx)[:, None], w,
                                  multiplier=np.array([1000.0]), margined=np.array([True])),
                     EngineSettings(initial_capital=1_000_000, commission=0.0, slippage=0.0, fractional_shares=True,
                                    execution=ExecutionTiming.NEXT_CLOSE))
    assert old.asset_pnl["CL"].iloc[2] == pytest.approx(q.iloc[1] * 80.0 * 1000 * 0.2, rel=1e-9)
    trade = res.trades.iloc[0]
    assert trade["pnl"] == pytest.approx(pnl.sum(), rel=1e-12)     # trade P&L = margin settled


def test_same_currency_future_is_unchanged_by_the_fx_rule():
    idx = pd.date_range("2024-01-01", periods=8, freq="D", tz="UTC")
    px = np.array([80, 81, 79.5, 82, 83, 82.5, 84, 85.0])[:, None]
    w = np.ones((8, 1))
    w[5:] = 0.0
    kw = dict(multiplier=np.array([1000.0]), margined=np.array([True]))
    st = EngineSettings(initial_capital=1_000_000, commission=0.001, slippage=0.0005, fractional_shares=True,
                        execution=ExecutionTiming.NEXT_CLOSE)
    a = run_engine(EngineInputs(idx, ["CL"], px, px, w, **kw), st)
    b = run_engine(EngineInputs(idx, ["CL"], px, px, w, fx_close=np.ones((8, 1)), fx_exec=np.ones((8, 1)), **kw), st)
    assert a.timeseries.equals(b.timeseries) and a.trades.equals(b.trades)
    # the closed trade's P&L = price change x contracts x 1000 at the fills (slippage included) - commissions
    t = a.trades.iloc[0]
    assert t["pnl"] == pytest.approx((t["exit_price"] - t["entry_price"]) * t["quantity"] * 1000 - t["fees"],
                                     rel=1e-9)


def test_continuous_series_stops_at_until():
    res = build_continuous(chain(), spec(roll_days=5), until=date(2024, 12, 10))
    assert res.rolls == [] and res.active_bars.index[-1].date() <= date(2024, 12, 10)
    assert set(res.active) == {"CLF2025"} and res.method["contracts"] == ["CLF2025"]
