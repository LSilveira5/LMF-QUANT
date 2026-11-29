"""Engine: executable bid/ask fills, cash income, redemption at maturity; tax estimate."""

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.engine import EngineInputs, EngineSettings, run_engine
from lmf_quant.backtest.tax import HoldingPeriodTaxModel, TaxModelConfig
from lmf_quant.core.enums import ExecutionTiming

IDX = pd.bdate_range("2024-01-01", periods=6, tz="UTC")


def settings(**kw):
    base = dict(initial_capital=10_000.0, commission=0.0, slippage=0.0, fractional_shares=True,
                execution=ExecutionTiming.NEXT_OPEN)
    base.update(kw)
    return EngineSettings(**base)


def bond(close, **kw):
    c = np.array(close, float)[:, None]
    w = np.ones((len(c), 1))
    return EngineInputs(IDX[:len(c)], ["B"], c.copy(), c, w, **kw)


def test_buys_at_ask_and_marks_at_close():
    close = [100, 100, 101, 102, 103, 104]
    ask = np.array([101.0] * 6)[:, None]
    bid = np.array([99.0] * 6)[:, None]
    r = run_engine(bond(close, bid=bid, ask=ask), settings())
    o = r.orders.iloc[0]
    assert o["fill_price"] == 101.0 and o["quantity"] == pytest.approx(10_000 / 101)
    assert r.timeseries["equity"].iloc[1] == pytest.approx(10_000 / 101 * 100)   # spread cost is visible


def test_cash_income_goes_to_holders_of_the_previous_close():
    close = [100, 100, 100, 95, 95, 95]
    income = np.zeros((6, 1))
    income[3, 0] = 5.0
    r = run_engine(bond(close, income=income), settings())
    qty = r.quantities["B"].iloc[2]
    assert r.timeseries["income"].iloc[3] == pytest.approx(5.0 * qty)
    assert r.timeseries["equity"].iloc[3] == pytest.approx(r.timeseries["equity"].iloc[2])   # price drop = coupon
    assert list(r.events["type"]) == ["income"]


def test_redemption_converts_to_cash_without_costs_and_stops_trading():
    close = [900, 920, 950, 1000, 1000, 1000]
    r = run_engine(bond(close, redemption=np.array([3])), settings(commission=0.01))
    qty = r.orders.iloc[0]["quantity"]
    assert r.quantities["B"].iloc[3:].eq(0).all()
    red = r.events[r.events["type"] == "redemption"].iloc[0]
    assert red["amount"] == pytest.approx(qty * 1000)
    assert len(r.orders) == 1                                  # no re-entry after maturity despite target 1
    assert r.timeseries["cash"].iloc[-1] == pytest.approx(r.timeseries["equity"].iloc[-1])
    assert any("redeemed" in w for w in r.warnings)
    assert r.trades.iloc[0]["exit_price"] == 1000 and not r.trades.iloc[0]["is_open"]


def test_holding_period_tax_uses_supplied_brackets():
    cfg = TaxModelConfig(name="test table", brackets=[{"max_days": 180, "rate": 0.2}, {"max_days": None, "rate": 0.1}])
    m = HoldingPeriodTaxModel(cfg)
    trades = pd.DataFrame([
        {"symbol": "B", "entry_ts": "2024-01-01", "exit_ts": "2024-03-01", "pnl": 100.0, "is_open": False},
        {"symbol": "B", "entry_ts": "2024-01-01", "exit_ts": "2025-03-01", "pnl": 100.0, "is_open": False},
        {"symbol": "B", "entry_ts": "2024-01-01", "exit_ts": "2025-03-01", "pnl": -50.0, "is_open": False},
        {"symbol": "X", "entry_ts": "2024-01-01", "exit_ts": "2025-03-01", "pnl": 100.0, "is_open": False},
    ])
    est = m.estimate(trades, None, {"B": "fixed_income", "X": "equity"})
    assert est["tax_on_gains"] == pytest.approx(20 + 10)
    with pytest.raises(ValueError):
        TaxModelConfig(name="bad", brackets=[{"max_days": 180, "rate": 0.2}])
