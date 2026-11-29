"""B4.0.3: the served order and trade lists have a total order.

Many orders share ``exec_ts`` (every rebalance) and many trades share ``entry_ts``. PostgreSQL's sort is
not stable, so ``ORDER BY exec_ts`` alone returned tied rows in an order that followed the PHYSICAL row
order, which changes when a run's rows are written into free space left by deleted rows (FSM reuse).
That is what made one rerun of 3a549641 serve the same 385 orders in a different order (orders_hash
29a85d9a... instead of f148af59...). The rows here are stored in the reverse of their insertion (id)
order to stand in for such a layout.
"""

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import insert, select

from lmf_quant.api.routers import backtests as api
from lmf_quant.database.models import Backtest, BacktestOrder, BacktestTrade

pytestmark = pytest.mark.integration

BASE_ID = 10**12        # explicit ids, far from the sequence: they ARE the engine's insertion order


def _backtest(s) -> Backtest:
    bt = Backtest(name="b403 order", status="completed", config={}, config_hash="0" * 64, app_version="t",
                  engine_version="t", execution_model="next_open")
    s.add(bt)
    s.flush()
    return bt


def _orders(bt_id, dates=3, per_date=12) -> list[dict]:
    t0 = datetime(2025, 7, 2, tzinfo=timezone.utc)
    rows = []
    for d in range(dates):
        ts = t0 + timedelta(days=30 * d)
        for k in range(per_date):            # engine order inside a date: sells, then buys
            rows.append({"id": BASE_ID + len(rows), "backtest_id": bt_id, "symbol": f"S{k:02d}",
                         "signal_ts": ts - timedelta(days=1), "exec_ts": ts,
                         "side": "sell" if k < per_date // 2 else "buy", "quantity": 100.0 + k,
                         "ref_price": 10.0, "fill_price": 10.01, "commission": 1.0, "slippage_cost": 0.5})
    return rows


def _trades(bt_id, dates=3, per_date=12) -> list[dict]:
    t0 = datetime(2025, 7, 2, tzinfo=timezone.utc)
    rows = []
    for d in range(dates):
        ts = t0 + timedelta(days=30 * d)
        for k in range(per_date):
            rows.append({"id": BASE_ID + len(rows), "backtest_id": bt_id, "symbol": f"S{k:02d}", "direction": "long",
                         "entry_ts": ts, "exit_ts": ts + timedelta(days=20), "quantity": 100.0 + k,
                         "entry_price": 10.0, "exit_price": 10.0 + k, "pnl": 100.0 * k, "return_pct": 0.1 * k,
                         "fees": 1.0, "holding_bars": 20, "is_open": False})
    return rows


def _write_reversed(s, model, rows):
    for r in reversed(rows):                 # physical order = reverse of the id (engine) order
        s.execute(insert(model), [r])
    s.flush()


def test_orders_served_in_engine_order_whatever_the_physical_layout(db_session):
    s = db_session
    bt = _backtest(s)
    rows = _orders(bt.id)
    _write_reversed(s, BacktestOrder, rows)
    engine_ids = [r["id"] for r in rows]
    # the layout really exercises the defect: the old, non-total ORDER BY does not give the engine order
    old = list(s.scalars(select(BacktestOrder.id).where(BacktestOrder.backtest_id == bt.id)
                         .order_by(BacktestOrder.exec_ts)))
    assert sorted(old) == sorted(engine_ids) and old != engine_ids
    served = api.orders(bt.id, s)
    assert [o["id"] for o in served] == engine_ids
    assert served == api._rows(s, BacktestOrder, bt.id, BacktestOrder.exec_ts)       # repeatable


def test_trades_served_in_engine_order_whatever_the_physical_layout(db_session):
    s = db_session
    bt = _backtest(s)
    rows = _trades(bt.id)
    _write_reversed(s, BacktestTrade, rows)
    engine_ids = [r["id"] for r in rows]
    old = list(s.scalars(select(BacktestTrade.id).where(BacktestTrade.backtest_id == bt.id)
                         .order_by(BacktestTrade.entry_ts)))
    assert sorted(old) == sorted(engine_ids) and old != engine_ids
    # /trades, the export and the trade-resampling Monte Carlo (/research/monte-carlo) all read through _rows
    assert [t["id"] for t in api.trades(bt.id, s)] == engine_ids
    assert [t["pnl"] for t in api._rows(s, BacktestTrade, bt.id, BacktestTrade.entry_ts)] == [r["pnl"] for r in rows]
