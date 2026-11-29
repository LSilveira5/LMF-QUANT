"""Paper trading (B6) through the database: accounts, incremental advance, event log,
manual orders, reconciliation against the event log and against the backtest."""

from datetime import date

import pytest
from sqlalchemy import select

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.errors import ValidationError
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import PaperEvent, PaperFill, PaperNav, PaperOrder
from lmf_quant.services import paper
from tests.integration.test_lookahead_audit import runner_env  # noqa: F401  (module fixture)

pytestmark = pytest.mark.integration


def cfg(assets, start=date(2020, 1, 2), **kw):
    base = dict(assets=assets, strategy="SMA_CROSSOVER", parameters={"fast_period": 10, "slow_period": 40},
                start_date=start, end_date=date(2023, 12, 29), initial_capital=100_000, commission=0.0005,
                slippage=0.0007, fixed_fee=1.0, risk_free=0.03, price_adjustment="cash_income",
                portfolio={"method": "equal_weight", "rebalance": "M"})
    return BacktestConfig(**{**base, **kw})


def data(env, today):
    return MarketDataService(env.session, env.data.registry, today=today)


def navs(s, acct):
    return {n.ts: n.equity for n in s.scalars(select(PaperNav).where(PaperNav.account_id == acct.id))}


def test_incremental_advance_matches_the_backtest(runner_env):  # noqa: F811
    s = runner_env.session
    d = data(runner_env, date(2021, 7, 1))
    a = paper.create_account(s, "steps", cfg(["U1", "U2", "U3"]))
    r1 = paper.advance(s, a.id, date(2020, 9, 30), d)
    r2 = paper.advance(s, a.id, date(2021, 3, 31), d)
    r3 = paper.advance(s, a.id, None, d)                          # up to yesterday (2021-06-30)
    assert r1["bars"] > 150 and r2["bars"] > 100 and r3["bars"] > 50
    assert paper.advance(s, a.id, None, d)["status"] == "up to date"          # idempotent
    b = paper.create_account(s, "one shot", cfg(["U1", "U2", "U3"]))
    paper.advance(s, b.id, None, d)
    assert navs(s, a).keys() == navs(s, b).keys()
    assert all(abs(navs(s, a)[k] - navs(s, b)[k]) < 1e-6 for k in navs(s, a))  # steps = one shot
    rec = paper.reconcile(s, a.id, d)
    assert rec["status"] == "ok", rec["checks"]
    by = {c["check"]: c for c in rec["checks"]}
    assert by["paper = backtest"]["ok"] and by["book = event log"]["ok"] and by["NAV identity"]["ok"]
    types = {e.type for e in s.scalars(select(PaperEvent).where(PaperEvent.account_id == a.id))}
    assert {"account_created", "order_created", "fill", "mark", "decision", "interest", "dividend"} <= types
    for o in s.scalars(select(PaperOrder).where(PaperOrder.account_id == a.id, PaperOrder.status == "filled")):
        f = s.scalars(select(PaperFill).where(PaperFill.account_id == a.id, PaperFill.order_id == o.order_id)).one()
        assert f.ts > o.decided_ts                                  # fills only after the decision bar


def test_split_is_applied_to_real_shares(runner_env):  # noqa: F811
    """U1XP has a 2:1 split in 2022 (back-adjusted by the provider): the paper book doubles its
    shares on the split bar and still equals the backtest."""
    s = runner_env.session
    d = data(runner_env, date(2023, 6, 1))
    a = paper.create_account(s, "split", cfg(["U1XP", "U2XP"], start=date(2022, 1, 3), strategy="BUY_AND_HOLD",
                                             parameters={}))
    paper.advance(s, a.id, None, d)
    splits = s.scalars(select(PaperEvent).where(PaperEvent.account_id == a.id, PaperEvent.type == "split")).all()
    assert splits and splits[0].payload["ratio"] == 2.0
    assert splits[0].payload["quantity_after"] == pytest.approx(2 * splits[0].payload["quantity_before"])
    rec = paper.reconcile(s, a.id, d)
    assert rec["status"] == "ok", rec["checks"]


def test_manual_orders_and_reconciliation_cause(runner_env):  # noqa: F811
    s = runner_env.session
    d = data(runner_env, date(2020, 12, 1))
    a = paper.create_account(s, "manual", cfg(["U1", "U2"], strategy="BUY_AND_HOLD", parameters={}))
    with pytest.raises(ValidationError):
        paper.place_order(s, a.id, "U1", 10, None, "DAY")              # nothing processed yet
    paper.advance(s, a.id, date(2020, 6, 30), d)
    held = a.state["qty"].get("U1", 0.0)
    with pytest.raises(ValidationError):
        paper.place_order(s, a.id, "U1", -(held + 5), None, "DAY")     # would open a short
    o = paper.place_order(s, a.id, "U1", -10, None, "DAY", note="trim")
    c = paper.place_order(s, a.id, "U2", 5, 0.01, "GTC")               # unreachable limit
    paper.cancel_order(s, a.id, c["id"])
    paper.advance(s, a.id, date(2020, 7, 31), d)
    row = s.get(PaperOrder, (a.id, o["id"]))
    assert row.status == "filled" and row.filled_quantity == 10 and row.source == "manual"
    assert s.get(PaperOrder, (a.id, c["id"])).status == "cancelled"
    rec = paper.reconcile(s, a.id, d)
    by = {x["check"]: x for x in rec["checks"]}
    assert by["book = event log"]["ok"] and by["NAV identity"]["ok"]
    assert not by["paper = backtest"]["ok"] and "manual orders" in by["paper = backtest"]["cause"]


def test_account_rules(runner_env):  # noqa: F811
    s = runner_env.session
    with pytest.raises(ValidationError):
        paper.create_account(s, "x", cfg(["U1"], price_adjustment="total_return"))   # real shares: cash income
