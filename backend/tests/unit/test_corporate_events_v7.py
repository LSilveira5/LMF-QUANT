"""rules_v7 (engine 0.14.0, B3.6.5): corporate events in the accounting - payment-date receivables (long and short,
pending after the end), stock dividends on the quantity (I1: never twice), cash in lieu of fractions (reverse split,
ITUB-like bonus), cash mergers, foreign-currency cash, and the knowledge guard of decisions (``visible_dividends``).
Accounting invariants re-derived outside the engine, also on random scenarios (hypothesis)."""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lmf_quant.backtest import corporate_events as ce
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.engine import EngineInputs, EngineSettings, run_engine
from lmf_quant.core.enums import ExecutionTiming
from lmf_quant.data import corporate_actions as ca
from lmf_quant.data.event_knowledge import KNOWLEDGE_COLUMNS
from lmf_quant.paper.broker import Settings, State, decide, process_bar

IDX = pd.bdate_range("2024-01-01", periods=30, tz="UTC")


def _settings(**kw):
    base = dict(initial_capital=10_000.0, commission=0.0, slippage=0.0, execution=ExecutionTiming.NEXT_OPEN,
                fractional_shares=True, interest_on_cash=True)
    return EngineSettings(**{**base, **kw})


def _inputs(close=None, w=1.0, rf=0.0, **kw):
    T = len(IDX)
    c = np.full((T, 1), 100.0) if close is None else close
    W = np.full((T, 1), w)
    return EngineInputs(IDX, ["X"], c.copy(), c.copy(), W, np.r_[0.0, np.full(T - 1, rf)], **kw)


def identity_holds(r, tol=1e-9):
    ts = r.timeseries
    eq = ts["equity"].to_numpy()
    d = np.diff(np.r_[10_000.0, eq])
    rhs = (r.asset_pnl.sum(axis=1).to_numpy() + ts["interest"].to_numpy() + ts["financing"].to_numpy()
           + ts["borrow_fee"].to_numpy() - ts["trading_costs"].to_numpy())
    return np.max(np.abs(d - rhs)) <= tol * max(1.0, np.max(np.abs(eq)))


# --- (a) receivable: long, short, pending after the end ---------------------------------------------------------

def test_receivable_long_cash_moves_on_the_payment_bar_equity_on_the_ex_bar():
    income = np.zeros((len(IDX), 1))
    income[5, 0] = 2.0
    plain = run_engine(_inputs(income=income), _settings())
    recv = run_engine(_inputs(income=income, income_settlement={(5, 0): [(1.0, 9)]}), _settings())
    q = plain.quantities["X"].iloc[4]
    # same equity (rf = 0), cash only from bar 9
    np.testing.assert_allclose(recv.timeseries["equity"], plain.timeseries["equity"], rtol=0, atol=1e-9)
    assert recv.timeseries["cash"].iloc[5] == pytest.approx(plain.timeseries["cash"].iloc[5] - 2.0 * q)
    assert recv.timeseries["income_receivable"].iloc[5:9].tolist() == pytest.approx([2.0 * q] * 4)
    assert recv.timeseries["income_receivable"].iloc[9] == 0.0
    assert recv.timeseries["cash"].iloc[9] == pytest.approx(plain.timeseries["cash"].iloc[9])
    assert "income_receivable" not in plain.timeseries          # rules <= v6: the same columns as before
    ev = recv.events
    settled = ev[ev["type"] == "income_settled"]["amount"].sum()
    assert ev[ev["type"] == "income"]["amount"].sum() == pytest.approx(settled)
    assert identity_holds(recv)


def test_receivable_earns_no_interest():
    income = np.zeros((len(IDX), 1))
    income[5, 0] = 2.0
    w = np.full((len(IDX), 1), 0.5)
    plain = run_engine(_inputs(income=income, rf=0.001, w=0.5), _settings())
    recv = run_engine(_inputs(income=income, rf=0.001, w=0.5, income_settlement={(5, 0): [(1.0, 15)]}), _settings())
    lost = plain.timeseries["equity"].iloc[-1] - recv.timeseries["equity"].iloc[-1]
    q = plain.quantities["X"].iloc[4]
    assert 0 < lost < 2.0 * q * 0.001 * 11                         # ~10 bars of interest on the dividend
    assert identity_holds(recv) and w is not None


def test_short_owes_the_dividend_from_the_ex_date_and_pays_on_the_payment_date():
    income = np.zeros((len(IDX), 1))
    income[5, 0] = 1.5
    plain = run_engine(_inputs(income=income, w=-0.5), _settings())
    recv = run_engine(_inputs(income=income, w=-0.5, income_settlement={(5, 0): [(1.0, 8)]}), _settings())
    q = plain.quantities["X"].iloc[4]
    assert q < 0
    assert recv.timeseries["income_receivable"].iloc[6] == pytest.approx(1.5 * q)       # a payable
    np.testing.assert_allclose(recv.timeseries["equity"], plain.timeseries["equity"], atol=1e-9)
    assert recv.timeseries["cash"].iloc[7] > plain.timeseries["cash"].iloc[7]           # not paid yet
    assert recv.timeseries["cash"].iloc[8] == pytest.approx(plain.timeseries["cash"].iloc[8])
    assert identity_holds(recv)


def test_payment_after_the_end_stays_a_pending_receivable_inside_equity():
    income = np.zeros((len(IDX), 1))
    income[27, 0] = 1.0
    r = run_engine(_inputs(income=income, income_settlement={(27, 0): [(0.4, 28), (0.6, len(IDX))]}), _settings())
    q = r.quantities["X"].iloc[26]
    assert r.timeseries["income_receivable"].iloc[-1] == pytest.approx(0.6 * q)
    assert r.receivables == [{"symbol": "X", "ex_ts": IDX[27], "pay_bar": len(IDX), "amount": pytest.approx(0.6 * q)}]
    ts = r.timeseries
    pos = (r.quantities["X"] * 100.0).iloc[-1]
    assert ts["equity"].iloc[-1] == pytest.approx(ts["cash"].iloc[-1] + pos + 0.6 * q)
    assert identity_holds(r)


# --- (c)/(d): stock dividend, cash in lieu ------------------------------------------------------------------------

def test_stock_dividend_on_the_quantity_keeps_equity_continuous():
    c = np.full((len(IDX), 1), 110.0)
    c[10:] = 100.0                                   # the price falls by the factor 1.1 on the ex bar
    f = np.ones((len(IDX), 1))
    f[10, 0] = 1.1
    r = run_engine(_inputs(close=c, w=1.0, quantity_factor=f), _settings())
    assert r.quantities["X"].iloc[10] == pytest.approx(r.quantities["X"].iloc[9] * 1.1)
    assert r.timeseries["equity"].iloc[10] == pytest.approx(r.timeseries["equity"].iloc[9])
    assert identity_holds(r)
    # MUTATION: the same event applied over prices that already carry it (adjusted: no drop) creates money - the
    # reason ``check_not_in_bars`` refuses it
    adj = run_engine(_inputs(close=np.full((len(IDX), 1), 100.0), quantity_factor=f), _settings())
    assert adj.timeseries["equity"].iloc[10] == pytest.approx(adj.timeseries["equity"].iloc[9] * 1.1)


def test_reverse_split_fraction_is_paid_in_cash_at_the_ex_open():
    # 1:8 reverse split on bar 10: provider basis = adjusted as of download, share_scale = adjusted / traded = 8 before
    T = len(IDX)
    c = np.full((T, 1), 80.0)                        # adjusted price (traded 10 before, 80 after)
    scale = np.ones((T, 1))
    scale[:10] = 8.0
    W = np.zeros((T, 1))
    W[0] = 1001 * 10 / 10_000.0 * 0.999              # ~1001 traded shares pre-split
    inp = EngineInputs(IDX, ["X"], c.copy(), c.copy(), np.repeat(W[:1], T, 0), np.zeros(T), share_scale=scale,
                       cash_in_lieu=np.ones((T, 1)))
    inp.cash_in_lieu[10, 0] = 0.125                  # the event's share ratio
    r = run_engine(inp, _settings(fractional_shares=False))
    traded_before = r.quantities["X"].iloc[9] * 8.0
    assert traded_before == pytest.approx(round(traded_before))            # whole shares before
    after = r.quantities["X"].iloc[10]
    assert after == pytest.approx(int(r.quantities["X"].iloc[9]))         # whole post-split shares
    lieu = r.events[r.events["type"] == "cash_in_lieu"]
    assert len(lieu) == 1 and lieu["amount"].iloc[0] == pytest.approx((r.quantities["X"].iloc[9] - after) * 80.0)
    # LOW 1: per_unit is the TRADED price of the share after the event (engine price / share_scale)
    assert lieu["per_unit"].iloc[0] == pytest.approx(80.0 / 1.0)
    assert r.timeseries["equity"].iloc[10] == pytest.approx(r.timeseries["equity"].iloc[9])
    assert identity_holds(r)


def test_itub_like_bonus_on_yahoo_bars_is_never_applied_twice_and_only_the_fraction_is_cashed():
    """Yahoo carries a 10% bonificacao as a split step (prices retro-adjusted): no quantity event; with whole shares
    the fraction (101 -> 111.1 shares) is paid in lieu."""
    days = pd.bdate_range("2024-03-01", periods=6, tz="UTC")
    bars = pd.DataFrame({"open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "dividends": 0.0,
                         "split_ratio": [1, 1, 1.1, 1, 1, 1]}, index=days)
    rows = [ca.make_record("yahoo", "embedded_bars", f"embedded:split:{days[2].date()}", "split", days[2].date(),
                           ratio_new=1.1, ratio_old=1.0),
            ca.make_record("yahoo", "dataset", "y:sd", "stock_dividend", days[2].date(), ratio_new=11, ratio_old=10)]
    led = _ledger(rows)
    factors, skipped = ce.stock_dividend_factors(bars, led, "yahoo")
    assert factors == {} and "carry" in skipped[0]["reason"]
    T = len(IDX)
    c = np.full((T, 1), 10.0 / 1.1)                  # adjusted (as of download) before the bonus = traded / 1.1
    scale = np.ones((T, 1))
    scale[:10] = 1 / 1.1                              # traded = adjusted x 1.1 before the bonus
    lieu = np.ones((T, 1))
    lieu[10, 0] = 1.1
    W = np.full((T, 1), 101 * 10.0 / 10_000.0 + 1e-6)
    inp = EngineInputs(IDX, ["X"], c.copy(), c.copy(), W, np.zeros(T), share_scale=scale, cash_in_lieu=lieu)
    r = run_engine(inp, _settings(fractional_shares=False))
    assert r.quantities["X"].iloc[9] / 1.1 == pytest.approx(101)            # 101 traded shares
    assert r.quantities["X"].iloc[10] == pytest.approx(111)                 # 111 after, 0.1 paid in lieu
    assert r.events[r.events["type"] == "cash_in_lieu"]["quantity"].iloc[0] == pytest.approx(0.1)
    assert identity_holds(r)


# --- ledger -> engine inputs ---------------------------------------------------------------------------------------

def _ledger(records) -> pd.DataFrame:
    return ca.to_frame([{**r.__dict__, "id": i + 1, "asset_id": 1, "provider": r.provider, "status": r.status,
                         "record_hash": "0" * 64, "first_seen_at": "2026-01-01T00:00:00+00:00",
                         "quality_flags": getattr(r, "flags", None) or []}
                        for i, r in enumerate(records)])


def _rec(key, ex, cash=0.5, pay=None, **kw):
    return ca.make_record("alpaca", "dataset", key, "cash_dividend", ex, cash_amount=cash, cash_currency="USD",
                          payment_date=pay, **kw)


def _bars(days, div=None, split=None, close=100.0):
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "dividends": 0.0,
                       "split_ratio": 1.0}, index=days)
    for d, v in (div or {}).items():
        df.loc[d, "dividends"] = v
    for d, v in (split or {}).items():
        df.loc[d, "split_ratio"] = v
    df.attrs["source"] = {"provider": "alpaca"}
    return df


def test_payment_schedule_splits_a_bar_over_its_records_and_reports_the_missing_dates():
    days = pd.bdate_range("2024-01-01", periods=40, tz="UTC")
    d1, d2, d3 = days[5].date(), days[15].date(), days[25].date()
    led = _ledger([_rec("a", d1, 0.15, d1 + timedelta(days=20)), _rec("b", d1, 0.15, d1 + timedelta(days=30)),
                   _rec("c", d2, 0.5, d2 + timedelta(days=7)), _rec("d", d3, 0.5, None)])
    bars = _bars(days, {days[5]: 0.30, days[15]: 0.5, days[25]: 0.5, days[30]: 0.2})
    sched, missing = ce.payment_schedule(bars, led)
    assert sched[d1] == [(pytest.approx(0.5), d1 + timedelta(days=20)), (pytest.approx(0.5), d1 + timedelta(days=30))]
    assert sched[d2] == [(1.0, d2 + timedelta(days=7))]
    assert missing == [d3, days[30].date()]             # a record without payment date; a bar without any record
    plan = ce.settlement_plan(days, [(0, sched)])
    assert plan[(15, 0)] == [(1.0, int(np.searchsorted(ce._days(days), d2 + timedelta(days=7))))]
    # yahoo bars: no payment date anywhere -> every dividend on the ex-date (the pre-v7 rule)
    y = bars.copy()
    y.attrs["source"] = {"provider": "yahoo"}
    assert ce.payment_schedule(y, led)[0] == {}


def test_stock_dividend_rules_per_provider_factor_and_price_evidence():
    days = pd.bdate_range("2023-04-10", periods=6, tz="UTC")
    ex = days[3].date()
    sd = ca.make_record("alpaca", "dataset", "s", "stock_dividend", ex, ratio_new=11, ratio_old=10,
                        unsupported_reason="reported")
    drop = _bars(days, close=110.0)
    drop.loc[days[3]:, ["open", "close"]] = 100.0
    assert ce.stock_dividend_factors(drop, _ledger([sd]), "alpaca")[0] == {ex: pytest.approx(1.1)}
    # RJF 2023-04-13 pattern: the factor is not in the ledger (only the raw payload 'rate'): never interpreted
    rjf = ca.make_record("alpaca", "dataset", "r", "stock_dividend", ex, delivered_amount=1.3,
                         unsupported_reason="reported")
    f, sk = ce.stock_dividend_factors(drop, _ledger([rjf]), "alpaca")
    assert f == {} and "DATA NOT AVAILABLE" in sk[0]["reason"]
    # no price drop: the prices may already carry it -> not applied
    flat = _bars(days, close=100.0)
    f, sk = ce.stock_dividend_factors(flat, _ledger([sd]), "alpaca")
    assert f == {} and "not consistent" in sk[0]["reason"]
    # a split step on the ex bar: the bars carry it (I1)
    f, sk = ce.stock_dividend_factors(_bars(days, split={days[3]: 1.1}, close=100.0), _ledger([sd]), "alpaca")
    assert f == {} and "I1" in sk[0]["reason"]


def test_mutation_double_application_is_refused(monkeypatch):
    """I1 mutation test: a rule that would apply a quantity event over bars that already carry it must fail."""
    days = pd.bdate_range("2024-03-01", periods=6, tz="UTC")
    split_bars = _bars(days, split={days[2]: 1.1})
    with pytest.raises(ValueError, match="I1"):
        ce.check_not_in_bars("alpaca", split_bars, {days[2].date(): 1.1})
    with pytest.raises(ValueError, match="I1"):
        ce.check_not_in_bars("yahoo", _bars(days), {days[2].date(): 1.1})
    # mutating the provider table to treat Yahoo like Alpaca still cannot apply over a split step
    monkeypatch.setattr(ce, "QUANTITY_EVENT_PROVIDERS", frozenset({"alpaca", "yahoo"}))
    sd = ca.make_record("yahoo", "dataset", "s", "stock_dividend", days[2].date(), ratio_new=11, ratio_old=10)
    yb = split_bars.copy()
    yb.attrs["source"] = {"provider": "yahoo"}
    assert ce.stock_dividend_factors(yb, _ledger([sd]), "yahoo")[0] == {}
    # and a mutated factor function that skips the split check is caught by the guard the runner calls after it
    monkeypatch.setattr(ce, "stock_dividend_factors", lambda b, led, p: ({days[2].date(): 1.1}, []))
    f, _ = ce.stock_dividend_factors(yb, None, "yahoo")
    with pytest.raises(ValueError, match="double application"):
        ce.check_not_in_bars("yahoo", yb, f)


def test_merger_terminal_uses_only_a_record_at_the_end_of_the_listing():
    last = date(2026, 10, 5)
    wbd = ca.make_record("alpaca", "dataset", "m", "merger", date(2026, 10, 6), subtype="acquiree", cash_amount=31.0167,
                         cash_currency="USD", effective_date=date(2026, 10, 6), payload={"kind": "cash_mergers"},
                         unsupported_reason="x")
    terms, why = ce.merger_terminal(_ledger([wbd]), last)
    assert why is None and terms["cash"] == pytest.approx(31.0167) and terms["ratio"] is None
    # COR 2021-12-28 pattern: another security that used the ticker years before the listing's end -> never
    old = ca.make_record("alpaca", "dataset", "c", "merger", date(2021, 12, 28), subtype="acquiree", cash_amount=170.0,
                         cash_currency="USD", effective_date=date(2021, 12, 28), payload={"kind": "cash_mergers"})
    assert ce.merger_terminal(_ledger([old]), last) == (None, None)
    sc = ca.make_record("alpaca", "dataset", "k", "merger", last, subtype="acquiree", cash_amount=220.0,
                        cash_currency="USD", ratio_new=0.91, ratio_old=1.0,
                        payload={"kind": "stock_and_cash_mergers", "acquirer_symbol": "IIVI"})
    terms, _ = ce.merger_terminal(_ledger([sc]), last)
    assert terms["ratio"] == pytest.approx(0.91) and terms["acquirer_symbol"] == "IIVI"
    assert ce.merger_terminal(_ledger([wbd, sc]), last)[0] is None          # two candidates: ambiguous


def test_foreign_cash_absent_from_the_bars_is_returned_for_conversion():
    days = pd.bdate_range("2024-01-01", periods=10, tz="UTC")
    eur = ca.make_record("alpaca", "dataset", "e", "cash_dividend", days[4].date(), cash_amount=0.8,
                         cash_currency="EUR")
    led = _ledger([eur])
    led["quality_flags"] = json.dumps([{"code": "currency_differs_from_listing"}])
    add, amb = ce.foreign_cash_events(_bars(days), led, "USD")
    assert [(a["ex_date"], a["amount"], a["currency"]) for a in add] == [(days[4].date(), 0.8, "EUR")] and amb == []
    add, amb = ce.foreign_cash_events(_bars(days, {days[4]: 0.8}), led, "USD")      # carried unconverted?
    assert add == [] and amb[0]["bar_dividend"] == 0.8


# --- knowledge guard of decisions ----------------------------------------------------------------------------------

def _kframe(rows):
    df = pd.DataFrame([{c: None for c in KNOWLEDGE_COLUMNS} | r for r in rows], columns=KNOWLEDGE_COLUMNS)
    return df


def test_an_event_not_yet_usable_is_not_visible_to_the_decision():
    days = pd.bdate_range("2024-01-01", periods=20, tz="UTC")
    bars = _bars(days, {days[5]: 1.0, days[12]: 2.0})
    base = {"provider": "alpaca", "rule_version": xr.KNOWLEDGE_RULE_V7, "superseded_at": None}
    kf = _kframe([{**base, "ex_date": days[5].date().isoformat(), "knowledge_basis": "provider_announcement",
                   "usable_from": days[8].date().isoformat()},                 # synthetic: usable AFTER the ex bar
                  {**base, "ex_date": days[12].date().isoformat(), "knowledge_basis": "ex_bar_open",
                   "usable_from": days[12].date().isoformat()}])
    s, stats = ce.visible_dividends(bars, kf, "alpaca", accept=ce.DEFAULT_KNOWLEDGE_BASES + ("ex_bar_open",),
                                    rule_version=xr.KNOWLEDGE_RULE_V7)
    assert s.iloc[5] == 0.0 and s.iloc[8] == 1.0 and s.iloc[12] == 2.0
    assert stats["moved"] == [{"ex_date": days[5].date().isoformat(), "usable_from": days[8].date().isoformat()}]
    # a row of another knowledge rule version is not used: the ex bar (the pre-v7 rule)
    s2, st2 = ce.visible_dividends(bars, kf, "alpaca", accept=ce.DEFAULT_KNOWLEDGE_BASES + ("ex_bar_open",),
                                   rule_version="knowledge_v9")
    assert s2.equals(bars["dividends"]) and st2["other_rule_version"] == 2
    # the same label but another REVISION of the rule (detail.rule_revision): not used either - a later revision of the
    # knowledge rule never changes a rules_v7 run silently
    kf3 = kf.copy()
    kf3["detail"] = '{"rule_revision":4}'
    s3, st3 = ce.visible_dividends(bars, kf3, "alpaca", accept=ce.DEFAULT_KNOWLEDGE_BASES + ("ex_bar_open",),
                                   rule_version=xr.KNOWLEDGE_RULE_V7, rule_revision=3)
    assert s3.equals(bars["dividends"]) and st3["other_rule_version"] == 2
    kf3["detail"] = '{"rule_revision":3}'
    assert ce.visible_dividends(bars, kf3, "alpaca", accept=ce.DEFAULT_KNOWLEDGE_BASES + ("ex_bar_open",),
                                rule_version=xr.KNOWLEDGE_RULE_V7, rule_revision=3)[1]["moved"]
    # no knowledge at all: the column itself, bit for bit
    assert ce.visible_dividends(bars, None, "alpaca", accept=("ex_bar_open",), rule_version=None)[0].equals(
        bars["dividends"])


def test_text_tier_is_opt_in_and_refusing_it_never_makes_an_event_visible_earlier():
    days = pd.bdate_range("2021-01-04", periods=30, tz="UTC")
    bars = _bars(days, {days[20]: 1.0})
    bars.attrs["source"] = {"provider": "yahoo"}
    kf = _kframe([{"provider": "yahoo", "rule_version": xr.KNOWLEDGE_RULE_V7, "superseded_at": None,
                   "ex_date": days[20].date().isoformat(), "knowledge_basis": "cvm_ipe_text_match",
                   "usable_from": days[10].date().isoformat()}])
    default, st = ce.visible_dividends(bars, kf, "yahoo", accept=ce.DEFAULT_KNOWLEDGE_BASES + ("ex_bar_open",),
                                       rule_version=xr.KNOWLEDGE_RULE_V7)
    assert st["text_tier_refused"] == 1 and default.equals(bars["dividends"])
    opt_in, st = ce.visible_dividends(bars, kf, "yahoo", accept=(*ce.DEFAULT_KNOWLEDGE_BASES, ce.TEXT_TIER,
                                                                 "ex_bar_open"), rule_version=xr.KNOWLEDGE_RULE_V7)
    assert st["text_tier_accepted"] == 1
    assert opt_in.equals(bars["dividends"])        # trailing criteria count from the ex bar: never earlier
    assert ce.TEXT_TIER not in ce.DEFAULT_KNOWLEDGE_BASES


# --- rules ---------------------------------------------------------------------------------------------------------

def test_rules_v7_record_and_older_rules_do_not_use_the_ledger():
    assert xr.DEFAULT_RULES_NEW_RUNS == xr.RULES_V12          # engine 0.18.0 (V12): v12 = v11 + lifecycle + delay; engine 0.17.0 (B4.2c): v11 = v10 + slippage side + cap; engine 0.16.0: rules_v10 = rules_v9 + F0.3; rules_v9 = rules_v8 (= v7 + Brazilian values) + pin
    rec = xr.record(xr.RULES_V7)
    assert rec["corporate_actions"] == "ledger_v1" and rec["event_knowledge"] == xr.KNOWLEDGE_RULE_V7 == "knowledge_v2"
    assert rec["event_knowledge_revision"] == xr.KNOWLEDGE_REVISION_V7 == "3" and xr.knowledge_revision(xr.RULES_V7) == 3
    assert {k: v for k, v in rec.items()
            if k not in ("version", "corporate_actions", "event_knowledge", "event_knowledge_revision")} == \
        {k: v for k, v in xr.record(xr.RULES_V6).items() if k != "version"}
    assert xr.version_of_record(rec) == xr.RULES_V7
    assert xr.ledger_accounting(xr.RULES_V7)
    assert not any(xr.ledger_accounting(v) for v in xr.VERSIONS if v not in ("rules_v7", "rules_v8", "rules_v9", "rules_v10", "rules_v11",
                                                                             "rules_v12"))
    assert xr.knowledge_rule(xr.RULES_V6) is None


# --- property: accounting invariants on random scenarios ------------------------------------------------------------

@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10_000), frac=st.booleans(), short=st.booleans())
def test_property_identity_and_no_dividend_counted_twice(seed, frac, short):
    rng = np.random.default_rng(seed)
    T, N = 60, 2
    idx = pd.bdate_range("2024-01-01", periods=T, tz="UTC")
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.004, (T, N)))
    W = np.zeros((T, N))
    for t in range(0, T, 9):
        W[t:] = rng.uniform(-0.6 if short else 0.0, 0.8, N)
    income = np.zeros((T, N))
    plan = {}
    for _ in range(4):
        i, j = int(rng.integers(1, T)), int(rng.integers(0, N))
        income[i, j] = float(rng.uniform(0.1, 2.0))
        cut = float(rng.uniform(0.2, 0.8))
        plan[(i, j)] = [(cut, i + int(rng.integers(0, 15))), (1 - cut, i + int(rng.integers(0, 80)))]
    qf = np.ones((T, N))
    qf[int(rng.integers(5, T)), 0] = 1.05
    scale = np.where(np.arange(T)[:, None] < T // 2, 2.0, 1.0) * np.ones((T, N))
    lieu = np.ones((T, N))
    lieu[T // 2] = 0.5                                   # a 1:2 reverse split (share_scale 2 -> 1)
    rf = np.r_[0.0, np.full(T - 1, 0.0003)]
    inp = EngineInputs(idx, ["A", "B"], open_, close, W, rf, income=income, income_settlement=plan,
                       quantity_factor=qf, cash_in_lieu=lieu, share_scale=scale,
                       financing_per_bar=rf + 0.0001, borrow_per_bar=np.r_[0.0, np.full(T - 1, 0.0001)])
    r = run_engine(inp, EngineSettings(initial_capital=10_000.0, commission=0.001, slippage=0.0005,
                                       fractional_shares=frac, max_leverage=1.5, interest_on_cash=True,
                                       short_rebate=0.3))
    ts = r.timeseries
    # identity, bar by bar
    d = np.diff(np.r_[10_000.0, ts["equity"].to_numpy()])
    rhs = (r.asset_pnl.sum(axis=1) + ts["interest"] + ts["financing"] + ts["borrow_fee"] - ts["trading_costs"])
    assert np.max(np.abs(d - rhs.to_numpy())) < 1e-7
    # cash + positions + receivables = equity
    mark = pd.DataFrame(close, index=idx).ffill().to_numpy()
    pos = (r.quantities.to_numpy() * mark).sum(axis=1)
    np.testing.assert_allclose(ts["cash"] + pos + ts["income_receivable"], ts["equity"], rtol=1e-12, atol=1e-7)
    # every dividend once: accrued = settled + immediate + pending
    ev = r.events
    accrued = ev.loc[ev["type"] == "income", "amount"].sum()
    settled = ev.loc[ev["type"] == "income_settled", "amount"].sum()
    pending = sum(x["amount"] for x in r.receivables)
    immediate = sum(float(p["amount"]) * sh for p in ev[ev["type"] == "income"].to_dict("records")
                    for sh, pb in plan[(int(np.flatnonzero(idx == p["ts"])[0]), ["A", "B"].index(p["symbol"]))]
                    if pb <= int(np.flatnonzero(idx == p["ts"])[0]))
    assert accrued == pytest.approx(settled + immediate + pending, abs=1e-8)
    assert ts["income_receivable"].iloc[-1] == pytest.approx(pending, abs=1e-8)


# --- paper broker parity ---------------------------------------------------------------------------------------------

def test_paper_broker_accrues_and_pays_like_the_engine():
    s = Settings(commission=0.0, slippage=0.0, fractional_shares=False, interest_on_cash=False,
                 ledger_accounting=True)
    st_ = State(cash=10_000.0)
    days = [f"2024-01-0{d}T00:00:00+00:00" for d in range(1, 9)]
    bar = {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0}
    process_bar(st_, days[0], {"X": dict(bar)}, s)
    decide(st_, days[0], {"X": 1.0}, False, s)
    process_bar(st_, days[1], {"X": dict(bar)}, s)
    q = st_.qty["X"]
    ev = process_bar(st_, days[2], {"X": {**bar, "dividend": 1.0, "dividend_pay": [[1.0, "2024-01-06"]]}}, s)
    assert [e["type"] for e in ev if e["type"].startswith("dividend")] == ["dividend_accrued"]
    assert st_.receivable() == pytest.approx(q) and st_.equity() == pytest.approx(st_.cash + q * 100 + q)
    cash_before = st_.cash
    process_bar(st_, days[4], {"X": dict(bar)}, s)
    assert st_.cash == cash_before
    ev = process_bar(st_, days[5], {"X": dict(bar)}, s)
    assert [e["type"] for e in ev if e["type"] == "dividend_paid"] == ["dividend_paid"]
    assert st_.cash == pytest.approx(cash_before + q) and not st_.receivables
    assert "receivables" not in st_.to_dict()          # an account without receivables keeps its state shape
    # split 3:2 with whole shares -> the fraction is paid in lieu at the open
    st_.qty["X"] = 101.0
    ev = process_bar(st_, days[6], {"X": {**bar, "open": 66.0, "split": 1.5}}, s)
    lieu = [e for e in ev if e["type"] == "cash_in_lieu"]
    assert st_.qty["X"] == 151.0 and lieu[0]["amount"] == pytest.approx(0.5 * 66.0)
    # rules <= v6 (ledger_accounting False): cash on the ex-date, fractions kept - unchanged
    old = Settings(commission=0.0, slippage=0.0, fractional_shares=False, interest_on_cash=False)
    s2 = State(cash=0.0, qty={"X": 101.0}, last_close={"X": 100.0}, last_ts=days[0])
    ev = process_bar(s2, days[1], {"X": {**bar, "split": 1.5, "dividend": 1.0, "dividend_pay": [[1.0, "2024-02-01"]]}},
                     old)
    assert s2.qty["X"] == 151.5 and s2.cash == pytest.approx(151.5) and not s2.receivables


# --- audit B3.6.5 (2026-10-22): regressions ------------------------------------------------------------------------

def test_m1_total_return_reinvestment_fraction_is_never_sold_by_a_split():
    """WMT 3:1 2024-02-26 / BBAS3 2:1 pattern (auditor's ``v6v7.py``): under total return the position in shares as
    traded is fractional from the reinvested dividends (100.965 shares); an integer split creates NO fraction - only
    (whole shares before x ratio) counts, the reinvestment part stays as the project keeps it (fractional)."""
    T = len(IDX)
    c = np.full((T, 1), 100.0)
    scale = np.ones((T, 1))
    scale[:5] = 1.0 / 3.0                          # traded = adjusted x 3 before the split (bought on bar 1)
    scale[5:10] = 1.0 / 3.0 * 1.00965              # a dividend reinvested on bar 5: 100 bought -> 100.965 as traded
    scale[10:] = 1.00965
    W = np.full((T, 1), 0.9)
    lieu = np.ones((T, 1))
    lieu[10, 0] = 3.0
    r = run_engine(EngineInputs(IDX, ["X"], c.copy(), c.copy(), W, np.zeros(T), share_scale=scale, cash_in_lieu=lieu),
                   _settings(fractional_shares=False))
    held = r.quantities["X"].iloc[9] * scale[9, 0]
    assert abs(held - round(held)) > 0.01                   # the reinvestment fraction exists before the split
    assert not (r.events["type"] == "cash_in_lieu").any()
    assert r.quantities["X"].iloc[10] == r.quantities["X"].iloc[9]
    # a 1.1 bonus on the same position: only whole x 1.1 - floor; the reinvestment fraction is kept
    lieu[10, 0] = 1.1
    r2 = run_engine(EngineInputs(IDX, ["X"], c.copy(), c.copy(), W, np.zeros(T), share_scale=scale, cash_in_lieu=lieu),
                    _settings(fractional_shares=False))
    before = r2.quantities["X"].iloc[9] * scale[9, 0]
    whole = int(before)
    frac = whole * 1.1 - int(whole * 1.1 + 1e-9)
    ev = r2.events[r2.events["type"] == "cash_in_lieu"]
    assert (len(ev) == 1 and ev["quantity"].iloc[0] == pytest.approx(frac)) or (frac < 1e-9 and ev.empty)
    assert identity_holds(r2)


def test_m2_foreign_record_next_to_a_local_one_is_never_summed():
    """The auditor's ``repro_foreign.py``: a USD record (in the bars) and a GBP record of the SAME ex-date - the GBP
    amount is NOT added (it may be the same distribution stated twice): ambiguous, reported."""
    days = pd.bdate_range("2024-01-01", periods=10, tz="UTC")
    usd = ca.make_record("alpaca", "dataset", "u", "cash_dividend", days[4].date(), cash_amount=0.5, cash_currency="USD")
    gbp = ca.make_record("alpaca", "dataset", "g", "cash_dividend", days[4].date(), cash_amount=0.4, cash_currency="GBP")
    led = _ledger([usd, gbp])
    led["quality_flags"] = [json.dumps([]), json.dumps([{"code": "currency_differs_from_listing"}])]
    add, amb = ce.foreign_cash_events(_bars(days, {days[4]: 0.5}), led, "USD")
    assert add == [] and amb[0]["event_key"] == "g" and amb[0]["listing_currency_records"] == 1
    # bar without dividend but a local record on the date: still ambiguous (never summed)
    add, amb = ce.foreign_cash_events(_bars(days), led, "USD")
    assert add == [] and len(amb) == 1


def test_foreign_cash_is_scheduled_by_its_own_payment_date():
    days = pd.bdate_range("2024-01-01", periods=30, tz="UTC")
    pay = days[4].date() + timedelta(days=21)
    bars = _bars(days, {days[4]: 0.9})              # the converted foreign amount, on a date with no local dividend
    sched, missing = ce.payment_schedule(bars, _ledger([]),
                                         foreign=[{"ex_date": days[4].date(), "amount": 0.9, "payment_date": pay}])
    assert sched == {days[4].date(): [(1.0, pay)]} and missing == []
    sched, missing = ce.payment_schedule(bars, _ledger([]),
                                         foreign=[{"ex_date": days[4].date(), "amount": 0.9, "payment_date": None}])
    assert sched == {} and missing == [days[4].date()]


def test_low10_payment_before_ex_or_too_late_is_reported():
    days = pd.bdate_range("2024-01-01", periods=40, tz="UTC")
    d1, d2 = days[5].date(), days[15].date()
    led = _ledger([_rec("a", d1, 0.5, d1 - timedelta(days=3)), _rec("b", d2, 0.5, d2 + timedelta(days=200))])
    anomalies: list = []
    sched, _ = ce.payment_schedule(_bars(days, {days[5]: 0.5, days[15]: 0.5}), led, anomalies=anomalies)
    assert [a["kind"] for a in anomalies] == ["before_ex", f"more_than_{ce.PAYMENT_DELAY_LIMIT_DAYS}_days"]
    plan = ce.settlement_plan(days, [(0, sched)])
    assert plan[(5, 0)] == [(1.0, 5)]                  # a payment before the ex-date is cash on the ex bar


def test_low4_stock_dividend_respects_the_backfill_interval():
    days = pd.bdate_range("2023-04-10", periods=6, tz="UTC")
    ex = days[3].date()
    sd = ca.make_record("alpaca", "dataset", "s", "stock_dividend", ex, ratio_new=11, ratio_old=10)
    drop = _bars(days, close=110.0)
    drop.loc[days[3]:, ["open", "close"]] = 100.0
    bf = {"spliced": True, "provider": "yahoo", "boundary": days[5].date().isoformat()}    # ex before the boundary
    f, sk = ce.stock_dividend_factors(drop, _ledger([sd]), "alpaca", bf)
    assert f == {} and "backfill" in sk[0]["reason"]
    assert ce.stock_dividend_factors(drop, _ledger([sd]), "alpaca")[0] == {ex: pytest.approx(1.1)}


def test_low2_merger_status_and_payable_date():
    last = date(2026, 10, 5)
    kw = dict(subtype="acquiree", cash_amount=31.0, cash_currency="USD", effective_date=date(2026, 10, 6),
              payload={"kind": "cash_mergers"})
    ann = ca.make_record("alpaca", "dataset", "m", "merger", date(2026, 10, 6), status="announced", **kw)
    assert ce.merger_terminal(_ledger([ann]), last) == (None, None)            # only an implemented merger
    imp = ca.make_record("alpaca", "dataset", "m", "merger", date(2026, 10, 6), payment_date=date(2026, 10, 7), **kw)
    terms, _ = ce.merger_terminal(_ledger([imp]), last)
    assert terms["payment_date"] == date(2026, 10, 7) and terms["currency"] == "USD"


def test_low2_redemption_paid_on_its_payable_bar_is_a_receivable_until_then():
    T = len(IDX)
    c = np.full((T, 2), 100.0)
    c[21:, 0] = np.nan                                   # asset 0 ends on bar 20 (delisted)
    W = np.zeros((T, 2))
    W[:, 0], W[:, 1] = 0.5, 0.4
    inp = EngineInputs(IDX, ["A", "B"], c.copy(), c.copy(), W, np.zeros(T), redemption=np.array([20, -1]),
                       redemption_value=np.array([110.0, np.nan]), redemption_pay_bar=np.array([24, -1]))
    r = run_engine(inp, _settings())
    ts = r.timeseries
    q = r.quantities["A"].iloc[19]
    assert ts["income_receivable"].iloc[20:24].tolist() == pytest.approx([q * 110.0] * 4)
    assert ts["income_receivable"].iloc[24] == 0.0
    assert ts["cash"].iloc[24] - ts["cash"].iloc[23] == pytest.approx(q * 110.0)
    assert identity_holds(r)
