"""V12 - rules_v12 through the runner and the paper service, on the synthetic multi-asset world (``multi_asset_world``: a B3
stock, a US stock, quarterly futures contracts in USD x1000 - TCLH2024 registered BEFORE it expired, so its ``delisted_at`` is
None -, CDI and PTAX) plus a Tesouro Prefixado (LTN, PU, face 1 000) maturing on a SATURDAY whose stored bars stop on the Friday before.

Every number is SYNTHETIC; the world lives in a transaction rolled back at the end. Each case runs the SAME configuration under
rules_v11 (``execution_rules="rules_v11"``: the behaviour every existing record keeps) and rules_v12 (the default of new runs):

1. a futures contract held through its last trade date: v12 settles it at the start of that bar (no dead notional afterwards),
   v11 keeps a dead quantity whose notional stays in the exposure; identical bars before it, same config_hash / dataset_hash;
   ``delisting_value = "zero"`` with a recorded delisting: v11 settles at 0, v12 at the close (= the run without a delisting);
   stored data ending before the last trade date: v12 settles there at the last close (no margin);
2. the LTN maturing on a Saturday: v11 ``redemption_missing`` (held at its last price forever), v12 redeemed on Monday at 1 000;
3. a continuous future at the data edge: v11 rolls early (and differently once more data are stored), v12 holds the front contract
   and is reproducible;
4. ``execution_delay``: orders k bars after their decision; 1 = unset (same config_hash, same numbers); refused under v11;
5. paper (rules_v12 account, maintenance margin AND delisting_value zero with a contract - both refused before rules_v12): advanced
   day by day around the settlements = the rules_v12 backtest; refusals kept (continuous futures, execution_delay)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, DataIngestion, DataProvider, FixedIncomeQuote, PaperNav, PriceBar
from lmf_quant.fixed_income.instruments import tesouro_instrument
from lmf_quant.fixed_income.sync import upsert_instrument
from lmf_quant.paper import broker as pb
from lmf_quant.services import paper
from tests.integration.multi_asset_world import DATA_START, build_world, sessions
from tests.integration.test_portfolio_research_runs import _client

pytestmark = pytest.mark.integration
TODAY = date(2026, 9, 24)
B3, US = "TSTB3:BVMF", "TSTUS:XNYS"
FUT, LTD = "TCLH2024", date(2024, 2, 20)
MAT = date(2024, 6, 15)                                   # a Saturday
LTN = f"LTN-{MAT:%Y%m%d}"
BASE = dict(strategy="BUY_AND_HOLD", parameters={}, start_date=date(2023, 9, 1), end_date=date(2024, 9, 30),
            initial_capital=1_000_000, currency="BRL", commission=0.0005, slippage=0.0007, fixed_fee=2.0, risk_free="CDI",
            execution="next_open", price_adjustment="cash_income", portfolio={"method": "equal_weight", "rebalance": "M"})
CAL_SPEC = {"underlying": "TCL", "venue": "XNYM", "roll_rule": "calendar", "roll_days": 5, "price_adjustment": "back_adjusted"}
TOL = 1e-9


def add_ltn(s: Session) -> None:
    """A Tesouro Prefixado (LTN: PU, PRE, face 1 000, no coupon) maturing on Saturday 2024-06-15; SYNTHETIC PU bars (bid = close,
    ask 0.1% above) on BVMF sessions up to Friday 2024-06-14 - no bar on the maturity date."""
    prov = repo.get_provider(s, "tesouro_direto") or DataProvider(code="tesouro_direto", name="Tesouro Direto")
    s.add(prov)
    s.flush()
    a = upsert_instrument(s, tesouro_instrument("Tesouro Prefixado", MAT), "tesouro_direto", "TESOURO_DIRETO", TODAY,
                          schedule_start=DATA_START, schedule_start_rule="synthetic test world")
    bv = sessions("BVMF")
    days = bv[bv.date < MAT]
    pu = 1000.0 / (1.11 ** ((len(days) - np.arange(len(days))) / 252.0))       # accrues to ~1000 at the maturity
    repo.upsert_bars(s, a.id, "1d", prov.id, pd.DataFrame(
        {"open": pu, "high": pu, "low": pu, "close": pu, "adj_close": np.nan, "volume": 0.0, "dividends": 0.0,
         "split_ratio": 1.0, "bid": pu, "ask": pu * 1.001}, index=days))
    now = datetime.now(UTC)
    s.add(DataIngestion(asset_id=a.id, provider_code="tesouro_direto", source_id=a.symbol, frequency="1d",
                        requested_start=date(1990, 1, 1), requested_end=date(2030, 12, 31), rows=len(days), status="success",
                        finished_at=now))
    for d, p in zip(days, pu, strict=True):
        s.add(FixedIncomeQuote(asset_id=a.id, date=d.date(), bid_rate=11.0, ask_rate=10.9, bid_price=float(p),
                               ask_price=float(p) * 1.001, reference_price=float(p), provider_code="tesouro_direto",
                               retrieved_at=now))
    s.flush()


@pytest.fixture(scope="module")
def w12(db_engine, tmp_path_factory):
    conn = db_engine.connect()
    trans = conn.begin()
    s = Session(bind=conn, join_transaction_mode="create_savepoint", expire_on_commit=False)
    try:
        build_world(s, tmp_path_factory.mktemp("imports"))
        add_ltn(s)
        # TCLH2024 registered BEFORE it expired (the case of the P7 audit H1): the register records no delisting
        fut = repo.get_asset_by_symbol(s, FUT)
        fut.delisted_at, fut.is_active = None, True
        s.flush()
        yield s
    finally:
        s.close()
        trans.rollback()
        conn.close()


def data(s) -> MarketDataService:
    return MarketDataService(s, today=TODAY)


def run(s, rules: str | None = None, **cfg):
    return BacktestRunner(s, data(s), execution_rules=rules, enforce_strategy_version=False).run(
        BacktestConfig(**{**BASE, **cfg}), persist=False)


def ts_before(out, day: date) -> pd.DataFrame:
    t = out.engine.timeseries
    return t[t.index.date < day]


# --- 1. futures --------------------------------------------------------------------------------------------------------------------

def test_futures_contract_settles_on_its_last_trade_date_under_v12_only(w12):
    cfg = dict(assets=[B3, FUT], maintenance_margin=0.3, end_date=date(2024, 5, 31))
    v11, v12 = run(w12, "rules_v11", **cfg), run(w12, **cfg)
    assert v12.backtest.data_snapshot["execution_rules"]["version"] == "rules_v12"
    assert v11.backtest.config_hash == v12.backtest.config_hash and v11.backtest.dataset_hash == v12.backtest.dataset_hash
    red = v12.backtest.data_snapshot["redemptions"][FUT]
    assert red == {"last_trade_date": "2024-02-20", "bar": "2024-02-20T00:00:00+00:00", "value": "final_settlement",
                   "stale_price": False, "timing": "after_close", "rule": "last_trade_date_v1"}
    assert FUT not in v11.backtest.data_snapshot["redemptions"]
    q11, q12 = v11.engine.quantities[FUT], v12.engine.quantities[FUT]
    after = q12.index.date >= LTD
    assert (q12[after] == 0).all() and q12[~after].abs().max() > 0
    assert (q11[q11.index.date > LTD].abs() > 0).all()                    # v11: a DEAD quantity after the last trade date
    # v11's dead notional stays in the gross exposure (what the margin and band tests read); v12's does not
    g11, g12 = v11.engine.timeseries["gross_exposure"], v12.engine.timeseries["gross_exposure"]
    later = g12.index.date > LTD
    assert (g11[later] > g12[later] + 0.05).all()
    # identical bars before the last trade date (the rule changes nothing before it); on it, equity and cash too (settled after its
    # close) - only the exposure differs: the settled contract is no longer in it at that close
    pd.testing.assert_frame_equal(ts_before(v11, LTD), ts_before(v12, LTD), check_exact=True)
    codes = {w["code"] for w in v12.backtest.warnings}
    assert "futures_settled" in codes


def test_delisting_value_zero_does_not_apply_to_futures_under_v12(w12):
    a = repo.get_asset_by_symbol(w12, FUT)
    cfg = dict(assets=[B3, FUT], end_date=date(2024, 5, 31), delisting_value="zero")
    plain12 = run(w12, **cfg)
    a.delisted_at = LTD                                                  # the register records the delisting
    w12.flush()
    try:
        v11, v12 = run(w12, "rules_v11", **cfg), run(w12, **cfg)
    finally:
        a.delisted_at = None
        w12.flush()
    eq11, eq12 = v11.engine.timeseries["equity"], v12.engine.timeseries["equity"]
    pd.testing.assert_series_equal(eq12, plain12.engine.timeseries["equity"], check_exact=True)   # delisted or not: the same
    on = eq12.index.date == LTD
    assert float(eq11[on].iloc[0]) < float(eq12[on].iloc[0]) - 1_000.0   # v11 settled the contract at price 0
    red = v11.engine.events[(v11.engine.events["type"] == "redemption") & (v11.engine.events["symbol"] == FUT)]
    assert len(red) == 1 and red["per_unit"].iloc[0] == 0.0


def test_stored_data_ending_before_the_last_trade_date_settles_there_at_the_last_close(w12):
    a = repo.get_asset_by_symbol(w12, FUT)
    cut = date(2024, 2, 14)
    nested = w12.begin_nested()
    try:
        w12.execute(delete(PriceBar).where(PriceBar.asset_id == a.id, PriceBar.ts > datetime(2024, 2, 14, 23, tzinfo=UTC)))
        out = run(w12, assets=[B3, FUT], end_date=date(2024, 5, 31))
    finally:
        nested.rollback()
    red = out.backtest.data_snapshot["redemptions"][FUT]
    assert red["stale_price"] is True and red["value"] == "last_close" and red["bar"].startswith("2024-02-20")
    ev = out.engine.events[(out.engine.events["type"] == "redemption") & (out.engine.events["symbol"] == FUT)]
    assert len(ev) == 1 and ev["ts"].iloc[0].date() == LTD
    # the final settlement adds no margin: the contract's P&L on the settlement bar is exactly 0
    assert float(out.engine.asset_pnl[FUT][out.engine.asset_pnl.index.date == LTD].iloc[0]) == 0.0
    assert (out.engine.quantities[FUT][out.engine.quantities.index.date >= LTD] == 0).all()
    assert any(w["code"] == "futures_settled" and "last close of 2024-02-14" in w["message"] for w in out.backtest.warnings)
    assert cut < LTD


# --- 2. a bond maturing on a Saturday -------------------------------------------------------------------------------------------

def test_a_bond_maturing_without_a_bar_is_redeemed_on_the_next_bar_under_v12_only(w12):
    cfg = dict(assets=[B3, LTN], end_date=date(2024, 8, 30))
    v11, v12 = run(w12, "rules_v11", **cfg), run(w12, **cfg)
    assert any(w["code"] == "redemption_missing" for w in v11.backtest.warnings)
    q11 = v11.engine.quantities[LTN]
    assert (q11[q11.index.date > MAT].abs() > 0).all()                   # v11: held at its last price forever
    info = v12.backtest.data_snapshot["redemptions"][LTN]
    assert info["value"] == "contractual" and info["amount_per_unit"] == 1000.0 and info["bar"].startswith("2024-06-17")
    ev = v12.engine.events[(v12.engine.events["type"] == "redemption") & (v12.engine.events["symbol"] == LTN)]
    assert len(ev) == 1 and ev["ts"].iloc[0].date() == date(2024, 6, 17) and ev["per_unit"].iloc[0] == 1000.0
    held = float(v12.engine.quantities[LTN][v12.engine.quantities.index.date == date(2024, 6, 14)].iloc[0])
    assert ev["amount"].iloc[0] == pytest.approx(held * 1000.0, rel=1e-15)
    assert any(w["code"] == "maturity_next_bar" for w in v12.backtest.warnings)
    assert not any(w["code"] == "redemption_missing" for w in v12.backtest.warnings)
    pd.testing.assert_frame_equal(ts_before(v11, date(2024, 6, 15)), ts_before(v12, date(2024, 6, 15)), check_exact=True)


# --- 3. continuous futures at the data edge ---------------------------------------------------------------------------------------

def test_continuous_future_at_the_data_edge_v11_fails_v12_holds_and_is_reproducible(w12):
    cme = sessions("CMES")
    # the front contract in May 2024 is TCLM2024 (delivery 2024-06-01): its last trade date and the calendar deadline
    ltd = date(2024, 5, 20) if date(2024, 5, 20) in set(cme.date) else cme[cme.date <= date(2024, 5, 20)][-1].date()
    s0 = cme[cme.date <= ltd]
    deadline, edge = s0[-6].date(), s0[-8].date()
    cfg = dict(assets=["TCL.C", B3], continuous_futures={"TCL.C": CAL_SPEC}, portfolio=None, start_date=date(2024, 1, 2),
               end_date=edge + timedelta(days=25))
    full11, full12 = run(w12, "rules_v11", **cfg), run(w12, **cfg)
    nested = w12.begin_nested()
    try:
        ids = [a.id for a in w12.scalars(select(Asset).where(Asset.symbol.like("TCL%")))]
        w12.execute(delete(PriceBar).where(PriceBar.asset_id.in_(ids),
                                           PriceBar.ts > datetime.combine(edge, datetime.min.time(), tzinfo=UTC) + timedelta(hours=23)))
        # v11: every later contract's deadline is also "5 stored sessions before the edge" -> the build FAILS (the audit's case)
        with pytest.raises(DataUnavailableError, match="is not after the previous roll"):
            run(w12, "rules_v11", **cfg)
        cut12 = run(w12, **cfg)
    finally:
        nested.rollback()
    rolls = lambda out: out.backtest.data_snapshot["futures"]["TCL.C"]["rolls"]        # noqa: E731
    # complete data: both roll TCLM -> TCLU at the calendar deadline... if it is inside the run
    assert [r["date"] for r in rolls(full11) if r["from"] == "TCLM2024"] == [r["date"] for r in rolls(full12) if r["from"] == "TCLM2024"]
    # at the data edge: v12 holds TCLM2024 (pending: the calendar deadline is after the last stored bar) - and its bars equal the
    # full run's (the early v11 roll with two contracts is shown in tests/unit/test_rules_v12_lifecycle.py)
    assert not [r for r in rolls(cut12) if r["from"] == "TCLM2024"]
    assert any(w["code"] == "continuous_roll_pending" and "the data edge" in w["message"] for w in cut12.backtest.warnings)
    # the stock trades on after the chain's edge: no contradictory data_ends for the continuous future (audit H1)
    assert cut12.engine.timeseries.index[-1].date() > edge
    assert not any(w["code"] == "data_ends" and w["message"].startswith("TCL.C") for w in cut12.backtest.warnings)
    eq_full, eq_cut = full12.engine.timeseries["equity"], cut12.engine.timeseries["equity"]
    common = eq_cut.index[eq_cut.index.date <= edge]
    pd.testing.assert_series_equal(eq_full.reindex(common), eq_cut.reindex(common), check_exact=True)
    assert len(common) > 50 and deadline > edge


# --- 4. execution delay ----------------------------------------------------------------------------------------------------------

def test_execution_delay_runs_k_bars_late_and_is_opt_in(w12):
    cfg = dict(assets=[B3, US], end_date=date(2024, 3, 28))
    plain, one, three = run(w12, **cfg), run(w12, **cfg, execution_delay=1), run(w12, **cfg, execution_delay=3)
    assert one.backtest.config_hash == plain.backtest.config_hash and "execution_delay" not in one.backtest.config
    pd.testing.assert_frame_equal(one.engine.timeseries, plain.engine.timeseries, check_exact=True)
    assert "execution_delay" not in plain.backtest.data_snapshot
    rec = three.backtest.data_snapshot["execution_delay"]
    assert rec["bars"] == 3 and rec["rule"] == "decision_bar_v1" and three.backtest.config["execution_delay"] == 3
    idx = three.engine.timeseries.index
    for o in three.engine.orders.itertuples():
        assert idx.get_loc(o.exec_ts) >= idx.get_loc(o.signal_ts) + 3
    assert three.backtest.config_hash != plain.backtest.config_hash
    with pytest.raises(ValidationError, match="execution_delay needs execution rules rules_v12"):
        run(w12, "rules_v11", **cfg, execution_delay=3)


# --- 5. paper ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def acct12(w12):
    cfg = BacktestConfig(**{**BASE, "assets": [B3, FUT, LTN], "maintenance_margin": 0.3, "delisting_value": "zero",
                            "end_date": date(2024, 8, 30), "initial_capital": 10_000_000})     # whole contracts: 8 at 1/3
    stepped = paper.create_account(w12, "v12 em etapas", cfg)
    one = paper.create_account(w12, "v12 de uma vez", cfg)
    d = data(w12)
    steps = [date(2024, 2, 9)] + [date(2024, 2, 12) + timedelta(days=k) for k in range(12)]
    steps += [date(2024, 6, 7)] + [date(2024, 6, 10) + timedelta(days=k) for k in range(10)] + [None]
    for until in steps:
        paper.advance(w12, stepped.id, until, d)
    paper.advance(w12, one.id, None, d)
    w12.flush()
    return {"stepped": stepped, "one": one, "cfg": cfg}


def _navs(s, acct) -> pd.Series:
    rows = s.scalars(select(PaperNav).where(PaperNav.account_id == acct.id).order_by(PaperNav.ts)).all()
    return pd.Series({pd.Timestamp(n.ts): n.equity for n in rows})


def test_a_rules_v12_paper_account_with_margin_and_delisting_zero_equals_the_v12_backtest(w12, acct12):
    s, a, b = w12, acct12["stepped"], acct12["one"]
    assert paper.execution_rules(s, a) == "rules_v12" and paper.paper_model(s, a) == pb.MULTI_ASSET_V1
    na, nb = _navs(s, a), _navs(s, b)
    np.testing.assert_allclose(na.to_numpy(), nb.to_numpy(), rtol=TOL)
    out = BacktestRunner(s, data(s), availability_rule=paper.availability_rule(s, a), execution_rules=paper.execution_rules(s, a),
                         enforce_strategy_version=False, strict_attributes=True).run(
        acct12["cfg"].model_copy(update={"end_date": na.index[-1].date()}), persist=False)
    eq = out.engine.timeseries["equity"]
    assert list(eq.index) == list(na.index)
    rel = float(((na - eq).abs() / eq.abs()).max())
    print(f"\nPAPER = BACKTEST (rules_v12 account, {len(na)} bars): max relative equity difference {rel:.3e}")
    assert rel < TOL
    ev = [e.payload for e in s.scalars(select(paper.PaperEvent).where(paper.PaperEvent.account_id == a.id)
                                       .order_by(paper.PaperEvent.seq))]
    reds = {e["symbol"]: e for e in ev if e["type"] == "redemption"}
    assert any(e["type"] == "fill" and e["symbol"] == FUT for e in ev) and any(e["type"] == "halted" for e in ev) is False
    assert reds[FUT]["ts"].startswith("2024-02-20") and reds[FUT]["margined"] and reds[FUT]["stale_price"] is False
    assert reds[LTN]["ts"].startswith("2024-06-17") and reds[LTN]["value"] == 1000.0 and reds[LTN]["late"] is True
    assert not [e for e in ev if e["type"] == "redemption_missing"]
    eng_red = out.engine.events[out.engine.events["type"] == "redemption"]
    assert sorted((r.symbol, r.ts.isoformat()) for r in eng_red.itertuples()) == sorted((k, e["ts"]) for k, e in reds.items())
    with _client(s) as c:
        rec = c.post(f"/paper/accounts/{a.id}/reconcile").json()
        assert rec["status"] == "ok", rec["checks"]
        inst = c.get(f"/paper/accounts/{a.id}").json()["instruments"]
    assert inst[FUT]["settlement"] == "after_close" and inst[LTN]["matured_unredeemed"] is None     # V12 audit M1


def test_paper_refusals_kept_under_rules_v12(w12):
    base = {**BASE, "assets": [B3, US]}
    with pytest.raises(ValidationError, match="^paper_execution_delay: "):
        paper.create_account(w12, "x", BacktestConfig(**base, execution_delay=2))
    with pytest.raises(ValidationError, match="^paper_continuous_futures: .*does not implement rolls"):
        paper.create_account(w12, "x", BacktestConfig(**{**base, "assets": [B3, "TCL.C"],
                                                         "continuous_futures": {"TCL.C": CAL_SPEC}}))
    with pytest.raises(ValidationError, match="^paper_bands_redeemable: "):
        paper.create_account(w12, "x", BacktestConfig(**{**base, "assets": [B3, FUT], "portfolio": {
            "method": "equal_weight", "rebalance": "M", "drift_band": {"relative": 0.2}}}))


def test_an_existing_rules_v11_account_keeps_its_rules(w12, monkeypatch):
    """An account created under rules_v11 (engine 0.17.0) keeps the v11 instruments: the contract not recorded as delisted settles
    after its last-trade-date close and a v11 account with maintenance margin and such a contract is still refused."""
    monkeypatch.setattr(xr, "DEFAULT_RULES_NEW_RUNS", xr.RULES_V11)
    with pytest.raises(ValidationError, match="^paper_futures_unsettled_margin: "):
        paper.create_account(w12, "x", BacktestConfig(**{**BASE, "assets": [B3, FUT], "maintenance_margin": 0.3}))
    with pytest.raises(ValidationError, match="^paper_futures_delisting_zero: "):
        paper.create_account(w12, "x", BacktestConfig(**{**BASE, "assets": [B3, FUT], "delisting_value": "zero"}))
    old = paper.create_account(w12, "v11", BacktestConfig(**{**BASE, "assets": [B3, FUT]}))
    monkeypatch.setattr(xr, "DEFAULT_RULES_NEW_RUNS", xr.RULES_V12)
    assert paper.execution_rules(w12, old) == "rules_v11"
    i_ = paper.instrument_of(data(w12), paper.execution_rules(w12, old), repo.get_asset_by_symbol(w12, FUT), "BRL")
    assert i_.redeem_at == "close" and i_.maturity_rule == "exact_v0"


def test_a_gap_in_an_expired_front_contract_is_refused_under_v12(w12):
    """V12 audit H1 (the auditor's test_A): TCLM2024's stored bars stop 19 days before its last bar while TCLU / TCLZ have data - a
    GAP, not the data edge. rules_v12 refuses (DATA NOT AVAILABLE) instead of truncating the series and leaving a dead position."""
    a = repo.get_asset_by_symbol(w12, "TCLM2024")
    last = w12.scalars(select(PriceBar.ts).where(PriceBar.asset_id == a.id).order_by(PriceBar.ts.desc())).first()
    cut = pd.Timestamp(last) - pd.Timedelta(days=19)
    cfg = dict(assets=["TCL.C", B3], continuous_futures={"TCL.C": CAL_SPEC}, start_date=date(2023, 6, 1),
               end_date=date(2024, 11, 29), maintenance_margin=0.2)
    nested = w12.begin_nested()
    try:
        w12.execute(delete(PriceBar).where(PriceBar.asset_id == a.id, PriceBar.ts > cut.to_pydatetime()))
        with pytest.raises(DataUnavailableError, match="a gap in TCLM2024's data before its roll session"):
            run(w12, **cfg)
    finally:
        nested.rollback()


def test_settlement_after_the_close_buys_at_the_open_without_that_close(w12):
    """V12 audit M1 at the runner: the contract is settled at its last-trade-date close AFTER that bar's execution; the equity, cash
    and quantities before that bar are those of rules_v11 (contract not delisted, which fills on that bar too)."""
    # rebalance_threshold: drift orders on most bars, so an order in the contract is decided on the bar before its last trade date
    cfg = dict(assets=[B3, FUT], end_date=date(2024, 5, 31), rebalance_threshold=0.002, fractional_shares=True)
    v11, v12 = run(w12, "rules_v11", **cfg), run(w12, **cfg)
    on = v12.engine.timeseries.index.date == LTD
    o_ltd = v12.engine.orders[(v12.engine.orders["symbol"] == FUT) & (v12.engine.orders["exec_ts"].dt.date == LTD)]
    assert len(o_ltd) == 1                       # filled on its last trade date (orders pending into that bar execute)
    # on the last trade date itself: same orders, same close settlement - v12 only adds the final settlement (amount 0)
    o11, o12 = v11.engine.orders, v12.engine.orders
    pd.testing.assert_frame_equal(o11[o11["exec_ts"].dt.date <= LTD].reset_index(drop=True),
                                  o12[o12["exec_ts"].dt.date <= LTD].reset_index(drop=True), check_exact=True)
    assert float(v12.engine.timeseries["cash"][on].iloc[0]) == float(v11.engine.timeseries["cash"][on].iloc[0])
    assert float(v12.engine.timeseries["equity"][on].iloc[0]) == float(v11.engine.timeseries["equity"][on].iloc[0])
    ev = v12.engine.events
    red = ev[(ev["type"] == "redemption") & (ev["symbol"] == FUT)]
    assert len(red) == 1 and red["ts"].iloc[0].date() == LTD
    assert float(v12.engine.asset_pnl[FUT][on].iloc[0]) == float(v11.engine.asset_pnl[FUT][on].iloc[0])


def test_a_default_v12_run_with_a_contract_and_a_split_stock_runs(w12):
    """V12 final audit H1 (the auditor's test_zz_fa_v12_fut_split): a DEFAULT rules_v12 run (no delay) holding a contract through its
    last trade date (settled after the close -> the delayed engine with the flag) AND a stock with a 2:1 split while held (whole
    shares -> cash in lieu). It ran under rules_v11 and crashed under rules_v12 before the fix."""
    from sqlalchemy import update

    nested = w12.begin_nested()
    try:
        a = repo.get_asset_by_symbol(w12, "TSTUS")
        n = w12.execute(update(PriceBar).where(PriceBar.asset_id == a.id, PriceBar.ts >= datetime(2023, 11, 15, tzinfo=UTC),
                                               PriceBar.ts < datetime(2023, 11, 16, tzinfo=UTC)).values(split_ratio=2.0)).rowcount
        w12.flush()
        cfg = dict(assets=[B3, US, FUT], end_date=date(2024, 5, 31), initial_capital=10_000_003)
        v11, v12 = run(w12, "rules_v11", **cfg), run(w12, **cfg)
    finally:
        nested.rollback()
    assert n == 1
    ev = v12.engine.events
    assert ((ev["type"] == "redemption") & (ev["symbol"] == FUT)).sum() == 1
    assert v12.backtest.data_snapshot["redemptions"][FUT]["timing"] == "after_close"
    pd.testing.assert_frame_equal(ts_before(v11, date(2024, 2, 20)), ts_before(v12, date(2024, 2, 20)), check_exact=True)
