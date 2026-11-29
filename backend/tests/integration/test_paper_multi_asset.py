"""P7 - the MIXED paper account: a B3 stock (BRL, dividends), a US stock (USD, converted to the BRL account), a Tesouro Direto
bond (IPCA+ com Juros Semestrais: executable PU Compra / PU Venda, coupons, redemption at maturity inside the window) and a
futures contract (USD, multiplier 1000, daily variation margin, final settlement on its last trade date inside the window),
run through the paper broker in steps - with DAY-BY-DAY advances around the contract's last trade date and the bond's
maturity - and at once, and through the backtest: identical equity, cash, positions and costs. Plus the API (paper model,
instruments, positions, new event types, reconciliation, 422s) and the paper2 contract fixtures.

All prices are SYNTHETIC (``multi_asset_world`` + a seeded Tesouro-like bond); nothing here is market data. The world is
built inside a transaction rolled back at the end.

Canonical fixtures ``backend/tests/fixtures/paper2/*.json``; UI copy ``frontend/src/lib/__fixtures__/paper2/`` (byte-identical,
checked when visible). Regenerate: ``test_print_paper2_fixtures`` (runs only when named) and ``backend/tools/fixtures/p7/write_fixtures_paper2.py``."""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import (
    DataIngestion,
    DataProvider,
    FixedIncomeQuote,
    FixedIncomeTerms,
    PaperEvent,
    PaperFill,
    PaperNav,
)
from lmf_quant.fixed_income.instruments import tesouro_instrument
from lmf_quant.fixed_income.sync import upsert_instrument
from lmf_quant.paper import broker as pb
from lmf_quant.services import paper
from lmf_quant.services.futures import register_contract
from tests.integration.multi_asset_world import DATA_START, SPEC_CF, build_world, sessions
from tests.integration.test_portfolio_fixtures import dumps, normalize
from tests.integration.test_portfolio_research_runs import _client

pytestmark = pytest.mark.integration
HERE = Path(__file__).resolve()
BACKEND_DIR = HERE.parents[1] / "fixtures" / "paper2"
FRONTEND_DIR = HERE.parents[3] / "frontend" / "src" / "lib" / "__fixtures__" / "paper2"
MARK_BEGIN, MARK_END = "===PAPER2_FIXTURE ", "===END_PAPER2_FIXTURE==="
NAMES = ("paper2_account_mixed", "paper2_account_row", "paper2_events_cashflows", "paper2_reconcile_mixed",
         "paper2_422_continuous", "paper2_422_bands_redeemable", "paper2_account_equity_v0",
         # P7 v2 (audit fixes)
         "paper2_422_futures_delisting_zero", "paper2_422_futures_unsettled_margin", "paper2_422_forced_order_cancel",
         "paper2_events_halt")
TODAY = date(2026, 9, 24)
MATURITY = date(2024, 8, 15)
BOND = f"NTNB-{MATURITY:%Y%m%d}"
FUT = "TCLH2024"                                     # last trade date 2024-02-20 (multi_asset_world.last_trade)
B3, US = "TSTB3:BVMF", "TSTUS:XNYS"
MIXED = dict(assets=[B3, US, BOND, FUT], strategy="BUY_AND_HOLD", parameters={}, start_date=date(2023, 9, 1),
             end_date=date(2024, 12, 30), initial_capital=10_000_000, currency="BRL", commission=0.0005, slippage=0.0007,
             fixed_fee=2.0, risk_free="CDI", execution="next_open", price_adjustment="cash_income",
             portfolio={"method": "equal_weight", "rebalance": "M"})
TOL = 1e-9


def add_tesouro_bond(s: Session) -> None:
    """A Tesouro IPCA+ com Juros Semestrais maturing on 2024-08-15, registered like ``fixed_income.sync`` registers Tesouro
    Direto bonds (executable quotes); SYNTHETIC bars: PU Venda (bid) as open/high/low/close, PU Compra (ask) 0.2% above,
    two coupons (dividends on their ex-dates), and published rates for the screen's label."""
    prov = DataProvider(code="tesouro_direto", name="Tesouro Direto")
    s.add(prov)
    s.flush()
    a = upsert_instrument(s, tesouro_instrument("Tesouro IPCA+ com Juros Semestrais", MATURITY), "tesouro_direto",
                          "TESOURO_DIRETO", TODAY, schedule_start=DATA_START, schedule_start_rule="synthetic test world")
    bv = sessions("BVMF")
    days = bv[bv.date <= MATURITY]
    rng = np.random.default_rng(11)
    pu = 4100.0 * np.exp(np.cumsum(0.00025 + rng.normal(0, 0.0015, len(days))))
    div = np.zeros(len(days))
    for d in (date(2024, 2, 15), date(2024, 5, 15)):
        div[int(np.flatnonzero(days.date >= d)[0])] = 120.0
    repo.upsert_bars(s, a.id, "1d", prov.id, pd.DataFrame(
        {"open": pu, "high": pu, "low": pu, "close": pu, "adj_close": np.nan, "volume": 0.0, "dividends": div,
         "split_ratio": 1.0, "bid": pu, "ask": pu * 1.002}, index=days))
    now = datetime.now(UTC)
    s.add(DataIngestion(asset_id=a.id, provider_code="tesouro_direto", source_id=a.symbol, frequency="1d",
                        requested_start=date(1990, 1, 1), requested_end=date(2030, 12, 31), rows=len(days),
                        status="success", finished_at=now))
    for d, p in zip(days, pu, strict=True):
        s.add(FixedIncomeQuote(asset_id=a.id, date=d.date(), bid_rate=5.92, ask_rate=5.80, bid_price=float(p),
                               ask_price=float(p) * 1.002, reference_price=float(p), provider_code="tesouro_direto",
                               retrieved_at=now))
    s.flush()


def data(s: Session) -> MarketDataService:
    return MarketDataService(s, today=TODAY)


def navs(s, acct) -> pd.Series:
    rows = s.scalars(select(PaperNav).where(PaperNav.account_id == acct.id).order_by(PaperNav.ts)).all()
    return pd.Series({pd.Timestamp(n.ts): n.equity for n in rows})


def logged(s, acct, kinds=None) -> list[dict]:
    q = select(PaperEvent).where(PaperEvent.account_id == acct.id).order_by(PaperEvent.seq)
    out = [e.payload for e in s.scalars(q)]
    return [e for e in out if kinds is None or e["type"] in kinds]


def norm(payload):
    out = normalize(payload)

    def walk(o):
        if isinstance(o, dict):
            return {k: ("<recorded_at>" if k == "recorded_at" and v is not None else walk(v)) for k, v in o.items()}
        if isinstance(o, list):
            return [walk(v) for v in o]
        return o
    return walk(out)


@pytest.fixture(scope="module")
def mixed(db_engine, tmp_path_factory):
    conn = db_engine.connect()
    trans = conn.begin()
    s = Session(bind=conn, join_transaction_mode="create_savepoint", expire_on_commit=False)
    # V12 (precedent of B4.2c's portfolio_fixtures_mixed, pinned to rules_v10): this module and its paper2 fixtures document P7's
    # rules_v11 accounts (the refusals of contracts not recorded as delisted exist only there) - accounts created under rules_v11;
    # rules_v12 accounts: tests/integration/test_rules_v12_runs.py
    pin = pytest.MonkeyPatch()
    pin.setattr(xr, "DEFAULT_RULES_NEW_RUNS", xr.RULES_V11)
    try:
        build_world(s, tmp_path_factory.mktemp("imports"))
        add_tesouro_bond(s)
        d = data(s)
        cfg = BacktestConfig(**MIXED)
        stepped = paper.create_account(s, "misto em etapas", cfg)
        one = paper.create_account(s, "misto de uma vez", cfg)
        out: dict = {"session": s}
        with _client(s) as c:
            # in steps: monthly, then DAY BY DAY around the contract's last trade date and the bond's maturity
            steps = [date(2023, 12, 29), date(2024, 2, 9)]
            steps += [date(2024, 2, 12) + timedelta(days=k) for k in range(12)]
            steps += [date(2024, 8, 9)] + [date(2024, 8, 12) + timedelta(days=k) for k in range(9)] + [None]
            for until in steps:
                paper.advance(s, stepped.id, until, d)
                if until == date(2024, 2, 9):            # holds the four instruments: the screen's mid-life view
                    out["paper2_account_mixed"] = c.get(f"/paper/accounts/{stepped.id}").json()
            paper.advance(s, one.id, None, d)
            s.flush()
            out["paper2_account_row"] = next(r for r in c.get("/paper/accounts").json() if r["id"] == str(stepped.id))
            out["paper2_events_cashflows"] = {
                k: c.get(f"/paper/accounts/{stepped.id}/events", params={"type": k, "limit": n}).json()
                for k, n in (("coupon", 5), ("redemption", 5), ("variation_margin", 3), ("halted", 5))}
            out["paper2_reconcile_mixed"] = c.post(f"/paper/accounts/{stepped.id}/reconcile").json()
            out["paper2_422_continuous"] = c.post("/paper/accounts", json={"name": "x", "config": {
                **BacktestConfig(**{**MIXED, "assets": [B3, "TCL.C"], "continuous_futures": {"TCL.C": SPEC_CF}}).model_dump(
                    mode="json")}}).json()
            out["paper2_422_bands_redeemable"] = c.post("/paper/accounts", json={"name": "x", "config": {
                **BacktestConfig(**{**MIXED, "portfolio": {"method": "equal_weight", "rebalance": "M",
                                                           "drift_band": {"relative": 0.2}}}).model_dump(mode="json")}}).json()
            eq_only = c.post("/paper/accounts", json={"name": "só ações", "config": BacktestConfig(
                **{**MIXED, "assets": [B3]}).model_dump(mode="json")}).json()
            out["paper2_account_equity_v0"] = c.get(f"/paper/accounts/{eq_only['id']}").json()
            # P7 v2 - audit M2: a futures contract with delisting_value "zero"
            out["paper2_422_futures_delisting_zero"] = c.post("/paper/accounts", json={"name": "x", "config": BacktestConfig(
                **{**MIXED, "delisting_value": "zero"}).model_dump(mode="json")}).json()
            # audit H1: a contract the register does not record as delisted (registered before it expires) + maintenance margin
            register_contract(s, underlying="TCL", contract_code="TCLF2025", venue="XNYM", currency="USD",
                              contract_month=date(2025, 1, 1), last_trade_date=date(2024, 12, 19),
                              expiration=date(2024, 12, 19), multiplier=1000, multiplier_unit="bbl", quote_unit="bbl",
                              source="synthetic contract specs for tests", today=date(2024, 6, 3))
            out["paper2_422_futures_unsettled_margin"] = c.post("/paper/accounts", json={"name": "x", "config": BacktestConfig(
                **{**MIXED, "assets": [B3, "TCLF2025"], "maintenance_margin": 0.3}).model_dump(mode="json")}).json()
            # audit M1: an ORGANIC halt (maintenance margin 1.0), then the forced liquidation cannot be cancelled
            halt = paper.create_account(s, "margem", BacktestConfig(**{**MIXED, "maintenance_margin": 1.0,
                                                                       "fractional_shares": True}))
            for until in (date(2023, 9, 4) + timedelta(days=k) for k in range(45)):      # day by day until it halts
                paper.advance(s, halt.id, until, d)
                pend = [o for o in pb.State.from_dict(halt.state).pending if o["source"] == pb.FORCED]
                if pend:
                    out["paper2_422_forced_order_cancel"] = c.post(
                        f"/paper/accounts/{halt.id}/orders/{pend[0]['id']}/cancel").json()
                    break
            paper.advance(s, halt.id, None, d)
            s.flush()
            out["paper2_events_halt"] = c.get(f"/paper/accounts/{halt.id}/events", params={"type": "halted"}).json()
            out["halt_reconcile"] = c.post(f"/paper/accounts/{halt.id}/reconcile").json()
            out["halt"] = halt
            # audit L1: drift bands accepted while the bond had no maturity in the register, registered afterwards
            terms = s.get(FixedIncomeTerms, repo.get_asset_by_symbol(s, BOND).id)
            saved = {a.key: getattr(terms, a.key) for a in sa_inspect(terms).mapper.column_attrs}
            s.delete(terms)
            s.flush()
            banded = paper.create_account(s, "bandas", BacktestConfig(**{**MIXED, "assets": [B3, US, BOND], "portfolio": {
                "method": "equal_weight", "rebalance": "M", "drift_band": {"relative": 0.2}}}))
            s.add(FixedIncomeTerms(**saved))                    # the terms registered after the account
            s.flush()
            paper.advance(s, banded.id, date(2023, 12, 29), d)
            paper.advance(s, banded.id, None, d)
            out["banded"] = banded
        out.update(stepped=stepped, one=one, cfg=cfg, d=d)
        yield out
    finally:
        pin.undo()
        s.close()
        trans.rollback()
        conn.close()


def test_the_account_records_the_multi_asset_model_and_the_instruments(mixed):
    s, acct = mixed["session"], mixed["stepped"]
    assert paper.paper_model(s, acct) == pb.MULTI_ASSET_V1
    created = logged(s, acct, {"account_created"})[0]
    assert created["paper_model"] == pb.MULTI_ASSET_V1 and created["execution_rules"] == "rules_v11"
    inst = mixed["paper2_account_mixed"]["instruments"]
    assert inst[BOND]["kind"] == "fixed_income" and inst[BOND]["unit"] == "bonds" and inst[BOND]["executable_quotes"]
    assert inst[BOND]["maturity"] == MATURITY.isoformat() and inst[BOND]["label"] == "IPCA + 5,80% a.a."
    assert inst[FUT]["kind"] == "future" and inst[FUT]["multiplier"] == 1000.0 and inst[FUT]["margined"]
    assert inst[FUT]["last_trade_date"] == "2024-02-20" and inst[FUT]["currency"] == "USD"
    assert inst[US]["kind"] == "equity" and inst[US]["currency"] == "USD" and inst[B3]["currency"] == "BRL"
    pos = {p["symbol"]: p for p in mixed["paper2_account_mixed"]["positions"]}
    assert set(pos) == {B3, US, BOND, FUT}
    f = pos[FUT]
    assert f["margined"] and f["market_value"] == 0.0 and f["value"] == pytest.approx(
        f["quantity"] * f["last_close"] * 1000.0) and f["unit"] == "contracts"
    assert pos[BOND]["market_value"] == pos[BOND]["value"] == pytest.approx(pos[BOND]["quantity"] * pos[BOND]["last_close"])
    eq = mixed["paper2_account_mixed"]["equity"]
    assert eq == pytest.approx(mixed["paper2_account_mixed"]["cash"] + sum(p["market_value"] for p in pos.values()))
    assert mixed["paper2_account_equity_v0"]["paper_model"] == pb.EQUITY_V0


def test_mixed_account_paper_equals_the_backtest(mixed):
    """Paper (day by day around the redemptions) = paper at once = the backtest: equity and cash bar by bar, positions,
    costs; every mechanism of the four instruments happened."""
    s, a, b, cfg, d = mixed["session"], mixed["stepped"], mixed["one"], mixed["cfg"], mixed["d"]
    na, nb = navs(s, a), navs(s, b)
    assert list(na.index) == list(nb.index) and len(na) > 300
    np.testing.assert_allclose(na.to_numpy(), nb.to_numpy(), rtol=TOL)                 # steps = one shot
    assert [ (f.ts, f.symbol, f.quantity, f.fill_price) for f in s.scalars(select(PaperFill).where(
        PaperFill.account_id == a.id).order_by(PaperFill.ts, PaperFill.symbol))] == [
        (f.ts, f.symbol, f.quantity, f.fill_price) for f in s.scalars(select(PaperFill).where(
            PaperFill.account_id == b.id).order_by(PaperFill.ts, PaperFill.symbol))]
    run = BacktestRunner(s, d, availability_rule=paper.availability_rule(s, a), execution_rules=paper.execution_rules(s, a),
                         enforce_strategy_version=False, strict_attributes=True).run(
        cfg.model_copy(update={"end_date": na.index[-1].date()}), persist=False)
    eng = run.engine
    eq = eng.timeseries["equity"]
    common = na.index.intersection(eq.index)
    assert len(common) == len(na) == len(eq)
    rel = float(((na.reindex(common) - eq.reindex(common)).abs() / eq.reindex(common).abs()).max())
    assert rel < TOL, rel
    cash = pd.Series({pd.Timestamp(n.ts): n.cash for n in s.scalars(select(PaperNav).where(PaperNav.account_id == a.id))})
    np.testing.assert_allclose(cash.reindex(common).to_numpy(), eng.timeseries["cash"].reindex(common).to_numpy(), rtol=TOL)
    st = pb.State.from_dict(a.state)
    last = eng.quantities.iloc[-1]
    for sym in MIXED["assets"]:      # no split in this world: the engine's units are the real ones (share scale 1)
        assert st.qty.get(sym, 0.0) == pytest.approx(float(last[sym]), abs=1e-9), sym
    fills = s.scalars(select(PaperFill).where(PaperFill.account_id == a.id)).all()
    assert len(fills) == len(eng.orders)
    paid = sum(f.commission + f.slippage_cost for f in fills)
    assert paid == pytest.approx(float(eng.timeseries["trading_costs"].sum()), rel=TOL)
    ev = logged(s, a)
    kinds = {e["type"] for e in ev}
    assert {"coupon", "variation_margin", "redemption", "dividend", "fill", "interest"} <= kinds
    reds = {e["symbol"]: e for e in ev if e["type"] == "redemption"}
    assert reds[BOND]["reason"] == "maturity" and reds[BOND]["ts"].startswith(MATURITY.isoformat())
    assert reds[FUT]["reason"] == "last_trade_date" and reds[FUT]["ts"].startswith("2024-02-20") and reds[FUT]["margined"]
    eng_red = eng.events[eng.events["type"] == "redemption"]
    assert sorted((r.symbol, r.ts.isoformat()) for r in eng_red.itertuples()) == sorted(
        (k, e["ts"]) for k, e in reds.items())
    assert reds[BOND]["amount"] == pytest.approx(float(eng_red[eng_red.symbol == BOND].amount.iloc[0]), rel=TOL)
    coupons = [e for e in ev if e["type"] == "coupon"]
    eng_cp = eng.events[(eng.events["type"] == "income") & (eng.events["symbol"] == BOND)]
    assert len(coupons) == len(eng_cp) == 2
    assert [c["amount"] for c in coupons] == pytest.approx(eng_cp["amount"].tolist(), rel=TOL)
    bond_fills = [f for f in fills if f.symbol == BOND]
    assert bond_fills and all(f.ts.date() <= MATURITY for f in bond_fills)            # never traded after maturity
    assert all(f.ts.date() <= date(2024, 2, 20) for f in fills if f.symbol == FUT)
    # a bond buy fills at PU Compra (ask), a sell at PU Venda (bid)
    stored = data(s).get_bars(repo.get_asset_by_symbol(s, BOND), cfg.frequency, date(2023, 8, 1), MATURITY)
    for f in bond_fills:
        q = stored.loc[pd.Timestamp(f.ts), "ask" if f.side == "buy" else "bid"]
        assert f.ref_price == pytest.approx(float(q), rel=1e-12)


def test_reconciliation_of_the_mixed_account_is_ok(mixed):
    rec = mixed["paper2_reconcile_mixed"]
    by = {c["check"]: c for c in rec["checks"]}
    assert rec["status"] == "ok", rec["checks"]
    assert by["paper = backtest"]["ok"] and by["book = event log"]["ok"] and by["NAV identity"]["ok"]
    assert by["fill prices vs stored data"]["ok"] and "futures" in by["NAV identity"]["detail"]


def test_refusals(mixed):
    assert "Continuous futures are not supported by the paper broker" in mixed["paper2_422_continuous"]["detail"]
    assert "Drift bands cannot be combined with" in mixed["paper2_422_bands_redeemable"]["detail"]
    s, acct = mixed["session"], mixed["stepped"]
    with pytest.raises(paper.ValidationError, match="was redeemed on 2024-08-15"):
        paper.place_order(s, acct.id, BOND, 1, None, "DAY")
    with pytest.raises(paper.ValidationError, match="was redeemed on 2024-02-20"):
        paper.place_order(s, acct.id, FUT, 1, None, "DAY")


def test_committed_paper2_fixtures_are_what_the_api_returns(mixed):
    produced = {k: norm(mixed[k]) for k in NAMES}
    missing = [k for k in NAMES if not (BACKEND_DIR / f"{k}.json").is_file()]
    assert not missing, f"fixtures missing in {BACKEND_DIR}: {missing} (regenerate: see the module docstring)"
    for k in NAMES:
        text = (BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8")
        assert json.loads(text) == produced[k], f"{k}.json is stale: the API now returns something else (regenerate)"
        assert text == dumps(produced[k]), f"{k}.json is not canonical"
    if FRONTEND_DIR.is_dir():
        for k in NAMES:
            assert (FRONTEND_DIR / f"{k}.json").read_bytes() == (BACKEND_DIR / f"{k}.json").read_bytes(), k


@pytest.mark.skipif(not any("test_print_paper2_fixtures" in a for a in sys.argv),
                    reason="prints the fixtures for the host script; runs only when named")
def test_print_paper2_fixtures(mixed, capsys):
    with capsys.disabled():
        for k in NAMES:
            sys.stdout.write(f"{MARK_BEGIN}{k}===\n{dumps(norm(mixed[k]))}{MARK_END}\n")


def test_v2_refusals_at_creation(mixed):
    """audit M2 (futures + delisting_value zero) and H1 (contract not recorded as delisted + maintenance margin): 422 with a code."""
    assert mixed["paper2_422_futures_delisting_zero"]["detail"].startswith("paper_futures_delisting_zero: TCLH2024")
    assert mixed["paper2_422_futures_unsettled_margin"]["detail"].startswith("paper_futures_unsettled_margin: TCLF2025")
    assert mixed["paper2_422_continuous"]["detail"].startswith("paper_continuous_futures: ")
    assert mixed["paper2_422_bands_redeemable"]["detail"].startswith("paper_bands_redeemable: ")


def test_v2_an_organic_halt_cannot_be_undone_and_still_reconciles(mixed):
    """audit M1: maintenance margin 1.0 halts the account by itself; cancelling its forced liquidation is refused (422,
    paper_forced_order); the liquidation fills on the next bar and the account still equals the backtest."""
    s, halt = mixed["session"], mixed["halt"]
    assert mixed["paper2_422_forced_order_cancel"]["detail"].startswith("paper_forced_order: ")
    assert len(mixed["paper2_events_halt"]) == 1 and "maintenance margin" in mixed["paper2_events_halt"][0]["payload"]["reason"]
    st = pb.State.from_dict(halt.state)
    assert st.halted is not None and not st.pending and all(abs(q) < 1e-12 for q in st.qty.values())
    forced = s.scalars(select(PaperFill).where(PaperFill.account_id == halt.id, PaperFill.source == pb.FORCED)).all()
    assert forced
    rec = {c["check"]: c for c in mixed["halt_reconcile"]["checks"]}
    assert mixed["halt_reconcile"]["status"] == "ok", mixed["halt_reconcile"]["checks"]
    assert rec["paper = backtest"]["ok"]
    with pytest.raises(paper.ValidationError, match="paper_halted"):
        paper.place_order(s, halt.id, B3, 1, None, "DAY")


def test_v2_bands_with_a_bond_redeemable_after_creation_are_flagged_once(mixed):
    """audit L1: accepted while the bond had no maturity in the register; the maturity registered afterwards is detected by the
    advance: one ``not_reconcilable`` event, the account is never blocked (it ran to the end and redeemed the bond)."""
    s, banded = mixed["session"], mixed["banded"]
    flags = logged(s, banded, {"not_reconcilable"})
    assert len(flags) == 1 and flags[0]["symbols"] == [BOND] and flags[0]["code"] == "paper_bands_redeemable"
    assert any(e["symbol"] == BOND for e in logged(s, banded, {"redemption"}))
