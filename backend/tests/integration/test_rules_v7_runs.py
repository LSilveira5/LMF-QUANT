"""rules_v7 (engine 0.14.0, B3.6.5) through the runner on the test database: payment-date receivables from the ledger
(cash at the payment date, equity unchanged, the interest lost, a pending receivable after the end, the missing-date
warning), a cash merger at the delisting, the knowledge layer read for a dividend-yield universe (snapshot format 8,
replay exact, numbers identical to rules_v6 where nothing else applies, an event usable only after its ex bar), and
rules_v6 unchanged by the ledger."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select, update

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import InstrumentType
from lmf_quant.data import corporate_actions as ca
from lmf_quant.data import event_knowledge as ek
from lmf_quant.data.snapshots import KNOWLEDGE_FORMAT, KNOWLEDGE_PREFIX, SnapshotData
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Backtest, CorporateActionKnowledge, DataIngestion, DatasetSnapshot, Experiment
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as svc
from lmf_quant.services import instruments as ins

pytestmark = pytest.mark.integration
SRC = "test fixture (synthetic)"
LOCAL_PROVIDER_CODES = {"csv", "model", "synthetic"}      # served from stored data only: no ingestion record needed
T0 = datetime(2026, 10, 1, tzinfo=UTC)
DAYS = pd.bdate_range("2022-01-03", "2023-12-29", tz="UTC")
EX = [DAYS[i] for i in (60, 190, 320, 480)]        # quarterly-ish ex-dates; the last one is paid after the run's end


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """B4.1.0c (LOW: network-dependent tests): every test of this module is deterministic and offline. The stored
    synthetic bars are covered by a recorded ``DataIngestion`` (see ``_listing``) so ``MarketDataService`` has nothing to
    download; any HTTP request that still happens is a bug of the test and fails loudly instead of reaching a provider
    (or timing out on a network-less runner). The real-provider check lives in ``test_real_alpaca_bars_through_a_rules_v7_run``
    (marked ``network``, in ``test_real_alpaca_rules_v7.py``)."""
    import httpx

    def refuse(self, request, *a, **kw):
        raise AssertionError(f"unexpected network request in a deterministic test: {request.method} {request.url}")

    monkeypatch.setattr(httpx.Client, "send", refuse)


def _provider(s, code="alpaca"):
    p = s.scalar(select(ProviderRow).where(ProviderRow.code == code))
    if p is None:
        p = ProviderRow(code=code, name=code)
        s.add(p)
        s.flush()
    return p


def _basis(code):
    """The dataset basis the provider itself would have written into the lineage of a real download (so a stored
    ingestion is on the current basis and never triggers a full re-download)."""
    from lmf_quant.data.providers.alpaca import AlpacaProvider

    return AlpacaProvider(key_id="x", secret="y").dataset_basis if code == "alpaca" else code


def _listing(s, ticker, seed, div=0.5, delisted_at=None, end=None, split=None, provider="alpaca"):
    prov = _provider(s, provider)
    a = ins.create_listing(s, ticker=ticker, venue="XNYS", currency="USD", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, listed_at=date(2021, 1, 4), provider_id=prov.id,
                           provider_symbol=ticker, delisted_at=delisted_at)
    days = DAYS if end is None else DAYS[DAYS <= pd.Timestamp(end, tz="UTC")]
    rng = np.random.default_rng(seed)
    c = 40 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, len(days))))
    d = np.zeros(len(days))
    for ts in EX:
        if ts in days:
            d[days.get_loc(ts)] = div
    sr = np.ones(len(days))
    for ts, r in (split or {}).items():
        sr[days.get_loc(ts)] = r
    repo.upsert_bars(s, a.id, "1d", prov.id, pd.DataFrame(
        {"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": np.nan, "volume": 1e5,
         "dividends": d, "split_ratio": sr}, index=days))
    if prov.code not in LOCAL_PROVIDER_CODES:
        # the recorded ingestion a real download would have left: the stored synthetic bars count as covered from the
        # listing date to the end of the fixture calendar (a delisted listing's ingestion also covered the requested
        # window after its last bar: it just returned nothing there), so the service never asks the provider (no network)
        s.add(DataIngestion(asset_id=a.id, provider_code=prov.code, source_id=ticker, frequency="1d",
                            requested_start=date(2021, 1, 4), requested_end=DAYS[-1].date(), rows=len(days),
                            status="success", transformation=f"dataset_basis={_basis(prov.code)}; synthetic fixture bars (recorded coverage)"))
    s.flush()
    return a, prov


def _cash_batch(ticker, pays):
    recs = [ca.CorporateActionRecord(provider="alpaca", origin="dataset", event_key=f"alpaca:{ticker}:{i}",
                                     action_type="cash_dividend", ex_date=ts.date(), cash_amount=0.5,
                                     cash_currency="USD", payment_date=pay, symbol=ticker)
            for i, (ts, pay) in enumerate(zip(EX, pays, strict=True))]
    return ca.CorporateActionBatch(provider="alpaca", provider_symbol=ticker, origin="dataset", window=(None, None),
                                   records=recs)


def _cfg(assets, **kw):
    base = dict(assets=assets, strategy="BUY_AND_HOLD", start_date="2022-02-01", end_date="2023-12-20",
                initial_capital=100_000, commission=0.0005, slippage=0.0005, currency="USD",
                price_adjustment="cash_income", risk_free=0.05, interest_on_cash=True)
    return BacktestConfig.model_validate({**base, **kw})


@pytest.fixture
def payer(db_session):
    s = db_session
    a, _ = _listing(s, "PAYV", 11)
    pays = [EX[0].date() + timedelta(days=20), None, EX[2].date() + timedelta(days=25),
            EX[3].date() + timedelta(days=60)]                 # the last payment is after the end (2023-12-20)
    ca.ingest(s, a, _cash_batch("PAYV", pays), now=T0)
    s.flush()
    return SimpleNamespace(s=s, a=a, pays=pays)


def test_receivable_from_the_ledger_payment_date(payer):
    s, pays = payer.s, payer.pays
    cfg = _cfg(["PAYV"])
    r6 = BacktestRunner(s, execution_rules=xr.RULES_V6).run(cfg, persist=False)
    r7 = BacktestRunner(s, execution_rules=xr.RULES_V7).run(cfg, persist=False)
    assert r7.backtest.data_snapshot["execution_rules"]["version"] == xr.RULES_V7
    assert r7.backtest.engine_version == "0.18.0"             # engine 0.18.x runs rules_v7 when asked (V12; 0.17.x B4.2c)
    t6, t7 = r6.engine.timeseries, r7.engine.timeseries
    assert "income_receivable" not in t6 and "income_receivable" in t7
    q = r7.engine.quantities["PAYV"]
    ex0, pay0 = EX[0], pd.Timestamp(pays[0], tz="UTC")
    # between the ex-date and the payment date the cash is lower by the dividend, the receivable holds it
    mid = t7.index[(t7.index >= ex0) & (t7.index < pay0)]
    assert len(mid) > 5
    exp = q.loc[ex0 - pd.Timedelta(days=1):].iloc[0] * 0.5
    assert t7.loc[mid[0], "income_receivable"] == pytest.approx(q.loc[mid[0]] * 0.5, rel=1e-12) == pytest.approx(exp)
    assert t6.loc[mid[0], "cash"] - t7.loc[mid[0], "cash"] == pytest.approx(exp, rel=1e-3)
    # the receivable earns no interest: v7 ends below v6 by about that interest, never more
    lost = t6["equity"].iloc[-1] - t7["equity"].iloc[-1]
    assert 0 < lost < 4 * exp * 0.05 * 45 / 365 + 1.0
    # NAV = cash + positions + receivables, every bar
    bars = repo.load_bars(s, payer.a.id, "1d")["close"].reindex(t7.index).ffill()
    np.testing.assert_allclose(t7["cash"] + q * bars + t7["income_receivable"], t7["equity"], rtol=1e-10)
    # the dividend without a payment date: cash on the ex-date, warned; the last one: pending at the end
    codes = [w["code"] for w in r7.warnings]
    assert "dividend_payment_date_missing" in codes and "dividend_payment_date_missing" not in \
        [w["code"] for w in r6.warnings]
    assert t6.loc[EX[1], "cash"] - t7.loc[EX[1], "cash"] < exp / 2      # no payment date: cash on the ex-date
    inc = r7.backtest.data_snapshot["income"]
    assert [p["ex_date"] for p in inc["pending_receivables"]] == [EX[3].date().isoformat()]
    assert inc["pending_receivables"][0]["payment_date"] == pays[3].isoformat()
    assert inc["receivable_at_end"] == pytest.approx(t7["income_receivable"].iloc[-1]) and inc["receivable_at_end"] > 0
    assert "dividend_receivable_pending" in codes
    ev = r7.backtest.data_snapshot["corporate_events"]
    assert ev["payment_date_missing"] == {"PAYV": 1} and ev["rule"] == "ledger_v1"
    # same total income in both rules (accrual = cash income of v6): no dividend counted twice
    assert r7.backtest.data_snapshot["income"]["total_cash_income"] == pytest.approx(
        r6.backtest.data_snapshot["income"]["total_cash_income"], rel=1e-9)


def test_rules_v6_ignore_the_ledger_and_reproduce_bit_for_bit(payer):
    s = payer.s
    cfg = _cfg(["PAYV"])
    before = BacktestRunner(s, execution_rules=xr.RULES_V6).run(cfg, persist=False).engine.timeseries
    # a NEW ledger version (payment dates moved) changes nothing under rules_v6
    ca.ingest(payer.s, payer.a, _cash_batch("PAYV", [None] * 4), now=T0 + timedelta(days=1))
    after = BacktestRunner(s, execution_rules=xr.RULES_V6).run(cfg, persist=False).engine.timeseries
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    # and v7 without any payment date gives the v6 cash path (per-asset sums aside, identical here: one asset)
    v7 = BacktestRunner(s).run(cfg, persist=False).engine.timeseries
    np.testing.assert_array_equal(v7["equity"].to_numpy(), after["equity"].to_numpy())
    assert (v7["income_receivable"] == 0).all()


def test_cash_merger_redeemed_at_the_consideration(db_session):
    s = db_session
    last = DAYS[DAYS <= pd.Timestamp("2023-06-30", tz="UTC")][-1].date()
    a, _ = _listing(s, "MRGV", 5, div=0.0, delisted_at=last + timedelta(days=1), end=last)
    a.is_active = False
    _listing(s, "OTHV", 6, div=0.0)                  # the run goes on after the delisting
    ca.ingest(s, a, ca.CorporateActionBatch(
        provider="alpaca", provider_symbol="MRGV", origin="dataset", window=(None, None),
        records=[ca.CorporateActionRecord(provider="alpaca", origin="dataset", event_key="alpaca:m1",
                                          action_type="merger", subtype="acquiree", ex_date=last + timedelta(days=1),
                                          effective_date=last + timedelta(days=1), cash_amount=60.0,
                                          cash_currency="USD", payload={"kind": "cash_mergers", "rate": 60.0},
                                          unsupported_reason="cash_merger (acquiree): NOT applied", symbol="MRGV")]),
              now=T0)
    s.flush()
    cfg = _cfg(["MRGV", "OTHV"], risk_free=0.0, price_adjustment="total_return")
    r6 = BacktestRunner(s, execution_rules=xr.RULES_V6).run(cfg, persist=False)
    r7 = BacktestRunner(s).run(cfg, persist=False)
    red6 = r6.engine.events[r6.engine.events["type"] == "redemption"].iloc[0]
    red7 = r7.engine.events[r7.engine.events["type"] == "redemption"].iloc[0]
    assert red7["per_unit"] == pytest.approx(60.0) and red6["per_unit"] != pytest.approx(60.0)
    assert red7["quantity"] == red6["quantity"]
    diff = r7.engine.timeseries["equity"].iloc[-1] - r6.engine.timeseries["equity"].iloc[-1]
    assert diff == pytest.approx(red7["quantity"] * (60.0 - red6["per_unit"]), rel=1e-9)
    assert r7.backtest.data_snapshot["redemptions"]["MRGV"]["value"] == "merger_consideration"
    assert "merger_cash_redemption" in [w["code"] for w in r7.warnings]
    # no payable date in the ledger: cash on the redemption bar (as before), said in the warning
    assert "no payable date" in next(w["message"] for w in r7.warnings if w["code"] == "merger_cash_redemption")
    # LOW 2: with the payable date, the consideration is a receivable until that date (equity unchanged)
    pay = last + timedelta(days=12)
    ca.ingest(s, a, ca.CorporateActionBatch(
        provider="alpaca", provider_symbol="MRGV", origin="dataset", window=(None, None),
        records=[ca.CorporateActionRecord(provider="alpaca", origin="dataset", event_key="alpaca:m1",
                                          action_type="merger", subtype="acquiree", ex_date=last + timedelta(days=1),
                                          effective_date=last + timedelta(days=1), cash_amount=60.0,
                                          cash_currency="USD", payment_date=pay,
                                          payload={"kind": "cash_mergers", "rate": 60.0},
                                          unsupported_reason="cash_merger (acquiree): NOT applied", symbol="MRGV")]),
              now=T0 + timedelta(days=1))
    s.flush()
    r7p = BacktestRunner(s).run(cfg, persist=False)
    ts = r7p.engine.timeseries
    red_ts = pd.Timestamp(red7["ts"])
    pay_ts = ts.index[ts.index >= pd.Timestamp(pay, tz="UTC")][0]
    assert ts.loc[red_ts, "income_receivable"] == pytest.approx(red7["quantity"] * 60.0)
    assert ts.loc[pay_ts, "income_receivable"] == 0.0
    np.testing.assert_allclose(ts["equity"], r7.engine.timeseries["equity"], rtol=1e-12)     # rf = 0
    assert r7p.engine.timeseries.loc[red_ts, "cash"] < r7.engine.timeseries.loc[red_ts, "cash"]


# --- knowledge (decisions) and snapshot format 8 ------------------------------------------------------------------

@pytest.fixture
def two_payers(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    s = db_session
    a1, _ = _listing(s, "DYA", 21, div=0.6)
    a2, _ = _listing(s, "DYB", 22, div=0.2)
    for a in (a1, a2):
        ca.ingest(s, a, _cash_batch(a.symbol, [ts.date() + timedelta(days=14) for ts in EX]), now=T0)
    s.flush()
    ek.ingest_knowledge(s, asset_ids=[a1.id, a2.id], now=T0)
    s.commit()
    return SimpleNamespace(s=s, a1=a1, a2=a2, root=tmp_path)


def _spec(**cfg) -> ResearchSpec:
    return ResearchSpec.model_validate({"config": {
        "assets": ["DYA", "DYB"], "strategy": "BUY_AND_HOLD", "start_date": "2022-06-01", "end_date": "2023-12-20",
        "initial_capital": 100000, "commission": 0.0005, "slippage": 0.0005, "currency": "USD", "risk_free": 0.0,
        "fractional_shares": True, "portfolio": {"method": "equal_weight"},
        "universe": {"type": "dynamic", "rebalance": "M",
                     "ranking": {"criterion": "dividend_yield", "window": 120, "select": "top", "n": 1}}, **cfg},
        "study": {"type": "backtest"}})


def _run(s, e) -> Experiment:
    svc.submit(s, e)
    svc.run(s, e.id, workers=1)
    s.refresh(e)
    assert e.status == "succeeded", e.error
    return e


def test_knowledge_is_read_recorded_replayed_and_changes_nothing_by_itself(two_payers):
    w, s = two_payers, two_payers.s
    e = _run(s, svc.create(s, _spec(), "v7 dividend-yield universe"))
    m = s.get(DatasetSnapshot, e.dataset_snapshot_id).manifest
    keys = {i["key"] for i in m["items"]}
    assert m["format"] == KNOWLEDGE_FORMAT and {f"{KNOWLEDGE_PREFIX}{w.a1.id}", f"{KNOWLEDGE_PREFIX}{w.a2.id}"} <= keys
    assert m["corporate_actions"]["knowledge"][0]["current"] == 4
    SnapshotData(w.root, e.dataset_snapshot_id).verify()
    b7 = s.get(Backtest, e.backtest_id)
    know = b7.data_snapshot["event_knowledge"]
    assert know["accepted_bases"] == sorted(["cvm_ipe_decision_filing", "provider_announcement"])
    assert know["rule_version"] == xr.KNOWLEDGE_RULE_V7 and know["listings"]["DYA"]["read"]
    # replay of the format-8 snapshot: exact
    rep = s.get(Experiment, svc.reproduce(s, e.id, "snapshot").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.status == "succeeded" and rep.reproduction["exact"], rep.reproduction
    # total return + fractional shares: nothing of the v7 accounting applies -> same numbers as rules_v6
    cfg = BacktestConfig.model_validate(_spec().config.model_dump(mode="json"))
    v6 = BacktestRunner(s, execution_rules=xr.RULES_V6).run(cfg, persist=False).engine.timeseries
    v7 = BacktestRunner(s).run(cfg, persist=False).engine.timeseries
    pd.testing.assert_frame_equal(v6, v7, check_exact=True)



def test_knowledge_state_is_pinned_for_reruns_and_live_reproductions(two_payers):
    """``as_of``: a run records the instant whose knowledge state it read; a rerun (``knowledge_as_of``) and a live
    reproduction of an experiment (preset from the original's snapshot items) read that same state."""
    s = two_payers.s
    e = _run(s, svc.create(s, _spec(), "v7 pinned knowledge"))
    m = s.get(DatasetSnapshot, e.dataset_snapshot_id).manifest
    items = [i for i in m["items"] if i.get("kind") == "corporate_action_knowledge"]
    rec = s.get(Backtest, e.backtest_id).data_snapshot["event_knowledge"]
    assert rec["rule_revision"] == 3 and rec["as_of"] and {i["as_of"] for i in items} == {rec["as_of"]}
    assert svc.original_knowledge_as_of(s, e) == rec["as_of"]
    rep = s.get(Experiment, svc.reproduce(s, e.id, "live").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.status == "succeeded", rep.error
    rep_items = [i for i in s.get(DatasetSnapshot, rep.dataset_snapshot_id).manifest["items"]
                 if i.get("kind") == "corporate_action_knowledge"]
    assert {i["as_of"] for i in rep_items} == {rec["as_of"]}
    # a state BEFORE the knowledge rows existed: nothing is read (every event from its ex bar, never earlier)
    cfg = BacktestConfig.model_validate(_spec().config.model_dump(mode="json"))
    early = BacktestRunner(s, knowledge_as_of=T0 - timedelta(days=1)).run(cfg, persist=False)
    st = early.backtest.data_snapshot["event_knowledge"]
    assert st["as_of"].startswith((T0 - timedelta(days=1)).date().isoformat())
    assert all(x["rows"] == 0 and x["with_knowledge"] == 0 for x in st["listings"].values())
    now = BacktestRunner(s, knowledge_as_of=rec["as_of"]).run(cfg, persist=False)
    assert all(x["rows"] == 4 for x in now.backtest.data_snapshot["event_knowledge"]["listings"].values())


def test_an_event_usable_only_after_its_ex_bar_is_not_seen_before(two_payers):
    w, s = two_payers, two_payers.s
    # synthetic: the knowledge of DYB's second dividend arrives 20 days after its ex-date (knowledge_v1 never does
    # this - the ex bar reveals the event - so the row is edited in the test database to exercise the guard)
    k = s.scalar(select(CorporateActionKnowledge).where(CorporateActionKnowledge.asset_id == w.a2.id,
                                                        CorporateActionKnowledge.ex_date == EX[1].date(),
                                                        CorporateActionKnowledge.superseded_at.is_(None)))
    s.execute(update(CorporateActionKnowledge).where(CorporateActionKnowledge.asset_id.in_([w.a1.id, w.a2.id]))
              .values(rule_version=xr.KNOWLEDGE_RULE_V7,
                      detail={"rule_revision": int(xr.KNOWLEDGE_REVISION_V7)}))
    k.usable_from = EX[1].date() + timedelta(days=20)
    k.knowledge_basis = "provider_announcement"
    s.flush()
    cfg = BacktestConfig.model_validate(_spec().config.model_dump(mode="json"))
    r = BacktestRunner(s).run(cfg, persist=False)
    st = r.backtest.data_snapshot["event_knowledge"]["listings"]["DYB"]
    assert st["moved"] == [{"ex_date": EX[1].date().isoformat(), "usable_from": (EX[1].date() + timedelta(days=20))
                            .isoformat()}]
    assert "event_knowledge_after_ex" in [x["code"] for x in r.warnings]
    # the same row as text tier: refused by default (ex bar), opt-in warned
    k.knowledge_basis = "cvm_ipe_text_match"
    s.flush()
    r2 = BacktestRunner(s).run(cfg, persist=False)
    assert r2.backtest.data_snapshot["event_knowledge"]["listings"]["DYB"]["moved"] == []
    assert r2.backtest.data_snapshot["event_knowledge"]["listings"]["DYB"]["text_tier_refused"] == 1
    opt = cfg.model_copy(update={"event_knowledge_bases": ["cvm_ipe_decision_filing", "cvm_ipe_text_match",
                                                           "provider_announcement"]})
    r3 = BacktestRunner(s).run(opt, persist=False)
    assert "event_knowledge_text_tier" in [x["code"] for x in r3.warnings]
    assert r3.backtest.data_snapshot["event_knowledge"]["listings"]["DYB"]["moved"]
    assert opt.config_hash() != cfg.config_hash() and cfg.event_knowledge_bases is None


# --- paper broker parity (rules_v7 accounts) ---------------------------------------------------------------------

def test_paper_account_on_rules_v7_reconciles_with_the_backtest(payer, monkeypatch):
    from lmf_quant.data.service import MarketDataService
    from lmf_quant.database.models import PaperEvent
    from lmf_quant.services import paper

    s = payer.s
    # a 10% bonus (a share count not multiple of 10 leaves a fraction); a provider the registry does not serve, so the
    # stored synthetic bars are never refreshed
    _listing(s, "SPLV", 31, div=0.0, split={DAYS[300]: 1.1}, provider="csv")
    d = MarketDataService(s, today=date(2023, 12, 21))
    cfg = _cfg(["PAYV", "SPLV"], strategy="BUY_AND_HOLD", start_date="2022-02-01", end_date="2023-12-29",
               initial_capital=100_003, risk_free=0.03, fixed_fee=1.0)
    # an account created when rules_v7 was the default (engine 0.14.x): explicit v7 coverage (audit of v8, LOW)
    monkeypatch.setattr(xr, "DEFAULT_RULES_NEW_RUNS", xr.RULES_V7)
    acct = paper.create_account(s, "v7", cfg)
    assert paper.execution_rules(s, acct) == xr.RULES_V7
    paper.advance(s, acct.id, None, d)
    types = [e.type for e in s.scalars(select(PaperEvent).where(PaperEvent.account_id == acct.id))]
    assert {"dividend_accrued", "dividend_paid", "dividend", "cash_in_lieu"} <= set(types)
    rec = paper.reconcile(s, acct.id, d)
    by = {c["check"]: c for c in rec["checks"]}
    assert rec["status"] == "ok", rec["checks"]
    assert by["paper = backtest"]["ok"] and by["NAV identity"]["ok"] and "receivables" in by["NAV identity"]["detail"]



def test_knowledge_as_of_is_recorded_even_when_the_layer_is_empty(db_session, tmp_path, monkeypatch):
    """LOW 5: a run that READ the layer records the instant even when every frame was empty (snapshot format 8 by the
    ``knowledge:as_of`` ref), so a live reproduction reads the same (empty) state, never a later one."""
    from lmf_quant.data.snapshots import KNOWLEDGE_AS_OF_KEY

    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    s = db_session
    for t, seed in (("DYA", 21), ("DYB", 22)):
        a, _ = _listing(s, t, seed, div=0.4)
        ca.ingest(s, a, _cash_batch(t, [None] * 4), now=T0)        # no knowledge rows computed
    s.commit()
    e = _run(s, svc.create(s, _spec(), "v7 empty knowledge"))
    m = s.get(DatasetSnapshot, e.dataset_snapshot_id).manifest
    keys = {i["key"]: i for i in m["items"]}
    assert m["format"] == KNOWLEDGE_FORMAT and KNOWLEDGE_AS_OF_KEY in keys
    assert not any(k.startswith(KNOWLEDGE_PREFIX) for k in keys)
    assert svc.original_knowledge_as_of(s, e) == keys[KNOWLEDGE_AS_OF_KEY]["value"]
    rep = s.get(Experiment, svc.reproduce(s, e.id, "snapshot").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.status == "succeeded" and rep.reproduction["exact"], rep.reproduction
    rb = s.get(Backtest, rep.backtest_id).data_snapshot["event_knowledge"]
    assert rb["as_of"] == keys[KNOWLEDGE_AS_OF_KEY]["value"]          # the replay reports the recorded instant


def test_receivable_is_persisted_with_the_timeseries(payer):
    from lmf_quant.database.models import BacktestTimeseries

    s = payer.s
    out = BacktestRunner(s).run(_cfg(["PAYV"]), persist=True)
    rows = s.scalars(select(BacktestTimeseries).where(BacktestTimeseries.backtest_id == out.backtest.id)
                     .order_by(BacktestTimeseries.ts)).all()
    recv = np.array([r.income_receivable for r in rows], dtype=float)
    np.testing.assert_allclose(recv, out.engine.timeseries["income_receivable"].to_numpy(), rtol=0, atol=0)
    assert recv.max() > 0
    old = BacktestRunner(s, execution_rules=xr.RULES_V6).run(_cfg(["PAYV"]), persist=True)
    assert all(r.income_receivable is None for r in s.scalars(select(BacktestTimeseries).where(
        BacktestTimeseries.backtest_id == old.backtest.id)))


def test_parallel_children_get_the_parent_knowledge_instant(monkeypatch):
    from lmf_quant.research import parallel

    seen = {}

    class Spy:
        def __init__(self, *a, **kw):
            seen.update(kw)

    monkeypatch.setattr("lmf_quant.backtest.runner.BacktestRunner", Spy)
    monkeypatch.setattr("lmf_quant.database.session._session_factory", lambda url: (lambda: None))
    monkeypatch.setattr("lmf_quant.data.service.MarketDataService", lambda s: object())
    monkeypatch.setattr("lmf_quant.research.cache.CachedMarketData", lambda d: d)
    parallel._init("postgresql://unused", None, "instant_v1", False, "rules_v7", "2026-10-22T10:00:00+00:00")
    assert seen["knowledge_as_of"] == "2026-10-22T10:00:00+00:00" and seen["execution_rules"] == "rules_v7"
