"""rules_v8 (engine 0.15.0) through the runner on the test database: the reconciled Brazilian event values applied to
RAW COTAHIST bars - a ``<SYM>.B3`` alias of a Yahoo-priced listing and a COTAHIST primary -, never to the Yahoo ``.SA``
bars (v7 = v8 bit for bit there); JCP net of 15% IRRF, EDJ assumed JCP, disputed / date-only / unverified rows not applied,
the split as a quantity / scale step with whole shares, the payment-date receivable, rows of another reconciliation rule
never read, the state pinned by the run's instant (rerun, live reproduction, snapshot replay), and the paper broker.

Every ticker, ISIN, amount and date is SYNTHETIC."""

from __future__ import annotations

import dataclasses
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from lmf_quant.backtest import br_events as be
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass, Frequency, InstrumentType, PriceAdjustment
from lmf_quant.data import br_event_reconciliation as br
from lmf_quant.data import corporate_actions as ca
from lmf_quant.data.adjustments import apply_price_adjustment
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import AssetSource, Backtest, CorporateAction, DatasetSnapshot, Experiment
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as svc
from lmf_quant.services import instruments as ins

pytestmark = pytest.mark.integration
SRC = "test fixture (synthetic)"
T0 = datetime(2026, 10, 22, tzinfo=UTC)
DAYS = pd.bdate_range("2024-01-02", "2024-12-30", tz="UTC", name="ts")
D = {k: pd.Timestamp(v, tz="UTC") for k, v in {
    "edj": "2024-02-20", "jcp": "2024-03-08", "split": "2024-04-16", "div": "2024-06-14", "disp": "2024-09-10",
    "donly": "2024-10-15", "nc": "2024-11-12"}.items()}
RAW_CASH = {"edj": 0.1, "jcp": 0.2, "div": 0.15, "disp": 0.2, "donly": 0.05, "nc": 0.1}   # per share held on the ex
KIND = {"edj": "dividend_or_jcp", "jcp": "jcp", "div": "dividend", "disp": "jcp", "donly": "cash_unknown",
        "nc": "cash_unknown"}
CLS = {"edj": "confirmed", "jcp": "confirmed", "div": "confirmed", "disp": "confirmed", "donly": "date_only",
       "nc": "not_covered", "split": "confirmed"}
NET = {"edj": 0.085, "jcp": 0.17, "div": 0.15, "donly": 0.0425}     # applied (net of 15% where JCP / assumed JCP)
CODE = {"edj": "EDJ", "jcp": "EJ", "div": "ED", "disp": "EJ", "donly": "EX", "split": "EB"}
rng = np.random.default_rng(5)
C = 50 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(DAYS))))
RAW = np.where(DAYS < D["split"], C, C / 2.0)


def _bars(close, dividends=None, split_on=None) -> pd.DataFrame:
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "adj_close": np.nan,
                       "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=DAYS)[BAR_COLUMNS]
    for d, v in (dividends or {}).items():
        df.loc[d, "dividends"] = v
    if split_on is not None:
        df.loc[split_on, "split_ratio"] = 2.0
    return df


# Yahoo .SA-like bars: split-adjusted prices, every cash amount on today's (post-split) basis
ADJ = _bars(np.where(DAYS < D["split"], RAW / 2.0, RAW),
            {D[k]: v / (2.0 if D[k] < D["split"] else 1.0) for k, v in RAW_CASH.items()}, D["split"])
RAWB = _bars(RAW)
GAP = DAYS[200]                                     # a session the Yahoo-like source of GAPP3 lacks


def _cut(df, start, end):
    return df[(df.index >= pd.Timestamp(start, tz="UTC")) & (df.index <= pd.Timestamp(end, tz="UTC"))].copy()


class FakeYahoo(DataProvider):
    code, name = "yahoo", "Fake Yahoo .SA"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_asset_info(self, s):
        return AssetInfo(s, "Synthetic Co", "BRL", "BVMF", "America/Sao_Paulo", AssetClass.EQUITY, None)

    def fetch_bars(self, s, f, start, end):
        out = _cut(ADJ, start, end)
        return out.drop(index=[GAP], errors="ignore") if s.startswith("GAPP3") else out   # one session missing


class FakeCotahist(FakeYahoo):
    code, name = "b3_cotahist", "Fake COTAHIST bars"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=False)

    def fetch_bars(self, s, f, start, end):
        return _cut(RAWB, start, end)


def _registry():
    return ProviderRegistry([FakeYahoo(), FakeCotahist()])


def _records(asset, prov_ids, *, flags=None, cls=None, rule=be.RECONCILIATION_RULE):
    """Reconciliation rows (synthetic classes) for every Yahoo event of ``asset``'s ledger."""
    flags, cls = flags or {}, {**CLS, **(cls or {})}
    led = {r.event_key: r for r in asset._s.scalars(select(CorporateAction).where(
        CorporateAction.asset_id == asset.id, CorporateAction.provider_id == prov_ids["yahoo"],
        CorporateAction.superseded_at.is_(None)))}
    out = []
    for k, ts in D.items():
        split = k == "split"
        key = f"embedded:{'split' if split else 'cash_dividend'}:{ts.date()}"
        c = cls[k]
        out.append(br.ReconciliationRecord(
            asset_id=asset.id, provider_id=prov_ids["yahoo"], event_key=key, corporate_action_id=led[key].id,
            ex_date=ts.date(), action_type="split" if split else "cash_dividend", reconciliation_class=c,
            evidence={"confirmed": "onset", "date_only": "onset_unknown_code"}.get(c),
            marker_date=ts.date() if c in ("confirmed", "date_only") else None,
            marker_code=CODE.get(k) if c in ("confirmed", "date_only") else None,
            event_kind="bonus_or_split" if split else ("cash_unknown" if c in ("date_only", "not_covered") else KIND[k]),
            provider_amount=None if split else float(ADJ.loc[ts, "dividends"]),
            derived_cash_amount=None if split else RAW_CASH[k], derived_ratio=2.0 if split else None,
            flags=list(flags.get(k, [])) + (["value_disputed"] if k == "disp" else []),
            detail={"price_check": {"verdict": "verified"}} if split else {}, rule_version=rule))
    return out


def _listing(s, ticker, prov, *, primary):
    if primary == "yahoo":
        a = ins.create_listing(s, ticker=ticker, venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                               instrument_type_source=SRC, listed_at=date(2010, 1, 4), provider_id=prov["yahoo"].id,
                               provider_symbol=f"{ticker}.SA")
        s.add(AssetSource(asset_id=a.id, provider_id=prov["yahoo"].id, provider_symbol=f"{ticker}.SA", role="primary",
                          price_basis="provider", alias=None, metadata_={}))
        s.add(AssetSource(asset_id=a.id, provider_id=prov["b3_cotahist"].id, provider_symbol=ticker, role="secondary",
                          price_basis="raw_unadjusted", alias=f"{ticker}.B3", metadata_={}))
    else:       # a COTAHIST primary (raw prices) with Yahoo events in the ledger only (events-only source)
        a = ins.create_listing(s, ticker=ticker, venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                               instrument_type_source=SRC, listed_at=date(2010, 1, 4),
                               provider_id=prov["b3_cotahist"].id, provider_symbol=ticker)
        a.metadata_ = {**(a.metadata_ or {}), "price_basis": "raw_unadjusted"}
    s.flush()
    return a


def _ingest_events(s, a, ticker, pay=None):
    recs = ca.embedded_records(ADJ, "yahoo", currency="BRL")
    if pay:
        recs = [dataclasses.replace(r, payment_date=pay[r.ex_date]) if r.ex_date in pay else r for r in recs]
    ca.ingest(s, a, ca.CorporateActionBatch(provider="yahoo", provider_symbol=f"{ticker}.SA", origin="embedded_bars",
                                            window=(date(2024, 1, 1), date(2024, 12, 31)), records=recs), now=T0)
    ca.ingest(s, a, ca.CorporateActionBatch(
        provider="b3_cotahist", provider_symbol=ticker, origin="marker", window=(date(2024, 1, 1), date(2024, 12, 31)),
        records=ca.marker_records([{"ex_date": D["jcp"].date(), "code": "EJ", "especi": "ON EJ NM"},
                                   {"ex_date": D["split"].date(), "code": "EB", "especi": "ON EB NM"}], ticker)),
              now=T0)


@pytest.fixture
def w8(db_session, monkeypatch, tmp_path):
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    monkeypatch.setattr("lmf_quant.data.service.default_registry", _registry)
    s = db_session
    prov = {c: ProviderRow(code=c, name=c) for c in ("yahoo", "b3_cotahist")}
    s.add_all(prov.values())
    s.flush()
    ids = {k: v.id for k, v in prov.items()}
    a = _listing(s, "SYNT3", prov, primary="yahoo")
    p = _listing(s, "PRIM4", prov, primary="cotahist")
    _ingest_events(s, a, "SYNT3")
    _ingest_events(s, p, "PRIM4", pay={D["jcp"].date(): date(2024, 4, 30)})
    repo.upsert_bars(s, a.id, "1d", prov["yahoo"].id, ADJ)
    s.flush()
    a._s = p._s = s
    br.ingest(s, _records(a, ids) + _records(p, ids), now=T0)
    s.commit()
    data = MarketDataService(s, _registry(), today=date(2025, 1, 2))
    return SimpleNamespace(s=s, a=a, p=p, ids=ids, data=data, root=tmp_path)


def _cfg(assets, **kw):
    base = dict(assets=assets, strategy="BUY_AND_HOLD", start_date=date(2024, 1, 2), end_date=date(2024, 12, 30),
                initial_capital=100_000, commission=0.0005, slippage=0.0, risk_free=0.0, currency="BRL",
                fractional_shares=True, price_adjustment="total_return", interest_on_cash=False)
    return BacktestConfig(**{**base, **kw})


def _run(w, cfg, rules=None, **kw):
    return BacktestRunner(w.s, w.data, execution_rules=rules, **kw).run(cfg, persist=False)


def _codes(r):
    return [x["code"] for x in r.warnings]


@pytest.mark.parametrize("sym", ["SYNT3.B3", "PRIM4"])
def test_values_applied_to_raw_cotahist_bars(w8, sym):
    cfg = _cfg([sym])
    v7, v8 = _run(w8, cfg, xr.RULES_V7), _run(w8, cfg)
    assert v8.backtest.data_snapshot["execution_rules"]["version"] == xr.RULES_V12   # V12; B4.2c: v10 + side + cap; v10 = rules_v9 + F0.3; rules_v9 = rules_v8 + the calendar pin (C9)
    assert v8.backtest.engine_version == "0.18.0"          # V12; 0.17.0 B4.2c; 0.16.2 B4.0.3; 0.16.1 B4.0.2; 0.16.0 F0.3 (0.15.2 C9; 0.15.1 B3.7 corrections; 0.15.0: rules_v8)
    # the stored raw bars are the dataset: same hash under both rules
    assert v7.backtest.dataset_hash == v8.backtest.dataset_hash
    eq7, eq8 = v7.engine.timeseries["equity"], v8.engine.timeseries["equity"]
    k = 3
    # rules_v7: the raw series - the 2:1 split booked as a -50% loss, no dividend
    assert eq7.iloc[-1] / eq7.iloc[k] == pytest.approx(RAW[-1] / RAW[k], rel=1e-9)
    # rules_v8: split neutral, the APPLIED net cash reinvested on its ex bar (disputed / date-only left out)
    exp = RAW[-1] * 2.0 / RAW[k]
    for key, net in NET.items():
        exp *= 1 + net / RAW[DAYS.get_loc(D[key])]
    assert eq8.iloc[-1] / eq8.iloc[k] == pytest.approx(exp, rel=1e-9)
    c7, c8 = set(_codes(v7)), set(_codes(v8))
    assert "br_unadjusted_event_in_window" in c7 and "br_unadjusted_event_in_window" not in c8
    assert "raw_prices" in c7 and "raw_prices" not in c8
    assert {"br_event_values_applied", "br_dividend_or_jcp_assumed_jcp", "br_event_not_confirmed",
            "br_event_not_applied"} <= c8
    (na,) = [x for x in v8.warnings if x["code"] == "br_event_not_applied"]
    assert f"{D['disp'].date()} (value disputed)" in na["message"] and str(D["nc"].date()) in na["message"]
    rec = v8.backtest.data_snapshot["br_event_values"]["listings"][sym]
    assert (rec["cash_applied"], rec["splits_applied"], rec["jcp_net"], rec["assumed_jcp"]) == (4, 1, 3, 2)
    assert rec["reconciliation_rule"] == "br_reconcile_v4" and rec["as_of"]
    assert v8.backtest.data_snapshot["event_knowledge"]["as_of"] == rec["as_of"]      # rerun pins the same instant
    # the Yahoo values make the result exploratory (data tier), stated
    assert "yahoo" in v8.backtest.data_snapshot["data_tier"]["providers"]
    assert "yahoo" not in v7.backtest.data_snapshot["data_tier"]["providers"]


def test_yahoo_sa_listing_is_unchanged_v7_equals_v8(w8):
    for kw in ({}, {"price_adjustment": "cash_income"}, {"fractional_shares": False}):
        cfg = _cfg(["SYNT3"], **kw)
        v7, v8 = _run(w8, cfg, xr.RULES_V7), _run(w8, cfg)
        pd.testing.assert_frame_equal(v7.engine.timeseries, v8.engine.timeseries, check_exact=True)
        pd.testing.assert_frame_equal(v7.engine.orders, v8.engine.orders, check_exact=True)
        assert v7.backtest.dataset_hash == v8.backtest.dataset_hash
        assert "br_event_values" not in v8.backtest.data_snapshot
        assert not {c for c in _codes(v8) if c.startswith("br_event_values") or c == "br_event_not_applied"}


def test_whole_shares_follow_the_split_and_the_traded_price_is_the_raw_close(w8):
    cfg = _cfg(["PRIM4"], fractional_shares=False, initial_capital=100_003, price_adjustment="cash_income")
    r = _run(w8, cfg)
    q = r.engine.quantities["PRIM4"]                 # engine units: canonical basis (pre-split price = raw / 2)
    k = pd.Series(np.where(q.index < D["split"], 0.5, 1.0), index=q.index)
    real = q * k                                     # real shares = units x (adjusted / traded price)
    i = q.index.get_loc(D["split"])
    assert real.iloc[i - 1] == pytest.approx(round(real.iloc[i - 1]), abs=1e-6)          # whole REAL shares
    assert real.iloc[i] == pytest.approx(2 * real.iloc[i - 1], rel=1e-12)                # x the factor on the ex bar
    o = r.engine.orders.iloc[0]
    day = pd.Timestamp(o["exec_ts"])
    raw_open = float(RAWB.loc[day, "open"])
    assert o["ref_price"] / float(k.loc[day]) == pytest.approx(raw_open, rel=1e-12)    # traded at the raw price
    assert o["quantity"] * float(k.loc[day]) == pytest.approx(round(o["quantity"] * float(k.loc[day])), abs=1e-6)


def test_cash_income_receivable_until_the_payment_date(w8):
    cfg = _cfg(["PRIM4"], price_adjustment="cash_income")
    r = _run(w8, cfg)
    ts = r.engine.timeseries
    jcp, pay = D["jcp"], pd.Timestamp("2024-04-30", tz="UTC")
    mid = ts.index[(ts.index >= jcp) & (ts.index < pay)]
    q = r.engine.quantities["PRIM4"]                 # units of the canonical (split-adjusted) basis
    basis = {k: 2.0 if D[k] < D["split"] else 1.0 for k in NET}
    assert ts.loc[mid[0], "income_receivable"] == pytest.approx(q.loc[mid[0]] * 0.17 / 2.0, rel=1e-9)
    assert ts.loc[pay:, "income_receivable"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert "dividend_payment_date_missing" in _codes(r)          # the other values: no payment date (Yahoo)
    total = r.backtest.data_snapshot["income"]["total_cash_income"]
    exp = sum(q.loc[D[k]] * NET[k] / basis[k] for k in NET)
    assert total == pytest.approx(exp, rel=1e-9)                 # each applied value once, net


def test_rows_of_another_reconciliation_rule_are_never_read(w8):
    s, ids = w8.s, w8.ids
    cfg = _cfg(["PRIM4"])
    # a NEW version of every PRIM4 row under the older rule label: the current rows are br_reconcile_v3 now
    br.ingest(s, _records(w8.p, ids, rule="br_reconcile_v3"), asset_ids=[w8.p.id],
              now=datetime.now(UTC) + timedelta(seconds=1))
    s.commit()
    v7 = _run(w8, cfg, xr.RULES_V7)
    v8 = _run(w8, cfg, knowledge_as_of=datetime.now(UTC) + timedelta(minutes=5))
    pd.testing.assert_frame_equal(v7.engine.timeseries, v8.engine.timeseries, check_exact=True)
    (na,) = [x for x in v8.warnings if x["code"] == "br_event_not_applied"]
    assert "br_reconcile_v4" in na["message"]


def test_the_state_is_pinned_by_the_run_instant(w8):
    s, ids = w8.s, w8.ids
    cfg = _cfg(["PRIM4"])
    first = _run(w8, cfg)
    t = first.backtest.data_snapshot["br_event_values"]["listings"]["PRIM4"]["as_of"]
    # a later revision disputes the June dividend
    br.ingest(s, _records(w8.p, ids, flags={"div": ["value_disputed"]}), asset_ids=[w8.p.id],
              now=datetime.now(UTC) + timedelta(seconds=1))
    s.commit()
    rerun = _run(w8, cfg, knowledge_as_of=t)                     # a rerun passes the original's instant
    pd.testing.assert_frame_equal(first.engine.timeseries, rerun.engine.timeseries, check_exact=True)
    later = _run(w8, cfg, knowledge_as_of=datetime.now(UTC) + timedelta(minutes=5))
    assert later.engine.timeseries["equity"].iloc[-1] < first.engine.timeseries["equity"].iloc[-1]
    assert later.backtest.data_snapshot["br_event_values"]["listings"]["PRIM4"]["cash_applied"] == 3


def _spec() -> ResearchSpec:
    return ResearchSpec.model_validate({"config": {
        "assets": ["PRIM4"], "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 5, "slow_period": 30},
        "start_date": "2024-01-02", "end_date": "2024-12-30", "initial_capital": 100000, "commission": 0.0005,
        "slippage": 0.0005, "currency": "BRL", "risk_free": 0.0, "fractional_shares": False},
        "study": {"type": "backtest"}})


def _exp(s, e) -> Experiment:
    svc.submit(s, e)
    svc.run(s, e.id, workers=1)
    s.refresh(e)
    assert e.status == "succeeded", e.error
    return e


def test_snapshot_replay_and_live_reproduction_are_exact(w8):
    from lmf_quant.data.snapshots import KNOWLEDGE_AS_OF_KEY, RECONCILIATION_PREFIX

    s, ids = w8.s, w8.ids
    e = _exp(s, svc.create(s, _spec(), "v8 raw COTAHIST"))
    b = s.get(Backtest, e.backtest_id)
    assert b.data_snapshot["execution_rules"]["version"] == xr.RULES_V12 and "br_event_values" in b.data_snapshot   # V12; B4.2c
    m = s.get(DatasetSnapshot, e.dataset_snapshot_id).manifest
    keys = {i["key"] for i in m["items"]}
    assert f"{RECONCILIATION_PREFIX}{w8.p.id}" in keys and KNOWLEDGE_AS_OF_KEY in keys
    # a later revision of the reconciliation: the replay serves the recorded rows at the recorded instant
    br.ingest(s, _records(w8.p, ids, flags={"jcp": ["value_disputed"]}), asset_ids=[w8.p.id],
              now=datetime.now(UTC) + timedelta(seconds=1))
    s.commit()
    rep = s.get(Experiment, svc.reproduce(s, e.id, "snapshot").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.status == "succeeded" and rep.reproduction["exact"], rep.reproduction
    live = s.get(Experiment, svc.reproduce(s, e.id, "live").id)
    svc.run(s, live.id, workers=1)
    s.refresh(live)
    assert live.status == "succeeded" and live.reproduction["results_identical"], live.reproduction


def test_paper_account_on_rules_v8_reconciles_with_the_backtest(w8):
    from lmf_quant.database.models import PaperEvent
    from lmf_quant.services import paper

    s = w8.s
    cfg = _cfg(["PRIM4"], price_adjustment="cash_income", fractional_shares=False, initial_capital=100_003,
               end_date=date(2024, 12, 27))
    acct = paper.create_account(s, "v8", cfg)
    assert paper.execution_rules(s, acct) == xr.RULES_V12      # V12: NEW accounts on rules_v12; B4.2c: rules_v11; v10 = rules_v9 + F0.3; rules_v9 = rules_v8 + the calendar pin
    paper.advance(s, acct.id, None, w8.data)
    types = [e.type for e in s.scalars(select(PaperEvent).where(PaperEvent.account_id == acct.id))]
    assert {"dividend_accrued", "dividend_paid", "dividend"} <= set(types)
    rec = paper.reconcile(s, acct.id, w8.data)
    assert rec["status"] == "ok", rec["checks"]


def test_canonical_bars_total_return_matches_the_yahoo_bars_with_net_jcp(w8):
    """Cross-check of the derivation: raw + the applied (gross-equivalent) values reproduce the Yahoo-like bars' total
    return; with JCP net the difference is the withheld 15% only."""
    raw = RAWB.copy()
    raw.attrs["source"] = {"provider": "b3_cotahist"}
    rows = [{**r.values(), "provider": "yahoo", "ex_date": r.ex_date, "marker_date": r.marker_date}
            for r in _records(w8.p, w8.ids)]
    p = be.plan(rows, ca.ledger_frame(w8.s, w8.p.id), raw, as_of=datetime.now(UTC))
    assert len(p.cash) == 4 and len(p.splits) == 1
    canon = be.canonical_bars(raw, p)
    tr = apply_price_adjustment(canon, PriceAdjustment.TOTAL_RETURN).bars["close"]
    applied = {c["event_key"] for c in p.cash}
    ya = ADJ.copy()
    keep = {ts for ts in ya.index if f"embedded:cash_dividend:{ts.date()}" in applied}
    ya.loc[~ya.index.isin(list(keep)), "dividends"] = 0.0
    gross = {c["bar_date"]: c["gross"] / c["net"] for c in p.cash}
    for c in p.cash:                      # Yahoo's GROSS amount x the net share = the applied value
        ts = pd.Timestamp(c["bar_date"], tz="UTC")
        ya.loc[ts, "dividends"] = ya.loc[ts, "dividends"] / gross[c["bar_date"]]
    ty = apply_price_adjustment(ya, PriceAdjustment.TOTAL_RETURN).bars["close"]
    assert tr.iloc[-1] / tr.iloc[0] == pytest.approx(ty.iloc[-1] / ty.iloc[0], rel=1e-12)


def test_decisions_see_an_applied_value_only_from_its_usable_from(w8):
    """PIT: the trailing dividend criteria count an applied value from the later of its bar and its knowledge row's
    usable_from (the row of the Yahoo event, provider yahoo, re-dated on the bar where the value was applied)."""
    from sqlalchemy import update

    from lmf_quant.data import event_knowledge as ek
    from lmf_quant.database.models import CorporateActionKnowledge

    s = w8.s
    ek.ingest_knowledge(s, asset_ids=[w8.p.id], now=T0)
    s.execute(update(CorporateActionKnowledge).where(CorporateActionKnowledge.asset_id == w8.p.id)
              .values(rule_version=xr.KNOWLEDGE_RULE_V7, detail={"rule_revision": int(xr.KNOWLEDGE_REVISION_V7)}))
    k = s.scalar(select(CorporateActionKnowledge).where(
        CorporateActionKnowledge.asset_id == w8.p.id, CorporateActionKnowledge.provider_id == w8.ids["yahoo"],
        CorporateActionKnowledge.ex_date == D["div"].date(), CorporateActionKnowledge.superseded_at.is_(None)))
    k.usable_from = D["div"].date() + timedelta(days=20)          # synthetic: known only 20 days after the ex bar
    k.knowledge_basis = "provider_announcement"
    s.commit()
    cfg = _cfg(["PRIM4"], universe={"type": "dynamic", "rebalance": "M",
                                    "ranking": {"criterion": "dividend_yield", "window": 60, "select": "top", "n": 1}},
               portfolio={"method": "equal_weight"})
    r = _run(w8, cfg, knowledge_as_of=datetime.now(UTC) + timedelta(minutes=5))
    st = r.backtest.data_snapshot["event_knowledge"]["listings"]["PRIM4"]
    assert st["moved"] == [{"ex_date": D["div"].date().isoformat(),
                            "usable_from": (D["div"].date() + timedelta(days=20)).isoformat()}]
    assert st["events"] == 4 and st["provider"] == "b3_cotahist"


def test_markers_no_applied_value_explains_keep_the_strong_warning(w8):
    """Audit H1: with values applied, a COTAHIST marker no value explains (here a lone EX) keeps the STRONG
    ``br_unadjusted_event_in_window``; a Yahoo event without a reconciliation row is listed in ``br_event_not_applied``."""
    s = w8.s
    lone = pd.Timestamp("2024-07-10", tz="UTC")
    ca.ingest(s, w8.p, ca.CorporateActionBatch(
        provider="b3_cotahist", provider_symbol="PRIM4", origin="marker", window=(date(2024, 1, 1), date(2024, 12, 31)),
        records=ca.marker_records([{"ex_date": D["jcp"].date(), "code": "EJ", "especi": "ON EJ NM"},
                                   {"ex_date": D["split"].date(), "code": "EB", "especi": "ON EB NM"},
                                   {"ex_date": lone.date(), "code": "EX", "especi": "ON EX NM"}], "PRIM4")),
              now=datetime.now(UTC))
    s.commit()
    r = _run(w8, _cfg(["PRIM4"]), knowledge_as_of=datetime.now(UTC) + timedelta(minutes=5))
    (strong,) = [x for x in r.warnings if x["code"] == "br_unadjusted_event_in_window"]
    assert f"{lone.date()} EX" in strong["message"] and str(D["jcp"].date()) not in strong["message"]
    assert "br_event_values_applied" in _codes(r)


def test_event_instant_is_recorded_for_a_raw_listing_without_values(w8):
    """Audit M2: a raw COTAHIST listing records the v8 event instant even when no value applies (no rows yet); the
    rerun reads that state (rows added later do not change it)."""
    s, ids = w8.s, w8.ids
    prov = {k: s.get(ProviderRow, v) for k, v in ids.items()}
    q = _listing(s, "PRIM3", prov, primary="cotahist")
    _ingest_events(s, q, "PRIM3")
    q._s = s
    s.commit()
    first = _run(w8, _cfg(["PRIM3"]))
    t = first.backtest.data_snapshot["event_knowledge"]["as_of"]
    assert t and "br_event_values" not in first.backtest.data_snapshot
    br.ingest(s, _records(q, ids), asset_ids=[q.id], now=datetime.now(UTC) + timedelta(seconds=1))
    s.commit()
    rerun = _run(w8, _cfg(["PRIM3"]), knowledge_as_of=t)
    pd.testing.assert_frame_equal(first.engine.timeseries, rerun.engine.timeseries, check_exact=True)
    later = _run(w8, _cfg(["PRIM3"]), knowledge_as_of=datetime.now(UTC) + timedelta(minutes=5))
    assert later.backtest.data_snapshot["br_event_values"]["listings"]["PRIM3"]["cash_applied"] == 4


def test_decisions_see_gross_values_the_accounting_net(w8):
    """Audit M4: price signals (the strategy's market data) and dividend criteria use the GROSS values; the engine's
    total return the NET (JCP x 0.85)."""
    runner = BacktestRunner(w8.s, w8.data)
    r = runner.run(_cfg(["PRIM4"]), persist=False)
    sig = runner._br_signal["PRIM4"]["close"]
    eq = r.engine.timeseries["equity"]
    k = 3
    gross = RAW[-1] * 2.0 / RAW[k]
    for key in NET:
        gross *= 1 + RAW_CASH[key] / RAW[DAYS.get_loc(D[key])]
    assert sig.iloc[-1] / sig.iloc[k] == pytest.approx(gross, rel=1e-9)
    assert eq.iloc[-1] / eq.iloc[k] < sig.iloc[-1] / sig.iloc[k]                 # net < gross
    assert runner._br_gross["PRIM4"].loc[D["jcp"], "dividends"] == pytest.approx(RAW_CASH["jcp"] / 2.0)


def test_alias_bars_never_complement_the_primary_under_v8(w8):
    """Pre-existing defect (audit of v8): a run of the ``.B3`` alias stores COTAHIST secondary bars that then filled the
    primary Yahoo series' missing sessions. From rules_v8 an alias-pinned source never complements; rules_v7 reruns keep
    the old behaviour (recorded runs unchanged)."""
    s, ids = w8.s, w8.ids
    prov = {k: s.get(ProviderRow, v) for k, v in ids.items()}
    _listing(s, "GAPP3", prov, primary="yahoo")
    s.commit()
    cfg = _cfg(["GAPP3"])
    before = _run(w8, cfg)
    _run(w8, _cfg(["GAPP3.B3"]))                       # stores the COTAHIST bars of the alias
    v7 = _run(w8, cfg, xr.RULES_V7)
    v8 = _run(w8, cfg)
    assert GAP not in before.engine.timeseries.index and GAP not in v8.engine.timeseries.index
    pd.testing.assert_frame_equal(before.engine.timeseries, v8.engine.timeseries, check_exact=True)
    assert GAP in v7.engine.timeseries.index                                     # v7: complemented, as recorded runs were
    assert any(c["provider"] == "b3_cotahist" for a in v7.backtest.data_snapshot["assets"] for c in a["complemented"])
    assert not any(a["complemented"] for a in v8.backtest.data_snapshot["assets"])
