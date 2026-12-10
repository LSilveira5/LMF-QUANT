"""B3.6.2 / B3.6.3 - the corporate-actions ledger in the database, the data service and dataset snapshots.

* ingestion is append-only and idempotent: the same batch twice writes nothing (21); a changed event is a NEW version
  and the old one is closed (7); an event absent from an authoritative window is closed without successor; a
  cancellation is a version of its own (12); a full refresh of the bars never deletes ledger rows;
* identity: the ledger is per LISTING - one ticker on two venues (9), a ticker change (10), a listing change without a
  seam (11); a provider failure stores nothing and falls back to nothing (19);
* snapshots: a run that reads no ledger rows keeps format 6 and its id (22); a run that reads them records format 7;
  a replay serves the RECORDED ledger after a later correction (17), identically (18); a live reproduction of a
  format-6 original is "dataset equivalent"; the numbers never depend on the ledger (15 / 16 invariance);
* the migration upgrades a fresh database and an existing one (data kept), and downgrades.

Every ticker, amount and date is SYNTHETIC."""

from __future__ import annotations

import os
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.engine import make_url

from lmf_quant.core.enums import AssetClass, Frequency, InstrumentType
from lmf_quant.core.errors import ProviderError
from lmf_quant.data import corporate_actions as ca
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.data.snapshots import LEDGER_FORMAT, SNAPSHOT_FORMAT, SnapshotData, SnapshotError
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Backtest, CorporateAction, DataIngestion, DatasetSnapshot, Experiment
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as svc
from lmf_quant.services import instruments as ins

pytestmark = pytest.mark.integration
SRC = "test fixture (synthetic)"
T0 = datetime(2026, 10, 1, tzinfo=UTC)


def rec(key: str, ex: date, cash: float = 0.5, **kw) -> ca.CorporateActionRecord:
    return ca.CorporateActionRecord(**{"provider": "alpaca", "origin": "dataset", "event_key": key,
                                       "action_type": "cash_dividend", "ex_date": ex, "cash_amount": cash,
                                       "cash_currency": "USD", "symbol": "SYNT", **kw})


def batch(*records, window=(None, None)) -> ca.CorporateActionBatch:
    return ca.CorporateActionBatch(provider="alpaca", provider_symbol="SYNT", origin="dataset", window=window,
                                   records=list(records))


@pytest.fixture
def listing(db_session):
    s = db_session
    a = ins.create_listing(s, ticker="SYNT", venue="XNYS", currency="USD", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, listed_at=date(2015, 1, 2))
    s.flush()
    return s, a


def rows(s, a) -> list[CorporateAction]:
    return list(s.scalars(select(CorporateAction).where(CorporateAction.asset_id == a.id)
                          .order_by(CorporateAction.id)))


# --- append-only ingestion

def test_ingestion_is_idempotent_and_a_revision_is_a_new_version(listing):
    s, a = listing
    b1 = batch(rec("alpaca:1", date(2024, 3, 1)), rec("alpaca:2", date(2024, 6, 3), 0.6))
    r1 = ca.ingest(s, a, b1, now=T0)
    assert (r1["inserted"], r1["unchanged"]) == (2, 0)
    r2 = ca.ingest(s, a, b1, now=T0 + timedelta(days=1))          # 21: idempotent
    assert (r2["inserted"], r2["revised"], r2["unchanged"]) == (0, 0, 2) and len(rows(s, a)) == 2
    b2 = batch(rec("alpaca:1", date(2024, 3, 1), 0.55), rec("alpaca:2", date(2024, 6, 3), 0.6))
    r3 = ca.ingest(s, a, b2, now=T0 + timedelta(days=2))          # 7: a later correction
    assert (r3["revised"], r3["unchanged"]) == (1, 1)
    all_rows = rows(s, a)
    old, new = [r for r in all_rows if r.event_key == "alpaca:1"]
    assert (old.cash_amount, new.cash_amount) == (0.5, 0.55)
    assert old.superseded_at == T0 + timedelta(days=2) and old.superseded_by == new.id and new.superseded_at is None
    led = ca.ledger_frame(s, a.id)
    assert len(led) == 3 and len(ca.current(led)) == 2
    before = ca.as_of_ingestion(led, T0 + timedelta(days=1))      # what the database knew then
    assert sorted(before["cash_amount"]) == [0.5, 0.6]


def test_disappearance_inside_the_window_and_cancellation(listing):
    s, a = listing
    ca.ingest(s, a, batch(rec("alpaca:1", date(2024, 3, 1)), rec("alpaca:2", date(2024, 9, 2)),
                          window=(date(2024, 1, 1), date(2024, 12, 31))), now=T0)
    # a later download of Q1 only: alpaca:2 (September) is outside its window - untouched; alpaca:1 is gone
    r = ca.ingest(s, a, batch(rec("alpaca:3", date(2024, 2, 1)), window=(date(2024, 1, 1), date(2024, 3, 31))),
                  now=T0 + timedelta(days=1))
    assert r["disappeared"] == 1
    gone = next(x for x in rows(s, a) if x.event_key == "alpaca:1")
    assert gone.superseded_at is not None and gone.superseded_by is None       # closed, never deleted
    # 12: cancelled at the source -> a new version with status cancelled (not the active one)
    r = ca.ingest(s, a, batch(rec("alpaca:2", date(2024, 9, 2), status="cancelled")), now=T0 + timedelta(days=2))
    assert r["revised"] == 1
    cur = ca.current(ca.ledger_frame(s, a.id))
    assert list(cur["status"]) == ["cancelled"] and "cancelled" in cur["quality_flags"].iloc[0]
    bars = _bars(pd.bdate_range("2024-01-01", "2024-12-31", tz="UTC"))
    assert ca.reconcile(bars, ca.reference_rows(ca.ledger_frame(s, a.id), "alpaca"), provider="alpaca")[
        "compared"] == 0                                             # a cancelled event is never expected in bars


def test_rejections_are_reported_not_stored(listing):
    s, a = listing
    r = ca.ingest(s, a, batch(rec("alpaca:x", None), rec("alpaca:y", date(2024, 3, 1), symbol="OTHR"),
                              rec("alpaca:z", date(2010, 1, 4))), now=T0, aliases=ca.listing_aliases(s, a))
    assert {x["reason"] for x in r["rejected"]} == {"missing_ex_date", "wrong_listing", "outside_listing_bounds"}
    assert rows(s, a) == []


# --- identity

def test_same_ticker_on_two_venues_keeps_two_ledgers(listing):
    s, a = listing                                                  # 9
    b3 = ins.create_listing(s, ticker="SYNT", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                            instrument_type_source=SRC, listed_at=date(2015, 1, 2))
    s.flush()
    ca.ingest(s, a, batch(rec("alpaca:1", date(2024, 3, 1))), now=T0)
    assert len(ca.ledger_frame(s, a.id)) == 1 and ca.ledger_frame(s, b3.id).empty
    # the same provider key on the other listing is another event (per-listing uniqueness)
    ca.ingest(s, b3, batch(rec("alpaca:1", date(2024, 3, 1), cash_currency="BRL")), now=T0)
    assert len(ca.ledger_frame(s, b3.id)) == 1 and len(ca.ledger_frame(s, a.id)) == 1


def test_ticker_change_keeps_the_listing_and_its_events(listing):
    s, a = listing                                                  # 10
    ca.ingest(s, a, batch(rec("alpaca:1", date(2023, 3, 1))), now=T0, aliases=ca.listing_aliases(s, a))
    ins.change_ticker(s, a, "NEWT", date(2024, 1, 2), source=SRC)
    s.flush()
    aliases = ca.listing_aliases(s, a)
    assert {"SYNT", "NEWT"} <= aliases
    r = ca.ingest(s, a, batch(rec("alpaca:1", date(2023, 3, 1)), rec("alpaca:2", date(2024, 3, 1), symbol="NEWT")),
                  now=T0 + timedelta(days=1), aliases=aliases)
    assert (r["inserted"], r["unchanged"], r["rejected"]) == (1, 1, [])
    assert len(ca.current(ca.ledger_frame(s, a.id))) == 2


def test_a_listing_change_without_a_seam_does_not_inherit_events(listing):
    s, a = listing                                                  # 11
    succ = ins.create_listing(s, ticker="SYNU", venue="XNAS", currency="USD", instrument_type=InstrumentType.STOCK,
                              instrument_type_source=SRC, listed_at=date(2024, 6, 3))
    s.flush()
    ca.ingest(s, a, batch(rec("alpaca:sp", date(2024, 7, 1), action_type="spin_off", cash_amount=None,
                              cash_currency=None, unsupported_reason="spin_off: NOT applied")), now=T0)
    bars = _bars(pd.bdate_range("2024-06-03", "2024-12-31", tz="UTC"))
    bars.attrs["source"] = {"provider": "csv"}
    assert ca.run_warnings("SYNU", ca.ledger_frame(s, succ.id), bars, currency="USD", backfill=None,
                           start=date(2024, 6, 3), end=date(2024, 12, 31)) == []
    w = ca.run_warnings("SYNT", ca.ledger_frame(s, a.id), bars, currency="USD", backfill=None,
                        start=date(2024, 6, 3), end=date(2024, 12, 31))
    assert [x["code"] for x in w] == ["unsupported_corporate_action"]


# --- the data service hook

DAYS = pd.bdate_range("2024-01-01", "2024-06-28", tz="UTC", name="ts")


def _bars(days, div_at=None, split_at=None) -> pd.DataFrame:
    c = pd.Series(100 + np.arange(len(days)) * 0.1, index=days)
    df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": np.nan, "volume": 1e4,
                       "dividends": 0.0, "split_ratio": 1.0}, index=days)[BAR_COLUMNS]
    for ts, v in (div_at or {}).items():
        df.loc[ts, "dividends"] = v
    for ts, v in (split_at or {}).items():
        df.loc[ts, "split_ratio"] = v
    return df


class FakeAlpaca(DataProvider):
    """Bars with an embedded dividend and (from ``split_from``) a split, plus the dataset batch behind them."""
    code, name = "fake_ca", "Fake corporate-actions provider"
    fail = False
    split = False

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_asset_info(self, s):
        return AssetInfo(s, "Synthetic Co", "USD", "XNYS", "America/New_York", AssetClass.EQUITY, None)

    def fetch_bars(self, s, f, start, end):
        if self.fail:
            raise ProviderError("fake: corporate-actions endpoint down")
        div_ts = DAYS[20]
        split_ts = DAYS[100]
        bars = _bars(DAYS, {div_ts: 0.25 if self.split else 0.5}, {split_ts: 2.0} if self.split else None)
        recs = [ca.CorporateActionRecord(provider=self.code, origin="dataset", event_key="fake:d1",
                                         action_type="cash_dividend", ex_date=div_ts.date(), cash_amount=0.5,
                                         cash_currency="USD", symbol="SYNT")]
        if self.split:
            recs.append(ca.CorporateActionRecord(provider=self.code, origin="dataset", event_key="fake:s1",
                                                 action_type="split", ex_date=split_ts.date(), ratio_new=2.0,
                                                 ratio_old=1.0, symbol="SYNT"))
        out = bars[(bars.index >= pd.Timestamp(start, tz="UTC")) & (bars.index <= pd.Timestamp(end, tz="UTC"))]
        out = out.copy()
        out.attrs["corporate_action_batches"] = [ca.CorporateActionBatch(
            provider=self.code, provider_symbol=s, origin="dataset", window=(start, end), records=recs)]
        return out


@pytest.fixture
def served(db_session):
    s = db_session
    prov = ProviderRow(code="fake_ca", name="fake")
    s.add(prov)
    s.flush()
    a = ins.create_listing(s, ticker="SYNT", venue="XNYS", currency="USD", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, provider_id=prov.id, provider_symbol="SYNT")
    s.flush()
    fake = FakeAlpaca()
    return s, a, fake, MarketDataService(s, ProviderRegistry([fake]), today=date(2024, 7, 1))


def test_ensure_bars_feeds_the_ledger_and_a_full_refresh_keeps_it(served):
    s, a, fake, svc_ = served
    summ = svc_.ensure_bars(a, Frequency.D1, date(2024, 1, 1), date(2024, 3, 29))
    assert [r["origin"] for r in summ.corporate_actions] == ["dataset", "embedded_bars"]
    led = ca.ledger_frame(s, a.id)
    assert sorted(led["origin"]) == ["dataset", "embedded_bars"]
    ing = s.scalar(select(DataIngestion).where(DataIngestion.asset_id == a.id))
    assert "corporate_actions_ledger=" in ing.transformation and led["ingestion_id"].notna().all()
    # I2 on the stored bars: the dataset explains them
    assert not ca.reconcile(repo.load_bars(s, a.id, "1d"), ca.reference_rows(led, "fake_ca"),
                            provider="fake_ca")["divergent"]
    # a split arrives: the bars are deleted and re-downloaded IN FULL; the ledger is not deleted
    fake.split = True
    summ = svc_.ensure_bars(a, Frequency.D1, date(2024, 1, 1), date(2024, 6, 28))
    assert summ.full_refresh
    led2 = ca.ledger_frame(s, a.id)
    assert set(led["id"]) <= set(led2["id"])                       # every earlier row is still there
    emb = led2[(led2["origin"] == "embedded_bars") & (led2["action_type"] == "cash_dividend")]
    # the embedded dividend was re-scaled by the provider (0.5 -> 0.25) but its normalized value did not change:
    # NO revision (one version)
    assert len(emb) == 1 and emb["cash_amount"].iloc[0] == 0.5
    cur = ca.current(led2)
    assert sorted(cur["event_key"]) == [f"embedded:cash_dividend:{DAYS[20].date()}",
                                        f"embedded:split:{DAYS[100].date()}",
                                        "fake:d1", "fake:s1"]
    assert not ca.reconcile(repo.load_bars(s, a.id, "1d"), ca.reference_rows(led2, "fake_ca"),
                            provider="fake_ca")["divergent"]


def test_a_provider_failure_stores_nothing_and_falls_back_to_nothing(served):
    s, a, fake, svc_ = served                                        # 19
    fake.fail = True
    with pytest.raises(ProviderError, match="endpoint down"):
        svc_.ensure_bars(a, Frequency.D1, date(2024, 1, 1), date(2024, 3, 29))
    assert ca.ledger_frame(s, a.id).empty and repo.load_bars(s, a.id, "1d").empty


# --- snapshots / runs (B3.6.3)

RUN_DAYS = pd.bdate_range("2020-01-02", "2023-12-29", tz="UTC")


@pytest.fixture
def world(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    s = db_session
    prov = ProviderRow(code="csv", name="CSV import")
    s.add(prov)
    s.flush()
    a = ins.create_listing(s, ticker="LEDG3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, listed_at=date(2019, 1, 2), provider_id=prov.id,
                           provider_symbol="LEDG3")
    rng = np.random.default_rng(7)
    c = 30 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(RUN_DAYS))))
    div = np.zeros(len(RUN_DAYS))
    div[[150, 600]] = c[[150, 600]] * 0.02
    repo.upsert_bars(s, a.id, "1d", prov.id, pd.DataFrame(
        {"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": np.nan, "volume": 1e5,
         "dividends": div, "split_ratio": 1.0}, index=RUN_DAYS))
    s.flush()
    return SimpleNamespace(s=s, a=a, root=tmp_path)


def spec() -> ResearchSpec:
    return ResearchSpec.model_validate({"config": {
        "assets": ["LEDG3"], "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 60},
        "start_date": "2020-06-01", "end_date": "2023-12-28", "initial_capital": 100000, "commission": 0.0005,
        "slippage": 0.0005, "currency": "BRL", "risk_free": 0.0, "fractional_shares": True},
        "study": {"type": "backtest"}})


def run(s, e) -> Experiment:
    svc.submit(s, e)
    svc.run(s, e.id, workers=1)
    s.refresh(e)
    assert e.status == "succeeded", e.error
    return e



def _rep(s, orig, mode):
    rep = s.get(Experiment, svc.reproduce(s, orig.id, mode).id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.status == "succeeded", rep.error
    return rep


def codes(s, e) -> list[str]:
    return [w["code"] for w in s.get(Backtest, e.backtest_id).warnings]


def spin_off(status: str = "implemented") -> ca.CorporateActionBatch:
    return ca.CorporateActionBatch(provider="alpaca", provider_symbol="LEDG3", origin="dataset", window=(None, None),
                                   records=[ca.CorporateActionRecord(
                                       provider="alpaca", origin="dataset", event_key="alpaca:sp1",
                                       action_type="spin_off", ex_date=date(2022, 3, 1), status=status,
                                       subtype="parent", ratio_new=0.2, ratio_old=1.0,
                                       unsupported_reason="spin_off (parent): NOT applied")])


def test_ledger_snapshots_replays_and_reproductions(world):
    w, s = world, world.s
    # 22: no ledger rows -> format 6, exactly as before; no ledger warning
    e1 = run(s, svc.create(s, spec(), "before the ledger"))
    m1 = s.get(DatasetSnapshot, e1.dataset_snapshot_id).manifest
    assert m1["format"] == SNAPSHOT_FORMAT == 6 and not any(i["key"].startswith("corporate_actions:")
                                                           for i in m1["items"])
    assert "unsupported_corporate_action" not in codes(s, e1)
    # the ledger gets an unsupported event inside the period
    ca.ingest(s, w.a, spin_off(), now=T0)
    s.commit()
    # live reproduction: reads the ledger (format 7), warns, numbers identical (15/16: the ledger is never applied)
    e2 = _rep(s, e1, "live")
    m2 = s.get(DatasetSnapshot, e2.dataset_snapshot_id).manifest
    assert m2["format"] == LEDGER_FORMAT and f"corporate_actions:{w.a.id}" in {i["key"] for i in m2["items"]}
    v = e2.reproduction
    assert v["dataset_equivalent"] and v["results_identical"] and "ledger" in v["dataset_note"]
    assert "unsupported_corporate_action" in codes(s, e2)
    sec = m2["corporate_actions"]
    assert sec["dataset"] == "corporate_actions" and sec["ledger"][0]["unsupported"] == 1
    b1, b2 = s.get(Backtest, e1.backtest_id), s.get(Backtest, e2.backtest_id)
    assert b1.dataset_hash == b2.dataset_hash                         # the engine's input did not change
    # 18: replay of the format-6 original - exact, still no ledger warning (the live ledger is never read)
    r1 = _rep(s, e1, "snapshot")
    assert r1.reproduction["exact"] and "unsupported_corporate_action" not in codes(s, r1)
    # 17: a later correction (the source cancels the event) ...
    ca.ingest(s, w.a, spin_off("cancelled"), now=T0 + timedelta(days=3))
    s.commit()
    r2 = _rep(s, e2, "snapshot")                                     # ... the replay serves the RECORDED version
    assert r2.reproduction["exact"] and "unsupported_corporate_action" in codes(s, r2)
    assert s.get(Backtest, r2.backtest_id).warnings == b2.warnings  # identical warnings (18)
    e3 = run(s, svc.create(s, spec(), "after the correction"))       # a NEW run reads the corrected ledger
    assert e3.dataset_snapshot_id != e2.dataset_snapshot_id and "unsupported_corporate_action" not in codes(s, e3)
    assert svc.compared_results(e3.results) == svc.compared_results(e2.results) == svc.compared_results(e1.results)
    # the ledger section is verified on load
    snap = SnapshotData(w.root, e2.dataset_snapshot_id)
    snap.verify()
    import json
    path = snap.path / "manifest.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    m["corporate_actions"]["ledger"][0]["unsupported"] = 0
    path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(SnapshotError, match="corporate_actions"):
        SnapshotData(w.root, e2.dataset_snapshot_id).verify()


# --- migration

def _alembic(url: str, *args: str) -> None:
    from alembic.config import Config

    from alembic import command
    from lmf_quant.config.settings import get_settings

    old = os.environ.get("LMF_DATABASE_URL")
    os.environ["LMF_DATABASE_URL"] = url
    get_settings.cache_clear()
    try:
        cfg = Config(os.path.join(os.path.dirname(__file__), "..", "..", "alembic.ini"))
        getattr(command, args[0])(cfg, *args[1:])
    finally:
        if old is None:
            os.environ.pop("LMF_DATABASE_URL", None)
        else:
            os.environ["LMF_DATABASE_URL"] = old
        get_settings.cache_clear()


@pytest.fixture
def scratch_db(db_engine):
    url = make_url(db_engine.url).set(database=f"{db_engine.url.database}_migr")
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.execute(text(f'DROP DATABASE IF EXISTS "{url.database}"'))
        c.execute(text(f'CREATE DATABASE "{url.database}"'))
    yield url.render_as_string(hide_password=False)
    with admin.connect() as c:
        c.execute(text(f'DROP DATABASE IF EXISTS "{url.database}" WITH (FORCE)'))
    admin.dispose()


def test_migration_fresh_install_and_existing_database(scratch_db):
    from lmf_quant.database.models import Base

    _alembic(scratch_db, "upgrade", "b7e2c9a41d56")                 # an EXISTING database at the previous head
    eng = create_engine(scratch_db)
    with eng.begin() as c:
        c.execute(text("INSERT INTO data_providers (code, name, requires_api_key, capabilities) "
                       "VALUES ('keep', 'kept row', false, '{}')"))
    assert "corporate_actions" not in inspect(eng).get_table_names()
    _alembic(scratch_db, "upgrade", "head")
    insp = inspect(eng)
    assert "corporate_actions" in insp.get_table_names()
    model = Base.metadata.tables["corporate_actions"]
    cols = {c["name"]: c for c in insp.get_columns("corporate_actions")}
    assert set(cols) == {c.name for c in model.columns}
    assert {n: cols[n]["nullable"] for n in cols} == {c.name: c.nullable for c in model.columns}
    idx = {i["name"]: i for i in insp.get_indexes("corporate_actions")}
    assert {i.name for i in model.indexes} <= set(idx) and idx["uq_corporate_actions_current_event"]["unique"]
    checks = {c["name"] for c in insp.get_check_constraints("corporate_actions")}
    assert {c.name for c in model.constraints if c.__class__.__name__ == "CheckConstraint"} <= checks
    assert set(idx) == {i.name for i in model.indexes}                # migrations == model (hardening included)
    assert "ix_corporate_actions_provider_id" not in idx and "ix_corporate_actions_superseded_by" in idx
    fk = next(f for f in insp.get_foreign_keys("corporate_actions") if f["referred_table"] == "assets")
    assert fk["options"].get("ondelete") == "RESTRICT"
    with eng.connect() as c:                                         # existing data untouched
        assert c.scalar(text("SELECT name FROM data_providers WHERE code = 'keep'")) == "kept row"
    _alembic(scratch_db, "downgrade", "c3a9e7d1f402")                 # the hardening migration alone
    insp = inspect(eng)
    assert "ix_corporate_actions_provider_id" in {i["name"] for i in insp.get_indexes("corporate_actions")}
    fk = next(f for f in insp.get_foreign_keys("corporate_actions") if f["referred_table"] == "assets")
    assert fk["options"].get("ondelete") == "CASCADE"
    _alembic(scratch_db, "upgrade", "head")
    _alembic(scratch_db, "downgrade", "b7e2c9a41d56")
    assert "corporate_actions" not in inspect(eng).get_table_names()
    _alembic(scratch_db, "upgrade", "head")                           # and again (fresh table)
    assert "corporate_actions" in inspect(eng).get_table_names()
    eng.dispose()


def test_migration_fresh_install_in_one_step(scratch_db):
    _alembic(scratch_db, "upgrade", "head")                          # an empty database straight to head
    eng = create_engine(scratch_db)
    with eng.connect() as c:
        assert c.scalar(text("SELECT version_num FROM alembic_version")) == "a6c2e9d14b73"   # head (v2.0 covenants; before it 7fac1b238e31 B4.4; before it c4f1a8d62e07 B4.1.3b, f2b7d4a9c615 B4 F0.3)
        assert c.scalar(text("SELECT count(*) FROM corporate_actions")) == 0
    eng.dispose()


# --- audit 2026-10-17 regressions (each failed before its fix)

def test_h1_a_process_date_batch_never_closes_what_it_did_not_ask_for(listing):
    s, a = listing
    late = rec("alpaca:sp", date(2022, 4, 11), cash_amount=None, cash_currency=None, action_type="spin_off",
               unsupported_reason="spin_off: NOT applied", payload={"process_date": "2025-07-18"})   # T 2022-04-11
    undated = rec("alpaca:nd", date(2021, 6, 1), payload={})
    inside = rec("alpaca:in", date(2021, 3, 1), payload={"process_date": "2021-03-15"})
    keep = rec("alpaca:k", date(2021, 9, 1), payload={"process_date": "2021-09-20"})
    ca.ingest(s, a, batch(late, undated, inside, keep), now=T0)
    # a backward-extension download: ex-dates 2020-07-27..2022-12-31, process dates queried up to +120 d only
    b = batch(keep, window=(date(2020, 7, 27), date(2022, 12, 31)))
    b.process_window = (date(2020, 6, 27), date(2023, 4, 30))
    r = ca.ingest(s, a, b, now=T0 + timedelta(days=1))
    closed = {x.event_key for x in rows(s, a) if x.superseded_at is not None}
    assert closed == {"alpaca:in"} and r["disappeared"] == 1        # neither the late spin-off nor the undated one


def test_m2_an_event_outside_the_window_is_never_revised(listing):
    s, a = listing
    ca.ingest(s, a, batch(rec("alpaca:1", date(2016, 3, 1), unsupported_reason="several events on one bar")),
              now=T0)
    # a later download whose span does not reach 2016: the reason (computed on the bars) is absent - not a revision
    r = ca.ingest(s, a, batch(rec("alpaca:1", date(2016, 3, 1)), window=(date(2020, 1, 1), date(2024, 12, 31))),
                  now=T0 + timedelta(days=1))
    assert (r["revised"], r["out_of_window"]) == (0, 1) and len(rows(s, a)) == 1


def test_m3_empty_batches_and_mass_closures_close_nothing(listing):
    s, a = listing
    recs = [rec(f"alpaca:{i}", date(2024, 1, 2) + timedelta(days=30 * i)) for i in range(8)]
    ca.ingest(s, a, batch(*recs, window=(date(2024, 1, 1), date(2024, 12, 31))), now=T0)
    r = ca.ingest(s, a, batch(window=(date(2024, 1, 1), date(2024, 12, 31))), now=T0 + timedelta(days=1))
    assert r["disappeared"] == 0 and r["alerts"][0]["code"] == "empty_batch_not_closing"
    r = ca.ingest(s, a, batch(*recs[:3], window=(date(2024, 1, 1), date(2024, 12, 31))), now=T0 + timedelta(days=2))
    assert r["disappeared"] == 0 and r["alerts"][0]["code"] == "mass_closure_refused"
    assert all(x.superseded_at is None for x in rows(s, a))
    audit = s.scalars(select(DataIngestion).where(DataIngestion.status == ca.AUDIT_STATUS)).all()
    assert len(audit) == 2 and all(x.asset_id is None for x in audit)
    assert sorted("mass_closure" in x.transformation for x in audit) == [False, True]
    r = ca.ingest(s, a, batch(*recs[:7], window=(date(2024, 1, 1), date(2024, 12, 31))), now=T0 + timedelta(days=3))
    assert r["disappeared"] == 1 and r["alerts"] == []               # one of eight: a normal disappearance


def test_h2_rejections_and_duplicates_are_auditable_in_the_database(listing):
    s, a = listing
    pay = {"record_date": date(2024, 3, 1), "payment_date": date(2024, 3, 15),
           "payload": {"process_date": "2024-03-15"}}
    r = ca.ingest(s, a, batch(rec("alpaca:a", date(2024, 3, 1), **pay), rec("alpaca:b", date(2024, 3, 1),
                                                                            subtype="special", **pay),
                              rec("alpaca:x", None)), now=T0, aliases=ca.listing_aliases(s, a))
    assert r["inserted"] == 2 and r["flags"]["possible_duplicate"] == ["alpaca:b"]
    row = next(x for x in rows(s, a) if x.event_key == "alpaca:b")
    assert row.quality_flags[0]["code"] == "possible_duplicate" and row.quality_flags[0]["of"] == "alpaca:a"
    audit = s.scalar(select(DataIngestion).where(DataIngestion.status == ca.AUDIT_STATUS))
    assert audit.asset_id is None and "missing_ex_date" in audit.transformation and "possible_duplicate" in \
        audit.transformation and audit.frequency == "ca"


def test_low_database_clock_and_revision_in_one_transaction(listing):
    s, a = listing
    ca.ingest(s, a, batch(rec("alpaca:1", date(2024, 3, 1))))                 # now=None: the database clock
    r = ca.ingest(s, a, batch(rec("alpaca:1", date(2024, 3, 1), cash_amount=0.6)))
    s.flush()
    assert r["revised"] == 1
    old, new = rows(s, a)
    s.refresh(old)
    assert old.superseded_at >= old.first_seen_at and new.superseded_at is None   # CHECK holds


def test_restrict_a_listing_with_ledger_rows_is_not_deleted(listing):
    from sqlalchemy.exc import IntegrityError

    s, a = listing
    ca.ingest(s, a, batch(rec("alpaca:1", date(2024, 3, 1))), now=T0)
    with pytest.raises(IntegrityError, match="corporate_actions"), s.begin_nested():
        s.execute(text("DELETE FROM assets WHERE id = :i"), {"i": a.id})
    with pytest.raises(IntegrityError, match="record_hash"), s.begin_nested():
        s.execute(text("UPDATE corporate_actions SET record_hash = 'short' WHERE asset_id = :i"), {"i": a.id})


def test_m4_a_ledger_failure_never_aborts_the_bars(served, monkeypatch):
    s, a, fake, svc_ = served

    def boom(*args, **kw):
        raise RuntimeError("ledger down")
    monkeypatch.setattr(ca, "_ingest_download", boom)
    summ = svc_.ensure_bars(a, Frequency.D1, date(2024, 1, 1), date(2024, 3, 29))
    assert summ.rows_written > 0 and summ.corporate_actions[0]["error"].startswith("RuntimeError")
    ing = s.scalar(select(DataIngestion).where(DataIngestion.asset_id == a.id))
    assert "corporate_actions_ledger_error=RuntimeError" in ing.transformation
    assert not repo.load_bars(s, a.id, "1d").empty and ca.ledger_frame(s, a.id).empty


def test_h2_a_duplicate_known_only_later_flags_a_new_version(listing):
    s, a = listing
    pay = {"record_date": date(2025, 9, 2), "payment_date": date(2025, 9, 12),
           "payload": {"process_date": "2025-09-12"}}
    second = rec("alpaca:f9", date(2025, 9, 2), 90.0, subtype="special", **pay)
    ca.ingest(s, a, batch(second), now=T0)                       # stored alone (the other copy was rejected before)
    first = rec("alpaca:e8", date(2025, 9, 2), 90.0, **pay)
    r = ca.ingest(s, a, batch(first, second), now=T0 + timedelta(days=1))
    assert (r["inserted"], r["reflagged"]) == (1, 1)             # TDG 2025-09-02 on the live ledger
    cur = {x.event_key: x for x in rows(s, a) if x.superseded_at is None}
    assert cur["alpaca:f9"].quality_flags[0]["code"] == "possible_duplicate" and cur["alpaca:e8"].quality_flags == []
    old = next(x for x in rows(s, a) if x.event_key == "alpaca:f9" and x.superseded_at is not None)
    assert old.quality_flags == [] and old.record_hash == cur["alpaca:f9"].record_hash        # nothing rewritten
    r = ca.ingest(s, a, batch(first, second), now=T0 + timedelta(days=2))
    assert (r["inserted"], r["revised"], r["unchanged"]) == (0, 0, 2)                         # idempotent


def test_cotahist_markers_in_the_ledger_idempotent_and_warned(listing):
    s, a = listing                                                  # B3.6.6 phase 0 (BBAS3 2024-04-16 shape)
    onsets = [{"ex_date": date(2024, 4, 16), "code": "EB", "especi": "ON EB NM"},
              {"ex_date": date(2024, 8, 26), "code": "EDJ", "especi": "ON EDJ NM"}]
    b = ca.CorporateActionBatch(provider="b3_cotahist", provider_symbol="SYNT", origin="marker",
                                window=(date(2024, 1, 1), date(2024, 12, 31)),
                                records=ca.marker_records(onsets, "SYNT"))
    r1 = ca.ingest(s, a, b)
    r2 = ca.ingest(s, a, b)
    assert (r1["inserted"], r2["inserted"], r2["unchanged"]) == (3, 0, 3)
    led = ca.ledger_frame(s, a.id)
    assert set(led["origin"]) == {"marker"} and led["cash_amount"].isna().all() and led["ratio_new"].isna().all()
    days = pd.bdate_range("2024-04-01", "2024-09-30", tz="UTC")
    bars = _bars(days)
    bars.attrs["source"] = {"provider": "b3_cotahist"}
    (w,) = ca.run_warnings("SYNT", led, bars, currency="BRL", backfill=None, start=date(2024, 4, 1),
                           end=date(2024, 9, 30))
    assert w["code"] == "br_unadjusted_event_in_window" and "2024-04-16 EB" in w["message"]
    # the reconciliation never treats a marker as a value (nothing expected in the raw bars)
    assert ca.reconcile(bars, ca.reference_rows(led, "b3_cotahist"), provider="b3_cotahist")["compared"] == 0


# --- 2026-10-18: audit idempotency, COTAHIST alias

def _audits(s, a) -> list[DataIngestion]:
    return list(s.scalars(select(DataIngestion).where(DataIngestion.status == ca.AUDIT_STATUS,
                                                      DataIngestion.source_id.like(f"corporate_actions:listing={a.id}:%"))
                          .order_by(DataIngestion.id)))


def test_a_rerun_does_not_rewrite_the_audit_of_the_same_rejections(listing):
    # the B3.6.6 backfill re-ran and wrote the audit of its 3 rejections (events after delisted_at) again
    s, a = listing
    a.delisted_at = date(2024, 6, 28)
    onsets = [{"ex_date": date(2024, 4, 16), "code": "EB", "especi": "ON EB NM"},
              {"ex_date": date(2024, 8, 26), "code": "EDJ", "especi": "ON EDJ NM"}]   # after delisted_at: rejected
    b = ca.CorporateActionBatch(provider="b3_cotahist", provider_symbol="SYNT", origin="marker",
                                window=(date(2024, 1, 1), date(2024, 12, 31)), records=ca.marker_records(onsets, "SYNT"))
    r1 = ca.ingest(s, a, b)
    assert len(r1["rejected"]) == 2 and len(_audits(s, a)) == 1               # first time: audited
    r2 = ca.ingest(s, a, b)
    assert r2["inserted"] == 0 and len(r2["rejected"]) == 2 and len(_audits(s, a)) == 1   # re-seen: no new row
    more = ca.marker_records([*onsets, {"ex_date": date(2024, 9, 2), "code": "ED", "especi": "ON ED NM"}], "SYNT")
    ca.ingest(s, a, ca.CorporateActionBatch(provider="b3_cotahist", provider_symbol="SYNT", origin="marker",
                                            window=b.window, records=more))
    assert len(_audits(s, a)) == 2                                               # a NEW rejection is audited
    # a duplicate flag written for the first time is audited once, never again for the unchanged version
    pay = {"record_date": date(2024, 3, 1), "payment_date": date(2024, 3, 15), "payload": {"process_date": "2024-03-15"}}
    dup = batch(rec("alpaca:a", date(2024, 3, 1), **pay), rec("alpaca:b", date(2024, 3, 1), **pay))
    ca.ingest(s, a, dup)
    n = len(_audits(s, a))
    ca.ingest(s, a, dup)
    assert len(_audits(s, a)) == n == 3


class FakeYahooSA(DataProvider):
    """A split-adjusted primary (like Yahoo .SA) without the raw drop."""
    code, name = "fake_sa", "Fake .SA"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_asset_info(self, s):
        return AssetInfo(s, "Fake Co", "BRL", "BVMF", "America/Sao_Paulo", AssetClass.EQUITY, None)

    def fetch_bars(self, s, f, start, end):
        return _cut(ALIAS_ADJ, start, end)


class FakeCotahist(FakeYahooSA):
    """Raw COTAHIST-like bars of the same listing: the 2:1 split is a -50% drop on 2024-04-16."""
    code, name = "b3_cotahist", "Fake COTAHIST"

    def fetch_bars(self, s, f, start, end):
        return _cut(ALIAS_RAW, start, end)


ALIAS_DAYS = pd.bdate_range("2024-01-02", "2024-12-30", tz="UTC", name="ts")
_C = 50 + np.arange(len(ALIAS_DAYS)) * 0.05
_SPLIT = pd.Timestamp("2024-04-16", tz="UTC")


def _frame(close, split_on=None):
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "adj_close": np.nan,
                       "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=ALIAS_DAYS)[BAR_COLUMNS]
    if split_on is not None:
        df.loc[split_on, "split_ratio"] = 2.0
    return df


ALIAS_ADJ = _frame(np.where(ALIAS_DAYS < _SPLIT, _C / 2.0, _C / 2.0 * 1.0), _SPLIT)
ALIAS_RAW = _frame(np.where(ALIAS_DAYS < _SPLIT, _C, _C / 2.0))


def _cut(df, start, end):
    return df[(df.index >= pd.Timestamp(start, tz="UTC")) & (df.index <= pd.Timestamp(end, tz="UTC"))].copy()


def test_cotahist_alias_lets_a_run_choose_the_raw_bars_and_warn(db_session, monkeypatch):
    """Decision 2026-10-18 item 4 (BBAS3 2024 shape): the COTAHIST secondary of a listing priced by another primary gets
    the alias <SYM>.B3; a run of the alias reads the RAW bars and warns br_unadjusted_event_in_window on 2024-04-16; a
    run of the primary does not warn and its numbers do not change."""
    from lmf_quant.backtest.config import BacktestConfig
    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.database.models import AssetSource
    from lmf_quant.services.universes import alias_cotahist_secondaries

    s = db_session
    reg = ProviderRegistry([FakeYahooSA(), FakeCotahist()])
    prov = {c: ProviderRow(code=c, name=c) for c in ("fake_sa", "b3_cotahist")}
    s.add_all(prov.values())
    s.flush()
    a = ins.create_listing(s, ticker="BBAZ3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, listed_at=date(2010, 1, 4), provider_id=prov["fake_sa"].id,
                           provider_symbol="BBAZ3.SA")
    s.add(AssetSource(asset_id=a.id, provider_id=prov["fake_sa"].id, provider_symbol="BBAZ3.SA", role="primary",
                      price_basis="provider", alias=None, metadata_={}))
    s.add(AssetSource(asset_id=a.id, provider_id=prov["b3_cotahist"].id, provider_symbol="BBAZ3", role="secondary",
                      price_basis="raw_unadjusted", alias=None, metadata_={}))        # as register_b3_instruments did
    s.flush()
    ca.ingest(s, a, ca.CorporateActionBatch(
        provider="b3_cotahist", provider_symbol="BBAZ3", origin="marker", window=(date(2024, 1, 1), date(2024, 12, 31)),
        records=ca.marker_records([{"ex_date": date(2024, 4, 16), "code": "EB", "especi": "ON EB NM"}], "BBAZ3")))
    data = MarketDataService(s, reg, today=date(2025, 1, 2))
    base = dict(strategy="BUY_AND_HOLD", start_date=date(2024, 1, 2), end_date=date(2024, 12, 30),
                initial_capital=10_000, commission=0.0, slippage=0.0, risk_free=0.0, currency="BRL")
    before = BacktestRunner(s, data).run(BacktestConfig(assets=["BBAZ3"], **base), persist=False)
    out = alias_cotahist_secondaries(s)
    assert out["assigned"] == ["BBAZ3.B3"] and alias_cotahist_secondaries(s)["assigned"] == []   # idempotent
    # LOW-3: the alias has its own date in the identity lineage (added_at is when the SOURCE was added)
    from lmf_quant.data.identity import listing_identity

    (m,) = [m for m in listing_identity(s, a.id)["provider_mappings"] if m.get("alias") == "BBAZ3.B3"]
    assigned = s.scalar(select(AssetSource).where(AssetSource.alias == "BBAZ3.B3")).metadata_["alias_assigned"]
    assert m["alias_assigned_at"] == assigned["at"] == m["lineage"]["retrieved_at"]
    primary = BacktestRunner(s, data).run(BacktestConfig(assets=["BBAZ3"], **base), persist=False)
    pinned = BacktestRunner(s, data).run(BacktestConfig(assets=["BBAZ3.B3"], **base), persist=False)
    assert "br_unadjusted_event_in_window" not in {w["code"] for w in primary.warnings}
    pd.testing.assert_frame_equal(primary.engine.timeseries, before.engine.timeseries)        # numbers unchanged
    assert primary.backtest.dataset_hash == before.backtest.dataset_hash
    assert pinned.backtest.data_snapshot["assets"][0]["source"]["provider"] == "b3_cotahist"
    (w,) = [w for w in pinned.warnings if w["code"] == "br_unadjusted_event_in_window"]
    assert "2024-04-16 EB" in w["message"]
    assert pinned.engine.timeseries["equity"].iloc[-1] < primary.engine.timeseries["equity"].iloc[-1]   # the raw -50%


def test_onset_rule_v2_withdraws_v1_rows_by_a_new_auditable_version(listing):
    # MEDIUM-1: rows the v1 rule invented (every component of a code change) are withdrawn by a NEW version (status
    # cancelled, flag withdrawn_by_rule with the reason) when the v2 rule re-derives the window; append-only, idempotent
    s, a = listing
    v1 = [{"ex_date": date(2025, 12, 26), "code": "EB", "especi": "PN EB N1"},
          {"ex_date": date(2026, 1, 2), "code": "EJB", "especi": "PN EJB N1"}]          # v1: EJB -> jcp AND bonus
    win = (date(2025, 1, 1), date(2026, 12, 31))
    ca.ingest(s, a, ca.CorporateActionBatch(provider="b3_cotahist", provider_symbol="SYNT", origin="marker",
                                            window=win, records=ca.marker_records(v1, "SYNT")))
    v2 = [v1[0], {**v1[1], "components": ["J"]}]
    b = ca.CorporateActionBatch(provider="b3_cotahist", provider_symbol="SYNT", origin="marker", window=win,
                                records=ca.marker_records(v2, "SYNT"), rule_change=ca.ONSET_RULE_CHANGE)
    r = ca.ingest(s, a, b)
    assert r["withdrawn"] == 1 and r["inserted"] == 0 and r["disappeared"] == 0
    key = "marker:2026-01-02:EJB:bonus_or_split"
    versions = [x for x in rows(s, a) if x.event_key == key]
    assert len(versions) == 2 and versions[0].superseded_by == versions[1].id         # nothing deleted
    cur = versions[1]
    assert cur.superseded_at is None and cur.status == "cancelled"
    assert cur.quality_flags[-1]["code"] == "withdrawn_by_rule" and "rule v2" in cur.quality_flags[-1]["detail"]
    assert len(_audits(s, a)) == 2                                                    # the withdrawal is audited
    again = ca.ingest(s, a, b)
    assert again.get("withdrawn", 0) == 0 and again["inserted"] == 0 and len(_audits(s, a)) == 2   # idempotent
    led = ca.ledger_frame(s, a.id)
    bars = _bars(pd.bdate_range("2025-12-01", "2026-01-30", tz="UTC"))
    bars.attrs["source"] = {"provider": "b3_cotahist"}
    (w,) = ca.run_warnings("SYNT", led, bars, currency="BRL", backfill=None, start=date(2025, 12, 1),
                           end=date(2026, 1, 30))
    assert "bonus_or_split" in w["message"] and w["message"].count("bonus_or_split") == 1   # the withdrawn one is gone
