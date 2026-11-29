"""B3.6.6 phase 1 - the reconciliation table in the database, the run warnings and dataset snapshot format 9.

* ``reconcile`` stores one current row per event identity, append-only: a second run writes nothing; a changed held
  archive (the marker disappears) is a NEW version that closes the old one;
* runs: a run of the raw COTAHIST alias CITES the values in ``br_unadjusted_event_in_window``; a run of the Yahoo .SA
  primary warns ``br_event_unconfirmed`` / ``br_marker_without_yahoo_event``; the numbers (timeseries, dataset_hash)
  are identical with and without reconciliation rows;
* snapshots: a recording that read reconciliation rows is format 9 and its replay serves the RECORDED rows after a
  later revision; a live reproduction of a format-7 original is "dataset equivalent"; the manifest section is verified.

Every ticker, ISIN, amount and date is SYNTHETIC."""

from __future__ import annotations

import json
import zipfile
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select, text

from lmf_quant.core.enums import AssetClass, Frequency, InstrumentType
from lmf_quant.data import br_event_reconciliation as br
from lmf_quant.data import corporate_actions as ca
from lmf_quant.data.providers.b3_cotahist import B3CotahistProvider
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.data.snapshots import RECONCILIATION_FORMAT, SnapshotData, SnapshotError
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import AssetSource, Backtest, CorporateActionReconciliation, DatasetSnapshot, Experiment
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as svc
from lmf_quant.services import instruments as ins
from tests.unit.test_b3_cotahist import record

pytestmark = pytest.mark.integration
SRC = "test fixture (synthetic)"
T0 = datetime(2026, 10, 22, tzinfo=UTC)
ISIN = "BRSYNTACNOR3"
DAYS = pd.bdate_range("2024-01-02", "2024-12-30", tz="UTC", name="ts")
SPLIT, JCP, DIV, LONE = (pd.Timestamp(d, tz="UTC") for d in ("2024-04-16", "2024-03-08", "2024-06-14", "2024-09-02"))
C = 50 + np.arange(len(DAYS)) * 0.05
RAW = np.where(DAYS < SPLIT, C, C / 2.0)


def _bars(close, dividends=None, split_on=None) -> pd.DataFrame:
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "adj_close": np.nan,
                       "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=DAYS)[BAR_COLUMNS]
    for d, v in (dividends or {}).items():
        df.loc[d, "dividends"] = v
    if split_on is not None:
        df.loc[split_on, "split_ratio"] = 2.0
    return df


ADJ = _bars(np.where(DAYS < SPLIT, C / 2.0, C / 2.0), {JCP: 0.1, DIV: 0.15}, SPLIT)   # Yahoo .SA-like
RAWB = _bars(RAW)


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
        return _cut(ADJ, start, end)


class FakeCotahistBars(FakeYahoo):
    code, name = "b3_cotahist", "Fake COTAHIST bars"

    def fetch_bars(self, s, f, start, end):
        return _cut(RAWB, start, end)


def _especi(day: pd.Timestamp, with_jcp_marker: bool = True) -> str:
    i = DAYS.get_loc(day)
    for onset, code in ((JCP, "EJ"), (SPLIT, "EB"), (LONE, "ED")):
        if code == "EJ" and not with_jcp_marker:
            continue
        k = DAYS.get_loc(onset)
        if k <= i < k + 8:
            return f"ON {code} NM"
    return "ON NM"


def _archive(folder, with_jcp_marker: bool = True):
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["00COTAHIST.2024BOVESPA 20240110".ljust(245)]
    for d, c in zip(DAYS, RAW, strict=True):
        cents = int(round(c * 100))
        lines.append(record(d.strftime("%Y%m%d"), "SYNT3", especi=_especi(d, with_jcp_marker), o=cents, h=cents,
                            lo=cents, avg=cents, c=cents, isin=ISIN))
    lines.append("99COTAHIST.2024BOVESPA 20240110".ljust(245))
    with zipfile.ZipFile(folder / "COTAHIST_A2024.ZIP", "w") as z:
        z.writestr("COTAHIST_A2024.TXT", "\r\n".join(lines) + "\r\n")
    p = B3CotahistProvider(cache_dir=folder)
    p.cache_dir = folder
    return p


@pytest.fixture
def brw(db_session, tmp_path):
    s = db_session
    prov = {c: ProviderRow(code=c, name=c) for c in ("yahoo", "b3_cotahist")}
    s.add_all(prov.values())
    s.flush()
    a = ins.create_listing(s, ticker="SYNT3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, listed_at=date(2010, 1, 4), provider_id=prov["yahoo"].id,
                           provider_symbol="SYNT3.SA")
    s.add(AssetSource(asset_id=a.id, provider_id=prov["yahoo"].id, provider_symbol="SYNT3.SA", role="primary",
                      price_basis="provider", alias=None, metadata_={}))
    s.add(AssetSource(asset_id=a.id, provider_id=prov["b3_cotahist"].id, provider_symbol="SYNT3", role="secondary",
                      price_basis="raw_unadjusted", alias="SYNT3.B3", metadata_={}))
    s.flush()
    ca.ingest(s, a, ca.CorporateActionBatch(provider="yahoo", provider_symbol="SYNT3.SA", origin="embedded_bars",
                                            window=(date(2024, 1, 1), date(2024, 12, 31)),
                                            records=ca.embedded_records(ADJ, "yahoo", currency="BRL")), now=T0)
    ca.ingest(s, a, ca.CorporateActionBatch(
        provider="b3_cotahist", provider_symbol="SYNT3", origin="marker", window=(date(2024, 1, 1), date(2024, 12, 31)),
        records=ca.marker_records([{"ex_date": JCP.date(), "code": "EJ", "especi": "ON EJ NM"},
                                   {"ex_date": SPLIT.date(), "code": "EB", "especi": "ON EB NM"},
                                   {"ex_date": LONE.date(), "code": "ED", "especi": "ON ED NM"}], "SYNT3")), now=T0)
    repo.upsert_bars(s, a.id, "1d", prov["yahoo"].id, ADJ)          # the Yahoo bars' coverage (provider window)
    s.flush()
    return SimpleNamespace(s=s, a=a, prov=prov, tmp=tmp_path, cot=_archive(tmp_path / "held"))


def current(s, a) -> dict[str, CorporateActionReconciliation]:
    return {r.event_key: r for r in s.scalars(select(CorporateActionReconciliation).where(
        CorporateActionReconciliation.asset_id == a.id, CorporateActionReconciliation.superseded_at.is_(None)))}


def test_reconcile_classes_values_and_append_only_versions(brw):
    s, a = brw.s, brw.a
    rep = br.reconcile(s, brw.cot, now=T0)
    assert rep["ingest"]["inserted"] == 4 and rep["errors"] == {}
    cur = current(s, a)
    j, d, sp = (cur[f"embedded:cash_dividend:{JCP.date()}"], cur[f"embedded:cash_dividend:{DIV.date()}"],
                cur[f"embedded:split:{SPLIT.date()}"])
    assert (j.reconciliation_class, j.evidence, j.event_kind) == ("confirmed", "onset", "jcp")
    assert j.provider_amount == pytest.approx(0.1) and j.derived_cash_amount == pytest.approx(0.2)   # x2 undone
    assert j.field_status["derived_cash_amount"] == "derived" and "x 2 (2024-04-16 split" in j.detail["formula"]
    assert (d.reconciliation_class, d.evidence) == ("unconfirmed", "bar_without_marker")
    assert d.derived_cash_amount == pytest.approx(0.15)
    assert (sp.reconciliation_class, sp.event_kind, sp.derived_ratio) == ("confirmed", "bonus_or_split", 2.0)
    assert sp.detail["price_check"]["verdict"] == "verified"
    (lone,) = [r for r in cur.values() if r.reconciliation_class == "marker_without_yahoo"]
    assert lone.ex_date == LONE.date() and lone.marker_code == "ED" and lone.corporate_action_id is not None
    assert j.rule_version == br.RULE_VERSION == "br_reconcile_v4" and j.detail["cotahist"]["held_years"] == [2024]
    assert len(j.detail["cotahist"]["archive_sha256"]) == 64                  # L6: the archive the row came from
    # L6: a reconciliation over FEWER held years is refused, nothing written
    empty = brw.tmp / "empty"
    empty.mkdir()
    lost = B3CotahistProvider(cache_dir=empty)
    lost.cache_dir = empty
    n = s.execute(text("SELECT count(*) FROM corporate_action_reconciliation")).scalar()
    with pytest.raises(br.CoverageRegression, match="2024"):
        br.reconcile(s, lost, now=T0 + timedelta(hours=1))
    assert s.execute(text("SELECT count(*) FROM corporate_action_reconciliation")).scalar() == n
    # idempotent
    again = br.reconcile(s, brw.cot, now=T0 + timedelta(days=1))
    assert (again["ingest"]["inserted"], again["ingest"]["revised"], again["ingest"]["unchanged"]) == (0, 0, 4)
    # the held archive changes (no EJ marker any more): a NEW version closes the old one, nothing is deleted
    other = _archive(brw.tmp / "held2", with_jcp_marker=False)
    r3 = br.reconcile(s, other, now=T0 + timedelta(days=2))
    # every row is revised (another archive: its SHA-256 is in detail.cotahist), + the EJ ledger marker now unexplained
    assert (r3["ingest"]["revised"], r3["ingest"]["inserted"]) == (4, 1)
    s.expire_all()                                   # bulk UPDATEs: reload the rows from the database
    allj = list(s.scalars(select(CorporateActionReconciliation).where(
        CorporateActionReconciliation.event_key == f"embedded:cash_dividend:{JCP.date()}")
        .order_by(CorporateActionReconciliation.id)))
    assert [x.reconciliation_class for x in allj] == ["confirmed", "unconfirmed"]
    assert allj[0].superseded_by == allj[1].id and allj[1].superseded_at is None
    frame = br.reconciliation_frame(s, a.id)
    assert list(frame.columns) == br.RECONCILIATION_COLUMNS and len(frame) == 9
    rep = br.report(s)
    assert rep["by_class"]["unconfirmed"] == 2 and rep["covered_events"] == 3


def test_run_warnings_cite_values_and_the_numbers_never_change(brw):
    from lmf_quant.backtest.config import BacktestConfig
    from lmf_quant.backtest.runner import BacktestRunner

    s = brw.s
    data = MarketDataService(s, ProviderRegistry([FakeYahoo(), FakeCotahistBars()]), today=date(2025, 1, 2))
    base = dict(strategy="BUY_AND_HOLD", start_date=date(2024, 1, 2), end_date=date(2024, 12, 30),
                initial_capital=10_000, commission=0.0, slippage=0.0, risk_free=0.0, currency="BRL")
    # phase 1 = warnings only: pinned to rules_v7 (rules_v8 APPLIES the values: tests/integration/test_rules_v8_runs.py)
    raw0 =BacktestRunner(s, data, execution_rules="rules_v7").run(BacktestConfig(assets=["SYNT3.B3"], **base), persist=False)
    yah0 = BacktestRunner(s, data, execution_rules="rules_v7").run(BacktestConfig(assets=["SYNT3"], **base), persist=False)
    br.reconcile(s, brw.cot, now=T0)
    raw1 = BacktestRunner(s, data, execution_rules="rules_v7").run(BacktestConfig(assets=["SYNT3.B3"], **base), persist=False)
    yah1 = BacktestRunner(s, data, execution_rules="rules_v7").run(BacktestConfig(assets=["SYNT3"], **base), persist=False)
    for x, y in ((raw0, raw1), (yah0, yah1)):                        # warnings only: identical numbers
        pd.testing.assert_frame_equal(x.engine.timeseries, y.engine.timeseries)
        assert x.backtest.dataset_hash == y.backtest.dataset_hash
    (w0,) = [w for w in raw0.warnings if w["code"] == "br_unadjusted_event_in_window"]
    (w1,) = [w for w in raw1.warnings if w["code"] == "br_unadjusted_event_in_window"]
    assert w1["message"].startswith(w0["message"]) and w1["message"] != w0["message"]
    assert f"{JCP.date()} 0.2 BRL jcp (confirmed)" in w1["message"] and "x2 bonus_or_split" in w1["message"]
    assert f"{LONE.date()} ED (dividend)" in w1["message"]
    codes0, codes1 = {w["code"] for w in yah0.warnings}, {w["code"] for w in yah1.warnings}
    assert not codes0 & {"br_event_unconfirmed", "br_marker_without_yahoo_event"}
    assert {"br_event_unconfirmed", "br_marker_without_yahoo_event"} <= codes1
    assert codes1 - codes0 == {"br_event_unconfirmed", "br_marker_without_yahoo_event"}
    (u,) = [w for w in yah1.warnings if w["code"] == "br_event_unconfirmed"]
    assert f"{DIV.date()} 0.15 BRL cash_unknown (unconfirmed bar_without_marker)" in u["message"]


# --- snapshots (format 9)

RUN_DAYS = pd.bdate_range("2020-01-02", "2023-12-29", tz="UTC")


@pytest.fixture
def world(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    s = db_session
    prov = ProviderRow(code="csv", name="CSV import")
    s.add(prov)
    s.flush()
    a = ins.create_listing(s, ticker="RECO3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, listed_at=date(2019, 1, 2), provider_id=prov.id,
                           provider_symbol="RECO3")
    rng = np.random.default_rng(11)
    c = 30 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(RUN_DAYS))))
    repo.upsert_bars(s, a.id, "1d", prov.id, pd.DataFrame(
        {"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": np.nan, "volume": 1e5,
         "dividends": 0.0, "split_ratio": 1.0}, index=RUN_DAYS))
    ca.ingest(s, a, ca.CorporateActionBatch(
        provider="csv", provider_symbol="RECO3", origin="marker", window=(None, None),
        records=ca.marker_records([{"ex_date": date(2022, 3, 1), "code": "EJ", "especi": "ON EJ NM"}], "RECO3",
                                  provider="csv")), now=T0)
    s.flush()
    return SimpleNamespace(s=s, a=a, root=tmp_path, prov=prov)


def _spec() -> ResearchSpec:
    return ResearchSpec.model_validate({"config": {
        "assets": ["RECO3"], "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 60},
        "start_date": "2020-06-01", "end_date": "2023-12-28", "initial_capital": 100000, "commission": 0.0005,
        "slippage": 0.0005, "currency": "BRL", "risk_free": 0.0, "fractional_shares": True},
        "study": {"type": "backtest"}})


def _run(s, e) -> Experiment:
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


def _recon(a, prov_id, cls="confirmed") -> br.ReconciliationRecord:
    return br.ReconciliationRecord(asset_id=a.id, provider_id=prov_id, event_key="embedded:cash_dividend:2022-03-01",
                                   corporate_action_id=None, ex_date=date(2022, 3, 1), action_type="cash_dividend",
                                   reconciliation_class=cls, evidence="onset", event_kind="jcp", provider_amount=0.3,
                                   derived_cash_amount=0.3, field_status={"derived_cash_amount": "derived"})


def test_reconciliation_snapshots_replays_and_reproductions(world):
    w, s = world, world.s
    e1 = _run(s, svc.create(s, _spec(), "before the reconciliation"))
    m1 = s.get(DatasetSnapshot, e1.dataset_snapshot_id).manifest
    assert m1["format"] == 7 and not any(i["key"].startswith(br_prefix()) for i in m1["items"])
    br.ingest(s, [_recon(w.a, w.prov.id)], now=T0)
    s.commit()
    e2 = _rep(s, e1, "live")                     # reads the reconciliation rows: format 9, results identical
    m2 = s.get(DatasetSnapshot, e2.dataset_snapshot_id).manifest
    assert m2["format"] == RECONCILIATION_FORMAT == 9
    assert f"{br_prefix()}{w.a.id}" in {i["key"] for i in m2["items"]}
    v = e2.reproduction
    assert v["dataset_equivalent"] and v["results_identical"] and "reconciliation" in v["dataset_note"]
    sec = m2["corporate_actions"]
    assert sec["reconciliation"][0]["by_class"] == {"confirmed": 1}
    assert s.get(Backtest, e1.backtest_id).dataset_hash == s.get(Backtest, e2.backtest_id).dataset_hash
    # a later revision of the row: the replay serves the RECORDED version
    br.ingest(s, [_recon(w.a, w.prov.id, "unconfirmed")], now=T0 + timedelta(days=1))
    s.commit()
    r2 = _rep(s, e2, "snapshot")
    assert r2.reproduction["exact"]
    assert s.get(Backtest, r2.backtest_id).warnings == s.get(Backtest, e2.backtest_id).warnings
    from lmf_quant.data.snapshots import SnapshotMarketData

    snap = SnapshotData(w.root, e2.dataset_snapshot_id)
    served = SnapshotMarketData(snap).event_reconciliation(w.a)
    assert list(served["reconciliation_class"]) == ["confirmed"]
    # replay of the format-7 original: not read (None), exactly as the original
    assert SnapshotMarketData(SnapshotData(w.root, e1.dataset_snapshot_id)).event_reconciliation(w.a) is None
    r1 = _rep(s, e1, "snapshot")
    assert r1.reproduction["exact"]
    # the manifest section is verified on load
    snap.verify()
    path = snap.path / "manifest.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    m["corporate_actions"]["reconciliation"][0]["by_class"] = {"unconfirmed": 1}
    path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(SnapshotError, match="corporate_actions"):
        SnapshotData(w.root, e2.dataset_snapshot_id).verify()


def br_prefix() -> str:
    from lmf_quant.data.snapshots import RECONCILIATION_PREFIX

    return RECONCILIATION_PREFIX


def test_migration_creates_the_table_with_the_model_columns(db_session):
    from sqlalchemy import inspect

    from lmf_quant.database.models import Base

    insp = inspect(db_session.connection())
    cols = {c["name"] for c in insp.get_columns("corporate_action_reconciliation")}
    assert cols == {c.name for c in Base.metadata.tables["corporate_action_reconciliation"].columns}
    assert db_session.execute(text("SELECT count(*) FROM corporate_action_reconciliation")).scalar() >= 0
