"""B3.2 - identity lineage through the REAL Research Experiment flow (services/experiments).

Central protocol (``test_identity_change_*``), one parametrized case per kind of live master-data change:

A. an experiment runs a backtest on a listing resolved by ticker -> snapshot S1 (format 5) with
   ``identity:<listing_id>`` and ``resolution:symbol:<ticker>@<start>..<end>`` (historical resolution over the
   backtest window, B3.2.1);
B. the LIVE master data changes: (b1) ticker change with TICKER history (same listing_id), (b2) a new
   identifier (FIGI / ISIN history), (b3) provider mapping (primary provider_symbol / a new asset_sources
   row), (b4) classification (Security.classification / Asset.instrument_type);
C. reproduction in SNAPSHOT mode uses the frozen identity: identical results, the identity served is S1's,
   no live master-data / bar read, S1's manifest bytes, files and DatasetSnapshot row unchanged;
D. reproduction in LIVE mode detects the new state: S2 != S1, another identity_hash, the diff names
   ``identity:<id>`` (and ``resolution:symbol:<ticker>@<period>`` for a ticker change) as changed, S1 still loads.

Also: no change -> same snapshot id and identity hash (dedup); lineage (as_of outside the hash);
corporate actions section only when events were read; immutability / tampering; a format-3 snapshot still
reproduces with identical results; a static universe criterion (asset_class) read without point in time.

Tickers, ISINs, FIGIs and prices are SYNTHETIC."""

from __future__ import annotations

import json
import shutil
from datetime import date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select

from lmf_quant.core.enums import Frequency, IdentifierType, InstrumentType
from lmf_quant.data import identity as identity_mod
from lmf_quant.data.identity import canonical_hash, identity_as_of
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.snapshots import (
    RecordingMarketData,
    SnapshotData,
    SnapshotError,
    SnapshotMarketData,
    build_manifest,
    snapshot_dir,
)
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import AssetSource, Backtest, DataProvider, DatasetSnapshot, Experiment
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as svc
from lmf_quant.services import instruments as ins
from tests.integration.test_experiments import _as_format_3

pytestmark = pytest.mark.integration
SRC = "test fixture (synthetic)"
PERIOD = "@2020-06-01..2023-12-28"   # the backtest window of spec(): the key suffix of its historical resolutions
DAYS = pd.bdate_range("2020-01-02", "2023-12-29", tz="UTC")


def _bars(seed: int, dividends: bool, adj_close: bool = False, split_at: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 30 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(DAYS))))
    div = np.zeros(len(DAYS))
    if dividends:
        div[[150, 600]] = c[[150, 600]] * 0.02
    split = np.ones(len(DAYS))
    if split_at is not None:
        split[split_at] = 2.0
    return pd.DataFrame({"open": c * 1.001, "high": c * 1.01, "low": c * 0.99, "close": c,
                         "adj_close": c * 0.9 if adj_close else np.nan, "volume": 1e5, "dividends": div,
                         "split_ratio": split}, index=DAYS)


@pytest.fixture
def world(db_session, tmp_path, monkeypatch):
    """RPRD3 (with embedded dividends) and PLAN3 (no events, provider adj_close filled), CSV provider, no
    downloads (LOCAL provider) and a constant risk-free (no series)."""
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    s = db_session
    prov = DataProvider(code="csv", name="CSV import")
    s.add(prov)
    s.flush()
    sec = ins.ensure_security(s, isin="BRRPRDACN001", name="Repro Co (synthetic)", source=SRC)
    a = ins.create_listing(s, ticker="RPRD3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, security=sec, listed_at=date(2019, 1, 2),
                           provider_id=prov.id, provider_symbol="RPRD3")
    psec = ins.ensure_security(s, isin="BRPLANACN001", name="Plain Co (synthetic)", source=SRC)
    plain = ins.create_listing(s, ticker="PLAN3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                               instrument_type_source=SRC, security=psec, listed_at=date(2019, 1, 2),
                               provider_id=prov.id, provider_symbol="PLAN3")
    repo.upsert_bars(s, a.id, "1d", prov.id, _bars(1, dividends=True))
    repo.upsert_bars(s, plain.id, "1d", prov.id, _bars(2, dividends=False, adj_close=True))
    s.flush()
    return SimpleNamespace(s=s, root=tmp_path, prov=prov, sec=sec, a=a, plain=plain)


def spec(*symbols: str, **cfg) -> ResearchSpec:
    return ResearchSpec.model_validate({"config": {
        "assets": list(symbols or ["RPRD3"]), "strategy": "SMA_CROSSOVER",
        "parameters": {"fast_period": 10, "slow_period": 60}, "start_date": "2020-06-01",
        "end_date": "2023-12-28", "initial_capital": 100000, "commission": 0.0005, "slippage": 0.0005,
        "currency": "BRL", "risk_free": 0.0, "fractional_shares": True, **cfg}, "study": {"type": "backtest"}})


def run(s, e) -> Experiment:
    svc.submit(s, e)
    svc.run(s, e.id, workers=1)
    s.refresh(e)
    assert e.status == "succeeded", e.error
    return e


def reproduce(s, orig, mode: str) -> Experiment:
    rep = s.get(Experiment, svc.reproduce(s, orig.id, mode).id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.status == "succeeded", rep.error
    return rep


def items(s, sid) -> dict[str, dict]:
    return {i["key"]: i for i in s.get(DatasetSnapshot, sid).manifest["items"]}


def frozen_state(w, sid) -> tuple[dict, dict]:
    """Every byte of the snapshot directory and the DatasetSnapshot row as stored."""
    d = snapshot_dir(w.root, sid)
    files = {p.name: p.read_bytes() for p in sorted(d.iterdir())}
    row = w.s.get(DatasetSnapshot, sid)
    w.s.refresh(row)
    db = json.loads(json.dumps({c: getattr(row, c) for c in ("id", "storage_path", "items", "bytes", "manifest",
                                                             "methodology", "created_at")}, default=str))
    return files, db


def strip_as_of(ident: dict) -> dict:
    return {k: v for k, v in ident.items() if k != "as_of"}


# --- B. the live master-data changes ----------------------------------------------------------------

def b1_ticker(w):
    ins.change_ticker(w.s, w.a, "RPRN3", date(2024, 1, 2), source=SRC)       # TICKER history, same listing_id


def b2_figi(w):
    ins.add_identifier(w.s, w.a, IdentifierType.FIGI, "BBGRPRD00001", source=SRC, valid_from=date(2019, 1, 2))


def b2_isin(w):
    ins.change_isin(w.s, w.sec, "BRRPRDACN002", date(2024, 1, 2), source=SRC)  # ISIN history on the security


def b3_primary_symbol(w):
    w.a.provider_symbol = "RPRD3.CSV"
    w.s.flush()


def b3_new_source(w):
    alt = DataProvider(code="altcsv", name="Second CSV (synthetic)")
    w.s.add(alt)
    w.s.flush()
    w.s.add(AssetSource(asset_id=w.a.id, provider_id=alt.id, provider_symbol="RPRD3.ALT", role="secondary",
                        price_basis="provider", metadata_={}))
    w.s.flush()


def b4_classification(w):
    w.sec.classification, w.sec.classification_source = "ETF", "registry reclassification (synthetic)"
    w.s.flush()


def b4_instrument_type(w):
    w.a.instrument_type, w.a.instrument_type_source = "ETF", "registry reclassification (synthetic)"
    w.s.flush()


CHANGES = {
    # case: (mutation, keys that MUST be reported as changed, True when they must be the ONLY changes)
    "b1_ticker": (b1_ticker, {"identity:{id}", "resolution:symbol:RPRD3" + PERIOD}, False),
    "b2_figi": (b2_figi, {"identity:{id}"}, True),
    "b2_isin": (b2_isin, {"identity:{id}"}, True),
    "b3_primary_symbol": (b3_primary_symbol, {"identity:{id}"}, False),
    "b3_new_source": (b3_new_source, {"identity:{id}"}, False),
    "b4_classification": (b4_classification, {"identity:{id}"}, True),
    "b4_instrument_type": (b4_instrument_type, {"identity:{id}"}, False),
}


def forbid_live_reads(monkeypatch):
    """Any read of the live master data or bars during a snapshot reproduction is an error."""
    def boom(name):
        def f(*a, **k):
            raise AssertionError(f"live read during a snapshot reproduction: {name}")
        return f
    for name in ("resolve_symbol_explained", "resolve_symbol", "resolve_identifier", "load_bars", "load_source_bars",
                 "asset_sources", "split_events"):
        monkeypatch.setattr(repo, name, boom(f"repositories.{name}"))
    monkeypatch.setattr(identity_mod, "listing_identity", boom("identity.listing_identity"))


@pytest.mark.parametrize("case", list(CHANGES))
def test_identity_change_snapshot_replays_frozen_identity_and_live_detects_it(world, case, monkeypatch):
    w = world
    s, lid = w.s, w.a.id
    mutate, must_change, only = CHANGES[case]
    must_change = {k.format(id=lid) for k in must_change}

    # A. run by ticker -> S1 (format 5) with identity:<id> and resolution:<ticker>@<period>
    orig = run(s, svc.create(s, spec(), "original"))
    s1 = orig.dataset_snapshot_id
    m1 = s.get(DatasetSnapshot, s1).manifest
    it1 = items(s, s1)
    assert m1["format"] == 6
    res_key = "resolution:symbol:RPRD3" + PERIOD
    assert f"identity:{lid}" in m1["identity"]["listings"] and res_key in m1["identity"]["resolutions"]
    assert it1[res_key]["value"]["listing_id"] == lid
    assert it1[res_key]["value"]["identifier_type"] == "ticker"
    assert it1[res_key]["value"]["status"] == "TEMPORAL_MATCH" and it1[res_key]["value"]["mode"] == "historical"
    s1_identity = {**it1[f"identity:{lid}"]["value"], "as_of": it1[f"identity:{lid}"]["as_of"]}
    before = frozen_state(w, s1)

    # B. the live master data changes in a controlled way
    mutate(w)
    live_identity = identity_mod.listing_identity(s, lid)
    assert canonical_hash(live_identity) != canonical_hash(strip_as_of(s1_identity)), "mutation not visible live"
    assert live_identity["listing_id"] == lid                      # the listing id never changes

    # C. snapshot mode: frozen identity, identical results, nothing read live, S1 untouched
    with monkeypatch.context() as mp:
        forbid_live_reads(mp)
        rep = reproduce(s, orig, "snapshot")
        with pytest.raises(AssertionError, match="live read"):        # the guard is effective
            RecordingMarketData(s, ProviderRegistry([])).resolve_asset("RPRD3")
    v = rep.reproduction
    assert v["exact"] and v["dataset_identical"] and v["results_identical"], v["summary"]
    assert rep.results == orig.results and rep.dataset_snapshot_id == s1
    served = SnapshotMarketData(SnapshotData(w.root, s1)).listing_identity(SimpleNamespace(id=lid))
    assert served == s1_identity
    assert served["listing"]["symbol"] == "RPRD3"                  # the ticker of S1, whatever the live one
    assert frozen_state(w, s1) == before

    # D. live mode: the new state is detected and reported, S1 is still valid
    live = reproduce(s, orig, "live")
    s2 = live.dataset_snapshot_id
    assert s2 != s1
    m2 = s.get(DatasetSnapshot, s2).manifest
    assert m2["identity"]["identity_hash"] != m1["identity"]["identity_hash"]
    lv = live.reproduction
    changes = {c["key"]: c["change"] for c in lv["dataset_changes"]}
    assert all(changes.get(k) == "changed" for k in must_change), changes
    if only:
        assert set(changes) == must_change, changes
    assert not lv["exact"] and not lv["dataset_identical"] and not lv["dataset_equivalent"]
    assert "NOT a reproduction" in lv["summary"]
    assert strip_as_of(items(s, s2)[f"identity:{lid}"]["value"]) == live_identity
    SnapshotData(w.root, s1).verify()
    assert frozen_state(w, s1) == before


def test_no_live_change_gives_the_same_snapshot_and_identity_hash(world):
    w = world
    s = w.s
    a = run(s, svc.create(s, spec(), "first"))
    before = frozen_state(w, a.dataset_snapshot_id)
    b = run(s, svc.create(s, spec(), "second"))
    assert a.dataset_snapshot_id == b.dataset_snapshot_id
    assert s.scalar(select(func.count()).select_from(DatasetSnapshot)) == 1
    snap = SnapshotData(w.root, a.dataset_snapshot_id)
    assert snap.identity["identity_hash"] == s.get(DatasetSnapshot, b.dataset_snapshot_id).manifest[
        "identity"]["identity_hash"]
    assert frozen_state(w, a.dataset_snapshot_id) == before      # the second run did not rewrite S1
    # a live reproduction with nothing changed is an exact reproduction
    v = reproduce(s, a, "live").reproduction
    assert v["exact"] and v["dataset_identical"], v["summary"]


# --- 4. lineage --------------------------------------------------------------------------------------

def test_lineage_of_the_identity_and_read_date_outside_the_hash(world):
    w = world
    s, lid = w.s, w.a.id
    orig = run(s, svc.create(s, spec(), "lineage"))
    item = items(s, orig.dataset_snapshot_id)[f"identity:{lid}"]
    v = item["value"]
    lst = v["listing"]["lineage"]
    assert (lst["source"], lst["provider"], lst["provider_symbol"]) == (f"assets#{lid}", "csv", "RPRD3")
    assert v["security"]["lineage"]["source"] == SRC and v["security"]["lineage"]["provider"] is None
    assert [m["lineage"]["provider"] for m in v["provider_mappings"]] == ["csv"]
    for rec in [v["listing"], v["security"], *v["identifiers"], *v["provider_mappings"]]:
        lin = rec["lineage"]
        assert lin["source_version"] is None                       # never invented
        assert lin["record_hash"] == canonical_hash({k: x for k, x in rec.items() if k != "lineage"})
        datetime.fromisoformat(lin["retrieved_at"])                 # when the row was stored (a timestamp)

    # the read date (as_of) is outside the hashed content: reading the same master data another day
    # gives the same snapshot id and identity hash
    def record(today):
        rec = RecordingMarketData(s, ProviderRegistry([]), today=today)
        asset, _ = rec.resolve_asset("RPRD3")
        rec.get_bars(asset, Frequency.D1, date(2020, 1, 2), date(2023, 12, 29))
        return build_manifest(rec.recording)
    id1, m1 = record(date(2024, 6, 3))
    id2, m2 = record(date(2030, 1, 2))
    assert id1 == id2 and m1["identity"]["identity_hash"] == m2["identity"]["identity_hash"]
    assert (m1["identity"]["as_of"], m2["identity"]["as_of"]) == ("2024-06-03", "2030-01-02")
    i1 = {i["key"]: i for i in m1["items"]}[f"identity:{lid}"]
    i2 = {i["key"]: i for i in m2["items"]}[f"identity:{lid}"]
    assert (i1["as_of"], i2["as_of"]) == ("2024-06-03", "2030-01-02") and i1["hash"] == i2["hash"]
    # retrieved_at (row stored) is not the read date
    assert all(not r["lineage"]["retrieved_at"].startswith("2030-01-02") for r in i2["value"]["identifiers"]
               + [i2["value"]["listing"]])


# --- 5. corporate actions -----------------------------------------------------------------------------

def test_corporate_actions_section_only_when_events_were_read(world):
    w = world
    s = w.s
    with_events = run(s, svc.create(s, spec("RPRD3"), "dividends"))
    m = s.get(DatasetSnapshot, with_events.dataset_snapshot_id).manifest
    ca = m["corporate_actions"]
    assert ca["dataset"] is None
    assert ca["items"] == [{"key": f"bars:{w.a.id}:1d", "kind": "bars", "dividend_events": 2, "split_events": 0,
                            "origin": "embedded in the provider's bars (dividends / split_ratio columns)"}]

    # PLAN3: no dividend, no split, but the provider's adj_close is filled -> no section at all
    no_events = run(s, svc.create(s, spec("PLAN3"), "no events"))
    m2 = s.get(DatasetSnapshot, no_events.dataset_snapshot_id).manifest
    assert "corporate_actions" not in m2
    bars = items(s, no_events.dataset_snapshot_id)[f"bars:{w.plain.id}:1d"]
    assert bars["corporate_actions"]["dataset"] is None
    assert bars["corporate_actions"]["columns"] == ["dividends", "split_ratio"]
    # an adjusted price is never presented as a corporate-actions dataset
    for man in (m, m2):
        assert "adj_close" not in json.dumps(man.get("corporate_actions") or {})
        for i in man["items"]:
            assert "adj_close" not in json.dumps(i.get("corporate_actions") or {})


def test_corporate_actions_split_embedded_in_bars_is_counted(world):
    w = world
    s = w.s
    sp = ins.create_listing(s, ticker="SPLT3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                            instrument_type_source=SRC, listed_at=date(2019, 1, 2), provider_id=w.prov.id,
                            provider_symbol="SPLT3")
    repo.upsert_bars(s, sp.id, "1d", w.prov.id, _bars(3, dividends=False, split_at=400))
    s.flush()
    rec = RecordingMarketData(s, ProviderRegistry([]), today=date(2024, 6, 3))
    asset, _ = rec.resolve_asset("SPLT3")
    rec.get_bars(asset, Frequency.D1, date(2020, 1, 2), date(2023, 12, 29))
    _, m = build_manifest(rec.recording)
    assert m["corporate_actions"]["dataset"] is None
    assert [(i["key"], i["dividend_events"], i["split_events"]) for i in m["corporate_actions"]["items"]] == \
        [(f"bars:{sp.id}:1d", 0, 1)]


# --- 6. immutability / tampering ------------------------------------------------------------------------

def _tampered(w, sid, edit, name):
    root = w.root / f"tampered-{name}"
    shutil.copytree(snapshot_dir(w.root, sid), snapshot_dir(root, sid))
    mf = snapshot_dir(root, sid) / "manifest.json"
    m = json.loads(mf.read_text(encoding="utf-8"))
    edit(m)
    mf.write_text(json.dumps(m), encoding="utf-8")
    return root


def test_tampered_identity_item_is_refused_on_load(world):
    w = world
    s, lid = w.s, w.a.id
    orig = run(s, svc.create(s, spec(), "orig"))
    sid = orig.dataset_snapshot_id

    def item(m, key):
        return next(i for i in m["items"] if i["key"] == key)

    def value_only(m):          # the identity value edited, its hash left as it was
        item(m, f"identity:{lid}")["value"]["listing"]["symbol"] = "EVIL3"

    def value_and_hash(m):      # the value AND its item hash edited consistently
        import hashlib

        from lmf_quant.data.snapshots import _canonical
        it = item(m, f"identity:{lid}")
        it["value"]["listing"]["symbol"] = "EVIL3"
        it["hash"] = hashlib.sha256(_canonical(it["value"])).hexdigest()

    def resolution(m):
        item(m, "resolution:symbol:RPRD3" + PERIOD)["value"]["listing_id"] = lid + 1000

    for edit, msg in ((value_only, "identity section does not match"),
                      (value_and_hash, "do not hash to the snapshot id"),
                      (resolution, "identity section does not match")):
        with pytest.raises(SnapshotError, match=msg):
            SnapshotData(_tampered(w, sid, edit, edit.__name__), sid)

    # a snapshot reproduction of a tampered S1 fails; it is never reported as a reproduction
    bad = snapshot_dir(_tampered(w, sid, value_only, "in-place"), sid)
    shutil.rmtree(snapshot_dir(w.root, sid))
    shutil.copytree(bad, snapshot_dir(w.root, sid))
    rep = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
    with pytest.raises(SnapshotError):
        svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.status == "failed" and rep.reproduction is None


def test_unhashed_manifest_fields_are_not_verified_on_load(world):
    """B3.2 decision (finding 6; name kept): the derived ``corporate_actions`` / ``methodology`` summaries are
    recomputed from the hashed items (methodology on load, corporate actions - which need the bars - on
    verify()): an edit is refused. The read date ``as_of`` of an identity item stays outside the hash by
    design: informational, NOT verified - editing it is still accepted."""
    w = world
    s, lid = w.s, w.a.id
    sid = run(s, svc.create(s, spec(), "orig")).dataset_snapshot_id

    def as_of(m):
        next(i for i in m["items"] if i["key"] == f"identity:{lid}")["as_of"] = "1999-01-01"

    def corporate_actions(m):
        m["corporate_actions"]["items"][0]["dividend_events"] = 99

    snap = SnapshotData(_tampered(w, sid, as_of, "as_of"), sid)
    snap.verify()
    assert SnapshotMarketData(snap).listing_identity(SimpleNamespace(id=lid))["as_of"] == "1999-01-01"
    snap = SnapshotData(_tampered(w, sid, corporate_actions, "ca"), sid)
    with pytest.raises(SnapshotError, match="corporate_actions section"):
        snap.verify()

    def methodology(m):
        m["methodology"]["session_date"] = "edited"

    with pytest.raises(SnapshotError, match="methodology section"):
        SnapshotData(_tampered(w, sid, methodology, "methodology"), sid)


# --- 7. backward compatibility ------------------------------------------------------------------------

def test_format_3_snapshot_reproduces_with_identical_results(world):
    w = world
    s = w.s
    orig = run(s, svc.create(s, spec(), "pre-B3.2"))
    results_f4 = orig.results
    old_sid = _as_format_3(s, orig, w.root)
    snap = SnapshotData(w.root, old_sid)
    assert snap.format == 3 and snap.identity is None
    assert not any(k.startswith(("identity:", "resolution:")) for k in snap.items)
    b1_ticker(w)                                    # live master data changes too: irrelevant to the replay
    rep = reproduce(s, orig, "snapshot")
    v = rep.reproduction
    assert v["exact"] and v["dataset_identical"] and v["results_identical"], v["summary"]
    assert rep.dataset_snapshot_id == old_sid and rep.results == orig.results == results_f4
    assert s.get(DatasetSnapshot, old_sid).manifest["format"] == 3


# --- 2. temporality: static master data in a universe ----------------------------------------------------

def test_asset_class_without_history_is_unknown_and_a_patch_changes_no_decision(world):
    """B4.0.2 (user decision, rules_v10; up to rules_v9 a PATCH was a correction for the listing's whole life, B3.2.1 D4: test_b402_asset_class.py).
    A listing WITHOUT ``asset_class`` rows in the ledger has no class: a PATCH of asset_class changes no selection, in a live re-run or
    in a snapshot reproduction. The live reproduction still reports the change of the register as a change of the dataset (the asset
    reference is hashed). ``exchange`` / ``currency`` / ``country`` are structural to the listing.
    (``Security.classification`` is not read by any backtest / universe path.)"""
    w = world
    s = w.s
    sp = spec("RPRD3", "PLAN3", strategy="BUY_AND_HOLD", parameters={},
              portfolio={"method": "equal_weight", "rebalance": "M"},
              universe={"type": "dynamic", "rebalance": "M",
                        "filters": [{"criterion": "asset_class", "op": "in", "value": ["etf"]}]})

    def members(exp):
        bt = s.get(Backtest, exp.backtest_id)
        return {x["date"][:7]: x["members"] for x in bt.data_snapshot["universe"]["selections"]}

    orig = run(s, svc.create(s, sp, "etf only"))
    assert members(orig)["2020-07"] == [] and members(orig)["2023-06"] == []
    record = s.get(Backtest, orig.backtest_id).data_snapshot["universe"]["classification"]["asset_class"]
    assert record["listings_without_history"] == ["PLAN3", "RPRD3"] and record["listings_with_history"] == []
    w.plain.asset_class = "etf"                   # corrected "today"; no history: nothing proves it was known in the past
    s.flush()
    live = reproduce(s, orig, "live")
    assert members(live)["2020-07"] == []
    assert "asset:PLAN3" + PERIOD in {c["key"] for c in live.reproduction["dataset_changes"]}
    snap = reproduce(s, orig, "snapshot")
    assert snap.reproduction["exact"] and members(snap)["2020-07"] == []
    # the PIT reading of the identity says nothing about asset_class: there is no history to read
    assert "asset_class" not in identity_as_of(identity_mod.listing_identity(s, w.plain.id), date(2020, 7, 1))
