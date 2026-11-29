"""B3.2.1 - point-in-time instrument resolution and universe.

A. re-used ticker (A 2010-2018, B 2022-): resolve_symbol with as_of AND a real backtest through the runner -
   2015 -> A, 2019 -> DATA NOT AVAILABLE, 2025 -> B;
B. XYZ:BVMF vs XYZ:XNAS (TICKER:MIC deterministic, plain ticker ambiguous, also over a period);
C. temporal identifier (X 2012-2020, then Y): X is not valid in 2024, Y is not valid in 2015;
D. a delisted listing is selectable while it was listed;
E. a future listing never enters (resolution and universe);
F. universe asset_class with and without point-in-time history;
G. a historical snapshot reproduces identically after the current master data changes;
H. MANDATORY: historical backtest, the database gains a NEWER listing with the same ticker - the historical
   resolution stays on the old listing (live and snapshot);
I. format-4 snapshot: served exactly as recorded; a live re-run is "dataset equivalent" when only the keys were
   re-keyed by period to the same listing.

Tickers, ISINs and prices are SYNTHETIC."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import InstrumentType
from lmf_quant.core.errors import AmbiguousSymbolError, DataUnavailableError, ValidationError
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.data.snapshots import (
    RecordingMarketData,
    SnapshotData,
    SnapshotMarketData,
    _canonical,
    _identity_summary,
    snapshot_dir,
    write_snapshot,
)
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Backtest, DataProvider, DatasetSnapshot, Experiment
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as svc
from lmf_quant.services import instruments as ins
from lmf_quant.services.universes import import_attributes

pytestmark = pytest.mark.integration
SRC = "test fixture (synthetic)"
TODAY = date(2026, 9, 1)


def _bars(start: str, end: str, seed: int) -> pd.DataFrame:
    days = pd.bdate_range(start, end, tz="UTC")
    rng = np.random.default_rng(seed)
    c = 20 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(days))))
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": np.nan,
                         "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=days)


@pytest.fixture
def world(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    s = db_session
    prov = DataProvider(code="csv", name="CSV import")
    s.add(prov)
    s.flush()

    def listing(ticker, venue, ccy, isin, listed, delisted=None, bars=None, seed=0):
        sec = ins.ensure_security(s, isin=isin, name=f"{ticker} Co (synthetic)", source=SRC)
        a = ins.create_listing(s, ticker=ticker, venue=venue, currency=ccy, instrument_type=InstrumentType.STOCK,
                               instrument_type_source=SRC, security=sec, listed_at=listed, delisted_at=delisted,
                               provider_id=prov.id, provider_symbol=f"{ticker}.{venue}")
        if bars:
            repo.upsert_bars(s, a.id, "1d", prov.id, _bars(*bars, seed=seed))
        return a

    # A: re-used ticker on the same venue (A delisted 2018, B a different security from 2022)
    a = listing("REUS3", "BVMF", "BRL", "BRREUSACN001", date(2010, 1, 4), date(2018, 12, 28),
                ("2010-01-04", "2018-12-28"), 1)
    b = listing("REUS3", "BVMF", "BRL", "BRREUSACN002", date(2022, 1, 3), None, ("2022-01-03", "2025-12-30"), 2)
    # B: one ticker on two venues
    xb = listing("XYZ", "BVMF", "BRL", "BRXYZBACN001", date(2015, 1, 2), None, ("2015-01-02", "2025-12-30"), 3)
    xn = listing("XYZ", "XNAS", "USD", "USXYZN000001", date(2015, 1, 2), None, None)
    # C: a ticker change X -> Y on 2021-01-04 (same listing)
    xy = listing("IDX3", "BVMF", "BRL", "BRIDXYACN001", date(2012, 1, 2), None, ("2012-01-02", "2025-12-30"), 4)
    ins.change_ticker(s, xy, "IDY3", date(2021, 1, 4), source=SRC)
    # D: delisted in 2017; E: listed in 2024
    gone = listing("GONE3", "BVMF", "BRL", "BRGONEACN001", date(2012, 1, 2), date(2017, 6, 30),
                   ("2012-01-02", "2017-06-30"), 5)
    late = listing("FUTR3", "BVMF", "BRL", "BRFUTRACN001", date(2024, 3, 1), None, ("2024-03-01", "2025-12-30"), 6)
    s.flush()
    return SimpleNamespace(s=s, root=tmp_path, prov=prov, listing=listing, a=a, b=b, xb=xb, xn=xn, xy=xy, gone=gone,
                           late=late)


def cfg(assets, start, end, **extra) -> BacktestConfig:
    return BacktestConfig.model_validate({
        "assets": assets, "strategy": "BUY_AND_HOLD", "parameters": {}, "start_date": start, "end_date": end,
        "initial_capital": 100000, "commission": 0.0005, "slippage": 0.0005, "currency": "BRL", "risk_free": 0.0,
        "fractional_shares": True, **extra})


def runner(s) -> BacktestRunner:
    return BacktestRunner(s, MarketDataService(s, ProviderRegistry([]), today=TODAY))


def listing_ids(out) -> dict[str, int]:
    return {x["symbol"]: x["listing"]["listing_id"] for x in out.backtest.data_snapshot["assets"]}


# --- A. re-used ticker -----------------------------------------------------------------------------------

def test_reused_ticker_resolve_symbol_as_of(world):
    w = world
    s = w.s
    assert repo.resolve_symbol(s, "REUS3", as_of=date(2015, 6, 1))[0].id == w.a.id
    assert repo.resolve_symbol(s, "REUS3", as_of=date(2025, 6, 2))[0].id == w.b.id
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE: symbol 'REUS3' on 2019-06-03") as exc:
        repo.resolve_symbol(s, "REUS3", as_of=date(2019, 6, 3))
    msg = str(exc.value)                         # both carriers are named, as orientation, never used
    assert f"listing {w.a.id} REUS3:BVMF [2010-01-04, 2018-12-28]" in msg
    assert f"listing {w.b.id} REUS3:BVMF [2022-01-03, open]" in msg and "NOT used" in msg
    how = exc.value.resolution
    assert how["status"] == "UNRESOLVED" and how["mode"] == "historical"
    assert how["period"] == [date(2019, 6, 3), date(2019, 6, 3)] and how["listing_id"] is None
    assert {c["listing_id"] for c in how["candidates"]} == {w.a.id, w.b.id}
    assert not any(c["in_period"] for c in how["candidates"])
    ok = repo.resolve_symbol_explained(s, "REUS3", as_of=date(2015, 6, 1))[2]
    assert (ok["status"], ok["identifier_type"], ok["security_id"]) == ("TEMPORAL_MATCH", "ticker", w.a.security_id)


@pytest.mark.parametrize(("start", "end", "expected"), [("2015-01-05", "2015-12-30", "a"),
                                                         ("2025-01-02", "2025-12-30", "b"),
                                                         ("2019-01-02", "2019-12-30", None)])
def test_reused_ticker_in_a_real_backtest(world, start, end, expected):
    w = world
    run = runner(w.s)
    if expected is None:      # nobody carried REUS3 in 2019: explicit, never the 2010 or the 2022 listing
        with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE: symbol 'REUS3' in \\[2019-01-02"):
            run.run(cfg(["REUS3"], start, end), persist=False)
        return
    out = run.run(cfg(["REUS3"], start, end), persist=False)
    assert listing_ids(out) == {"REUS3": getattr(w, expected).id}


def test_window_spanning_both_carriers_is_ambiguous_never_a_pick(world):
    with pytest.raises(AmbiguousSymbolError, match="'REUS3' is ambiguous in \\[2017-01-02, 2023-12-28\\]"):
        runner(world.s).run(cfg(["REUS3"], "2017-01-02", "2023-12-28"), persist=False)


# --- B. one ticker, two venues -------------------------------------------------------------------------------

def test_ticker_on_two_venues(world):
    w = world
    s = w.s
    per = (date(2020, 1, 2), date(2020, 12, 30))
    with pytest.raises(AmbiguousSymbolError, match="'XYZ' is ambiguous") as exc:
        repo.resolve_symbol(s, "XYZ", period=per)
    assert exc.value.resolution["status"] == "AMBIGUOUS"
    assert sorted(c["venue"] for c in exc.value.resolution["candidates"]) == ["BVMF", "XNAS"]
    for _ in range(3):                                       # deterministic
        bv = repo.resolve_symbol_explained(s, "xyz:bvmf", period=per)
        assert bv[0].id == w.xb.id and bv[2]["identifier_type"] == "ticker_mic"
        assert repo.resolve_symbol(s, "XYZ:XNAS", period=per)[0].id == w.xn.id
    with pytest.raises(DataUnavailableError):                # the venue respects the period too
        repo.resolve_symbol(s, "XYZ:XNAS", period=(date(2010, 1, 4), date(2010, 12, 30)))
    out = runner(s).run(cfg(["XYZ:BVMF"], "2020-01-02", "2020-12-30"), persist=False)
    assert listing_ids(out) == {"XYZ:BVMF": w.xb.id}


# --- C. temporal identifier ------------------------------------------------------------------------------

def test_former_and_new_ticker_are_valid_only_in_their_periods(world):
    w = world
    s = w.s
    assert repo.resolve_symbol(s, "IDX3", as_of=date(2015, 6, 1))[0].id == w.xy.id
    assert repo.resolve_symbol(s, "IDY3", as_of=date(2024, 6, 3))[0].id == w.xy.id
    with pytest.raises(DataUnavailableError, match="symbol 'IDX3' on 2024-06-03"):
        repo.resolve_symbol(s, "IDX3", as_of=date(2024, 6, 3))       # X stopped in 2020: not valid in 2024
    with pytest.raises(DataUnavailableError, match="symbol 'IDY3' on 2015-06-01"):
        repo.resolve_symbol(s, "IDY3", as_of=date(2015, 6, 1))
    # a long backtest with the CURRENT ticker of a renamed company: the same listing, legitimate
    out = runner(s).run(cfg(["IDY3"], "2015-01-05", "2024-12-30"), persist=False)
    assert listing_ids(out) == {"IDY3": w.xy.id}
    how = repo.resolve_symbol_explained(s, "IDX3", period=(date(2015, 1, 5), date(2024, 12, 30)))[2]
    assert how["identifier_type"] == "historical_ticker" and how["status"] == "TEMPORAL_MATCH"
    # the current lookup (no date) keeps its documented fallback, classified as such
    cur = repo.resolve_symbol_explained(s, "IDX3")[2]
    assert (cur["status"], cur["mode"]) == ("EVER_CARRIED", "intentionally_current")


def test_period_arguments_are_validated(world):
    with pytest.raises(ValidationError, match="not both"):
        repo.resolve_symbol(world.s, "IDY3", as_of=date(2024, 1, 2), period=(date(2024, 1, 2), date(2024, 2, 1)))
    with pytest.raises(ValidationError, match="starts after it ends"):
        repo.resolve_symbol(world.s, "IDY3", period=(date(2024, 2, 1), date(2024, 1, 2)))


# --- D. delisted / E. future listing ---------------------------------------------------------------------------

def test_delisted_listing_is_selectable_while_it_was_listed(world):
    w = world
    out = runner(w.s).run(cfg(["GONE3"], "2014-01-02", "2016-12-30"), persist=False)
    assert listing_ids(out) == {"GONE3": w.gone.id}
    with pytest.raises(DataUnavailableError, match="symbol 'GONE3'"):
        runner(w.s).run(cfg(["GONE3"], "2019-01-02", "2019-12-30"), persist=False)


UNIVERSE = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "presence", "op": ">=", "value": 0.5,
                                                              "window": 20}]}


def test_future_listing_never_enters_the_universe(world):
    w = world
    s = w.s
    with pytest.raises(DataUnavailableError, match="symbol 'FUTR3'"):
        repo.resolve_symbol(s, "FUTR3", period=(date(2020, 1, 2), date(2022, 12, 30)))
    out = runner(s).run(cfg(["XYZ:BVMF", "IDY3", "FUTR3", "REUS3"], "2020-01-02", "2022-12-30",
                            portfolio={"method": "equal_weight", "rebalance": "M"}, universe=UNIVERSE),
                        persist=False)
    snap = out.backtest.data_snapshot
    # FUTR3 (listed 2024) is not an instrument of 2020-2022; REUS3 resolves to B (carried it from 2022 on)
    assert listing_ids(out) == {"XYZ:BVMF": w.xb.id, "IDY3": w.xy.id, "REUS3": w.b.id}
    assert set(snap["universe"]["unresolved_candidates"]) == {"FUTR3"}
    assert "DATA NOT AVAILABLE" in snap["universe"]["unresolved_candidates"]["FUTR3"]
    assert all("FUTR3" not in x["members"] for x in snap["universe"]["selections"])
    codes = {x["code"] for x in out.backtest.warnings}
    assert "universe_candidate_unresolved" in codes
    # REUS3 = B, which only started in 2022: never a member before it had bars
    early = [x for x in snap["universe"]["selections"] if x["date"] < "2021-12-01"]
    assert early and all("REUS3" not in x["members"] for x in early)


# --- F. universe asset_class with and without point-in-time history ------------------------------------------

def test_universe_asset_class_point_in_time_history_and_unbounded(world):
    """The reading of rules_v0..v9 (``asset_attributes``, known from valid_from), pinned to rules_v9: rules_v10 reads the ledger
    with availability, tests/integration/test_attributes_pit_runs.py::test_asset_class_history_gated_and_the_register_fills_no_bar."""
    w = world
    s = w.s

    def runner(s_):
        return BacktestRunner(s_, MarketDataService(s_, ProviderRegistry([]), today=TODAY), execution_rules="rules_v9")
    etf = w.listing("PITC11", "BVMF", "BRL", "BRPITCCTF001", date(2015, 1, 2), None, ("2015-01-02", "2025-12-30"), 7)
    s.flush()
    # classified 'fund' until 2020-06-30 and 'etf' from 2020-07-01 (dates of the source, nothing inferred)
    import_attributes(s, b"symbol,attribute,valid_from,value\nPITC11,asset_class,2015-01-02,fund\n"
                         b"PITC11,asset_class,2020-07-01,ETF\n", "registry (synthetic)")
    uni = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "asset_class", "op": "in",
                                                             "value": ["etf"]}]}
    out = runner(s).run(cfg(["PITC11", "XYZ:BVMF"], "2020-01-02", "2021-06-30",
                            portfolio={"method": "equal_weight", "rebalance": "M"}, universe=uni), persist=False)
    snap = out.backtest.data_snapshot["universe"]
    members = {x["date"][:7]: x["members"] for x in snap["selections"]}
    assert members["2020-03"] == [] and members["2020-07"] == ["PITC11"] and members["2021-05"] == ["PITC11"]
    record = snap["classification"]["asset_class"]
    assert record["point_in_time"] == ["PITC11"] and record["unbounded"] == ["XYZ:BVMF"]
    info = [x for x in out.backtest.warnings if x["code"] == "universe_classification_unbounded"]
    assert info and "XYZ:BVMF" in info[0]["message"] and info[0]["level"] == "info"
    # before the first row the listing has NO class (DATA NOT AVAILABLE), never the cadastral value
    s.execute(text("UPDATE asset_attributes SET valid_from = '2020-09-01' "
                                            "WHERE attribute = 'asset_class' AND valid_from = '2020-07-01'"))
    etf.asset_class = "etf"                     # the cadastre says etf, the history says nothing before 2015
    s.execute(text("DELETE FROM asset_attributes WHERE valid_from = '2015-01-02'"))
    s.flush()
    out = runner(s).run(cfg(["PITC11", "XYZ:BVMF"], "2020-01-02", "2021-06-30",
                            portfolio={"method": "equal_weight", "rebalance": "M"}, universe=uni), persist=False)
    members = {x["date"][:7]: x["members"] for x in out.backtest.data_snapshot["universe"]["selections"]}
    assert members["2020-07"] == [] and members["2020-10"] == ["PITC11"]
    with pytest.raises(ValidationError, match="asset_class 'stonk'"):
        import_attributes(s, b"symbol,attribute,valid_from,value\nPITC11,asset_class,2021-01-04,stonk\n", "x")


# --- G / H. snapshot after the current master data changes; the newer listing ---------------------------------

def spec(assets, start, end, **extra) -> ResearchSpec:
    return ResearchSpec.model_validate({"config": cfg(assets, start, end, **extra).model_dump(mode="json"),
                                        "study": {"type": "backtest"}})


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


def bt_listing(s, exp) -> int:
    return s.get(Backtest, exp.backtest_id).data_snapshot["assets"][0]["listing"]["listing_id"]


def test_historical_backtest_stays_on_the_old_listing_when_a_newer_one_takes_the_ticker(world):
    """MANDATORY case: a historical backtest; the database then gains a NEWER listing with the same ticker. The
    historical resolution keeps the old listing - live and from the snapshot."""
    w = world
    s = w.s
    old = w.listing("NEWR3", "BVMF", "BRL", "BRNEWRACN001", date(2012, 1, 2), None, ("2012-01-02", "2022-12-30"), 8)
    s.flush()
    orig = run(s, svc.create(s, spec(["NEWR3"], "2016-01-04", "2018-12-28"), "historical"))
    assert bt_listing(s, orig) == old.id
    key = "resolution:symbol:NEWR3@2016-01-04..2018-12-28"
    items = {i["key"]: i for i in s.get(DatasetSnapshot, orig.dataset_snapshot_id).manifest["items"]}
    assert items[key]["value"]["status"] == "TEMPORAL_MATCH" and items[key]["value"]["listing_id"] == old.id
    assert items["asset:NEWR3@2016-01-04..2018-12-28"]["value"]["asset"]["id"] == old.id
    # a different instrument takes over the ticker in 2023 (the old listing closes the day before)
    new = ins.replace_listing(s, old, effective=date(2023, 1, 2), new_isin="BRNEWRACN009", source=SRC)
    s.flush()
    assert repo.get_asset_by_symbol(s, "NEWR3").id == new.id        # today's carrier (current lookup)
    live = reproduce(s, orig, "live")
    assert bt_listing(s, live) == old.id                             # still the old listing
    v = live.reproduction
    assert v["results_identical"], v["summary"]
    changed = {c["key"]: c["change"] for c in v["dataset_changes"]}
    assert changed.get(key) == "changed"                             # the candidates list now names the new one
    new_items = {i["key"]: i for i in s.get(DatasetSnapshot, live.dataset_snapshot_id).manifest["items"]}
    cands = {c["listing_id"]: c["in_period"] for c in new_items[key]["value"]["candidates"]}
    assert cands == {old.id: True, new.id: False} and new_items[key]["value"]["listing_id"] == old.id
    snap = reproduce(s, orig, "snapshot")
    assert snap.reproduction["exact"] and bt_listing(s, snap) == old.id


def test_snapshot_reproduces_identically_after_the_current_cadastre_changes(world):
    w = world
    s = w.s
    orig = run(s, svc.create(s, spec(["REUS3"], "2015-01-05", "2015-12-30"), "reused 2015"))
    assert bt_listing(s, orig) == w.a.id
    # the current master data changes: A renamed, B delisted, a third listing takes REUS3 in 2026
    ins.change_ticker(s, w.a, "REUA3", date(2016, 1, 4), source=SRC)
    w.b.delisted_at, w.b.is_active = date(2025, 12, 30), False
    w.listing("REUS3", "BVMF", "BRL", "BRREUSACN003", date(2026, 1, 2), None, None)
    s.flush()
    snap = reproduce(s, orig, "snapshot")
    assert snap.reproduction["exact"] and snap.results == orig.results and bt_listing(s, snap) == w.a.id
    # a fresh recording of another window of the same run gets its own key; the replay never re-resolves
    replay = SnapshotMarketData(SnapshotData(w.root, orig.dataset_snapshot_id))
    assert replay.resolve_asset("REUS3", period=(date(2015, 1, 5), date(2015, 12, 30)))[0].id == w.a.id
    with pytest.raises(DataUnavailableError, match="not used by the original run"):
        replay.resolve_asset("REUS3", period=(date(2025, 1, 2), date(2025, 12, 30)))


def test_one_run_resolves_the_same_symbol_over_several_windows(world):
    """Walk-forward / studies: the same symbol over different windows in ONE recording - one key per window,
    never "one key recorded twice with different values"; a failed resolution is recorded and replayed."""
    w = world
    s = w.s
    rec = RecordingMarketData(s, ProviderRegistry([]), today=TODAY)
    p15, p25, p19 = ((date(2015, 1, 5), date(2015, 12, 30)), (date(2025, 1, 2), date(2025, 12, 30)),
                     (date(2019, 1, 2), date(2019, 12, 30)))
    assert rec.resolve_asset("REUS3", period=p15)[0].id == w.a.id
    assert rec.resolve_asset("REUS3", period=p25)[0].id == w.b.id
    with pytest.raises(DataUnavailableError) as live_err:
        rec.resolve_asset("REUS3", period=p19)
    with pytest.raises(AmbiguousSymbolError) as live_amb:
        rec.resolve_asset("XYZ", period=p15)
    sid, manifest, _ = write_snapshot(rec.recording, w.root)
    assert manifest["format"] == 6
    keys = set(manifest["identity"]["resolutions"])
    assert {"resolution:symbol:REUS3@2015-01-05..2015-12-30", "resolution:symbol:REUS3@2025-01-02..2025-12-30",
            "resolution:symbol:REUS3@2019-01-02..2019-12-30", "resolution:symbol:XYZ@2015-01-05..2015-12-30"} <= keys
    items = {i["key"]: i for i in manifest["items"]}
    failed = items["resolution:symbol:REUS3@2019-01-02..2019-12-30"]
    assert failed["value"]["error"] == "DataUnavailableError" and failed["value"]["status"] == "UNRESOLVED"
    assert "asset:REUS3@2019-01-02..2019-12-30" not in items
    replay = SnapshotMarketData(SnapshotData(w.root, sid))
    assert replay.resolve_asset("REUS3", period=p15)[0].id == w.a.id
    assert replay.resolve_asset("REUS3", period=p25)[0].id == w.b.id
    with pytest.raises(DataUnavailableError) as rep_err:
        replay.resolve_asset("REUS3", period=p19)
    assert str(rep_err.value) == str(live_err.value)
    with pytest.raises(AmbiguousSymbolError) as rep_amb:
        replay.resolve_asset("XYZ", period=p15)
    assert str(rep_amb.value) == str(live_amb.value)


# --- I. format 4 -> 5 -------------------------------------------------------------------------------------------

def _as_format_4(s, exp, root):
    """Rewrite an experiment's snapshot as format 4 wrote it (symbol resolutions keyed by the symbol only, the
    format-4 resolution record) under a NEW id; the original snapshot is left untouched."""
    src = s.get(DatasetSnapshot, exp.dataset_snapshot_id)
    m = json.loads(json.dumps(src.manifest))
    for i in m["items"]:
        if i["key"].startswith(("asset:", "resolution:symbol:")) and "@" in i["key"]:
            i["key"] = i["key"].rsplit("@", 1)[0]
            i.pop("period", None)
        if i["key"].startswith("resolution:symbol:"):
            v = i["value"]
            i["value"] = {k: v[k] for k in ("input", "identifier_type", "listing_id", "security_id",
                                            "resolution_source", "pinned_source_id")} | {"basis": "valid_at_as_of"}
            i["hash"] = hashlib.sha256(_canonical(i["value"])).hexdigest()
    refs = {i["key"]: i["value"] for i in m["items"] if i["type"] == "ref"}
    m["identity"] = {**_identity_summary(refs), "as_of": m["identity"]["as_of"]}
    m["format"] = 4
    m["snapshot_id"] = sid = hashlib.sha256(_canonical([(i["key"], i["hash"]) for i in m["items"]])).hexdigest()
    shutil.copytree(snapshot_dir(root, src.id), snapshot_dir(root, sid))
    (snapshot_dir(root, sid) / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    s.add(DatasetSnapshot(id=sid, storage_path=str(snapshot_dir(root, sid)), items=len(m["items"]), bytes=0,
                          manifest=m, methodology=m.get("methodology")))
    exp.dataset_snapshot_id = sid
    s.flush()
    return sid


def test_format_4_snapshot_replays_as_recorded_and_live_rerun_is_equivalent(world, monkeypatch):
    w = world
    s = w.s
    orig = run(s, svc.create(s, spec(["IDY3"], "2021-02-01", "2024-12-30"), "pre-B3.2.1"))
    old_sid = _as_format_4(s, orig, w.root)
    snap = SnapshotData(w.root, old_sid)
    assert snap.format == 4 and snap.has("asset:IDY3") and snap.has("resolution:symbol:IDY3")
    # snapshot mode: the un-suffixed format-4 keys are served exactly, whatever the period asked
    rep = reproduce(s, orig, "snapshot")
    assert rep.reproduction["exact"] and rep.results == orig.results
    assert SnapshotMarketData(snap).asset_class_history(SimpleNamespace(id=w.xy.id)) is None
    # live mode: only re-keyed resolutions (same listing) -> equivalent dataset, results compared
    live = reproduce(s, orig, "live")
    v = live.reproduction
    assert v["dataset_equivalent"] and not v["dataset_identical"] and v["results_identical"], v["summary"]
    assert "original format 4" in v["dataset_note"] and "NOT a reproduction" not in v["summary"]
    assert {c["key"]: c["change"] for c in v["dataset_changes"]} == {
        "asset:IDY3": "removed", "asset:IDY3@2021-02-01..2024-12-30": "added",
        "resolution:symbol:IDY3": "removed", "resolution:symbol:IDY3@2021-02-01..2024-12-30": "added"}
    assert svc.identity_only_addition(s, old_sid, v["dataset_changes"], live.dataset_snapshot_id) == 4
    # a re-keyed resolution that names ANOTHER listing, or a removed key without its re-keyed counterpart, is a
    # real change
    real_items = svc._items

    def tampered(session, sid):
        out = json.loads(json.dumps(real_items(session, sid)))
        if sid == old_sid:
            out["resolution:symbol:IDY3"]["value"]["listing_id"] = w.a.id
        return out
    monkeypatch.setattr(svc, "_items", tampered)
    assert svc.identity_only_addition(s, old_sid, v["dataset_changes"], live.dataset_snapshot_id) is None
    monkeypatch.setattr(svc, "_items", real_items)
    partial = [c for c in v["dataset_changes"] if c["key"] != "asset:IDY3@2021-02-01..2024-12-30"]
    assert svc.identity_only_addition(s, old_sid, partial, live.dataset_snapshot_id) is None


def test_replacing_a_renamed_listing_closes_its_ticker_row(world):
    """A listing renamed (TICKER history, open row) and later replaced: the old listing stops carrying the ticker
    when it closes, so a window after the hand-over resolves to the new listing (not AMBIGUOUS)."""
    w = world
    s = w.s
    old = w.listing("RNMA3", "BVMF", "BRL", "BRRNMAACN001", date(2012, 1, 2), None, ("2012-01-02", "2021-12-30"), 9)
    ins.change_ticker(s, old, "RNMB3", date(2016, 1, 4), source=SRC)
    new = ins.replace_listing(s, old, effective=date(2022, 1, 3), new_isin="BRRNMBACN009", source=SRC)
    s.flush()
    assert repo.resolve_symbol(s, "RNMB3", period=(date(2023, 1, 2), date(2023, 12, 29)))[0].id == new.id
    assert repo.resolve_symbol(s, "RNMB3", period=(date(2017, 1, 2), date(2017, 12, 29)))[0].id == old.id
    assert repo.resolve_symbol(s, "RNMA3", as_of=date(2014, 6, 2))[0].id == old.id
    with pytest.raises(AmbiguousSymbolError):          # a window over both carriers
        repo.resolve_symbol(s, "RNMB3", period=(date(2021, 6, 1), date(2022, 6, 30)))


def test_universe_imports_resolve_each_row_in_its_own_period(world):
    from lmf_quant.database.models import AssetAttribute, UniverseMembership
    from lmf_quant.services.universes import import_membership

    w = world
    s = w.s
    import_membership(s, "REUSET", b"symbol,start_date,end_date\nREUS3,2015-01-02,2016-12-30\nREUS3,2023-01-02,\n",
                      "index (synthetic)")
    rows = s.query(UniverseMembership).filter_by(set_code="REUSET").order_by(UniverseMembership.start_date).all()
    assert [r.asset_id for r in rows] == [w.a.id, w.b.id]           # each row: the listing of its period
    import_attributes(s, b"symbol,attribute,valid_from,value\nREUS3,sector,2015-06-01,Energy\n"
                         b"REUS3,sector,2024-06-03,Banks\n", "registry (synthetic)")
    attrs = s.query(AssetAttribute).filter_by(attribute="sector").order_by(AssetAttribute.valid_from).all()
    assert [a.asset_id for a in attrs] == [w.a.id, w.b.id]
    # a row dated when nobody carried the ticker rejects the whole file (nothing imported)
    with pytest.raises(ValidationError, match="DATA NOT AVAILABLE: symbol 'REUS3' on 2019-06-03"):
        import_attributes(s, b"symbol,attribute,valid_from,value\nREUS3,sector,2019-06-03,Banks\n", "x")
    with pytest.raises(ValidationError, match="ambiguous"):
        import_membership(s, "BAD", b"symbol,start_date,end_date\nREUS3,2015-01-02,\n", "x")


def test_ticker_row_end_is_bounded_by_the_delisting_of_its_listing(world):
    """M2: a listing renamed (open TICKER row) and later delisted by PATCH (delisted_at set by hand, no
    replace_listing): it carries no ticker after delisted_at - neither the resolvers nor identity_as_of match it
    then, and its successor with the same ticker is not made AMBIGUOUS."""
    from lmf_quant.data.identity import DATA_NOT_AVAILABLE, identity_as_of, listing_identity

    w = world
    s = w.s
    old = w.listing("PTCA3", "BVMF", "BRL", "BRPTCHACN001", date(2012, 1, 2), None, ("2012-01-02", "2018-06-29"), 13)
    ins.change_ticker(s, old, "PTCH3", date(2015, 1, 5), source=SRC)
    old.delisted_at, old.is_active = date(2018, 6, 29), False          # PATCH /assets: the TICKER row stays open
    succ = w.listing("PTCH3", "BVMF", "BRL", "BRPTCHACN002", date(2020, 1, 2), None, ("2020-01-02", "2025-12-30"), 14)
    s.flush()
    assert repo.resolve_symbol(s, "PTCH3", period=(date(2021, 1, 4), date(2021, 12, 30)))[0].id == succ.id
    with pytest.raises(AmbiguousSymbolError):                         # a window over both is still ambiguous
        repo.resolve_symbol(s, "PTCH3", period=(date(2017, 1, 2), date(2021, 12, 30)))
    with pytest.raises(DataUnavailableError):                         # nobody between the delisting and 2020
        repo.resolve_symbol(s, "PTCH3", as_of=date(2019, 6, 3))
    assert repo.resolve_symbol(s, "PTCH3", as_of=date(2018, 6, 29))[0].id == old.id     # delisting day inclusive
    assert repo.resolve_identifier(s, "TICKER", "PTCH3", date(2021, 6, 1))["listing_id"] == succ.id
    ident = listing_identity(s, old.id)
    assert identity_as_of(ident, date(2017, 6, 1))["ticker"]["value"] == "PTCH3"
    assert identity_as_of(ident, date(2019, 6, 3))["ticker"]["status"] == DATA_NOT_AVAILABLE


def test_same_instrument_prefers_the_active_listing(world):
    """M4: registering a source for REUS3 on BVMF/BRL attaches it to the ACTIVE listing (B), never to the
    delisted homonym (A); deterministic by id among equals."""
    from lmf_quant.services.assets import _same_instrument

    w = world
    for _ in range(3):
        assert _same_instrument(w.s, "REUS3", "BVMF", "BRL").id == w.b.id
    w.b.delisted_at, w.b.is_active = date(2025, 12, 30), False
    w.s.flush()
    assert _same_instrument(w.s, "REUS3", "BVMF", "BRL").id == min(w.a.id, w.b.id)    # all closed: lowest id


def test_unbounded_resolution_is_warned_and_recorded(world):
    """M1: a listing without listed_at (and no ticker history) matches the window only through a validity of
    unknown start: info symbol_resolution_unbounded, and the status is stored in data_snapshot.assets."""
    w = world
    w.listing("UNBD3", "BVMF", "BRL", "BRUNBDACN001", None, None, ("2019-01-02", "2020-12-30"), 15)
    w.s.flush()
    out = runner(w.s).run(cfg(["UNBD3", "XYZ:BVMF"], "2020-01-02", "2020-12-30"), persist=False)
    res = {x["symbol"]: x["resolution"] for x in out.backtest.data_snapshot["assets"]}
    assert res["UNBD3"]["status"] == "UNBOUNDED" and res["XYZ:BVMF"]["status"] == "TEMPORAL_MATCH"
    assert res["UNBD3"]["period"] == ["2020-01-02", "2020-12-30"] and res["UNBD3"]["mode"] == "historical"
    warn = [x for x in out.backtest.warnings if x["code"] == "symbol_resolution_unbounded"]
    assert len(warn) == 1 and "UNBD3" in warn[0]["message"] and "XYZ" not in warn[0]["message"]


# --- J. venue move -----------------------------------------------------

def test_venue_move_is_two_listings_of_one_security_never_stitched(world):
    """A venue move (XNYS -> XNAS) is the old listing closed and a new listing of the SAME security: the
    venue of a listing never changes, each listing resolves only in its own period, and a window spanning
    the move is ambiguous (never stitched into one series)."""
    from pydantic import ValidationError as SchemaError

    from lmf_quant.api.schemas import AssetUpdate

    w = world
    s = w.s
    old = w.listing("MOVE", "XNYS", "USD", "USMOVE000001", date(2015, 1, 2), date(2019, 12, 31))
    new = w.listing("MOVE", "XNAS", "USD", "USMOVE000001", date(2020, 1, 2))
    s.flush()
    assert old.security_id == new.security_id and old.id != new.id
    assert (old.exchange, new.exchange) == ("XNYS", "XNAS")
    assert repo.resolve_symbol(s, "MOVE", as_of=date(2018, 6, 1))[0].id == old.id
    assert repo.resolve_symbol(s, "MOVE", as_of=date(2021, 6, 1))[0].id == new.id
    with pytest.raises(AmbiguousSymbolError, match="'MOVE' is ambiguous"):
        repo.resolve_symbol(s, "MOVE", period=(date(2019, 6, 3), date(2020, 6, 30)))
    assert repo.resolve_symbol(s, "MOVE:XNAS", period=(date(2021, 1, 4), date(2021, 12, 30)))[0].id == new.id
    with pytest.raises(DataUnavailableError):
        repo.resolve_symbol(s, "MOVE:XNYS", period=(date(2021, 1, 4), date(2021, 12, 30)))
    with pytest.raises(SchemaError):                       # the API cannot rewrite a listing's venue
        AssetUpdate.model_validate({"exchange": "XNAS"})
