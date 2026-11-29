"""B3.2.1 - point-in-time resolution: the paths around the core cases of ``test_pit_resolution.py``.

1. walk-forward (experiment flow): each fold resolves the symbol over its OWN window - folds on different listings,
   folds in a gap (universe: candidate left out; fixed list: explicit DATA NOT AVAILABLE), never the wrong listing;
   the study replays exactly from its snapshot;
2. sensitivity in worker PROCESSES (research/parallel, committed data): every process resolves the same listing,
   serial == parallel, reproducible from the snapshot after the live cadastre changed;
3. replay of a recorded FAILURE (UNRESOLVED universe candidate; AMBIGUOUS universe candidate) after the live
   cadastre is corrected: the snapshot reproduces the original outcome, the live run does not;
4. format 5: completeness per period, identity section with period keys, tampering -> SnapshotError;
5. survivorship in a dynamic universe, read from the universe selection record;
6. API routes (identity as_of, POST /backtests in a gap / ambiguous);
7. KNOWN RISK: a paper account resolves over a growing window;
8. membership rows are matched by LISTING (H2; formerly a KNOWN GAP); contamination rejected.

Tickers, ISINs and prices are SYNTHETIC."""

from __future__ import annotations

import json
import shutil
from contextlib import asynccontextmanager
from datetime import date

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import main as api_main
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import InstrumentType
from lmf_quant.core.errors import AmbiguousSymbolError, DataUnavailableError
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.data.snapshots import (
    RecordingMarketData,
    SnapshotData,
    SnapshotError,
    SnapshotMarketData,
    build_manifest,
    snapshot_dir,
    write_snapshot,
)
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import (
    Asset,
    Backtest,
    DataProvider,
    DatasetSnapshot,
    Experiment,
    Job,
    PaperAccount,
    ResearchRun,
    Security,
    StrategyRecord,
)
from lmf_quant.database.session import get_session
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as svc
from lmf_quant.services import instruments as ins
from lmf_quant.services import paper
from lmf_quant.services.universes import import_membership
from tests.integration import test_pit_resolution as pit
from tests.integration.test_pit_resolution import (
    SRC,
    TODAY,
    UNIVERSE,
    _bars,
    cfg,
    listing_ids,
    reproduce,
    run,
    runner,
    spec,
)

pytestmark = pytest.mark.integration
world = pit.world          # the fixture of the core cases (REUS3 A/B, XYZ on two venues, IDX3->IDY3, GONE3, FUTR3)
EQ_M = {"method": "equal_weight", "rebalance": "M"}


def items(s, exp) -> dict[str, dict]:
    return {i["key"]: i for i in s.get(DatasetSnapshot, exp.dataset_snapshot_id).manifest["items"]}


def per_window(its: dict, prefix: str) -> dict[str, dict]:
    """{'<s>..<e>': value} of the period-keyed items ``<prefix>@<s>..<e>``."""
    return {k.split("@", 1)[1]: v["value"] for k, v in its.items() if k.startswith(prefix + "@")}


# --- 1. walk-forward: each fold resolves over its own window ------------------------------------------------------

WF = {"type": "walk_forward", "grid": {"fast_period": [5, 10], "slow_period": [20]}, "train_months": 12,
      "test_months": 12, "mode": "rolling"}


def wf_spec(assets, start, end, **extra) -> ResearchSpec:
    base = cfg(assets, start, end, **extra).model_dump(mode="json")
    base.update(strategy="SMA_CROSSOVER", parameters={"fast_period": 5, "slow_period": 20})
    return ResearchSpec.model_validate({"config": base, "study": WF})


def test_walk_forward_folds_resolve_their_own_window_and_replay_exactly(world):
    """Universe walk-forward over 2017-2023 with REUS3 (A carried it 2010-2018, B from 2022) and XYZ:BVMF; yearly
    folds. Windows in 2017/2018 -> A, 2019-2021 (gap) -> REUS3 left out (recorded failure), 2022/2023 -> B. The
    study replays exactly from its snapshot."""
    w = world
    s = w.s
    orig = run(s, svc.create(s, wf_spec(["REUS3", "XYZ:BVMF"], "2017-01-01", "2023-12-31",
                                        portfolio=EQ_M, universe=UNIVERSE), "wf reused"))
    folds = orig.results["walk_forward"]["folds"]
    assert len(folds) == 6 and all(f["out_of_sample"] for f in folds), folds
    its = items(s, orig)
    assets = {p[:4]: v["asset"]["id"] for p, v in per_window(its, "asset:REUS3").items()}
    assert assets == {"2017": w.a.id, "2018": w.a.id, "2022": w.b.id, "2023": w.b.id}, assets
    res = per_window(its, "resolution:symbol:REUS3")
    assert sorted(res) == [f"{y}-01-01..{y}-12-31" for y in range(2017, 2024)]   # one key per window
    for window, v in res.items():
        if window[:4] in ("2019", "2020", "2021"):
            assert v["error"] == "DataUnavailableError" and v["status"] == "UNRESOLVED", (window, v)
            assert v["listing_id"] is None and not any(c["in_period"] for c in v["candidates"])
        else:
            assert v["status"] == "TEMPORAL_MATCH" and "error" not in v
    # XYZ:BVMF is one listing all along
    assert {v["asset"]["id"] for v in per_window(its, "asset:XYZ:BVMF").values()} == {w.xb.id}
    rep = reproduce(s, orig, "snapshot")
    assert rep.reproduction["exact"] and rep.results == orig.results


def test_walk_forward_fold_in_a_gap_fails_explicitly_never_on_another_listing(world):
    """Fixed asset list: the fold whose window nobody carried REUS3 in (2019) fails the study with an explicit
    DATA NOT AVAILABLE naming that window - it is never run on A (2018) or B (2022)."""
    s = world.s
    e = svc.create(s, wf_spec(["REUS3"], "2016-01-01", "2020-12-31"), "wf gap")
    svc.submit(s, e)
    with pytest.raises(DataUnavailableError, match=r"symbol 'REUS3' in \[2019-01-01, 2019-12-31\]"):
        svc.run(s, e.id, workers=1)
    s.refresh(e)
    assert e.status == "failed" and "DATA NOT AVAILABLE" in e.error and e.dataset_snapshot_id is None


def test_walk_forward_fold_starting_on_the_calendar_day_of_a_hand_over_resolves_to_the_new_listing(world):
    """(was ..._is_ambiguous, a RISK pinned before A1/H1.) ``replace_listing(effective=2017-01-02)`` (a Monday) now
    closes the old listing on its LAST B3 SESSION before the hand-over (2016-12-29: 2016-12-30 is B3's year-end
    closure), so the calendar fold [2017-01-01, 2017-12-31] belongs to the new listing only. A FIXED-list
    walk-forward whose whole window crosses the hand-over is resolved once over that window (H1) and fails as
    AMBIGUOUS before any fold - never a stitched out-of-sample track over two listings."""
    w = world
    s = w.s
    old = w.listing("WFHO3", "BVMF", "BRL", "BRWFHOACN001", date(2012, 1, 2), None, ("2012-01-02", "2016-12-30"), 11)
    new = ins.replace_listing(s, old, effective=date(2017, 1, 2), new_isin="BRWFHOACN002", source=SRC)
    repo.upsert_bars(s, new.id, "1d", w.prov.id, _bars("2017-01-02", "2019-12-30", seed=12))
    s.flush()
    assert old.delisted_at == date(2016, 12, 29)
    assert repo.resolve_symbol(s, "WFHO3", period=(date(2017, 1, 1), date(2017, 12, 31)))[0].id == new.id
    assert repo.resolve_symbol(s, "WFHO3", period=(date(2017, 1, 2), date(2017, 12, 29)))[0].id == new.id
    assert repo.resolve_symbol(s, "WFHO3", as_of=date(2016, 12, 29))[0].id == old.id
    with pytest.raises(DataUnavailableError):             # the year-end closure: nobody traded it
        repo.resolve_symbol(s, "WFHO3", as_of=date(2016, 12, 30))
    e = svc.create(s, wf_spec(["WFHO3"], "2015-01-01", "2018-12-31"), "wf hand-over")
    svc.submit(s, e)
    with pytest.raises(AmbiguousSymbolError, match=r"'WFHO3' is ambiguous in \[2015-01-01, 2018-12-31\]"):
        svc.run(s, e.id, workers=1)


def test_walk_forward_fixed_list_over_both_carriers_is_ambiguous_never_stitched(world):
    """H1: fixed asset list, study window [2015, 2025] crossing A (2010-2018) and B (2022-): AmbiguousSymbolError
    before any fold runs - the per-fold resolution would otherwise stitch A's and B's out-of-sample years."""
    s = world.s
    e = svc.create(s, wf_spec(["REUS3"], "2015-01-01", "2025-12-31"), "wf both carriers")
    svc.submit(s, e)
    with pytest.raises(AmbiguousSymbolError, match=r"'REUS3' is ambiguous in \[2015-01-01, 2025-12-31\]"):
        svc.run(s, e.id, workers=1)
    s.refresh(e)
    assert e.status == "failed" and e.dataset_snapshot_id is None and s.scalar(select(ResearchRun.id)) is None


@pytest.mark.parametrize(("period", "expected"), [
    (("2018-12-28", "2018-12-28"), "a"),          # the delisting day is inclusive
    (("2018-12-29", "2021-12-31"), None),          # the day after -> nobody until B
    (("2021-12-31", "2022-01-03"), "b"),           # B's listing day is inclusive
    (("2018-12-28", "2022-01-03"), "ambiguous"),   # one day of each
])
def test_period_boundaries_are_inclusive_on_both_ends(world, period, expected):
    per = (date.fromisoformat(period[0]), date.fromisoformat(period[1]))
    if expected == "ambiguous":
        with pytest.raises(AmbiguousSymbolError):
            repo.resolve_symbol(world.s, "REUS3", period=per)
    elif expected is None:
        with pytest.raises(DataUnavailableError):
            repo.resolve_symbol(world.s, "REUS3", period=per)
    else:
        assert repo.resolve_symbol(world.s, " reus3 ", period=per)[0].id == getattr(world, expected).id


# --- 2. sensitivity in worker processes ---------------------------------------------------------------------------

PAR = ("PARA3",)
TABLES = (Experiment, Job, ResearchRun, Backtest, DatasetSnapshot, StrategyRecord, PaperAccount, Asset, Security,
          DataProvider)


@pytest.fixture
def committed(db_engine, tmp_path, monkeypatch):
    """COMMITTED data (worker processes open their own sessions): PARA3 carried by listing A (2012-2022, bars);
    everything created here or by the experiments is deleted at the end."""
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    f = sessionmaker(bind=db_engine, expire_on_commit=False)
    with f() as s:
        before = {t: set(s.scalars(select(t.__mapper__.primary_key[0]))) for t in TABLES}
        prov = repo.get_provider(s, "csv") or DataProvider(code="csv", name="CSV import")
        s.add(prov)
        s.flush()
        sec = ins.ensure_security(s, isin="BRPARAACN001", name="PARA Co (synthetic)", source=SRC)
        a = ins.create_listing(s, ticker="PARA3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                               instrument_type_source=SRC, security=sec, listed_at=date(2012, 1, 2),
                               provider_id=prov.id, provider_symbol="PARA3.BVMF")
        repo.upsert_bars(s, a.id, "1d", prov.id, _bars("2012-01-02", "2022-12-30", seed=21))
        s.commit()
    try:
        yield f, a.id, prov.id
    finally:
        with f() as s:
            for t in TABLES:
                pk = t.__mapper__.primary_key[0]
                new = set(s.scalars(select(pk))) - before[t]
                if new:
                    s.execute(delete(t).where(pk.in_(new)))
            s.commit()


def test_parallel_sensitivity_resolves_the_same_listing_in_every_process(committed):
    """Sensitivity with 2 worker processes on PARA3 over 2016-2018. Then a NEW listing takes PARA3 in 2023 (today's
    carrier) - committed, so the children see it. A serial live re-run and a parallel snapshot replay give the
    same cells: every process resolved PARA3 for the window (listing A), none by today's ticker."""
    f, a_id, prov_id = committed
    sens = {"type": "sensitivity", "grid": {"fast_period": [5, 10], "slow_period": [20, 40]}, "metric": "sharpe"}
    base = cfg(["PARA3"], "2016-01-04", "2018-12-28").model_dump(mode="json")
    base.update(strategy="SMA_CROSSOVER", parameters={"fast_period": 5, "slow_period": 20})
    sp = ResearchSpec.model_validate({"config": base, "study": sens})
    with f() as s:
        orig = svc.create(s, sp, "parallel")
        svc.submit(s, orig)
        svc.run(s, orig.id, workers=2)
        s.refresh(orig)
        assert orig.status == "succeeded", orig.error
        cells = orig.results["sensitivity"]["cells"]
        assert len(cells) == 4 and all(c["valid"] for c in cells), cells
        its = items(s, orig)
        assert its["asset:PARA3@2016-01-04..2018-12-28"]["value"]["asset"]["id"] == a_id
        # every cell (parent or child process) = a direct run of its parameters on listing A: same dataset hash
        # (the hash covers the warm-up bars, so it differs between slow_period values - not between processes)
        direct = BacktestRunner(s, MarketDataService(s, ProviderRegistry([]), today=TODAY))
        for c in cells:
            ref = direct.run(cfg(["PARA3"], "2016-01-04", "2018-12-28", strategy="SMA_CROSSOVER",
                                 parameters=c["params"]), persist=False)
            assert listing_ids(ref) == {"PARA3": a_id}
            assert ref.backtest.dataset_hash == c["dataset_hash"], c["params"]
            assert ref.report["strategy"]["full"]["sharpe"] == pytest.approx(c["metrics"]["sharpe"], rel=1e-12)
        s.rollback()
        # the live cadastre changes: PARA3 handed over to a new instrument in 2023
        old = s.get(Asset, a_id)
        new = ins.replace_listing(s, old, effective=date(2023, 1, 2), new_isin="BRPARAACN002", source=SRC)
        repo.upsert_bars(s, new.id, "1d", prov_id, _bars("2023-01-02", "2025-12-30", seed=22))
        s.commit()
        assert repo.get_asset_by_symbol(s, "PARA3").id == new.id
        live = s.get(Experiment, svc.reproduce(s, orig.id, "live").id)
        svc.run(s, live.id, workers=1)                                   # serial
        s.refresh(live)
        assert live.status == "succeeded", live.error
        assert live.reproduction["results_identical"], live.reproduction["summary"]
        assert items(s, live)["asset:PARA3@2016-01-04..2018-12-28"]["value"]["asset"]["id"] == a_id
        snap = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
        svc.run(s, snap.id, workers=2)                                   # children read the snapshot
        s.refresh(snap)
        assert snap.status == "succeeded", snap.error
        assert snap.reproduction["exact"] and snap.results == orig.results


# --- 3. replay of a recorded failure after the live cadastre is corrected ---------------------------------------

def test_recorded_unresolved_candidate_replays_after_the_cadastre_is_corrected(world):
    """FUTR3 (listed 2024) is a candidate of a 2020-2021 universe: left out with a warning, its failed resolution
    recorded. The cadastre is then CORRECTED (the listing really started in 2019, bars added). The snapshot
    replay reproduces the original exactly - same warning, FUTR3 still out; a live re-run now includes it."""
    w = world
    s = w.s
    orig = run(s, svc.create(s, spec(["XYZ:BVMF", "FUTR3"], "2020-01-02", "2021-12-30", portfolio=EQ_M,
                                     universe=UNIVERSE), "unresolved candidate"))
    bt = s.get(Backtest, orig.backtest_id)
    warn = [x for x in bt.warnings if x["code"] == "universe_candidate_unresolved"]
    assert len(warn) == 1 and "FUTR3" in warn[0]["message"]
    rec = items(s, orig)["resolution:symbol:FUTR3@2020-01-02..2021-12-30"]["value"]
    assert rec["error"] == "DataUnavailableError" and rec["status"] == "UNRESOLVED"
    # the correction
    w.late.listed_at = date(2019, 1, 2)
    repo.upsert_bars(s, w.late.id, "1d", w.prov.id, _bars("2019-01-02", "2024-02-29", seed=13))
    s.flush()
    assert repo.resolve_symbol(s, "FUTR3", period=(date(2020, 1, 2), date(2021, 12, 30)))[0].id == w.late.id
    snap = reproduce(s, orig, "snapshot")
    assert snap.reproduction["exact"] and snap.results == orig.results
    sbt = s.get(Backtest, snap.backtest_id)
    assert [x for x in sbt.warnings if x["code"] == "universe_candidate_unresolved"] == warn
    assert sbt.data_snapshot["universe"]["unresolved_candidates"] == bt.data_snapshot["universe"][
        "unresolved_candidates"]
    assert listing_ids(SimpleOut(sbt)) == {"XYZ:BVMF": w.xb.id}
    live = reproduce(s, orig, "live")
    assert not live.reproduction["results_identical"]
    lbt = s.get(Backtest, live.backtest_id)
    assert listing_ids(SimpleOut(lbt)) == {"XYZ:BVMF": w.xb.id, "FUTR3": w.late.id}
    assert not [x for x in lbt.warnings if x["code"] == "universe_candidate_unresolved"]


class SimpleOut:
    """``listing_ids`` takes a run output; a stored backtest has the same ``data_snapshot``."""

    def __init__(self, bt):
        self.backtest = bt


def test_recorded_ambiguous_universe_candidate_replays_after_the_cadastre_is_corrected(world):
    """XYZ (BVMF and XNAS) as a universe candidate: AMBIGUOUS is an error even in a universe, and the failure is
    recorded. The cadastre is corrected (the XNAS listing really carried another ticker from 2015-01-05): live,
    XYZ now resolves to BVMF; the replay of the recording raises the SAME error and message."""
    w = world
    s = w.s
    conf = cfg(["XYZ", "IDY3"], "2022-01-03", "2022-12-30", portfolio=EQ_M, universe=UNIVERSE)
    rec = RecordingMarketData(s, ProviderRegistry([]), today=TODAY)
    with pytest.raises(AmbiguousSymbolError) as live_err:
        BacktestRunner(s, rec).run(conf, persist=False)
    sid, manifest, _ = write_snapshot(rec.recording, w.root)
    v = {i["key"]: i for i in manifest["items"]}["resolution:symbol:XYZ@2022-01-03..2022-12-30"]["value"]
    assert v["error"] == "AmbiguousSymbolError" and v["status"] == "AMBIGUOUS"
    assert sorted(c["venue"] for c in v["candidates"] if c["in_period"]) == ["BVMF", "XNAS"]
    ins.change_ticker(s, w.xn, "XYZQ", date(2015, 1, 5), source=SRC)       # the correction
    s.flush()
    assert repo.resolve_symbol(s, "XYZ", period=(date(2022, 1, 3), date(2022, 12, 30)))[0].id == w.xb.id
    with pytest.raises(AmbiguousSymbolError) as rep_err:
        BacktestRunner(s, SnapshotMarketData(SnapshotData(w.root, sid))).run(conf, persist=False)
    assert str(rep_err.value) == str(live_err.value)


# --- 4. format 5: completeness, identity section, tampering ----------------------------------------------------

P15 = (date(2015, 1, 5), date(2015, 12, 30))
K15 = "2015-01-05..2015-12-30"


def _recording(w):
    rec = RecordingMarketData(w.s, ProviderRegistry([]), today=TODAY)
    rec.resolve_asset("REUS3", period=P15)
    rec.resolve_asset("REUS3", period=(date(2025, 1, 2), date(2025, 12, 30)))
    with pytest.raises(DataUnavailableError):
        rec.resolve_asset("REUS3", period=(date(2019, 1, 2), date(2019, 12, 30)))
    return rec


def test_format_5_completeness_is_checked_per_period(world):
    w = world
    sid, manifest = build_manifest(_recording(w).recording)
    assert manifest["format"] == 6
    ident = manifest["identity"]
    assert ident["listings"] == sorted([f"identity:{w.a.id}", f"identity:{w.b.id}"])
    assert ident["resolutions"] == sorted([f"resolution:symbol:REUS3@{K15}",
                                           "resolution:symbol:REUS3@2025-01-02..2025-12-30",
                                           "resolution:symbol:REUS3@2019-01-02..2019-12-30"])
    # the resolution of ONE period missing -> incomplete (the other period's resolution does not count)
    rec = _recording(w)
    del rec.recording.refs[f"resolution:symbol:REUS3@{K15}"]
    with pytest.raises(SnapshotError, match=f"'asset:REUS3@{K15}' has no identifier resolution"):
        build_manifest(rec.recording)
    # an un-suffixed (current-lookup) resolution does not stand in for the period's
    rec = _recording(w)
    rec.recording.refs["resolution:symbol:REUS3"] = rec.recording.refs.pop(f"resolution:symbol:REUS3@{K15}")
    with pytest.raises(SnapshotError, match="has no identifier resolution"):
        build_manifest(rec.recording)
    rec = _recording(w)
    del rec.recording.refs[f"identity:{w.a.id}"]
    with pytest.raises(SnapshotError, match="listing identity"):
        build_manifest(rec.recording)
    # a recorded failure has no asset: item, so it needs no identity
    rec = _recording(w)
    assert "asset:REUS3@2019-01-02..2019-12-30" not in rec.recording.refs
    assert sid == build_manifest(rec.recording)[0]                      # deterministic id


def _tampered(w, sid, edit) -> SnapshotData:
    """A copy of snapshot ``sid`` under another root with its manifest edited by ``edit(manifest)``."""
    root = w.root / f"tampered-{edit.__name__}"
    shutil.copytree(snapshot_dir(w.root, sid), snapshot_dir(root, sid))
    mf = snapshot_dir(root, sid) / "manifest.json"
    m = json.loads(mf.read_text(encoding="utf-8"))
    edit(m)
    mf.write_text(json.dumps(m), encoding="utf-8")
    return SnapshotData(root, sid)


def test_tampering_with_a_period_resolution_is_refused(world):
    w = world
    sid, _, _ = write_snapshot(_recording(w).recording, w.root)
    pristine = SnapshotMarketData(SnapshotData(w.root, sid))
    assert pristine.resolve_asset("reus3", period=P15)[0].id == w.a.id

    def item(m, key):
        return next(i for i in m["items"] if i["key"] == key)

    def listing_swapped(m):       # the value points the 2015 window at B; hash left alone
        item(m, f"resolution:symbol:REUS3@{K15}")["value"]["listing_id"] = w.b.id

    def period_moved(m):          # the 2015 resolution re-labelled as another window
        item(m, f"resolution:symbol:REUS3@{K15}")["key"] = "resolution:symbol:REUS3@2015-01-05..2016-12-30"

    def failure_erased(m):        # the recorded failure turned into a success
        v = item(m, "resolution:symbol:REUS3@2019-01-02..2019-12-30")["value"]
        v.pop("error")
        v.pop("message")

    def section_edited(m):        # only the identity section's key list
        m["identity"]["resolutions"] = m["identity"]["resolutions"][:-1]

    for edit in (period_moved, section_edited):
        with pytest.raises(SnapshotError, match="manifest altered"):
            _tampered(w, sid, edit)
    for edit in (listing_swapped, failure_erased):
        with pytest.raises(SnapshotError):
            snap = _tampered(w, sid, edit)          # identity hash recomputed on load ...
            snap.ref(f"resolution:symbol:REUS3@{K15}")   # ... or the item's own hash on read


# --- 5. survivorship in a dynamic universe -----------------------------------------------------------------------

@pytest.fixture
def surv(world):
    w = world
    w.sa = w.listing("SURA3", "BVMF", "BRL", "BRSURAACN001", date(2010, 1, 4), date(2018, 12, 28),
                     ("2010-01-04", "2018-12-28"), 31)
    w.sb = w.listing("SURB3", "BVMF", "BRL", "BRSURBACN001", date(2020, 1, 2), None, ("2020-01-02", "2025-12-30"), 32)
    w.s.flush()
    return w


def members(out) -> dict[str, list[str]]:
    return {x["date"][:10]: x["members"] for x in out.backtest.data_snapshot["universe"]["selections"]}


@pytest.mark.parametrize(("start", "end", "inside", "outside"), [("2015-01-05", "2015-12-30", "SURA3", "SURB3"),
                                                                 ("2022-01-03", "2022-12-30", "SURB3", "SURA3")])
def test_survivorship_universe_of_one_year_contains_only_the_listing_alive_then(surv, start, end, inside, outside):
    out = runner(surv.s).run(cfg(["SURA3", "SURB3", "XYZ:BVMF"], start, end, portfolio=EQ_M, universe=UNIVERSE),
                             persist=False)
    sel = {d: m for d, m in members(out).items() if d >= start[:8] + "01"}     # warm-up selections are empty
    assert sel and all(inside in m and outside not in m for m in sel.values()), sel
    uni = out.backtest.data_snapshot["universe"]
    assert set(uni["unresolved_candidates"]) == {outside}
    assert inside in listing_ids(out) and outside not in listing_ids(out)


def test_survivorship_long_universe_holds_the_delisted_listing_only_while_it_was_listed(surv):
    """2016-2022, both listings resolve (each carried its ticker in the window). The selection record has SURA3
    until its delisting and never after; SURB3 only once it had bars; neither in 2019. SURA3 was actually traded
    (its trades exist), so the delisted company is not silently missing from history (no survivorship bias)."""
    w = surv
    out = runner(w.s).run(cfg(["SURA3", "SURB3", "XYZ:BVMF"], "2016-01-04", "2022-12-30", portfolio=EQ_M,
                              universe=UNIVERSE), persist=False)
    assert listing_ids(out) == {"SURA3": w.sa.id, "SURB3": w.sb.id, "XYZ:BVMF": w.xb.id}
    sel = members(out)
    early = {d: m for d, m in sel.items() if "2016-01-01" <= d < "2018-12-01"}
    gap = {d: m for d, m in sel.items() if "2019-02-01" <= d < "2020-01-01"}
    late = {d: m for d, m in sel.items() if d >= "2020-03-01"}
    assert early and all("SURA3" in m and "SURB3" not in m for m in early.values()), early
    assert gap and all("SURA3" not in m and "SURB3" not in m for m in gap.values()), gap
    assert late and all("SURB3" in m and "SURA3" not in m for m in late.values()), late
    orders = out.engine.orders
    assert (orders["symbol"] == "SURA3").any() and (orders["symbol"] == "SURB3").any()
    ts = pd.to_datetime(orders["exec_ts"], utc=True)
    assert ts[orders["symbol"] == "SURA3"].max() <= pd.Timestamp("2018-12-28 23:59:59", tz="UTC")
    assert ts[orders["symbol"] == "SURB3"].min() >= pd.Timestamp("2020-01-02", tz="UTC")
    # the delisted position is converted to cash at its last bar (not held as a zombie) and the record says so
    q = out.engine.quantities["SURA3"]
    assert (q[q.index > pd.Timestamp("2018-12-28 23:59", tz="UTC")].abs() < 1e-12).all()
    assert any(x["code"] == "delisted" and "SURA3" in x["message"] for x in out.backtest.warnings)
    surv_rec = out.backtest.data_snapshot["universe"]["survivorship"]
    assert "SURA3" in surv_rec["delisted_or_stopped"] and "SURB3" in surv_rec["listed_after_start"]


# --- 6. API routes -------------------------------------------------------------------------------------------------

@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture
def client(world):
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield world.s

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c


def test_identity_route_resolves_historically_with_as_of(client, world):
    w = world
    assert client.get("/assets/REUS3/identity", params={"as_of": "2015-06-01"}).json()["listing_id"] == w.a.id
    assert client.get("/assets/REUS3/identity", params={"as_of": "2025-06-02"}).json()["listing_id"] == w.b.id
    assert client.get("/assets/REUS3/identity").json()["listing_id"] == w.b.id          # current lookup
    assert client.get("/assets/IDX3/identity", params={"as_of": "2015-06-01"}).json()["listing_id"] == w.xy.id
    r = client.get("/assets/REUS3/identity", params={"as_of": "2019-06-03"})
    assert r.status_code == 422 and r.json()["error"] == "DataUnavailableError"
    assert "DATA NOT AVAILABLE: symbol 'REUS3' on 2019-06-03" in r.json()["detail"]
    r = client.get("/assets/IDY3/identity", params={"as_of": "2015-06-01"})            # renamed in 2021
    assert r.status_code == 422 and "DATA NOT AVAILABLE" in r.json()["detail"]
    r = client.get("/assets/XYZ/identity", params={"as_of": "2020-06-01"})
    assert r.status_code == 422 and r.json()["error"] == "AmbiguousSymbolError"
    assert client.get("/assets/XYZ:XNAS/identity", params={"as_of": "2020-06-01"}).json()["listing_id"] == w.xn.id
    assert client.get("/assets/NOPE9/identity").status_code == 404
    # with as_of, a symbol nobody ever carried is 404 again (A2: the previous contract); DATA NOT AVAILABLE and
    # AMBIGUOUS stay 422 (above)
    assert client.get("/assets/NOPE9/identity", params={"as_of": "2020-06-01"}).status_code == 404


def _body(assets, start, end) -> dict:
    return cfg(assets, start, end).model_dump(mode="json")


def test_post_backtest_in_a_window_without_owner_is_an_explicit_http_error(client, world):
    w = world
    r = client.post("/backtests", json=_body(["REUS3"], "2019-01-02", "2019-12-30"))
    assert r.status_code == 422, r.text
    body = r.json()
    assert body["error"] == "DataUnavailableError"
    d = body["detail"]
    assert "DATA NOT AVAILABLE: symbol 'REUS3' in [2019-01-02, 2019-12-30]" in d
    assert f"listing {w.a.id} REUS3:BVMF [2010-01-04, 2018-12-28]" in d
    assert f"listing {w.b.id} REUS3:BVMF [2022-01-03, open]" in d and "NOT used" in d
    assert w.s.scalar(select(Backtest.id)) is None                     # nothing persisted


def test_post_backtest_with_an_ambiguous_ticker_is_an_explicit_http_error(client, world):
    w = world
    r = client.post("/backtests", json=_body(["XYZ"], "2020-01-02", "2020-12-30"))
    assert r.status_code == 422, r.text
    body = r.json()
    assert body["error"] == "AmbiguousSymbolError"
    d = body["detail"]
    assert "'XYZ' is ambiguous in [2020-01-02, 2020-12-30]" in d and "TICKER:MIC" in d
    assert f"listing {w.xb.id} XYZ:BVMF" in d and f"listing {w.xn.id} XYZ:XNAS" in d
    r = client.post("/backtests", json=_body(["REUS3"], "2017-01-02", "2023-12-28"))   # spans both owners
    assert r.status_code == 422 and r.json()["error"] == "AmbiguousSymbolError"
    ok = client.post("/backtests", json=_body(["XYZ:BVMF"], "2020-01-02", "2020-12-30"))
    assert ok.status_code == 201, ok.text


# --- 7. KNOWN RISK: paper trading over a growing window ------------------------------------------------------------

def test_paper_account_becomes_ambiguous_when_its_ticker_is_reused_after_it_started(world):
    """KNOWN RISK (B3.2.1): ``paper.advance`` resolves the account's symbols over [start_date, until] - a window
    that GROWS with every advance. When a new listing takes the ticker after the account started (replace_listing),
    the first advance whose window crosses the hand-over is AMBIGUOUS and the account can no longer advance (nor be
    reconciled) - although it only ever held the old listing. Advances up to the day before the hand-over still
    work. Pinned as current behaviour; a fix (resolve once at creation and keep the listing id) belongs to the
    portfolio / data specialists."""
    w = world
    s = w.s
    old = w.listing("PAPR3", "BVMF", "BRL", "BRPAPRACN001", date(2015, 1, 2), None, ("2015-01-02", "2024-12-30"), 41)
    s.flush()
    conf = cfg(["PAPR3"], "2023-01-02", "2025-12-30", price_adjustment="cash_income")
    d = MarketDataService(s, ProviderRegistry([]), today=TODAY)
    acct = paper.create_account(s, "reused", conf)
    assert paper.advance(s, acct.id, date(2024, 6, 28), d)["status"] == "advanced"
    new = ins.replace_listing(s, old, effective=date(2025, 1, 2), new_isin="BRPAPRACN002", source=SRC)
    repo.upsert_bars(s, new.id, "1d", w.prov.id, _bars("2025-01-02", "2025-12-30", seed=42))
    s.flush()
    assert paper.advance(s, acct.id, date(2024, 12, 31), d)["status"] == "advanced"     # before the hand-over
    last = s.get(PaperAccount, acct.id).last_bar
    with pytest.raises(AmbiguousSymbolError, match=r"'PAPR3' is ambiguous in \[2023-01-02, 2025-06-30\]"):
        paper.advance(s, acct.id, date(2025, 6, 30), d)
    assert s.get(PaperAccount, acct.id).last_bar == last                              # the account is stuck
    with pytest.raises(AmbiguousSymbolError):          # a new account over the same window cannot even be created
        paper.create_account(s, "again", conf)


# --- 8. membership by LISTING (H2; was the KNOWN GAP "membership by the current ticker") ----------------------------

def test_membership_rows_are_keyed_by_the_current_ticker(world):
    """H2 (name kept; was KNOWN GAP). Format >= 5: ``membership_rows`` returns the listing (``asset_id``) and the
    universe matches it to the CANDIDATE that names that listing - a former ticker (IDX3, renamed IDY3 in 2021) and
    TICKER:MIC (XYZ:BVMF) now match their own membership rows, as a plain ticker (GONE3) does. A candidate asked by
    its current ticker (IDY3) is still not an instrument of a pre-2021 window (unresolved)."""
    w = world
    s = w.s
    import_membership(s, "RENSET", b"symbol,start_date,end_date\nIDX3,2014-01-02,2016-12-30\n"
                                   b"GONE3,2014-01-02,2016-12-30\nXYZ:BVMF,2015-01-02,2016-12-30\n",
                      "index (synthetic)")
    uni = {"type": "membership", "membership_set": "RENSET", "rebalance": "M"}
    out = runner(s).run(cfg(["IDX3", "GONE3", "XYZ:BVMF"], "2015-01-05", "2016-12-30", portfolio=EQ_M,
                            universe=uni), persist=False)
    assert listing_ids(out) == {"IDX3": w.xy.id, "GONE3": w.gone.id, "XYZ:BVMF": w.xb.id}
    sel = {d: m for d, m in members(out).items() if d >= "2015-02-01"}
    assert sel and all(m == ["GONE3", "IDX3", "XYZ:BVMF"] for m in sel.values()), sel
    assert not [x for x in out.backtest.warnings if x["code"] == "universe_members_not_candidates"]
    out = runner(s).run(cfg(["IDY3", "GONE3"], "2015-01-05", "2016-12-30", portfolio=EQ_M, universe=uni),
                        persist=False)
    assert set(out.backtest.data_snapshot["universe"]["unresolved_candidates"]) == {"IDY3"}
    assert out.backtest.data_snapshot["universe"]["survivorship"]["unresolved_candidates"] == ["IDY3"]


def test_membership_row_spanning_a_change_of_carrier_is_rejected(world):
    """H2 contamination: "REUS3 from 2019-06 (open)" with A until 2018 and B from 2022 overlaps only B but starts
    before B took the ticker - rejected with the row period and every carrier's validity, never cut or assigned."""
    from sqlalchemy import func

    from lmf_quant.core.errors import ValidationError
    from lmf_quant.database.models import UniverseMembership

    w = world
    s = w.s
    with pytest.raises(ValidationError, match=r"row period \[2019-06-03, .*\] is not inside the validity of one "
                                              r"carrier") as exc:
        import_membership(s, "CONTAM", b"symbol,start_date,end_date\nREUS3,2019-06-03,\n", "x")
    msg = str(exc.value)
    assert f"listing {w.a.id} REUS3:BVMF [2010-01-04, 2018-12-28]" in msg
    assert f"listing {w.b.id} REUS3:BVMF [2022-01-03, open]" in msg
    with pytest.raises(ValidationError, match="not inside the validity"):     # ends after A gave the ticker up
        import_membership(s, "CONTAM", b"symbol,start_date,end_date\nREUS3,2017-01-02,2019-12-30\n", "x")
    assert s.scalar(select(func.count()).select_from(UniverseMembership)
                    .where(UniverseMembership.set_code == "CONTAM")) == 0
    # split at the hand-over: accepted, each row on its carrier
    import_membership(s, "CONTAM", b"symbol,start_date,end_date\nREUS3,2017-01-02,2018-12-28\n"
                                   b"REUS3,2022-01-03,\n", "x")
    rows = s.scalars(select(UniverseMembership).where(UniverseMembership.set_code == "CONTAM")
                     .order_by(UniverseMembership.start_date)).all()
    assert [r.asset_id for r in rows] == [w.a.id, w.b.id]
