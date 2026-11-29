"""Audit tests of the MEDIUM-1 fix (B4.1.0b corrective round, independent audit). ``test_CHK_*`` check the fix (they pass
when it holds); ``test_REG_*`` are regressions of audit findings that were fixed (LOW-A, LOW-C, LOW-E by INGESTION, LOW-D
by JOBS: they pass when the fix holds); the remaining ``test_AUD_*`` PASS while an accepted / documented finding still
holds (LOW-B: write-first sync callers download in their own transaction; INFO-1). Every provider is a FAKE, every ticker /
series SYNTHETIC."""

from __future__ import annotations

import json
import logging
import time
from datetime import date, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import sessionmaker

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.data import ingest_lock as il
from lmf_quant.data import service as service_mod
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import (
    Asset,
    AssetSource,
    DataIngestion,
    DataQualityReport,
    DataSeries,
    Job,
    SeriesObservation,
    SeriesRevision,
)
from tests.integration.test_b410b_ingestion import TODAY, _cfg, settings_with
from tests.integration.test_b410c_ingestion import FakeSeries, SWorld, _api_engine, _store, probe

pytestmark = pytest.mark.integration

PRE_ENSURE_SERIES = 'def ensure_series(self, code: str, start: date, end: date) -> dict:\n    """Download the uncovered part of [start, end]. Coverage is recorded only up to the last\n    observation actually published, so late publications (monthly/quarterly indicators) are\n    fetched again later instead of leaving a permanent hole. Future-dated observations\n    (e.g. the Selic target) are dropped and the drop is recorded as a transformation."""\n    row = self.data_series(code)\n    provider = self.registry.get(row.provider_code)\n    end = min(end, self.today - timedelta(days=1))\n    summary = {"series": row.code, "downloaded": [], "rows": 0, "revisions": 0, "future_dropped": 0}\n    if end < start:\n        return summary\n    covered = repo.covered_ranges(self.session, data_series_id=row.id, frequency=row.frequency)\n    grace = SERIES_GRACE_DAYS.get(row.frequency, 10)\n    for g_start, g_end in missing_ranges(start, end, covered):\n        try:\n            obs = provider.fetch_series(row.source_id, g_start, g_end)\n        except ProviderError as exc:\n            if row.last_observation is None or g_start <= row.last_observation:\n                raise                  # a hole inside the history: no result without it\n            # only the tail after the stored history failed: the stored data stay usable and\n            # the caller sees the real last observation (coverage warnings), nothing is filled\n            log.warning("series update failed, stored data used", extra={\n                "series": row.code, "gap": f"{g_start}..{g_end}", "error": str(exc)})\n            summary["update_failed"] = f"{g_start}..{g_end}: {exc}"\n            continue\n        retrieved = datetime.now(UTC)\n        # provenance exposed by the provider (same attrs convention as the bars path: ``provider_note``,\n        # ``provider_lineage``), read before any filtering; persisted whole (``transformation`` is TEXT)\n        provider_note = obs.attrs.get("provider_note")\n        provider_lineage = obs.attrs.get("provider_lineage")\n        notes = []\n        future = obs.index.date > self.today if len(obs) else []\n        n_future = int(sum(future))\n        if n_future:\n            obs = obs[~future]\n            notes.append(f"future-dated observations dropped: {n_future}")\n        settled = g_end < self.today - timedelta(days=grace)  # nothing more can be published\n        if len(obs):\n            cover_end = g_end if settled else min(g_end, obs.index[-1].date())\n        else:\n            cover_end = g_end if settled else None\n        ingestion = DataIngestion(\n            data_series_id=row.id, provider_code=provider.code, source_id=row.source_id,\n            frequency=row.frequency, requested_start=g_start,\n            requested_end=cover_end if cover_end is not None else g_start,\n            rows=len(obs), status="success" if cover_end is not None and cover_end >= g_start else "partial",\n            transformation="; ".join(filter(None, [\n                *notes, provider_note,\n                (f"provider_lineage={json.dumps(provider_lineage, sort_keys=True, separators=(\',\', \':\'))}"\n                 if provider_lineage else None),\n            ])) or None, finished_at=retrieved,\n        )\n        self.session.add(ingestion)\n        self.session.flush()\n        written, revisions = repo.upsert_series_observations(self.session, row.id, obs, retrieved, ingestion.id)\n        summary["downloaded"].append((g_start.isoformat(), g_end.isoformat()))\n        summary["rows"] += written\n        summary["revisions"] += revisions\n        summary["future_dropped"] += n_future\n        if len(obs):\n            first, last = obs.index[0].date(), obs.index[-1].date()\n            row.first_observation = min(row.first_observation or first, first)\n            row.last_observation = max(row.last_observation or last, last)\n        row.last_retrieved_at = retrieved\n    self.session.flush()\n    return summary\n'

HASHES_BEFORE = {
 "BREAKOUT": {
  "components": "c8a599c49cdb6ab4aea0a4754b57db1b3d389b300995a2a8b4e45bfe81fd94a9",
  "implementation_hash": "427726389654271f7809ec1f017f3c8491151a3c67d108b7c6996e16200a7ae8",
  "source_hash": "80f974a47f465685d4fbe475e8132949164c902173ff4ec0d274a1f851117bf6",
  "version": "1.0.0"
 },
 "BUY_AND_HOLD": {
  "components": "d4151be086073dec65aee7659004edac8be4b82135ba1dcd2d76eca41fa2cc17",
  "implementation_hash": "bbe75a55884033b85d59adc755f8a6efd37de234746be847898c471067d4a038",
  "source_hash": "62ef1ff7055857e1b463c6afc6f2cc5225b2ea4ac214ee233c050be0a5d30ac1",
  "version": "1.0.0"
 },
 "DUAL_MOMENTUM": {
  "components": "377eba81a9c1eaa7ac6868a90d43c51a97b2a3d647eee3285dc4649ca886f84e",
  "implementation_hash": "e6e4e79bab09ea6262f63b473808494a3b328601ebbfce226ed66a996a442c4c",
  "source_hash": "5ec8f7d18a95fb1eb21be2c9c82eae026016692d98797412fce082a15c087193",
  "version": "1.0.0"
 },
 "FUNDAMENTAL_FILTER": {
  "components": "3fbe6d68988944f2b7dd5692992d61e7358cbb8e102fcf6f3fe404e1a1d94bc1",
  "implementation_hash": "302fbfbb0b36d3db48d2865638b0f39792d87a3aa4d4841cc0e51b849f6ff791",
  "source_hash": "06315c822e6a4edaf29f91654de9e577a09cc04962c10106edadd49cb7ec31e2",
  "version": "1.0.0"
 },
 "MEAN_REVERSION": {
  "components": "8668ff2c6aac24cd0867c9a3feacdd9f39e0dbd31cbdaa78042d92d47cd93c01",
  "implementation_hash": "68d201b224aaae4ea17a2506821b18c9976628e8f2a6707b8e3f86d2627014ad",
  "source_hash": "9e9441168465da600b35097b11f097075804ee14ec44832103ad20567561014a",
  "version": "1.0.0"
 },
 "MOMENTUM": {
  "components": "8009a1fe45cbbe07a8de721555c7eacc70c4d5b8cdb569193e056eaee3163b27",
  "implementation_hash": "f1fe1e3faf9cc75cc6b3bf8599a403122ba79b44241dfc3ac23660a8c892e7ed",
  "source_hash": "168a46159a694842087a2cb36f656f64d24ad6766be975f8e17f85c0ba6f4219",
  "version": "1.0.0"
 },
 "RSI": {
  "components": "4a5a846e2e44e82a2ca1b05cfcb0571efb085884d62d07b65f4f2780344dd67b",
  "implementation_hash": "977c4ceb2e4a8c8fd7af74f9f8508e930feeb16d0b71b4f763114940792b76dd",
  "source_hash": "a54fca8fbd2d067d372907294b0b1baf57712727658b488c75d017053ed25fe4",
  "version": "1.0.0"
 },
 "SMA_CROSSOVER": {
  "components": "8090e19267314b91def001e4366ddbd5fb33e8683de4b529732497cfac840e7a",
  "implementation_hash": "24a8945e144c9c0e6ebe347e92371f06cf9d06dc678be11a7ddf309922a661d0",
  "source_hash": "4c5845ac40add9ae3aeac09d00186b2022f670b7ea93c7ee554bf4bfa607947c",
  "version": "1.0.0"
 },
 "VOL_TARGET": {
  "components": "ef95071b8cfde0d16695d6a4e230566d1e421fd71345d2ede91e44dd4f7d6bf5",
  "implementation_hash": "a6326948acc188c47e6885af2716e9977f0352c006107563eb6f98283079b4d4",
  "source_hash": "23866d9642aabcad7765bd83c6ed9b2df1f2010554933edab9b41ef45c0fd521",
  "version": "1.0.0"
 }
}


@pytest.fixture
def w(db_engine):
    world = SWorld(db_engine)
    yield world
    world.cleanup()


def _pre_fn():
    ns = dict(vars(service_mod))
    exec(PRE_ENSURE_SERIES, ns)          # the pre-round body, run in the service module namespace
    return ns["ensure_series"]


# ------------------------------------------------------------------------------------------- identity (no DB needed)

def test_CHK_strategy_identity_hashes_equal_the_pre_round_snapshot():
    import hashlib

    from lmf_quant.strategies.identity import implementation_identity
    from lmf_quant.strategies.registry import all_strategies

    out = {}
    for cls in sorted(all_strategies(), key=lambda c: c.code):
        if cls.code not in HASHES_BEFORE:       # B4.1.3a: RULE_BUILDER (10th strategy) has its own pins
            continue
        i = implementation_identity(cls)
        out[cls.code] = {"version": i["version"], "implementation_hash": i["implementation_hash"],
                         "source_hash": i["source_hash"],
                         "components": hashlib.sha256(json.dumps(i["components"], sort_keys=True,
                                                                 default=str).encode()).hexdigest()}
    assert out == HASHES_BEFORE


# ------------------------------------------------------------------------------------------- ensure_series equivalence

def _state(w, sid):
    with w.factory() as s:
        obs = [(r.date, round(r.value, 12), r.period_end) for r in s.scalars(
            select(SeriesObservation).where(SeriesObservation.series_id == sid).order_by(SeriesObservation.date))]
        rev = [(r.date, round(r.old_value, 12), round(r.new_value, 12)) for r in s.scalars(
            select(SeriesRevision).where(SeriesRevision.series_id == sid).order_by(SeriesRevision.date))]
        ing = [(r.requested_start, r.requested_end, r.rows, r.status, r.transformation, r.frequency) for r in s.scalars(
            select(DataIngestion).where(DataIngestion.data_series_id == sid).order_by(DataIngestion.requested_start,
                                                                                      DataIngestion.id))]
        row = s.get(DataSeries, sid)
        return {"obs": obs, "rev": rev, "ing": ing, "first": row.first_observation, "last": row.last_observation,
                "retrieved_set": row.last_retrieved_at is not None}


def _norm(summary):
    out = {k: v for k, v in summary.items() if k not in ("series", "update_failed")}
    out["update_failed"] = "update_failed" in summary
    return out


def _scenario(w, code, sid, fake, call):
    """Same steps on one series: two stored blocks, a coverage hole over stored observations (revisions), then a wide
    request with 2 inner gaps + an unsettled tail; then a future-dated tail. ``call(svc, code, a, b)``."""
    res = []
    with w.factory() as s:
        svc = w.svc(s)
        res.append(call(svc, code, date(2024, 3, 1), date(2024, 4, 30)))
        res.append(call(svc, code, date(2024, 7, 1), date(2024, 8, 30)))
        s.commit()
    with w.factory() as s:                 # drop the coverage of April (observations stay): re-fetched -> revisions
        s.execute(delete(DataIngestion).where(DataIngestion.data_series_id == sid,
                                              DataIngestion.requested_start == date(2024, 3, 1)))
        s.add(DataIngestion(data_series_id=sid, provider_code=fake.code, source_id=code, frequency="D",
                            requested_start=date(2024, 3, 1), requested_end=date(2024, 3, 29), rows=0,
                            status="success"))
        s.commit()
    fake.value = lambda i: 0.05 + (i % 3) * 0.001          # every re-fetched value differs
    fake.last = date(2024, 12, 20)                           # unsettled tail: coverage ends at the last observation
    with w.factory() as s:
        res.append(call(w.svc(s), code, date(2024, 1, 2), date(2024, 12, 31)))
        s.commit()
    fake.last = None
    orig = fake.fetch_series
    fake.fetch_series = lambda sid_, a, b: orig(sid_, a, b + timedelta(days=6))      # future-dated rows
    try:
        with w.factory() as s:
            svc = MarketDataService(s, ProviderRegistry(list(w.fakes)), today=date(2025, 1, 2))
            res.append(call(svc, code, date(2024, 12, 2), date(2025, 1, 1)))
            s.commit()
    finally:
        fake.fetch_series = orig
    return [_norm(r) for r in res]


def _strip(st, code):
    st = dict(st)
    st["ing"] = [x[:4] + ((x[4] or "").replace(code, "C"),) + x[5:] for x in st["ing"]]
    return st


def test_CHK_ensure_series_end_state_equals_the_pre_round_code(w):
    """Coverage rows (start, end, rows, status, lineage), observations, revisions, first/last observation and the
    summaries: pre-round body (caller's transaction) == new isolated path, on the same synthetic provider answers."""
    fp = FakeSeries(f"fqp{w.tag}".lower(), lambda i: 0.04)
    fn = FakeSeries(f"fqn{w.tag}".lower(), lambda i: 0.04)
    sp_id = w.add_series(fp, f"XEQ{w.tag}P", "percent_per_business_day")
    sn_id = w.add_series(fn, f"XEQ{w.tag}N", "percent_per_business_day")
    pre = _pre_fn()
    r_pre = _scenario(w, f"XEQ{w.tag}P", sp_id, fp, lambda svc, c, a, b: pre(svc, c, a, b))
    r_new = _scenario(w, f"XEQ{w.tag}N", sn_id, fn, lambda svc, c, a, b: svc.ensure_series(c, a, b))
    assert r_pre == r_new
    sp, sn = _strip(_state(w, sp_id), fp.code), _strip(_state(w, sn_id), fn.code)
    assert sp == sn
    assert sn["rev"], "the scenario must produce revisions"
    assert len(fp.calls) == len(fn.calls)


def test_CHK_ensure_series_tail_failure_equals_the_pre_round_code(w):
    fp = FakeSeries(f"ftp{w.tag}".lower(), lambda i: 0.04)
    fn = FakeSeries(f"ftn{w.tag}".lower(), lambda i: 0.04)
    sp_id = w.add_series(fp, f"XTF{w.tag}P", "percent_per_business_day")
    sn_id = w.add_series(fn, f"XTF{w.tag}N", "percent_per_business_day")
    pre = _pre_fn()
    out = []
    for fake, code, call in ((fp, f"XTF{w.tag}P", lambda svc, c, a, b: pre(svc, c, a, b)),
                             (fn, f"XTF{w.tag}N", lambda svc, c, a, b: svc.ensure_series(c, a, b))):
        with w.factory() as s:
            svc = w.svc(s)
            call(svc, code, date(2024, 3, 1), date(2024, 4, 30))
            s.commit()
        fake.fail_on = len(fake.calls) + 2             # gaps: [Jan..Feb] ok, tail [May..Oct] fails
        with w.factory() as s:
            out.append(_norm(call(w.svc(s), code, date(2024, 1, 2), date(2024, 10, 31))))
            s.commit()
    assert out[0] == out[1] and out[1]["update_failed"]
    sp, sn = _state(w, sp_id), _state(w, sn_id)
    left = (sp["obs"], sp["first"], sp["last"], [x[:4] for x in sp["ing"]])
    right = (sn["obs"], sn["first"], sn["last"], [x[:4] for x in sn["ing"]])
    assert left == right


# ------------------------------------------------------------------------------------------- on-demand primary source row

def test_CHK_persisted_run_benchmark_listing_without_primary_source_row_runs_isolated(w):
    """A benchmark listing with NO asset_sources row (older listing / CSV import): ``_repo_sources`` creates it on a short
    session of its own; the slow first download after the load still runs with nobody idle in transaction."""
    out: dict = {}
    sto = w.provider("sto")
    _store(w, sto, f"STO{w.tag}")
    key = {}
    slow = w.provider("nps", delay=3.0, hook=probe(w, out, lambda: key["lock"]))
    with w.factory() as s:
        a = Asset(symbol=f"NPS{w.tag}", asset_class="equity", currency="BRL", exchange="BVMF",
                  provider_id=slow.row_id, provider_symbol=f"NPS{w.tag}", metadata_={})
        s.add(a)
        s.commit()
        w.assets.append(a.id)
        key["lock"] = (il.INGEST_LOCK_NS, a.id)
    with w.factory() as s:
        BacktestRunner(s, w.svc(s)).run(_cfg([f"STO{w.tag}"]), persist=False)
        s.rollback()
    cfg = BacktestConfig.model_validate({**_cfg([f"STO{w.tag}"]).model_dump(), "benchmark": f"NPS{w.tag}"})
    eng = _api_engine(w)
    try:
        f = sessionmaker(bind=eng, expire_on_commit=False)
        with f() as s:
            svc = w.svc(s)
            BacktestRunner(s, svc).run(cfg, persist=True)
            s.commit()
    finally:
        eng.dispose()
    assert slow.calls and out["idle"] and all(n == 0 for n in out["idle"]), out
    assert svc.__dict__.get("caller_transaction_downloads") is None
    with w.factory() as s:
        n = s.scalar(select(func.count()).select_from(AssetSource).where(AssetSource.asset_id == key["lock"][1],
                                                                          AssetSource.role == "primary"))
    assert n == 1


# ------------------------------------------------------------------------------------------- a caller holding a row lock

def test_AUD_a_caller_holding_a_row_lock_downloads_series_inside_its_transaction(w):
    """``services.paper.advance`` (sync POST /paper/accounts/{id}/advance) reads the account FOR UPDATE and then loads the
    run (``BacktestRunner.prepare``): a row lock assigns a transaction id, so ``_release_caller_transaction`` refuses and
    every download of the advance runs inside the request transaction (provider call included, no series lock). Same
    mechanism reproduced here with a FOR UPDATE read of an unrelated row before ``ensure_series``."""
    out: dict = {}
    sid = [None]
    fake = FakeSeries(f"fru{w.tag}".lower(), lambda i: 0.04, hook=probe(w, out, lambda: (il.INGEST_SERIES_NS, sid[0])))
    sid[0] = w.add_series(fake, f"XFU{w.tag}", "percent_per_business_day")
    other = w.add_series(FakeSeries(f"fro{w.tag}".lower()), f"XFO{w.tag}", "percent_per_business_day")
    with w.factory() as s:
        s.scalar(select(DataSeries).where(DataSeries.id == other).with_for_update())     # like paper._get(lock=True)
        svc = w.svc(s)
        svc.ensure_series(f"XFU{w.tag}", date(2024, 1, 2), date(2024, 3, 28))
        s.commit()
    assert svc.__dict__.get("caller_transaction_downloads") == [("series", f"XFU{w.tag}")]
    assert out["xact"] == [1]                 # the caller: idle in transaction WITH a transaction id during the fetch
    assert out["holders"] == [[]]             # and no series lock held


# ------------------------------------------------------------------------------------------- remark: cancel not propagated

def _real_mark_indexed_until_its_index_download(monkeypatch, code):
    """The REAL ``marking.mark_indexed`` with its instrument lookup stubbed: it builds its own data service and asks
    for the index series ``code`` (issue 2024-01-02, maturity 2025-07-01, CDI)."""
    from lmf_quant.fixed_income import marking

    terms = SimpleNamespace(metadata_={}, issue_date=date(2024, 1, 2), maturity_date=date(2025, 7, 1), face_value=1000.0)
    monkeypatch.setattr(marking.fi, "load", lambda session, symbol: (None, terms, None))
    monkeypatch.setattr(marking.syn.IndexedTerms, "from_metadata", classmethod(
        lambda cls, *a, **k: SimpleNamespace(indexer="CDI", issue=date(2024, 1, 2), maturity=date(2025, 7, 1))))
    monkeypatch.setitem(marking.syn.INDEX_SERIES, "CDI", code)


def test_REG_remark_index_download_honours_the_cancel_and_the_stage_hook(w, monkeypatch):
    """Regression (audit LOW-A, fixed): ``_remark_isolated`` hands the caller's ``cancel_check`` / ``stage_hook`` to
    ``mark_indexed``, whose own data service passes them to the index download: with the index series being ingested
    elsewhere (its lock held), a cancelled job stops at once with ``JobCancelled`` (not after the whole lock limit, not
    swallowed as "re-mark failed"), the listing lock is released, nothing is stored; the download reports its stage."""
    from lmf_quant.core.errors import JobCancelled

    settings_with(monkeypatch, ingest_lock_wait_seconds=5.0, ingest_lock_poll_seconds=0.1)
    fake = FakeSeries(f"frm{w.tag}".lower(), lambda i: 0.04)
    sid = w.add_series(fake, f"XRM{w.tag}", "percent_per_business_day")
    aid = w.asset(w.provider("rml"), f"RML{w.tag}")
    reg = ProviderRegistry(list(w.fakes))
    monkeypatch.setattr(service_mod, "default_registry", lambda: reg)
    _real_mark_indexed_until_its_index_download(monkeypatch, f"XRM{w.tag}")
    stages: list = []
    with il.series_lock(w.engine, sid, wait_s=1.0):                   # another ingestion of the index series
        with w.factory() as s:
            svc = w.svc(s)
            svc.cancel_check = lambda: True                           # the job was cancelled
            svc.stage_hook = lambda st, info: stages.append((st, info["kind"], info["label"]))
            iso = svc._isolation(s.get(Asset, aid))
            t0 = time.monotonic()
            with pytest.raises(JobCancelled):
                svc._remark_isolated(iso, s.get(Asset, aid), date(2024, 12, 30))
            waited = time.monotonic() - t0
    assert waited < 2.0 and fake.calls == [] and w.obs(sid) == 0
    assert stages == [("planning", "series", f"XRM{w.tag}")]          # reported before the lock wait
    assert il.holder_pids(w.engine, aid) == []


def test_REG_remark_lock_timeout_propagates_and_stores_nothing(w, monkeypatch, caplog):
    """Regression (audit LOW-A, fixed): a lock wait beyond the limit inside the re-mark (another ingestion of the index
    series) propagates ``OperationTimeoutError`` like ``ensure_bars`` - it is no longer swallowed as "re-mark failed"
    (the run would go on with marks that depend on a concurrent ingestion)."""
    from lmf_quant.core.errors import OperationTimeoutError

    settings_with(monkeypatch, ingest_lock_wait_seconds=0.6, ingest_lock_poll_seconds=0.1)
    fake = FakeSeries(f"frt{w.tag}".lower(), lambda i: 0.04)
    sid = w.add_series(fake, f"XRT{w.tag}", "percent_per_business_day")
    aid = w.asset(w.provider("rmt"), f"RMT{w.tag}")
    reg = ProviderRegistry(list(w.fakes))
    monkeypatch.setattr(service_mod, "default_registry", lambda: reg)
    _real_mark_indexed_until_its_index_download(monkeypatch, f"XRT{w.tag}")
    caplog.set_level(logging.WARNING)
    with il.series_lock(w.engine, sid, wait_s=1.0):
        with w.factory() as s:
            svc = w.svc(s)
            with pytest.raises(OperationTimeoutError):
                svc._remark_isolated(svc._isolation(s.get(Asset, aid)), s.get(Asset, aid), date(2024, 12, 30))
    assert fake.calls == [] and w.obs(sid) == 0
    assert not any("synthetic re-mark failed" in r.getMessage() for r in caplog.records)
    assert il.holder_pids(w.engine, aid) == []


# ------------------------------------------------------------------------------------------- jobs: progress(None), stages

def test_CHK_job_progress_none_keeps_the_stored_fraction_on_postgres(w):
    from lmf_quant.jobs.queue import JobContext

    with w.factory() as s:
        j = Job(kind="backtest", params={}, progress=0.4, message="x")
        s.add(j)
        s.commit()
        jid = j.id
    try:
        ctx = JobContext(jid, w.factory)
        ctx.progress(None, "fetching: series XYZ", force=True)
        with w.factory() as s:
            row = s.get(Job, jid)
            assert row.progress == pytest.approx(0.4) and row.message == "fetching: series XYZ"
    finally:
        with w.factory() as s:
            s.execute(delete(Job).where(Job.id == jid))
            s.commit()


def test_REG_job_stage_returns_to_running_after_a_post_engine_download(w, monkeypatch):
    """Regression (audit LOW-D, fixed by the JOBS agent): the risk-free / benchmark downloads happen AFTER the engine; the
    job reports their stages and then the stage returns to "running" (it no longer stays at "persisting: series ...")."""
    from lmf_quant.jobs.backtest_job import job_stage, run_backtest_job

    sto = w.provider("jst")
    _store(w, sto, f"JST{w.tag}")
    rf = FakeSeries(f"fjs{w.tag}".lower(), lambda i: 0.04)
    w.add_series(rf, f"XJS{w.tag}", "percent_per_business_day")
    monkeypatch.setattr(service_mod, "default_registry", lambda: ProviderRegistry(list(w.fakes)))
    monkeypatch.setattr(service_mod, "_today", lambda: TODAY)
    msgs: list = []
    ctx = SimpleNamespace(cancelled=lambda fresh=False: False, progress=lambda f, m=None, force=False: msgs.append(m))
    cfg = BacktestConfig.model_validate({**_cfg([f"JST{w.tag}"]).model_dump(), "risk_free": f"XJS{w.tag}"})
    with w.factory() as s:
        run_backtest_job(s, cfg.model_dump(mode="json"), ctx)
    i_run = msgs.index("running the engine")
    i_plan = msgs.index(f"planning: series XJS{w.tag}")
    assert i_run < i_plan, msgs
    assert job_stage("backtest", "running", msgs[-1])["stage"] == "running", msgs


# ------------------------------------------------------------------------------------------- DQ created_at moves

def test_AUD_quality_rows_created_at_is_now_the_last_transaction_not_the_load(w):
    """Informational: ``data_quality_reports.created_at`` (server ``now()`` = transaction start) is now the start of the
    run LAST transaction (after its last download), no longer the load. ``/meta`` picks the latest report by it."""
    sto = w.provider("dqc")
    _store(w, sto, f"DQC{w.tag}")
    stamp = {}

    def hook(*_a):
        with w.engine.connect() as c:
            stamp["fetch"] = c.scalar(text("SELECT clock_timestamp()"))
    rf = FakeSeries(f"fdq{w.tag}".lower(), lambda i: 0.04, delay=1.0, hook=hook)
    w.add_series(rf, f"XDQ{w.tag}", "percent_per_business_day")
    cfg = BacktestConfig.model_validate({**_cfg([f"DQC{w.tag}"]).model_dump(), "risk_free": f"XDQ{w.tag}"})
    with w.factory() as s:
        BacktestRunner(s, w.svc(s)).run(cfg, persist=True)
        s.commit()
    with w.factory() as s:
        created = s.scalar(select(DataQualityReport.created_at).where(DataQualityReport.asset_id == w.assets[0]))
    assert created > stamp["fetch"]


# ------------------------------------------------------------------------------------------- every category in ONE run

def test_CHK_one_persisted_run_with_every_post_load_download_category_has_no_fallback(w):
    """FX series (USD listing), risk-free series, series benchmark, an extra-benchmark listing WITHOUT a primary source
    row and a risk-factor listing - all first downloads of 2.5 s in ONE persisted run under a 2 s API idle limit."""
    from tests.integration.test_b410c_ingestion import IDLE_SQL, XACT_SQL

    seen: dict = {"idle": [], "xact": []}

    def hook(*_a):
        with w.engine.connect() as mon:
            seen["idle"].append(mon.scalar(text(IDLE_SQL)))
            seen["xact"].append(mon.scalar(text(XACT_SQL)))
    sto = w.provider("sto")
    _store(w, sto, f"STO{w.tag}")
    _store(w, w.provider("usa"), f"USA{w.tag}", exchange="XNYS", currency="USD")
    w.add_series(FakeSeries(f"fcx{w.tag}".lower(), lambda i: 5.0 + (i % 7) * 0.01, delay=2.5, hook=hook),
                 "USDBRL_PTAX", "BRL_per_USD")
    w.add_series(FakeSeries(f"fcr{w.tag}".lower(), lambda i: 0.04, delay=2.5, hook=hook), f"XCR{w.tag}",
                 "percent_per_business_day")
    w.add_series(FakeSeries(f"fcb{w.tag}".lower(), lambda i: 100 + i * 0.01, delay=2.5, hook=hook), f"XCB{w.tag}",
                 "index")
    slow = w.provider("cxl", delay=2.5, hook=lambda *a: hook())
    with w.factory() as s:
        a = Asset(symbol=f"NPX{w.tag}", asset_class="equity", currency="BRL", exchange="BVMF",
                  provider_id=slow.row_id, provider_symbol=f"NPX{w.tag}", metadata_={})
        s.add(a)
        s.commit()
        w.assets.append(a.id)
    w.asset(slow, f"FAC{w.tag}")
    for wcfg in (_cfg([f"STO{w.tag}"]),
                 BacktestConfig.model_validate({**_cfg([f"USA{w.tag}"]).model_dump(), "currency": "USD"})):
        with w.factory() as s:
            BacktestRunner(s, w.svc(s)).run(wcfg, persist=False)
            s.rollback()
    cfg = BacktestConfig.model_validate({**_cfg([f"STO{w.tag}", f"USA{w.tag}"]).model_dump(),
                                         "risk_free": f"XCR{w.tag}", "benchmark": f"XCB{w.tag}",
                                         "extra_benchmarks": [f"NPX{w.tag}"], "risk": {"factors": [f"FAC{w.tag}"]}})
    eng = _api_engine(w)
    try:
        f = sessionmaker(bind=eng, expire_on_commit=False)
        with f() as s:
            svc = w.svc(s)
            res = BacktestRunner(s, svc).run(cfg, persist=True)
            s.commit()
    finally:
        eng.dispose()
    assert res.backtest.id is not None
    assert len(seen["idle"]) >= 5, seen
    assert all(n == 0 for n in seen["idle"]) and all(n == 0 for n in seen["xact"]), seen
    assert svc.__dict__.get("caller_transaction_downloads") is None
    with w.factory() as s:
        assert s.scalar(select(func.count()).select_from(DataQualityReport).where(
            DataQualityReport.asset_id.in_(w.assets[:2]))) == 2


# ------------------------------------------------------------------------------------------- provider throttles

def test_REG_db_throttle_of_cn_twse_coinbase_is_not_idle_in_transaction_during_the_provider_call(w):
    """Regression (audit LOW-C, fixed): ``PgAdvisoryThrottle`` (CN portals, TWSE OpenAPI, Coinbase) holds its session-level
    ``pg_advisory_lock`` on an AUTOCOMMIT connection: during the provider request no backend is idle in transaction, the
    lock is held, and it is released at the end."""
    from lmf_quant.data.providers.cn_portal import PgAdvisoryThrottle

    key = 0x4C4D46AAAA
    th = PgAdvisoryThrottle(0.0, engine_factory=lambda: w.engine, key=key, label="audit")
    lock_sql = text("SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND granted AND objsubid = 1 "
                    "AND ((classid::bigint << 32) | objid::bigint) = :k")
    with th:                                   # the provider request runs here
        with w.engine.connect() as mon:
            idle = mon.scalar(text("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND "
                                   "state LIKE 'idle in transaction%'"))
            held = mon.scalar(lock_sql, {"k": key})
    assert idle == 0 and held == 1
    with w.engine.connect() as mon:
        assert mon.scalar(lock_sql, {"k": key}) == 0


# ------------------------------------------------------------------------------------------- lineage timestamps

def test_REG_isolated_series_coverage_rows_start_before_they_finish(w):
    """Regression (audit LOW-E, fixed): a coverage row of an isolated series ingestion records ``started_at`` = the start
    of its gap's fetch and ``finished_at`` = its answer, so started_at <= finished_at (the fetch lies between them)."""
    fake = FakeSeries(f"fts{w.tag}".lower(), lambda i: 0.04, delay=0.5)
    sid = w.add_series(fake, f"XTS{w.tag}", "percent_per_business_day")
    with w.factory() as s:
        w.svc(s).ensure_series(f"XTS{w.tag}", date(2024, 3, 1), date(2024, 3, 28))     # stored middle: two gaps below
        s.commit()
    with w.factory() as s:
        w.svc(s).ensure_series(f"XTS{w.tag}", date(2024, 1, 2), date(2024, 6, 28))
        s.commit()
    with w.factory() as s:
        rows = list(s.execute(select(DataIngestion.started_at, DataIngestion.finished_at).where(
            DataIngestion.data_series_id == sid).order_by(DataIngestion.requested_start)))
    assert len(rows) == 3 and all(st <= fin for st, fin in rows), rows
    assert all((fin - st).total_seconds() >= 0.45 for st, fin in rows), rows
