"""B4.1.0b corrective round (review MEDIUM-1): no transaction of a backtest run stays open over the network.

* A persisted run keeps its data-quality rows in the data service until ``_persist`` (``MarketDataService.defer_quality``):
  its session holds no write before the last download, so every download AFTER the load - benchmark / extra benchmark
  listings and series, FX series of a converted listing, an FX listing, continuous-future contracts, the late-entry pad,
  the risk-free series - leaves the caller's read-only transaction and runs isolated (A9 of the review was killed by the
  API idle-in-transaction limit; here it succeeds under a 1 s limit with a slower first download).
* ``ensure_series`` plans, fetches every gap with no transaction open, validates and writes ONCE on its own session under
  the series' advisory lock (its own lock class, keyed by ``data_series.id``), then refreshes the caller's series row.

Every provider is a FAKE (no network); every ticker, series and value is SYNTHETIC. These tests COMMIT (isolated ingestion
cannot run inside an outer test transaction): each one creates its own rows under a random tag and deletes them."""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import date, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import create_engine, delete, func, select, text
from sqlalchemy.orm import sessionmaker

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.errors import JobCancelled, OperationTimeoutError, ProviderError
from lmf_quant.data import ingest_lock as il
from lmf_quant.data import service as service_mod
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import (
    Asset,
    BacktestTimeseries,
    DataIngestion,
    DataQualityReport,
    DataSeries,
    FutureContract,
    SeriesObservation,
    SeriesRevision,
)
from tests.integration.test_b410b_ingestion import D1, TODAY, Fake, World, _cfg, frame, settings_with

pytestmark = pytest.mark.integration
API_IDLE_MS = 2000           # an API-like idle-in-transaction limit (live default = 600000; 2 s keeps tests short and
#                              tolerates first-use compute between two statements of the run, e.g. a new calendar)
SLOW = 3.0                   # a first download slower than the limit
IDLE_SQL = ("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
            "AND state LIKE 'idle in transaction%'")
XACT_SQL = IDLE_SQL + " AND backend_xid IS NOT NULL"


# ---------------------------------------------------------------------------------------------- fakes / world

class FakeSeries(DataProvider):
    """Deterministic business-day observations of any source id; records calls; optional hook / delay / failure /
    publication end (``last``)."""

    name = "Fake series (B4.1.0c, synthetic)"
    supports_series = True

    def __init__(self, code: str, value=lambda i: 1.0, *, delay=0.0, hook=None, fail_on=None, last=None):
        self.code, self.value, self.delay, self.hook, self.fail_on, self.last = code, value, delay, hook, fail_on, last
        self.calls: list[tuple] = []
        self._mx = threading.Lock()

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={})

    def fetch_series(self, source_id, start, end):
        with self._mx:
            self.calls.append((source_id, start, end))
            n = len(self.calls)
        if self.hook:
            self.hook(source_id, start, end, n)
        if self.delay:
            time.sleep(self.delay)
        if self.fail_on is not None and n in (self.fail_on if isinstance(self.fail_on, tuple) else (self.fail_on,)):
            raise ProviderError("synthetic series provider failure")
        hi = min(end, self.last) if self.last is not None else end
        idx = pd.bdate_range(start, hi, name="date")
        base = pd.Timestamp("2020-01-01")
        return pd.DataFrame({"value": [float(self.value((d - base).days)) for d in idx]}, index=idx)


class Late(Fake):
    """Bars only from ``first`` on (a listing that starts trading late); ``slow_before``: delay only for windows ending
    before ``first`` (the late-entry pad)."""

    def __init__(self, code, first: date, slow_before=0.0, **kw):
        super().__init__(code, **kw)
        self.first, self.slow_before = first, slow_before

    def fetch_bars(self, provider_symbol, frequency, start, end):
        if end < self.first and self.slow_before:
            if self.hook:
                self.hook(provider_symbol, start, end, len(self.calls) + 1)
            time.sleep(self.slow_before)
            self.calls.append((provider_symbol, start, end))
            return frame(start, start - pd.Timedelta(days=1))
        return super().fetch_bars(provider_symbol, frequency, max(start, self.first), end)


class SWorld(World):
    """``World`` plus data series."""

    def __init__(self, engine):
        super().__init__(engine)
        self.series: list[int] = []

    def add_series(self, fake: FakeSeries, code: str, unit: str, freq: str = "D") -> int:
        if fake not in self.fakes:
            self.fakes.append(fake)
        with self.factory() as s:
            row = DataSeries(code=code, provider_code=fake.code, source_id=code, name=code, unit=unit, frequency=freq,
                             category="rates", metadata_={})
            s.add(row)
            s.commit()
            self.series.append(row.id)
            return row.id

    def obs(self, sid) -> int:
        with self.factory() as s:
            return s.scalar(select(func.count()).select_from(SeriesObservation).where(SeriesObservation.series_id == sid))

    def coverage(self, sid) -> list:
        with self.factory() as s:
            return sorted((r.requested_start, r.requested_end, r.status) for r in s.scalars(
                select(DataIngestion).where(DataIngestion.data_series_id == sid)))

    def cleanup(self):
        with self.factory() as s:
            if self.series:
                for m in (SeriesObservation, SeriesRevision):
                    s.execute(delete(m).where(m.series_id.in_(self.series)))
                s.execute(delete(DataIngestion).where(DataIngestion.data_series_id.in_(self.series)))
                s.execute(delete(DataSeries).where(DataSeries.id.in_(self.series)))
            if self.assets:
                s.execute(delete(DataQualityReport).where(DataQualityReport.asset_id.in_(self.assets)))
                s.execute(delete(FutureContract).where(FutureContract.asset_id.in_(self.assets)))
            s.commit()
        super().cleanup()


@pytest.fixture
def w(db_engine):
    world = SWorld(db_engine)
    yield world
    world.cleanup()


def _api_engine(world, idle_ms=API_IDLE_MS):
    url = world.engine.url.render_as_string(hide_password=False)
    return create_engine(url, pool_pre_ping=True, connect_args={"options": (
        f"-c statement_timeout=0 -c lock_timeout=30000 -c idle_in_transaction_session_timeout={idle_ms}")})


def probe(world, out, lock):
    """Provider hook: at every fetch, the idle-in-transaction backends (all / with a transaction id) of the test database
    and the holders of ``lock() -> (namespace, id)``."""
    def hook(*_a):
        ns, key = lock()
        with world.engine.connect() as mon:
            out.setdefault("idle", []).append(mon.scalar(text(IDLE_SQL)))
            out.setdefault("xact", []).append(mon.scalar(text(XACT_SQL)))
        out.setdefault("holders", []).append(il.holder_pids(world.engine, key, ns))
    return hook


def _store(world, fake, symbol, **kw) -> int:
    aid = world.asset(fake, symbol, **kw)
    with world.factory() as s:
        world.svc(s).ensure_bars(s.get(Asset, aid), D1, date(2023, 6, 1), date(2024, 12, 31))
        s.commit()
    return aid


def _contracts(world, fake, root):
    """Two synthetic futures contracts of ``root`` on BVMF (BRL), served by ``fake`` (a remote provider)."""
    ids = []
    for code, month, ltd in ((f"{root}M24", date(2024, 6, 1), date(2024, 5, 20)),
                             (f"{root}F25", date(2025, 1, 1), date(2024, 12, 20))):
        aid = world.asset(fake, code)
        with world.factory() as s:
            a = s.get(Asset, aid)
            a.asset_class, a.instrument_type = "future", "COMMODITY_FUTURE"
            s.add(FutureContract(asset_id=aid, underlying=root, venue="BVMF", contract_code=code, contract_month=month,
                                 last_trade_date=ltd, expiration=ltd, multiplier=10.0, multiplier_unit="unit",
                                 settlement_type="cash", source="synthetic contract specs for tests"))
            s.commit()
        ids.append(aid)
    return ids


# ---------------------------------------------------------------------------------------------- A9 regression

CASES = ("benchmark_listing", "benchmark_series", "fx_series", "fx_listing", "contract", "late_entry_pad", "risk_free")


def _case(w, case, out):
    """(config, lock of the slow download, slow fake) of one category; the run's first asset is STORED (its quality row
    is produced before the slow download)."""
    sto = w.provider("sto")
    _store(w, sto, f"STO{w.tag}")
    base = _cfg([f"STO{w.tag}"]).model_dump()
    key: dict = {}
    lock = lambda: key["lock"]          # noqa: E731
    if case == "benchmark_listing":
        slow = w.provider("ben", delay=SLOW, hook=probe(w, out, lock))
        key["lock"] = (il.INGEST_LOCK_NS, w.asset(slow, f"BEN{w.tag}"))
        cfg = {**base, "benchmark": f"BEN{w.tag}"}
    elif case == "benchmark_series":
        slow = FakeSeries(f"fsb{w.tag}".lower(), lambda i: 100 + i * 0.01, delay=SLOW, hook=probe(w, out, lock))
        key["lock"] = (il.INGEST_SERIES_NS, w.add_series(slow, f"XIDX{w.tag}", "index"))
        cfg = {**base, "benchmark": f"XIDX{w.tag}"}
    elif case == "fx_series":           # a USD listing of the run converted to BRL in the load (after STO's quality)
        _store(w, w.provider("usa"), f"USA{w.tag}", exchange="XNYS", currency="USD")
        slow = FakeSeries(f"fsx{w.tag}".lower(), lambda i: 5.0 + (i % 7) * 0.01, delay=SLOW, hook=probe(w, out, lock))
        key["lock"] = (il.INGEST_SERIES_NS, w.add_series(slow, "USDBRL_PTAX", "BRL_per_USD"))
        cfg = {**base, "assets": [f"STO{w.tag}", f"USA{w.tag}"]}
        key["warm"] = BacktestConfig.model_validate({**_cfg([f"USA{w.tag}"]).model_dump(), "currency": "USD"})
    elif case == "fx_listing":
        slow = w.provider("fxl", delay=SLOW, hook=probe(w, out, lock))
        fid = w.asset(slow, f"FXL{w.tag}")
        with w.factory() as s:
            s.get(Asset, fid).asset_class = "fx"
            s.commit()
        key["lock"] = (il.INGEST_LOCK_NS, fid)
        cfg = {**base, "benchmark": f"STO{w.tag}", "extra_benchmarks": [f"FXL{w.tag}"]}
    elif case == "contract":
        slow = w.provider("ctr", delay=SLOW)
        ids = _contracts(w, slow, f"Z{w.tag}")
        by_symbol = {f"Z{w.tag}M24": ids[0], f"Z{w.tag}F25": ids[1]}
        hook = probe(w, out, lock)

        def per_contract(sym, *a):
            key["lock"] = (il.INGEST_LOCK_NS, by_symbol[sym])
            hook()
        slow.hook = per_contract
        cont = f"Z{w.tag}.C"
        cfg = {**base, "assets": [f"STO{w.tag}", cont],
               "continuous_futures": {cont: {"underlying": f"Z{w.tag}", "venue": "BVMF", "roll_days": 2}}}
    elif case == "late_entry_pad":
        slow = Late(f"lat{w.tag}".lower(), first=date(2024, 4, 1), slow_before=SLOW)
        w.fakes.append(slow)
        with w.factory() as s:
            from lmf_quant.database.models import DataProvider as ProviderRow
            row = ProviderRow(code=slow.code, name=slow.code)
            s.add(row)
            s.commit()
            w.providers.append(row.id)
            slow.row_id = row.id
        lid = w.asset(slow, f"LAT{w.tag}")
        slow.hook = probe(w, out, lock)
        key["lock"] = (il.INGEST_LOCK_NS, lid)
        cfg = {**base, "assets": [f"STO{w.tag}", f"LAT{w.tag}"]}
    else:                               # risk_free: an ensure_series download after the load (rate_growth)
        slow = FakeSeries(f"fsr{w.tag}".lower(), lambda i: 0.04, delay=SLOW, hook=probe(w, out, lock))
        key["lock"] = (il.INGEST_SERIES_NS, w.add_series(slow, f"XCDI{w.tag}", "percent_per_business_day"))
        cfg = {**base, "risk_free": f"XCDI{w.tag}"}
    warm = [_cfg([f"STO{w.tag}"])] + ([key["warm"]] if "warm" in key else [])
    return BacktestConfig.model_validate(cfg), slow, warm


@pytest.mark.parametrize("case", CASES)
def test_a_persisted_run_downloads_after_its_load_with_no_transaction_open(w, case):
    out: dict = {}
    cfg, slow, warm = _case(w, case, out)
    for wcfg in warm:          # warm-up (imports, calendars, caches) outside the measured run: its compute between two
        with w.factory() as s:  # statements must not reach the 2 s limit by itself (e.g. a first XNYS calendar)
            BacktestRunner(s, w.svc(s)).run(wcfg, persist=False)
            s.rollback()
    eng = _api_engine(w)
    try:
        f = sessionmaker(bind=eng, expire_on_commit=False)
        with f() as s:
            svc = w.svc(s)
            res = BacktestRunner(s, svc).run(cfg, persist=True)
            s.commit()
        assert res.backtest.id is not None
        assert slow.calls, "the slow first download did not happen"
        if case == "late_entry_pad":
            assert any(e < date(2024, 4, 1) for _s, _st, e in slow.calls)          # the pad window was downloaded
        assert out["idle"] and all(n == 0 for n in out["idle"]), out       # nobody idle in transaction during a fetch
        assert all(n == 0 for n in out["xact"]), out
        assert all(h for h in out["holders"]), out                        # the right lock held at every fetch
        assert svc.__dict__.get("caller_transaction_downloads") is None
        with w.factory() as s2:                                            # the run and its quality rows committed
            assert s2.scalar(select(func.count()).select_from(DataQualityReport).where(
                DataQualityReport.asset_id == w.assets[0])) == 1
    finally:
        eng.dispose()


# ---------------------------------------------------------------------------------------------- ensure_series

def test_concurrent_ensure_series_download_once_under_the_series_lock_class(w):
    """Two callers ensure the same series at once: one downloads (series lock held, no transaction open), the other waits
    for the lock and then finds everything stored. A LISTING lock with the same id does not block it (own class)."""
    out, sid = {}, [None]
    fake = FakeSeries(f"fsc{w.tag}".lower(), lambda i: 0.04, delay=1.0)
    sid[0] = w.add_series(fake, f"XCC{w.tag}", "percent_per_business_day")
    measured, started = probe(w, out, lambda: (il.INGEST_SERIES_NS, sid[0])), threading.Event()

    def hook(*a):
        measured(*a)
        started.set()                                     # the second caller starts once the first one is fetching
    fake.hook = hook
    other = il.lock_engine(w.engine).connect().execution_options(isolation_level="AUTOCOMMIT")
    other.execute(text("SELECT pg_advisory_lock(:ns, :id)"), {"ns": il.INGEST_LOCK_NS, "id": sid[0]})   # listing 'sid'
    results, errors = [], []

    def one():
        try:
            with w.factory() as s:
                s.execute(text("SELECT 1"))               # the caller has read: its transaction is open
                results.append(w.svc(s).ensure_series(f"XCC{w.tag}", date(2024, 1, 2), date(2024, 6, 28)))
                s.commit()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    try:
        ts = [threading.Thread(target=one) for _ in range(2)]
        ts[0].start()
        assert started.wait(30)
        ts[1].start()
        for t in ts:
            t.join(60)
    finally:
        other.close()
    assert not errors, errors
    assert len(fake.calls) == 1                                    # one download
    assert sorted(len(r["downloaded"]) for r in results) == [0, 1]  # the other found it stored
    assert out["idle"] == [0] and out["xact"] == [0] and all(out["holders"])
    assert w.obs(sid[0]) == len(pd.bdate_range("2024-01-02", "2024-06-28"))
    assert il.holder_pids(w.engine, sid[0], il.INGEST_SERIES_NS) == []


def _two_gap_series(w, **kw):
    """A series stored in two blocks [Mar..Apr] and [Jul..Aug] 2024: a request for [Jan..Aug] has two gaps INSIDE the
    history ([Jan..Feb], [May..Jun])."""
    fake = FakeSeries(f"fsg{w.tag}".lower(), lambda i: 0.04, **kw)
    sid = w.add_series(fake, f"XGP{w.tag}", "percent_per_business_day")
    with w.factory() as s:
        svc = w.svc(s)
        svc.ensure_series(f"XGP{w.tag}", date(2024, 3, 1), date(2024, 4, 30))
        svc.ensure_series(f"XGP{w.tag}", date(2024, 7, 1), date(2024, 8, 30))
        s.commit()
    return fake, sid


@pytest.mark.parametrize("how", ["failure", "cancel", "persist_hook_cancel"])
def test_a_failure_or_cancel_in_the_second_gap_stores_nothing(w, how):
    fake, sid = _two_gap_series(w)
    before_obs, before_cov = w.obs(sid), w.coverage(sid)
    n0 = len(fake.calls)
    with w.factory() as s:
        svc = w.svc(s)
        if how == "failure":
            fake.fail_on = n0 + 2
            exc = ProviderError
        elif how == "cancel":
            svc.cancel_check = lambda: len(fake.calls) >= n0 + 2      # true after the 2nd fetch, before the write
            exc = JobCancelled
        else:
            def hook(stage, info):
                if stage == "persisting":
                    raise JobCancelled("synthetic cancel at the persisting stage")
            svc.stage_hook = hook
            exc = JobCancelled
        with pytest.raises(exc):
            svc.ensure_series(f"XGP{w.tag}", date(2024, 1, 2), date(2024, 8, 30))
        s.rollback()
    assert len(fake.calls) == n0 + 2
    assert w.obs(sid) == before_obs and w.coverage(sid) == before_cov       # nothing of the first gap either
    assert il.holder_pids(w.engine, sid, il.INGEST_SERIES_NS) == []


def test_a_tail_failure_keeps_the_fetched_gaps_and_reports_update_failed(w):
    """Unchanged semantics: a failure of the tail AFTER the stored history only is reported (update_failed) and the gaps
    fetched before it are stored; nothing is filled."""
    fake, sid = _two_gap_series(w)
    n0 = len(fake.calls)
    fake.fail_on = n0 + 3                                  # gaps: [Jan..Feb], [May..Jun], tail [Aug 31..Oct 31]
    with w.factory() as s:
        svc = w.svc(s)
        stale = svc.data_series(f"XGP{w.tag}")                   # the caller's copy, read before the ingestion
        r = svc.ensure_series(f"XGP{w.tag}", date(2024, 1, 2), date(2024, 10, 31))
        assert stale.first_observation == date(2024, 1, 2)        # refreshed with what the ingestion committed
        s.commit()
    assert len(fake.calls) == n0 + 3 and "update_failed" in r and len(r["downloaded"]) == 2
    assert w.obs(sid) == len(pd.bdate_range("2024-01-02", "2024-08-30"))
    with w.factory() as s:
        row = s.get(DataSeries, sid)
        assert row.last_observation == date(2024, 8, 30) and row.first_observation == date(2024, 1, 2)


def test_coverage_stops_at_the_last_published_observation_and_future_rows_are_dropped(w):
    """Unchanged semantics: coverage is recorded only up to the last observation published (inside the grace window),
    future-dated rows are dropped with a lineage note, revisions are logged."""
    fake = FakeSeries(f"fsp{w.tag}".lower(), lambda i: 0.04, last=date(2024, 12, 20))
    sid = w.add_series(fake, f"XPB{w.tag}", "percent_per_business_day")
    with w.factory() as s:
        r = w.svc(s).ensure_series(f"XPB{w.tag}", date(2024, 12, 2), date(2024, 12, 31))
        s.commit()
    assert r["downloaded"] == [("2024-12-02", "2024-12-31")]
    assert w.coverage(sid) == [(date(2024, 12, 2), date(2024, 12, 20), "success")]   # not up to Dec 31 (grace)
    fake.last, fake.value = None, (lambda i: 0.05)
    with w.factory() as s:                                  # TODAY = 2025-01-02: Jan 2..3 2025 are future-dated
        svc = MarketDataService(s, ProviderRegistry(list(w.fakes)), today=date(2025, 1, 2))
        orig = fake.fetch_series
        fake.fetch_series = lambda sid_, a, b: orig(sid_, a, b + timedelta(days=2))
        r2 = svc.ensure_series(f"XPB{w.tag}", date(2024, 12, 2), date(2025, 1, 1))
        s.commit()
    assert r2["future_dropped"] == 1 and r2["revisions"] == 0
    with w.factory() as s:
        notes = list(s.scalars(select(DataIngestion.transformation).where(DataIngestion.data_series_id == sid)))
    assert any(n and "future-dated observations dropped: 1" in n for n in notes)


def test_a_series_re_registered_during_its_download_is_refused_and_nothing_is_stored(w):
    """The series row is re-read FOR UPDATE in the write: a provider / source change committed while the fetch ran (a
    re-registration) refuses the write instead of storing observations of the old source under the new one."""
    from lmf_quant.core.errors import ValidationError

    fake = FakeSeries(f"fsv{w.tag}".lower(), lambda i: 0.04)
    sid = w.add_series(fake, f"XRV{w.tag}", "percent_per_business_day")

    def change(*_a):
        with w.factory() as s2:
            s2.get(DataSeries, sid).source_id = "ANOTHER"
            s2.commit()
    fake.hook = change
    with w.factory() as s, pytest.raises(ValidationError, match="changed provider / source / frequency"):
        w.svc(s).ensure_series(f"XRV{w.tag}", date(2024, 1, 2), date(2024, 3, 28))
    assert len(fake.calls) == 1 and w.obs(sid) == 0 and w.coverage(sid) == []


def test_a_series_lock_held_elsewhere_times_out_and_stores_nothing(w, monkeypatch):
    settings_with(monkeypatch, ingest_lock_wait_seconds=0.6, ingest_lock_poll_seconds=0.1)
    fake = FakeSeries(f"fst{w.tag}".lower(), lambda i: 0.04)
    sid = w.add_series(fake, f"XTO{w.tag}", "percent_per_business_day")
    with il.series_lock(w.engine, sid, wait_s=1.0):
        with w.factory() as s, pytest.raises(OperationTimeoutError):
            w.svc(s).ensure_series(f"XTO{w.tag}", date(2024, 1, 2), date(2024, 3, 28))
    assert fake.calls == [] and w.obs(sid) == 0


def test_stage_hook_reports_the_phases_of_a_download_and_nothing_when_stored(w):
    fake = FakeSeries(f"fsh{w.tag}".lower(), lambda i: 0.04)
    w.add_series(fake, f"XSH{w.tag}", "percent_per_business_day")
    bars = w.provider("shb")
    aid = w.asset(bars, f"SHB{w.tag}")
    seen: list = []
    for _ in range(2):                                     # second pass: everything stored -> no call
        with w.factory() as s:
            svc = w.svc(s)
            svc.stage_hook = lambda st, info: seen.append((st, info["kind"], info["label"]))
            svc.ensure_series(f"XSH{w.tag}", date(2024, 1, 2), date(2024, 3, 28))
            svc.ensure_bars(s.get(Asset, aid), D1, date(2024, 1, 2), date(2024, 3, 28))
            s.commit()
    assert seen == [(st, "series", f"XSH{w.tag}") for st in ("planning", "fetching", "persisting")] + \
        [(st, "bars", f"SHB{w.tag}") for st in ("planning", "fetching", "persisting")]


# ---------------------------------------------------------------------------------------------- DQ rows, determinism, use

def _dq(world, aid):
    with world.factory() as s:
        return [(r.frequency, r.period_start, r.period_end, r.score, json.dumps(r.report, sort_keys=True))
                for r in s.scalars(select(DataQualityReport).where(DataQualityReport.asset_id == aid)
                                   .order_by(DataQualityReport.id))]


def test_quality_rows_are_persisted_as_before_and_absent_when_not_persisted_or_failed(w, monkeypatch):
    sto = w.provider("dqa")
    a1, a2 = _store(w, sto, f"DQA{w.tag}"), _store(w, sto, f"DQB{w.tag}")
    cfg = _cfg([f"DQA{w.tag}", f"DQB{w.tag}"])
    with w.factory() as s:                                 # not persisted: no row (and no buffer left behind)
        svc = w.svc(s)
        BacktestRunner(s, svc).run(cfg, persist=False)
        assert not [o for o in s.new if isinstance(o, DataQualityReport)]
        s.commit()
    assert _dq(w, a1) == [] and _dq(w, a2) == []
    with w.factory() as s:                                 # persisted, new behaviour
        BacktestRunner(s, w.svc(s)).run(cfg, persist=True)
        s.commit()
    new = (_dq(w, a1), _dq(w, a2))
    with w.factory() as s:                                 # the previous behaviour (rows added during the load)
        s.execute(delete(DataQualityReport).where(DataQualityReport.asset_id.in_([a1, a2])))
        s.commit()
        monkeypatch.setattr(MarketDataService, "defer_quality", _no_defer, raising=False)
        BacktestRunner(s, w.svc(s)).run(cfg, persist=True)
        s.commit()
        monkeypatch.undo()
    assert new == (_dq(w, a1), _dq(w, a2)) and len(new[0]) == len(new[1]) == 1
    with w.factory() as s:                                 # a persisted run that FAILS after its load: no row in session
        svc = w.svc(s)
        bad = BacktestConfig.model_validate({**cfg.model_dump(), "benchmark": f"NOPE{w.tag}"})
        with pytest.raises(Exception):  # noqa: B017 - unknown benchmark: any error of the run
            BacktestRunner(s, svc).run(bad, persist=True)
        assert not [o for o in s.new if isinstance(o, DataQualityReport)]
        assert svc.__dict__.get("_deferred_quality") is None         # deferral ended: a later direct call adds again
        svc.quality(s.get(Asset, a1), D1, date(2024, 2, 1), date(2024, 3, 1))
        assert len([o for o in s.new if isinstance(o, DataQualityReport)]) == 1
        s.rollback()


def _no_defer(self):
    from contextlib import nullcontext
    return nullcontext()


def _digest(out):
    eq = out.engine.timeseries["equity"]
    return {"equity": [round(float(x), 9) for x in eq], "rf": [round(float(x), 12) for x in out.risk_free],
            "bench": [None if pd.isna(x) else round(float(x), 9) for x in out.benchmark_equity],
            "codes": sorted(x["code"] for x in out.warnings), "dataset_hash": out.backtest.dataset_hash,
            "config_hash": out.backtest.config_hash}


def _det_world(w):
    _store(w, w.provider("b3_cotahist", exact=True), "DETSTO",                          # a raw COTAHIST listing:
           metadata={"price_basis": "raw_unadjusted"})                                    # it fixes K in the load
    rf = FakeSeries("fsdet", lambda i: 0.04)
    w.add_series(rf, "XDETCDI", "percent_per_business_day")
    bench = FakeSeries("fsdeb", lambda i: 100 + i * 0.01)
    w.add_series(bench, "XDETIDX", "index")
    return BacktestConfig.model_validate({**_cfg(["DETSTO"]).model_dump(), "risk_free": "XDETCDI",
                                          "benchmark": "XDETIDX"})


def test_runs_are_deterministic_and_equal_to_the_single_transaction_path(w, monkeypatch):
    """Same run twice (first download, then stored data) -> same hashes and numbers; and equal to a FIRST download on the
    previous execution path (every ingestion in the caller's transaction, quality rows added during the load).
    ``LMF_B410C_DIGEST``: print the digest (a cross-check against the source tree before this round)."""
    cfg = _det_world(w)
    digests = []
    for isolated in (True, True, False):
        with w.factory() as s:
            if not isolated:                               # the previous path downloads the series again, from scratch
                for m in (SeriesObservation, SeriesRevision):
                    s.execute(delete(m).where(m.series_id.in_(w.series)))
                s.execute(delete(DataIngestion).where(DataIngestion.data_series_id.in_(w.series)))
                s.execute(text("UPDATE data_series SET first_observation = NULL, last_observation = NULL, "
                               "last_retrieved_at = NULL WHERE id = ANY(:ids)"), {"ids": list(w.series)})
                s.commit()
                monkeypatch.setattr(MarketDataService, "defer_quality", _no_defer, raising=False)
            out = BacktestRunner(s, w.svc(s, **({} if isolated else {"ingest_factory": None}))).run(cfg, persist=True)
            digests.append(_digest(out))
            s.rollback()
            monkeypatch.undo()
    if os.environ.get("LMF_B410C_DIGEST"):
        print("B410C_DIGEST " + json.dumps(digests[1], sort_keys=True))
    assert digests[0] == digests[1] == digests[2]


def test_the_run_consumes_the_series_it_downloaded_first(w):
    """The risk-free and benchmark series downloaded by the run itself (after its knowledge instant: series are read by
    observation date / publication rule, never by ingestion instant) are what the run uses."""
    cfg = _det_world(w)
    with w.factory() as s:
        runner = BacktestRunner(s, w.svc(s))
        out = runner.run(cfg, persist=True)
        bt_id = out.backtest.id
        s.commit()
    rf = out.risk_free
    assert (rf > 0).sum() >= len(rf) - 1 and float(rf.max()) == pytest.approx(0.0004)   # 0.04 %/business day
    assert out.benchmark_equity is not None and out.benchmark_equity.notna().all()
    with w.factory() as s:
        stored = list(s.scalars(select(BacktestTimeseries.risk_free).where(BacktestTimeseries.backtest_id == bt_id)
                                .order_by(BacktestTimeseries.ts)))
        retrieved = s.scalar(select(func.min(SeriesObservation.retrieved_at)).where(
            SeriesObservation.series_id.in_(w.series)))
    assert stored == pytest.approx([float(x) for x in rf])
    assert runner._kasof is not None and pd.Timestamp(retrieved) > runner._kasof    # downloaded AFTER K, used


def test_a_backtest_job_reports_series_stages_and_runs_isolated(w, monkeypatch):
    """Job path (worker session, JobMarketData): the run's series download reports planning / fetching / persisting and
    holds the series lock with no transaction open; the result uses the downloaded series."""
    from lmf_quant.jobs.backtest_job import run_backtest_job

    out: dict = {}
    sto = w.provider("job")
    _store(w, sto, f"JOB{w.tag}")
    sid = [None]
    rf = FakeSeries(f"fsj{w.tag}".lower(), lambda i: 0.04, hook=probe(w, out, lambda: (il.INGEST_SERIES_NS, sid[0])))
    sid[0] = w.add_series(rf, f"XJCDI{w.tag}", "percent_per_business_day")
    monkeypatch.setattr(service_mod, "default_registry", lambda: ProviderRegistry(list(w.fakes)))
    monkeypatch.setattr(service_mod, "_today", lambda: TODAY)
    msgs: list = []
    ctx = SimpleNamespace(cancelled=lambda fresh=False: False, progress=lambda f, m=None, force=False: msgs.append(m))
    cfg = BacktestConfig.model_validate({**_cfg([f"JOB{w.tag}"]).model_dump(), "risk_free": f"XJCDI{w.tag}"})
    with w.factory() as s:
        res = run_backtest_job(s, cfg.model_dump(mode="json"), ctx)
    assert res["backtest_id"] and rf.calls
    assert [m for m in msgs if m and "series" in m] == [f"{st}: series XJCDI{w.tag}" for st in
                                                       ("planning", "fetching", "persisting")]
    assert out["idle"] == [0] * len(out["idle"]) and all(out["holders"])
    with w.factory() as s:
        vals = list(s.scalars(select(BacktestTimeseries.risk_free).where(
            BacktestTimeseries.backtest_id == res["backtest_id"])))
    assert vals and max(vals) == pytest.approx(0.0004)


# ---------------------------------------------------------------------------------------------- synthetic re-mark

def test_a_synthetic_remark_runs_on_its_own_session_under_the_listing_lock(w, monkeypatch):
    """``_extend_synthetic`` (a stale synthetic CDB re-marked when a run reads it) no longer writes in a savepoint of the
    caller's transaction: it runs on its own session under the listing's lock, the caller holding no transaction, and
    the run (persisted, API-like idle limit) still sees the extended marks and the redemption."""
    from contextlib import asynccontextmanager

    import numpy as np
    from fastapi.testclient import TestClient

    from lmf_quant.api import main as api_main
    from lmf_quant.database import repositories as repo
    from lmf_quant.database.models import PriceBar
    from lmf_quant.database.seed import seed_reference_data
    from lmf_quant.database.session import get_session
    from lmf_quant.fixed_income import marking
    from lmf_quant.fixed_income.calendar import BrazilCalendar

    cal = BrazilCalendar()
    days = [d.date() for d in pd.date_range("2023-10-01", "2026-03-31") if cal.is_business_day(d.date())]
    with w.factory() as s:
        seed_reference_data(s)
        s.flush()
        row = repo.get_data_series(s, "CDI")
        now = pd.Timestamp.now(tz="UTC").to_pydatetime()
        vals = 0.045 + np.random.default_rng(7).normal(0, 0.001, len(days))
        s.add_all([SeriesObservation(series_id=row.id, date=d, value=float(v), retrieved_at=now)
                   for d, v in zip(days, vals, strict=True)])
        s.add(DataIngestion(data_series_id=row.id, provider_code=row.provider_code, source_id=row.source_id,
                            frequency=row.frequency, requested_start=date(1990, 1, 1), requested_end=date(2030, 12, 31),
                            rows=len(days), status="success", finished_at=now))       # full coverage: no network
        s.commit()
        w.series.append(row.id)

    @asynccontextmanager
    async def _nolife(app):
        yield

    app = api_main.create_app()
    app.router.lifespan_context = _nolife

    def _session():
        with w.factory() as s:
            yield s

    app.dependency_overrides[get_session] = _session
    cdb = {"symbol": f"CDB{w.tag}", "name": "CDB 110% CDI (synthetic)", "instrument_type": "CDB_CDI", "category": "bank",
           "issuer": "Banco X", "issue_date": "2024-01-02", "maturity": "2025-07-01", "indexer": "CDI",
           "cdi_mode": "percent", "cdi_pct": 110}
    with TestClient(app) as c:
        r = c.post("/fixed-income", json=cdb)
        assert r.status_code == 201, r.text
    with w.factory() as s:
        aid = repo.get_asset_by_symbol(s, f"CDB{w.tag}").id
        w.assets.append(aid)
        marking.mark_indexed(s, f"CDB{w.tag}", today=date(2024, 6, 3))           # a stale mark
        s.commit()
    probes: list = []
    real = marking.mark_indexed

    def spy(session, symbol, today=None, **kw):
        with w.engine.connect() as mon:
            probes.append((mon.scalar(text(XACT_SQL)), il.holder_pids(w.engine, aid)))
        return real(session, symbol, today=today, **kw)

    monkeypatch.setattr(marking, "mark_indexed", spy)
    cfg = BacktestConfig(assets=[f"CDB{w.tag}"], strategy="BUY_AND_HOLD", start_date=date(2024, 1, 2),
                         end_date=date(2025, 9, 30), initial_capital=10_000, commission=0.0, slippage=0.0,
                         risk_free=0.0, fractional_shares=True, interest_on_cash=False)
    eng = _api_engine(w)
    try:
        f = sessionmaker(bind=eng, expire_on_commit=False)
        with f() as s:
            s.execute(text("SELECT 1"))                    # the caller has read: its transaction is open
            svc = MarketDataService(s, today=date(2026, 1, 1))
            out = BacktestRunner(s, svc).run(cfg, persist=True)
            s.commit()
    finally:
        eng.dispose()
    # no transaction holding a write anywhere (the caller's savepoint did, before), the listing lock held; the only open
    # transaction is the re-mark session's own short read (its index download inside ends it before the network)
    assert probes and probes[0][0] == 0 and probes[0][1]
    assert svc.__dict__.get("caller_transaction_downloads") is None
    assert (out.engine.events["type"] == "redemption").any()
    with w.factory() as s:
        last = s.scalar(select(func.max(PriceBar.ts)).where(PriceBar.asset_id == aid))
    assert last.date() == date(2025, 7, 1)
    assert il.holder_pids(w.engine, aid) == []
