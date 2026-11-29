"""B4.1.0b ingestion: ``MarketDataService.ensure_bars`` plans, fetches before writing, writes once, and - on a session bound
to a PostgreSQL engine - runs on its OWN session under a per-listing advisory lock, so no caller stays idle in transaction
over the network. A run downloads first and fixes its knowledge instant (database clock) afterwards, so it reads the
corporate-action rows it downloaded (review H1-H4). Every provider is a FAKE (no network); every ticker and value is
SYNTHETIC. These tests COMMIT (the isolated path cannot run inside the outer test transaction): each one creates its own
providers / listings under a random tag and deletes them afterwards."""

from __future__ import annotations

import threading
import time
import uuid
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, delete, func, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import sessionmaker

from lmf_quant.backtest import br_events as be
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.config import get_settings
from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import DataUnavailableError, JobCancelled, OperationTimeoutError, ProviderError
from lmf_quant.data import ingest_lock as il
from lmf_quant.data import service as service_mod
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData, write_snapshot
from lmf_quant.database import session as dbsession
from lmf_quant.database.models import Asset, AssetSource, CorporateAction, DataIngestion, PriceBar, SourceBar
from lmf_quant.database.models import DataProvider as ProviderRow

pytestmark = pytest.mark.integration
D1 = Frequency.D1
TODAY = date(2025, 1, 2)
IDLE_SQL = ("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
            "AND state LIKE 'idle in transaction%'")


def bdays(a, b) -> int:
    return len(pd.bdate_range(a, b))


def frame(start, end, base=100.0, div=None, split=None) -> pd.DataFrame:
    idx = pd.bdate_range(start, end, tz="UTC", name="ts")
    c = base + np.arange(len(idx), dtype=float) * 0.1 + idx.dayofyear.to_numpy() * 0.01
    df = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "adj_close": c, "volume": 1e3,
                       "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]
    for d, v in (div or {}).items():
        if pd.Timestamp(d, tz="UTC") in df.index:
            df.loc[pd.Timestamp(d, tz="UTC"), "dividends"] = v
    if split is not None and pd.Timestamp(split, tz="UTC") in df.index:
        df.loc[pd.Timestamp(split, tz="UTC"), "split_ratio"] = 2.0
    return df


class Fake(DataProvider):
    """Deterministic daily bars; records calls; optional hook / delay / failure / split / empty answers / attrs."""

    name = "Fake (B4.1.0b, synthetic)"

    def __init__(self, code: str, *, events=False, delay=0.0, hook=None, fail_on=None, split=None, empty_from=None,
                 attrs=None, div=None):
        self.code, self.events, self.delay, self.hook, self.fail_on = code, events, delay, hook, fail_on
        self.split, self.empty_from, self.attrs, self.div = split, empty_from, attrs or {}, div or {}
        self.calls: list[tuple] = []
        self._mx = threading.Lock()

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=self.events)

    def fetch_bars(self, provider_symbol, frequency, start, end):
        with self._mx:
            self.calls.append((provider_symbol, start, end))
            n = len(self.calls)
        if self.hook:
            self.hook(provider_symbol, start, end, n)
        if self.delay:
            time.sleep(self.delay)
        if self.fail_on is not None and n == self.fail_on:
            raise ProviderError("synthetic provider failure")
        if self.empty_from is not None and n >= self.empty_from:
            return frame(start, start - pd.Timedelta(days=1))
        df = frame(start, end, div=self.div, split=self.split)
        df.attrs.update(self.attrs(n) if callable(self.attrs) else self.attrs)
        return df


class World:
    def __init__(self, engine):
        self.engine = engine
        self.factory = sessionmaker(bind=engine, expire_on_commit=False)
        self.tag = uuid.uuid4().hex[:6].upper()
        self.providers: list[int] = []
        self.assets: list[int] = []
        self.fakes: list[Fake] = []

    def provider(self, code: str, exact: bool = False, **kw) -> Fake:
        fake = Fake(code if exact else f"{code}{self.tag}".lower(), **kw)
        with self.factory() as s:
            row = s.scalar(select(ProviderRow).where(ProviderRow.code == fake.code))
            if row is None:
                row = ProviderRow(code=fake.code, name=fake.code)
                s.add(row)
                s.commit()
                self.providers.append(row.id)
            fake.row_id = row.id
        self.fakes.append(fake)
        return fake

    def asset(self, fake: Fake, symbol: str, exchange="BVMF", currency="BRL", metadata=None) -> int:
        with self.factory() as s:
            a = Asset(symbol=symbol, asset_class="equity", currency=currency, exchange=exchange,
                      provider_id=fake.row_id, provider_symbol=symbol, metadata_=metadata or {})
            s.add(a)
            s.flush()
            s.add(AssetSource(asset_id=a.id, provider_id=fake.row_id, provider_symbol=symbol, role="primary",
                              price_basis="provider", metadata_={}))
            s.commit()
            self.assets.append(a.id)
            return a.id

    def svc(self, s, **kw) -> MarketDataService:
        return MarketDataService(s, ProviderRegistry(list(self.fakes)), today=TODAY, **kw)

    def count(self, model, aid, **where) -> int:
        with self.factory() as s:
            q = select(func.count()).select_from(model).where(model.asset_id == aid)
            for k, v in where.items():
                q = q.where(getattr(model, k) == v)
            return s.scalar(q)

    def cleanup(self):
        with self.factory() as s:
            if self.assets:
                s.execute(delete(CorporateAction).where(CorporateAction.asset_id.in_(self.assets)))
                s.execute(delete(Asset).where(Asset.id.in_(self.assets)))
            if self.providers:
                s.execute(delete(ProviderRow).where(ProviderRow.id.in_(self.providers)))
            s.commit()


@pytest.fixture
def world(db_engine):
    w = World(db_engine)
    yield w
    w.cleanup()


def settings_with(monkeypatch, **kw):
    st = get_settings().model_copy(update=kw)
    monkeypatch.setattr("lmf_quant.config.get_settings", lambda: st)
    return st


def watch(world, aid, out):
    """A provider hook recording, at every fetch, the idle-in-transaction backends and the stored rows of ``aid``."""
    def hook(sym, s0, e0, n):
        with world.engine.connect() as mon:
            out.setdefault("idle", []).append(mon.scalar(text(IDLE_SQL)))
            out.setdefault("bars", []).append(mon.scalar(select(func.count()).select_from(PriceBar).where(
                PriceBar.asset_id == aid[0])))
            out.setdefault("holders", []).append(il.holder_pids(world.engine, aid[0]))
    return hook


# ---------------------------------------------------------------------------------------------- isolation, atomicity

def test_isolated_download_leaves_no_idle_transaction_and_writes_bars_with_coverage_at_once(world):
    out, aid = {}, [None]
    fake = world.provider("iso", hook=watch(world, aid, out))
    aid[0] = world.asset(fake, f"ISO{world.tag}")
    with world.factory() as s:
        world.svc(s).ensure_bars(s.get(Asset, aid[0]), D1, date(2024, 3, 1), date(2024, 4, 30))   # the middle
        s.commit()
    mid = bdays("2024-03-01", "2024-04-30")
    out.clear()
    with world.factory() as s:
        a = s.get(Asset, aid[0])
        assert s.in_transaction()                       # the caller has read: its transaction is open
        summary = world.svc(s).ensure_bars(a, D1, date(2024, 1, 2), date(2024, 6, 28))
    assert out["idle"] == [0, 0]                         # two gaps, nobody idle in transaction over the network
    assert out["bars"] == [mid, mid]                     # nothing of this call visible before its single write
    assert all(h for h in out["holders"])                # the listing's lock is held during the fetches
    assert summary.downloaded_ranges == [("2024-01-02", "2024-02-29"), ("2024-05-01", "2024-06-28")]
    assert world.count(PriceBar, aid[0]) == bdays("2024-01-02", "2024-06-28")
    assert world.count(DataIngestion, aid[0], status="success") == 3
    assert il.holder_pids(world.engine, aid[0]) == []    # released


@pytest.mark.parametrize("phase", ["download", "validation", "persistence", "cancel"])
def test_a_failure_in_any_phase_stores_nothing_and_keeps_the_previous_data(world, monkeypatch, phase):
    kw = {"download": {"fail_on": 3}, "validation": {"split": date(2024, 6, 3), "empty_from": 4}}.get(phase, {})
    fake = world.provider("atom", **kw)
    aid = world.asset(fake, f"ATM{world.tag}")
    with world.factory() as s:
        world.svc(s).ensure_bars(s.get(Asset, aid), D1, date(2024, 3, 1), date(2024, 4, 30))   # call 1
        s.commit()
    with world.factory() as s:
        before = s.execute(select(PriceBar.ts, PriceBar.close).where(PriceBar.asset_id == aid).order_by(PriceBar.ts)).all()
    n_ing = world.count(DataIngestion, aid)
    cancel = None
    if phase == "persistence":
        real, seen = service_mod.repo.upsert_bars, []

        def flaky(*a, **k):
            seen.append(1)
            if len(seen) == 2:
                raise RuntimeError("synthetic write failure")
            return real(*a, **k)
        monkeypatch.setattr(service_mod.repo, "upsert_bars", flaky)
    if phase == "cancel":
        cancel = lambda: len(fake.calls) >= 2      # noqa: E731 - after the first gap's fetch (call 2)
    exc = {"download": ProviderError, "validation": DataUnavailableError, "persistence": RuntimeError,
           "cancel": JobCancelled}[phase]
    with world.factory() as s, pytest.raises(exc):
        try:
            world.svc(s).ensure_bars(s.get(Asset, aid), D1, date(2024, 1, 2), date(2024, 6, 28), cancel=cancel)
        finally:
            s.commit()                                   # a caller that goes on and commits: still nothing partial
    with world.factory() as s:
        after = s.execute(select(PriceBar.ts, PriceBar.close).where(PriceBar.asset_id == aid).order_by(PriceBar.ts)).all()
    assert after == before and world.count(DataIngestion, aid) == n_ing
    assert il.holder_pids(world.engine, aid) == []
    monkeypatch.undo()
    fake.fail_on = fake.split = fake.empty_from = None
    with world.factory() as s:                           # recovery: a rerun completes
        world.svc(s).ensure_bars(s.get(Asset, aid), D1, date(2024, 1, 2), date(2024, 6, 28))
        s.commit()
    assert world.count(PriceBar, aid) == bdays("2024-01-02", "2024-06-28")


# ---------------------------------------------------------------------------------------------- concurrency

def _threads(*fns):
    errors, ts = [], []
    for fn in fns:
        def run(fn=fn):
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
        ts.append(threading.Thread(target=run))
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    return errors


def test_two_concurrent_ingestions_of_one_listing_download_once(world):
    fake = world.provider("dup", delay=1.0)
    aid = world.asset(fake, f"DUP{world.tag}")
    res, gate = {}, threading.Barrier(2)

    def one(k):
        with world.factory() as s:
            a = s.get(Asset, aid)
            gate.wait()
            res[k] = world.svc(s).ensure_bars(a, D1, date(2024, 1, 2), date(2024, 6, 28))
            s.commit()
    assert _threads(lambda: one(1), lambda: one(2)) == []
    assert len(fake.calls) == 1                          # the waiter re-planned under the lock: covered, no download
    assert sorted(r.rows_written for r in res.values()) == [0, bdays("2024-01-02", "2024-06-28")]
    assert world.count(DataIngestion, aid, status="success") == 1
    assert world.count(PriceBar, aid) == bdays("2024-01-02", "2024-06-28")


def test_a_duplicate_request_and_a_reingestion_are_idempotent(world):
    fake = world.provider("idem", events=True, div={date(2024, 2, 15): 0.5, date(2024, 5, 15): 0.6})
    aid = world.asset(fake, f"IDM{world.tag}")
    with world.factory() as s:
        svc = world.svc(s)
        svc.ensure_bars(s.get(Asset, aid), D1, date(2024, 1, 2), date(2024, 6, 28))
        again = svc.ensure_bars(s.get(Asset, aid), D1, date(2024, 1, 2), date(2024, 6, 28))
        s.commit()
    assert len(fake.calls) == 1 and again.rows_written == 0 and again.downloaded_ranges == []
    with world.factory() as s:
        bars1 = s.execute(select(PriceBar.ts, PriceBar.close, PriceBar.dividends).where(PriceBar.asset_id == aid)
                          .order_by(PriceBar.ts)).all()
        led1 = s.execute(select(CorporateAction.event_key, CorporateAction.first_seen_at)
                         .where(CorporateAction.asset_id == aid).order_by(CorporateAction.event_key)).all()
    assert len(led1) == 2
    with world.factory() as s:                           # the same download again (coverage declared invalid)
        world.svc(s).ensure_bars(s.get(Asset, aid), D1, date(2024, 1, 2), date(2024, 6, 28), replace=True)
        s.commit()
    with world.factory() as s:
        bars2 = s.execute(select(PriceBar.ts, PriceBar.close, PriceBar.dividends).where(PriceBar.asset_id == aid)
                          .order_by(PriceBar.ts)).all()
        led2 = s.execute(select(CorporateAction.event_key, CorporateAction.first_seen_at)
                         .where(CorporateAction.asset_id == aid).order_by(CorporateAction.event_key)).all()
    assert bars2 == bars1 and led2 == led1               # same rows, the ledger is not duplicated (append-only)
    assert world.count(DataIngestion, aid, status="success") == 1


def test_different_listings_do_not_wait_for_each_other(world, monkeypatch):
    settings_with(monkeypatch, ingest_lock_wait_seconds=3.0)
    a_in, b_done = threading.Event(), threading.Event()
    sym_a = f"PA{world.tag}"

    def hook(sym, s0, e0, n):
        if sym == sym_a:
            a_in.set()
            assert b_done.wait(10), "B waited for A"
    fake = world.provider("par", hook=hook)
    a_id, b_id = world.asset(fake, sym_a), world.asset(fake, f"PB{world.tag}")

    def run_a():
        with world.factory() as s:
            world.svc(s).ensure_bars(s.get(Asset, a_id), D1, date(2024, 1, 2), date(2024, 3, 28))
            s.commit()
    t = threading.Thread(target=run_a)
    t.start()
    assert a_in.wait(10)
    t0 = time.monotonic()
    with world.factory() as s:
        world.svc(s).ensure_bars(s.get(Asset, b_id), D1, date(2024, 1, 2), date(2024, 3, 28))
        s.commit()
    assert time.monotonic() - t0 < 2.5
    b_done.set()
    t.join(30)
    assert world.count(PriceBar, a_id) == world.count(PriceBar, b_id) == bdays("2024-01-02", "2024-03-28")


def test_twin_listings_are_locked_together_in_order_and_never_deadlock(world):
    out = {}
    tw_a, tw_b = f"TW{world.tag}.L", f"TW{world.tag}.AS"
    ids: dict[str, int] = {}

    def hook(sym, s0, e0, n):
        other = ids[tw_b] if sym == tw_a else ids[tw_a]
        out.setdefault(sym, []).append(il.holder_pids(world.engine, other))
    fake = world.provider("twn", hook=hook, delay=0.3)
    ids[tw_a] = world.asset(fake, tw_a, exchange="XLON", currency="EUR")
    ids[tw_b] = world.asset(fake, tw_b, exchange="XAMS", currency="EUR")

    def one(sym):
        with world.factory() as s:
            world.svc(s).ensure_bars(s.get(Asset, ids[sym]), D1, date(2024, 1, 2), date(2024, 3, 28))
            s.commit()
    assert _threads(lambda: one(tw_a), lambda: one(tw_b)) == []
    assert all(h for hs in out.values() for h in hs)      # the twin's lock is held during each download
    with world.factory() as s:
        meta = {sym: (s.get(Asset, i).metadata_ or {}) for sym, i in ids.items()}
    assert any("cross_venue_copy" in m for m in meta.values())     # identical bars: a verdict was stored


def test_the_caller_sees_the_listing_fields_the_ingestion_wrote(world):
    adj = {"downloaded": "2025-01-01", "unsupported": ["synthetic"]}
    fake = world.provider("meta", attrs={"cn_adjustment": adj})
    aid = world.asset(fake, f"MTA{world.tag}")
    with world.factory() as s:
        a = s.get(Asset, aid)
        assert "cn_adjustment" not in (a.metadata_ or {})
        world.svc(s).ensure_bars(a, D1, date(2024, 1, 2), date(2024, 3, 28))
        assert a.metadata_["cn_adjustment"] == [adj]     # the caller's own object, refreshed (H2)
        assert not s.dirty


def test_listing_fields_are_read_again_after_the_lock_is_taken(world):
    """H4: the second ingestion loaded the listing before waiting; it must write on top of what the first one committed."""
    fake = world.provider("rev", delay=0.6, attrs=lambda n: {"cn_adjustment": {"downloaded": f"d{n}"}})
    aid = world.asset(fake, f"REV{world.tag}")

    def one(lo, hi, pause):
        time.sleep(pause)
        with world.factory() as s:
            world.svc(s).ensure_bars(s.get(Asset, aid), D1, lo, hi)
            s.commit()
    assert _threads(lambda: one(date(2024, 1, 2), date(2024, 3, 28), 0.0),
                    lambda: one(date(2024, 4, 1), date(2024, 6, 28), 0.2)) == []
    with world.factory() as s:
        hist = [h["downloaded"] for h in s.get(Asset, aid).metadata_["cn_adjustment"]]
    assert hist == ["d1", "d2"]                          # neither download's record lost


# ---------------------------------------------------------------------------------------------- lock: wait, cancel, crash

def _hold(engine, aid):
    c = engine.connect().execution_options(isolation_level="AUTOCOMMIT")
    c.execute(text("SELECT pg_advisory_lock(:ns, :id)"), {"ns": il.INGEST_LOCK_NS, "id": aid})
    return c


def test_lock_wait_times_out_or_is_cancelled_and_a_dead_holder_releases_it(world, monkeypatch):
    settings_with(monkeypatch, ingest_lock_wait_seconds=0.6, ingest_lock_poll_seconds=0.05)
    fake = world.provider("lck")
    aid = world.asset(fake, f"LCK{world.tag}")
    holder = _hold(world.engine, aid)
    try:
        with world.factory() as s, pytest.raises(OperationTimeoutError, match="nothing was stored"):
            world.svc(s).ensure_bars(s.get(Asset, aid), D1, date(2024, 1, 2), date(2024, 3, 28))
        with world.factory() as s, pytest.raises(JobCancelled):
            svc = world.svc(s)
            svc.cancel_check = lambda: True              # the service-level hook (jobs) is polled while waiting
            svc.get_bars(s.get(Asset, aid), D1, date(2024, 1, 2), date(2024, 3, 28))
        assert fake.calls == [] and world.count(PriceBar, aid) == 0
    finally:
        holder.invalidate()                              # the holder dies without unlocking: the server releases it
        holder.close()
    with world.factory() as s:
        world.svc(s).ensure_bars(s.get(Asset, aid), D1, date(2024, 1, 2), date(2024, 3, 28))
        s.commit()
    assert world.count(PriceBar, aid) == bdays("2024-01-02", "2024-03-28")


# ---------------------------------------------------------------------------------------------- backfill (H3)

def test_replace_deletes_inside_the_ingestion_and_an_incremental_waits(world):
    out, aid = {}, [None]
    prim = world.provider("bfp")
    src_fake = world.provider("bfs", delay=0.8)
    aid[0] = world.asset(prim, f"BFL{world.tag}")
    with world.factory() as s:
        src = AssetSource(asset_id=aid[0], provider_id=src_fake.row_id, provider_symbol=f"BFL{world.tag}",
                          role="backfill", price_basis="provider", alias=f"BFL{world.tag}.YH", metadata_={})
        s.add(src)
        s.commit()
        src_id = src.id
        world.svc(s).ensure_bars(s.get(Asset, aid[0]), D1, date(2023, 1, 2), date(2023, 12, 29),
                                 source=s.get(AssetSource, src_id))
        s.commit()
    old = world.count(SourceBar, aid[0])

    def hook(sym, s0, e0, n):
        with world.engine.connect() as mon:
            out.setdefault("idle", []).append(mon.scalar(text(IDLE_SQL)))
            out.setdefault("rows", []).append(mon.scalar(select(func.count()).select_from(SourceBar).where(
                SourceBar.asset_id == aid[0])))
    src_fake.hook, src_fake.calls = hook, []

    def replace():
        with world.factory() as s:
            world.svc(s).ensure_bars(s.get(Asset, aid[0]), D1, date(2023, 1, 2), date(2023, 6, 30),
                                     source=s.get(AssetSource, src_id), replace=True)
            s.commit()

    def incremental():
        time.sleep(0.3)                                   # starts while the replace downloads
        with world.factory() as s:
            world.svc(s).ensure_bars(s.get(Asset, aid[0]), D1, date(2023, 2, 1), date(2023, 5, 31),
                                     source=s.get(AssetSource, src_id))
            s.commit()
    assert _threads(replace, incremental) == []
    assert out["idle"] == [0] and out["rows"] == [old]   # old rows readable until the single write
    assert len(src_fake.calls) == 1                      # the incremental waited, then found its window covered
    assert world.count(SourceBar, aid[0]) == bdays("2023-01-02", "2023-06-30")
    assert world.count(DataIngestion, aid[0], provider_code=src_fake.code, status="success") == 1


def test_prepare_backfill_asks_the_ingestion_to_replace(monkeypatch):
    from lmf_quant.data import backfill as bfm

    seen = []

    class Svc:
        today = TODAY
        session = None

        def __init__(self):
            self.registry = SimpleNamespace(get=lambda code: None)

        def ensure_bars(self, *a, **k):
            seen.append(k)

        def backfill_primary(self, *a):
            return frame("2024-03-01", "2024-08-30")

        def listing_calendar(self, a):
            return ("XNYS", "")

        def _split_events(self, *a):
            return pd.Series(dtype=float)

        def backfill_frame(self, *a):
            return frame("2024-03-01", "2024-08-30").iloc[0:0]
    src = SimpleNamespace(role="backfill", provider=SimpleNamespace(code="yahoo"), provider_symbol="X", provider_id=1,
                          metadata_={"backfill": {"verdict": {"status": "STALE"}}}, price_basis="provider")
    monkeypatch.setattr("lmf_quant.database.repositories.asset_sources", lambda s, a: [src])
    monkeypatch.setattr("lmf_quant.database.repositories.delete_source_bars", lambda *a: seen.append("caller-delete"))
    monkeypatch.setattr(bfm, "coverage_start", lambda p, t: date(2024, 3, 1))
    import lmf_quant.data.calendars as cal
    monkeypatch.setattr(cal, "session_schedule", lambda *a: pd.DataFrame(index=pd.bdate_range("2016-01-01", "2025-01-01")))
    monkeypatch.setattr(cal, "calendar_span", lambda c: None)
    svc = Svc()
    svc.session = SimpleNamespace(flush=lambda: None)
    bfm.prepare_backfill(svc, SimpleNamespace(id=1, symbol="X", provider=SimpleNamespace(code="alpaca")))
    # the primary first, then the source REPLACED inside the ingestion: no delete in the caller's session before it
    assert seen[0] == {} and seen[1].get("replace") is True and "caller-delete" not in seen[:2]


# ---------------------------------------------------------------------------------------------- runs: PIT (H1), parity

def _cfg(assets):
    return BacktestConfig(assets=assets, strategy="BUY_AND_HOLD", start_date=date(2024, 2, 1),
                          end_date=date(2024, 11, 29), initial_capital=100_000, commission=0.0005, slippage=0.0,
                          risk_free=0.0, currency="BRL", fractional_shares=True, price_adjustment="total_return",
                          interest_on_cash=False)


def _pit_world(world):
    raw = world.provider("b3_cotahist", exact=True)
    ev = world.provider("evt", events=True, div={date(2024, 3, 15): 0.4, date(2024, 8, 15): 0.5})
    raw_id = world.asset(raw, f"RAW{world.tag}", metadata={"price_basis": "raw_unadjusted"})
    new_id = world.asset(ev, f"NEW{world.tag}")
    with world.factory() as s:                           # the raw listing is already stored: it fixes K in the load
        world.svc(s).ensure_bars(s.get(Asset, raw_id), D1, date(2023, 10, 1), date(2024, 11, 29))
        s.commit()
    return raw_id, new_id


def _run_digest(out):
    eq = out.engine.timeseries["equity"]
    return {"equity": [round(float(x), 9) for x in eq], "index": [str(i) for i in eq.index],
            "codes": sorted(w["code"] for w in out.warnings), "dataset_hash": out.backtest.dataset_hash}


def test_a_run_downloads_first_and_reads_the_events_it_downloaded(world):
    raw_id, new_id = _pit_world(world)
    with world.factory() as s:
        runner = BacktestRunner(s, world.svc(s))
        out = runner.run(_cfg([f"RAW{world.tag}", f"NEW{world.tag}"]), persist=False)
        k = runner._knowledge_as_of()
        led = runner._ledgers[f"NEW{world.tag}"]
    with world.factory() as s:
        seen = list(s.scalars(select(CorporateAction.first_seen_at).where(CorporateAction.asset_id == new_id)))
    assert len(seen) == 2 and max(seen) < k              # K (database clock) after the run's own downloads
    assert len(be._ledger_state(led, k)) == 2            # the rules_v8 ledger read sees the run's own rows
    assert out.backtest.dataset_hash


def test_isolated_and_single_transaction_runs_give_identical_numbers(db_engine):
    digests = []
    for isolated in (True, False):
        w = World(db_engine)
        w.tag = "PARITY"                                  # same symbols in both worlds (cleaned in between)
        try:
            _pit_world(w)
            with w.factory() as s:
                svc = w.svc(s, **({} if isolated else {"ingest_factory": None}))
                out = BacktestRunner(s, svc).run(_cfg(["RAWPARITY", "NEWPARITY"]), persist=False)
                digests.append(_run_digest(out))
                s.rollback()
        finally:
            w.cleanup()
    assert digests[0] == digests[1]


def test_snapshot_of_a_first_download_equals_a_stored_data_recording_and_replays(world, tmp_path):
    fake = world.provider("snp")
    ids = [world.asset(fake, f"SN1{world.tag}"), world.asset(fake, f"SN2{world.tag}")]
    cfg = _cfg([f"SN1{world.tag}", f"SN2{world.tag}"])
    sids, digests = [], []
    for k, isolated in enumerate((True, True, False)):  # first download / stored data / first download, one transaction
        if k == 2:
            with world.factory() as s:
                s.execute(delete(PriceBar).where(PriceBar.asset_id.in_(ids)))
                s.execute(delete(DataIngestion).where(DataIngestion.asset_id.in_(ids)))
                s.commit()
        with world.factory() as s:
            rec = RecordingMarketData(s, ProviderRegistry(list(world.fakes)), today=TODAY)
            if not isolated:
                rec.ingest_factory = None
            out = BacktestRunner(s, rec).run(cfg, persist=False)
            s.commit()
            root = tmp_path / str(k)
            sid, _, _ = write_snapshot(rec.recording, root)
            sids.append(sid)
            digests.append(_run_digest(out))
            replay = BacktestRunner(s, SnapshotMarketData(SnapshotData(root, sid))).run(cfg, persist=False)
            assert _run_digest(replay)["equity"] == digests[-1]["equity"]
    assert len(fake.calls) == 4                          # two listings downloaded twice (k = 0 and k = 2)
    assert sids[0] == sids[1] == sids[2] and digests[0] == digests[1] == digests[2]


# ---------------------------------------------------------------------------------------------- 10-minute idle limit

def _api_engine(db_engine, idle_ms):
    url = db_engine.url.render_as_string(hide_password=False)
    return create_engine(url, pool_pre_ping=True, connect_args={"options": (
        f"-c statement_timeout=0 -c lock_timeout=30000 -c idle_in_transaction_session_timeout={idle_ms}")})


@pytest.mark.parametrize("isolated", [True, False])
def test_a_download_longer_than_the_idle_limit_no_longer_kills_the_caller(world, monkeypatch, isolated):
    settings_with(monkeypatch, ingest_isolated=isolated)
    eng = _api_engine(world.engine, 400)
    try:
        fake = world.provider("idl", delay=1.0)
        aid = world.asset(fake, f"IDL{world.tag}")
        f = sessionmaker(bind=eng, expire_on_commit=False)
        with f() as s:
            a = s.get(Asset, aid)                         # the request has read: its transaction is open
            if isolated:
                world.svc(s).ensure_bars(a, D1, date(2024, 1, 2), date(2024, 3, 28))
                s.commit()
                assert world.count(PriceBar, aid) == bdays("2024-01-02", "2024-03-28")
            else:                                         # the previous behaviour: the caller's connection is killed
                with pytest.raises(DBAPIError, match="idle-in-transaction"):
                    world.svc(s).ensure_bars(a, D1, date(2024, 1, 2), date(2024, 3, 28))
                    s.commit()
                s.rollback()
                assert world.count(PriceBar, aid) == 0
    finally:
        eng.dispose()


def test_an_idle_transaction_is_terminated_the_app_recovers_and_the_api_maps_it(db_engine):
    import asyncio

    from lmf_quant.api import main as api_main

    eng = _api_engine(db_engine, 300)
    try:
        f = sessionmaker(bind=eng, expire_on_commit=False)
        s = f()
        s.execute(text("SELECT 1"))                       # opens the transaction and leaves it idle
        time.sleep(1.0)
        with pytest.raises(DBAPIError, match="idle-in-transaction") as ei:
            s.execute(text("SELECT 1"))
        s.close()
        with f() as s2:                                   # the pool dropped the dead connection: a fresh one works
            assert s2.scalar(text("SELECT 1")) == 1
        app = api_main.create_app()
        handler = app.exception_handlers[DBAPIError]
        resp = asyncio.run(handler(SimpleNamespace(url=SimpleNamespace(path="/backtests")), ei.value))
        assert resp.status_code == 503 and b"idle-in-transaction timeout" in resp.body
        assert resp.headers["retry-after"] == "30"
    finally:
        eng.dispose()


def test_connect_options_carry_the_api_idle_limit():
    st = get_settings().model_copy(update={"db_api_idle_in_transaction_timeout_ms": 600_000})
    assert dbsession.connect_options("api", st).endswith("idle_in_transaction_session_timeout=600000")
    fields = type(get_settings()).model_fields
    assert fields["db_api_idle_in_transaction_timeout_ms"].default == 600_000 and fields["ingest_isolated"].default is True


# ---------------------------------------------------------------------------------------------- jobs: cancel hook, submit instant

def test_a_backtest_job_cancel_reaches_the_download_between_gaps(world):
    from lmf_quant.jobs.backtest_job import JobMarketData

    flag = {"cancel": False}
    fake = world.provider("jcx", hook=lambda *a: flag.update(cancel=len(fake.calls) >= 2))
    aid = world.asset(fake, f"JCX{world.tag}")
    with world.factory() as s:
        world.svc(s).ensure_bars(s.get(Asset, aid), D1, date(2024, 3, 1), date(2024, 4, 30))      # the middle
        s.commit()
    n = world.count(PriceBar, aid)
    ctx = SimpleNamespace(cancelled=lambda fresh=False: flag["cancel"], progress=lambda *a, **k: None)
    with world.factory() as s, pytest.raises(JobCancelled):
        data = JobMarketData(s, ctx, 1, registry=ProviderRegistry(list(world.fakes)), today=TODAY)
        data.get_bars(s.get(Asset, aid), D1, date(2024, 1, 2), date(2024, 6, 28))
    assert len(fake.calls) == 2 and world.count(PriceBar, aid) == n          # stopped after the first gap, nothing stored
    assert il.holder_pids(world.engine, aid) == []


def test_the_submit_instant_governs_unless_the_run_downloaded_events_after_it(world):
    raw_id, new_id = _pit_world(world)
    cfg = _cfg([f"RAW{world.tag}"])
    with world.factory() as s:                           # nothing downloaded after the pin: the pin is the instant
        pin = world.svc(s).db_now()
        runner = BacktestRunner(s, world.svc(s), knowledge_floor=pin)
        runner.run(cfg, persist=False)
        assert runner._knowledge_as_of() == pd.Timestamp(pin)
        s.rollback()
    with world.factory() as s:                           # a first download with events after the pin: DB clock after it
        pin = world.svc(s).db_now()
        s.commit()
        runner = BacktestRunner(s, world.svc(s), knowledge_floor=pin)
        runner.run(_cfg([f"RAW{world.tag}", f"NEW{world.tag}"]), persist=False)
        k = runner._knowledge_as_of()
        led = runner._ledgers[f"NEW{world.tag}"]
        s.rollback()
    with world.factory() as s:
        seen = list(s.scalars(select(CorporateAction.first_seen_at).where(CorporateAction.asset_id == new_id)))
    assert pd.Timestamp(pin) < min(seen) and max(seen) < k
    assert len(be._ledger_state(led, k)) == 2


def test_a_caller_holding_writes_or_an_advisory_lock_keeps_the_ingestion_in_its_transaction(world):
    fake = world.provider("own")
    aid = world.asset(fake, f"OWN{world.tag}")
    with world.factory() as s:                           # a transaction-level advisory lock must not be ended early
        s.execute(text("SELECT pg_advisory_xact_lock(4242, :id)"), {"id": aid})
        world.svc(s).ensure_bars(s.get(Asset, aid), D1, date(2024, 1, 2), date(2024, 3, 28))
        assert s.in_transaction() and s.scalar(text(
            "SELECT count(*) FROM pg_locks WHERE pid = pg_backend_pid() AND locktype = 'advisory'")) == 1
        assert world.count(PriceBar, aid) == 0            # written in the caller's (uncommitted) transaction, as before
        s.rollback()
    with world.factory() as s:                           # a caller that already wrote (H3): same
        a = s.get(Asset, aid)
        a.metadata_ = {"note": "written by the caller"}
        s.flush()
        world.svc(s).ensure_bars(a, D1, date(2024, 1, 2), date(2024, 3, 28))
        assert world.count(PriceBar, aid) == 0 and s.scalar(select(func.count()).select_from(PriceBar).where(
            PriceBar.asset_id == aid)) == bdays("2024-01-02", "2024-03-28")
        s.commit()
    assert world.count(PriceBar, aid) == bdays("2024-01-02", "2024-03-28")


# ---------------------------------------------------------------------------------------------- review B4.1.0b: MEDIUM-2, LOW-1, LOW-2

def test_a_job_whose_own_download_closes_an_event_reads_it_closed(world):
    """MEDIUM-2 (A1): a full re-download that CLOSES a ledger row without a successor (superseded_at, no new first_seen_at)
    moves the job's instant past its submit pin, exactly as a row it inserted would."""
    ev = world.provider("clo", events=True, div={date(2024, 3, 15): 0.4, date(2024, 8, 15): 0.5})
    ev.dataset_basis = "iex"
    aid = world.asset(ev, f"CLO{world.tag}")
    with world.factory() as s:
        world.svc(s).ensure_bars(s.get(Asset, aid), D1, date(2023, 10, 1), date(2024, 11, 29))
        s.commit()
    ev.div = {date(2024, 3, 15): 0.4}          # the provider no longer reports the August event
    ev.dataset_basis = "sip"                   # a basis change forces a full re-download of the window
    with world.factory() as s:
        pin = world.svc(s).db_now()
        s.commit()
        runner = BacktestRunner(s, world.svc(s), knowledge_floor=pin)
        runner.run(_cfg([f"CLO{world.tag}"]), persist=False)
        k = runner._knowledge_as_of()
        led = runner._ledgers[f"CLO{world.tag}"]
        s.rollback()
    closed = led[led["superseded_at"].notna()]
    assert len(closed) == 1 and pd.Timestamp(closed["superseded_at"].iloc[0]) > pd.Timestamp(pin)
    assert k > pd.Timestamp(closed["superseded_at"].iloc[0])
    assert len(be._ledger_state(led, k)) == 1  # the withdrawn event is not current for the job (as for a sync run)


def _small_engine(engine, size):
    return create_engine(engine.url, pool_size=size, max_overflow=0, pool_timeout=3, pool_pre_ping=True)


def test_an_ingestion_never_needs_two_connections_of_the_callers_pool(world):
    """LOW-1 (A3a): pool of 1 - the lock connection is not taken from it."""
    eng = _small_engine(world.engine, 1)
    try:
        fake = world.provider("pl1")
        aid = world.asset(fake, f"PL1{world.tag}")
        with sessionmaker(bind=eng, expire_on_commit=False)() as s:
            world.svc(s).ensure_bars(s.get(Asset, aid), D1, date(2024, 1, 2), date(2024, 3, 28))
            s.commit()
        assert world.count(PriceBar, aid) == bdays("2024-01-02", "2024-03-28")
    finally:
        eng.dispose()


def test_n_concurrent_ingestions_fit_a_pool_of_n(world, monkeypatch):
    """LOW-1 (A3b): two ingestions of different listings on a pool of 2, both inside their lock at the same time."""
    eng = _small_engine(world.engine, 2)
    orig, gate = il.listing_locks, threading.Barrier(2, timeout=10)

    from contextlib import contextmanager

    @contextmanager
    def gated(*a, **k):
        with orig(*a, **k) as info:
            gate.wait()
            yield info
    monkeypatch.setattr(il, "listing_locks", gated)
    try:
        fake = world.provider("pl2")
        ids = [world.asset(fake, f"PLA{world.tag}"), world.asset(fake, f"PLB{world.tag}")]
        f = sessionmaker(bind=eng, expire_on_commit=False)

        def go(aid):
            with f() as s:
                world.svc(s).ensure_bars(s.get(Asset, aid), D1, date(2024, 1, 2), date(2024, 3, 28))
                s.commit()
        assert _threads(lambda: go(ids[0]), lambda: go(ids[1])) == []
        assert all(world.count(PriceBar, i) == bdays("2024-01-02", "2024-03-28") for i in ids)
    finally:
        eng.dispose()


def test_a_lock_never_survives_the_block_even_without_its_unlock(world, monkeypatch):
    """LOW-2 (A4): the unlock is skipped (simulated), the lock still ends with the block - the connection is closed for
    real, never returned to a pool holding it."""
    real = il.text
    monkeypatch.setattr(il, "text", lambda sql: real("SELECT true") if "unlock" in sql else real(sql))
    lid = 9_876_543
    with il.listing_locks(world.engine, [lid], wait_s=1.0):
        assert il.holder_pids(world.engine, lid) != []
    assert il.holder_pids(world.engine, lid) == []
