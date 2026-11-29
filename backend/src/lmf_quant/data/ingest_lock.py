"""Per-listing ingestion lock (B4.1.0b).

One market-data ingestion of a listing at a time, across every process (API, worker, its pool children, CLI) - in
ISOLATED mode (``MarketDataService`` on its own ingestion session; a caller whose transaction already holds a write,
``LMF_INGEST_ISOLATED=false`` or a session bound to a connection ingest in the caller's transaction WITHOUT this lock): a
PostgreSQL SESSION-level advisory lock in the two-int form ``(INGEST_LOCK_NS, listing_id)`` (its own namespace: the
single-key locks in use - job queue, CN / Coinbase / TWSE throttles - never collide with it).

* Held on a DEDICATED connection in autocommit mode: no transaction is open on it, so holding the lock during the
  provider's network calls keeps no row lock and no snapshot, and ``idle_in_transaction_session_timeout`` never applies.
* Taken with ``pg_try_advisory_lock`` polling, never a blocking ``pg_advisory_lock``: the wait is bounded by
  ``wait_s`` (then ``OperationTimeoutError``: nothing was stored) and the cooperative ``cancel`` callback is polled
  while waiting (``JobCancelled``); ``lock_timeout`` does not apply to a try-lock.
* Several listings (twins of a cross-venue verdict) are locked in ascending id order, so two ingestions that need the
  same set never wait on each other in opposite orders.
* Released on every path (``finally``): explicit unlocks, then the connection is CLOSED FOR REAL (invalidated), so a lock
  never survives in a pool even if an unlock was skipped or failed (review LOW-2); a crashed process loses its connection
  and the server releases the lock with it.
* The lock connection comes from a separate NullPool engine on the same URL (one per URL), never from the caller's pool:
  an ingestion holding its lock connection while its session checks out another one cannot exhaust that pool (review
  LOW-1: N simultaneous ingestions on a pool of N).

B4.1.0b corrective round (review MEDIUM-1): scalar series (``data_series``: CDI, PTAX, FRED FX legs, risk-free...) are
ingested under the same kind of lock in their OWN class ``(INGEST_SERIES_NS, data_series.id)`` (``series_lock``): a series
id and a listing id are independent sequences, so sharing the listing class would make series 7 and listing 7 wait on
each other for nothing. When both are held (a synthetic fixed-income re-mark: the listing, then its index series) the
listing class is taken first and the series class second; no path takes them the other way round.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager

from sqlalchemy import text

from lmf_quant.core.errors import JobCancelled, OperationTimeoutError

log = logging.getLogger(__name__)

INGEST_LOCK_NS = 0x4C4D4649          # 'LMFI': namespace of the two-int advisory locks of market-data ingestion
INGEST_SERIES_NS = 0x4C4D4653        # 'LMFS': namespace of the scalar-series ingestion locks (key = data_series.id)
_LOCK_ENGINES: dict = {}
_LOCK_ENGINES_MX = threading.Lock()


def lock_engine(engine):
    """The NullPool engine (one per URL) whose connections hold ingestion locks: outside ``engine``'s pool, each one a real
    connection closed after use. Same URL as ``engine``."""
    key = engine.url.render_as_string(hide_password=False)
    with _LOCK_ENGINES_MX:
        eng = _LOCK_ENGINES.get(key)
        if eng is None:
            from sqlalchemy import create_engine
            from sqlalchemy.pool import NullPool

            # no role options: a try-lock never waits, and an autocommit connection is never idle in a transaction
            eng = _LOCK_ENGINES[key] = create_engine(engine.url, poolclass=NullPool)
        return eng


@contextmanager
def listing_locks(engine, listing_ids: Iterable[int], *, wait_s: float, poll_s: float = 0.25,
                  cancel: Callable[[], bool] | None = None, label: str = "",
                  sleep: Callable[[float], None] = time.sleep,
                  clock: Callable[[], float] = time.monotonic) -> Iterator[dict]:
    """Hold the ingestion lock of every id in ``listing_ids`` (ascending order) for the duration of the block. Yields
    ``{"ids": [...], "waited_s": float}``."""
    with _advisory_locks(engine, INGEST_LOCK_NS, listing_ids, wait_s=wait_s, poll_s=poll_s, cancel=cancel, label=label,
                         sleep=sleep, clock=clock) as info:
        yield info


@contextmanager
def series_lock(engine, series_id: int, *, wait_s: float, poll_s: float = 0.25,
                cancel: Callable[[], bool] | None = None, label: str = "",
                sleep: Callable[[float], None] = time.sleep,
                clock: Callable[[], float] = time.monotonic) -> Iterator[dict]:
    """The ingestion lock of one scalar series (``data_series.id``) in its own class (module notes); same contract as
    ``listing_locks`` (dedicated autocommit connection, bounded try-lock wait, cancel polled, always released)."""
    with _advisory_locks(engine, INGEST_SERIES_NS, [series_id], wait_s=wait_s, poll_s=poll_s, cancel=cancel,
                         label=label, sleep=sleep, clock=clock) as info:
        yield info


@contextmanager
def _advisory_locks(engine, ns: int, ids_in: Iterable[int], *, wait_s: float, poll_s: float,
                    cancel: Callable[[], bool] | None, label: str, sleep: Callable[[float], None],
                    clock: Callable[[], float]) -> Iterator[dict]:
    ids = sorted({int(i) for i in ids_in})
    conn = lock_engine(engine).connect().execution_options(isolation_level="AUTOCOMMIT")
    held: list[int] = []
    t0 = clock()
    try:
        for lid in ids:
            while not conn.scalar(text("SELECT pg_try_advisory_lock(:ns, :id)"), {"ns": ns, "id": lid}):
                if cancel is not None and cancel():
                    raise JobCancelled(f"Cancelled while waiting for another ingestion of {label or lid}; nothing was "
                                       "stored.")
                if clock() - t0 >= wait_s:
                    raise OperationTimeoutError(
                        f"Another ingestion of {label or lid} has been running for more than {wait_s:g} s "
                        "(LMF_INGEST_LOCK_WAIT_SECONDS); nothing was stored. Try again later.")
                sleep(poll_s)
            held.append(lid)
        yield {"ids": ids, "waited_s": clock() - t0}
    finally:
        for lid in reversed(held):
            try:
                conn.scalar(text("SELECT pg_advisory_unlock(:ns, :id)"), {"ns": ns, "id": lid})
            except Exception as exc:  # noqa: BLE001 - the connection is dropped below: the server releases the lock
                log.warning("ingestion lock: unlock failed, dropping the connection",
                            extra={"lock_class": ns, "lock_id": lid, "error": repr(exc)})
        try:
            conn.invalidate()      # closed for real: no session-level lock can outlive this block (LOW-2)
        except Exception:  # noqa: BLE001
            pass
        conn.close()


def holder_pids(engine, listing_id: int, ns: int = INGEST_LOCK_NS) -> list[int]:
    """Backend pids holding the ingestion lock of ``listing_id`` (``ns=INGEST_SERIES_NS``: of a series id) - diagnostics
    / tests."""
    with engine.connect() as c:
        return [r[0] for r in c.execute(text(
            "SELECT pid FROM pg_locks WHERE locktype = 'advisory' AND granted AND classid = :ns AND objid = :id "
            "AND objsubid = 2"), {"ns": int(ns), "id": int(listing_id)})]
