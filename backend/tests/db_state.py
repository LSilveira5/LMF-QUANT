"""Committed-state isolation of the guarded test database (B4.1.0c, LOW-5).

PROBLEM. ``db_session`` rolls its transaction back, but many tests commit through their own sessions (job queue, ingestion
sessions, worker processes, ``Session(db_engine)``). Those rows survive the test; a hook that truncated "after the last
test of a module" made isolation depend on the collection order and on what the module's LAST test happened to use.

DESIGN (order independent: it looks at the DATABASE, never at which test ran before):

1. Session start: ``conftest._prepare_database`` takes the advisory lock (see "One run per database"), then drops and
   recreates every model table of the guarded test database (``drop_all`` + ``create_all``) before the first test, so
   whatever an interrupted / killed previous run left behind (committed rows, backup schemas; locks are gone with the dead
   connections) is gone. It runs from ``pytest_collection_finish`` as soon as ANY selected test can reach the database, so
   tests that never request ``db_engine`` are covered too.
2. After EVERY test that can reach the database (a teardown hook that runs in a ``finally``, so also when the test, its
   setup or a fixture teardown failed): ``check_and_clean`` probes the COMMITTED state (a separate connection: uncommitted
   work of a module-scoped transaction is invisible, on purpose). Empty -> nothing to do (cost: one EXISTS query over all
   tables). Not empty -> a guarded ``TRUNCATE ... RESTART IDENTITY CASCADE`` of every model table. The probe sees a commit
   made by ANY engine, session, thread or worker process, so no listener on a particular engine is needed.
3. Shared committed fixtures. A few module-scoped fixtures intentionally commit a world that all tests of the module
   share (job queue worlds, the parallel research world, its attribute ledgers). They declare it with the
   ``shared_seed`` fixture: ``release = shared_seed(name, request)`` right after their commit and ``release()`` first in
   their teardown. Declaring copies the committed rows into a backup schema (``lmf_seedbak_<depth>``, dropped at release
   and at the next session start) and records the signature (row count + content hash per table). While a seed is active
   the baseline is that signature instead of "empty": a test that leaves the state equal to it costs one signature query;
   a test that leaves anything else (a leaked row, a deleted shared row, an edited one) makes the state be truncated and
   the backup rows copied back (explicit primary keys, sequences untouched, so ids held by the fixture stay valid), and
   the result is verified against the recorded signature. There is nothing implicit: a module that commits without
   declaring a seed gets its rows truncated after each test. Seeds nest (a later seed's backup includes the earlier ones).

Ownership. A shared seed belongs to the node of the fixture that declared it (module, class or session; the test function
for a function-scoped fixture). The teardown hook releases, loudly (the last test of the owner ERRORS naming the seed),
any seed whose owner has finished without calling ``release``: a fixture that failed between the declaration and its
``yield`` can no longer poison the rest of the session. While a seed is active ``truncate_all`` refuses to run (it restarts
sequences, which would make the restore collide with ids handed out later).

Identities. Sequences are NOT part of the checked state: a rolled-back insert advances one, and only a TRUNCATE ...
RESTART IDENTITY (the reset of an empty baseline) rewinds them. Ids therefore depend on the tests that ran before; no test
may assert a literal id. A restore (seed baseline) never rewinds a sequence, so ids handed out stay unique.

Open transactions. TRUNCATE needs ACCESS EXCLUSIVE locks. A module-scoped fixture that keeps an UNCOMMITTED transaction
open (the ``Session(bind=conn)`` + ``trans.rollback()`` pattern) holds row locks on the tables it wrote, so a test of that
module that really COMMITS cannot be cleaned: after ``LOCK_TIMEOUT`` the cleanup fails with a message naming the test and
the open transactions (it does not terminate them; the committed rows stay until the transaction ends and a later probe
removes them). Such tests must use ``db_session`` or the fixture's own connection.

One run per database. ``acquire_session_lock`` takes a session-level advisory lock on the test database before the
session-start reset; a second pytest run against the same database exits with a clear message instead of wrecking the
first one (different databases, as the runners r1..r5 use, do not conflict).

Everything that deletes goes through ``db_guard.assert_safe_to_drop`` first. xdist is not supported on a shared database
(two workers would reset each other); run parallel suites on different databases.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError

from lmf_quant.database.models import Base
from tests import db_guard

LOCK_TIMEOUT = "10s"
ADVISORY_KEY = 7_041_000_001          # arbitrary constant; advisory locks are per database


class DatabaseInUse(Exception):
    """Another pytest session holds the advisory lock of this test database."""


def _tables():
    return list(Base.metadata.sorted_tables)


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def is_empty(conn) -> bool:
    """True when no model table holds a committed row (one statement, EXISTS per table)."""
    parts = " OR ".join(f"EXISTS (SELECT 1 FROM {_q(t.name)})" for t in _tables())
    return not conn.scalar(text(f"SELECT {parts}"))


def signature(conn) -> dict[str, tuple[int, int, int]]:
    """Per table: (row count, hash of the primary keys, hash of whole rows). Hashes are order independent sums."""
    sql = " UNION ALL ".join(
        "SELECT {n}::text, count(*), "
        "coalesce(sum(hashtextextended(ROW({pk})::text, 0)::numeric), 0)::text, "
        "coalesce(sum(hashtextextended(x::text, 0)::numeric), 0)::text FROM {q} x".format(
            n="'" + t.name.replace("'", "''") + "'", q=_q(t.name),
            pk=", ".join(f"x.{_q(c.name)}" for c in t.primary_key.columns) or "1")
        for t in _tables())
    return {r[0]: (int(r[1]), int(r[2]), int(r[3])) for r in conn.execute(text(sql))}


def acquire_session_lock(engine: Engine):
    """Session-level advisory lock on the test database, held on a dedicated AUTOCOMMIT connection (no open transaction,
    no table locks) until it is closed. Raises ``DatabaseInUse`` when another session already holds it."""
    db_guard.assert_safe_to_drop(engine.url, os.environ)
    conn = engine.connect().execution_options(isolation_level="AUTOCOMMIT")
    if not conn.scalar(text("SELECT pg_try_advisory_lock(:k)"), {"k": ADVISORY_KEY}):
        conn.close()
        raise DatabaseInUse(f"another pytest session is already using the test database {engine.url.database!r}: "
                            "one run per database (use a different lmf_quant_test<N>, i.e. another runner number)")
    return conn


def _blockers(engine: Engine) -> str:
    try:
        with engine.connect() as c:
            rows = c.execute(text(
                "SELECT pid, state, now() - xact_start, left(coalesce(query, ''), 80) FROM pg_stat_activity "
                "WHERE datname = current_database() AND pid <> pg_backend_pid() AND xact_start IS NOT NULL")).all()
        return "; ".join(f"pid {r[0]} {r[1]} for {r[2]} (last: {r[3]!r})" for r in rows) or "none visible"
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        return f"unknown ({type(exc).__name__})"


def _run_locked(engine: Engine, who: str, fn) -> None:
    """``fn(conn)`` in one transaction with the lock timeout; a lock timeout becomes an explanatory ``RuntimeError``."""
    try:
        with engine.begin() as conn:
            conn.execute(text(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'"))
            fn(conn)
    except OperationalError as exc:
        if "lock timeout" not in str(exc) and "LockNotAvailable" not in type(exc.orig).__name__:
            raise
        raise RuntimeError(
            f"cannot clean the committed state after {who or 'a test'}: its locks were not granted within "
            f"{LOCK_TIMEOUT}. A transaction is open on the test database (a module/class-scoped fixture holding an "
            f"uncommitted world, or a leaked connection) while this test COMMITTED; the rows stay until that "
            f"transaction ends. Use db_session (rollback) or the fixture's own connection in such tests. "
            f"Open transactions: {_blockers(engine)}") from exc


@dataclass
class SharedSeed:
    name: str
    schema: str
    tables: list[str]                        # tables that held rows when declared (restored in dependency order)
    sig: dict = field(default_factory=dict)
    owner: str = ""                          # nodeid of the node (module, class, session, test) of the declaring fixture


_ACTIVE: list[SharedSeed] = []
STATS = {"probes": 0, "resets": 0, "restores": 0, "seconds": 0.0, "reset_by": []}
BACKUP_PREFIX = "lmf_seedbak_"


def active_seeds() -> list[SharedSeed]:
    return list(_ACTIVE)


def truncate_all(engine: Engine, who: str = "") -> None:
    """Empty every model table (TRUNCATE ... RESTART IDENTITY CASCADE). Re-validates the target first: raises
    ``db_guard.UnsafeTestDatabase`` (before any connection) unless it is provably a test database. Refuses while a shared
    seed is active (the restart would collide with the restore: use ``check_and_clean``)."""
    db_guard.assert_safe_to_drop(engine.url, os.environ)
    if _ACTIVE:
        raise RuntimeError("truncate_all while a shared seed is active (" + ", ".join(repr(s.name) for s in _ACTIVE)
                           + "): it restarts identities and would drop the shared world; release the seed first or "
                           "use check_and_clean")
    names = ", ".join(_q(t.name) for t in _tables())
    _run_locked(engine, who, lambda conn: conn.execute(text(f"TRUNCATE TABLE {names} RESTART IDENTITY CASCADE")))


def drop_backup_schemas(engine: Engine) -> None:
    """Session start: backup schemas left by an interrupted run (guarded like every destructive statement)."""
    db_guard.assert_safe_to_drop(engine.url, os.environ)
    with engine.begin() as conn:
        for (name,) in conn.execute(text("SELECT nspname FROM pg_namespace WHERE nspname LIKE :p"),
                                    {"p": BACKUP_PREFIX + "%"}).all():
            conn.execute(text(f"DROP SCHEMA {_q(name)} CASCADE"))


def declare_shared_seed(engine: Engine, name: str, owner: str = "") -> Callable[[], None]:
    """Record the committed state NOW as the baseline (call right after the fixture's commit). ``owner``: nodeid of the
    declaring fixture's node (see "Ownership" above). Returns ``release`` (call it first in the fixture's teardown;
    releasing a seed also releases the ones declared after it)."""
    db_guard.assert_safe_to_drop(engine.url, os.environ)
    schema = f"{BACKUP_PREFIX}{len(_ACTIVE)}"
    with engine.begin() as conn:
        conn.execute(text(f"DROP SCHEMA IF EXISTS {_q(schema)} CASCADE"))
        conn.execute(text(f"CREATE SCHEMA {_q(schema)}"))
        sig = signature(conn)
        held = [t.name for t in _tables() if sig[t.name][0]]
        for tn in held:
            conn.execute(text(f"CREATE TABLE {_q(schema)}.{_q(tn)} AS SELECT * FROM public.{_q(tn)}"))
    seed = SharedSeed(name, schema, held, sig, owner)
    _ACTIVE.append(seed)

    def release() -> None:
        _release_from(engine, seed)

    return release


def _release_from(engine: Engine, seed: SharedSeed) -> None:
    if seed in _ACTIVE:
        dropped = _ACTIVE[_ACTIVE.index(seed):]
        del _ACTIVE[_ACTIVE.index(seed):]
        with engine.begin() as conn:
            for s in dropped:
                conn.execute(text(f"DROP SCHEMA IF EXISTS {_q(s.schema)} CASCADE"))


def release_finished(engine: Engine, alive_owners: set[str]) -> list[str]:
    """Release every seed (and the later ones) whose owner node is not in ``alive_owners``; returns their names."""
    for seed in list(_ACTIVE):
        if seed in _ACTIVE and seed.owner not in alive_owners:
            names = [s.name for s in _ACTIVE[_ACTIVE.index(seed):]]
            _release_from(engine, seed)
            return names
    return []


def _restore(engine: Engine, seed: SharedSeed, who: str = "") -> None:
    db_guard.assert_safe_to_drop(engine.url, os.environ)
    with engine.connect() as c:
        have = {r[0] for r in c.execute(text("SELECT table_name FROM information_schema.tables WHERE table_schema = :s"),
                                        {"s": seed.schema})}
    missing = sorted(set(seed.tables) - have)
    if missing:
        raise RuntimeError(f"the backup of shared seed '{seed.name}' (schema {seed.schema}) is gone or incomplete "
                           f"(missing: {missing}): a test dropped or altered it; the committed state could not be "
                           "restored (nothing was truncated)")
    names = ", ".join(_q(t.name) for t in _tables())

    def run(conn) -> None:
        conn.execute(text(f"TRUNCATE TABLE {names} CASCADE"))          # no RESTART: ids handed out stay unique
        for t in _tables():
            if t.name in seed.tables:
                cols = ", ".join(_q(c.name) for c in t.columns)
                conn.execute(text(f"INSERT INTO public.{_q(t.name)} ({cols}) "
                                  f"SELECT {cols} FROM {_q(seed.schema)}.{_q(t.name)}"))

    _run_locked(engine, who, run)


def check_and_clean(engine: Engine, who: str = "") -> bool:
    """Compare the committed state with the baseline (empty, or the last active shared seed). Equal -> False. Otherwise
    clean it (empty baseline: TRUNCATE ... RESTART IDENTITY; seed: truncate and restore the backup rows), verify -> True."""
    db_guard.assert_safe_to_drop(engine.url, os.environ)      # even the read-only probe: nothing touches a non-test target
    t0 = time.perf_counter()
    STATS["probes"] += 1
    try:
        with engine.connect() as conn:
            if _ACTIVE:
                clean = signature(conn) == _ACTIVE[-1].sig
            else:
                clean = is_empty(conn)
        if clean:
            return False
        STATS["resets"] += 1
        STATS["reset_by"].append(who)
        if not _ACTIVE:
            truncate_all(engine, who)
            return True
        seed = _ACTIVE[-1]
        _restore(engine, seed, who)
        STATS["restores"] += 1
        with engine.connect() as conn:
            now = signature(conn)
        if now != seed.sig:
            diff = sorted(k for k in now if now[k] != seed.sig.get(k))
            raise RuntimeError(f"shared seed '{seed.name}' could not be restored exactly (differs in: {diff})")
        return True
    finally:
        STATS["seconds"] += time.perf_counter() - t0
