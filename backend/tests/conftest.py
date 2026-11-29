"""Shared fixtures. Integration tests use a dedicated database (``lmf_quant_test<N>`` / ``*_test``) on an isolated test
server and run each test inside a transaction that is rolled back afterwards.

HARD GUARD (B4.1.0b): the fixtures below ``drop_all`` the test database, so the target must be provably not the live one.
``LMF_TEST_DATABASE_URL`` is mandatory and validated by ``tests/db_guard.py`` before any connection (``pytest.exit`` on
violation); there is no fallback derived from the application URL. Use the isolated runners (lmf-testpg).

ISOLATION (B4.1.0c): committed state is cleaned per TEST by looking at the database, never by module boundaries or by
order: see ``tests/db_state.py`` (session-start reset, post-test probe + guarded TRUNCATE, declared shared seeds)."""

from __future__ import annotations

import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from lmf_quant.config import get_settings
from lmf_quant.database.models import Base
from tests import db_guard, db_state
from tests.public_skips import *  # noqa: F401,F403 - public copy: explicit skips with reasons

_DB_FIXTURES = {"db_engine", "db_session"}
_ENGINE = None        # the guarded session engine (set once by _prepare_database); None until a DB test is selected
_LOCK_CONN = None     # the connection holding the session advisory lock of the test database (db_state.acquire_session_lock)


def _test_url() -> str:
    """The verified test URL; exits the whole pytest run (no credentials printed) if it is not provably isolated."""
    try:
        return db_guard.resolve_test_target(os.environ, get_settings().database_url)
    except db_guard.UnsafeTestDatabase as exc:
        pytest.exit(f"REFUSING TO RUN: unsafe test database: {exc}", returncode=3)


def _reaches_db(item) -> bool:
    return bool(item.get_closest_marker("integration") or _DB_FIXTURES & set(getattr(item, "fixturenames", ())))


def pytest_collection_finish(session):
    """Before any test runs: if any selected test can reach a database, the target must pass the guard, and the
    database is reset to a pristine schema (session-start reset: leftovers of an interrupted run are gone before the
    first test, whichever test runs first and even if no test requests ``db_engine``)."""
    if os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.exit("pytest-xdist on a shared test database is not supported (workers would reset each other): run "
                    "parallel suites on different databases (runners r1..r5)", returncode=3)
    if not any(_reaches_db(i) for i in session.items):
        return
    _test_url()
    try:
        _prepare_database()
    except pytest.skip.Exception:
        pass                      # PostgreSQL unavailable: the db_engine fixture reports the skip per test


def _prepare_database():
    """Create the test database if missing, then drop and recreate every model table. Idempotent; guarded."""
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    url = make_url(_test_url())
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            db_guard.assert_server_is_not_live(conn.scalars(text("SELECT datname FROM pg_database")).all())
            exists = conn.scalar(text("SELECT 1 FROM pg_database WHERE datname = :n"),
                                 {"n": url.database})
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    except db_guard.UnsafeTestDatabase as exc:   # before any CREATE/DROP; not swallowed by the skip below (Exit is an Exception)
        pytest.exit(f"REFUSING TO RUN: unsafe test database: {exc}", returncode=3)
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"PostgreSQL not available for integration tests: {exc}")
    finally:
        admin.dispose()
    try:
        db_guard.assert_safe_to_drop(url, os.environ)
    except db_guard.UnsafeTestDatabase as exc:
        pytest.exit(f"REFUSING TO RUN: unsafe test database: {exc}", returncode=3)
    engine = create_engine(url)
    global _LOCK_CONN
    try:
        _LOCK_CONN = db_state.acquire_session_lock(engine)     # BEFORE any drop: a second run on this DB must not wreck us
    except db_state.DatabaseInUse as exc:
        engine.dispose()
        pytest.exit(f"REFUSING TO RUN: {exc}", returncode=3)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    db_state.drop_backup_schemas(engine)         # shared-seed backups of an interrupted run
    _ENGINE = engine
    return engine


@pytest.fixture(scope="session")
def db_engine():
    engine = _prepare_database()
    yield engine
    global _ENGINE, _LOCK_CONN
    try:
        for name in db_state.release_finished(engine, set()):     # seeds nobody released: loud below
            print(f"\nshared seed(s) still active at the end of the session, released: {name}")
        db_state.check_and_clean(engine, "session end")      # leave the database empty for whoever uses it next
    finally:
        _ENGINE = None
        if _LOCK_CONN is not None:
            _LOCK_CONN.close()
            _LOCK_CONN = None
        engine.dispose()


@pytest.fixture(scope="session")
def shared_seed(db_engine):
    """Declare a COMMITTED world that the tests of a module intentionally share (module-scoped fixtures). Call
    ``release = shared_seed(name, request)`` right after the fixture's commit (``request`` is the declaring fixture's own
    ``request``: its node owns the seed) and ``release()`` first in its teardown. While it is active the baseline of the
    per-test cleanup is that state (not "empty"): a test that leaves anything else committed gets the shared rows restored
    from a backup (same primary keys). A seed whose owner finishes without releasing it is released by the teardown hook
    with an ERROR naming it; see ``tests/db_state.py``."""
    def declare(name, request):
        return db_state.declare_shared_seed(db_engine, name, request.node.nodeid)

    return declare


def _after_test(item, nextitem) -> None:
    """The post-test isolation step (see ``pytest_runtest_teardown``)."""
    if _ENGINE is None or not _reaches_db(item):
        return
    alive = {n.nodeid for n in nextitem.listchain()} if nextitem is not None else set()
    try:
        stale = db_state.release_finished(_ENGINE, alive)
        db_state.check_and_clean(_ENGINE, item.nodeid)
    except db_guard.UnsafeTestDatabase as exc:
        pytest.exit(f"REFUSING TO RUN: unsafe test database: {exc}", returncode=3)
    if stale:
        raise RuntimeError(f"shared seed(s) {stale} were never released by the fixture that declared them (its setup "
                           "failed after shared_seed(), or its teardown did not call release()): released here, the "
                           "committed state was cleaned")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """After EVERY test that can reach the database (its function-scoped fixtures are already torn down; this runs in a
    ``finally``, so also when the test, its setup or a fixture TEARDOWN failed): release the seeds of finished owners and
    drop whatever the test committed. Module-scoped fixtures torn down by this very call have already released theirs."""
    try:
        return (yield)
    finally:
        _after_test(item, nextitem)


def pytest_terminal_summary(terminalreporter):
    st = db_state.STATS
    if st["probes"]:
        terminalreporter.write_line(
            f"db isolation: {st['probes']} probes, {st['resets']} resets ({st['restores']} shared-seed restores), "
            f"{st['seconds']:.2f}s in total")
        if st["resets"] and os.environ.get("LMF_TEST_SHOW_RESETS"):
            for who in st["reset_by"]:
                terminalreporter.write_line(f"  reset after: {who}")


@pytest.fixture
def db_session(db_engine):
    conn = db_engine.connect()
    trans = conn.begin()
    session = Session(bind=conn, join_transaction_mode="create_savepoint", expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        trans.rollback()
        conn.close()
