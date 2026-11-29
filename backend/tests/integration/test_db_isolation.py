"""B4.1.0c (LOW-5): the committed-state isolation of the test database (``tests/db_state.py``, ``tests/conftest.py``).

Every test here starts from, and leaves, an empty database whatever ran before (the post-test hook of conftest looks at the
database, not at module boundaries). The tests drive ``check_and_clean`` directly so they do not depend on the order of the
other tests; the ``test_leak_*`` tests additionally prove the hook itself: the first commits a row and ends, the second
finds the database empty. (Run in any order they stay green: an empty start is the invariant being asserted.)"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from lmf_quant.database.models import DataProvider
from tests import db_state

pytestmark = pytest.mark.integration


def _providers(engine) -> list[str]:
    with Session(engine) as s:
        return sorted(s.scalars(select(DataProvider.code)))


def _ids(engine) -> list[tuple[int, str]]:
    with Session(engine) as s:
        return sorted(s.execute(select(DataProvider.id, DataProvider.code)).all())


def _commit_provider(engine, code: str) -> int:
    with Session(engine) as s:
        p = DataProvider(code=code, name=code)
        s.add(p)
        s.commit()
        return p.id


def test_the_database_is_empty_when_a_test_starts(db_engine):
    assert _providers(db_engine) == []
    with db_engine.connect() as c:
        assert db_state.is_empty(c)


def test_leak_commits_a_row_and_the_hook_removes_it_after_the_test(db_engine):
    _commit_provider(db_engine, "leak-a")
    assert _providers(db_engine) == ["leak-a"]          # visible now; conftest's teardown hook cleans it after this test


def test_leak_the_row_of_the_previous_test_is_gone(db_engine):
    assert _providers(db_engine) == []


def test_a_clean_state_costs_a_probe_and_no_truncate(db_engine):
    before = dict(db_state.STATS)
    assert db_state.check_and_clean(db_engine, "t") is False
    assert db_state.STATS["resets"] == before["resets"] and db_state.STATS["probes"] == before["probes"] + 1


def test_a_commit_from_any_engine_or_session_is_detected_and_truncated(db_engine):
    from sqlalchemy import create_engine

    other = create_engine(db_engine.url)                  # a second engine (as a worker process would have)
    try:
        with Session(other) as s:
            s.add(DataProvider(code="from-other-engine", name="x"))
            s.commit()
        with db_engine.begin() as c:                      # and a raw connection
            c.execute(text("INSERT INTO data_providers (code, name, requires_api_key, capabilities) VALUES ('raw', 'raw', false, '{}')"))
        assert _providers(db_engine) == ["from-other-engine", "raw"]
        assert db_state.check_and_clean(db_engine, "t") is True
        assert _providers(db_engine) == []
    finally:
        other.dispose()


def test_identities_restart_after_a_reset(db_engine):
    first = _commit_provider(db_engine, "id-a")
    assert db_state.check_and_clean(db_engine, "t") is True
    assert _commit_provider(db_engine, "id-a") == first   # RESTART IDENTITY: the same key again
    assert db_state.check_and_clean(db_engine, "t") is True


def test_uncommitted_work_is_invisible_and_costs_nothing(db_session, db_engine):
    db_session.add(DataProvider(code="uncommitted", name="x"))
    db_session.flush()
    assert db_state.check_and_clean(db_engine, "t") is False      # the probe uses another connection: only committed rows
    assert db_session.scalar(select(func.count()).select_from(DataProvider)) == 1


def test_a_shared_seed_survives_tests_that_leave_it_alone_and_is_restored_after_one_that_does_not(db_engine, shared_seed, request):
    with Session(db_engine) as s:                          # the sequences have drifted before the seed (rolled-back tests do that)
        for _ in range(3):
            s.add(DataProvider(code="drift", name="x"))
            s.flush()
            s.rollback()
        s.add_all([DataProvider(code="seed-1", name="s"), DataProvider(code="seed-2", name="s")])
        s.commit()
    release = shared_seed("isolation test seed", request)
    try:
        ids = _ids(db_engine)
        assert ids[0][0] > 1                                # drifted: the restored keys must still be the original ones
        assert db_state.check_and_clean(db_engine, "t") is False and _providers(db_engine) == ["seed-1", "seed-2"]
        # a "test" that leaks an extra row: truncated and the shared rows restored with the SAME primary keys
        leaked = _commit_provider(db_engine, "leaked")
        assert db_state.check_and_clean(db_engine, "t") is True
        assert _providers(db_engine) == ["seed-1", "seed-2"] and _ids(db_engine) == ids
        assert _commit_provider(db_engine, "after") > leaked        # sequences are never rewound: no key handed out twice
        assert db_state.check_and_clean(db_engine, "t") is True
        # one that deletes a shared row
        with Session(db_engine) as s:
            s.execute(text("DELETE FROM data_providers WHERE code = 'seed-1'"))
            s.commit()
        assert db_state.check_and_clean(db_engine, "t") is True and _ids(db_engine) == ids
        # one that EDITS a shared row
        with Session(db_engine) as s:
            s.execute(text("UPDATE data_providers SET name = 'edited' WHERE code = 'seed-2'"))
            s.commit()
        assert db_state.check_and_clean(db_engine, "t") is True
        with Session(db_engine) as s:
            assert s.scalar(select(DataProvider.name).where(DataProvider.code == "seed-2")) == "s"
        assert db_state.check_and_clean(db_engine, "t") is False
        with db_engine.connect() as c:                      # the backup schema exists while the seed is active
            assert c.scalar(text("SELECT count(*) FROM pg_namespace WHERE nspname LIKE 'lmf_seedbak_%'")) == 1
    finally:
        release()
    with db_engine.connect() as c:                          # ... and is gone after release
        assert c.scalar(text("SELECT count(*) FROM pg_namespace WHERE nspname LIKE 'lmf_seedbak_%'")) == 0
    assert db_state.check_and_clean(db_engine, "t") is True        # released: the baseline is empty again
    assert _providers(db_engine) == [] and db_state.check_and_clean(db_engine, "t") is False


def test_nested_seeds_restore_the_last_state_and_are_released_together(db_engine, shared_seed, request):
    _commit_provider(db_engine, "base")
    r1 = shared_seed("base", request)
    _commit_provider(db_engine, "top")
    r2 = shared_seed("top", request)
    try:
        ids = _ids(db_engine)
        _commit_provider(db_engine, "leak")
        assert db_state.check_and_clean(db_engine, "t") is True and _ids(db_engine) == ids
        r1()                                   # releasing the lower seed releases the one declared after it
        assert db_state.active_seeds() == []
        r2()                                   # idempotent
    finally:
        db_state.truncate_all(db_engine)
    assert db_state.check_and_clean(db_engine, "t") is False


def test_leftover_backup_schemas_of_an_interrupted_run_are_dropped_at_session_start(db_engine):
    with db_engine.begin() as c:
        c.execute(text('CREATE SCHEMA "lmf_seedbak_9"'))
        c.execute(text('CREATE TABLE "lmf_seedbak_9".x AS SELECT 1 AS a'))
    db_state.drop_backup_schemas(db_engine)
    with db_engine.connect() as c:
        assert c.scalar(text("SELECT count(*) FROM pg_namespace WHERE nspname LIKE 'lmf_seedbak_%'")) == 0


# --- B4.1.0c independent audit (LOW-1, LOW-2, LOW-4, LOW-5, INFO): regressions for the fixes --------------------------------

def _cf(db_engine):
    """The conftest module pytest itself loaded (same globals: ``_ENGINE``, ``_LOCK_CONN``)."""
    from tests import conftest as cf

    assert cf._ENGINE is db_engine
    return cf


def _fake_item(chain=()):
    return SimpleNamespace(nodeid="fake.py::t", fixturenames=["db_engine"], get_closest_marker=lambda name: None,
                           listchain=lambda: [SimpleNamespace(nodeid=c) for c in chain])


def _backup_schemas(engine) -> int:
    with engine.connect() as c:
        return c.scalar(text("SELECT count(*) FROM pg_namespace WHERE nspname LIKE 'lmf_seedbak_%'"))


def test_the_probe_runs_even_when_a_fixture_teardown_raises(db_engine):
    """LOW-1: the teardown wrapper re-raises the teardown error AND still cleans what the test committed."""
    cf = _cf(db_engine)
    _commit_provider(db_engine, "teardown-leak")
    hook = cf.pytest_runtest_teardown(_fake_item(), None)
    next(hook)
    with pytest.raises(RuntimeError, match="teardown boom"):
        hook.throw(RuntimeError("teardown boom"))
    assert _providers(db_engine) == []


def test_a_seed_whose_owner_finished_is_released_loudly_and_the_state_cleaned(db_engine, shared_seed):
    """LOW-2: a seed that nobody releases dies with its owner node (the last test of the owner ERRORS naming it)."""
    cf = _cf(db_engine)
    _commit_provider(db_engine, "stale-seed-row")
    shared_seed("STALE-SEED", SimpleNamespace(node=SimpleNamespace(nodeid="fake_module.py")))      # never released
    assert [s.name for s in db_state.active_seeds()] == ["STALE-SEED"]
    cf._after_test(_fake_item(), _fake_item(chain=["fake_module.py"]))             # the owner goes on: nothing happens
    assert [s.name for s in db_state.active_seeds()] == ["STALE-SEED"] and _providers(db_engine) == ["stale-seed-row"]
    with pytest.raises(RuntimeError, match="STALE-SEED"):                           # the owner is over
        cf._after_test(_fake_item(), _fake_item(chain=["other.py"]))
    assert db_state.active_seeds() == [] and _providers(db_engine) == [] and _backup_schemas(db_engine) == 0


def test_truncate_all_refuses_while_a_seed_is_active(db_engine, shared_seed, request):
    """LOW-2: its RESTART IDENTITY would make a later restore collide with ids handed out meanwhile."""
    _commit_provider(db_engine, "seed-row")
    release = shared_seed("ACTIVE", request)
    try:
        with pytest.raises(RuntimeError, match="shared seed is active"):
            db_state.truncate_all(db_engine)
        assert _providers(db_engine) == ["seed-row"]
    finally:
        release()
        db_state.truncate_all(db_engine)


def test_a_commit_beside_an_open_transaction_fails_with_a_clear_message(db_engine, monkeypatch):
    """LOW-4: TRUNCATE cannot get its locks while a module-scoped transaction is open: say so, naming test and holders."""
    monkeypatch.setattr(db_state, "LOCK_TIMEOUT", "1s")
    conn = db_engine.connect()
    trans = conn.begin()
    conn.execute(text("INSERT INTO data_providers (code, name, requires_api_key, capabilities) "
                      "VALUES ('open-txn', 'x', false, '{}')"))
    try:
        _commit_provider(db_engine, "committed-beside")
        with pytest.raises(RuntimeError, match="transaction is open") as ei:
            db_state.check_and_clean(db_engine, "some_module.py::some_test")
        assert "some_module.py::some_test" in str(ei.value) and "pid " in str(ei.value)
    finally:
        trans.rollback()
        conn.close()
    assert db_state.check_and_clean(db_engine, "t") is True and _providers(db_engine) == []     # cleanable afterwards


def test_a_dropped_backup_schema_gives_a_clear_error_and_truncates_nothing(db_engine, shared_seed, request):
    """LOW-5."""
    _commit_provider(db_engine, "seed-row")
    release = shared_seed("BACKUP-LOST", request)
    try:
        with db_engine.begin() as c:
            c.execute(text(f'DROP SCHEMA "{db_state.active_seeds()[-1].schema}" CASCADE'))
        _commit_provider(db_engine, "leak")
        with pytest.raises(RuntimeError, match="backup of shared seed 'BACKUP-LOST'.*gone"):
            db_state.check_and_clean(db_engine, "t")
        assert _providers(db_engine) == ["leak", "seed-row"]                         # atomic: nothing was truncated
    finally:
        release()
    assert db_state.check_and_clean(db_engine, "t") is True and _providers(db_engine) == []


def test_a_second_session_on_the_same_database_is_refused(db_engine):
    """INFO: the session holds an advisory lock on the test database; another run on it exits instead of wrecking it."""
    cf = _cf(db_engine)
    assert cf._LOCK_CONN is not None
    with pytest.raises(db_state.DatabaseInUse, match="another pytest session"):
        db_state.acquire_session_lock(db_engine)
