"""B4.4: the ONE additive migration ``7fac1b238e31`` (owner_id on six tables + five org tables) on isolated scratch databases.

* the chain: a single head ``7fac1b238e31`` on ``c4f1a8d62e07``;
* upgrade -> downgrade -> upgrade on a database WITH rows: the existing rows stay, get ``owner_id`` NULL (no backfill), and
  downgrade returns every other table / column / constraint / index / trigger exactly to what it was;
* a fresh database straight to head equals the model schema (``create_all`` of the test session) for every touched table,
  in PostgreSQL's own catalog (columns, defaults, constraints, indexes incl. the expression unique indexes).
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine, text

from tests.integration.test_corporate_actions_ledger import _alembic, scratch_db  # noqa: F401  (fixture)
from tests.integration.test_strategy_definitions_migration import _script

pytestmark = pytest.mark.integration
REV, PREV = "7fac1b238e31", "c4f1a8d62e07"
HEAD = "a6c2e9d14b73"            # v2.0 covenants (additive, one new table): this file tests REV itself, so it upgrades to REV
OWNED = ("backtests", "research_runs", "experiments", "jobs", "paper_accounts", "strategy_definitions")
NEW = ("org_projects", "org_project_items", "org_tags", "org_notes", "org_favorites")


def _q(conn, sql, **kw):
    return [tuple(r) for r in conn.execute(text(sql), kw)]


def _catalog(conn, tables) -> dict:
    t = list(tables)
    return {
        "columns": _q(conn, "SELECT table_name, column_name, data_type, character_maximum_length, is_nullable, column_default "
                            "FROM information_schema.columns WHERE table_schema = 'public' AND table_name = ANY(:t) "
                            "ORDER BY table_name, column_name", t=t),     # order: older migrations appended columns
        "constraints": _q(conn, "SELECT conrelid::regclass::text, conname, contype, pg_get_constraintdef(oid) FROM pg_constraint "
                                "WHERE connamespace = 'public'::regnamespace AND conrelid::regclass::text = ANY(:t) ORDER BY 1, 2", t=t),
        "indexes": _q(conn, "SELECT tablename, indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' "
                            "AND tablename = ANY(:t) ORDER BY 1, 2", t=t),
        "triggers": _q(conn, "SELECT tgrelid::regclass::text, tgname, pg_get_triggerdef(oid) FROM pg_trigger WHERE NOT tgisinternal "
                             "AND tgrelid::regclass::text = ANY(:t) ORDER BY 1, 2", t=t),
    }


def _all_but_owner(conn) -> dict:
    """Every table of the schema without the new tables and without the owner_id columns / indexes."""
    return {
        "tables": _q(conn, "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' "
                           "AND NOT (table_name = ANY(:n)) ORDER BY 1", n=list(NEW)),
        "columns": _q(conn, "SELECT table_name, column_name, data_type, is_nullable, column_default FROM information_schema.columns "
                            "WHERE table_schema = 'public' AND NOT (table_name = ANY(:n)) AND column_name <> 'owner_id' "
                            "ORDER BY 1, ordinal_position", n=list(NEW)),
        "constraints": _q(conn, "SELECT conrelid::regclass::text, conname, pg_get_constraintdef(oid) FROM pg_constraint "
                                "WHERE connamespace = 'public'::regnamespace AND NOT (conrelid::regclass::text = ANY(:n)) "
                                "ORDER BY 1, 2", n=list(NEW)),
        "indexes": _q(conn, "SELECT tablename, indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' "
                            "AND NOT (tablename = ANY(:n)) AND indexname NOT LIKE '%owner_id' ORDER BY 1, 2", n=list(NEW)),
        "triggers": _q(conn, "SELECT tgrelid::regclass::text, tgname FROM pg_trigger WHERE NOT tgisinternal ORDER BY 1, 2"),
        "functions": _q(conn, "SELECT proname, md5(pg_get_functiondef(oid)) FROM pg_proc "
                              "WHERE pronamespace = 'public'::regnamespace ORDER BY 1"),
    }


def _seed(c) -> None:
    c.execute(text("INSERT INTO backtests (id, status, config, config_hash, app_version, engine_version, data_snapshot, "
                   "execution_model, warnings) VALUES ('00000000-0000-0000-0000-0000000000b1', 'completed', '{}', "
                   "repeat('a', 64), '0', '0', '{}', 'next_open', '[]')"))
    c.execute(text("INSERT INTO jobs (id, kind, status, params, progress, cancel_requested, origin) VALUES "
                   "('00000000-0000-0000-0000-0000000000a1', 'backtest', 'queued', '{}', 0, false, 'manual')"))
    c.execute(text("INSERT INTO strategy_definitions (key, version, name, grammar_version, tree, definition_hash) "
                   "VALUES ('k', 1, 'x', 1, '{}'::jsonb, repeat('a', 64))"))


def test_single_head_on_the_previous_one():
    script = _script()
    assert script.get_heads() == [HEAD] and script.get_revision(HEAD).down_revision == REV   # v2.0: covenants on top
    rev = script.get_revision(REV)
    assert rev.down_revision == PREV and not rev.branch_labels


def test_upgrade_downgrade_upgrade_keeps_rows_and_touches_nothing_else(scratch_db):
    _alembic(scratch_db, "upgrade", PREV)
    eng = create_engine(scratch_db)
    with eng.begin() as c:
        _seed(c)
    with eng.connect() as c:
        before = _all_but_owner(c)
        assert not _q(c, "SELECT 1 FROM information_schema.columns WHERE column_name = 'owner_id'")
    _alembic(scratch_db, "upgrade", REV)
    with eng.connect() as c:
        assert c.scalar(text("SELECT version_num FROM alembic_version")) == REV
        assert _all_but_owner(c) == before                                     # only owner_id columns / indexes + new tables
        cols = _q(c, "SELECT table_name, is_nullable, column_default FROM information_schema.columns "
                     "WHERE column_name = 'owner_id' AND table_name = ANY(:t) ORDER BY 1", t=list(OWNED))
        assert cols == [(t, "YES", None) for t in sorted(OWNED)]
        assert {r[0] for r in _q(c, "SELECT table_name FROM information_schema.tables WHERE table_name = ANY(:n)",
                                  n=list(NEW))} == set(NEW)
        # existing rows valid without backfill: still there, owner NULL (= legacy account)
        assert c.scalar(text("SELECT owner_id IS NULL FROM backtests")) is True
        assert c.scalar(text("SELECT owner_id IS NULL FROM jobs")) is True
        assert c.scalar(text("SELECT owner_id IS NULL FROM strategy_definitions")) is True
    with eng.begin() as c:                                                     # new tables usable; append-only guard intact
        c.execute(text("INSERT INTO org_projects (owner_id, name) VALUES ('acct-a', 'P')"))
        c.execute(text("INSERT INTO org_tags (owner_id, object_type, object_id, tag) VALUES "
                       "('acct-a', 'backtest', '00000000-0000-0000-0000-0000000000b1', 'x')"))
    with pytest.raises(Exception, match="append-only"), eng.begin() as c:
        c.execute(text("UPDATE strategy_definitions SET name = 'y'"))
    _alembic(scratch_db, "downgrade", PREV)
    with eng.connect() as c:
        assert c.scalar(text("SELECT version_num FROM alembic_version")) == PREV
        assert _all_but_owner(c) == before
        assert not _q(c, "SELECT 1 FROM information_schema.columns WHERE column_name = 'owner_id'")
        assert c.scalar(text("SELECT count(*) FROM backtests")) == 1 and c.scalar(text("SELECT count(*) FROM jobs")) == 1
    _alembic(scratch_db, "upgrade", REV)                                    # and again
    with eng.connect() as c:
        assert _all_but_owner(c) == before and c.scalar(text("SELECT count(*) FROM org_projects")) == 0
    eng.dispose()


def test_fresh_database_to_head_equals_the_model_schema(scratch_db, db_engine):
    _alembic(scratch_db, "upgrade", REV)
    eng = create_engine(scratch_db)
    with eng.connect() as migrated, db_engine.connect() as modelled:
        mig, mod = _catalog(migrated, NEW), _catalog(modelled, NEW)            # the new tables: everything
        # the six existing tables: what THIS migration adds (older migrations named a few old constraints differently from
        # the model, e.g. jobs' schedule_key unique - not ours, left as is)
        own = [_catalog(c, OWNED) for c in (migrated, modelled)]
    eng.dispose()
    for part in mig:
        assert mig[part] == mod[part], part
    mine = [({"columns": [r for r in o["columns"] if r[1] == "owner_id"],
              "indexes": [r for r in o["indexes"] if r[1].endswith("_owner_id")]}) for o in own]
    assert mine[0] == mine[1] and len(mine[0]["columns"]) == len(OWNED) == len(mine[0]["indexes"])
    idx = {i[1]: i[2] for i in mig["indexes"] + mine[0]["indexes"]}
    assert "COALESCE(owner_id, ''::character varying)" in idx["uq_org_projects_owner_name"]
    assert "lower((name)::text)" in idx["uq_org_projects_owner_name"]
    assert all(f"ix_{t}_owner_id" in idx for t in OWNED + NEW)
