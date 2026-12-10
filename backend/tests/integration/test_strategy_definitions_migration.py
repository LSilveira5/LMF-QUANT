"""B4.1.3b: the ONE additive migration ``c4f1a8d62e07`` (strategy_definitions) on isolated scratch databases.

* the chain: a single head, ``c4f1a8d62e07`` on ``f2b7d4a9c615``;
* upgrade -> downgrade -> upgrade (empty and with rows in other tables): nothing but ``strategy_definitions`` (and its guard
  function) appears and disappears; no other table / column / constraint / index changes; existing rows stay;
* the migrated schema is the model's (the ``create_all`` database of the test session): columns, constraints, indexes,
  trigger and function text compared in PostgreSQL's own catalog, so the tests that build the schema from the model and the
  deployment that applies the migration run the same table;
* append-only holds on the MIGRATED table (the trigger is part of the migration, not only of ``create_all``).
"""

from __future__ import annotations

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

from lmf_quant.database.models import (
    STRATEGY_DEFINITIONS_GUARD_FUNCTION,
    STRATEGY_DEFINITIONS_GUARD_TRIGGER,
)
from tests.integration.test_corporate_actions_ledger import _alembic, scratch_db  # noqa: F401  (fixture)

pytestmark = pytest.mark.integration
REV, PREV = "c4f1a8d62e07", "f2b7d4a9c615"
T = "strategy_definitions"


def _script() -> ScriptDirectory:
    import os

    here = os.path.dirname(__file__)
    return ScriptDirectory.from_config(Config(os.path.join(here, "..", "..", "alembic.ini")))


def test_the_migration_is_the_single_head_on_the_previous_one():
    script = _script()
    assert REV in {r.revision for r in script.walk_revisions()}         # B4.4: the head moved to 7fac1b238e31 (on REV)
    assert script.get_revision("7fac1b238e31").down_revision == REV and script.get_heads() == ["a6c2e9d14b73"]
    rev = script.get_revision(REV)
    assert rev.down_revision == PREV and not rev.branch_labels
    assert [r.revision for r in script.walk_revisions()][2:4] == [REV, PREV]      # [0] v2.0 covenants, [1] B4.4


def test_the_guard_sql_of_the_migration_is_the_models():
    import importlib.util
    import pathlib

    path = pathlib.Path(_script().get_revision(REV).path)
    spec = importlib.util.spec_from_file_location("mig", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.GUARD_FUNCTION == STRATEGY_DEFINITIONS_GUARD_FUNCTION
    assert mod.GUARD_TRIGGER == STRATEGY_DEFINITIONS_GUARD_TRIGGER


def _catalog(conn) -> dict:
    """The table as PostgreSQL itself describes it (names, types, defaults, constraints, indexes, trigger, function)."""
    q = lambda sql: [tuple(r) for r in conn.execute(text(sql))]            # noqa: E731
    return {
        "columns": q("SELECT column_name, data_type, character_maximum_length, is_nullable, column_default "
                     "FROM information_schema.columns WHERE table_name = 'strategy_definitions' ORDER BY ordinal_position"),
        "constraints": q("SELECT conname, contype, pg_get_constraintdef(oid) FROM pg_constraint "
                         "WHERE conrelid = 'strategy_definitions'::regclass ORDER BY conname"),
        "indexes": q("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'strategy_definitions' ORDER BY indexname"),
        "triggers": q("SELECT tgname, pg_get_triggerdef(oid) FROM pg_trigger "
                      "WHERE tgrelid = 'strategy_definitions'::regclass AND NOT tgisinternal ORDER BY tgname"),
        "function": q("SELECT pg_get_functiondef(oid) FROM pg_proc WHERE proname = 'strategy_definitions_guard'"),
    }


def _others(conn) -> dict:
    """Everything of every OTHER table, to prove the migration touches nothing else."""
    q = lambda sql: [tuple(r) for r in conn.execute(text(sql))]            # noqa: E731
    return {
        "tables": q("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' "
                    "AND table_name <> 'strategy_definitions' ORDER BY table_name"),
        "columns": q("SELECT table_name, column_name, data_type, is_nullable, column_default FROM information_schema.columns "
                     "WHERE table_schema = 'public' AND table_name <> 'strategy_definitions' "
                     "ORDER BY table_name, ordinal_position"),
        "constraints": q("SELECT conrelid::regclass::text, conname, pg_get_constraintdef(oid) FROM pg_constraint "
                         "WHERE connamespace = 'public'::regnamespace AND conrelid::regclass::text <> 'strategy_definitions' "
                         "ORDER BY 1, 2"),
        "indexes": q("SELECT tablename, indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' "
                     "AND tablename <> 'strategy_definitions' ORDER BY 1, 2"),
        "triggers": q("SELECT tgrelid::regclass::text, tgname FROM pg_trigger WHERE NOT tgisinternal "
                      "AND tgrelid::regclass::text <> 'strategy_definitions' ORDER BY 1, 2"),
    }


def test_upgrade_downgrade_upgrade_touches_nothing_else(scratch_db):
    _alembic(scratch_db, "upgrade", PREV)
    eng = create_engine(scratch_db)
    with eng.begin() as c:                                                  # an existing database with data
        c.execute(text("INSERT INTO data_providers (code, name, requires_api_key, capabilities) VALUES ('keep', 'kept', false, '{}')"))
    with eng.connect() as c:
        before = _others(c)
        assert c.scalar(text("SELECT version_num FROM alembic_version")) == PREV
        assert T not in inspect(c).get_table_names()
        assert not c.scalar(text("SELECT count(*) FROM pg_proc WHERE proname = 'strategy_definitions_guard'"))
    _alembic(scratch_db, "upgrade", REV)                                    # B4.4: REV, no longer the head
    with eng.connect() as c:
        assert c.scalar(text("SELECT version_num FROM alembic_version")) == REV
        assert T in inspect(c).get_table_names()
        assert _others(c) == before                                          # ONE new table, nothing else moved
        assert c.scalar(text("SELECT count(*) FROM strategy_definitions")) == 0
        assert c.scalar(text("SELECT name FROM data_providers WHERE code = 'keep'")) == "kept"
    with eng.begin() as c:
        c.execute(text("INSERT INTO strategy_definitions (key, version, name, grammar_version, tree, definition_hash) "
                       "VALUES ('k', 1, 'x', 1, '{}'::jsonb, repeat('a', 64))"))
    _alembic(scratch_db, "downgrade", PREV)                                  # drops the table (and its rows) and the function
    with eng.connect() as c:
        assert c.scalar(text("SELECT version_num FROM alembic_version")) == PREV
        assert T not in inspect(c).get_table_names()
        assert not c.scalar(text("SELECT count(*) FROM pg_proc WHERE proname = 'strategy_definitions_guard'"))
        assert _others(c) == before
        assert c.scalar(text("SELECT name FROM data_providers WHERE code = 'keep'")) == "kept"
    _alembic(scratch_db, "upgrade", REV)                                     # and again
    with eng.connect() as c:
        assert T in inspect(c).get_table_names() and c.scalar(text("SELECT count(*) FROM strategy_definitions")) == 0
        assert _others(c) == before
    eng.dispose()


def test_a_fresh_database_straight_to_head_equals_the_model_schema(scratch_db, db_engine):
    _alembic(scratch_db, "upgrade", "head")
    eng = create_engine(scratch_db)
    with eng.connect() as migrated, db_engine.connect() as modelled:
        mig, mod = _catalog(migrated), _catalog(modelled)
    eng.dispose()
    for part in mig:
        assert mig[part] == mod[part], part
    assert [r[0] for r in mig["columns"]] == ["id", "key", "version", "name", "description", "grammar_version", "tree",
                                              "definition_hash", "parent_id", "created_at", "archived_at",
                                              "owner_id"]     # B4.4 U6 (7fac1b238e31)
    assert {c[0] for c in mig["constraints"]} == {
        "strategy_definitions_pkey", "strategy_definitions_parent_id_fkey", "uq_strategy_definitions_key_version",
        "ck_strategy_definitions_version", "ck_strategy_definitions_name", "ck_strategy_definitions_hash"}
    assert {i[0] for i in mig["indexes"]} == {"strategy_definitions_pkey", "uq_strategy_definitions_key_version",
                                              "ix_strategy_definitions_definition_hash",
                                              "ix_strategy_definitions_owner_id"}     # B4.4 U6 (7fac1b238e31)
    assert [t[0] for t in mig["triggers"]] == ["strategy_definitions_guard"] and len(mig["function"]) == 1


def test_the_migrated_table_is_append_only_too(scratch_db):
    _alembic(scratch_db, "upgrade", "head")
    eng = create_engine(scratch_db)
    with eng.begin() as c:
        c.execute(text("INSERT INTO strategy_definitions (key, version, name, grammar_version, tree, definition_hash) "
                       "VALUES ('k', 1, 'x', 1, '{}'::jsonb, repeat('a', 64))"))
        assert c.scalar(text("SELECT created_at IS NOT NULL AND description = '' AND archived_at IS NULL FROM strategy_definitions"))
    for sql in ("UPDATE strategy_definitions SET name = 'y'", "UPDATE strategy_definitions SET tree = '[]'::jsonb",
                "DELETE FROM strategy_definitions"):
        with pytest.raises(IntegrityError, match="append-only"), eng.begin() as c:
            c.execute(text(sql))
    with eng.begin() as c:
        c.execute(text("UPDATE strategy_definitions SET archived_at = now()"))
        c.execute(text("UPDATE strategy_definitions SET archived_at = NULL"))
    with eng.begin() as c:
        assert c.scalar(text("SELECT count(*) FROM strategy_definitions")) == 1
    eng.dispose()


def test_the_session_schema_of_the_model_has_the_table_and_the_guard(db_engine):
    with db_engine.connect() as c:
        assert T in inspect(c).get_table_names()
        assert c.scalar(text("SELECT count(*) FROM pg_trigger WHERE tgname = 'strategy_definitions_guard' AND NOT tgisinternal")) == 1
