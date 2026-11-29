"""ownership (owner_id) and research organisation tables (B4.4 U3 + U6)

Revision ID: 7fac1b238e31
Revises: c4f1a8d62e07
Create Date: 2026-11-27 22:00:00

ADDITIVE only (authorised by the user for B4.4):

* a nullable ``owner_id VARCHAR(200)`` (+ index ``ix_<table>_owner_id``) on the user-created tables ``backtests``,
  ``research_runs``, ``experiments``, ``jobs``, ``paper_accounts`` and ``strategy_definitions``. No default, no backfill:
  ``ADD COLUMN`` of a nullable column without a default is a catalog-only change in PostgreSQL (no table rewrite); the
  indexes are built on small tables (no child table such as ``backtest_positions`` is touched). Existing rows keep NULL =
  the legacy / admin account (``LMF_AUTH_LEGACY_ACCOUNT``), never "everyone". ``strategy_definitions``' append-only trigger
  compares a fixed tuple of columns that does not include ``owner_id``: the guard is unchanged (the owner is written on
  insert only).
* five new tables of the research organisation: ``org_projects``, ``org_project_items``, ``org_tags``, ``org_notes``,
  ``org_favorites`` (each with ``owner_id``). Objects are referenced by (object_type, object_id) text, no foreign key.

Nothing here enters config_hash / spec_hash / dataset_hash, a snapshot or a reproduction.

Downgrade drops the five tables (their projects / tags / notes / favourites are LOST) and the six owner columns and
indexes (who owns which row is LOST: every row becomes legacy again). Do not downgrade a hosted database without a decision.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = '7fac1b238e31'
down_revision: Union[str, Sequence[str], None] = 'c4f1a8d62e07'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

OWNED_TABLES = ("backtests", "research_runs", "experiments", "jobs", "paper_accounts", "strategy_definitions")
TYPE_CHECK = "object_type IN ('backtest', 'research_run', 'experiment', 'strategy_definition')"


def _owner() -> sa.Column:
    return sa.Column("owner_id", sa.String(length=200), nullable=True)


def _ts(name: str) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False)


def upgrade() -> None:
    for t in OWNED_TABLES:
        op.add_column(t, _owner())
        op.create_index(f"ix_{t}_owner_id", t, ["owner_id"], unique=False)

    op.create_table(
        "org_projects",
        sa.Column("id", sa.BigInteger(), nullable=False),
        _owner(),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("description", sa.Text(), server_default=sa.text("''"), nullable=False),
        _ts("created_at"),
        _ts("updated_at"),
        sa.CheckConstraint("char_length(name) BETWEEN 1 AND 120", name="ck_org_projects_name"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_org_projects_owner_id", "org_projects", ["owner_id"], unique=False)
    op.create_index("uq_org_projects_owner_name", "org_projects",
                    [sa.text("coalesce(owner_id, '')"), sa.text("lower(name)")], unique=True)

    op.create_table(
        "org_project_items",
        sa.Column("id", sa.BigInteger(), nullable=False),
        _owner(),
        sa.Column("project_id", sa.BigInteger(), nullable=False),
        sa.Column("object_type", sa.String(length=30), nullable=False),
        sa.Column("object_id", sa.String(length=64), nullable=False),
        _ts("added_at"),
        sa.CheckConstraint(TYPE_CHECK, name="ck_org_project_items_type"),
        sa.ForeignKeyConstraint(["project_id"], ["org_projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("project_id", "object_type", "object_id", name="uq_org_project_items"),
    )
    op.create_index("ix_org_project_items_owner_id", "org_project_items", ["owner_id"], unique=False)
    op.create_index("ix_org_project_items_project_id", "org_project_items", ["project_id"], unique=False)
    op.create_index("ix_org_project_items_object", "org_project_items", ["object_type", "object_id"], unique=False)

    op.create_table(
        "org_tags",
        sa.Column("id", sa.BigInteger(), nullable=False),
        _owner(),
        sa.Column("object_type", sa.String(length=30), nullable=False),
        sa.Column("object_id", sa.String(length=64), nullable=False),
        sa.Column("tag", sa.String(length=40), nullable=False),
        _ts("created_at"),
        sa.CheckConstraint(TYPE_CHECK, name="ck_org_tags_type"),
        sa.CheckConstraint("char_length(tag) BETWEEN 1 AND 40", name="ck_org_tags_tag"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_org_tags_owner_id", "org_tags", ["owner_id"], unique=False)
    op.create_index("ix_org_tags_tag", "org_tags", ["tag"], unique=False)
    op.create_index("uq_org_tags", "org_tags",
                    [sa.text("coalesce(owner_id, '')"), sa.text("object_type"), sa.text("object_id"), sa.text("tag")],
                    unique=True)

    op.create_table(
        "org_notes",
        sa.Column("id", sa.BigInteger(), nullable=False),
        _owner(),
        sa.Column("object_type", sa.String(length=30), nullable=False),
        sa.Column("object_id", sa.String(length=64), nullable=False),
        sa.Column("kind", sa.String(length=20), server_default=sa.text("'note'"), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        _ts("created_at"),
        _ts("updated_at"),
        sa.CheckConstraint(TYPE_CHECK, name="ck_org_notes_type"),
        sa.CheckConstraint("kind IN ('note', 'decision')", name="ck_org_notes_kind"),
        sa.CheckConstraint("char_length(body) BETWEEN 1 AND 10000", name="ck_org_notes_body"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_org_notes_owner_id", "org_notes", ["owner_id"], unique=False)
    op.create_index("ix_org_notes_object", "org_notes", ["object_type", "object_id"], unique=False)

    op.create_table(
        "org_favorites",
        sa.Column("id", sa.BigInteger(), nullable=False),
        _owner(),
        sa.Column("object_type", sa.String(length=30), nullable=False),
        sa.Column("object_id", sa.String(length=64), nullable=False),
        _ts("created_at"),
        sa.CheckConstraint(TYPE_CHECK, name="ck_org_favorites_type"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_org_favorites_owner_id", "org_favorites", ["owner_id"], unique=False)
    op.create_index("uq_org_favorites", "org_favorites",
                    [sa.text("coalesce(owner_id, '')"), sa.text("object_type"), sa.text("object_id")], unique=True)


def downgrade() -> None:
    for t in ("org_favorites", "org_notes", "org_tags", "org_project_items", "org_projects"):
        op.drop_table(t)          # their indexes and constraints go with them
    for t in reversed(OWNED_TABLES):
        op.drop_index(f"ix_{t}_owner_id", table_name=t)
        op.drop_column(t, "owner_id")
