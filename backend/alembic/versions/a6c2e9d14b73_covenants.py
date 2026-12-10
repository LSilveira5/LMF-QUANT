"""covenants: rules typed by the user for an issuer (v2.0, covenant monitor)

Revision ID: a6c2e9d14b73
Revises: 7fac1b238e31
Create Date: 2026-12-10 03:00:00

ADDITIVE only: one new table, ``covenants`` (owned: ``owner_id``), with a foreign key to ``companies``. No existing
table is touched. The table holds the rule (metric, operator, threshold, basis, name, note); the outcome of a rule is
computed on request from the fundamentals already stored and is never written.

Nothing here enters config_hash / spec_hash / dataset_hash, a snapshot or a reproduction.

Downgrade drops the table: the rules typed by the users are LOST.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'a6c2e9d14b73'
down_revision: Union[str, Sequence[str], None] = '7fac1b238e31'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "covenants",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("owner_id", sa.String(length=200), nullable=True),
        sa.Column("company_id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("metric", sa.String(length=40), nullable=False),
        sa.Column("operator", sa.String(length=2), nullable=False),
        sa.Column("threshold", sa.Double(), nullable=False),
        sa.Column("basis", sa.String(length=10), server_default=sa.text("'latest'"), nullable=False),
        sa.Column("note", sa.Text(), server_default=sa.text("''"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("operator IN ('<=', '<', '>=', '>')", name="ck_covenants_operator"),
        sa.CheckConstraint("basis IN ('latest', 'fy')", name="ck_covenants_basis"),
        sa.CheckConstraint("char_length(name) BETWEEN 1 AND 120", name="ck_covenants_name"),
        sa.CheckConstraint("char_length(note) <= 2000", name="ck_covenants_note"),
        sa.ForeignKeyConstraint(["company_id"], ["companies.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_covenants_owner_id", "covenants", ["owner_id"], unique=False)
    op.create_index("ix_covenants_company_id", "covenants", ["company_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_covenants_company_id", table_name="covenants")
    op.drop_index("ix_covenants_owner_id", table_name="covenants")
    op.drop_table("covenants")
