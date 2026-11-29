"""corporate_action_reconciliation: Brazilian provider events x COTAHIST ESPECI markers (B3.6.6 phase 1)

Revision ID: e5a8c3f1b726
Revises: d7c1a5e3b904
Create Date: 2026-10-22 22:00:00

ADDITIVE only - one new table, no existing table or row changes (the ledger ``corporate_actions`` is untouched, so
its rows, hashes, the dataset snapshots that store them and every number of every run stay byte-identical):

* ``corporate_action_reconciliation``: append-only versioned reconciliation of each Brazilian Yahoo ``.SA`` event with
  the COTAHIST ESPECI ex-marker of its ex-date bar, and of each marker onset that no Yahoo event explains
  (``data.br_event_reconciliation``); one current row per event identity (asset, provider, event_key). It carries the
  derived per-share value AS DELIVERED ON THE EX-DATE (``derived_cash_amount``, field_status ``derived``, formula in
  ``detail``) and the flags ``value_disputed`` / ``split_without_price_evidence``; it is read by run WARNINGS only.

Downgrade drops the table (it FAILS on purpose only if another table references it; nothing else is touched). The
rows are recomputable from the ledger and the held COTAHIST archives, but a downgrade loses the first-seen instants -
do not downgrade a database with data without a decision.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = 'e5a8c3f1b726'
down_revision: Union[str, Sequence[str], None] = 'd7c1a5e3b904'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

CLASSES = ("confirmed", "date_only", "date_shift", "not_covered", "unconfirmed", "marker_without_yahoo")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def upgrade() -> None:
    op.create_table(
        'corporate_action_reconciliation',
        sa.Column('id', sa.BigInteger(), primary_key=True),
        sa.Column('asset_id', sa.Integer(), sa.ForeignKey('assets.id', ondelete='RESTRICT'), nullable=False),
        sa.Column('provider_id', sa.Integer(), sa.ForeignKey('data_providers.id'), nullable=False),
        sa.Column('event_key', sa.String(160), nullable=False),
        sa.Column('corporate_action_id', sa.BigInteger(), sa.ForeignKey('corporate_actions.id', ondelete='RESTRICT')),
        sa.Column('ex_date', sa.Date(), nullable=False),
        sa.Column('action_type', sa.String(30), nullable=False),
        sa.Column('rule_version', sa.String(40), nullable=False),
        sa.Column('reconciliation_class', sa.String(30), nullable=False),
        sa.Column('evidence', sa.String(40)),
        sa.Column('marker_date', sa.Date()),
        sa.Column('marker_code', sa.String(10)),
        sa.Column('marker_especi', sa.String(20)),
        sa.Column('event_kind', sa.String(30)),
        sa.Column('provider_amount', sa.Double()),
        sa.Column('derived_cash_amount', sa.Double()),
        sa.Column('derived_ratio', sa.Double()),
        sa.Column('field_status', postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column('flags', postgresql.JSONB(), server_default=sa.text("'[]'::jsonb"), nullable=False),
        sa.Column('detail', postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column('record_hash', sa.String(64), nullable=False),
        sa.Column('first_seen_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('superseded_at', sa.DateTime(timezone=True)),
        sa.Column('superseded_by', sa.BigInteger(),
                  sa.ForeignKey('corporate_action_reconciliation.id', ondelete='SET NULL')),
        sa.CheckConstraint(_in('reconciliation_class', CLASSES), name='ck_ca_reconciliation_class'),
        sa.CheckConstraint('length(record_hash) = 64', name='ck_ca_reconciliation_record_hash_sha256'),
        sa.CheckConstraint('superseded_by IS NULL OR superseded_at IS NOT NULL',
                           name='ck_ca_reconciliation_superseded_by'),
        sa.CheckConstraint('superseded_at IS NULL OR superseded_at >= first_seen_at',
                           name='ck_ca_reconciliation_superseded'),
    )
    op.create_index('uq_corporate_action_reconciliation_current', 'corporate_action_reconciliation',
                    ['asset_id', 'provider_id', 'event_key'], unique=True,
                    postgresql_where=sa.text('superseded_at IS NULL'))
    op.create_index('ix_corporate_action_reconciliation_asset', 'corporate_action_reconciliation',
                    ['asset_id', 'ex_date'])
    op.create_index('ix_corporate_action_reconciliation_corporate_action_id', 'corporate_action_reconciliation',
                    ['corporate_action_id'])


def _refuse_if_data(*tables: str, column: str | None = None) -> None:
    """Destructive downgrade guard (B3.7): refuse to drop tables/columns that hold data unless
    LMF_ALLOW_DESTRUCTIVE_DOWNGRADE=1. Does not alter the schema or the upgrade path."""
    import os

    if os.environ.get("LMF_ALLOW_DESTRUCTIVE_DOWNGRADE") == "1":
        return
    bind = op.get_bind()
    for t in tables:
        where = f' WHERE "{column}" IS NOT NULL' if column else ""
        n = bind.execute(sa.text(f'SELECT count(*) FROM "{t}"{where}')).scalar()
        if n:
            raise RuntimeError(
                f"Refusing to downgrade: {t} holds {n} row(s) that this downgrade would destroy. "
                "Set LMF_ALLOW_DESTRUCTIVE_DOWNGRADE=1 to proceed deliberately.")


def downgrade() -> None:
    _refuse_if_data("corporate_action_reconciliation")
    op.drop_table('corporate_action_reconciliation')
