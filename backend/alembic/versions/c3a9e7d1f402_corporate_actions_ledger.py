"""Corporate-actions ledger (B3.6.1): append-only table ``corporate_actions``

Revision ID: c3a9e7d1f402
Revises: b7e2c9a41d56
Create Date: 2026-10-17 12:00:00

ADDITIVE: one new table, nothing existing is altered (``price_bars`` / ``source_bars`` keep their embedded event
columns as the only numeric input of the engine). See ``models.CorporateAction``.

* one row = one VERSION of one event reported by one provider for one LISTING (``asset_id``; ``security_id`` copied
  when the listing has one); never updated in content, never deleted (closed with ``superseded_at`` /
  ``superseded_by``);
* partial unique index: at most one CURRENT version per (listing, provider, event_key);
* ``ingestion_id`` -> data_ingestions ON DELETE SET NULL: a full refresh deletes the listing's ingestion rows, never
  the ledger (the lineage is also copied into ``lineage``).

Downgrade drops the table (and with it every recorded event): only for a database that has no ledger to keep.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = 'c3a9e7d1f402'
down_revision: Union[str, Sequence[str], None] = 'b7e2c9a41d56'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TYPES = ("cash_dividend", "split", "reverse_split", "bonus_issue", "stock_dividend", "rights_issue", "capital_return",
         "spin_off", "merger", "reference_factor", "other")
ORIGINS = ("dataset", "embedded_bars", "derived", "user_csv")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def upgrade() -> None:
    jsonb = postgresql.JSONB(astext_type=sa.Text())
    op.create_table(
        'corporate_actions',
        sa.Column('id', sa.BigInteger(), nullable=False),
        sa.Column('asset_id', sa.Integer(), nullable=False),
        sa.Column('security_id', sa.Integer(), nullable=True),
        sa.Column('provider_id', sa.Integer(), nullable=False),
        sa.Column('origin', sa.String(length=20), nullable=False),
        sa.Column('event_key', sa.String(length=160), nullable=False),
        sa.Column('external_ids', jsonb, server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column('action_type', sa.String(length=30), nullable=False),
        sa.Column('subtype', sa.String(length=40), nullable=True),
        sa.Column('status', sa.String(length=15), nullable=False),
        sa.Column('ex_date', sa.Date(), nullable=False),
        sa.Column('record_date', sa.Date(), nullable=True),
        sa.Column('payment_date', sa.Date(), nullable=True),
        sa.Column('effective_date', sa.Date(), nullable=True),
        sa.Column('announcement_date', sa.Date(), nullable=True),
        sa.Column('source_last_cum_date', sa.Date(), nullable=True),
        sa.Column('announced_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('knowledge_basis', sa.String(length=20), nullable=False),
        sa.Column('cash_amount', sa.Double(), nullable=True),
        sa.Column('cash_currency', sa.String(length=10), nullable=True),
        sa.Column('tax_basis', sa.String(length=10), server_default='unknown', nullable=False),
        sa.Column('ratio_new', sa.Double(), nullable=True),
        sa.Column('ratio_old', sa.Double(), nullable=True),
        sa.Column('rights_ratio', sa.Double(), nullable=True),
        sa.Column('rights_price', sa.Double(), nullable=True),
        sa.Column('delivered_amount', sa.Double(), nullable=True),
        sa.Column('delivered_basis', sa.String(length=40), nullable=True),
        sa.Column('field_status', jsonb, server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column('unsupported_reason', sa.Text(), nullable=True),
        sa.Column('quality_flags', jsonb, server_default=sa.text("'[]'::jsonb"), nullable=False),
        sa.Column('payload', jsonb, server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column('lineage', jsonb, server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column('record_hash', sa.String(length=64), nullable=False),
        sa.Column('ingestion_id', sa.BigInteger(), nullable=True),
        sa.Column('first_seen_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('superseded_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('superseded_by', sa.BigInteger(), nullable=True),
        sa.ForeignKeyConstraint(['asset_id'], ['assets.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['security_id'], ['securities.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['provider_id'], ['data_providers.id']),
        sa.ForeignKeyConstraint(['ingestion_id'], ['data_ingestions.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['superseded_by'], ['corporate_actions.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
        sa.CheckConstraint(_in("origin", ORIGINS), name='ck_corporate_actions_origin'),
        sa.CheckConstraint(_in("action_type", TYPES), name='ck_corporate_actions_action_type'),
        sa.CheckConstraint(_in("status", ("announced", "implemented", "cancelled")),
                           name='ck_corporate_actions_status'),
        sa.CheckConstraint(_in("knowledge_basis", ("announcement", "ex_date_fallback")),
                           name='ck_corporate_actions_knowledge_basis'),
        sa.CheckConstraint(_in("tax_basis", ("gross", "net", "unknown")), name='ck_corporate_actions_tax_basis'),
        sa.CheckConstraint("delivered_basis IS NULL OR " + _in("delivered_basis", (
            "per_share_at_event", "split_adjusted_as_of_download")), name='ck_corporate_actions_delivered_basis'),
        sa.CheckConstraint("cash_amount IS NULL OR cash_amount >= 0", name='ck_corporate_actions_cash_non_negative'),
        sa.CheckConstraint("(ratio_new IS NULL OR ratio_new > 0) AND (ratio_old IS NULL OR ratio_old > 0)",
                           name='ck_corporate_actions_ratio_positive'),
        sa.CheckConstraint("(rights_ratio IS NULL OR rights_ratio > 0) AND (rights_price IS NULL OR rights_price > 0)",
                           name='ck_corporate_actions_rights_positive'),
        sa.CheckConstraint("superseded_by IS NULL OR superseded_at IS NOT NULL",
                           name='ck_corporate_actions_superseded_by_closed'),
        sa.CheckConstraint("superseded_at IS NULL OR superseded_at >= first_seen_at",
                           name='ck_corporate_actions_superseded_after_seen'),
    )
    op.create_index('uq_corporate_actions_current_event', 'corporate_actions', ['asset_id', 'provider_id', 'event_key'],
                    unique=True, postgresql_where=sa.text('superseded_at IS NULL'))
    op.create_index('ix_corporate_actions_asset_ex_date', 'corporate_actions', ['asset_id', 'ex_date'])
    op.create_index(op.f('ix_corporate_actions_security_id'), 'corporate_actions', ['security_id'])
    op.create_index(op.f('ix_corporate_actions_provider_id'), 'corporate_actions', ['provider_id'])
    op.create_index(op.f('ix_corporate_actions_ingestion_id'), 'corporate_actions', ['ingestion_id'])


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
    _refuse_if_data("corporate_actions")
    op.drop_index(op.f('ix_corporate_actions_ingestion_id'), table_name='corporate_actions')
    op.drop_index(op.f('ix_corporate_actions_provider_id'), table_name='corporate_actions')
    op.drop_index(op.f('ix_corporate_actions_security_id'), table_name='corporate_actions')
    op.drop_index('ix_corporate_actions_asset_ex_date', table_name='corporate_actions')
    op.drop_index('uq_corporate_actions_current_event', table_name='corporate_actions',
                  postgresql_where=sa.text('superseded_at IS NULL'))
    op.drop_table('corporate_actions')
