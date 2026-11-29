"""paper trading accounts, event log, orders, fills, NAV (B6)

Revision ID: d52f8a1c3e77
Revises: c41e2b7d9a10
Create Date: 2026-09-24 18:00:00
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = 'd52f8a1c3e77'
down_revision: Union[str, Sequence[str], None] = 'c41e2b7d9a10'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

J = postgresql.JSONB(astext_type=sa.Text())
TS = sa.DateTime(timezone=True)


def _account_fk() -> sa.Column:
    return sa.Column('account_id', sa.UUID(), sa.ForeignKey('paper_accounts.id', ondelete='CASCADE'), nullable=False)


def upgrade() -> None:
    op.create_table(
        'paper_accounts',
        sa.Column('id', sa.UUID(), primary_key=True),
        sa.Column('name', sa.String(200), nullable=False),
        sa.Column('config', J, nullable=False),
        sa.Column('initial_cash', sa.Double(), nullable=False),
        sa.Column('status', sa.String(12), nullable=False),
        sa.Column('state', J, nullable=False),
        sa.Column('last_bar', TS, nullable=True),
        sa.Column('next_seq', sa.Integer(), nullable=False),
        sa.Column('engine_version', sa.String(20), nullable=False),
        sa.Column('created_at', TS, server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', TS, server_default=sa.text('now()'), nullable=False),
    )
    op.create_table(
        'paper_events',
        _account_fk(),
        sa.Column('seq', sa.Integer(), nullable=False),
        sa.Column('bar_ts', TS, nullable=True),
        sa.Column('type', sa.String(30), nullable=False),
        sa.Column('payload', J, nullable=False),
        sa.Column('recorded_at', TS, server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('account_id', 'seq'),
    )
    op.create_index('ix_paper_events_bar_ts', 'paper_events', ['bar_ts'])
    op.create_index('ix_paper_events_type', 'paper_events', ['type'])
    op.create_table(
        'paper_orders',
        _account_fk(),
        sa.Column('order_id', sa.Integer(), nullable=False),
        sa.Column('symbol', sa.String(50), nullable=False),
        sa.Column('source', sa.String(12), nullable=False),
        sa.Column('kind', sa.String(10), nullable=False),
        sa.Column('target_value', sa.Double(), nullable=True),
        sa.Column('quantity', sa.Double(), nullable=True),
        sa.Column('limit_price', sa.Double(), nullable=True),
        sa.Column('tif', sa.String(4), nullable=False),
        sa.Column('decided_ts', TS, nullable=False),
        sa.Column('status', sa.String(12), nullable=False),
        sa.Column('filled_quantity', sa.Double(), nullable=False),
        sa.Column('fill_price', sa.Double(), nullable=True),
        sa.Column('closed_ts', TS, nullable=True),
        sa.Column('reason', sa.String(200), nullable=True),
        sa.PrimaryKeyConstraint('account_id', 'order_id'),
    )
    op.create_table(
        'paper_fills',
        sa.Column('id', sa.BigInteger(), primary_key=True, autoincrement=True),
        _account_fk(),
        sa.Column('order_id', sa.Integer(), nullable=False),
        sa.Column('ts', TS, nullable=False),
        sa.Column('symbol', sa.String(50), nullable=False),
        sa.Column('side', sa.String(4), nullable=False),
        sa.Column('quantity', sa.Double(), nullable=False),
        sa.Column('ref_price', sa.Double(), nullable=False),
        sa.Column('fill_price', sa.Double(), nullable=False),
        sa.Column('commission', sa.Double(), nullable=False),
        sa.Column('slippage_cost', sa.Double(), nullable=False),
        sa.Column('source', sa.String(12), nullable=False),
    )
    op.create_index('ix_paper_fills_account_id', 'paper_fills', ['account_id'])
    op.create_table(
        'paper_nav',
        _account_fk(),
        sa.Column('ts', TS, nullable=False),
        sa.Column('cash', sa.Double(), nullable=False),
        sa.Column('equity', sa.Double(), nullable=False),
        sa.Column('positions', J, nullable=False),
        sa.Column('closes', J, nullable=False),
        sa.PrimaryKeyConstraint('account_id', 'ts'),
    )


def downgrade() -> None:
    for t in ('paper_nav', 'paper_fills', 'paper_orders', 'paper_events', 'paper_accounts'):
        op.drop_table(t)
