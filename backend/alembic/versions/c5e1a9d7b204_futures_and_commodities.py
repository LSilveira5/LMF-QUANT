"""futures contracts, open interest and quote units (multi-asset blocks 8-9)

Revision ID: c5e1a9d7b204
Revises: b8d4f2a6c913
Create Date: 2026-09-25 00:30:00

* ``assets.quote_unit``: unit the price refers to (bbl, MMBtu, gal, t...), NULL for existing listings.
* ``price_bars.open_interest``: contracts open at the close (futures); NULL elsewhere.
* ``future_contracts``: terms of individual futures contracts (1:1 with their listing).
No existing data changes.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'c5e1a9d7b204'
down_revision: Union[str, Sequence[str], None] = 'b8d4f2a6c913'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('assets', sa.Column('quote_unit', sa.String(length=20), nullable=True))
    op.add_column('price_bars', sa.Column('open_interest', sa.Double(), nullable=True))
    op.create_table(
        'future_contracts',
        sa.Column('asset_id', sa.Integer(), sa.ForeignKey('assets.id', ondelete='CASCADE'), primary_key=True),
        sa.Column('underlying', sa.String(length=20), nullable=False),
        sa.Column('venue', sa.String(length=20), nullable=False),
        sa.Column('contract_code', sa.String(length=30), nullable=False),
        sa.Column('contract_month', sa.Date(), nullable=False),
        sa.Column('last_trade_date', sa.Date(), nullable=False),
        sa.Column('expiration', sa.Date(), nullable=False),
        sa.Column('first_notice_date', sa.Date(), nullable=True),
        sa.Column('multiplier', sa.Double(), nullable=False),
        sa.Column('multiplier_unit', sa.String(length=20), nullable=False),
        sa.Column('settlement_type', sa.String(length=10), nullable=True),
        sa.Column('source', sa.String(length=300), nullable=False),
        sa.UniqueConstraint('underlying', 'venue', 'contract_month', name='uq_future_contract_month'),
    )
    op.create_index('ix_future_contracts_underlying', 'future_contracts', ['underlying'])


def downgrade() -> None:
    op.drop_index('ix_future_contracts_underlying', table_name='future_contracts')
    op.drop_table('future_contracts')
    op.drop_column('price_bars', 'open_interest')
    op.drop_column('assets', 'quote_unit')
