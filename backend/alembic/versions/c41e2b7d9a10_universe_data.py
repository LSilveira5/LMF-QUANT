"""point-in-time asset attributes and universe memberships (B2)

Revision ID: c41e2b7d9a10
Revises: 7a22cd4b4fc4
Create Date: 2026-09-24 12:00:00
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'c41e2b7d9a10'
down_revision: Union[str, Sequence[str], None] = '7a22cd4b4fc4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'asset_attributes',
        sa.Column('asset_id', sa.Integer(), sa.ForeignKey('assets.id', ondelete='CASCADE'), nullable=False),
        sa.Column('attribute', sa.String(length=40), nullable=False),
        sa.Column('valid_from', sa.Date(), nullable=False),
        sa.Column('value_num', sa.Double(), nullable=True),
        sa.Column('value_text', sa.String(length=200), nullable=True),
        sa.Column('source', sa.String(length=200), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('asset_id', 'attribute', 'valid_from'),
    )
    op.create_table(
        'universe_memberships',
        sa.Column('set_code', sa.String(length=40), nullable=False),
        sa.Column('asset_id', sa.Integer(), sa.ForeignKey('assets.id', ondelete='CASCADE'), nullable=False),
        sa.Column('start_date', sa.Date(), nullable=False),
        sa.Column('end_date', sa.Date(), nullable=True),
        sa.Column('source', sa.String(length=200), nullable=False),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('set_code', 'asset_id', 'start_date'),
    )


def downgrade() -> None:
    op.drop_table('universe_memberships')
    op.drop_table('asset_attributes')
