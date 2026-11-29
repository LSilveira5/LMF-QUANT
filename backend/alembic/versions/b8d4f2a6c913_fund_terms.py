"""fund terms of securities (multi-asset blocks 5-6: US and Irish-domiciled ETFs)

Revision ID: b8d4f2a6c913
Revises: a7c3e9f10b24
Create Date: 2026-09-24 22:00:00

Point-in-time fund metadata per security (share class): fund group, issuer, manager, benchmark, UCITS,
distribution policy and frequency, replication, expense ratio, with the source of each row. All
optional; no existing data changes.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'b8d4f2a6c913'
down_revision: Union[str, Sequence[str], None] = 'a7c3e9f10b24'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'fund_terms',
        sa.Column('security_id', sa.Integer(), sa.ForeignKey('securities.id', ondelete='CASCADE'), nullable=False),
        sa.Column('valid_from', sa.Date(), nullable=False),
        sa.Column('fund_group', sa.String(length=200), nullable=True),
        sa.Column('issuer', sa.String(length=200), nullable=True),
        sa.Column('fund_manager', sa.String(length=200), nullable=True),
        sa.Column('benchmark', sa.String(length=200), nullable=True),
        sa.Column('ucits', sa.Boolean(), nullable=True),
        sa.Column('distribution_policy', sa.String(length=10), nullable=True),
        sa.Column('distribution_frequency', sa.String(length=20), nullable=True),
        sa.Column('replication_method', sa.String(length=30), nullable=True),
        sa.Column('expense_ratio', sa.Double(), nullable=True),
        sa.Column('source', sa.String(length=300), nullable=False),
        sa.Column('recorded_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('security_id', 'valid_from'),
    )
    op.create_index('ix_fund_terms_fund_group', 'fund_terms', ['fund_group'])


def downgrade() -> None:
    op.drop_index('ix_fund_terms_fund_group', table_name='fund_terms')
    op.drop_table('fund_terms')
