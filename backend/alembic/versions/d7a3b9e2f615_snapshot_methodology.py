"""dataset snapshot methodology and positive futures multiplier (multi-asset blocks 12-13)

Revision ID: d7a3b9e2f615
Revises: c5e1a9d7b204
Create Date: 2026-09-24 12:00:00

* ``dataset_snapshots.methodology``: summary of the methodology a snapshot records (per listing the
  calendar used and the provider's original timezone; per continuous future its roll rule,
  adjustment and rolls). NULL for snapshots written before it (their manifest has no such section).
* ``future_contracts``: CHECK multiplier > 0 (already validated on registration; now also enforced
  by the database).
* ``backtest_orders.side``: VARCHAR(4) -> VARCHAR(20). Futures roll orders are recorded as
  "sell (roll_out)" / "buy (roll_in)" (engine 0.6.0), which did not fit: a PERSISTED backtest with a
  continuous future failed (found by the block-14 reproduction test).
No existing data changes.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = 'd7a3b9e2f615'
down_revision: Union[str, Sequence[str], None] = 'c5e1a9d7b204'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('dataset_snapshots', sa.Column('methodology', postgresql.JSONB(), nullable=True))
    op.create_check_constraint('ck_future_contracts_multiplier_positive', 'future_contracts', 'multiplier > 0')
    op.alter_column('backtest_orders', 'side', type_=sa.String(length=20), existing_type=sa.String(length=4))


def downgrade() -> None:
    op.alter_column('backtest_orders', 'side', type_=sa.String(length=4), existing_type=sa.String(length=20))
    op.drop_constraint('ck_future_contracts_multiplier_positive', 'future_contracts', type_='check')
    op.drop_column('dataset_snapshots', 'methodology')
