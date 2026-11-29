"""Extra benchmarks of a backtest: their equity per bar

Revision ID: a2d4e6f8b013
Revises: f1c7a3e5b820
Create Date: 2026-09-27 10:00:00

* ``backtest_timeseries.extra_benchmarks`` (JSONB, nullable): {code: equity} of the config's
  ``extra_benchmarks``, scaled to the initial capital like ``benchmark_equity``. NULL for every
  backtest without extra benchmarks (all rows stored before this revision).
* Their metrics live in ``backtest_metrics`` under scope ``benchmarks`` (no schema change).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = 'a2d4e6f8b013'
down_revision: Union[str, Sequence[str], None] = 'f1c7a3e5b820'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("backtest_timeseries", sa.Column("extra_benchmarks", postgresql.JSONB(), nullable=True))


def downgrade() -> None:
    op.drop_column("backtest_timeseries", "extra_benchmarks")
