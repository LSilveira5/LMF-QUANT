"""backtest_timeseries.income_receivable (B3.6.5, rules_v7)

Revision ID: d7c1a5e3b904
Revises: b9e4c2a7d815
Create Date: 2026-10-22 18:00:00

ADDITIVE only - one NULLABLE column: the income / merger receivable of each bar of a rules_v7 backtest (accrued on the
ex-date, paid on the payment date), so that a stored NAV satisfies equity = cash + positions + receivable. NULL for every
existing row and for runs under rules_v6 and older (they have no receivable); nothing else changes. Downgrade drops the
column (rules_v7 runs lose the stored receivable series - their equity and cash are unchanged).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'd7c1a5e3b904'
down_revision: Union[str, Sequence[str], None] = 'b9e4c2a7d815'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("backtest_timeseries", sa.Column("income_receivable", sa.Double(), nullable=True))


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
    _refuse_if_data("backtest_timeseries", column="income_receivable")
    op.drop_column("backtest_timeseries", "income_receivable")
