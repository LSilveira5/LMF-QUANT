"""upper-case Kenneth French series codes (lookups upper-case the code)

Revision ID: e81b0c2d4f19
Revises: d52f8a1c3e77
Create Date: 2026-09-24 20:00:00
"""
from typing import Sequence, Union

from alembic import op

revision: str = 'e81b0c2d4f19'
down_revision: Union[str, Sequence[str], None] = 'd52f8a1c3e77'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("UPDATE data_series SET code = upper(code) WHERE provider_code = 'french' AND code <> upper(code)")


def downgrade() -> None:
    pass
