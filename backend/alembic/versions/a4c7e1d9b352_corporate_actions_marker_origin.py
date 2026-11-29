"""Corporate-actions ledger: origin ``marker`` (B3.6.6 phase 0, COTAHIST ESPECI ex-markers)

Revision ID: a4c7e1d9b352
Revises: f2b8d4a6c1e9
Create Date: 2026-10-18 12:00:00

WIDENING only: the CHECK ``ck_corporate_actions_origin`` accepts one more value, ``marker`` - an ex-event marker of a
source that publishes the ex-date and the kind of an event but neither its amount nor its factor (B3 COTAHIST field
ESPECI). No row changes. Downgrade restores the previous list and FAILS (on purpose, nothing is deleted) while marker
rows exist.
"""
from typing import Sequence, Union

from alembic import op

revision: str = 'a4c7e1d9b352'
down_revision: Union[str, Sequence[str], None] = 'f2b8d4a6c1e9'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

NAME = 'ck_corporate_actions_origin'
OLD = ("dataset", "embedded_bars", "derived", "user_csv")
NEW = OLD + ("marker",)


def _in(values: tuple[str, ...]) -> str:
    return f"origin IN ({', '.join(repr(v) for v in values)})"


def upgrade() -> None:
    op.drop_constraint(NAME, 'corporate_actions', type_='check')
    op.create_check_constraint(NAME, 'corporate_actions', _in(NEW))


def downgrade() -> None:
    op.drop_constraint(NAME, 'corporate_actions', type_='check')
    op.create_check_constraint(NAME, 'corporate_actions', _in(OLD))
