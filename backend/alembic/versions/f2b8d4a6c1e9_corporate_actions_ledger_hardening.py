"""Corporate-actions ledger hardening (B3.6, review of the database agent 2026-10-17)

Revision ID: f2b8d4a6c1e9
Revises: c3a9e7d1f402
Create Date: 2026-10-17 20:00:00

ADDITIVE / tightening only (``c3a9e7d1f402`` is not edited); no row is changed:

* partial index on ``superseded_by`` (WHERE NOT NULL): the successor chain of a version;
* partial index ``(asset_id, ex_date) WHERE superseded_at IS NULL``: the CURRENT ledger of a listing by date (what
  runs and the reconciliation read);
* drop ``ix_corporate_actions_provider_id``: every query reaches the ledger through ``asset_id`` (the unique index
  ``(asset_id, provider_id, event_key)`` covers provider filters inside a listing); a provider is never deleted;
* CHECK ``length(record_hash) = 64`` (SHA-256 hex);
* FK ``asset_id``: ON DELETE CASCADE -> RESTRICT. The ledger is append-only: deleting a listing must not silently
  delete its events. No code path deletes listings (verified 2026-10-17: only test fixtures delete assets, none with
  ledger rows); a listing ends with ``delisted_at`` / ``is_active``. A deliberate deletion now has to delete (and
  justify) the ledger rows first.

Downgrade restores the previous state (CASCADE, the provider index, no new indexes / CHECK).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'f2b8d4a6c1e9'
down_revision: Union[str, Sequence[str], None] = 'c3a9e7d1f402'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

FK = 'corporate_actions_asset_id_fkey'


def upgrade() -> None:
    op.create_index('ix_corporate_actions_superseded_by', 'corporate_actions', ['superseded_by'],
                    postgresql_where=sa.text('superseded_by IS NOT NULL'))
    op.create_index('ix_corporate_actions_current_asset_ex_date', 'corporate_actions', ['asset_id', 'ex_date'],
                    postgresql_where=sa.text('superseded_at IS NULL'))
    op.drop_index('ix_corporate_actions_provider_id', table_name='corporate_actions')
    op.create_check_constraint('ck_corporate_actions_record_hash_sha256', 'corporate_actions',
                               'length(record_hash) = 64')
    op.drop_constraint(FK, 'corporate_actions', type_='foreignkey')
    op.create_foreign_key(FK, 'corporate_actions', 'assets', ['asset_id'], ['id'], ondelete='RESTRICT')


def downgrade() -> None:
    op.drop_constraint(FK, 'corporate_actions', type_='foreignkey')
    op.create_foreign_key(FK, 'corporate_actions', 'assets', ['asset_id'], ['id'], ondelete='CASCADE')
    op.drop_constraint('ck_corporate_actions_record_hash_sha256', 'corporate_actions', type_='check')
    op.create_index('ix_corporate_actions_provider_id', 'corporate_actions', ['provider_id'])
    op.drop_index('ix_corporate_actions_current_asset_ex_date', table_name='corporate_actions',
                  postgresql_where=sa.text('superseded_at IS NULL'))
    op.drop_index('ix_corporate_actions_superseded_by', table_name='corporate_actions',
                  postgresql_where=sa.text('superseded_by IS NOT NULL'))
