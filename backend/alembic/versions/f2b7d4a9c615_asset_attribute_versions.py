"""asset_attribute_versions: append-only, bitemporal ledger of imported attributes (B4 F0.3, rules_v10)

Revision ID: f2b7d4a9c615
Revises: e5a8c3f1b726
Create Date: 2026-11-04 20:00:00

ADDITIVE only - one new table. ``asset_attributes`` keeps its columns, primary key and rows: it stays the table runs of
rules_v0..v9 read (the current value per (asset, attribute, valid_from), overwritten by a re-import exactly as before).
Runs of rules_v10+ read this ledger, where a re-import or a correction is a NEW version and nothing is ever updated:

* valid time: ``valid_from`` / ``valid_to`` (the period the value describes; ``valid_to`` inclusive, NULL = until the next
  row);
* knowledge time: ``available_at`` (the instant the value became public), ``availability_status`` (evidenced | declared |
  unknown) and ``availability_evidence``;
* system time: ``imported_at`` (when THIS platform received the row; the only instant it can prove by itself);
* provenance: ``source``, ``source_kind``, ``file_sha256``, ``note``; ``version`` per (asset, attribute, valid_from).

Rows already in ``asset_attributes`` (none in the live database on 2026-11-04) are copied as version 1, status ``unknown``,
source_kind ``legacy_import``: nothing is inferred about when they became known.

Downgrade drops the table: it loses the correction history, so do not downgrade a database with data without a decision.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'f2b7d4a9c615'
down_revision: Union[str, Sequence[str], None] = 'e5a8c3f1b726'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'asset_attribute_versions',
        sa.Column('id', sa.BigInteger(), primary_key=True),
        sa.Column('asset_id', sa.Integer(), sa.ForeignKey('assets.id', ondelete='CASCADE'), nullable=False),
        sa.Column('attribute', sa.String(length=40), nullable=False),
        sa.Column('valid_from', sa.Date(), nullable=False),
        sa.Column('version', sa.Integer(), nullable=False),
        sa.Column('valid_to', sa.Date(), nullable=True),
        sa.Column('value_num', sa.Double(), nullable=True),
        sa.Column('value_text', sa.String(length=200), nullable=True),
        sa.Column('available_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('availability_status', sa.String(length=12), nullable=False),
        sa.Column('availability_evidence', sa.String(length=500), nullable=True),
        sa.Column('source', sa.String(length=200), nullable=False),
        sa.Column('source_kind', sa.String(length=20), nullable=False),
        sa.Column('file_sha256', sa.String(length=64), nullable=True),
        sa.Column('note', sa.String(length=500), nullable=True),
        sa.Column('imported_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.UniqueConstraint('asset_id', 'attribute', 'valid_from', 'version', name='uq_asset_attribute_version'),
        sa.CheckConstraint("availability_status IN ('evidenced', 'declared', 'unknown')",
                           name='ck_asset_attribute_availability_status'),
        sa.CheckConstraint("(availability_status = 'unknown') = (available_at IS NULL)",
                           name='ck_asset_attribute_available_at'),
        sa.CheckConstraint("(availability_status = 'evidenced') = (availability_evidence IS NOT NULL)",
                           name='ck_asset_attribute_evidence'),
        sa.CheckConstraint("valid_to IS NULL OR valid_to >= valid_from", name='ck_asset_attribute_valid_period'),
    )
    op.create_index('ix_asset_attribute_versions_asset', 'asset_attribute_versions', ['asset_id', 'attribute'])
    op.execute("""
        INSERT INTO asset_attribute_versions (asset_id, attribute, valid_from, version, value_num, value_text,
                                              availability_status, source, source_kind, imported_at)
        SELECT asset_id, attribute, valid_from, 1, value_num, value_text, 'unknown', source, 'legacy_import', imported_at
        FROM asset_attributes
    """)


def downgrade() -> None:
    op.drop_index('ix_asset_attribute_versions_asset', table_name='asset_attribute_versions')
    op.drop_table('asset_attribute_versions')
