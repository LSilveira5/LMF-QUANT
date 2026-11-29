"""CVM IPE filing index + knowledge layer of corporate-action events (B3.6.4a)

Revision ID: b9e4c2a7d815
Revises: a4c7e1d9b352
Create Date: 2026-10-20 12:00:00

ADDITIVE only - three new tables, no existing table or row changes (the ledger ``corporate_actions`` is untouched, so
its rows, hashes and the dataset snapshots that store them stay byte-identical):

* ``regulatory_filing_index``: append-only rows of the CVM IPE index (key source + CVM code + numProtocolo; a changed
  row for the same key is another row, ``row_hash``);
* ``regulatory_filing_classes``: versioned topic/stage classification of the filings (``data.ipe``);
* ``corporate_action_knowledge``: append-only versioned knowledge time of each ledger event (``data.event_knowledge``);
  one current row per event identity (asset, provider, event_key).

Downgrade drops the three tables (it FAILS on purpose only if another table references them; nothing else is
touched). The data is rebuildable from the stored zips (``fundamental_ingestions``) but a downgrade loses the
first-seen instants - do not downgrade a database with data without a decision.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = 'b9e4c2a7d815'
down_revision: Union[str, Sequence[str], None] = 'a4c7e1d9b352'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

BASES = ("cvm_ipe_decision_filing", "cvm_ipe_text_match", "b3_approved_on", "max_of_ipe_and_b3",
         "provider_announcement", "ex_bar_open")
CONFIDENCES = ("protocol", "window", "text")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def upgrade() -> None:
    op.create_table(
        'regulatory_filing_index',
        sa.Column('id', sa.BigInteger(), primary_key=True),
        sa.Column('source', sa.String(20), nullable=False),
        sa.Column('cvm_code', sa.String(20), nullable=False),
        sa.Column('num_protocolo', sa.BigInteger(), nullable=False),
        sa.Column('cnpj_digits', sa.String(14)),
        sa.Column('company_name', sa.Text()),
        sa.Column('reference_date', sa.Date()),
        sa.Column('reference_date_raw', sa.String(20)),
        sa.Column('category', sa.Text(), nullable=False),
        sa.Column('type', sa.Text()),
        sa.Column('species', sa.Text()),
        sa.Column('subject', sa.Text()),
        sa.Column('delivered_on', sa.Date(), nullable=False),
        sa.Column('presentation_type', sa.String(5)),
        sa.Column('protocol_delivery', sa.String(60)),
        sa.Column('version', sa.Integer()),
        sa.Column('link', sa.Text(), nullable=False),
        sa.Column('row_hash', sa.String(64), nullable=False),
        sa.Column('file_year', sa.Integer()),
        sa.Column('ingestion_id', sa.Integer(), sa.ForeignKey('fundamental_ingestions.id')),
        sa.Column('first_seen_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint('source', 'cvm_code', 'num_protocolo', 'row_hash', name='uq_regulatory_filing_row'),
        sa.CheckConstraint('length(row_hash) = 64', name='ck_regulatory_filing_row_hash_sha256'),
    )
    op.create_index('ix_regulatory_filing_issuer_delivered', 'regulatory_filing_index', ['cvm_code', 'delivered_on'])
    op.create_index('ix_regulatory_filing_cnpj', 'regulatory_filing_index', ['cnpj_digits'])
    op.create_index('ix_regulatory_filing_index_ingestion_id', 'regulatory_filing_index', ['ingestion_id'])

    op.create_table(
        'regulatory_filing_classes',
        sa.Column('id', sa.BigInteger(), primary_key=True),
        sa.Column('filing_id', sa.BigInteger(), sa.ForeignKey('regulatory_filing_index.id', ondelete='RESTRICT'),
                  nullable=False),
        sa.Column('rule_version', sa.String(30), nullable=False),
        sa.Column('topic', sa.String(20)),
        sa.Column('stage', sa.String(20)),
        sa.Column('topics', postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column('excluded', postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint('filing_id', 'rule_version', name='uq_regulatory_filing_class'),
    )

    op.create_table(
        'corporate_action_knowledge',
        sa.Column('id', sa.BigInteger(), primary_key=True),
        sa.Column('asset_id', sa.Integer(), sa.ForeignKey('assets.id', ondelete='RESTRICT'), nullable=False),
        sa.Column('provider_id', sa.Integer(), sa.ForeignKey('data_providers.id'), nullable=False),
        sa.Column('event_key', sa.String(160), nullable=False),
        sa.Column('corporate_action_id', sa.BigInteger(), sa.ForeignKey('corporate_actions.id', ondelete='RESTRICT'),
                  nullable=False),
        sa.Column('ex_date', sa.Date(), nullable=False),
        sa.Column('rule_version', sa.String(40), nullable=False),
        sa.Column('knowledge_basis', sa.String(30), nullable=False),
        sa.Column('knowledge_date', sa.Date()),
        sa.Column('knowledge_at', sa.DateTime(timezone=True)),
        sa.Column('usable_from', sa.Date(), nullable=False),
        sa.Column('usable_at', sa.DateTime(timezone=True)),
        sa.Column('ex_bar_open_at', sa.DateTime(timezone=True)),
        sa.Column('announcement_bound', sa.Date()),
        sa.Column('decision_filing_id', sa.BigInteger(),
                  sa.ForeignKey('regulatory_filing_index.id', ondelete='RESTRICT')),
        sa.Column('match_confidence', sa.String(10)),
        sa.Column('ambiguous', sa.Boolean(), server_default=sa.text('false'), nullable=False),
        sa.Column('flags', postgresql.JSONB(), server_default=sa.text("'[]'::jsonb"), nullable=False),
        sa.Column('matches', postgresql.JSONB(), server_default=sa.text("'[]'::jsonb"), nullable=False),
        sa.Column('detail', postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column('record_hash', sa.String(64), nullable=False),
        sa.Column('first_seen_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('superseded_at', sa.DateTime(timezone=True)),
        sa.Column('superseded_by', sa.BigInteger(),
                  sa.ForeignKey('corporate_action_knowledge.id', ondelete='SET NULL')),
        sa.CheckConstraint(_in('knowledge_basis', BASES), name='ck_ca_knowledge_basis'),
        sa.CheckConstraint('match_confidence IS NULL OR ' + _in('match_confidence', CONFIDENCES),
                           name='ck_ca_knowledge_match_confidence'),
        sa.CheckConstraint('length(record_hash) = 64', name='ck_ca_knowledge_record_hash_sha256'),
        sa.CheckConstraint('superseded_by IS NULL OR superseded_at IS NOT NULL', name='ck_ca_knowledge_superseded_by'),
        sa.CheckConstraint('superseded_at IS NULL OR superseded_at >= first_seen_at',
                           name='ck_ca_knowledge_superseded'),
    )
    op.create_index('uq_corporate_action_knowledge_current', 'corporate_action_knowledge',
                    ['asset_id', 'provider_id', 'event_key'], unique=True,
                    postgresql_where=sa.text('superseded_at IS NULL'))
    op.create_index('ix_corporate_action_knowledge_asset', 'corporate_action_knowledge', ['asset_id', 'usable_from'])
    op.create_index('ix_corporate_action_knowledge_corporate_action_id', 'corporate_action_knowledge',
                    ['corporate_action_id'])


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
    _refuse_if_data("corporate_action_knowledge", "regulatory_filing_classes", "regulatory_filing_index")
    op.drop_table('corporate_action_knowledge')
    op.drop_table('regulatory_filing_classes')
    op.drop_table('regulatory_filing_index')
