"""companies, regulatory filings and point-in-time fundamental facts (phase B, blocks 10A and 10D)

Revision ID: e4b8c1d2a9f3
Revises: d7a3b9e2f615
Create Date: 2026-09-25 01:30:00

* ``companies``: legal entities (issuers) by tax id (CNPJ).
* ``company_registrations``: registrations with a regulator (CVM code), with status and dates.
* ``securities.company_id`` / ``company_link_source``: issuer of a security (explicit link, with source).
* ``fundamental_ingestions``: lineage of every regulatory file ingested (SHA-256, stored copy).
* ``filings``: every version of a DFP / ITR document, with its receipt (filing) and availability dates.
* ``fundamental_facts``: reported values with the financial period AND the filing / availability dates.
No existing data changes.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = 'e4b8c1d2a9f3'
down_revision: Union[str, Sequence[str], None] = 'd7a3b9e2f615'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'companies',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('tax_id_type', sa.String(10), nullable=False),
        sa.Column('tax_id', sa.String(20), nullable=False),
        sa.Column('country', sa.String(2), nullable=False),
        sa.Column('legal_name', sa.String(300), nullable=False),
        sa.Column('trade_name', sa.String(300), nullable=True),
        sa.Column('source', sa.String(200), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint('tax_id_type', 'tax_id', name='uq_company_tax_id'),
    )
    op.create_table(
        'company_registrations',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('company_id', sa.Integer(), sa.ForeignKey('companies.id', ondelete='CASCADE'), nullable=False),
        sa.Column('regulator', sa.String(10), nullable=False),
        sa.Column('code', sa.String(20), nullable=False),
        sa.Column('registration_date', sa.Date(), nullable=True),
        sa.Column('status', sa.String(60), nullable=True),
        sa.Column('status_since', sa.Date(), nullable=True),
        sa.Column('cancel_date', sa.Date(), nullable=True),
        sa.Column('cancel_reason', sa.String(200), nullable=True),
        sa.Column('category', sa.String(40), nullable=True),
        sa.Column('category_since', sa.Date(), nullable=True),
        sa.Column('issuer_status', sa.String(100), nullable=True),
        sa.Column('issuer_status_since', sa.Date(), nullable=True),
        sa.Column('sector', sa.String(100), nullable=True),
        sa.Column('market_type', sa.String(60), nullable=True),
        sa.Column('control', sa.String(40), nullable=True),
        sa.Column('source', sa.String(200), nullable=False),
        sa.Column('retrieved_at', sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint('regulator', 'code', name='uq_registration_code'),
    )
    op.create_index('ix_company_registrations_company_id', 'company_registrations', ['company_id'])
    op.add_column('securities', sa.Column('company_id', sa.Integer(), sa.ForeignKey('companies.id'), nullable=True))
    op.add_column('securities', sa.Column('company_link_source', sa.String(200), nullable=True))
    op.create_index('ix_securities_company_id', 'securities', ['company_id'])
    op.create_table(
        'fundamental_ingestions',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('provider', sa.String(20), nullable=False),
        sa.Column('dataset', sa.String(40), nullable=False),
        sa.Column('year', sa.Integer(), nullable=True),
        sa.Column('filename', sa.String(200), nullable=False),
        sa.Column('sha256', sa.String(64), nullable=False),
        sa.Column('stored_as', sa.String(300), nullable=True),
        sa.Column('source_url', sa.Text(), nullable=True),
        sa.Column('bytes', sa.BigInteger(), nullable=False),
        sa.Column('report', postgresql.JSONB(), nullable=False),
        sa.Column('retrieved_at', sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index('ix_fundamental_ingestions_sha256', 'fundamental_ingestions', ['sha256'])
    op.create_table(
        'filings',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('company_id', sa.Integer(), sa.ForeignKey('companies.id', ondelete='CASCADE'), nullable=False),
        sa.Column('regulator', sa.String(10), nullable=False),
        sa.Column('form_type', sa.String(10), nullable=False),
        sa.Column('document_id', sa.String(30), nullable=False),
        sa.Column('version', sa.Integer(), nullable=False),
        sa.Column('reference_date', sa.Date(), nullable=False),
        sa.Column('filing_date', sa.Date(), nullable=False),
        sa.Column('availability_date', sa.Date(), nullable=False),
        sa.Column('filer_code', sa.String(20), nullable=True),
        sa.Column('filer_name', sa.String(300), nullable=True),
        sa.Column('link', sa.Text(), nullable=True),
        sa.Column('values_published', sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column('ingestion_id', sa.Integer(), sa.ForeignKey('fundamental_ingestions.id'), nullable=True),
        sa.UniqueConstraint('regulator', 'document_id', name='uq_filing_document'),
    )
    op.create_index('ix_filings_company_form_ref', 'filings', ['company_id', 'form_type', 'reference_date'])
    op.create_table(
        'fundamental_facts',
        sa.Column('id', sa.BigInteger(), primary_key=True),
        sa.Column('filing_id', sa.Integer(), sa.ForeignKey('filings.id', ondelete='CASCADE'), nullable=False),
        sa.Column('company_id', sa.Integer(), sa.ForeignKey('companies.id', ondelete='CASCADE'), nullable=False),
        sa.Column('statement', sa.String(10), nullable=False),
        sa.Column('scope', sa.String(3), nullable=False),
        sa.Column('account_code', sa.String(40), nullable=False),
        sa.Column('account_name', sa.String(300), nullable=False),
        sa.Column('fixed_account', sa.Boolean(), nullable=True),
        sa.Column('period_start', sa.Date(), nullable=True),
        sa.Column('period_end', sa.Date(), nullable=False),
        sa.Column('comparative', sa.Boolean(), nullable=False),
        sa.Column('value', sa.Double(), nullable=False),
        sa.Column('currency', sa.String(5), nullable=False),
        sa.Column('reported_scale', sa.String(10), nullable=False),
        sa.Column('report_date', sa.Date(), nullable=False),
        sa.Column('filing_date', sa.Date(), nullable=False),
        sa.Column('availability_date', sa.Date(), nullable=False),
        sa.UniqueConstraint('filing_id', 'statement', 'scope', 'account_code', 'period_start', 'period_end',
                            name='uq_fact_in_filing', postgresql_nulls_not_distinct=True),
    )
    op.create_index('ix_fundamental_facts_filing_id', 'fundamental_facts', ['filing_id'])
    op.create_index('ix_facts_company_account', 'fundamental_facts', ['company_id', 'account_code', 'period_end'])
    op.create_index('ix_facts_company_available', 'fundamental_facts', ['company_id', 'availability_date'])


def downgrade() -> None:
    op.drop_table('fundamental_facts')
    op.drop_table('filings')
    op.drop_table('fundamental_ingestions')
    op.drop_index('ix_securities_company_id', 'securities')
    op.drop_column('securities', 'company_link_source')
    op.drop_column('securities', 'company_id')
    op.drop_table('company_registrations')
    op.drop_table('companies')
