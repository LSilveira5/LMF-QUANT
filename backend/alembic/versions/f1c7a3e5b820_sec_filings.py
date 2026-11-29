"""SEC filings: acceptance timestamp, availability basis, XBRL units (phase B, blocks 10B/10C/10E)

Revision ID: f1c7a3e5b820
Revises: e4b8c1d2a9f3
Create Date: 2026-09-25 12:00:00

* ``filings.accepted_at`` (SEC acceptanceDateTime, UTC) and ``filings.availability_basis`` (the rule
  that set availability_date); existing CVM filings get their rule text.
* ``fundamental_facts.currency`` widened to 20 characters: XBRL units (USD, shares, USD/shares, pure).
* ``fundamental_facts.account_code`` widened to 255: US-GAAP tag names exceed 40 characters (e.g.
  IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest, 91).
* ``companies.country`` nullable (a US filer's country is not always stated).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'f1c7a3e5b820'
down_revision: Union[str, Sequence[str], None] = 'e4b8c1d2a9f3'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

CVM_BASIS = "CVM receipt date without time: next B3 session"


def upgrade() -> None:
    op.add_column('filings', sa.Column('accepted_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('filings', sa.Column('availability_basis', sa.String(120), nullable=True))
    op.execute(sa.text("UPDATE filings SET availability_basis = :b WHERE regulator = 'CVM'").bindparams(b=CVM_BASIS))
    op.alter_column('fundamental_facts', 'currency', type_=sa.String(20), existing_type=sa.String(5))
    op.alter_column('companies', 'country', nullable=True, existing_type=sa.String(2))
    op.alter_column('fundamental_facts', 'account_code', type_=sa.String(255), existing_type=sa.String(40))


def downgrade() -> None:
    op.alter_column('fundamental_facts', 'account_code', type_=sa.String(40), existing_type=sa.String(255))
    op.alter_column('companies', 'country', nullable=False, existing_type=sa.String(2))
    op.alter_column('fundamental_facts', 'currency', type_=sa.String(5), existing_type=sa.String(20))
    op.drop_column('filings', 'availability_basis')
    op.drop_column('filings', 'accepted_at')
