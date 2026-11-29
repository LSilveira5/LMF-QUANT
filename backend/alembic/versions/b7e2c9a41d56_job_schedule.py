"""Scheduled jobs: jobs.origin and jobs.schedule_key (unique)

Revision ID: b7e2c9a41d56
Revises: a2d4e6f8b013
Create Date: 2026-10-16 12:00:00

* ``jobs.origin`` ("manual" | "schedule"), existing rows are "manual".
* ``jobs.schedule_key`` ("<task>:<UTC date>", nullable, UNIQUE): the worker scheduler enqueues a task once per day
  with INSERT ... ON CONFLICT DO NOTHING, which is atomic across workers.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'b7e2c9a41d56'
down_revision: Union[str, Sequence[str], None] = 'a2d4e6f8b013'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('jobs', sa.Column('origin', sa.String(20), nullable=False, server_default='manual'))
    op.add_column('jobs', sa.Column('schedule_key', sa.String(80), nullable=True))
    op.create_unique_constraint('uq_jobs_schedule_key', 'jobs', ['schedule_key'])


def downgrade() -> None:
    op.drop_constraint('uq_jobs_schedule_key', 'jobs', type_='unique')
    op.drop_column('jobs', 'schedule_key')
    op.drop_column('jobs', 'origin')
