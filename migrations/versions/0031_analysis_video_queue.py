"""Persist uploads waiting for local video processing."""

import sqlalchemy as sa
from alembic import op

revision = '0031_analysis_video_queue'
down_revision = '0030_absent_players'


def upgrade():
    op.create_table(
        'analysis_video_tasks',
        sa.Column('id', sa.Uuid(), primary_key=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('match_id', sa.Uuid(), sa.ForeignKey('matches.id'), nullable=False),
        sa.Column('job_id', sa.Uuid(), sa.ForeignKey('analysis_jobs.id'), nullable=False),
        sa.Column('actor_id', sa.Uuid(), sa.ForeignKey('admins.id'), nullable=False),
        sa.Column('request_id', sa.Uuid(), nullable=False),
        sa.Column('video_hash', sa.String(64), nullable=False),
        sa.Column('status', sa.String(10), nullable=False),
        sa.Column('run_id', sa.Uuid(), sa.ForeignKey('analysis_runs.id')),
        sa.Column('error', sa.String(500)),
        sa.UniqueConstraint('match_id', 'request_id', name='uq_analysis_video_request'),
    )
    op.create_index('ix_analysis_video_match_created', 'analysis_video_tasks', ['match_id', 'created_at', 'id'])


def downgrade():
    op.drop_table('analysis_video_tasks')
