"""Persistent fitness goals and bounded coach conversation.

Revision ID: 0002_trainer
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0002_trainer"
down_revision = "0001_journal"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "trainer_states",
        sa.Column("user_id", sa.BigInteger(), sa.ForeignKey("users.id"), primary_key=True),
        sa.Column("profile", postgresql.JSONB(), nullable=False),
        sa.Column("turns", postgresql.JSONB(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade():
    op.drop_table("trainer_states")
