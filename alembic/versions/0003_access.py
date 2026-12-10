"""Whitelist of users allowed to talk to the bot.

Revision ID: 0003_access
"""

from alembic import op
import sqlalchemy as sa

revision = "0003_access"
down_revision = "0002_trainer"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "allowed_users",
        sa.Column("user_id", sa.BigInteger(), primary_key=True, autoincrement=False),
        sa.Column("added_by", sa.BigInteger(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade():
    op.drop_table("allowed_users")
