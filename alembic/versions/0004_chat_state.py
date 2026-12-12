"""Chat state for the layered rewrite: focus, open question and the live card.

The old per-day dialog state is transient (drafts, edit mode) and is dropped.
Journal tables are untouched.

Revision ID: 0004_chat_state
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0004_chat_state"
down_revision = "0003_access"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "chat_states",
        sa.Column("user_id", sa.BigInteger(), sa.ForeignKey("users.id"), primary_key=True),
        sa.Column("state", postgresql.JSONB(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.drop_table("day_dialogs")


def downgrade():
    op.create_table(
        "day_dialogs",
        sa.Column("user_id", sa.BigInteger(), sa.ForeignKey("users.id"), primary_key=True),
        sa.Column("training_date", sa.Date()),
        sa.Column("state", postgresql.JSONB(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.drop_table("chat_states")
