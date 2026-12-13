"""Generated training programs: one ready program per user every 30 days.

Revision ID: 0005_programs
"""

from alembic import op
import sqlalchemy as sa

revision = "0005_programs"
down_revision = "0004_chat_state"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "programs",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("user_id", sa.BigInteger(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("goal", sa.Text(), nullable=False),
        sa.Column("days_per_week", sa.Integer()),
        sa.Column("text", sa.Text()),
        sa.Column("model", sa.String(200), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("status IN ('pending', 'ready', 'failed')", name="ck_programs_status"),
    )
    op.create_index("ix_program_owner_created", "programs", ["user_id", "created_at"])


def downgrade():
    op.drop_index("ix_program_owner_created", table_name="programs")
    op.drop_table("programs")
