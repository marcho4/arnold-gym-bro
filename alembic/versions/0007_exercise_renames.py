"""Exercise renames and merges, so one undo can take them back.

Revision ID: 0007_exercise_renames
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0007_exercise_renames"
down_revision = "0006_indexes"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "exercise_renames",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("user_id", sa.BigInteger(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("station_id", sa.BigInteger(), sa.ForeignKey("stations.id"), nullable=False),
        sa.Column("target_station_id", sa.BigInteger(), sa.ForeignKey("stations.id")),
        sa.Column("old_name", sa.String(200), nullable=False),
        sa.Column("new_name", sa.String(200), nullable=False),
        sa.Column("moved_entry_ids", postgresql.JSONB(), nullable=False),
        sa.Column("merge_revision_ids", postgresql.JSONB(), nullable=False),
        sa.Column("last_revision_id", sa.BigInteger(), nullable=False),
        sa.Column("undone_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_exercise_renames_active_user_id",
        "exercise_renames",
        ["user_id", sa.desc("id")],
        postgresql_where=sa.text("undone_at IS NULL"),
    )


def downgrade():
    op.drop_index("ix_exercise_renames_active_user_id", table_name="exercise_renames")
    op.drop_table("exercise_renames")
