"""Partial indexes for active journal entries and active entry revisions.

Revision ID: 0006_indexes
"""

from alembic import op
import sqlalchemy as sa

revision = "0006_indexes"
down_revision = "0005_programs"
branch_labels = None
depends_on = None


def upgrade():
    op.create_index(
        "ix_entries_active_user_date",
        "entries",
        ["user_id", sa.desc("training_date")],
        postgresql_where=sa.text("deleted_at IS NULL"),
    )
    op.create_index(
        "ix_entry_revisions_active_user_id",
        "entry_revisions",
        ["user_id", sa.desc("id")],
        postgresql_where=sa.text("undone_at IS NULL"),
    )


def downgrade():
    op.drop_index("ix_entry_revisions_active_user_id", table_name="entry_revisions")
    op.drop_index("ix_entries_active_user_date", table_name="entries")
