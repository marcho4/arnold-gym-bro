"""Recent changes of the profile, so «отмени» can take them back.

Revision ID: 0008_profile_undo
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0008_profile_undo"
down_revision = "0007_exercise_renames"
branch_labels = None
depends_on = None


def upgrade():
    # The default keeps the previous bot version able to insert rows.
    op.add_column("trainer_states", sa.Column(
        "profile_undo", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb"),
    ))


def downgrade():
    op.drop_column("trainer_states", "profile_undo")
