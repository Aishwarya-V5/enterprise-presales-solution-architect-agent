"""Add clarification answer source."""

from alembic import op
import sqlalchemy as sa


revision = "b231e83c5a91"
down_revision = "c598c5abd9be"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "clarification_answers",
        sa.Column("source", sa.String(20), nullable=False, server_default="architect"),
    )
    op.create_check_constraint(
        "ck_clarification_answer_source",
        "clarification_answers",
        "source IN ('architect', 'customer')",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_clarification_answer_source", "clarification_answers", type_="check"
    )
    op.drop_column("clarification_answers", "source")
