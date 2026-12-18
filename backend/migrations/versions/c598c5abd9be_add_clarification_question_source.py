"""add clarification question source

Revision ID: c598c5abd9be
Revises: 277ede8a71f7
Create Date: 2026-12-18 11:04:20.741993

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c598c5abd9be'
down_revision: Union[str, Sequence[str], None] = '277ede8a71f7'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""

    op.add_column(
        "clarification_questions",
        sa.Column(
            "source",
            sa.String(length=20),
            server_default="agent",
            nullable=False,
        ),
    )

    op.create_check_constraint(
        "ck_clarification_question_source",
        "clarification_questions",
        "source IN ('agent', 'architect')",
    )


def downgrade() -> None:
    """Downgrade schema."""

    op.drop_constraint(
        "ck_clarification_question_source",
        "clarification_questions",
        type_="check",
    )

    op.drop_column(
        "clarification_questions",
        "source",
    )