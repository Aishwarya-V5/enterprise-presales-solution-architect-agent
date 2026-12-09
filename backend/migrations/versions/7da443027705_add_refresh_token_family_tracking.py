
"""add refresh token family tracking

Revision ID: 7da443027705
Revises: 4d6fdff257cb
"""

import uuid
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "7da443027705"
down_revision: Union[str, Sequence[str], None] = "4d6fdff257cb"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add and backfill refresh-token family identifiers."""

    # 1. Add the column as nullable temporarily.
    op.add_column(
        "refresh_tokens",
        sa.Column("family_id", sa.Uuid(), nullable=True),
    )

    # 2. Assign a unique family UUID to each existing session.
    connection = op.get_bind()

    existing_tokens = connection.execute(
        sa.text("SELECT id FROM refresh_tokens")
    ).fetchall()

    for token in existing_tokens:
        connection.execute(
            sa.text(
                """
                UPDATE refresh_tokens
                SET family_id = :family_id
                WHERE id = :token_id
                """
            ),
            {
                "family_id": uuid.uuid4(),
                "token_id": token.id,
            },
        )

    # 3. Enforce NOT NULL after backfilling existing records.
    op.alter_column(
        "refresh_tokens",
        "family_id",
        existing_type=sa.Uuid(),
        nullable=False,
    )

    # 4. Create the family lookup index.
    op.create_index(
        "ix_refresh_tokens_family_id",
        "refresh_tokens",
        ["family_id"],
        unique=False,
    )


def downgrade() -> None:
    """Remove refresh-token family tracking."""

    op.drop_index(
        "ix_refresh_tokens_family_id",
        table_name="refresh_tokens",
    )

    op.drop_column("refresh_tokens", "family_id")
