"""add requirement processing leases

Revision ID: 277ede8a71f7
Revises: 8cd80b605b1f
Create Date: 2026-12-17 10:46:05.541090

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '277ede8a71f7'
down_revision: Union[str, Sequence[str], None] = '8cd80b605b1f'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None



def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "documents",
        sa.Column(
            "requirement_processing_claim_token",
            sa.Uuid(),
            nullable=True,
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "requirement_processing_started_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "requirement_processing_lease_until",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )

    # Recover legacy processing records without valid leases.
    op.execute(
        """
        UPDATE documents
        SET requirement_processing_status = 'pending'
        WHERE requirement_processing_status = 'processing'
        """
    )

    op.create_check_constraint(
        "ck_document_requirement_processing_lease",
        "documents",
        """
        (
            requirement_processing_status = 'processing'
            AND requirement_processing_claim_token IS NOT NULL
            AND requirement_processing_started_at IS NOT NULL
            AND requirement_processing_lease_until IS NOT NULL
        )
        OR
        (
            requirement_processing_status != 'processing'
            AND requirement_processing_claim_token IS NULL
            AND requirement_processing_started_at IS NULL
            AND requirement_processing_lease_until IS NULL
        )
        """,
    )

    op.create_index(
        "ix_documents_requirement_processing_lease",
        "documents",
        [
            "requirement_processing_status",
            "requirement_processing_lease_until",
        ],
        unique=False,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(
        "ix_documents_requirement_processing_lease",
        table_name="documents",
    )
    op.drop_constraint(
        "ck_document_requirement_processing_lease",
        "documents",
        type_="check",
    )
    op.drop_column(
        "documents",
        "requirement_processing_lease_until",
    )
    op.drop_column(
        "documents",
        "requirement_processing_started_at",
    )
    op.drop_column(
        "documents",
        "requirement_processing_claim_token",
    )
