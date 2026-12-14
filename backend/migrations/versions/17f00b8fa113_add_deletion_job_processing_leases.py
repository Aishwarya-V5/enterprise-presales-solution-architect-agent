
"""add deletion job processing leases

Revision ID: 17f00b8fa113
Revises: 718fbd057249
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "17f00b8fa113"
down_revision: Union[str, Sequence[str], None] = "718fbd057249"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add worker lease fields and processing status."""

    # Add worker lease fields.
    op.add_column(
        "document_deletion_jobs",
        sa.Column(
            "claimed_by",
            sa.String(length=100),
            nullable=True,
        ),
    )

    op.add_column(
        "document_deletion_jobs",
        sa.Column(
            "claimed_until",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )

    # Allow workers to mark jobs as processing.
    op.drop_constraint(
        "ck_document_deletion_job_status",
        "document_deletion_jobs",
        type_="check",
    )

    op.create_check_constraint(
        "ck_document_deletion_job_status",
        "document_deletion_jobs",
        """
        status IN (
            'pending',
            'processing',
            'quarantined',
            'completed',
            'failed'
        )
        """,
    )

    # Index for finding expired worker leases.
    op.create_index(
        "ix_document_deletion_jobs_claimed_until",
        "document_deletion_jobs",
        ["claimed_until"],
        unique=False,
    )


def downgrade() -> None:
    """Remove worker lease fields and processing status."""

    # Remove the processing status constraint change.
    op.drop_constraint(
        "ck_document_deletion_job_status",
        "document_deletion_jobs",
        type_="check",
    )

    op.create_check_constraint(
        "ck_document_deletion_job_status",
        "document_deletion_jobs",
        """
        status IN (
            'pending',
            'quarantined',
            'completed',
            'failed'
        )
        """,
    )

    op.drop_index(
        "ix_document_deletion_jobs_claimed_until",
        table_name="document_deletion_jobs",
    )

    op.drop_column(
        "document_deletion_jobs",
        "claimed_until",
    )

    op.drop_column(
        "document_deletion_jobs",
        "claimed_by",
    )
