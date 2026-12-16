
"""add extracted requirements and evidence

Revision ID: 5311ff2d055b
Revises: 4c81670db024
Create Date: 2026-12-16 09:55:04.485819

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "5311ff2d055b"
down_revision: Union[str, Sequence[str], None] = "4c81670db024"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create extracted requirements and their source evidence."""

    op.create_table(
        "requirements",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("document_id", sa.UUID(), nullable=False),
        sa.Column("requirement_id", sa.String(length=50), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("domain", sa.String(length=50), nullable=False),
        sa.Column("requirement_type", sa.String(length=50), nullable=False),
        sa.Column("priority", sa.String(length=20), nullable=False),
        sa.Column("confidence", sa.Double(), nullable=False),
        sa.Column("clarification_required", sa.Boolean(), nullable=False),
        sa.Column("clarification_reason", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "confidence >= 0 AND confidence <= 1",
            name="ck_requirement_confidence_range",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id",
            "requirement_id",
            name="uq_requirement_document_requirement_id",
        ),
    )

    op.create_index(
        "ix_requirements_document_id",
        "requirements",
        ["document_id"],
        unique=False,
    )

    op.create_index(
        "ix_requirements_domain",
        "requirements",
        ["domain"],
        unique=False,
    )

    op.create_table(
        "requirement_evidence",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("requirement_id", sa.UUID(), nullable=False),
        sa.Column("block_id", sa.UUID(), nullable=False),
        sa.Column("block_sequence", sa.Integer(), nullable=False),
        sa.Column("quoted_text", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "block_sequence >= 0",
            name="ck_requirement_evidence_block_sequence",
        ),
        sa.ForeignKeyConstraint(
            ["block_id"],
            ["document_extracted_blocks.id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["requirement_id"],
            ["requirements.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_index(
        "ix_requirement_evidence_block_id",
        "requirement_evidence",
        ["block_id"],
        unique=False,
    )

    op.create_index(
        "ix_requirement_evidence_requirement_id",
        "requirement_evidence",
        ["requirement_id"],
        unique=False,
    )


def downgrade() -> None:
    """Drop requirement evidence and requirements."""

    op.drop_index(
        "ix_requirement_evidence_requirement_id",
        table_name="requirement_evidence",
    )
    op.drop_index(
        "ix_requirement_evidence_block_id",
        table_name="requirement_evidence",
    )
    op.drop_table("requirement_evidence")

    op.drop_index(
        "ix_requirements_domain",
        table_name="requirements",
    )
    op.drop_index(
        "ix_requirements_document_id",
        table_name="requirements",
    )
    op.drop_table("requirements")
