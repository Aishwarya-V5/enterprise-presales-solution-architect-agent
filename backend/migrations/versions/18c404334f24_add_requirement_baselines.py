"""add requirement baselines

Revision ID: 18c404334f24
Revises: b231e83c5a91
Create Date: 2026-12-19 07:40:41.152757

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '18c404334f24'
down_revision: Union[str, Sequence[str], None] = 'b231e83c5a91'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "requirement_baselines",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("schema_version", sa.String(20), nullable=False),
        sa.Column("model_name", sa.String(100), nullable=False),
        sa.Column("context_hash", sa.String(64), nullable=False),
        sa.Column("snapshot", postgresql.JSONB(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True),
            server_default=sa.text("now()"), nullable=False,
        ),
        sa.CheckConstraint(
            "context_hash ~ '^[0-9a-f]{64}$'",
            name="ck_requirement_baselines_context_hash",
        ),
        sa.CheckConstraint(
            "snapshot @> jsonb_build_object('document_id', document_id::text, "
            "'schema_version', schema_version, 'model_name', model_name, "
            "'context_hash', context_hash)",
            name="ck_requirement_baselines_snapshot_metadata",
        ),
        sa.CheckConstraint("version > 0", name="ck_requirement_baselines_version"),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id", "version", name="uq_requirement_baselines_document_version"
        ),
    )


def downgrade() -> None:
    op.drop_table("requirement_baselines")
