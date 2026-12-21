"""Store knowledge chunk embeddings with pgvector."""

from alembic import op
from pgvector.sqlalchemy import Vector
import sqlalchemy as sa


revision = "a6b21ec37d94"
down_revision = "c3a35594152a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "knowledge_embeddings",
        sa.Column("chunk_id", sa.Uuid(), nullable=False),
        sa.Column("model_name", sa.String(100), nullable=False),
        sa.Column("embedding", Vector(768), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True),
            server_default=sa.text("now()"), nullable=False,
        ),
        sa.ForeignKeyConstraint(["chunk_id"], ["knowledge_chunks.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("chunk_id", "model_name"),
    )


def downgrade() -> None:
    # Other applications may share the extension.
    op.drop_table("knowledge_embeddings")
