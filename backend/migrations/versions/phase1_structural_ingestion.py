"""add structural extraction metadata to knowledge blocks

Revision ID: 2f1b7d6a9c30
Revises: 5a8fa7741f72
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "2f1b7d6a9c30"
down_revision: Union[str, Sequence[str], None] = "5a8fa7741f72"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "knowledge_extracted_blocks",
        sa.Column(
            "parser_version",
            sa.String(length=100),
            nullable=False,
            server_default=sa.text("'legacy'"),
        ),
    )
    op.add_column(
        "knowledge_extracted_blocks",
        sa.Column(
            "extraction_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )
    op.create_check_constraint(
        "ck_knowledge_block_parser_version",
        "knowledge_extracted_blocks",
        "btrim(parser_version) <> ''",
    )
    op.create_check_constraint(
        "ck_knowledge_block_extraction_metadata",
        "knowledge_extracted_blocks",
        "jsonb_typeof(extraction_metadata) = 'object'",
    )
    op.drop_constraint(
        "ck_knowledge_block_type",
        "knowledge_extracted_blocks",
        type_="check",
    )
    op.create_check_constraint(
        "ck_knowledge_block_type",
        "knowledge_extracted_blocks",
        "block_type IN ('text', 'paragraph', 'heading', 'list', 'table', "
        "'caption', 'figure_reference')",
    )
    op.alter_column(
        "knowledge_extracted_blocks",
        "parser_version",
        server_default=None,
    )
    op.alter_column(
        "knowledge_extracted_blocks",
        "extraction_metadata",
        server_default=None,
    )


def downgrade() -> None:
    op.execute(
        "UPDATE knowledge_extracted_blocks "
        "SET block_type = 'text' "
        "WHERE block_type NOT IN ('text', 'table')"
    )
    op.drop_constraint(
        "ck_knowledge_block_extraction_metadata",
        "knowledge_extracted_blocks",
        type_="check",
    )
    op.drop_constraint(
        "ck_knowledge_block_parser_version",
        "knowledge_extracted_blocks",
        type_="check",
    )
    op.drop_constraint(
        "ck_knowledge_block_type",
        "knowledge_extracted_blocks",
        type_="check",
    )
    op.create_check_constraint(
        "ck_knowledge_block_type",
        "knowledge_extracted_blocks",
        "block_type IN ('text', 'table')",
    )
    op.drop_column("knowledge_extracted_blocks", "extraction_metadata")
    op.drop_column("knowledge_extracted_blocks", "parser_version")
