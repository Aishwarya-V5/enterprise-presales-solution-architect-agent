from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import CheckConstraint, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


class KnowledgeExtractedBlock(Base):
    """One parser block belonging to a specific knowledge file version."""

    __tablename__ = "knowledge_extracted_blocks"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    version_id: Mapped[UUID] = mapped_column(
        ForeignKey("knowledge_document_versions.id", ondelete="CASCADE")
    )
    sequence: Mapped[int]
    block_type: Mapped[str] = mapped_column(String(20))
    content: Mapped[str] = mapped_column(Text)
    source_location: Mapped[dict[str, Any]] = mapped_column(JSONB)

    __table_args__ = (
        UniqueConstraint("version_id", "sequence", name="uq_knowledge_block_sequence"),
        CheckConstraint("sequence >= 0", name="ck_knowledge_block_sequence"),
        CheckConstraint("block_type IN ('text', 'table')", name="ck_knowledge_block_type"),
        CheckConstraint("length(content) > 0", name="ck_knowledge_block_content"),
        CheckConstraint(
            "jsonb_typeof(source_location) = 'object'", name="ck_knowledge_block_source"
        ),
    )


class KnowledgeChunk(Base):
    """Exact slice of extracted block text, with an exclusive end offset."""

    __tablename__ = "knowledge_chunks"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    block_id: Mapped[UUID] = mapped_column(
        ForeignKey("knowledge_extracted_blocks.id", ondelete="CASCADE")
    )
    start_offset: Mapped[int]
    end_offset: Mapped[int]
    content: Mapped[str] = mapped_column(Text)

    __table_args__ = (
        UniqueConstraint("block_id", "start_offset", name="uq_knowledge_chunk_offset"),
        CheckConstraint(
            "start_offset >= 0 AND end_offset > start_offset "
            "AND length(content) = end_offset - start_offset",
            name="ck_knowledge_chunk_span",
        ),
    )
