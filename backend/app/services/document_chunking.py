"""Prepare citation-ready passages from one document's extracted blocks."""

from collections.abc import Iterable
from typing import Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.ingestion.chunking import split_block_text, validate_chunk_limit
from app.ingestion.schemas import BlockType, SourceLocation
from app.models.document_extracted_block import DocumentExtractedBlock


class DocumentChunk(BaseModel):
    """Offsets are Python character indices in the original block, end exclusive."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: UUID
    block_id: UUID
    block_sequence: int = Field(strict=True, ge=0)
    block_type: BlockType
    source_location: SourceLocation
    start_offset: int = Field(strict=True, ge=0)
    end_offset: int = Field(strict=True, gt=0)
    content: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_span(self) -> Self:
        if self.end_offset - self.start_offset != len(self.content):
            raise ValueError("Chunk length must match its source span.")
        return self


def chunk_document_blocks(
    blocks: Iterable[DocumentExtractedBlock],
    *,
    document_id: UUID,
    max_chars: int = 2000,
) -> list[DocumentChunk]:
    """Split loaded blocks without querying the database or altering source text."""
    validate_chunk_limit(max_chars)

    chunks: list[DocumentChunk] = []
    seen_ids: set[UUID] = set()
    seen_sequences: set[int] = set()
    for block in sorted(blocks, key=lambda item: item.sequence):
        if block.document_id != document_id:
            raise ValueError("Block belongs to another document.")
        if block.id in seen_ids or block.sequence in seen_sequences:
            raise ValueError("Duplicate block ID or sequence.")
        seen_ids.add(block.id)
        seen_sequences.add(block.sequence)
        location = SourceLocation.model_validate(block.source_location)
        for span in split_block_text(
            block.content,
            block_type="table" if block.block_type == "table" else "text",
            max_chars=max_chars,
        ):
            chunks.append(
                DocumentChunk(
                    document_id=document_id,
                    block_id=block.id,
                    block_sequence=block.sequence,
                    block_type=block.block_type,
                    source_location=location.model_copy(deep=True),
                    start_offset=span.start_offset,
                    end_offset=span.end_offset,
                    content=span.content,
                )
            )
    return chunks
