"""Prepare citation-ready passages from one document's extracted blocks."""

from collections.abc import Iterable
from typing import Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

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


def _next_boundary(text: str, start: int, limit: int, *, table: bool) -> int:
    end = start + limit
    if end >= len(text):
        return len(text)

    # Tables use newline-delimited rows. Split within a row only if oversized.
    if table:
        newline = text.rfind("\n", start, end)
        if newline >= start:
            return newline + 1

    # Prefer paragraphs, lines and words over cutting in the middle of a word.
    minimum = start + limit // 2
    for separator in ("\n\n", "\n", " "):
        index = text.rfind(separator, minimum, end)
        if index >= minimum:
            return index + len(separator)
    return end


def chunk_document_blocks(
    blocks: Iterable[DocumentExtractedBlock],
    *,
    document_id: UUID,
    max_chars: int = 2000,
) -> list[DocumentChunk]:
    """Split loaded blocks without querying the database or altering source text."""
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("max_chars must be a positive integer.")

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
        if not block.content or not block.content.strip():
            raise ValueError("Cannot index a blank block.")

        location = SourceLocation.model_validate(block.source_location)
        start = 0
        while start < len(block.content):
            end = _next_boundary(
                block.content, start, max_chars, table=block.block_type == "table"
            )
            chunks.append(
                DocumentChunk(
                    document_id=document_id,
                    block_id=block.id,
                    block_sequence=block.sequence,
                    block_type=block.block_type,
                    source_location=location.model_copy(deep=True),
                    start_offset=start,
                    end_offset=end,
                    content=block.content[start:end],
                )
            )
            start = end
    return chunks
