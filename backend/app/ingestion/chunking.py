"""Split parser output without depending on storage or ownership models."""

from collections.abc import Iterator
from typing import NamedTuple

from app.ingestion.schemas import BlockType


class TextSpan(NamedTuple):
    """Character offsets refer to the supplied text, with the end excluded."""

    start_offset: int
    end_offset: int
    content: str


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


def validate_chunk_limit(max_chars: int) -> None:
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("max_chars must be a positive integer.")


def split_block_text(
    content: str, *, block_type: BlockType, max_chars: int
) -> Iterator[TextSpan]:
    """Yield exact source slices. Callers retain the source identity and location."""
    validate_chunk_limit(max_chars)
    if block_type not in ("text", "table"):
        raise ValueError("Unsupported block type.")
    if not content or not content.strip():
        raise ValueError("Cannot index a blank block.")

    start = 0
    while start < len(content):
        end = _next_boundary(content, start, max_chars, table=block_type == "table")
        yield TextSpan(start, end, content[start:end])
        start = end
