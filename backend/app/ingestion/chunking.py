
"""Split extracted document blocks into bounded, source-traceable text spans."""

from collections.abc import Iterator
from typing import get_args, NamedTuple

from app.ingestion.schemas import BlockType


class TextSpan(NamedTuple):
    """A text slice with offsets relative to the original block.

    The end offset is exclusive.
    """

    start_offset: int
    end_offset: int
    content: str


def validate_chunk_limit(max_chars: int) -> None:
    """Validate the maximum permitted chunk length."""
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("max_chars must be a positive integer.")


def _next_boundary(
    text: str,
    start: int,
    limit: int,
    *,
    table: bool,
) -> int:
    """Find a natural boundary without exceeding the configured limit."""
    hard_end = min(start + limit, len(text))

    if hard_end == len(text):
        return hard_end

    minimum = start + max(1, limit // 2)

    # Prefer complete table rows where possible.
    if table:
        newline = text.rfind("\n", start, hard_end)
        if newline >= minimum:
            return newline + 1

    # Prefer paragraph, line, and word boundaries.
    for separator in ("\n\n", "\n", " "):
        index = text.rfind(separator, minimum, hard_end)
        if index >= minimum:
            boundary = index + len(separator)
            if start < boundary <= hard_end:
                return boundary

    # Oversized paragraphs or table rows may require a hard split.
    return hard_end


def _calculate_text_overlap(
    start: int,
    end: int,
    requested_overlap: int,
) -> int:
    """Limit overlap so it cannot consume most of a short chunk."""
    chunk_length = end - start
    return min(requested_overlap, chunk_length // 2)


def _next_table_start(
    text: str,
    start: int,
    end: int,
    overlap_chars: int,
) -> int:
    """Start table overlap at a complete row boundary when possible."""
    if overlap_chars == 0:
        return end

    actual_overlap = _calculate_text_overlap(
        start,
        end,
        overlap_chars,
    )
    if actual_overlap == 0:
        return end

    target = end - actual_overlap

    # Find the last row boundary at or before the overlap target.
    boundary = text.rfind("\n", start, target)

    if boundary < start:
        return end

    next_start = boundary + 1

    # Never create a non-progressing or empty next chunk.
    if not start < next_start < end:
        return end

    return next_start


def split_block_text(
    content: str,
    *,
    block_type: BlockType,
    max_chars: int,
    overlap_chars: int = 0,
) -> Iterator[TextSpan]:
    """Split one extracted block while preserving exact source offsets.

    Supported block types are defined by the BlockType contract in schemas.py.

    Text overlap is character-based. Table overlap prefers complete row
    boundaries and may be smaller than requested when a safe boundary
    cannot be found.
    """
    validate_chunk_limit(max_chars)

    if (
        type(overlap_chars) is not int
        or not 0 <= overlap_chars < max_chars
    ):
        raise ValueError(
            "overlap_chars must be an integer from zero to max_chars - 1."
        )

    if block_type not in get_args(BlockType):
        raise ValueError(f"Unsupported block type: {block_type!r}")

    if not isinstance(content, str):
        raise TypeError("content must be a string.")

    if not content or not content.strip():
        raise ValueError("Cannot index a blank block.")

    if len(content) <= max_chars:
        yield TextSpan(0, len(content), content)
        return

    is_table = block_type == "table"
    start = 0

    while start < len(content):
        end = _next_boundary(
            content,
            start,
            max_chars,
            table=is_table,
        )

        if not start < end <= len(content):
            raise RuntimeError(
                "Chunking produced an invalid source boundary."
            )

        yield TextSpan(
            start_offset=start,
            end_offset=end,
            content=content[start:end],
        )

        if end == len(content):
            break

        if is_table:
            next_start = _next_table_start(
                content,
                start,
                end,
                overlap_chars,
            )
        else:
            actual_overlap = _calculate_text_overlap(
                start,
                end,
                overlap_chars,
            )
            next_start = end - actual_overlap

        if not start < next_start < end:
            if next_start == end:
                start = end
                continue

            raise RuntimeError(
                "Chunking failed to advance to the next source position."
            )

        start = next_start
