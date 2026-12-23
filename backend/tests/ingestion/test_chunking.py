
import pytest

from app.ingestion.chunking import split_block_text


@pytest.mark.parametrize(
    "block_type",
    [
        "text",
        "heading",
        "list",
        "table",
        "caption",
        "figure_reference",
    ],
)
def test_all_supported_block_types(block_type):
    content = "A" * 2500

    spans = list(
        split_block_text(
            content,
            block_type=block_type,
            max_chars=1000,
            overlap_chars=100,
        )
    )

    assert len(spans) > 1
    assert all(len(span.content) <= 1000 for span in spans)


def test_short_content_produces_one_span():
    content = "Short technical content."

    spans = list(
        split_block_text(
            content,
            block_type="heading",
            max_chars=1000,
        )
    )

    assert len(spans) == 1
    assert spans[0].content == content
    assert spans[0].start_offset == 0
    assert spans[0].end_offset == len(content)


def test_offsets_match_original_content():
    content = (
        "Introduction\n\n"
        "First technical paragraph.\n\n"
        "Second technical paragraph.\n\n"
        "Third technical paragraph."
    )

    spans = list(
        split_block_text(
            content,
            block_type="text",
            max_chars=40,
            overlap_chars=5,
        )
    )

    for span in spans:
        assert content[span.start_offset:span.end_offset] == span.content
        assert len(span.content) <= 40


def test_table_chunks_prefer_row_boundaries():
    content = (
        "Header A | Header B\n"
        "Row one | Description one\n"
        "Row two | Description two\n"
        "Row three | Description three\n"
    )

    spans = list(
        split_block_text(
            content,
            block_type="table",
            max_chars=45,
            overlap_chars=10,
        )
    )

    for span in spans:
        assert len(span.content) <= 45

    assert spans[0].start_offset == 0


def test_oversized_table_row_does_not_exceed_limit():
    content = (
        "Header\n"
        + "X" * 200
        + "\n"
    )

    spans = list(
        split_block_text(
            content,
            block_type="table",
            max_chars=50,
            overlap_chars=5,
        )
    )

    assert all(len(span.content) <= 50 for span in spans)


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        list(
            split_block_text(
                "Some content",
                block_type="text",
                max_chars=100,
                overlap_chars=100,
            )
        )


def test_unsupported_block_type_is_rejected():
    with pytest.raises(ValueError):
        list(
            split_block_text(
                "Some content",
                block_type="unknown",
                max_chars=100,
            )
        )
