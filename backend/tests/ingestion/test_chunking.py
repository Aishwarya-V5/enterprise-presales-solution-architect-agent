import pytest

from app.ingestion.chunking import TextSpan, split_block_text


def test_table_spans_without_database_records():
    spans = split_block_text("A | B\n1 | 2", block_type="table", max_chars=9)
    assert list(spans) == [TextSpan(0, 6, "A | B\n"), TextSpan(6, 11, "1 | 2")]


def test_source_offsets_are_lossless():
    text = "ΩEM\n\n容量 🚀\r\n" + "x" * 24
    spans = list(split_block_text(text, block_type="text", max_chars=8))
    assert spans[0].content == "ΩEM\n\n"
    assert "".join(span.content for span in spans) == text
    for start, end, content in spans:
        assert text[start:end] == content
        assert 0 < end - start <= 8


@pytest.mark.parametrize(
    "content, kind, limit",
    [(" ", "text", 10), ("sample", "image", 10), ("sample", "table", 0)],
)
def test_reject_invalid_input(content, kind, limit):
    with pytest.raises(ValueError):
        list(split_block_text(content, block_type=kind, max_chars=limit))
