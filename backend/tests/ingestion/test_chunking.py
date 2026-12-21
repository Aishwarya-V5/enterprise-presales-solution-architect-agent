import pytest

from app.ingestion.chunking import TextSpan, split_block_text


def test_table_spans_without_database_records():
    spans = split_block_text("A | B\n1 | 2", block_type="table", max_chars=9)
    assert list(spans) == [TextSpan(0, 6, "A | B\n"), TextSpan(6, 11, "1 | 2")]


@pytest.mark.parametrize("overlap", [1, 3, 7])
def test_overlap_makes_progress(overlap):
    text = "1234567 你好 world longtext"
    spans = list(split_block_text(text, block_type="text", max_chars=8, overlap_chars=overlap))
    assert spans[-1].end_offset == len(text)
    for first, second in zip(spans, spans[1:]):
        assert first.end_offset < second.end_offset
        assert first.end_offset - second.start_offset == overlap
        assert first.content[-overlap:] == second.content[:overlap]


def test_table_overlap_repeats_complete_rows():
    spans = split_block_text("aaa\nbbb\nccc\n", block_type="table", max_chars=8, overlap_chars=5)
    assert [s.content for s in spans] == ["aaa\nbbb\n", "bbb\nccc\n"]


@pytest.mark.parametrize("overlap", [-1, True, 8])
def test_invalid_overlap(overlap):
    with pytest.raises(ValueError):
        list(split_block_text("text", block_type="text", max_chars=8, overlap_chars=overlap))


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
