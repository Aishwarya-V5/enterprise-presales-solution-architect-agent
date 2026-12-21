from uuid import uuid4

import pytest

from app.models.document_extracted_block import DocumentExtractedBlock
from app.services.document_chunking import chunk_document_blocks


DOCUMENT_ID = uuid4()


def block(content="Original text", sequence=0, **overrides):
    values = dict(
        id=uuid4(),
        document_id=DOCUMENT_ID,
        sequence=sequence,
        content=content,
        block_type="text",
        source_location=dict(filename="spec.pdf", file_type="pdf", page_number=4),
    )
    return DocumentExtractedBlock(**(values | overrides))


def test_order_and_citations_are_stable():
    first = block()
    second = block(sequence=1)
    chunks = chunk_document_blocks([second, first], document_id=DOCUMENT_ID)
    assert chunks == chunk_document_blocks([first, second], document_id=DOCUMENT_ID)
    assert [item.block_id for item in chunks] == [first.id, second.id]
    assert [item.block_sequence for item in chunks] == [0, 1]
    assert all(item.document_id == DOCUMENT_ID for item in chunks)
    assert chunks[0].source_location.page_number == 4
    assert chunks[0].content == first.content


@pytest.mark.parametrize("limit", [1, 2, 7, 21, 2000])
def test_offsets_reconstruct_unicode_and_whitespace(limit):
    original = "  αβ\n\nRésumé 🚀\r\n" + "長" * 35 + "  "
    source = block(original)
    chunks = chunk_document_blocks([source], document_id=DOCUMENT_ID, max_chars=limit)
    assert source.content == original
    assert "".join(item.content for item in chunks) == original
    for item in chunks:
        assert 0 < len(item.content) <= limit
        assert original[item.start_offset:item.end_offset] == item.content


@pytest.mark.parametrize("file_type", ["docx", "xlsx"])
def test_table_preserves_rows_and_block_location(file_type):
    location = dict(filename=f"spec.{file_type}", file_type=file_type)
    if file_type == "xlsx":
        location.update(sheet_name="Servers", cell_range="A1:B3")
    else:
        location.update(table_index=2)
    source = block("A | B\n1 | 2\n3 | 4", block_type="table", source_location=location)
    chunks = chunk_document_blocks([source], document_id=DOCUMENT_ID, max_chars=10)
    assert [item.content for item in chunks] == ["A | B\n", "1 | 2\n", "3 | 4"]
    assert all(item.source_location.model_dump(exclude_none=True) == location for item in chunks)


def test_oversized_row_and_paragraph_boundaries():
    table = block("abcdefghij\nx", block_type="table")
    text = block("first\n\nsecond", sequence=1)
    chunks = chunk_document_blocks([table, text], document_id=DOCUMENT_ID, max_chars=8)
    assert [item.content for item in chunks] == ["abcdefgh", "ij\nx", "first\n\n", "second"]


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_limits(limit):
    with pytest.raises(ValueError, match="max_chars"):
        chunk_document_blocks([block()], document_id=DOCUMENT_ID, max_chars=limit)


def test_rejects_cross_document_and_duplicate_blocks():
    source = block()
    with pytest.raises(ValueError, match="another document"):
        chunk_document_blocks([source], document_id=uuid4())
    for duplicate in [block(), block(sequence=1, id=source.id)]:
        with pytest.raises(ValueError, match="Duplicate"):
            chunk_document_blocks([source, duplicate], document_id=DOCUMENT_ID)


@pytest.mark.parametrize("invalid", [dict(content=" "), dict(source_location={}), dict(sequence=-1)])
def test_rejects_missing_content_or_invalid_citations(invalid):
    with pytest.raises(ValueError):
        chunk_document_blocks([block(**invalid)], document_id=DOCUMENT_ID)
