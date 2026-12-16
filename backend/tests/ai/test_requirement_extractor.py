
import json
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import MagicMock, patch

import pytest

from app.ai.services.requirement_extractor import (
    MAX_BATCH_CHARACTERS,
    RequirementExtractionError,
    _build_batches,
    extract_requirements,
)


@pytest.fixture
def document_id():
    return uuid4()


@pytest.fixture
def source_block(document_id):
    return SimpleNamespace(
        id=uuid4(),
        document_id=document_id,
        sequence=0,
        content="The solution must support 500 virtual machines.",
    )


def mock_gemini_response(text):
    response = MagicMock()
    response.text = text
    return response


def candidate_response(segment_id, quote):
    return mock_gemini_response(
        json.dumps({
            "requirements": [
                {
                    "description": quote,
                    "domain": "virtualization",
                    "requirement_type": "technical",
                    "priority": "mandatory",
                    "confidence": 0.99,
                    "clarification_required": False,
                    "clarification_reason": None,
                    "evidence": [
                        {
                            "segment_id": segment_id,
                            "quoted_text": quote,
                        }
                    ],
                }
            ]
        })
    )


@patch("app.ai.services.requirement_extractor.get_gemini_client")
def test_successful_extraction(mock_get_client, document_id, source_block):
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    mock_client.models.generate_content.return_value = candidate_response(
        "segment-00000000",
        source_block.content,
    )

    result = extract_requirements(document_id, [source_block])

    assert result.total_requirements == 1
    assert result.requirements[0].requirement_id == "REQ-001"
    assert result.requirements[0].evidence[0].block_id == source_block.id
    assert result.requirements[0].evidence[0].document_id == document_id


@patch("app.ai.services.requirement_extractor.get_gemini_client")
def test_invalid_evidence_segment_is_rejected(
    mock_get_client, document_id, source_block
):
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    mock_client.models.generate_content.return_value = candidate_response(
        "unknown-segment",
        source_block.content,
    )

    with pytest.raises(RequirementExtractionError, match="Unknown evidence"):
        extract_requirements(document_id, [source_block])


@patch("app.ai.services.requirement_extractor.get_gemini_client")
def test_empty_gemini_response_is_rejected(
    mock_get_client, document_id, source_block
):
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    mock_client.models.generate_content.return_value = mock_gemini_response(None)

    with pytest.raises(RequirementExtractionError, match="empty response"):
        extract_requirements(document_id, [source_block])


@patch("app.ai.services.requirement_extractor.get_gemini_client")
def test_invalid_structured_response_is_rejected(
    mock_get_client, document_id, source_block
):
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    mock_client.models.generate_content.return_value = mock_gemini_response(
        '{"requirements": [{"description": "Invalid requirement"}]}'
    )

    with pytest.raises(RequirementExtractionError):
        extract_requirements(document_id, [source_block])


def test_empty_document_returns_empty_result(document_id):
    result = extract_requirements(document_id, [])

    assert result.document_id == document_id
    assert result.requirements == []
    assert result.total_requirements == 0


def test_build_batches_preserves_all_source_blocks(document_id):
    blocks = [
        SimpleNamespace(
            id=uuid4(),
            document_id=document_id,
            sequence=index,
            content=f"Requirement block {index}.",
        )
        for index in range(3)
    ]

    batches, lookup = _build_batches(blocks)

    assert len(batches) == 1
    assert set(lookup["sources"].keys()) == {0, 1, 2}

    batch_data = json.loads(batches[0])
    assert len(batch_data) == 3

    assert all("segment_id" in item for item in batch_data)


def test_build_batches_splits_large_documents(document_id):
    blocks = [
        SimpleNamespace(
            id=uuid4(),
            document_id=document_id,
            sequence=0,
            content="A" * (MAX_BATCH_CHARACTERS + 100),
        ),
        SimpleNamespace(
            id=uuid4(),
            document_id=document_id,
            sequence=1,
            content="B" * 100,
        ),
    ]

    batches, lookup = _build_batches(blocks)

    assert len(batches) == 2
    assert set(lookup["sources"].keys()) == {0, 1}

    segments = lookup["segments"]

    block_zero_segments = [
        segment
        for segment in segments.values()
        if segment["block_sequence"] == 0
    ]

    assert len(block_zero_segments) == 2
    assert block_zero_segments[0]["start"] == 0
    assert block_zero_segments[0]["end"] == MAX_BATCH_CHARACTERS
    assert block_zero_segments[1]["start"] == MAX_BATCH_CHARACTERS
    assert block_zero_segments[1]["end"] == MAX_BATCH_CHARACTERS + 100


def test_build_batches_preserves_empty_document(document_id):
    batches, lookup = _build_batches([])

    assert batches == []
    assert lookup["segments"] == {}
    assert lookup["sources"] == {}


@patch("app.ai.services.requirement_extractor.get_gemini_client")
def test_evidence_quote_must_exist_in_original_block(
    mock_get_client, document_id, source_block
):
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    mock_client.models.generate_content.return_value = candidate_response(
        "segment-00000000",
        "The solution supports 900 virtual machines.",
    )

    with pytest.raises(RequirementExtractionError, match="Evidence quote"):
        extract_requirements(document_id, [source_block])


@patch("app.ai.services.requirement_extractor.get_gemini_client")
def test_evidence_from_another_segment_is_rejected(
    mock_get_client, document_id
):
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    target_quote = "The solution must support 500 virtual machines."

    block = SimpleNamespace(
        id=uuid4(),
        document_id=document_id,
        sequence=0,
        content="A" * MAX_BATCH_CHARACTERS + target_quote,
    )

    # The quote belongs to the second segment, but Gemini references
    # the first segment.
    mock_client.models.generate_content.return_value = candidate_response(
        "segment-00000000",
        target_quote,
    )

    with pytest.raises(
        RequirementExtractionError,
        match="referenced segment",
    ):
        extract_requirements(document_id, [block])
