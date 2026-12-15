
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import MagicMock, patch

import pytest

from app.ai.services.requirement_extractor import (
    RequirementExtractionError,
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


@patch("app.ai.services.requirement_extractor.get_gemini_client")
def test_successful_extraction(mock_get_client, document_id, source_block):
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    mock_client.models.generate_content.return_value = mock_gemini_response(
        """
        {
            "requirements": [
                {
                    "description": "The solution must support 500 virtual machines.",
                    "domain": "virtualization",
                    "requirement_type": "technical",
                    "priority": "mandatory",
                    "confidence": 0.99,
                    "clarification_required": false,
                    "clarification_reason": null,
                    "evidence": [
                        {
                            "block_sequence": 0,
                            "quoted_text": "The solution must support 500 virtual machines."
                        }
                    ]
                }
            ]
        }
        """
    )

    result = extract_requirements(document_id, [source_block])

    assert result.total_requirements == 1
    assert result.requirements[0].requirement_id == "REQ-001"
    assert result.requirements[0].evidence[0].block_id == source_block.id
    assert result.requirements[0].evidence[0].document_id == document_id


@patch("app.ai.services.requirement_extractor.get_gemini_client")
def test_invalid_evidence_block_is_rejected(
    mock_get_client, document_id, source_block
):
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    mock_client.models.generate_content.return_value = mock_gemini_response(
        """
        {
            "requirements": [
                {
                    "description": "The solution must support 500 virtual machines.",
                    "domain": "virtualization",
                    "requirement_type": "technical",
                    "priority": "mandatory",
                    "confidence": 0.99,
                    "clarification_required": false,
                    "clarification_reason": null,
                    "evidence": [
                        {
                            "block_sequence": 999,
                            "quoted_text": "The solution must support 500 virtual machines."
                        }
                    ]
                }
            ]
        }
        """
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



from app.ai.services.requirement_extractor import (
    MAX_BATCH_CHARACTERS,
    _build_batches,
)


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

    batches, source_lookup = _build_batches(blocks)

    assert len(batches) == 1
    assert set(source_lookup.keys()) == {0, 1, 2}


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

    batches, source_lookup = _build_batches(blocks)

    assert len(batches) == 2
    assert set(source_lookup.keys()) == {0, 1}


def test_build_batches_preserves_empty_document(document_id):
    batches, source_lookup = _build_batches([])

    assert batches == []
    assert source_lookup == {}
