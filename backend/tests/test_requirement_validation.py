
from uuid import uuid4

import pytest

from app.schemas.requirements import (
    ExtractedRequirement,
    RequirementEvidence,
    RequirementExtractionResult,
)
from app.services.requirement_validation_service import (
    RequirementValidationError,
    validate_extraction_result,
)


def create_valid_result():
    document_id = uuid4()
    block_id = uuid4()

    result = RequirementExtractionResult(
        document_id=document_id,
        total_requirements=1,
        requirements=[
            ExtractedRequirement(
                requirement_id="REQ-001",
                description="The solution must support 100 virtual machines.",
                domain="compute",
                requirement_type="technical",
                priority="mandatory",
                confidence=0.95,
                evidence=[
                    RequirementEvidence(
                        document_id=document_id,
                        block_id=block_id,
                        block_sequence=0,
                        quoted_text="must support 100 virtual machines",
                    )
                ],
            )
        ],
    )

    source_blocks = {
        block_id: {
            "document_id": document_id,
            "sequence": 0,
            "content": (
                "The solution must support 100 virtual machines."
            ),
        }
    }

    return result, source_blocks


def test_valid_evidence_is_accepted():
    result, source_blocks = create_valid_result()

    validated = validate_extraction_result(
        result,
        source_blocks,
    )

    assert validated.total_requirements == 1


def test_unknown_source_block_is_rejected():
    result, source_blocks = create_valid_result()

    result.requirements[0].evidence[0].block_id = uuid4()

    with pytest.raises(RequirementValidationError):
        validate_extraction_result(result, source_blocks)


def test_invalid_evidence_quote_is_rejected():
    result, source_blocks = create_valid_result()

    result.requirements[0].evidence[0].quoted_text = "Invented requirement"

    with pytest.raises(RequirementValidationError):
        validate_extraction_result(result, source_blocks)


def test_missing_clarification_reason_is_rejected():
    result, source_blocks = create_valid_result()

    result.requirements[0].clarification_required = True

    with pytest.raises(RequirementValidationError):
        validate_extraction_result(result, source_blocks)


def test_requirement_count_mismatch_is_rejected():
    result, source_blocks = create_valid_result()

    result.total_requirements = 5

    with pytest.raises(RequirementValidationError):
        validate_extraction_result(result, source_blocks)
