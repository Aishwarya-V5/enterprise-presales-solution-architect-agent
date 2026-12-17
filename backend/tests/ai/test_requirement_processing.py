
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.models.document import Document
from app.models.requirement import Requirement
from app.schemas.requirements import (
    ExtractedRequirement,
    RequirementEvidence,
    RequirementExtractionResult,
)
from app.services import requirement_processing_service as processing


def create_extraction_result(document_id, block_id):
    return RequirementExtractionResult(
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


def create_processing_claim(db, document_id):
    """Create a valid processing claim for direct service tests."""
    claim_token = uuid4()
    now = datetime.now(timezone.utc)

    document = db.get(Document, document_id)
    document.requirement_processing_status = "processing"
    document.requirement_processing_attempts = 1
    document.requirement_processing_claim_token = claim_token
    document.requirement_processing_started_at = now
    document.requirement_processing_lease_until = (
        now + timedelta(minutes=5)
    )
    db.commit()

    return claim_token


def test_successful_requirement_processing(
    processing_context,
    monkeypatch,
):
    db = processing_context["db"]
    document_id = processing_context["document_id"]
    block_id = processing_context["block_id"]

    claim_token = create_processing_claim(db, document_id)

    expected_result = create_extraction_result(
        document_id,
        block_id,
    )

    def mock_extractor(*, document_id, blocks):
        assert document_id == processing_context["document_id"]
        assert len(blocks) == 1
        assert blocks[0].id == block_id
        return expected_result

    monkeypatch.setattr(
        processing,
        "extract_requirements",
        mock_extractor,
    )

    result = processing.process_document_requirements(
        db,
        document_id,
        claim_token,
    )

    assert result.total_requirements == 1

    persisted = db.scalars(
        select(Requirement).where(
            Requirement.document_id == document_id
        )
    ).all()

    assert len(persisted) == 1
    assert persisted[0].requirement_id == "REQ-001"


def test_extraction_failure_does_not_persist(
    processing_context,
    monkeypatch,
):
    db = processing_context["db"]
    document_id = processing_context["document_id"]

    claim_token = create_processing_claim(db, document_id)

    def mock_extractor(*, document_id, blocks):
        raise processing.RequirementExtractionError(
            "Simulated extraction failure"
        )

    monkeypatch.setattr(
        processing,
        "extract_requirements",
        mock_extractor,
    )

    with pytest.raises(processing.RequirementExtractionError):
        processing.process_document_requirements(
            db,
            document_id,
            claim_token,
        )

    persisted = db.scalars(
        select(Requirement).where(
            Requirement.document_id == document_id
        )
    ).all()

    assert persisted == []


def test_document_must_be_ready(processing_context):
    db = processing_context["db"]
    document_id = processing_context["document_id"]

    claim_token = create_processing_claim(db, document_id)

    document = db.get(Document, document_id)
    document.processing_status = "processing"
    db.commit()

    with pytest.raises(processing.RequirementProcessingError):
        processing.process_document_requirements(
            db,
            document_id,
            claim_token,
        )


def test_missing_document_is_rejected(processing_context):
    db = processing_context["db"]

    with pytest.raises(processing.RequirementProcessingError):
        processing.process_document_requirements(
            db,
            uuid4(),
            uuid4(),
        )


def test_empty_extraction_result_is_persisted(
    processing_context,
    monkeypatch,
):
    db = processing_context["db"]
    document_id = processing_context["document_id"]

    claim_token = create_processing_claim(db, document_id)

    empty_result = RequirementExtractionResult(
        document_id=document_id,
        requirements=[],
        total_requirements=0,
    )

    monkeypatch.setattr(
        processing,
        "extract_requirements",
        lambda **kwargs: empty_result,
    )

    result = processing.process_document_requirements(
        db,
        document_id,
        claim_token,
    )

    assert result.total_requirements == 0

    persisted = db.scalars(
        select(Requirement).where(
            Requirement.document_id == document_id
        )
    ).all()

    assert persisted == []
