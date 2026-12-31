"""Tests for OEM discovery schemas."""

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.schemas.oem_discovery import (
    OEMCandidateReviewRequest,
    OEMCandidateStatus,
    OEMDiscoveryRequest,
    OEMDiscoveryStatus,
    OEMProductCandidateCreate,
    OEMSourceReference,
    OEMSourceType,
)


def test_discovery_request_accepts_valid_input():
    request = OEMDiscoveryRequest(
        baseline_id=uuid4(),
        additional_search_terms=["enterprise backup"],
        preferred_categories=["backup"],
    )

    assert request.additional_search_terms == ["enterprise backup"]


def test_discovery_request_rejects_empty_search_term():
    with pytest.raises(ValidationError):
        OEMDiscoveryRequest(
            baseline_id=uuid4(),
            additional_search_terms=["  "],
        )


def test_discovery_request_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        OEMDiscoveryRequest(
            baseline_id=uuid4(),
            unexpected="value",
        )


def test_source_reference_accepts_valid_official_url():
    source = OEMSourceReference(
        source_url="https://www.example.com/datasheet.pdf",
        source_type=OEMSourceType.DATASHEET,
        title="Product Datasheet",
        publisher="Example OEM",
        retrieved_at=datetime.now(timezone.utc),
    )

    assert str(source.source_url).startswith("https://")


def test_source_reference_rejects_invalid_url():
    with pytest.raises(ValidationError):
        OEMSourceReference(
            source_url="not-a-url",
            source_type=OEMSourceType.DATASHEET,
            title="Product Datasheet",
        )


def test_source_reference_rejects_invalid_content_hash():
    with pytest.raises(ValidationError):
        OEMSourceReference(
            source_url="https://www.example.com/datasheet.pdf",
            source_type=OEMSourceType.DATASHEET,
            title="Product Datasheet",
            content_hash="invalid",
        )


def test_candidate_accepts_valid_input():
    candidate = OEMProductCandidateCreate(
        oem_name="Example OEM",
        product_name="Enterprise Backup",
        category="backup",
        confidence_score=0.85,
        source_references=[
            {
                "source_url": "https://www.example.com/product",
                "source_type": "official_product_page",
                "title": "Official Product Page",
            }
        ],
    )

    assert candidate.confidence_score == 0.85
    assert len(candidate.source_references) == 1


@pytest.mark.parametrize(
    "score",
    [-0.1, 1.1],
)
def test_candidate_rejects_out_of_range_confidence(score):
    with pytest.raises(ValidationError):
        OEMProductCandidateCreate(
            oem_name="Example OEM",
            product_name="Enterprise Backup",
            confidence_score=score,
        )


def test_candidate_rejects_blank_product_name():
    with pytest.raises(ValidationError):
        OEMProductCandidateCreate(
            oem_name="Example OEM",
            product_name="   ",
        )


def test_candidate_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        OEMProductCandidateCreate(
            oem_name="Example OEM",
            product_name="Enterprise Backup",
            unsupported_field="value",
        )


def test_candidate_review_accepts_approval():
    review = OEMCandidateReviewRequest(
        status=OEMCandidateStatus.APPROVED,
        review_notes="Verified against official documentation.",
    )

    assert review.status == OEMCandidateStatus.APPROVED


def test_candidate_review_rejects_unknown_status():
    with pytest.raises(ValidationError):
        OEMCandidateReviewRequest(
            status="verified",
        )


def test_discovery_status_enum_values():
    assert OEMDiscoveryStatus.PENDING.value == "pending"
    assert OEMDiscoveryStatus.RUNNING.value == "running"
    assert OEMDiscoveryStatus.COMPLETED.value == "completed"
    assert OEMDiscoveryStatus.FAILED.value == "failed"
