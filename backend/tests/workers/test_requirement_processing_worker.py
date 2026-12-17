
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from app.ai.services.requirement_extractor import (
    TransientRequirementExtractionError,
)
from app.models.document import Document
from app.services.requirement_processing_service import (
    RequirementProcessingError,
)
from app.workers import requirement_processing_worker as worker


def test_transient_gemini_error_schedules_retry(
    processing_context,
    monkeypatch,
):
    db = processing_context["db"]
    document_id = processing_context["document_id"]

    def mock_processing(**kwargs):
        raise TransientRequirementExtractionError(
            "Gemini unavailable",
            status_code=503,
        )

    monkeypatch.setattr(
        worker,
        "process_document_requirements",
        mock_processing,
    )

    result = worker.process_next_document(db)
    document = db.get(Document, document_id)

    assert result["status"] == "retry_scheduled"
    assert document.requirement_processing_status == "pending"
    assert document.requirement_processing_attempts == 1
    assert document.requirement_next_retry_at is not None
    assert document.requirement_next_retry_at > datetime.now(timezone.utc)
    assert "503" in document.requirement_processing_error
    assert document.requirement_processing_claim_token is None
    assert document.requirement_processing_started_at is None
    assert document.requirement_processing_lease_until is None


def test_retry_exhaustion_marks_document_failed(
    processing_context,
    monkeypatch,
):
    db = processing_context["db"]
    document_id = processing_context["document_id"]

    document = db.get(Document, document_id)
    document.requirement_processing_attempts = (
        worker.MAX_ATTEMPTS - 1
    )
    db.commit()

    monkeypatch.setattr(
        worker,
        "process_document_requirements",
        lambda **kwargs: _raise_transient_error(),
    )

    result = worker.process_next_document(db)
    document = db.get(Document, document_id)

    assert result["status"] == "failed"
    assert document.requirement_processing_status == "failed"
    assert document.requirement_processing_attempts == worker.MAX_ATTEMPTS
    assert document.requirement_next_retry_at is None
    assert "Maximum attempts" in document.requirement_processing_error
    assert document.requirement_processing_claim_token is None
    assert document.requirement_processing_started_at is None
    assert document.requirement_processing_lease_until is None


def _raise_transient_error():
    raise TransientRequirementExtractionError(
        "Gemini unavailable",
        status_code=503,
    )


def test_permanent_processing_error_marks_document_failed(
    processing_context,
    monkeypatch,
):
    db = processing_context["db"]
    document_id = processing_context["document_id"]

    def mock_processing(**kwargs):
        raise RequirementProcessingError(
            "Permanent processing failure"
        )

    monkeypatch.setattr(
        worker,
        "process_document_requirements",
        mock_processing,
    )

    result = worker.process_next_document(db)
    document = db.get(Document, document_id)

    assert result["status"] == "failed"
    assert document.requirement_processing_status == "failed"
    assert document.requirement_processing_attempts == 1
    assert document.requirement_next_retry_at is None
    assert document.requirement_processing_claim_token is None
    assert document.requirement_processing_started_at is None
    assert document.requirement_processing_lease_until is None


def test_future_retry_is_not_claimed(processing_context):
    db = processing_context["db"]
    document_id = processing_context["document_id"]

    document = db.get(Document, document_id)
    document.requirement_next_retry_at = (
        datetime.now(timezone.utc) + timedelta(minutes=10)
    )
    db.commit()

    result = worker.process_next_document(db)

    assert result is None

    document = db.get(Document, document_id)
    assert document.requirement_processing_status == "pending"


def test_expired_lease_is_reclaimed_with_new_claim_token(
    processing_context,
    monkeypatch,
):
    db = processing_context["db"]
    document_id = processing_context["document_id"]

    old_token = uuid4()
    captured = {}

    document = db.get(Document, document_id)
    document.requirement_processing_status = "processing"
    document.requirement_processing_attempts = 1
    document.requirement_processing_claim_token = old_token
    document.requirement_processing_started_at = (
        datetime.now(timezone.utc) - timedelta(minutes=10)
    )
    document.requirement_processing_lease_until = (
        datetime.now(timezone.utc) - timedelta(minutes=5)
    )
    db.commit()

    def mock_processing(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(
        worker,
        "process_document_requirements",
        mock_processing,
    )

    result = worker.process_next_document(db)
    document = db.get(Document, document_id)

    assert result["status"] == "completed"
    assert captured["document_id"] == document_id
    assert captured["claim_token"] != old_token
    assert document.requirement_processing_status == "ready"
    assert document.requirement_processing_attempts == 2
    assert document.requirement_processing_claim_token is None
    assert document.requirement_processing_started_at is None
    assert document.requirement_processing_lease_until is None


def test_stale_claim_cannot_complete_or_mark_document_failed(
    processing_context,
):
    db = processing_context["db"]
    document_id = processing_context["document_id"]

    current_token = uuid4()
    stale_token = uuid4()

    document = db.get(Document, document_id)
    document.requirement_processing_status = "processing"
    document.requirement_processing_claim_token = current_token
    document.requirement_processing_started_at = datetime.now(timezone.utc)
    document.requirement_processing_lease_until = (
        datetime.now(timezone.utc) + timedelta(minutes=5)
    )
    db.commit()

    completed = worker._complete_claim(
        db,
        document_id,
        stale_token,
    )

    failed = worker._mark_failed(
        db,
        document_id,
        stale_token,
    )

    document = db.get(Document, document_id)

    assert completed is False
    assert failed == "claim_lost"
    assert document.requirement_processing_status == "processing"
    assert document.requirement_processing_claim_token == current_token


def test_stale_claim_cannot_schedule_retry(
    processing_context,
):
    db = processing_context["db"]
    document_id = processing_context["document_id"]

    current_token = uuid4()
    stale_token = uuid4()

    document = db.get(Document, document_id)
    document.requirement_processing_status = "processing"
    document.requirement_processing_attempts = 1
    document.requirement_processing_claim_token = current_token
    document.requirement_processing_started_at = datetime.now(timezone.utc)
    document.requirement_processing_lease_until = (
        datetime.now(timezone.utc) + timedelta(minutes=5)
    )
    db.commit()

    result = worker._schedule_retry(
        db,
        document_id,
        stale_token,
        503,
    )

    document = db.get(Document, document_id)

    assert result == "claim_lost"
    assert document.requirement_processing_status == "processing"
    assert document.requirement_processing_claim_token == current_token
    assert document.requirement_next_retry_at is None


def test_heartbeat_renews_active_lease(processing_context):
    db = processing_context["db"]
    document_id = processing_context["document_id"]
    claim_token = uuid4()

    document = db.get(Document, document_id)
    document.requirement_processing_status = "processing"
    document.requirement_processing_claim_token = claim_token
    document.requirement_processing_started_at = datetime.now(timezone.utc)
    document.requirement_processing_lease_until = (
        datetime.now(timezone.utc) + timedelta(seconds=60)
    )
    db.commit()

    original_lease = document.requirement_processing_lease_until

    renewed = worker._renew_lease(document_id, claim_token)

    db.refresh(document)

    assert renewed is True
    assert document.requirement_processing_lease_until > original_lease
    assert document.requirement_processing_claim_token == claim_token
    assert document.requirement_processing_status == "processing"
