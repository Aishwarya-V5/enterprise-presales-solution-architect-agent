
import logging
from uuid import UUID

from sqlalchemy.orm import Session

from app.models.document import Document
from app.services.requirement_processing_service import (
    RequirementProcessingError,
    process_document_requirements,
)

logger = logging.getLogger(__name__)


def process_next_document(db: Session) -> dict[str, str] | None:
    """
    Claim and process one document whose text extraction is complete.

    SKIP LOCKED allows multiple worker processes to claim different
    documents without waiting on one another.
    """
    document = (
        db.query(Document)
        .filter(
            Document.processing_status == "ready",
            Document.requirement_processing_status == "pending",
        )
        .order_by(Document.created_at.asc(), Document.id.asc())
        .with_for_update(skip_locked=True)
        .first()
    )

    if document is None:
        db.rollback()
        return None

    document_id: UUID = document.id
    document.requirement_processing_status = "processing"
    document.requirement_processing_error = None

    # Commit the claim before calling Gemini.
    db.commit()

    try:
        process_document_requirements(
            db=db,
            document_id=document_id,
        )

        document = db.get(Document, document_id)
        if document is None:
            return {
                "document_id": str(document_id),
                "status": "failed",
            }

        document.requirement_processing_status = "ready"
        document.requirement_processing_error = None
        db.commit()

        logger.info(
            "Requirement processing completed for document_id=%s",
            document_id,
        )

        return {
            "document_id": str(document_id),
            "status": "completed",
        }

    except RequirementProcessingError:
        db.rollback()
        logger.exception(
            "Requirement processing failed for document_id=%s",
            document_id,
        )
        _mark_failed(db, document_id)

        return {
            "document_id": str(document_id),
            "status": "failed",
        }

    except Exception:
        db.rollback()
        logger.exception(
            "Unexpected requirement worker error for document_id=%s",
            document_id,
        )
        _mark_failed(db, document_id)

        return {
            "document_id": str(document_id),
            "status": "failed",
        }


def _mark_failed(db: Session, document_id: UUID) -> None:
    """Persist a safe failure status without exposing internal errors."""
    try:
        document = db.get(Document, document_id)

        if document is None:
            return

        document.requirement_processing_status = "failed"
        document.requirement_processing_error = (
            "Requirement extraction failed. Check worker logs."
        )
        db.commit()

    except Exception:
        db.rollback()
        logger.exception(
            "Could not persist requirement failure status "
            "for document_id=%s",
            document_id,
        )


def process_document_batch(
    db: Session,
    batch_size: int = 5,
) -> dict[str, int]:
    """Process up to batch_size pending documents."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    completed = 0
    failed = 0

    for _ in range(batch_size):
        result = process_next_document(db)

        if result is None:
            break

        if result["status"] == "completed":
            completed += 1
        else:
            failed += 1

    return {
        "completed": completed,
        "failed": failed,
    }
