
import logging
from uuid import UUID

from sqlalchemy.orm import Session

from app.models.document import Document
from app.services.document_extraction_service import (
    DocumentExtractionError,
    extract_and_persist_document,
)

logger = logging.getLogger(__name__)


def process_next_document(db: Session) -> dict[str, str] | None:
    """
    Claim and process one uploaded document.

    SKIP LOCKED allows multiple worker processes to claim different
    documents without waiting on one another.
    """
    document = (
        db.query(Document)
        .filter(Document.processing_status == "uploaded")
        .order_by(Document.created_at.asc(), Document.id.asc())
        .with_for_update(skip_locked=True)
        .first()
    )

    if document is None:
        db.rollback()
        return None

    document_id: UUID = document.id
    document.processing_status = "processing"
    document.processing_error = None

    # Commit the claim before parsing. Other workers will no longer
    # consider this document eligible for processing.
    db.commit()

    try:
        extract_and_persist_document(
            db=db,
            document_id=document_id,
        )
        return {
            "document_id": str(document_id),
            "status": "completed",
        }

    except DocumentExtractionError:
        logger.exception(
            "Ingestion failed for document_id=%s",
            document_id,
        )
        return {
            "document_id": str(document_id),
            "status": "failed",
        }

    except Exception:
        db.rollback()
        logger.exception(
            "Unexpected ingestion worker error for document_id=%s",
            document_id,
        )
        return {
            "document_id": str(document_id),
            "status": "failed",
        }


def process_document_batch(
    db: Session,
    batch_size: int = 5,
) -> dict[str, int]:
    """Process up to batch_size uploaded documents."""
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
