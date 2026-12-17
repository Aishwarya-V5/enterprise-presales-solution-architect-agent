
import logging
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.services.requirement_extractor import (
    RequirementExtractionError,
    extract_requirements,
)
from app.models.document import Document
from app.models.document_extracted_block import DocumentExtractedBlock
from app.schemas.requirements import RequirementExtractionResult
from app.services.requirement_persistence_service import (
    RequirementPersistenceError,
    persist_extraction_result,
)


logger = logging.getLogger(__name__)


class RequirementProcessingError(Exception):
    """Raised when document requirement processing fails."""


def process_document_requirements(
    db: Session,
    document_id: UUID,
    claim_token: UUID,
) -> RequirementExtractionResult:
    """
    Extract, validate, and persist requirements for a document.

    The claim token is forwarded to persistence to ensure that only
    the current worker can commit extracted requirements.
    """

    try:
        document = db.scalar(
            select(Document).where(Document.id == document_id)
        )

        if document is None:
            raise RequirementProcessingError(
                "Document does not exist."
            )

        if document.processing_status != "ready":
            raise RequirementProcessingError(
                "Document must be fully extracted before requirement processing."
            )

        blocks = db.scalars(
            select(DocumentExtractedBlock)
            .where(
                DocumentExtractedBlock.document_id == document_id
            )
            .order_by(DocumentExtractedBlock.sequence)
        ).all()

        if not blocks:
            raise RequirementProcessingError(
                "Document contains no extracted text blocks."
            )

        result = extract_requirements(
            document_id=document_id,
            blocks=blocks,
        )

        if not isinstance(result, RequirementExtractionResult):
            raise RequirementProcessingError(
                "Requirement extractor returned an invalid result."
            )

        persist_extraction_result(
            db=db,
            result=result,
            claim_token=claim_token,
        )

        logger.info(
            "Requirement processing completed: "
            "document_id=%s extracted=%d",
            document_id,
            result.total_requirements,
        )

        return result

    except (
        RequirementExtractionError,
        RequirementPersistenceError,
    ):
        logger.exception(
            "Requirement processing failed: document_id=%s",
            document_id,
        )
        raise

    except RequirementProcessingError:
        raise

    except Exception as exc:
        db.rollback()

        logger.exception(
            "Unexpected requirement processing failure: document_id=%s",
            document_id,
        )

        raise RequirementProcessingError(
            "Could not process document requirements."
        ) from exc
