
import logging
from pathlib import Path
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.storage import resolve_document_path
from app.ingestion.pipeline import parse_document
from app.models.document import Document
from app.models.document_extracted_block import DocumentExtractedBlock
from app.schemas.documents import DocumentResponse

logger = logging.getLogger(__name__)


class DocumentExtractionError(Exception):
    """Raised when document extraction fails."""


def extract_and_persist_document(
    db: Session,
    document_id: UUID,
) -> None:
    """
    Parse a stored document and persist its extracted blocks.

    The document status and extracted blocks are committed together,
    ensuring that a document is never marked ready without saved content.
    """
    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .with_for_update()
        .first()
    )

    if document is None:
        raise DocumentExtractionError("Document not found.")

    if document.processing_status == "ready":
        return

    if document.processing_status == "archived":
        return

    document.processing_status = "processing"
    document.processing_error = None
    db.commit()

    try:
        file_path = resolve_document_path(document.storage_key)

        if not file_path.is_file():
            raise DocumentExtractionError("Original document file not found.")

        parsed_document = parse_document(Path(file_path))

        if not parsed_document.blocks:
            raise DocumentExtractionError(
                "No extractable text or tables were found in the document."
            )

        # Replace previous results to support safe reprocessing.
        db.query(DocumentExtractedBlock).filter(
            DocumentExtractedBlock.document_id == document_id
        ).delete(synchronize_session=False)

        for block in parsed_document.blocks:
            db.add(
                DocumentExtractedBlock(
                    document_id=document_id,
                    block_type=block.block_type,
                    content=block.content,
                    sequence=block.sequence,
                    source_location=block.source.model_dump(mode="json"),
                )
            )

        document.processing_status = "ready"
        document.processing_error = None

        db.commit()

        logger.info(
            "Document extraction completed: document_id=%s blocks=%s",
            document_id,
            len(parsed_document.blocks),
        )

    except Exception as exc:
        db.rollback()

        failed_document = (
            db.query(Document)
            .filter(Document.id == document_id)
            .first()
        )

        if failed_document is not None:
            failed_document.processing_status = "failed"
            failed_document.processing_error = (
                "Document extraction failed. "
                "Check server logs for details."
            )
            db.commit()

        logger.exception(
            "Document extraction failed: document_id=%s",
            document_id,
        )

        raise DocumentExtractionError(
            "Document extraction failed."
        ) from exc
