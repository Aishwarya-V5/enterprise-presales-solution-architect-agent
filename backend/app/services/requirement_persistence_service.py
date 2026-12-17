
import logging
from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_extracted_block import DocumentExtractedBlock
from app.models.requirement import Requirement, RequirementEvidence
from app.schemas.requirements import RequirementExtractionResult


logger = logging.getLogger(__name__)


class RequirementPersistenceError(Exception):
    """Raised when extracted requirements cannot be persisted."""


class RequirementClaimLostError(RequirementPersistenceError):
    """Raised when a worker no longer owns the processing claim."""


def persist_extraction_result(
    db: Session,
    result: RequirementExtractionResult,
    claim_token: UUID,
) -> int:
    """
    Atomically replace persisted requirements for a document.

    Validate the worker claim and all evidence before replacing existing
    requirements. Ownership validation and replacement share one transaction.
    """

    document_id = result.document_id

    try:
        # Lock and validate the document claim before modifying requirements.
        document = db.scalar(
            select(Document)
            .where(Document.id == document_id)
            .with_for_update()
        )

        now = datetime.now(timezone.utc)

        if (
            document is None
            or document.requirement_processing_status != "processing"
            or document.requirement_processing_claim_token != claim_token
            or document.requirement_processing_lease_until is None
            or document.requirement_processing_lease_until <= now
        ):
            raise RequirementClaimLostError(
                "Worker no longer owns a valid requirement processing claim."
            )

        # Collect every referenced source block.
        evidence_items = [
            evidence
            for requirement in result.requirements
            for evidence in requirement.evidence
        ]

        block_ids = {item.block_id for item in evidence_items}

        blocks = {}

        if block_ids:
            block_rows = db.scalars(
                select(DocumentExtractedBlock).where(
                    DocumentExtractedBlock.id.in_(block_ids)
                )
            ).all()

            blocks = {block.id: block for block in block_rows}

        # Validate evidence against persisted source blocks.
        for requirement in result.requirements:
            for evidence in requirement.evidence:
                block = blocks.get(evidence.block_id)

                if block is None:
                    raise RequirementPersistenceError(
                        f"Evidence block {evidence.block_id} does not exist."
                    )

                if block.document_id != document_id:
                    raise RequirementPersistenceError(
                        "Evidence references a block from another document."
                    )

                if block.sequence != evidence.block_sequence:
                    raise RequirementPersistenceError(
                        "Evidence block sequence does not match the source."
                    )

                if evidence.quoted_text not in block.content:
                    raise RequirementPersistenceError(
                        "Evidence quote does not match the source block."
                    )

        # Remove previous extraction results inside this transaction.
        db.execute(
            delete(Requirement).where(
                Requirement.document_id == document_id
            )
        )

        # Insert new requirements and their evidence.
        for item in result.requirements:
            requirement = Requirement(
                document_id=document_id,
                requirement_id=item.requirement_id,
                description=item.description,
                domain=item.domain,
                requirement_type=item.requirement_type,
                priority=item.priority,
                confidence=item.confidence,
                clarification_required=item.clarification_required,
                clarification_reason=item.clarification_reason,
            )

            db.add(requirement)
            db.flush()

            for evidence in item.evidence:
                db.add(
                    RequirementEvidence(
                        requirement_id=requirement.id,
                        block_id=evidence.block_id,
                        block_sequence=evidence.block_sequence,
                        quoted_text=evidence.quoted_text,
                    )
                )

        db.commit()

        logger.info(
            "Persisted requirements: document_id=%s count=%d",
            document_id,
            len(result.requirements),
        )

        return len(result.requirements)

    except Exception as exc:
        db.rollback()

        if isinstance(exc, RequirementPersistenceError):
            raise

        logger.exception(
            "Failed to persist requirements: document_id=%s",
            document_id,
        )

        raise RequirementPersistenceError(
            "Could not persist extracted requirements."
        ) from exc
