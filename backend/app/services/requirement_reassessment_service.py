from uuid import UUID

from sqlalchemy.orm import Session

from app.ai.services.requirement_reassessor import reassess_requirements
from app.schemas.requirement_reassessment import RequirementReassessmentResult
from app.services.requirement_context_service import (
    ReassessmentContextError,
    ReassessmentDocumentNotFoundError,
    ReassessmentNotReadyError,
    load_reassessment_requirements,
)


def reassess_document_requirements(
    db: Session, *, document_id: UUID
) -> RequirementReassessmentResult:
    """Read persisted facts without flushing or ending the caller's transaction."""
    items = load_reassessment_requirements(db, document_id)

    # Phase 3 handles empty input locally and preserves typed provider errors.
    return reassess_requirements(document_id=document_id, requirements=items)
