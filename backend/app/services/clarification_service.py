
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models.clarification_answer import ClarificationAnswer
from app.models.clarification_question import ClarificationQuestion
from app.models.requirement import Requirement, RequirementEvidence
from app.models.clarification_question_evidence import (
    ClarificationQuestionEvidence,
)
from app.schemas.clarifications import ClarificationAnswerSource


def record_clarification_answer(
    db: Session,
    *,
    document_id: UUID,
    clarification_id: UUID,
    answer: str,
    source: ClarificationAnswerSource,
    recorded_by: UUID,
) -> ClarificationAnswer | None:
    """Append an answer if the question belongs to this document."""
    try:
        question_id = db.scalar(
            select(ClarificationQuestion.id).where(
                ClarificationQuestion.id == clarification_id,
                ClarificationQuestion.document_id == document_id,
            )
        )
        if question_id is None:
            return None

        record = ClarificationAnswer(
            question_id=question_id,
            answer=answer,
            source=source,
            recorded_by=recorded_by,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record
    except Exception:
        db.rollback()
        raise


def list_document_clarifications(
    db: Session,
    *,
    document_id: UUID,
    offset: int = 0,
    limit: int = 50,
) -> list[ClarificationQuestion]:
    """
    Return clarification questions belonging to a document.

    Evidence and answer relationships are eagerly loaded to avoid
    unnecessary database queries during API response serialization.
    """

    statement = (
        select(ClarificationQuestion)
        .where(ClarificationQuestion.document_id == document_id)
        .options(
            selectinload(ClarificationQuestion.answers),
            selectinload(
                ClarificationQuestion.evidence
            ).selectinload(
                ClarificationQuestionEvidence.evidence
            ).selectinload(
                RequirementEvidence.block
            ),
        )
        .order_by(
            ClarificationQuestion.created_at.desc(),
            ClarificationQuestion.id.desc(),
        )
        .offset(offset)
        .limit(limit)
    )

    return list(db.scalars(statement).all())


def create_manual_clarification(
    db: Session,
    *,
    document_id: UUID,
    requirement_id: UUID,
    question: str,
    reason: str,
    created_by: UUID,
) -> ClarificationQuestion:
    """
    Create a clarification question manually submitted by an architect.

    The question must reference a requirement belonging to the
    specified document.

    Architect-created questions start as drafts and must follow
    the same approval workflow as agent-generated questions.
    """

    normalized_question = question.strip()
    normalized_reason = reason.strip()

    # Service-level validation protects callers outside the API layer.
    if len(normalized_question) < 10:
        raise ValueError(
            "Clarification question must contain at least 10 characters."
        )

    if len(normalized_question) > 5000:
        raise ValueError(
            "Clarification question cannot exceed 5000 characters."
        )

    if len(normalized_reason) < 5:
        raise ValueError(
            "Clarification reason must contain at least 5 characters."
        )

    if len(normalized_reason) > 5000:
        raise ValueError(
            "Clarification reason cannot exceed 5000 characters."
        )

    # Validate that the requirement belongs to this document.
    requirement = db.scalar(
        select(Requirement).where(
            Requirement.id == requirement_id,
            Requirement.document_id == document_id,
        )
    )

    if requirement is None:
        raise ValueError(
            "Requirement does not belong to the specified document."
        )

    clarification = ClarificationQuestion(
        document_id=document_id,
        requirement_id=requirement.id,
        question=normalized_question,
        reason=normalized_reason,
        source="architect",
        status="draft",
        created_by=created_by,
    )

    try:
        db.add(clarification)
        db.commit()
        db.refresh(clarification)

    except Exception:
        db.rollback()
        raise

    return clarification
