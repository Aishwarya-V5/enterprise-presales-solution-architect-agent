
import logging
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.clarification_question import ClarificationQuestion
from app.models.clarification_question_evidence import (
    ClarificationQuestionEvidence,
)
from app.models.requirement import Requirement, RequirementEvidence
from app.services.clarification_generation_service import ClarificationDraft

logger = logging.getLogger(__name__)


class ClarificationPersistenceError(Exception):
    """Raised when a clarification draft cannot be persisted."""


def persist_clarification_draft(
    db: Session,
    *,
    document_id: UUID,
    draft: ClarificationDraft,
    created_by: UUID | None = None,
) -> ClarificationQuestion:
    """
    Persist a clarification draft and its evidence links atomically.

    Only draft questions are reused. Previously approved, sent, or
    answered questions are never silently modified.
    """
    if not draft.evidence_ids:
        raise ClarificationPersistenceError(
            "A clarification draft must reference evidence."
        )

    try:
        requirement = db.execute(
            select(Requirement).where(
                Requirement.id == draft.requirement_id,
                Requirement.document_id == document_id,
            )
        ).scalar_one_or_none()

        if requirement is None:
            raise ClarificationPersistenceError(
                "Requirement does not belong to the specified document."
            )

        evidence_rows = db.execute(
            select(RequirementEvidence).where(
                RequirementEvidence.id.in_(draft.evidence_ids),
                RequirementEvidence.requirement_id == requirement.id,
            )
        ).scalars().all()

        evidence_by_id = {item.id: item for item in evidence_rows}

        if len(evidence_by_id) != len(set(draft.evidence_ids)):
            raise ClarificationPersistenceError(
                "One or more evidence records do not belong to this requirement."
            )

        existing = db.execute(
            select(ClarificationQuestion).where(
                ClarificationQuestion.document_id == document_id,
                ClarificationQuestion.requirement_id == requirement.id,
                ClarificationQuestion.question == draft.question,
                ClarificationQuestion.reason == draft.reason,
                ClarificationQuestion.status == "draft",
            )
        ).scalar_one_or_none()

        if existing is not None:
            linked_ids = set(
                db.execute(
                    select(
                        ClarificationQuestionEvidence.evidence_id
                    ).where(
                        ClarificationQuestionEvidence.question_id
                        == existing.id
                    )
                ).scalars().all()
            )

            missing_ids = set(draft.evidence_ids) - linked_ids

            if missing_ids:
                db.add_all(
                    [
                        ClarificationQuestionEvidence(
                            question_id=existing.id,
                            evidence_id=evidence_id,
                        )
                        for evidence_id in missing_ids
                    ]
                )
                db.flush()

            db.commit()
            db.refresh(existing)
            return existing

        question = ClarificationQuestion(
            document_id=document_id,
            requirement_id=requirement.id,
            question=draft.question,
            reason=draft.reason,
            status="draft",
            created_by=created_by,
        )
        db.add(question)
        db.flush()

        db.add_all(
            [
                ClarificationQuestionEvidence(
                    question_id=question.id,
                    evidence_id=evidence_id,
                )
                for evidence_id in set(draft.evidence_ids)
            ]
        )

        db.commit()
        db.refresh(question)

        logger.info(
            "Clarification draft persisted: question_id=%s requirement_id=%s",
            question.id,
            requirement.id,
        )

        return question

    except Exception:
        db.rollback()
        logger.exception(
            "Failed to persist clarification draft for requirement_id=%s",
            draft.requirement_id,
        )
        raise
