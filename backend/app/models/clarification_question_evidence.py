
import uuid
from datetime import datetime

from sqlalchemy import (
    DateTime,
    ForeignKey,
    Index,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.models.clarification_question import ClarificationQuestion

if TYPE_CHECKING:
    from app.models.requirement import RequirementEvidence

class ClarificationQuestionEvidence(Base):
    __tablename__ = "clarification_question_evidence"

    __table_args__ = (
        UniqueConstraint(
            "question_id",
            "evidence_id",
            name="uq_clarification_question_evidence",
        ),
        Index(
            "ix_clarification_question_evidence_question_id",
            "question_id",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    question_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "clarification_questions.id",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    evidence_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "requirement_evidence.id",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    question: Mapped["ClarificationQuestion"] = relationship(
        back_populates="evidence",
    )

    evidence: Mapped["RequirementEvidence"] = relationship()