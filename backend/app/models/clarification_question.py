
import uuid
from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.models.clarification_answer import ClarificationAnswer
    from app.models.clarification_question_evidence import (
        ClarificationQuestionEvidence,
    )
from app.database.base import Base


class ClarificationQuestion(Base):
    __tablename__ = "clarification_questions"

    __table_args__ = (
        CheckConstraint(
            "status IN ('draft', 'approved', 'sent', "
            "'answered', 'resolved', 'rejected')",
            name="ck_clarification_question_status",
        ),
        CheckConstraint(
            "source IN ('agent', 'architect')",
            name="ck_clarification_question_source",
        ),
        ForeignKeyConstraint(
            ["document_id", "requirement_id"],
            ["requirements.document_id", "requirements.id"],
            ondelete="CASCADE",
            name="fk_clarification_question_document_requirement",
        ),
        Index(
            "ix_clarification_questions_document_id",
            "document_id",
        ),
        Index(
            "ix_clarification_questions_requirement_id",
            "requirement_id",
        ),
        Index(
            "ix_clarification_questions_status",
            "status",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )

    requirement_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        nullable=False,
    )
    question: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    reason: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="draft",
        server_default="draft",
    )

    source: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="agent",
        server_default="agent",
    )

    created_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    approved_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    approved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    evidence: Mapped[list["ClarificationQuestionEvidence"]] = (
        relationship(
            back_populates="question",
            cascade="all, delete-orphan",
            passive_deletes=True,
        )
    )

    answers: Mapped[list["ClarificationAnswer"]] = relationship(
        back_populates="question",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ClarificationAnswer.recorded_at",
    )
