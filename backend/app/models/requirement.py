import uuid
from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.models.document_extracted_block import DocumentExtractedBlock


class Requirement(Base):
    __tablename__ = "requirements"

    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "requirement_id",
            name="uq_requirement_document_requirement_id",
        ),
        UniqueConstraint(
            "document_id",
            "id",
            name="uq_requirement_document_id_id",
        ),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1",
            name="ck_requirement_confidence_range",
        ),
        Index("ix_requirements_document_id", "document_id"),
        Index("ix_requirements_domain", "domain"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )

    requirement_id: Mapped[str] = mapped_column(String(50), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    domain: Mapped[str] = mapped_column(String(50), nullable=False)
    requirement_type: Mapped[str] = mapped_column(String(50), nullable=False)
    priority: Mapped[str] = mapped_column(
        String(20), nullable=False, default="unspecified"
    )
    confidence: Mapped[float] = mapped_column(nullable=False)
    clarification_required: Mapped[bool] = mapped_column(
        nullable=False, default=False
    )
    clarification_reason: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    evidence: Mapped[list["RequirementEvidence"]] = relationship(
        back_populates="requirement",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class RequirementEvidence(Base):
    __tablename__ = "requirement_evidence"

    __table_args__ = (
        Index("ix_requirement_evidence_requirement_id", "requirement_id"),
        Index("ix_requirement_evidence_block_id", "block_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    requirement_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("requirements.id", ondelete="CASCADE"),
        nullable=False,
    )
    block_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("document_extracted_blocks.id", ondelete="CASCADE"),
        nullable=False,
    )
    block_sequence: Mapped[int] = mapped_column(nullable=False)
    quoted_text: Mapped[str] = mapped_column(Text, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    requirement: Mapped["Requirement"] = relationship(
        back_populates="evidence"
    )

    block: Mapped["DocumentExtractedBlock"] = relationship()