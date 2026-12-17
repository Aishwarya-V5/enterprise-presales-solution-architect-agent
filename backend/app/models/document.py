
import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


class Document(Base):
    """Stores metadata for documents uploaded to a project."""

    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )

    uploaded_by: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
    )

    original_filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    storage_key: Mapped[str] = mapped_column(
        String(500),
        unique=True,
        nullable=False,
    )

    content_type: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    file_size_bytes: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
    )

    checksum_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    processing_status: Mapped[str] = mapped_column(
        String(30),
        default="uploaded",
        nullable=False,
    )

    processing_error: Mapped[str | None] = mapped_column(
        String(2000),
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

    requirement_processing_status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="pending",
        server_default="pending",
    )

    requirement_processing_error: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    requirement_processing_attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )

    requirement_next_retry_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    requirement_processing_claim_token: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        nullable=True,
    )

    requirement_processing_started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    requirement_processing_lease_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    __table_args__ = (
        CheckConstraint(
            "file_size_bytes > 0",
            name="ck_document_file_size",
        ),
        CheckConstraint(
            "requirement_processing_status IN "
            "('pending', 'processing', 'ready', 'failed')",
            name="ck_document_requirement_processing_status",
        ),
        CheckConstraint(
            "requirement_processing_attempts >= 0",
            name="ck_document_requirement_processing_attempts",
        ),
        CheckConstraint(
            """
            (
                requirement_processing_status = 'processing'
                AND requirement_processing_claim_token IS NOT NULL
                AND requirement_processing_started_at IS NOT NULL
                AND requirement_processing_lease_until IS NOT NULL
            )
            OR
            (
                requirement_processing_status != 'processing'
                AND requirement_processing_claim_token IS NULL
                AND requirement_processing_started_at IS NULL
                AND requirement_processing_lease_until IS NULL
            )
            """,
            name="ck_document_requirement_processing_lease",
        ),
        Index(
            "ix_documents_requirement_processing_lease",
            "requirement_processing_status",
            "requirement_processing_lease_until",
        ),
        Index(
            "ix_documents_requirement_retry",
            "requirement_processing_status",
            "requirement_next_retry_at",
            "created_at",
        ),
        CheckConstraint(
            """
            processing_status IN (
                'uploaded',
                'processing',
                'ready',
                'failed',
                'archived'
            )
            """,
            name="ck_document_processing_status",
        ),
        Index("ix_documents_project_id", "project_id"),
        Index("ix_documents_uploaded_by", "uploaded_by"),
        Index("ix_documents_processing_status", "processing_status"),
    )
