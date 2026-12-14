
import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


class DocumentDeletionJob(Base):
    """Tracks document deletion operations and supports worker recovery."""

    __tablename__ = "document_deletion_jobs"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
        unique=True,
    )

    storage_key: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
    )

    quarantine_key: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    status: Mapped[str] = mapped_column(
        String(30),
        default="pending",
        server_default="pending",
        nullable=False,
    )

    attempts: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default="0",
        nullable=False,
    )

    last_error: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    claimed_by: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    claimed_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Earliest time at which a failed job can be retried.
    next_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Jobs requiring manual intervention must not be automatically retried.
    manual_review_required: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default="false",
        nullable=False,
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

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    __table_args__ = (
        CheckConstraint(
            """
            status IN (
                'pending',
                'processing',
                'quarantined',
                'completed',
                'failed'
            )
            """,
            name="ck_document_deletion_job_status",
        ),
        CheckConstraint(
            "attempts >= 0",
            name="ck_document_deletion_job_attempts",
        ),
        Index(
            "ix_document_deletion_jobs_status_created",
            "status",
            "created_at",
        ),
        Index(
            "ix_document_deletion_jobs_claimed_until",
            "claimed_until",
        ),
        Index(
            "ix_document_deletion_jobs_next_attempt",
            "status",
            "next_attempt_at",
            "created_at",
        ),
    )
