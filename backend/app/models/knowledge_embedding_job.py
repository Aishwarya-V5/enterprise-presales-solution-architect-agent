from datetime import datetime
from uuid import UUID

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, String
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


class KnowledgeEmbeddingJob(Base):
    """One resumable bulk request per version. Completed vectors live separately."""

    __tablename__ = "knowledge_embedding_jobs"

    version_id: Mapped[UUID] = mapped_column(
        ForeignKey("knowledge_document_versions.id", ondelete="CASCADE"), primary_key=True
    )
    requested_by: Mapped[UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    model_name: Mapped[str] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(String(20))
    batch_size: Mapped[int]
    chunk_limit: Mapped[int]
    processed: Mapped[int]
    failures: Mapped[int]
    next_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_code: Mapped[str | None] = mapped_column(String(40))

    __table_args__ = (
        Index("ix_embedding_jobs_due", "next_attempt_at"),
        CheckConstraint(
            "status IN ('queued','retrying','paused','completed','failed')",
            name="ck_embedding_jobs_status",
        ),
        CheckConstraint(
            "batch_size BETWEEN 1 AND 32 AND chunk_limit > 0 AND failures >= 0 "
            "AND processed BETWEEN 0 AND chunk_limit",
            name="ck_embedding_jobs_limits",
        ),
    )
