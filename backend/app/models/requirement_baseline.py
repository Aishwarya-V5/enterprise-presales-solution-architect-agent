import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, validates

from app.database.base import Base
from app.schemas.requirement_baseline import RequirementBaselineSnapshot


class RequirementBaseline(Base):
    """A self-contained historical snapshot. Append a new version for changes."""

    __tablename__ = "requirement_baselines"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    schema_version: Mapped[str] = mapped_column(String(20), nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    context_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    snapshot: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        # The unique B-tree also supports ORDER BY version DESC for one document.
        UniqueConstraint(
            "document_id", "version", name="uq_requirement_baselines_document_version"
        ),
        CheckConstraint("version > 0", name="ck_requirement_baselines_version"),
        CheckConstraint(
            "context_hash ~ '^[0-9a-f]{64}$'",
            name="ck_requirement_baselines_context_hash",
        ),
        CheckConstraint(
            "snapshot @> jsonb_build_object('document_id', document_id::text, "
            "'schema_version', schema_version, 'model_name', model_name, "
            "'context_hash', context_hash)",
            name="ck_requirement_baselines_snapshot_metadata",
        ),
    )

    @validates("snapshot")
    def validate_snapshot(self, key: str, value: dict[str, Any]) -> dict[str, Any]:
        """Validate the complete Phase 1 payload and normalize UUIDs and timestamps."""
        return RequirementBaselineSnapshot.model_validate(value).model_dump(mode="json")
