"""Model for products discovered but not yet approved."""

from datetime import datetime
from uuid import uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


class OEMProductCandidate(Base):
    """Stores an unverified product discovered during an OEM search."""

    __tablename__ = "oem_product_candidates"

    __table_args__ = (
        UniqueConstraint(
            "discovery_run_id",
            "oem_name",
            "product_name",
            name="uq_oem_product_candidates_run_product",
        ),
        CheckConstraint(
            "status IN ('pending_review', 'approved', 'rejected')",
            name="ck_oem_product_candidates_status",
        ),
        CheckConstraint(
            "length(trim(oem_name)) > 0",
            name="ck_oem_product_candidates_oem_name",
        ),
        CheckConstraint(
            "length(trim(product_name)) > 0",
            name="ck_oem_product_candidates_product_name",
        ),
        Index(
            "ix_oem_product_candidates_discovery_run",
            "discovery_run_id",
        ),
        Index(
            "ix_oem_product_candidates_status",
            "status",
        ),
    )

    id: Mapped[object] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )

    discovery_run_id: Mapped[object] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("oem_discovery_runs.id", ondelete="CASCADE"),
        nullable=False,
    )

    oem_name: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    product_name: Mapped[str] = mapped_column(
        String(300),
        nullable=False,
    )

    category: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    description: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    discovered_capabilities: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )

    discovered_specifications: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )

    source_references: Mapped[list] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
        server_default=text("'[]'::jsonb"),
    )

    confidence_score: Mapped[float | None] = mapped_column(
        nullable=True,
    )

    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="pending_review",
    )

    review_notes: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    reviewed_by: Mapped[object | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    reviewed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
