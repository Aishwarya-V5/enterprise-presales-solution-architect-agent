"""Source provenance for curated OEM product information."""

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


class OEMProductSource(Base):
    """Tracks documentation supporting an OEM product."""

    __tablename__ = "oem_product_sources"

    __table_args__ = (
        UniqueConstraint(
            "product_id",
            "source_url",
            name="uq_oem_product_sources_product_url",
        ),
        CheckConstraint(
            "length(trim(source_url)) > 0",
            name="ck_oem_product_sources_url_not_empty",
        ),
        CheckConstraint(
            "length(trim(source_type)) > 0",
            name="ck_oem_product_sources_type_not_empty",
        ),
        CheckConstraint(
            "length(trim(title)) > 0",
            name="ck_oem_product_sources_title_not_empty",
        ),
        Index(
            "ix_oem_product_sources_product_id",
            "product_id",
        ),
        Index(
            "ix_oem_product_sources_source_type",
            "source_type",
        ),
    )

    id: Mapped[object] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )

    product_id: Mapped[object] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("oem_products.id", ondelete="CASCADE"),
        nullable=False,
    )

    source_url: Mapped[str] = mapped_column(
        String(2048),
        nullable=False,
    )

    source_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    title: Mapped[str] = mapped_column(
        String(300),
        nullable=False,
    )

    publisher: Mapped[str | None] = mapped_column(
        String(200),
        nullable=True,
    )

    published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    retrieved_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    content_hash: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

    metadata_json: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
