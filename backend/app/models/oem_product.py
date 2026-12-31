
"""Curated OEM product catalogue for presales recommendations."""

from datetime import datetime
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Index,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


class OEMProduct(Base):
    """Verified OEM product and its technical capabilities."""

    __tablename__ = "oem_products"

    __table_args__ = (
        UniqueConstraint(
            "oem_name",
            "product_name",
            name="uq_oem_products_oem_product",
        ),
        CheckConstraint(
            "length(trim(oem_name)) > 0",
            name="ck_oem_products_oem_name_not_empty",
        ),
        CheckConstraint(
            "length(trim(product_name)) > 0",
            name="ck_oem_products_product_name_not_empty",
        ),
        CheckConstraint(
            "length(trim(category)) > 0",
            name="ck_oem_products_category_not_empty",
        ),
        Index("ix_oem_products_category", "category"),
        Index("ix_oem_products_oem_name", "oem_name"),
        Index("ix_oem_products_active", "is_active"),
    )

    id: Mapped[object] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )

    oem_name: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    product_name: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    category: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    description: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    capabilities: Mapped[list] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
    )

    use_cases: Mapped[list] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
    )

    specifications: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )

    limitations: Mapped[list] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
    )

    compatibility: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )

    source_references: Mapped[list] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
    )

    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default="true",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
