import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    BigInteger, CheckConstraint, Date, DateTime, ForeignKey, Index, Integer,
    String, Text, UniqueConstraint, Uuid, func, text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


class KnowledgeDocument(Base):
    """Workspace-owned reference material, independent of customer projects."""

    __tablename__ = "knowledge_documents"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE")
    )
    title: Mapped[str] = mapped_column(String(500))
    document_type: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        Index("ix_knowledge_documents_workspace_id", "workspace_id"),
        CheckConstraint("btrim(title) <> ''", name="ck_knowledge_documents_title"),
        CheckConstraint(
            "btrim(document_type) <> ''", name="ck_knowledge_documents_type"
        ),
    )


class KnowledgeDocumentVersion(Base):
    """Append a new version when source files or citation metadata change."""

    __tablename__ = "knowledge_document_versions"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    knowledge_document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("knowledge_documents.id", ondelete="CASCADE")
    )
    version: Mapped[int] = mapped_column(Integer)
    uploaded_by: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT")
    )
    original_filename: Mapped[str] = mapped_column(String(255))
    storage_key: Mapped[str] = mapped_column(String(500), unique=True)
    content_type: Mapped[str] = mapped_column(String(150))
    file_size_bytes: Mapped[int] = mapped_column(BigInteger)
    checksum_sha256: Mapped[str] = mapped_column(String(64))
    source_url: Mapped[str | None] = mapped_column(Text)
    source_revision: Mapped[str | None] = mapped_column(String(100))
    published_on: Mapped[date | None] = mapped_column(Date)
    # A guide can cover multiple vendors, product families and solution domains.
    attributes: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        UniqueConstraint(
            "knowledge_document_id", "version", name="uq_knowledge_document_version"
        ),
        CheckConstraint("version > 0", name="ck_knowledge_version_number"),
        CheckConstraint("file_size_bytes > 0", name="ck_knowledge_version_size"),
        CheckConstraint(
            "checksum_sha256 ~ '^[0-9a-f]{64}$'", name="ck_knowledge_version_checksum"
        ),
        CheckConstraint(
            "jsonb_typeof(attributes) = 'object'", name="ck_knowledge_version_attributes"
        ),
        CheckConstraint(
            "btrim(original_filename) <> '' AND btrim(storage_key) <> '' "
            "AND btrim(content_type) <> ''", name="ck_knowledge_version_file"
        ),
    )
