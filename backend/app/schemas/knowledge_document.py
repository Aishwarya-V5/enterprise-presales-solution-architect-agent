from datetime import date, datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints, field_validator


Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=150)]


class KnowledgeAttributes(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vendors: list[Label] = Field(default_factory=list, max_length=100)
    domains: list[Label] = Field(default_factory=list, max_length=100)
    product_families: list[Label] = Field(default_factory=list, max_length=100)
    product_models: list[Label] = Field(default_factory=list, max_length=100)


class VersionMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source_url: HttpUrl | None = None
    source_revision: str | None = Field(default=None, min_length=1, max_length=100)
    published_on: date | None = None
    attributes: KnowledgeAttributes = Field(default_factory=KnowledgeAttributes)

    @field_validator("source_url")
    @classmethod
    def reject_credentials(cls, url: HttpUrl | None) -> HttpUrl | None:
        if url and (url.username or url.password):
            raise ValueError("Source URLs must not contain credentials.")
        return url


class KnowledgeDocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    workspace_id: UUID
    title: str
    document_type: str
    created_at: datetime


class KnowledgeVersionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    knowledge_document_id: UUID
    version: int
    original_filename: str
    content_type: str
    file_size_bytes: int
    checksum_sha256: str
    source_url: str | None
    source_revision: str | None
    published_on: date | None
    attributes: dict
    created_at: datetime


class KnowledgeIngestionResponse(BaseModel):
    knowledge_document_id: UUID
    version_id: UUID
    version: int
    status: Literal["pending", "ingested"]
    block_count: int
    chunk_count: int


class KnowledgeEmbeddingProgress(BaseModel):
    knowledge_document_id: UUID
    version_id: UUID
    model_name: str
    dimensions: int
    total_chunks: int
    embedded_chunks: int = Field(description="All saved vectors including excluded passages")
    excluded_chunks: int = Field(description="Contents listings skipped by search and embedding")
    searchable_chunks: int = Field(description="Eligible passages with a saved vector")
    remaining_chunks: int = Field(description="Eligible passages still awaiting embedding")
    processed_this_request: int = 0
    status: Literal["requires_ingestion", "no_eligible_chunks", "pending", "partial", "complete"]


class BulkEmbeddingStatus(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    version_id: UUID
    model_name: str
    status: Literal["queued", "retrying", "paused", "failed", "completed"]
    batch_size: int
    chunk_limit: int
    processed: int
    failures: int
    next_attempt_at: datetime | None
    error_code: str | None
