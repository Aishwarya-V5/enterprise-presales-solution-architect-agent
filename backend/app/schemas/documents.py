
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):
    """Public representation of an uploaded document."""

    id: UUID
    project_id: UUID
    uploaded_by: UUID
    original_filename: str
    content_type: str
    file_size_bytes: int
    checksum_sha256: str
    processing_status: str
    processing_error: str | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
