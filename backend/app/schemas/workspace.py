
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class WorkspaceCreate(BaseModel):
    """Request schema for creating a personal workspace."""

    name: str = Field(
        min_length=2,
        max_length=200,
    )


class WorkspaceResponse(BaseModel):
    """Response schema for workspace information."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    workspace_type: str
    owner_user_id: UUID | None
    organization_id: UUID | None
    created_at: datetime
    updated_at: datetime
