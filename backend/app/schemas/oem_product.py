"""Validated schemas for the global OEM product catalogue."""

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictSchema(BaseModel):
    """Base schema that rejects unexpected fields."""

    model_config = ConfigDict(extra="forbid")


class OEMProductCreate(StrictSchema):
    """Fields required to create a curated OEM product."""

    oem_name: str = Field(min_length=1, max_length=150)
    product_name: str = Field(min_length=1, max_length=200)
    category: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1)

    capabilities: list[str] = Field(default_factory=list)
    use_cases: list[str] = Field(default_factory=list)
    specifications: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    compatibility: dict[str, Any] = Field(default_factory=dict)
    source_references: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator(
        "oem_name",
        "product_name",
        "category",
        "description",
    )
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("This field cannot be blank.")
        return value.strip()


class OEMProductUpdate(StrictSchema):
    """Fields allowed when updating an existing OEM product."""

    oem_name: str | None = Field(default=None, min_length=1, max_length=150)
    product_name: str | None = Field(default=None, min_length=1, max_length=200)
    category: str | None = Field(default=None, min_length=1, max_length=100)
    description: str | None = Field(default=None, min_length=1)

    capabilities: list[str] | None = None
    use_cases: list[str] | None = None
    specifications: dict[str, Any] | None = None
    limitations: list[str] | None = None
    compatibility: dict[str, Any] | None = None
    source_references: list[dict[str, Any]] | None = None

    @field_validator(
        "oem_name",
        "product_name",
        "category",
        "description",
    )
    @classmethod
    def reject_blank_text(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("This field cannot be blank.")
        return value.strip() if value is not None else None


class OEMProductResponse(StrictSchema):
    """Public representation of a curated OEM product."""

    id: UUID
    oem_name: str
    product_name: str
    category: str
    description: str

    capabilities: list[str]
    use_cases: list[str]
    specifications: dict[str, Any]
    limitations: list[str]
    compatibility: dict[str, Any]
    source_references: list[dict[str, Any]]

    is_active: bool
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True, extra="forbid")