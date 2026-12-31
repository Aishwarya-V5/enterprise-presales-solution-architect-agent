"""Strict schemas for OEM product discovery and review."""

from datetime import datetime
from enum import Enum
from typing import Any, Literal
from uuid import UUID

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class StrictSchema(BaseModel):
    """Base schema that rejects unexpected fields."""

    model_config = ConfigDict(extra="forbid")


class OEMDiscoveryStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class OEMCandidateStatus(str, Enum):
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    REJECTED = "rejected"


class OEMSourceType(str, Enum):
    OFFICIAL_PRODUCT_PAGE = "official_product_page"
    DATASHEET = "datasheet"
    COMPATIBILITY_GUIDE = "compatibility_guide"
    TECHNICAL_DOCUMENTATION = "technical_documentation"
    KNOWLEDGE_BASE = "knowledge_base"
    RELEASE_NOTES = "release_notes"
    OTHER = "other"


class OEMDiscoveryRequest(StrictSchema):
    """Request to discover products for a requirement baseline."""

    baseline_id: UUID

    additional_search_terms: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    preferred_categories: list[str] = Field(
        default_factory=list,
        max_length=10,
    )

    @field_validator(
        "additional_search_terms",
        "preferred_categories",
    )
    @classmethod
    def validate_non_empty_items(
        cls,
        values: list[str],
    ) -> list[str]:
        normalized = [value.strip() for value in values]

        if any(not value for value in normalized):
            raise ValueError("Items cannot be empty.")

        return normalized


class OEMSourceReference(StrictSchema):
    """Reference to documentation supporting a product claim."""

    source_url: AnyHttpUrl
    source_type: OEMSourceType
    title: str = Field(min_length=1, max_length=300)
    publisher: str | None = Field(default=None, max_length=200)
    published_at: datetime | None = None
    retrieved_at: datetime | None = None
    content_hash: str | None = Field(
        default=None,
        pattern=r"^[a-fA-F0-9]{64}$",
    )


class OEMProductCandidateCreate(StrictSchema):
    """Unverified product candidate produced by discovery."""

    oem_name: str = Field(min_length=1, max_length=200)
    product_name: str = Field(min_length=1, max_length=300)
    category: str | None = Field(default=None, max_length=100)
    description: str | None = None

    discovered_capabilities: dict[str, Any] = Field(
        default_factory=dict,
    )

    discovered_specifications: dict[str, Any] = Field(
        default_factory=dict,
    )

    source_references: list[OEMSourceReference] = Field(
        default_factory=list,
        max_length=50,
    )

    confidence_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    @field_validator("oem_name", "product_name")
    @classmethod
    def validate_required_names(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Value cannot be empty.")

        return value


class OEMCandidateReviewRequest(StrictSchema):
    """Administrator decision for a discovered candidate."""

    status: OEMCandidateStatus
    review_notes: str | None = Field(
        default=None,
        max_length=5000,
    )


class OEMProductCandidateResponse(StrictSchema):
    """Candidate returned to API consumers."""

    id: UUID
    discovery_run_id: UUID
    oem_name: str
    product_name: str
    category: str | None
    description: str | None
    discovered_capabilities: dict[str, Any]
    discovered_specifications: dict[str, Any]
    source_references: list[dict[str, Any]]
    confidence_score: float | None
    status: OEMCandidateStatus
    review_notes: str | None
    reviewed_by: UUID | None
    reviewed_at: datetime | None
    created_at: datetime

    model_config = ConfigDict(
        extra="forbid",
        from_attributes=True,
    )


class OEMDiscoveryRunResponse(StrictSchema):
    """Discovery execution status returned to API consumers."""

    id: UUID
    document_id: UUID
    baseline_id: UUID
    created_by: UUID
    status: OEMDiscoveryStatus
    search_strategy: dict[str, Any]
    result_summary: dict[str, Any]
    error_code: str | None
    started_at: datetime | None
    completed_at: datetime | None
    created_at: datetime

    model_config = ConfigDict(
        extra="forbid",
        from_attributes=True,
    )


class OEMRequirementMapping(StrictSchema):
    """Maps a discovered product to a customer requirement."""

    requirement_id: str = Field(min_length=1, max_length=100)
    requirement_text: str = Field(min_length=1, max_length=2000)

    mapping_status: Literal[
        "supported",
        "partially_supported",
        "unsupported",
        "unknown",
    ]

    evidence_quotes: list[str] = Field(
        default_factory=list,
        max_length=20,
    )

    source_urls: list[AnyHttpUrl] = Field(
        default_factory=list,
        max_length=20,
    )

    explanation: str = Field(
        default="",
        max_length=3000,
    )


class OEMDiscoveredCandidate(StrictSchema):
    """Structured product candidate generated by Gemini."""

    oem_name: str = Field(min_length=1, max_length=200)
    product_name: str = Field(min_length=1, max_length=300)
    category: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=5000)

    capabilities: dict[str, Any] = Field(default_factory=dict)
    specifications: dict[str, Any] = Field(default_factory=dict)

    requirement_mappings: list[OEMRequirementMapping] = Field(
        default_factory=list,
        max_length=100,
    )

    evidence_status: Literal[
        "verified",
        "partially_verified",
        "unverified",
        "contradicted",
    ]

    limitations: list[str] = Field(
        default_factory=list,
        max_length=50,
    )

    missing_information: list[str] = Field(
        default_factory=list,
        max_length=50,
    )

    source_urls: list[AnyHttpUrl] = Field(
        default_factory=list,
        max_length=50,
    )

    confidence_score: float = Field(ge=0.0, le=1.0)


class OEMDiscoveryOutput(StrictSchema):
    """Complete structured OEM discovery result."""

    candidates: list[OEMDiscoveredCandidate] = Field(
        default_factory=list,
        max_length=30,
    )

    research_gaps: list[str] = Field(
        default_factory=list,
        max_length=100,
    )

    summary: str = Field(default="", max_length=10000)
