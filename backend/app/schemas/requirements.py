
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


RequirementDomain = Literal[
    "compute",
    "virtualization",
    "storage",
    "network",
    "security",
    "backup_dr",
    "cloud",
    "container_platform",
    "ai_infrastructure",
    "database",
    "end_user_computing",
    "other",
]

RequirementType = Literal[
    "functional",
    "technical",
    "performance",
    "availability",
    "security",
    "compliance",
    "integration",
    "operational",
]

RequirementPriority = Literal[
    "mandatory",
    "preferred",
    "optional",
    "unspecified",
]


class RequirementEvidence(BaseModel):
    """Links a requirement to its original extracted content."""

    document_id: UUID
    block_id: UUID
    block_sequence: int = Field(ge=0)
    quoted_text: str = Field(min_length=1)


class ExtractedRequirement(BaseModel):
    """Structured representation of an RFP requirement."""

    requirement_id: str = Field(min_length=1, max_length=50)

    description: str = Field(min_length=5)

    domain: RequirementDomain

    requirement_type: RequirementType

    priority: RequirementPriority = "unspecified"

    confidence: float = Field(ge=0.0, le=1.0)

    clarification_required: bool = False

    clarification_reason: str | None = None

    evidence: list[RequirementEvidence] = Field(min_length=1)


class RequirementExtractionResult(BaseModel):
    """Validated requirements extracted from a document."""

    document_id: UUID

    requirements: list[ExtractedRequirement] = Field(
        default_factory=list
    )

    total_requirements: int = Field(ge=0)

    model_version: str | None = None
