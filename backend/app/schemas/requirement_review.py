
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


ReviewSeverity = Literal["critical", "high", "medium", "low"]

ReviewCategory = Literal[
    "ambiguity",
    "missing_measurable_value",
    "domain_mismatch",
    "low_confidence",
    "clarification_required",
    "evidence_quality",
]


class RequirementReviewFinding(BaseModel):
    requirement_id: str
    category: ReviewCategory
    severity: ReviewSeverity
    message: str
    recommendation: str
    suggested_domain: str | None = None
    suggested_category: str | None = None

class RequirementReviewResult(BaseModel):
    document_id: UUID
    total_requirements_reviewed: int = Field(ge=0)
    total_findings: int = Field(ge=0)
    findings: list[RequirementReviewFinding] = Field(default_factory=list)
    review_version: str = "1.0.0"
