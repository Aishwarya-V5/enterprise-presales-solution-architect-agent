"""Validated schemas for vendor-neutral solution design generation."""

from typing import Literal
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, model_validator
from datetime import datetime

class StrictSchema(BaseModel):
    """Base schema that rejects unexpected fields."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


# ---------------------------------------------------------------------
# API request
# ---------------------------------------------------------------------


class SolutionDesignRequest(StrictSchema):
    """Parameters for generating a design from an existing baseline."""

    baseline_id: UUID = Field(
        description="ID of the immutable requirement baseline.",
    )
    design_objectives: list[str] = Field(
        default_factory=list,
        max_length=20,
    )
    additional_constraints: list[str] = Field(
        default_factory=list,
        max_length=50,
    )


# ---------------------------------------------------------------------
# Evidence and traceability
# ---------------------------------------------------------------------


class DesignEvidenceReference(StrictSchema):
    """Reference to source evidence supporting a design statement."""

    document_id: str
    baseline_requirement_id: str
    evidence_id: str
    quoted_text: str | None = None


class RequirementTraceability(StrictSchema):
    """Maps a customer requirement to the proposed design."""

    requirement_id: str
    requirement_description: str
    design_response: str
    status: Literal[
        "addressed",
        "partially_addressed",
        "not_addressed",
        "requires_clarification",
    ]
    evidence: list[DesignEvidenceReference] = Field(
        default_factory=list,
    )
    rationale: str | None = None


# ---------------------------------------------------------------------
# Technology recommendations
# ---------------------------------------------------------------------


class TechnologyRecommendation(StrictSchema):
    """Vendor-neutral recommendation for a technology category."""

    category: str
    recommendation: str
    rationale: str
    alternatives: list[str] = Field(default_factory=list)
    advantages: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    evidence: list[DesignEvidenceReference] = Field(
        default_factory=list,
    )


# ---------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------


class ArchitectureComponent(StrictSchema):
    """A logical component in the proposed architecture."""

    name: str
    category: str
    description: str
    responsibilities: list[str] = Field(default_factory=list)
    technology_recommendation: str | None = None
    dependencies: list[str] = Field(default_factory=list)


class ArchitectureFlow(StrictSchema):
    """A logical data or integration flow between components."""

    source_component: str
    target_component: str
    description: str
    protocol: str | None = None
    direction: Literal[
        "unidirectional",
        "bidirectional",
    ] = "unidirectional"


class ArchitectureDesign(StrictSchema):
    """Logical architecture description."""

    overview: str
    components: list[ArchitectureComponent] = Field(
        default_factory=list,
    )
    flows: list[ArchitectureFlow] = Field(default_factory=list)


# ---------------------------------------------------------------------
# Sizing and capacity
# ---------------------------------------------------------------------


class SizingAssumption(StrictSchema):
    """An assumption used in a sizing calculation."""

    parameter: str
    value: str
    unit: str | None = None
    rationale: str | None = None
    source: Literal[
        "customer_requirement",
        "customer_clarification",
        "industry_assumption",
        "architect_assumption",
    ]


class SizingItem(StrictSchema):
    """A capacity or infrastructure sizing result."""

    component: str
    metric: str
    value: float | None = None
    unit: str
    status: Literal[
        "calculated",
        "estimated",
        "pending_information",
    ]
    assumptions: list[SizingAssumption] = Field(
        default_factory=list,
    )
    calculation_method: str | None = None
    explanation: str | None = None

    @model_validator(mode="after")
    def validate_sizing_value(self):
        if self.status == "pending_information" and self.value is not None:
            raise ValueError(
                "Pending sizing items must not contain a calculated value."
            )

        if self.status != "pending_information" and self.value is None:
            raise ValueError(
                "Calculated or estimated sizing items require a value."
            )

        return self


# ---------------------------------------------------------------------
# Technical requirements
# ---------------------------------------------------------------------


class TechnicalConstraint(StrictSchema):
    """A technical constraint or infrastructure consideration."""

    category: Literal[
        "network",
        "security",
        "availability",
        "disaster_recovery",
        "storage",
        "compute",
        "integration",
        "licensing",
        "other",
    ]
    description: str
    rationale: str | None = None
    mandatory: bool = False
    evidence: list[DesignEvidenceReference] = Field(
        default_factory=list,
    )


# ---------------------------------------------------------------------
# Risks and open questions
# ---------------------------------------------------------------------


class DesignRisk(StrictSchema):
    """An identified technical or implementation risk."""

    description: str
    impact: Literal[
        "low",
        "medium",
        "high",
        "critical",
    ]
    mitigation: str | None = None


class OpenDesignQuestion(StrictSchema):
    """Information required before finalizing the solution."""

    question: str
    reason: str
    related_requirement_ids: list[str] = Field(
        default_factory=list,
    )
    priority: Literal[
        "low",
        "medium",
        "high",
    ] = "medium"


# ---------------------------------------------------------------------
# Final solution design
# ---------------------------------------------------------------------


class SolutionDesignOutput(StrictSchema):
    """Structured output produced by the solution design workflow."""

    status: Literal[
        "draft",
        "requires_clarification",
        "ready_for_review",
    ]

    baseline_id: str
    baseline_version: int = Field(gt=0)

    executive_summary: str
    design_scope: list[str] = Field(default_factory=list)

    requirement_traceability: list[RequirementTraceability] = Field(
        default_factory=list,
    )

    technology_recommendations: list[TechnologyRecommendation] = Field(
        default_factory=list,
    )

    architecture: ArchitectureDesign

    sizing: list[SizingItem] = Field(default_factory=list)

    technical_constraints: list[TechnicalConstraint] = Field(
        default_factory=list,
    )

    assumptions: list[str] = Field(default_factory=list)
    risks: list[DesignRisk] = Field(default_factory=list)

    open_questions: list[OpenDesignQuestion] = Field(
        default_factory=list,
    )

    evidence: list[DesignEvidenceReference] = Field(
        default_factory=list,
    )

    validation_findings: list[str] = Field(
        default_factory=list,
    )

class SolutionDesignResponse(StrictSchema):
    """Persisted solution design returned by the API."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        from_attributes=True,
    )

    id: UUID
    baseline_id: UUID
    version: int
    status: Literal[
        "draft",
        "requires_clarification",
        "ready_for_review",
    ]
    design: SolutionDesignOutput
    created_at: datetime