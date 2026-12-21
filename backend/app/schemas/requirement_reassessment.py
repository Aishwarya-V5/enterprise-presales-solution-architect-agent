from collections import Counter
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from app.schemas.clarifications import ClarificationAnswerSource


AssessmentStatus = Literal[
    "resolved",
    "partially_resolved",
    "unresolved",
    "conflicting",
]

NonBlankText = Annotated[str, Field(pattern=r"\S", min_length=1)]
Count = Annotated[int, Field(strict=True, ge=0)]


def _unique_ids(values: list[UUID]) -> list[UUID]:
    if len(values) != len(set(values)):
        raise ValueError("Duplicate references are not allowed.")
    return values


ReferenceIds = Annotated[list[UUID], AfterValidator(_unique_ids)]


class SupportingAnswerReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_id: UUID
    question_id: UUID
    source: ClarificationAnswerSource


class RequirementConflict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: NonBlankText
    answer_ids: ReferenceIds = Field(default_factory=list)
    evidence_ids: ReferenceIds = Field(default_factory=list)


class RequirementAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement_uuid: UUID
    requirement_id: NonBlankText = Field(max_length=50)
    original_description: NonBlankText
    assessment_status: AssessmentStatus
    updated_understanding: NonBlankText
    remaining_gaps: list[NonBlankText] = Field(default_factory=list)
    conflicts: list[RequirementConflict] = Field(default_factory=list)
    clarification_question_ids: ReferenceIds = Field(default_factory=list)
    supporting_answers: list[SupportingAnswerReference] = Field(default_factory=list)
    evidence_ids: ReferenceIds = Field(default_factory=list)
    assessment_confidence: float = Field(strict=True, ge=0.0, le=1.0)
    reasoning: NonBlankText

    @model_validator(mode="after")
    def validate_assessment(self) -> Self:
        answer_ids = [item.answer_id for item in self.supporting_answers]
        if len(answer_ids) != len(set(answer_ids)):
            raise ValueError("Duplicate supporting answer IDs are not allowed.")

        if self.assessment_status == "conflicting" and not self.conflicts:
            raise ValueError("A conflicting assessment must describe a conflict.")
        if self.assessment_status != "conflicting" and self.conflicts:
            raise ValueError("An assessment with conflicts must be conflicting.")
        if self.assessment_status in ("partially_resolved", "unresolved"):
            if not self.remaining_gaps:
                raise ValueError("Describe at least one remaining information gap.")
        if self.assessment_status == "resolved" and self.remaining_gaps:
            raise ValueError("A resolved assessment cannot have remaining gaps.")
        return self


class AssessmentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resolved: Count
    partially_resolved: Count
    unresolved: Count
    conflicting: Count


class RequirementReassessmentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: UUID
    total_requirements_assessed: Count
    summary: AssessmentSummary
    assessments: list[RequirementAssessment] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_assessments(self) -> Self:
        if self.total_requirements_assessed != len(self.assessments):
            raise ValueError("Total does not match the number of assessments.")

        uuids = {item.requirement_uuid for item in self.assessments}
        codes = {item.requirement_id for item in self.assessments}
        if len(uuids) != len(self.assessments) or len(codes) != len(self.assessments):
            raise ValueError("Each requirement may be assessed only once.")

        counts = Counter(item.assessment_status for item in self.assessments)
        for status, expected in self.summary.model_dump().items():
            if counts[status] != expected:
                raise ValueError(f"Incorrect summary count for {status}.")
        return self
