from collections import Counter
from typing import Annotated, Self
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationInfo,
    model_validator,
)

from app.ingestion.schemas import SourceLocation
from app.schemas.clarifications import ClarificationEvidenceResponse, ClarificationSource
from app.schemas.requirement_reassessment import (
    AssessmentSummary,
    Count,
    NonBlankText,
    ReferenceIds,
    RequirementAssessment,
    SupportingAnswerReference,
)
from app.schemas.requirements import RequirementDomain, RequirementPriority, RequirementType


SchemaVersion = Annotated[NonBlankText, Field(max_length=20)]
ModelName = Annotated[NonBlankText, Field(max_length=100)]
ContextHash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class BaselineEvidence(ClarificationEvidenceResponse):
    model_config = ConfigDict(extra="forbid", frozen=True)

    block_sequence: Count
    quoted_text: NonBlankText
    source_location: SourceLocation | None = None


class BaselineAnswer(SupportingAnswerReference):
    model_config = ConfigDict(frozen=True)

    answer: NonBlankText = Field(max_length=10000)
    recorded_at: AwareDatetime


class BaselineQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question_id: UUID
    question: NonBlankText
    source: ClarificationSource
    answers: list[BaselineAnswer]
    evidence_ids: ReferenceIds

    @model_validator(mode="after")
    def validate_history(self) -> Self:
        if any(a.question_id != self.question_id for a in self.answers):
            raise ValueError("Answer belongs to another question.")
        if len({a.answer_id for a in self.answers}) != len(self.answers):
            raise ValueError("Duplicate answer in question history.")
        return self


class BaselineRequirement(RequirementAssessment):
    model_config = ConfigDict(frozen=True)

    domain: RequirementDomain
    requirement_type: RequirementType
    priority: RequirementPriority
    extraction_confidence: float = Field(strict=True, ge=0, le=1)
    evidence: list[BaselineEvidence] = Field(min_length=1)
    questions: list[BaselineQuestion]
    design_eligible: StrictBool

    @model_validator(mode="after")
    def validate_baseline(self) -> Self:
        evidence = {e.evidence_id for e in self.evidence}
        if len(evidence) != len(self.evidence) or not set(self.evidence_ids) <= evidence:
            raise ValueError("Duplicate or unknown requirement evidence.")
        questions = {q.question_id for q in self.questions}
        if len(questions) != len(self.questions) or questions != set(self.clarification_question_ids):
            raise ValueError("Question references must match the complete question list.")

        answers = {}
        for question in self.questions:
            if not set(question.evidence_ids) <= evidence:
                raise ValueError("Question cites unrelated evidence.")
            for answer in question.answers:
                if answer.answer_id in answers:
                    raise ValueError("Answer belongs to multiple questions.")
                answers[answer.answer_id] = (question.question_id, answer.source)

        for ref in self.supporting_answers:
            if answers.get(ref.answer_id) != (ref.question_id, ref.source):
                raise ValueError("Supporting answer does not match its recorded history.")
        if self.assessment_status == "partially_resolved" and not self.supporting_answers:
            raise ValueError("Partial resolution requires a supporting answer.")

        cited = {a.answer_id for a in self.supporting_answers}
        for conflict in self.conflicts:
            if (
                not (conflict.answer_ids or conflict.evidence_ids)
                or not set(conflict.answer_ids) <= cited
                or not set(conflict.evidence_ids) <= set(self.evidence_ids)
            ):
                raise ValueError("Conflict must cite supporting answers or evidence.")

        eligible = (
            self.assessment_status == "resolved"
            and not self.remaining_gaps
            and not self.conflicts
            and bool(self.evidence_ids)
        )
        if self.design_eligible != eligible:
            raise ValueError("Design eligibility does not match the assessment.")
        return self


class BaselineSummary(AssessmentSummary):
    model_config = ConfigDict(frozen=True)

    total_requirements: int = Field(strict=True, gt=0)
    design_eligible: Count
    requires_attention: Count
    design_eligibility_percentage: float = Field(strict=True, ge=0, le=100)

    @model_validator(mode="after")
    def validate_totals(self) -> Self:
        total = self.resolved + self.partially_resolved + self.unresolved + self.conflicting
        if total != self.total_requirements:
            raise ValueError("Assessment counts do not match the total.")
        if self.design_eligible > self.resolved or self.requires_attention != total - self.design_eligible:
            raise ValueError("Inconsistent design eligibility counts.")
        if self.design_eligibility_percentage != round(100 * self.design_eligible / total, 2):
            raise ValueError("Expected design eligibility percentage rounded to two decimals.")
        return self


class RequirementBaselineSnapshot(BaseModel):
    """At creation pass context={"original_descriptions": {UUID: text}} to model_validate.

    Historical snapshots can be read independently of the current extraction.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: SchemaVersion
    document_id: UUID
    context_hash: ContextHash
    model_name: ModelName
    summary: BaselineSummary
    requirements: list[BaselineRequirement] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_snapshot(self, info: ValidationInfo) -> Self:
        descriptions = {r.requirement_uuid: r.original_description for r in self.requirements}
        codes = {r.requirement_id for r in self.requirements}
        total = len(self.requirements)
        if len(descriptions) != total or len(codes) != total:
            raise ValueError("Duplicate requirement identifier.")
        if info.context is not None and "original_descriptions" in info.context:
            if descriptions != info.context["original_descriptions"]:
                raise ValueError("Snapshot differs from the original requirements.")

        evidence_ids, question_ids, answer_ids = set(), set(), set()
        for item in self.requirements:
            for evidence in item.evidence:
                if evidence.evidence_id in evidence_ids:
                    raise ValueError("Evidence belongs to multiple requirements.")
                evidence_ids.add(evidence.evidence_id)
            for question in item.questions:
                if question.question_id in question_ids:
                    raise ValueError("Question belongs to multiple requirements.")
                question_ids.add(question.question_id)
                for answer in question.answers:
                    if answer.answer_id in answer_ids:
                        raise ValueError("Answer belongs to multiple requirements.")
                    answer_ids.add(answer.answer_id)

        counts = Counter(r.assessment_status for r in self.requirements)
        for status in AssessmentSummary.model_fields:
            if counts[status] != getattr(self.summary, status):
                raise ValueError(f"Incorrect summary count for {status}.")
        if self.summary.design_eligible != sum(r.design_eligible for r in self.requirements):
            raise ValueError("Incorrect number of design-eligible requirements.")
        return self


class RequirementBaselineMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    baseline_id: UUID
    document_id: UUID
    schema_version: SchemaVersion
    model_name: ModelName
    context_hash: ContextHash
    created_at: AwareDatetime
    is_current: StrictBool


class RequirementBaselineListItem(RequirementBaselineMetadata):
    version: int = Field(strict=True, gt=0)


class RequirementBaselineResponse(RequirementBaselineMetadata):
    snapshot: RequirementBaselineSnapshot

    @model_validator(mode="after")
    def validate_metadata(self) -> Self:
        for field in ("document_id", "schema_version", "model_name", "context_hash"):
            if getattr(self, field) != getattr(self.snapshot, field):
                raise ValueError(f"Snapshot metadata mismatch for {field}.")
        return self


class RequirementBaselineDetail(RequirementBaselineResponse):
    version: int = Field(strict=True, gt=0)
