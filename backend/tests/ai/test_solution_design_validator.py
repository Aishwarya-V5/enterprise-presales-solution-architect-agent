from datetime import datetime, timezone
from uuid import uuid4

import pytest

from app.ai.services.solution_design_validator import (
    SolutionDesignValidationError,
    validate_solution_design,
)
from app.schemas.requirement_baseline import RequirementBaselineSnapshot
from app.schemas.solution_design import (
    ArchitectureDesign,
    DesignEvidenceReference,
    RequirementTraceability,
    SolutionDesignOutput,
)


NOW = datetime(2026, 12, 19, tzinfo=timezone.utc)


def make_requirement(status: str = "resolved") -> dict:
    question_id = uuid4()
    evidence_id = uuid4()

    answers = [
        {
            "answer_id": uuid4(),
            "question_id": question_id,
            "source": source,
            "answer": answer,
            "recorded_at": NOW,
        }
        for source, answer in [
            ("architect", "Initial estimate: 8 GB."),
            ("customer", "Confirmed: 16 GB."),
        ]
    ]

    supporting_answers = [
        {
            key: answer[key]
            for key in ("answer_id", "question_id", "source")
        }
        for answer in answers
    ]

    return {
        "requirement_uuid": uuid4(),
        "requirement_id": f"REQ-{status}",
        "original_description": "Support 100 virtual machines.",
        "domain": "compute",
        "requirement_type": "technical",
        "priority": "mandatory",
        "extraction_confidence": 0.91,
        "assessment_status": status,
        "updated_understanding": "Support 100 virtual machines.",
        "remaining_gaps": (
            ["Confirm CPU sizing."]
            if status in ("partially_resolved", "unresolved")
            else []
        ),
        "conflicts": (
            [{
                "description": "Memory sizing differs.",
                "answer_ids": [
                    answer["answer_id"]
                    for answer in supporting_answers
                ],
                "evidence_ids": [evidence_id],
            }]
            if status == "conflicting"
            else []
        ),
        "clarification_question_ids": [question_id],
        "supporting_answers": supporting_answers,
        "evidence_ids": [evidence_id],
        "assessment_confidence": 0.95,
        "reasoning": "Requirement assessed using customer evidence.",
        "evidence": [{
            "evidence_id": evidence_id,
            "block_id": uuid4(),
            "block_sequence": 0,
            "quoted_text": "100 virtual machines",
            "source_location": {
                "filename": "test.pdf",
                "file_type": "pdf",
                "page_number": 1,
            },
        }],
        "questions": [{
            "question_id": question_id,
            "question": "What is the memory per VM?",
            "source": "agent",
            "evidence_ids": [evidence_id],
            "answers": answers,
        }],
        "design_eligible": status == "resolved",
    }


@pytest.fixture
def baseline():
    requirements = [
        make_requirement(status)
        for status in (
            "resolved",
            "partially_resolved",
            "unresolved",
            "conflicting",
        )
    ]

    return RequirementBaselineSnapshot.model_validate({
        "schema_version": "1.0.0",
        "document_id": uuid4(),
        "context_hash": "a" * 64,
        "model_name": "test-model",
        "requirements": requirements,
        "summary": {
            "total_requirements": 4,
            "resolved": 1,
            "partially_resolved": 1,
            "unresolved": 1,
            "conflicting": 1,
            "design_eligible": 1,
            "requires_attention": 3,
            "design_eligibility_percentage": 25.0,
        },
    })


@pytest.fixture
def baseline_identity():
    return uuid4(), 1


def make_evidence_reference(
    baseline: RequirementBaselineSnapshot,
    requirement_index: int = 0,
    evidence_index: int = 0,
) -> DesignEvidenceReference:
    requirement = baseline.requirements[requirement_index]
    evidence = requirement.evidence[evidence_index]

    return DesignEvidenceReference(
        document_id=str(baseline.document_id),
        baseline_requirement_id=str(requirement.requirement_uuid),
        evidence_id=str(evidence.evidence_id),
        quoted_text=evidence.quoted_text,
    )


def make_design(
    baseline: RequirementBaselineSnapshot,
    baseline_id,
    baseline_version: int,
) -> SolutionDesignOutput:
    traceability = []

    for requirement in baseline.requirements:
        evidence = (
            [make_evidence_reference(
                baseline,
                baseline.requirements.index(requirement),
            )]
            if requirement.design_eligible
            else []
        )

        status = (
            "addressed"
            if requirement.design_eligible
            else "requires_clarification"
        )

        traceability.append(
            RequirementTraceability(
                requirement_id=requirement.requirement_id,
                requirement_description=requirement.original_description,
                design_response=(
                    "Include the requirement in the proposed architecture."
                    if requirement.design_eligible
                    else "Further clarification is required before finalizing this requirement."
                ),
                status=status,
                evidence=evidence,
            )
        )

    return SolutionDesignOutput(
        status="requires_clarification",
        baseline_id=str(baseline_id),
        baseline_version=baseline_version,
        executive_summary="Draft solution design for validation.",
        design_scope=["Logical architecture"],
        requirement_traceability=traceability,
        technology_recommendations=[],
        architecture=ArchitectureDesign(
            overview="A vendor-neutral logical architecture.",
            components=[],
            flows=[],
        ),
        sizing=[],
        technical_constraints=[],
        assumptions=[],
        risks=[],
        open_questions=[],
        evidence=[],
        validation_findings=[],
    )


def validate(
    design,
    baseline,
    baseline_id,
    baseline_version,
):
    return validate_solution_design(
        design=design,
        baseline_id=baseline_id,
        baseline_version=baseline_version,
        baseline=baseline,
    )


def test_valid_design_passes(baseline, baseline_identity):
    baseline_id, version = baseline_identity
    design = make_design(baseline, baseline_id, version)

    result = validate(design, baseline, baseline_id, version)

    assert result == design
    assert len(result.requirement_traceability) == 4


def test_missing_requirement_rejected(baseline, baseline_identity):
    baseline_id, version = baseline_identity
    design = make_design(baseline, baseline_id, version)

    design.requirement_traceability.pop()

    with pytest.raises(
        SolutionDesignValidationError,
        match="every baseline requirement",
    ):
        validate(design, baseline, baseline_id, version)


def test_duplicate_requirement_rejected(baseline, baseline_identity):
    baseline_id, version = baseline_identity
    design = make_design(baseline, baseline_id, version)

    design.requirement_traceability.append(
        design.requirement_traceability[0]
    )

    with pytest.raises(
        SolutionDesignValidationError,
        match="every baseline requirement",
    ):
        validate(design, baseline, baseline_id, version)


def test_unknown_evidence_rejected(baseline, baseline_identity):
    baseline_id, version = baseline_identity
    design = make_design(baseline, baseline_id, version)

    design.evidence = [
        DesignEvidenceReference(
            document_id=str(baseline.document_id),
            baseline_requirement_id=str(
                baseline.requirements[0].requirement_uuid
            ),
            evidence_id=str(uuid4()),
        )
    ]

    with pytest.raises(
        SolutionDesignValidationError,
        match="evidence belonging",
    ):
        validate(design, baseline, baseline_id, version)


def test_cross_requirement_evidence_rejected(
    baseline,
    baseline_identity,
):
    baseline_id, version = baseline_identity
    design = make_design(baseline, baseline_id, version)

    first_requirement = baseline.requirements[0]
    second_requirement = baseline.requirements[1]

    second_evidence = second_requirement.evidence[0]

    design.evidence = [
        DesignEvidenceReference(
            document_id=str(baseline.document_id),
            baseline_requirement_id=str(
                first_requirement.requirement_uuid
            ),
            evidence_id=str(second_evidence.evidence_id),
        )
    ]

    with pytest.raises(
        SolutionDesignValidationError,
        match="evidence belonging",
    ):
        validate(design, baseline, baseline_id, version)


def test_wrong_document_rejected(baseline, baseline_identity):
    baseline_id, version = baseline_identity
    design = make_design(baseline, baseline_id, version)

    reference = make_evidence_reference(baseline)
    design.evidence = [
        reference.model_copy(
            update={"document_id": str(uuid4())}
        )
    ]

    with pytest.raises(
        SolutionDesignValidationError,
        match="unexpected document",
    ):
        validate(design, baseline, baseline_id, version)


def test_modified_requirement_description_rejected(
    baseline,
    baseline_identity,
):
    baseline_id, version = baseline_identity
    design = make_design(baseline, baseline_id, version)

    original = design.requirement_traceability[0]

    design.requirement_traceability[0] = original.model_copy(
        update={
            "requirement_description": "Modified customer requirement."
        }
    )

    with pytest.raises(
        SolutionDesignValidationError,
        match="modified an original",
    ):
        validate(design, baseline, baseline_id, version)


def test_wrong_baseline_id_rejected(baseline, baseline_identity):
    baseline_id, version = baseline_identity
    design = make_design(baseline, baseline_id, version)

    with pytest.raises(
        SolutionDesignValidationError,
        match="unexpected baseline version",
    ):
        validate(design, baseline, uuid4(), version)


def test_wrong_baseline_version_rejected(
    baseline,
    baseline_identity,
):
    baseline_id, version = baseline_identity
    design = make_design(baseline, baseline_id, version)

    with pytest.raises(
        SolutionDesignValidationError,
        match="unexpected baseline version",
    ):
        validate(design, baseline, baseline_id, version + 1)


def test_non_eligible_requirement_requires_clarification(
    baseline,
    baseline_identity,
):
    baseline_id, version = baseline_identity
    design = make_design(baseline, baseline_id, version)

    statuses = {
        item.requirement_id: item.status
        for item in design.requirement_traceability
    }

    for requirement in baseline.requirements:
        if not requirement.design_eligible:
            assert statuses[requirement.requirement_id] == (
                "requires_clarification"
            )


def test_non_eligible_requirement_cannot_be_marked_addressed(
    baseline,
    baseline_identity,
):
    baseline_id, version = baseline_identity
    design = make_design(baseline, baseline_id, version)

    non_eligible = next(
        item
        for item in design.requirement_traceability
        if item.requirement_id == baseline.requirements[1].requirement_id
    )

    design.requirement_traceability[
        design.requirement_traceability.index(non_eligible)
    ] = non_eligible.model_copy(update={"status": "addressed"})

    with pytest.raises(
        SolutionDesignValidationError,
        match="non-eligible requirement",
    ):
        validate(design, baseline, baseline_id, version)