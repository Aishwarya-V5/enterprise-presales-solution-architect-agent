from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.schemas.requirement_reassessment import (
    AssessmentSummary,
    RequirementAssessment,
    RequirementConflict,
    RequirementReassessmentResult,
    SupportingAnswerReference,
)


def assessment(**changes):
    data = {
        "requirement_uuid": uuid4(),
        "requirement_id": "REQ-001",
        "original_description": "Minimize migration disruption.",
        "assessment_status": "resolved",
        "updated_understanding": "Downtime must not exceed 30 minutes.",
        "assessment_confidence": 0.9,
        "reasoning": "The customer specified a measurable outage limit.",
        "evidence_ids": [uuid4()],
    }
    return RequirementAssessment.model_validate(data | changes)


def result(items, **changes):
    counts = dict(resolved=0, partially_resolved=0, unresolved=0, conflicting=0)
    for item in items:
        counts[item.assessment_status] += 1
    data = dict(
        document_id=uuid4(),
        total_requirements_assessed=len(items),
        summary=counts,
        assessments=items,
    )
    return RequirementReassessmentResult.model_validate(data | changes)


def test_all_statuses_and_multiple_answers_round_trip():
    question = uuid4()
    answers = [
        SupportingAnswerReference(answer_id=uuid4(), question_id=question, source=source)
        for source in ("architect", "customer")
    ]
    items = [
        assessment(),
        assessment(
            requirement_id="REQ-002",
            assessment_status="partially_resolved",
            remaining_gaps=["Which services may be interrupted?"],
        ),
        assessment(
            requirement_id="REQ-003",
            assessment_status="unresolved",
            remaining_gaps=["The outage window is unknown."],
        ),
        assessment(
            requirement_id="REQ-004",
            assessment_status="conflicting",
            clarification_question_ids=[question],
            supporting_answers=answers,
            conflicts=[RequirementConflict(
                description="The 60-minute estimate exceeds the 30-minute limit.",
                answer_ids=[item.answer_id for item in answers],
            )],
        ),
    ]
    document = result(items)
    assert document.total_requirements_assessed == 4
    assert RequirementReassessmentResult.model_validate_json(
        document.model_dump_json()
    ) == document


def test_empty_result():
    assert result([]).total_requirements_assessed == 0


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_confidence_bounds(value):
    assert assessment(assessment_confidence=value).assessment_confidence == value


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), True, "0.7"])
def test_invalid_confidence(value):
    with pytest.raises(ValidationError):
        assessment(assessment_confidence=value)


@pytest.mark.parametrize("field", ["updated_understanding", "reasoning", "original_description"])
@pytest.mark.parametrize("text", ["", "  \t\n"])
def test_blank_text(field, text):
    with pytest.raises(ValidationError):
        assessment(**{field: text})


@pytest.mark.parametrize("field", ["clarification_question_ids", "evidence_ids"])
def test_duplicate_assessment_references(field):
    ref = uuid4()
    with pytest.raises(ValidationError, match="Duplicate"):
        assessment(**{field: [ref, str(ref)]})


@pytest.mark.parametrize("field", ["answer_ids", "evidence_ids"])
def test_duplicate_conflict_references(field):
    ref = uuid4()
    with pytest.raises(ValidationError, match="Duplicate"):
        RequirementConflict(description="Incompatible limits", **{field: [ref, ref]})


def test_duplicate_answer_even_with_different_source():
    ref = dict(answer_id=uuid4(), question_id=uuid4())
    with pytest.raises(ValidationError, match="Duplicate"):
        assessment(
            clarification_question_ids=[ref["question_id"]],
            supporting_answers=[dict(ref, source=s) for s in ("architect", "customer")],
        )


@pytest.mark.parametrize("changes", [
    {"assessment_status": "conflicting"},
    {"assessment_status": "partially_resolved"},
    {"assessment_status": "unresolved"},
    {"assessment_status": "unresolved", "remaining_gaps": ["  "]},
    {"remaining_gaps": ["Unknown service scope"]},
    {"conflicts": [{"description": "Incompatible limits"}]},
    {"assessment_status": "draft"},
    {"requirement_uuid": "REQ-001"},
    {"unexpected": True},
])
def test_invalid_assessment(changes):
    with pytest.raises(ValidationError):
        assessment(**changes)


def test_invalid_answer_source():
    with pytest.raises(ValidationError):
        SupportingAnswerReference(answer_id=uuid4(), question_id=uuid4(), source="agent")


@pytest.mark.parametrize("field", ["requirement_uuid", "requirement_id"])
def test_duplicate_requirement(field):
    first = assessment()
    second = assessment(requirement_id="REQ-002")
    with pytest.raises(ValidationError, match="only once"):
        result([first, second.model_copy(update={field: getattr(first, field)})])


def test_incorrect_total():
    with pytest.raises(ValidationError, match="Total"):
        result([assessment()], total_requirements_assessed=2)


def test_wrong_status_counts_with_correct_total():
    with pytest.raises(ValidationError, match="summary count"):
        result([assessment()], summary=dict(
            resolved=0, partially_resolved=0, unresolved=1, conflicting=0
        ))


@pytest.mark.parametrize("value", [-1, True, "1", 0.5])
def test_invalid_summary_count(value):
    with pytest.raises(ValidationError):
        AssessmentSummary(resolved=value, partially_resolved=0, unresolved=0, conflicting=0)
