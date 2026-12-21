from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.schemas.requirement_baseline import (
    BaselineRequirement,
    BaselineSummary,
    RequirementBaselineResponse,
    RequirementBaselineSnapshot,
)


NOW = datetime(2026, 12, 19, tzinfo=timezone.utc)


def requirement(status="resolved"):
    qid, eid = uuid4(), uuid4()
    answers = [
        dict(answer_id=uuid4(), question_id=qid, source=source, answer=text, recorded_at=NOW)
        for source, text in [("architect", "Estimate 8 GB"), ("customer", "16 GB")]
    ]
    refs = [
        {key: a[key] for key in ("answer_id", "question_id", "source")}
        for a in answers
    ]
    return dict(
        requirement_uuid=uuid4(), requirement_id=f"REQ-{status}",
        original_description="  Support 100 virtual machines.\n",
        domain="compute", requirement_type="technical", priority="mandatory",
        extraction_confidence=0.91, assessment_status=status,
        updated_understanding="Support 100 virtual machines with 16 GB each.",
        remaining_gaps=["Confirm CPU sizing."] if status in ("partially_resolved", "unresolved") else [],
        conflicts=[dict(description="Memory sizing differs.", answer_ids=[
            ref["answer_id"] for ref in refs
        ], evidence_ids=[eid])] if status == "conflicting" else [],
        clarification_question_ids=[qid], supporting_answers=refs,
        evidence_ids=[eid], assessment_confidence=0.95, reasoning="Customer specified memory.",
        evidence=[dict(
            evidence_id=eid, block_id=uuid4(), block_sequence=0,
            quoted_text="100 virtual machines",
            source_location=dict(filename="processing-test.pdf", file_type="pdf", page_number=1),
        )],
        questions=[dict(
            question_id=qid, question="What is the memory per VM?",
            source="agent", evidence_ids=[eid], answers=answers,
        )],
        design_eligible=status == "resolved",
    )


@pytest.fixture
def snapshot():
    return dict(
        schema_version="1.0.0", document_id=uuid4(), context_hash="a" * 64,
        model_name="test-model",
        requirements=[requirement(s) for s in (
            "resolved", "partially_resolved", "unresolved", "conflicting"
        )],
        summary=dict(
            total_requirements=4, resolved=1, partially_resolved=1, unresolved=1,
            conflicting=1, design_eligible=1, requires_attention=3,
            design_eligibility_percentage=25.0,
        ),
    )


def response(snapshot):
    metadata = {k: v for k, v in snapshot.items() if k not in ("summary", "requirements")}
    return dict(**metadata, baseline_id=uuid4(), created_at=NOW, is_current=False, snapshot=snapshot)


def test_historical_snapshot_round_trip(snapshot):
    first = snapshot["requirements"][0]
    first["supporting_answers"].pop(0)
    result = RequirementBaselineResponse.model_validate(response(snapshot))
    assert not result.is_current
    assert [r.design_eligible for r in result.snapshot.requirements] == [True, False, False, False]
    item = result.snapshot.requirements[0]
    assert item.original_description == "  Support 100 virtual machines.\n"
    assert item.evidence[0].source_location.page_number == 1
    assert [a.answer for a in item.questions[0].answers] == ["Estimate 8 GB", "16 GB"]
    assert len(item.supporting_answers) == 1
    assert RequirementBaselineResponse.model_validate_json(result.model_dump_json()) == result
    assert "recorded_by" not in result.model_dump_json()


@pytest.mark.parametrize("change", ["omitted", "rewritten"])
def test_compare_to_trusted_originals(snapshot, change):
    originals = {r["requirement_uuid"]: r["original_description"] for r in snapshot["requirements"]}
    context = {"original_descriptions": originals}
    RequirementBaselineSnapshot.model_validate(snapshot, context=context)
    if change == "omitted":
        originals[uuid4()] = "Another original requirement."
    else:
        snapshot["requirements"][0]["original_description"] = "Support 100 virtual machines."
    with pytest.raises(ValidationError, match="original requirements"):
        RequirementBaselineSnapshot.model_validate(snapshot, context=context)


@pytest.mark.parametrize("index", range(4))
def test_wrong_eligibility(snapshot, index):
    item = snapshot["requirements"][index]
    item["design_eligible"] = not item["design_eligible"]
    with pytest.raises(ValidationError, match="eligibility"):
        BaselineRequirement.model_validate(item)


def test_no_threshold_and_unanswered_question():
    item = requirement()
    item.update(extraction_confidence=0, assessment_confidence=0, supporting_answers=[])
    item["questions"][0].update(answers=[], source="architect")
    item["evidence"][0].pop("source_location")
    assert BaselineRequirement.model_validate(item).design_eligible
    item["evidence_ids"] = []
    with pytest.raises(ValidationError):
        BaselineRequirement.model_validate(item)


@pytest.mark.parametrize("key", ["requirement_uuid", "requirement_id"])
def test_duplicate_requirement(snapshot, key):
    first, second = snapshot["requirements"][:2]
    second[key] = first[key]
    with pytest.raises(ValidationError, match="Duplicate requirement"):
        RequirementBaselineSnapshot.model_validate(snapshot)


@pytest.mark.parametrize("key", ["evidence", "question", "answer"])
def test_cross_requirement_reuse(snapshot, key):
    first, second = snapshot["requirements"][:2]
    if key == "evidence":
        second["evidence"].append(first["evidence"][0])
    elif key == "question":
        q = dict(first["questions"][0], answers=[], evidence_ids=[])
        second["questions"].append(q)
        second["clarification_question_ids"].append(q["question_id"])
    else:
        q = second["questions"][0]
        q["answers"].append(dict(first["questions"][0]["answers"][0], question_id=q["question_id"]))
    with pytest.raises(ValidationError, match="multiple requirements"):
        RequirementBaselineSnapshot.model_validate(snapshot)


@pytest.mark.parametrize("change", [
    lambda r: r.update(evidence_ids=[uuid4()]),
    lambda r: r["questions"][0].update(evidence_ids=[uuid4()]),
    lambda r: r.update(clarification_question_ids=[]),
    lambda r: r["questions"][0]["answers"][0].update(question_id=uuid4()),
    lambda r: r["questions"][0]["answers"][0].update(source="agent"),
    lambda r: r["questions"][0]["answers"][0].update(recorded_by=uuid4()),
    lambda r: r["supporting_answers"][0].update(source="customer"),
    lambda r: r["supporting_answers"][0].update(answer_id=uuid4()),
    lambda r: r["supporting_answers"][0].update(question_id=uuid4()),
    lambda r: r["evidence"].extend(r["evidence"]),
    lambda r: r["questions"].extend(r["questions"]),
    lambda r: r["questions"][0]["answers"].extend(r["questions"][0]["answers"]),
    lambda r: r["evidence_ids"].extend(r["evidence_ids"]),
    lambda r: r["clarification_question_ids"].extend(r["clarification_question_ids"]),
    lambda r: r["supporting_answers"].extend(r["supporting_answers"]),
    lambda r: r.update(extraction_confidence=-0.1),
    lambda r: r.update(extraction_confidence="0.5"),
    lambda r: r.update(assessment_confidence=1.1),
    lambda r: r.update(design_eligible=1),
    lambda r: r.pop("priority"),
    lambda r: r.pop("original_description"),
    lambda r: r.pop("questions"),
    lambda r: r.pop("evidence"),
    lambda r: r["questions"][0].pop("answers"),
])
def test_invalid_requirement(change):
    item = requirement()
    change(item)
    with pytest.raises(ValidationError):
        BaselineRequirement.model_validate(item)


def test_partial_requires_support():
    item = requirement("partially_resolved")
    item["supporting_answers"] = []
    with pytest.raises(ValidationError, match="supporting answer"):
        BaselineRequirement.model_validate(item)


@pytest.mark.parametrize("field", ["answer_ids", "evidence_ids"])
def test_invalid_conflict_reference(field):
    item = requirement("conflicting")
    item["conflicts"][0][field] = [uuid4()]
    with pytest.raises(ValidationError, match="Conflict"):
        BaselineRequirement.model_validate(item)


@pytest.mark.parametrize("change", [
    dict(total_requirements=5), dict(resolved=2), dict(requires_attention=2),
    dict(conflicting=0, unresolved=2), dict(design_eligibility_percentage=24.9),
    dict(design_eligible=0, requires_attention=4, design_eligibility_percentage=0),
])
def test_summary_mismatch(snapshot, change):
    snapshot["summary"].update(change)
    with pytest.raises(ValidationError):
        RequirementBaselineSnapshot.model_validate(snapshot)


def test_percentage_rounding():
    values = dict(total_requirements=3, resolved=2, unresolved=1, partially_resolved=0,
                  conflicting=0, design_eligible=2, requires_attention=1)
    BaselineSummary(**values, design_eligibility_percentage=66.67)
    with pytest.raises(ValidationError):
        BaselineSummary(**values, design_eligibility_percentage=66.66)


def test_empty_snapshot(snapshot):
    snapshot["requirements"] = []
    with pytest.raises(ValidationError):
        RequirementBaselineSnapshot.model_validate(snapshot)


@pytest.mark.parametrize("field,value", [
    ("document_id", uuid4()), ("context_hash", "b" * 64), ("schema_version", "2.0.0"),
    ("model_name", "another-model"), ("created_at", NOW.replace(tzinfo=None)),
    ("is_current", "false"),
])
def test_invalid_response_metadata(snapshot, field, value):
    data = response(snapshot)
    data[field] = value
    with pytest.raises(ValidationError):
        RequirementBaselineResponse.model_validate(data)
