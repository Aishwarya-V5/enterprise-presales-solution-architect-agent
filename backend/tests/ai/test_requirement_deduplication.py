
from uuid import uuid4

from app.schemas.requirements import (
    ExtractedRequirement,
    RequirementEvidence,
)
from app.ai.services.requirement_deduplication import (
    deduplicate_requirements,
)


def make_requirement(
    description,
    block_id=None,
    priority="mandatory",
    confidence=0.9,
):
    document_id = uuid4()

    evidence = RequirementEvidence(
        document_id=document_id,
        block_id=block_id or uuid4(),
        block_sequence=0,
        quoted_text=description,
    )

    return ExtractedRequirement(
        requirement_id="TEMP",
        description=description,
        domain="virtualization",
        requirement_type="technical",
        priority=priority,
        confidence=confidence,
        clarification_required=False,
        evidence=[evidence],
    )


def test_exact_normalized_duplicates_are_merged():
    first = make_requirement(
        "The solution must support 500 virtual machines."
    )
    second = make_requirement(
        "The solution must support 500 virtual machines"
    )

    result = deduplicate_requirements([first, second])

    assert len(result) == 1
    assert result[0].requirement_id == "REQ-001"


def test_different_capacities_are_not_merged():
    first = make_requirement("Support 500 virtual machines.")
    second = make_requirement("Support 1000 virtual machines.")

    result = deduplicate_requirements([first, second])

    assert len(result) == 2


def test_different_priorities_are_not_merged():
    first = make_requirement(
        "Support 500 virtual machines.",
        priority="mandatory",
    )
    second = make_requirement(
        "Support 500 virtual machines.",
        priority="preferred",
    )

    result = deduplicate_requirements([first, second])

    assert len(result) == 2


def test_all_evidence_is_preserved():
    first = make_requirement("Support 500 virtual machines.")
    second = make_requirement("Support 500 virtual machines.")

    result = deduplicate_requirements([first, second])

    assert len(result) == 1
    assert len(result[0].evidence) == 2


def test_highest_confidence_is_preserved():
    first = make_requirement(
        "Support 500 virtual machines.",
        confidence=0.75,
    )
    second = make_requirement(
        "Support 500 virtual machines.",
        confidence=0.95,
    )

    result = deduplicate_requirements([first, second])

    assert result[0].confidence == 0.95


def test_empty_input():
    assert deduplicate_requirements([]) == []
