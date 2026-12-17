
from types import SimpleNamespace
from uuid import uuid4

from app.services.clarification_generation_service import (
    ClarificationEvidence,
    generate_clarification_draft,
)


def make_requirement(
    *,
    clarification_required: bool = True,
    clarification_reason: str | None = "The expected capacity is unclear.",
):
    return SimpleNamespace(
        id=uuid4(),
        description="The solution must support high availability.",
        clarification_required=clarification_required,
        clarification_reason=clarification_reason,
    )


def make_evidence() -> list[ClarificationEvidence]:
    return [
        ClarificationEvidence(
            evidence_id=uuid4(),
            block_id=uuid4(),
            block_sequence=3,
            quoted_text="The solution must support high availability.",
        ),
        ClarificationEvidence(
            evidence_id=uuid4(),
            block_id=uuid4(),
            block_sequence=4,
            quoted_text="Availability must be maintained during failures.",
        ),
    ]


def test_generates_draft_for_flagged_requirement():
    requirement = make_requirement()
    evidence = make_evidence()

    draft = generate_clarification_draft(
        requirement=requirement,
        evidence=evidence,
    )

    assert draft is not None
    assert draft.requirement_id == requirement.id
    assert draft.reason == requirement.clarification_reason
    assert len(draft.evidence_ids) == 2
    assert set(draft.evidence_ids) == {
        item.evidence_id for item in evidence
    }
    assert requirement.description in draft.question


def test_skips_requirement_not_flagged_for_clarification():
    requirement = make_requirement(clarification_required=False)

    draft = generate_clarification_draft(
        requirement=requirement,
        evidence=make_evidence(),
    )

    assert draft is None


def test_skips_requirement_without_evidence():
    requirement = make_requirement()

    draft = generate_clarification_draft(
        requirement=requirement,
        evidence=[],
    )

    assert draft is None


def test_uses_fallback_reason_when_reason_is_missing():
    requirement = make_requirement(clarification_reason=None)

    draft = generate_clarification_draft(
        requirement=requirement,
        evidence=make_evidence(),
    )

    assert draft is not None
    assert "flagged for clarification" in draft.reason
