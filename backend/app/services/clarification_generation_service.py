
from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True, slots=True)
class ClarificationEvidence:
    evidence_id: UUID
    block_id: UUID
    block_sequence: int
    quoted_text: str


@dataclass(frozen=True, slots=True)
class ClarificationDraft:
    requirement_id: UUID
    question: str
    reason: str
    evidence_ids: tuple[UUID, ...]


def generate_clarification_draft(
    *,
    requirement: object,
    evidence: list[ClarificationEvidence],
) -> ClarificationDraft | None:
    """
    Generate a draft customer clarification from an extracted requirement.

    This function is deterministic and does not modify requirements,
    evidence, or database state.
    """
    if not evidence:
        return None

    clarification_reason = getattr(
        requirement, "clarification_reason", None
    )
    clarification_required = getattr(
        requirement, "clarification_required", False
    )

    if not clarification_required:
        return None

    description = str(requirement.description).strip()

    if not description:
        return None

    reason = (
        str(clarification_reason).strip()
        if clarification_reason
        else "The requirement was flagged for clarification during extraction."
    )

    question = (
        "Could you please clarify the following requirement and provide "
        "the expected scope, measurable acceptance criteria, and any "
        f"applicable constraints? Requirement: {description}"
    )

    return ClarificationDraft(
        requirement_id=requirement.id,
        question=question,
        reason=reason,
        evidence_ids=tuple(
            item.evidence_id for item in evidence
        ),
    )
