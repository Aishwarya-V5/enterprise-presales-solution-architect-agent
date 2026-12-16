
import re
from collections import defaultdict

from app.schemas.requirements import (
    ExtractedRequirement,
    RequirementEvidence,
)


# Conservative normalization: remove superficial wording differences
# without removing numbers, units, operators, or technical constraints.
def _normalize_description(description: str) -> str:
    normalized = description.casefold()
    normalized = re.sub(r"[^\w%<>/=+-]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def _deduplication_key(
    requirement: ExtractedRequirement,
) -> tuple:
    """
    Create a conservative key for identifying exact semantic candidates.

    Technical values and classifications remain part of the key.
    """

    return (
        _normalize_description(requirement.description),
        requirement.domain,
        requirement.requirement_type,
        requirement.priority,
    )


def deduplicate_requirements(
    requirements: list[ExtractedRequirement],
) -> list[ExtractedRequirement]:
    """
    Merge exact normalized duplicates while preserving all evidence.

    Requirement IDs are regenerated after deduplication.
    """

    grouped = defaultdict(list)

    for requirement in requirements:
        grouped[_deduplication_key(requirement)].append(requirement)

    deduplicated = []

    for group in grouped.values():
        primary = group[0]

        # Preserve evidence from every duplicate.
        evidence_by_key = {}

        for requirement in group:
            for evidence in requirement.evidence:
                evidence_key = (
                    evidence.document_id,
                    evidence.block_id,
                    evidence.block_sequence,
                    evidence.quoted_text,
                )

                evidence_by_key[evidence_key] = evidence

        merged_evidence = list(evidence_by_key.values())

        # Keep the strongest confidence score.
        confidence = max(item.confidence for item in group)

        # If any duplicate needs clarification, retain that requirement.
        clarification_required = any(
            item.clarification_required for item in group
        )

        clarification_reasons = list(dict.fromkeys(
            item.clarification_reason
            for item in group
            if item.clarification_reason
        ))

        deduplicated.append(
            primary.model_copy(
                update={
                    "evidence": merged_evidence,
                    "confidence": confidence,
                    "clarification_required": clarification_required,
                    "clarification_reason": (
                        "; ".join(clarification_reasons) or None
                    ),
                }
            )
        )

    # Assign stable sequential IDs after reconciliation.
    return [
        requirement.model_copy(
            update={"requirement_id": f"REQ-{index:03d}"}
        )
        for index, requirement in enumerate(deduplicated, start=1)
    ]
