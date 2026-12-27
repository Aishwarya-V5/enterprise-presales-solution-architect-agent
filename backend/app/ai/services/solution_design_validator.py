"""Deterministic validation of generated solution designs."""

from uuid import UUID

from app.schemas.requirement_baseline import RequirementBaselineSnapshot
from app.schemas.solution_design import (
    DesignEvidenceReference,
    SolutionDesignOutput,
)


class SolutionDesignValidationError(Exception):
    """Raised when a generated design violates baseline constraints."""


def _validate_evidence_reference(
    reference: DesignEvidenceReference,
    *,
    document_id: UUID,
    requirements: dict[str, object],
    evidence_owners: dict[UUID, UUID],
) -> None:
    """Ensure an evidence reference belongs to the supplied baseline."""

    if reference.document_id != str(document_id):
        raise SolutionDesignValidationError(
            "Design references evidence from an unexpected document."
        )

    try:
        requirement_uuid = UUID(reference.baseline_requirement_id)
        evidence_uuid = UUID(reference.evidence_id)
    except (ValueError, TypeError):
        raise SolutionDesignValidationError(
            "Design contains an invalid evidence reference."
        ) from None

    requirement = requirements.get(str(requirement_uuid))

    if requirement is None:
        raise SolutionDesignValidationError(
            "Design references an unknown baseline requirement."
        )

    if evidence_owners.get(evidence_uuid) != requirement_uuid:
        raise SolutionDesignValidationError(
            "Design references evidence belonging to another requirement."
        )

    if reference.quoted_text is not None:
        matching_evidence = {
            evidence.evidence_id: evidence
            for evidence in requirement.evidence
        }

        source_evidence = matching_evidence.get(evidence_uuid)

        if (
            source_evidence is None
            or reference.quoted_text != source_evidence.quoted_text
        ):
            raise SolutionDesignValidationError(
                "Design contains an unsupported evidence quotation."
            )


def validate_solution_design(
    *,
    design: SolutionDesignOutput,
    baseline_id: UUID,
    baseline_version: int,
    baseline: RequirementBaselineSnapshot,
) -> SolutionDesignOutput:
    """Validate requirement coverage and evidence traceability."""

    if (
        design.baseline_id != str(baseline_id)
        or design.baseline_version != baseline_version
    ):
        raise SolutionDesignValidationError(
            "Design references an unexpected baseline version."
        )

    baseline_requirements = {
        str(requirement.requirement_uuid): requirement
        for requirement in baseline.requirements
    }

    requirements_by_code = {
        requirement.requirement_id: requirement
        for requirement in baseline.requirements
    }

    evidence_owners: dict[UUID, UUID] = {}

    for requirement in baseline.requirements:
        for evidence in requirement.evidence:
            evidence_owners[evidence.evidence_id] = (
                requirement.requirement_uuid
            )

    # Every baseline requirement must appear exactly once.
    traceability = design.requirement_traceability

    traceability_ids = [
        item.requirement_id for item in traceability
    ]

    expected_ids = set(requirements_by_code)
    actual_ids = set(traceability_ids)

    if (
        len(traceability_ids) != len(actual_ids)
        or actual_ids != expected_ids
    ):
        raise SolutionDesignValidationError(
            "Design must address every baseline requirement exactly once."
        )

    # Preserve the original customer requirement descriptions.
    for item in traceability:
        original = requirements_by_code[item.requirement_id]

        if item.requirement_description != original.original_description:
            raise SolutionDesignValidationError(
                "Design modified an original requirement description."
            )

    # Collect evidence references from every output section.
    references: list[DesignEvidenceReference] = []

    references.extend(design.evidence)

    for item in design.requirement_traceability:
        references.extend(item.evidence)

    for item in design.technology_recommendations:
        references.extend(item.evidence)

    for item in design.technical_constraints:
        references.extend(item.evidence)

    for reference in references:
        _validate_evidence_reference(
            reference,
            document_id=baseline.document_id,
            requirements=baseline_requirements,
            evidence_owners=evidence_owners,
        )

    # A requirement cannot be claimed as addressed when its
    # baseline explicitly says it is not design-eligible.
    for item in traceability:
        original = requirements_by_code[item.requirement_id]

        if (
            not original.design_eligible
            and item.status == "addressed"
        ):
            raise SolutionDesignValidationError(
                "A non-eligible requirement cannot be marked addressed."
            )

    return design