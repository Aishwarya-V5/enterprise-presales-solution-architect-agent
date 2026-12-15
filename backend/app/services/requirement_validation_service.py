
from uuid import UUID

from app.schemas.requirements import (
    ExtractedRequirement,
    RequirementExtractionResult,
)


class RequirementValidationError(Exception):
    """Raised when extracted requirements fail validation."""


def validate_extraction_result(
    result: RequirementExtractionResult,
    source_blocks: dict[UUID, dict],
) -> RequirementExtractionResult:
    """
    Validate requirement evidence against actual extracted document blocks.

    source_blocks format:
    {
        block_id: {
            "document_id": UUID,
            "sequence": int,
            "content": str,
        }
    }
    """

    if result.total_requirements != len(result.requirements):
        raise RequirementValidationError(
            "Requirement count does not match the result."
        )

    seen_requirement_ids: set[str] = set()

    for requirement in result.requirements:

        if requirement.requirement_id in seen_requirement_ids:
            raise RequirementValidationError(
                f"Duplicate requirement ID: {requirement.requirement_id}"
            )

        seen_requirement_ids.add(requirement.requirement_id)

        if not requirement.evidence:
            raise RequirementValidationError(
                f"Requirement {requirement.requirement_id} has no evidence."
            )

        for evidence in requirement.evidence:

            if evidence.document_id != result.document_id:
                raise RequirementValidationError(
                    "Evidence references a different document."
                )

            block = source_blocks.get(evidence.block_id)

            if block is None:
                raise RequirementValidationError(
                    f"Evidence references unknown block: {evidence.block_id}"
                )

            if block["document_id"] != evidence.document_id:
                raise RequirementValidationError(
                    "Evidence document does not match its source block."
                )

            if block["sequence"] != evidence.block_sequence:
                raise RequirementValidationError(
                    "Evidence block sequence does not match the source."
                )

            quoted_text = evidence.quoted_text.strip()
            source_content = block["content"]

            if not quoted_text:
                raise RequirementValidationError(
                    "Evidence quote cannot be empty."
                )

            if quoted_text not in source_content:
                raise RequirementValidationError(
                    f"Evidence quote for {requirement.requirement_id} "
                    "does not exist in the source block."
                )

        if (
            requirement.clarification_required
            and not requirement.clarification_reason
        ):
            raise RequirementValidationError(
                f"Requirement {requirement.requirement_id} requires "
                "a clarification reason."
            )

    return result
