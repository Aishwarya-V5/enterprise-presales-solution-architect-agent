
import json
import logging
from uuid import UUID

from google.genai import types
from pydantic import BaseModel, Field

from app.ai.gemini_client import get_gemini_client, get_gemini_model
from app.ai.prompts.requirement_extraction import (
    REQUIREMENT_EXTRACTION_SYSTEM_PROMPT,
    REQUIREMENT_EXTRACTION_USER_PROMPT,
)
from app.schemas.requirements import (
    ExtractedRequirement,
    RequirementEvidence,
    RequirementExtractionResult,
)
from app.services.requirement_validation_service import (
    RequirementValidationError,
    validate_extraction_result,
)

logger = logging.getLogger(__name__)

MAX_BATCH_CHARACTERS = 80_000


class EvidenceCandidate(BaseModel):
    block_sequence: int = Field(ge=0)
    quoted_text: str = Field(min_length=1)


class RequirementCandidate(BaseModel):
    description: str = Field(min_length=5)
    domain: str
    requirement_type: str
    priority: str = "unspecified"
    confidence: float = Field(ge=0.0, le=1.0)
    clarification_required: bool = False
    clarification_reason: str | None = None
    evidence: list[EvidenceCandidate] = Field(min_length=1)


class CandidateExtractionResponse(BaseModel):
    requirements: list[RequirementCandidate] = Field(default_factory=list)


class RequirementExtractionError(Exception):
    """Raised when requirement extraction fails."""


def _build_batches(blocks: list) -> tuple[list[str], dict]:
    """Split source blocks into bounded batches without losing evidence IDs."""

    batches = []
    current_batch = []
    current_size = 0
    source_lookup = {}

    for block in blocks:
        content = block.content

        if not content or not content.strip():
            continue

        source_lookup[block.sequence] = {
            "id": block.id,
            "document_id": block.document_id,
            "sequence": block.sequence,
            "content": content,
        }

        # Split exceptionally large blocks while preserving their sequence.
        segments = [
            content[i:i + MAX_BATCH_CHARACTERS]
            for i in range(0, len(content), MAX_BATCH_CHARACTERS)
        ]

        for segment in segments:
            item = {
                "block_sequence": block.sequence,
                "content": segment,
            }

            if current_batch and (
                current_size + len(segment) > MAX_BATCH_CHARACTERS
            ):
                batches.append(
                    json.dumps(current_batch, ensure_ascii=False)
                )
                current_batch = []
                current_size = 0

            current_batch.append(item)
            current_size += len(segment)

    if current_batch:
        batches.append(json.dumps(current_batch, ensure_ascii=False))

    return batches, source_lookup


def _extract_batch(client, document_blocks: str) -> CandidateExtractionResponse:
    """Call Gemini for one bounded document batch."""

    prompt = REQUIREMENT_EXTRACTION_USER_PROMPT.format(
        document_blocks=document_blocks
    )

    response = client.models.generate_content(
        model=get_gemini_model(),
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=REQUIREMENT_EXTRACTION_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_json_schema=(
                CandidateExtractionResponse.model_json_schema()
            ),
            temperature=0.1,
            max_output_tokens=8192,
        ),
    )

    if not response.text:
        raise RequirementExtractionError(
            "Gemini returned an empty response."
        )

    return CandidateExtractionResponse.model_validate_json(response.text)


def _map_candidates_to_result(
    document_id: UUID,
    candidates: list[RequirementCandidate],
    source_lookup: dict,
) -> RequirementExtractionResult:
    """Map candidate evidence to trusted database identifiers."""

    requirements = []

    for index, candidate in enumerate(candidates, start=1):
        evidence_items = []

        for evidence in candidate.evidence:
            source = source_lookup.get(evidence.block_sequence)

            if source is None:
                raise RequirementExtractionError(
                    f"Unknown evidence block sequence: "
                    f"{evidence.block_sequence}"
                )

            evidence_items.append(
                RequirementEvidence(
                    document_id=document_id,
                    block_id=source["id"],
                    block_sequence=source["sequence"],
                    quoted_text=evidence.quoted_text,
                )
            )

        requirements.append(
            ExtractedRequirement(
                requirement_id=f"REQ-{index:03d}",
                description=candidate.description,
                domain=candidate.domain,
                requirement_type=candidate.requirement_type,
                priority=candidate.priority,
                confidence=candidate.confidence,
                clarification_required=candidate.clarification_required,
                clarification_reason=candidate.clarification_reason,
                evidence=evidence_items,
            )
        )

    return RequirementExtractionResult(
        document_id=document_id,
        requirements=requirements,
        total_requirements=len(requirements),
        model_version=get_gemini_model(),
    )


def extract_requirements(
    document_id: UUID,
    blocks: list,
) -> RequirementExtractionResult:
    """Extract and validate requirements across multiple document batches."""

    if not blocks:
        return RequirementExtractionResult(
            document_id=document_id,
            requirements=[],
            total_requirements=0,
            model_version=get_gemini_model(),
        )

    batches, source_lookup = _build_batches(blocks)

    if not batches:
        return RequirementExtractionResult(
            document_id=document_id,
            requirements=[],
            total_requirements=0,
            model_version=get_gemini_model(),
        )

    try:
        client = get_gemini_client()
        all_candidates = []

        for batch_index, batch in enumerate(batches, start=1):
            logger.info(
                "Extracting requirements from batch %s/%s for document %s",
                batch_index,
                len(batches),
                document_id,
            )

            response = _extract_batch(client, batch)
            all_candidates.extend(response.requirements)

        result = _map_candidates_to_result(
            document_id,
            all_candidates,
            source_lookup,
        )

        validation_lookup = {
            source["id"]: {
                "document_id": source["document_id"],
                "sequence": source["sequence"],
                "content": source["content"],
            }
            for source in source_lookup.values()
        }

        validate_extraction_result(result, validation_lookup)

        return result

    except RequirementValidationError:
        logger.exception(
            "Requirement validation failed for document %s",
            document_id,
        )
        raise

    except RequirementExtractionError:
        raise

    except Exception as exc:
        logger.exception(
            "Requirement extraction failed for document %s",
            document_id,
        )
        raise RequirementExtractionError(
            "Unable to extract requirements from the document."
        ) from exc
