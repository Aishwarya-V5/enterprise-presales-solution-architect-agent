
import json
import logging
from uuid import UUID

from google.genai import types
from pydantic import BaseModel, Field
from google.genai.errors import APIError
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
from app.ai.services.requirement_deduplication import (
    deduplicate_requirements,
)

logger = logging.getLogger(__name__)

MAX_BATCH_CHARACTERS = 80_000
MAX_OUTPUT_TOKENS = 8192


class EvidenceCandidate(BaseModel):
    segment_id: str = Field(min_length=1)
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

class TransientRequirementExtractionError(
    RequirementExtractionError
):
    """Raised when extraction fails due to a retryable provider error."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code

def _build_batches(blocks: list) -> tuple[list[str], dict]:
    """Split blocks into batches with unique segment identifiers."""

    batches: list[str] = []
    current_batch: list[dict] = []
    current_size = 0

    segment_lookup: dict[str, dict] = {}
    source_lookup: dict = {}

    for block in blocks:
        content = block.content

        if not content or not content.strip():
            continue

        if block.sequence in source_lookup:
            raise RequirementExtractionError(
                f"Duplicate source block sequence: {block.sequence}"
            )

        source_lookup[block.sequence] = {
            "id": block.id,
            "document_id": block.document_id,
            "sequence": block.sequence,
            "content": content,
        }

        offset = 0

        while offset < len(content):
            remaining_capacity = MAX_BATCH_CHARACTERS - current_size

            if remaining_capacity == 0:
                batches.append(
                    json.dumps(current_batch, ensure_ascii=False)
                )
                current_batch = []
                current_size = 0
                remaining_capacity = MAX_BATCH_CHARACTERS

            segment_content = content[
                offset:offset + remaining_capacity
            ]

            segment_id = f"segment-{len(segment_lookup):08d}"

            segment_lookup[segment_id] = {
                "block_sequence": block.sequence,
                "start": offset,
                "end": offset + len(segment_content),
            }

            current_batch.append({
                "segment_id": segment_id,
                "block_sequence": block.sequence,
                "content": segment_content,
            })

            current_size += len(segment_content)
            offset += len(segment_content)

            if current_size >= MAX_BATCH_CHARACTERS:
                batches.append(
                    json.dumps(current_batch, ensure_ascii=False)
                )
                current_batch = []
                current_size = 0

    if current_batch:
        batches.append(
            json.dumps(current_batch, ensure_ascii=False)
        )

    return batches, {
        "segments": segment_lookup,
        "sources": source_lookup,
    }


def _extract_batch(
    client,
    document_blocks: str,
) -> CandidateExtractionResponse:
    """Extract requirements from one bounded batch."""

    prompt = REQUIREMENT_EXTRACTION_USER_PROMPT.format(
        document_blocks=document_blocks
    )

    model_name = get_gemini_model()

    logger.info(
        "Calling Gemini requirement extraction: model=%s input_characters=%s",
        model_name,
        len(document_blocks),
    )

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=REQUIREMENT_EXTRACTION_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_json_schema=(
                    CandidateExtractionResponse.model_json_schema()
                ),
                temperature=0.1,
                max_output_tokens=MAX_OUTPUT_TOKENS,
            ),
        )

        if not response.text:
            raise RequirementExtractionError(
                "Gemini returned an empty response."
            )

        return CandidateExtractionResponse.model_validate_json(
            response.text
        )

    except RequirementExtractionError:
        raise

    except APIError as exc:
        logger.exception(
            "Gemini API error: model=%s status_code=%s status=%s",
            model_name,
            exc.code,
            exc.status,
        )

        if exc.code == 429 or 500 <= exc.code < 600:
            raise TransientRequirementExtractionError(
                "Gemini temporarily unavailable.",
                status_code=exc.code,
            ) from exc

        raise RequirementExtractionError(
            "Gemini rejected the extraction request."
        ) from exc

    except Exception as exc:
        logger.exception(
            "Gemini batch extraction failed: "
            "model=%s error_type=%s error=%s",
            model_name,
            type(exc).__name__,
            str(exc),
        )
        raise RequirementExtractionError(
            "Gemini batch extraction failed."
        ) from exc


def _map_candidates_to_result(
    document_id: UUID,
    candidates: list[RequirementCandidate],
    lookup: dict,
) -> RequirementExtractionResult:
    """Map Gemini segment evidence to trusted database identifiers."""

    requirements = []

    segments = lookup["segments"]
    sources = lookup["sources"]

    for index, candidate in enumerate(candidates, start=1):
        evidence_items = []
        seen_evidence = set()

        for evidence in candidate.evidence:
            segment = segments.get(evidence.segment_id)

            if segment is None:
                raise RequirementExtractionError(
                    f"Unknown evidence segment: {evidence.segment_id}"
                )

            sequence = segment["block_sequence"]
            source = sources[sequence]
            quote = evidence.quoted_text

            segment_content = source["content"][
                segment["start"]:segment["end"]
            ]

            if not quote or quote not in segment_content:
                raise RequirementExtractionError(
                    "Evidence quote does not exist in referenced "
                    f"segment {evidence.segment_id}."
                )

            evidence_key = (sequence, quote)

            if evidence_key in seen_evidence:
                continue

            seen_evidence.add(evidence_key)

            evidence_items.append(
                RequirementEvidence(
                    document_id=document_id,
                    block_id=source["id"],
                    block_sequence=sequence,
                    quoted_text=quote,
                )
            )

        if not evidence_items:
            raise RequirementExtractionError(
                "Requirement has no valid source evidence."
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
    """Extract, deduplicate, and validate requirements across batches."""

    if not blocks:
        return RequirementExtractionResult(
            document_id=document_id,
            requirements=[],
            total_requirements=0,
            model_version=get_gemini_model(),
        )

    batches, lookup = _build_batches(blocks)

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

        logger.info(
            "Starting requirement extraction: document_id=%s batches=%s",
            document_id,
            len(batches),
        )

        for batch_index, batch in enumerate(batches, start=1):
            logger.info(
                "Extracting requirements: batch=%s/%s document_id=%s",
                batch_index,
                len(batches),
                document_id,
            )

            response = _extract_batch(client, batch)
            all_candidates.extend(response.requirements)

        result = _map_candidates_to_result(
            document_id,
            all_candidates,
            lookup,
        )

        deduplicated_requirements = deduplicate_requirements(
            result.requirements
        )

        result = result.model_copy(
            update={
                "requirements": deduplicated_requirements,
                "total_requirements": len(deduplicated_requirements),
            }
        )

        validation_lookup = {
            source["id"]: {
                "document_id": source["document_id"],
                "sequence": source["sequence"],
                "content": source["content"],
            }
            for source in lookup["sources"].values()
        }

        validate_extraction_result(result, validation_lookup)

        logger.info(
            "Requirement extraction completed: "
            "document_id=%s requirements=%s",
            document_id,
            result.total_requirements,
        )

        return result

    except RequirementValidationError:
        logger.exception(
            "Requirement validation failed: document_id=%s",
            document_id,
        )
        raise

    except RequirementExtractionError:
        logger.exception(
            "Requirement extraction failed: document_id=%s",
            document_id,
        )
        raise

    except Exception as exc:
        logger.exception(
            "Unexpected requirement extraction failure: "
            "document_id=%s error_type=%s error=%s",
            document_id,
            type(exc).__name__,
            str(exc),
        )
        raise RequirementExtractionError(
            "Unable to extract requirements from the document."
        ) from exc
