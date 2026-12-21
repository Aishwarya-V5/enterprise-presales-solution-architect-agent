import logging
import math
import re
from collections import Counter
from random import uniform
from time import monotonic, sleep
from typing import get_args
from uuid import UUID

from google import genai
from google.genai import types
from google.genai.errors import APIError
from httpx import NetworkError, RemoteProtocolError, TimeoutException

from app.ai.gemini_client import get_gemini_client, get_gemini_model
from app.core.config import get_settings
from app.ai.prompts.requirement_reassessment import (
    REQUIREMENT_REASSESSMENT_SYSTEM_PROMPT,
    build_requirement_reassessment_user_prompt,
)
from app.schemas.requirement_reassessment import (
    AssessmentStatus,
    AssessmentSummary,
    RequirementAssessment,
    RequirementReassessmentResult,
)


logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
REQUEST_TIMEOUT_MS = 45_000
FLASH_38_TIMEOUT_MS = 180_000
MAX_RETRY_WAIT = 30
MAX_BATCH_CHARACTERS = 80_000
MAX_OUTPUT_TOKENS = 8192
# Allow roughly 1,024 output tokens per assessment, including citations.
MAX_BATCH_REQUIREMENTS = 8


class RequirementReassessmentError(Exception):
    """Reassessment failed or produced an ungrounded response."""


class TransientRequirementReassessmentError(RequirementReassessmentError):
    """The caller may retry a temporary provider failure."""

    def __init__(
        self, status_code: int | None = None, retry_after: int | None = None
    ) -> None:
        super().__init__("Gemini temporarily unavailable.")
        self.status_code = status_code
        self.retry_after = retry_after


def _build_batches(
    document_id: UUID, requirements: list[dict]
) -> list[tuple[str, list[dict]]]:
    """Preflight the entire document before sending any complete groups."""
    batches = []
    batch = []
    prompt = ""
    seen_ids = set()
    seen_codes = set()

    def render(items: list[dict]) -> str:
        return build_requirement_reassessment_user_prompt(
            document_id=document_id, requirements=items
        )

    budget = MAX_BATCH_CHARACTERS - len(REQUIREMENT_REASSESSMENT_SYSTEM_PROMPT)
    for item in requirements:
        uid = UUID(str(item["requirement_uuid"]))
        code = item["requirement_id"]
        if uid in seen_ids or code in seen_codes:
            raise RequirementReassessmentError("Duplicate input requirement.")
        seen_ids.add(uid)
        seen_codes.add(code)

        candidate = batch + [item]
        text = render(candidate)
        if batch and (len(candidate) > MAX_BATCH_REQUIREMENTS or len(text) > budget):
            batches.append((prompt, batch))
            candidate = [item]
            text = render(candidate)
        if len(text) > budget:
            raise RequirementReassessmentError("Requirement exceeds the input budget.")
        batch, prompt = candidate, text

    if batch:
        batches.append((prompt, batch))
    return batches


def _validate_references(item: dict, assessment: RequirementAssessment) -> None:
    questions = {UUID(str(q["question_id"])) for q in item["questions"]}
    evidence = {UUID(str(e["evidence_id"])) for e in item["evidence"]}
    answers = {
        UUID(str(a["answer_id"])): (UUID(str(q["question_id"])), a["source"])
        for q in item["questions"]
        for a in q["answers"]
    }
    cited_evidence = set(assessment.evidence_ids)
    if (
        assessment.requirement_id != item["requirement_id"]
        or assessment.original_description != item["description"]
        or set(assessment.clarification_question_ids) != questions
        or not cited_evidence <= evidence
        or (evidence and not cited_evidence)
    ):
        raise RequirementReassessmentError("Invalid requirement or evidence references.")

    cited_answers = set()
    for ref in assessment.supporting_answers:
        if answers.get(ref.answer_id) != (ref.question_id, ref.source):
            raise RequirementReassessmentError("Invalid supporting answer reference.")
        cited_answers.add(ref.answer_id)

    if assessment.assessment_status == "partially_resolved" and not cited_answers:
        raise RequirementReassessmentError(
            "Partial resolution requires a supporting clarification answer."
        )

    for conflict in assessment.conflicts:
        if (
            not (conflict.answer_ids or conflict.evidence_ids)
            or not set(conflict.answer_ids) <= cited_answers
            or not set(conflict.evidence_ids) <= cited_evidence
        ):
            raise RequirementReassessmentError("Invalid conflict references.")


def _retry_delay(error: APIError) -> int | None:
    """Read numeric Retry-After or Google RetryInfo without logging the payload."""
    headers = getattr(error.response, "headers", {})
    hints = [headers.get("Retry-After")]
    if isinstance(error.details, dict):
        details = error.details.get("error", error.details)
        if isinstance(details, dict) and isinstance(details.get("details"), list):
            hints.extend(
                item.get("retryDelay") for item in details["details"]
                if isinstance(item, dict)
            )
    return max(
        (math.ceil(float(value.removesuffix("s"))) for value in hints
         if isinstance(value, str) and re.fullmatch(r"[0-9]{1,9}(?:[.][0-9]+)?s?", value)),
        default=None,
    )


def _generate_batch(
    client: genai.Client, model_name: str, prompt: str, batch_number: int
) -> str | None:
    """Retry only this batch. Disable SDK retries so attempt limits cannot multiply."""
    # Flash 3.8 can take over 90 seconds on a single structured-output batch.
    flash_38 = model_name.removeprefix("models/") == "gemini-3.8-flash"
    timeout_ms = FLASH_38_TIMEOUT_MS if flash_38 else REQUEST_TIMEOUT_MS
    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = monotonic()
        code = hint = None
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=REQUIREMENT_REASSESSMENT_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_json_schema=RequirementReassessmentResult.model_json_schema(),
                    temperature=0.1,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                    thinking_config=types.ThinkingConfig(thinking_level="LOW") if flash_38 else None,
                    http_options=types.HttpOptions(
                        timeout=timeout_ms,
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                ),
            )
            return response.text
        except APIError as exc:
            code = exc.code
            if code not in (408, 429) and not 500 <= code < 600:
                raise RequirementReassessmentError("Gemini rejected reassessment.") from None
            hint = _retry_delay(exc)
            reason = "provider"
        except (TimeoutError, TimeoutException, NetworkError, RemoteProtocolError) as exc:
            reason = type(exc).__name__
        except Exception:
            raise RequirementReassessmentError("Gemini reassessment failed.") from None

        delay = max(hint or 0, 2 ** attempt + uniform(0, 1))
        elapsed = monotonic() - started
        # Do not repeat an already long-running request after its full deadline.
        retry = attempt < MAX_ATTEMPTS and delay <= MAX_RETRY_WAIT and elapsed < 0.9 * timeout_ms / 1000
        logger.warning(
            "Gemini reassessment model=%s batch=%d attempt=%d reason=%s status=%s "
            "elapsed=%.2fs input_chars=%d retry_in=%.2fs",
            model_name, batch_number, attempt, reason, code, elapsed,
            len(prompt), delay if retry else 0,
        )
        if not retry:
            raise TransientRequirementReassessmentError(code, hint) from None
        sleep(delay)


def _assess_batch(
    client: genai.Client, document_id: UUID, prompt: str, batch: list[dict],
    model_name: str, batch_number: int,
) -> list[RequirementAssessment]:
    text = _generate_batch(client, model_name, prompt, batch_number)

    if not isinstance(text, str) or not text.strip():
        raise RequirementReassessmentError("Gemini returned an empty response.")
    try:
        result = RequirementReassessmentResult.model_validate_json(text, strict=True)
    except ValueError:
        raise RequirementReassessmentError("Invalid Gemini reassessment response.") from None

    by_id = {a.requirement_uuid: a for a in result.assessments}
    expected = [UUID(str(item["requirement_uuid"])) for item in batch]
    if result.document_id != document_id or set(by_id) != set(expected):
        raise RequirementReassessmentError("Gemini returned a different requirement set.")
    for item, uid in zip(batch, expected):
        _validate_references(item, by_id[uid])
    return [by_id[uid] for uid in expected]


def reassess_requirements(
    document_id: UUID, requirements: list[dict], *, model_name: str | None = None
) -> RequirementReassessmentResult:
    """Assess normalized Phase 2 context in input order, or fail the whole call."""
    assessments: list[RequirementAssessment] = []
    try:
        batches = _build_batches(document_id, requirements)
    except (ValueError, TypeError, KeyError):
        raise RequirementReassessmentError("Invalid reassessment context.") from None

    if batches:
        try:
            client = get_gemini_client()
            model_name = model_name or get_gemini_model()
        except Exception:
            raise RequirementReassessmentError("Cannot initialize Gemini client.") from None
        for number, (prompt, batch) in enumerate(batches, start=1):
            try:
                assessments.extend(
                    _assess_batch(client, document_id, prompt, batch, model_name, number)
                )
            except (ValueError, TypeError, KeyError):
                raise RequirementReassessmentError("Invalid reassessment context.") from None

    counts = Counter(a.assessment_status for a in assessments)
    return RequirementReassessmentResult(
        document_id=document_id,
        total_requirements_assessed=len(assessments),
        summary=AssessmentSummary(**{s: counts[s] for s in get_args(AssessmentStatus)}),
        assessments=assessments,
    )


def reassessment_fallback(model_name: str, error: TransientRequirementReassessmentError) -> str | None:
    """Select one alternate model only for outages, never for quota or invalid input."""
    fallback = get_settings().GEMINI_REASSESSMENT_FALLBACK_MODEL.strip()
    if (
        not fallback
        or fallback == model_name
        or error.status_code == 429
        or error.retry_after
    ):
        return None
    logger.warning(
        "Gemini reassessment switching model=%s fallback=%s after status=%s",
        model_name, fallback, error.status_code,
    )
    return fallback
