
"""Generate structured solution-design candidates using Gemini."""

import logging
from random import uniform
from time import monotonic, sleep
from typing import Any
from uuid import UUID

from google import genai
from google.genai import types
from google.genai.errors import APIError
from httpx import NetworkError, RemoteProtocolError, TimeoutException
from pydantic import ValidationError

from app.ai.gemini_client import (
    get_gemini_client,
    get_gemini_model,
    retry_delay,
)
from app.ai.prompts.solution_design import (
    SOLUTION_DESIGN_SYSTEM_PROMPT,
    build_solution_design_user_prompt,
)
from app.ai.services.solution_design_validator import (
    SolutionDesignValidationError,
    validate_solution_design,
)
from app.schemas.requirement_baseline import RequirementBaselineSnapshot
from app.schemas.solution_design import SolutionDesignOutput


logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
REQUEST_TIMEOUT_MS = 120_000
MAX_RETRY_WAIT = 30
MAX_INPUT_CHARACTERS = 150_000
MAX_OUTPUT_TOKENS = 16_384


class SolutionDesignGenerationError(Exception):
    """Solution design generation failed or returned invalid output."""


class TransientSolutionDesignError(SolutionDesignGenerationError):
    """A temporary provider failure occurred; the caller may retry."""

    def __init__(
        self,
        status_code: int | None = None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__("Gemini is temporarily unavailable.")
        self.status_code = status_code
        self.retry_after = retry_after


def validate_baseline_snapshot(
    baseline_snapshot: dict[str, Any],
) -> RequirementBaselineSnapshot:
    """Validate and normalize an immutable requirement baseline."""

    try:
        return RequirementBaselineSnapshot.model_validate(
            baseline_snapshot
        )
    except (ValidationError, ValueError, TypeError):
        raise SolutionDesignGenerationError(
            "Invalid requirement baseline snapshot."
        ) from None


def _build_prompt(
    *,
    baseline_id: UUID,
    baseline_version: int,
    baseline_snapshot: dict[str, Any],
    design_objectives: list[str] | None,
    additional_constraints: list[str] | None,
) -> str:
    """Build and enforce the input budget before calling Gemini."""

    try:
        prompt = build_solution_design_user_prompt(
            baseline_id=baseline_id,
            baseline_version=baseline_version,
            baseline_snapshot=baseline_snapshot,
            design_objectives=design_objectives,
            additional_constraints=additional_constraints,
        )
    except (TypeError, ValueError, KeyError):
        raise SolutionDesignGenerationError(
            "Invalid solution design context."
        ) from None

    total_characters = (
        len(SOLUTION_DESIGN_SYSTEM_PROMPT) + len(prompt)
    )

    if total_characters > MAX_INPUT_CHARACTERS:
        raise SolutionDesignGenerationError(
            "Solution design context exceeds the input limit."
        )

    return prompt


def _generate(
    client: genai.Client,
    model_name: str,
    prompt: str,
) -> str:
    """Generate structured JSON with bounded retries."""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = monotonic()
        status_code = None
        retry_hint = None

        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SOLUTION_DESIGN_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_json_schema=SolutionDesignOutput.model_json_schema(),
                    temperature=0.1,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                    http_options=types.HttpOptions(
                        timeout=REQUEST_TIMEOUT_MS,
                        retry_options=types.HttpRetryOptions(
                            attempts=1
                        ),
                    ),
                ),
            )

            if (
                not isinstance(response.text, str)
                or not response.text.strip()
            ):
                raise SolutionDesignGenerationError(
                    "Gemini returned an empty solution design."
                )

            return response.text

        except SolutionDesignGenerationError:
            raise

        except APIError as exc:
            status_code = exc.code

            if (
                status_code not in (408, 429)
                and not 500 <= status_code < 600
            ):
                raise SolutionDesignGenerationError(
                    "Gemini rejected solution design generation."
                ) from None

            retry_hint = retry_delay(exc)
            reason = "provider"

        except (
            TimeoutError,
            TimeoutException,
            NetworkError,
            RemoteProtocolError,
        ) as exc:
            reason = type(exc).__name__

        except Exception:
            raise SolutionDesignGenerationError(
                "Solution design generation failed."
            ) from None

        delay = max(
            retry_hint or 0,
            2**attempt + uniform(0, 1),
        )

        elapsed = monotonic() - started

        should_retry = (
            attempt < MAX_ATTEMPTS
            and delay <= MAX_RETRY_WAIT
            and elapsed < 0.9 * REQUEST_TIMEOUT_MS / 1000
        )

        logger.warning(
            "Gemini solution design model=%s attempt=%d "
            "reason=%s status=%s elapsed=%.2fs retry_in=%.2fs",
            model_name,
            attempt,
            reason,
            status_code,
            elapsed,
            delay if should_retry else 0,
        )

        if not should_retry:
            raise TransientSolutionDesignError(
                status_code,
                retry_hint,
            ) from None

        sleep(delay)

    raise TransientSolutionDesignError()


def generate_solution_design_candidate(
    *,
    baseline_id: UUID,
    baseline_version: int,
    baseline: RequirementBaselineSnapshot,
    design_objectives: list[str] | None = None,
    additional_constraints: list[str] | None = None,
    model_name: str | None = None,
) -> SolutionDesignOutput:
    """
    Generate a schema-valid design candidate.

    Deterministic baseline and evidence validation is intentionally
    performed by the calling workflow.
    """

    prompt = _build_prompt(
        baseline_id=baseline_id,
        baseline_version=baseline_version,
        baseline_snapshot=baseline.model_dump(mode="json"),
        design_objectives=design_objectives,
        additional_constraints=additional_constraints,
    )

    try:
        client = get_gemini_client()
        selected_model = model_name or get_gemini_model()
    except Exception:
        raise SolutionDesignGenerationError(
            "Cannot initialize Gemini client."
        ) from None

    response_text = _generate(
        client,
        selected_model,
        prompt,
    )

    try:
        return SolutionDesignOutput.model_validate_json(
            response_text,
            strict=True,
        )
    except (ValidationError, ValueError, TypeError):
        raise SolutionDesignGenerationError(
            "Gemini returned an invalid solution design."
        ) from None


def generate_solution_design(
    *,
    baseline_id: UUID,
    baseline_version: int,
    baseline_snapshot: dict[str, Any],
    design_objectives: list[str] | None = None,
    additional_constraints: list[str] | None = None,
    model_name: str | None = None,
) -> SolutionDesignOutput:
    """
    Generate a solution design and enforce deterministic validation.

    Compatibility entry point for callers that do not use LangGraph.
    """

    baseline = validate_baseline_snapshot(baseline_snapshot)

    candidate = generate_solution_design_candidate(
        baseline_id=baseline_id,
        baseline_version=baseline_version,
        baseline=baseline,
        design_objectives=design_objectives,
        additional_constraints=additional_constraints,
        model_name=model_name,
    )

    try:
        return validate_solution_design(
            design=candidate,
            baseline_id=baseline_id,
            baseline_version=baseline_version,
            baseline=baseline,
        )
    except SolutionDesignValidationError as exc:
        logger.warning(
            "Solution design validation failed baseline=%s reason=%s",
            baseline_id,
            str(exc),
        )
        raise SolutionDesignGenerationError(
            "Generated solution design failed deterministic validation."
        ) from None
