"""Generate structured OEM product discovery candidates using Gemini."""

import logging
from random import uniform
from time import monotonic, sleep
from typing import Any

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
from app.ai.prompts.oem_discovery import (
    OEM_DISCOVERY_SYSTEM_PROMPT,
    build_oem_discovery_prompt,
)
from app.schemas.oem_discovery import (
    OEMDiscoveryOutput,
)


logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
REQUEST_TIMEOUT_MS = 120_000
MAX_RETRY_WAIT = 30
MAX_INPUT_CHARACTERS = 250_000
MAX_OUTPUT_TOKENS = 16_384
MAX_OUTPUT_CHARACTERS = 500_000


class OEMDiscoveryGenerationError(Exception):
    """OEM discovery generation failed or returned invalid output."""


class TransientOEMDiscoveryError(OEMDiscoveryGenerationError):
    """A temporary provider failure occurred; the caller may retry."""

    def __init__(
        self,
        status_code: int | None = None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__("Gemini is temporarily unavailable.")
        self.status_code = status_code
        self.retry_after = retry_after


def _build_prompt(
    *,
    requirement_context: dict[str, Any],
    retrieved_sources: list[dict[str, Any]],
    additional_search_terms: list[str] | None,
    preferred_categories: list[str] | None,
) -> str:
    """Build and enforce the input budget before calling Gemini."""

    try:
        prompt = build_oem_discovery_prompt(
            requirement_context=requirement_context,
            retrieved_sources=retrieved_sources,
            additional_search_terms=additional_search_terms,
            preferred_categories=preferred_categories,
        )
    except (TypeError, ValueError, KeyError):
        raise OEMDiscoveryGenerationError(
            "Invalid OEM discovery context."
        ) from None

    total_characters = (
        len(OEM_DISCOVERY_SYSTEM_PROMPT) + len(prompt)
    )

    if total_characters > MAX_INPUT_CHARACTERS:
        raise OEMDiscoveryGenerationError(
            "OEM discovery context exceeds the input limit."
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
                    system_instruction=OEM_DISCOVERY_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_json_schema=OEMDiscoveryOutput.model_json_schema(),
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
                raise OEMDiscoveryGenerationError(
                    "Gemini returned an empty OEM discovery result."
                )

            if len(response.text) > MAX_OUTPUT_CHARACTERS:
                raise OEMDiscoveryGenerationError(
                    "Gemini OEM discovery output exceeds the output limit."
                )

            return response.text

        except OEMDiscoveryGenerationError:
            raise

        except APIError as exc:
            status_code = exc.code

            if (
                status_code not in (408, 429)
                and not 500 <= status_code < 600
            ):
                raise OEMDiscoveryGenerationError(
                    "Gemini rejected OEM discovery generation."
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
            raise OEMDiscoveryGenerationError(
                "OEM discovery generation failed."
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
            "Gemini OEM discovery model=%s attempt=%d "
            "reason=%s status=%s elapsed=%.2fs retry_in=%.2fs",
            model_name,
            attempt,
            reason,
            status_code,
            elapsed,
            delay if should_retry else 0,
        )

        if not should_retry:
            raise TransientOEMDiscoveryError(
                status_code,
                retry_hint,
            ) from None

        sleep(delay)

    raise TransientOEMDiscoveryError()


def _validate_source_provenance(
    output: OEMDiscoveryOutput,
    retrieved_sources: list[dict[str, Any]],
) -> None:
    """Reject candidate and mapping URLs absent from retrieved evidence."""

    allowed_urls = {
        str(source.get("source_url") or source.get("url")).rstrip("/")
        for source in retrieved_sources
        if source.get("source_url") or source.get("url")
    }

    for candidate in output.candidates:
        candidate_urls = {
            str(url).rstrip("/")
            for url in candidate.source_urls
        }

        if not candidate_urls.issubset(allowed_urls):
            raise OEMDiscoveryGenerationError(
                "OEM discovery output contains unverified source URLs."
            )

        for mapping in candidate.requirement_mappings:
            mapping_urls = {
                str(url).rstrip("/")
                for url in mapping.source_urls
            }

            if not mapping_urls.issubset(allowed_urls):
                raise OEMDiscoveryGenerationError(
                    "OEM requirement mapping contains unverified source URLs."
                )


def generate_oem_discovery_candidate(
    *,
    requirement_context: dict[str, Any],
    retrieved_sources: list[dict[str, Any]],
    additional_search_terms: list[str] | None = None,
    preferred_categories: list[str] | None = None,
    model_name: str | None = None,
) -> OEMDiscoveryOutput:
    """
    Generate a schema-valid OEM discovery candidate.

    This function does not establish technical truth. Deterministic
    evidence and requirement validation must happen in the workflow.
    """

    prompt = _build_prompt(
        requirement_context=requirement_context,
        retrieved_sources=retrieved_sources,
        additional_search_terms=additional_search_terms,
        preferred_categories=preferred_categories,
    )

    try:
        client = get_gemini_client()
        selected_model = model_name or get_gemini_model()
    except Exception:
        raise OEMDiscoveryGenerationError(
            "Cannot initialize Gemini client."
        ) from None

    response_text = _generate(
        client,
        selected_model,
        prompt,
    )

    try:
        output = OEMDiscoveryOutput.model_validate_json(
            response_text,
            strict=True,
        )
    except (ValidationError, ValueError, TypeError):
        raise OEMDiscoveryGenerationError(
            "Gemini returned an invalid OEM discovery result."
        ) from None

    _validate_source_provenance(
        output,
        retrieved_sources,
    )

    return output
