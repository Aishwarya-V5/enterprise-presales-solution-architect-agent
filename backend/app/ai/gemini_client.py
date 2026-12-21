
from functools import lru_cache
import math
import re

from google import genai
from google.genai.errors import APIError

from app.core.config import get_settings


class GeminiConfigurationError(Exception):
    """Raised when Gemini is not configured."""


@lru_cache(maxsize=1)
def get_gemini_client() -> genai.Client:
    """Create and cache the Gemini API client."""

    settings = get_settings()

    if not settings.GEMINI_API_KEY:
        raise GeminiConfigurationError(
            "GEMINI_API_KEY is not configured."
        )

    return genai.Client(
        api_key=settings.GEMINI_API_KEY.get_secret_value()
    )


def get_gemini_model() -> str:
    """Return the configured Gemini model identifier."""

    return get_settings().GEMINI_MODEL


def retry_delay(error: APIError) -> int | None:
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
