
from functools import lru_cache

from google import genai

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
