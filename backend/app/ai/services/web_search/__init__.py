"""Web search providers and shared result types."""

from app.ai.services.web_search.base import (
    WebSearchConfigurationError,
    WebSearchProvider,
    WebSearchProviderError,
    WebSearchResult,
)

__all__ = [
    "WebSearchConfigurationError",
    "WebSearchProvider",
    "WebSearchProviderError",
    "WebSearchResult",
]
