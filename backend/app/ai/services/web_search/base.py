"""Shared interfaces and types for web search providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime


class WebSearchConfigurationError(Exception):
    """A web search provider is not configured correctly."""


class WebSearchProviderError(Exception):
    """A web search provider request failed."""


@dataclass(frozen=True)
class WebSearchResult:
    """A normalized result returned by a web search provider."""

    title: str
    url: str
    content: str
    score: float | None
    published_at: datetime | None
    retrieved_at: datetime


class WebSearchProvider(ABC):
    """Interface implemented by web search providers."""

    @abstractmethod
    def search(
        self,
        query: str,
        *,
        allowed_domains: list[str] | None = None,
        max_results: int = 10,
    ) -> list[WebSearchResult]:
        """Search for relevant web content."""
