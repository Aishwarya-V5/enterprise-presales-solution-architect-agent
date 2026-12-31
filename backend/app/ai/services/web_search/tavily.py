"""Tavily implementation of the web search provider."""

import logging
from datetime import datetime, timezone
from ipaddress import ip_address
from urllib.parse import urlparse

import httpx

from app.ai.services.web_search.base import (
    WebSearchConfigurationError,
    WebSearchProvider,
    WebSearchProviderError,
    WebSearchResult,
)
from app.core.config import get_settings


logger = logging.getLogger(__name__)

MAX_QUERY_LENGTH = 2000
MAX_CONTENT_LENGTH = 20_000


class TavilySearchProvider(WebSearchProvider):
    """Search adapter using the Tavily Search API."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def search(
        self,
        query: str,
        *,
        allowed_domains: list[str] | None = None,
        max_results: int = 10,
    ) -> list[WebSearchResult]:
        """Execute a bounded Tavily search."""

        if not self.settings.TAVILY_API_KEY:
            raise WebSearchConfigurationError(
                "Tavily API key is not configured."
            )

        normalized_query = query.strip()

        if not normalized_query or len(normalized_query) > MAX_QUERY_LENGTH:
            raise ValueError("Invalid web search query.")

        if not 1 <= max_results <= self.settings.TAVILY_MAX_RESULTS:
            raise ValueError("Invalid web search result limit.")

        domains = self._validate_domains(allowed_domains)

        payload = {
            "query": normalized_query,
            "max_results": max_results,
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
        }

        if domains:
            payload["include_domains"] = domains

        headers = {
            "Authorization": (
                "Bearer "
                + self.settings.TAVILY_API_KEY.get_secret_value()
            ),
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(
                timeout=self.settings.TAVILY_SEARCH_TIMEOUT_SECONDS,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                response = client.post(
                    self.settings.TAVILY_BASE_URL,
                    json=payload,
                    headers=headers,
                )

                response.raise_for_status()

                if len(response.content) > 2_000_000:
                    raise WebSearchProviderError(
                        "Search provider response exceeds the size limit."
                    )

                data = response.json()

        except httpx.TimeoutException:
            raise WebSearchProviderError(
                "Web search provider timed out."
            ) from None

        except httpx.HTTPStatusError as exc:
            logger.warning(
                "Tavily search failed status=%s",
                exc.response.status_code,
            )
            raise WebSearchProviderError(
                "Web search provider rejected the request."
            ) from None

        except (httpx.RequestError, ValueError):
            raise WebSearchProviderError(
                "Web search provider request failed."
            ) from None

        return self._normalize_results(data)

    @staticmethod
    def _validate_domains(
        domains: list[str] | None,
    ) -> list[str] | None:
        """Accept only valid DNS domain names."""

        if domains is None:
            return None

        if len(domains) > 20:
            raise ValueError("Too many allowed search domains.")

        normalized = []

        for domain in domains:
            value = domain.strip().lower()

            if (
                not value
                or len(value) > 253
                or value.startswith(".")
                or value.endswith(".")
                or "/" in value
                or ":" in value
                or "@" in value
                or ".." in value
            ):
                raise ValueError("Invalid search domain.")

            labels = value.split(".")

            if any(
                not label
                or len(label) > 63
                or not label[0].isalnum()
                or not label[-1].isalnum()
                or not all(
                    character.isalnum() or character == "-"
                    for character in label
                )
                for label in labels
            ):
                raise ValueError("Invalid search domain.")

            normalized.append(value)

        return list(dict.fromkeys(normalized))

    @staticmethod
    def _normalize_results(data: dict) -> list[WebSearchResult]:
        """Validate and normalize provider results."""

        if not isinstance(data, dict):
            raise WebSearchProviderError(
                "Invalid search provider response."
            )

        raw_results = data.get("results")

        if not isinstance(raw_results, list):
            raise WebSearchProviderError(
                "Invalid search provider response."
            )

        retrieved_at = datetime.now(timezone.utc)
        normalized = []

        for item in raw_results:
            if not isinstance(item, dict):
                continue

            title = item.get("title")
            url = item.get("url")
            content = item.get("content", "")

            if not all(
                isinstance(value, str) and value.strip()
                for value in (title, url)
            ):
                continue

            parsed = urlparse(url)
            hostname = parsed.hostname

            try:
                port = parsed.port
            except ValueError:
                continue

            if not hostname:
                continue

            try:
                address = ip_address(hostname)
            except ValueError:
                address = None

            if (
                address is not None
                and not address.is_global
            ) or hostname.lower() == "localhost" or hostname.lower().endswith(
                ".localhost"
            ):
                continue

            if (
                parsed.scheme != "https"
                or parsed.username
                or parsed.password
                or port not in (None, 443)
            ):
                continue

            if not isinstance(content, str):
                content = ""

            score = item.get("score")

            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not 0 <= score <= 1
            ):
                score = None
            else:
                score = float(score)

            normalized.append(
                WebSearchResult(
                    title=title[:500],
                    url=url,
                    content=content[:MAX_CONTENT_LENGTH],
                    score=score,
                    published_at=None,
                    retrieved_at=retrieved_at,
                )
            )

        return normalized
