"""Tests for the Tavily web search provider."""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import httpx
import pytest

from app.ai.services.web_search.base import (
    WebSearchConfigurationError,
    WebSearchProviderError,
)
from app.ai.services.web_search.tavily import (
    TavilySearchProvider,
)


@pytest.fixture
def provider(monkeypatch):
    """Create a provider with deterministic test configuration."""

    settings = MagicMock()
    settings.TAVILY_API_KEY = MagicMock()
    settings.TAVILY_API_KEY.get_secret_value.return_value = "test-key"
    settings.TAVILY_BASE_URL = "https://api.tavily.com/search"
    settings.TAVILY_SEARCH_TIMEOUT_SECONDS = 20.0
    settings.TAVILY_MAX_RESULTS = 10

    monkeypatch.setattr(
        "app.ai.services.web_search.tavily.get_settings",
        lambda: settings,
    )

    return TavilySearchProvider()


def mock_response(payload, status_code=200):
    response = MagicMock()
    response.status_code = status_code
    response.content = b'{"results": []}'
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


def test_successful_search(provider, monkeypatch):
    """Normalize a valid Tavily response."""

    response = mock_response({
        "results": [
            {
                "title": "Official product documentation",
                "url": "https://www.veeam.com/documentation.html",
                "content": "Product documentation content.",
                "score": 0.95,
            }
        ]
    })

    post = MagicMock(return_value=response)

    monkeypatch.setattr(
        "app.ai.services.web_search.tavily.httpx.Client",
        lambda **kwargs: MagicMock(
            __enter__=lambda self: self,
            __exit__=lambda self, *args: None,
            post=post,
        ),
    )

    results = provider.search(
        "enterprise backup software",
        allowed_domains=["veeam.com"],
    )

    assert len(results) == 1
    assert results[0].title == "Official product documentation"
    assert results[0].score == 0.95
    assert results[0].url.startswith("https://")
    assert results[0].retrieved_at.tzinfo == timezone.utc

    payload = post.call_args.kwargs["json"]
    assert payload["include_domains"] == ["veeam.com"]


def test_missing_api_key_raises_configuration_error(
    provider,
    monkeypatch,
):
    provider.settings.TAVILY_API_KEY = None

    with pytest.raises(WebSearchConfigurationError):
        provider.search("backup software")


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        "x" * 2001,
    ],
)
def test_invalid_query_is_rejected(provider, query):
    with pytest.raises(ValueError):
        provider.search(query)


@pytest.mark.parametrize(
    "domain",
    [
        "",
        ".veeam.com",
        "veeam.com.",
        "https://veeam.com",
        "veeam.com/path",
        "veeam..com",
        "invalid domain.com",
    ],
)
def test_invalid_domains_are_rejected(provider, domain):
    with pytest.raises(ValueError):
        provider.search(
            "backup software",
            allowed_domains=[domain],
        )


@pytest.mark.parametrize(
    "domain",
    [
        "veeam.com",
        "commvault.com",
        "broadcom.com",
        "microsoft.com",
        "nutanix.com",
        "dell.com",
        "netapp.com",
        "hpe.com",
        "cisco.com",
        "fortinet.com",
        "veritas.com",
        "juniper.net",
        "arubanetworks.com",
        "paloaltonetworks.com",
        "checkpoint.com",
        "amazonaws.com",
        "google.com",
    ],
)
def test_official_oem_domains_are_accepted(provider, domain):
    results = provider._validate_domains([domain])

    assert results == [domain]


def test_max_results_is_bounded(provider):
    with pytest.raises(ValueError):
        provider.search(
            "backup software",
            max_results=11,
        )


def test_invalid_and_unsafe_urls_are_ignored(provider):
    data = {
        "results": [
            {
                "title": "HTTP result",
                "url": "http://example.com",
                "content": "Not HTTPS",
                "score": 0.8,
            },
            {
                "title": "Private address",
                "url": "https://127.0.0.1/internal",
                "content": "Private URL",
                "score": 0.9,
            },
            {
                "title": "Credential URL",
                "url": "https://user:pass@example.com",
                "content": "Credentials in URL",
                "score": 0.9,
            },
            {
                "title": "Valid result",
                "url": "https://example.com/docs",
                "content": "Valid documentation",
                "score": 0.9,
            },
        ]
    }

    results = provider._normalize_results(data)

    assert len(results) == 1
    assert results[0].title == "Valid result"


def test_invalid_provider_response_is_rejected(provider):
    with pytest.raises(WebSearchProviderError):
        provider._normalize_results({"unexpected": []})


def test_malformed_result_entries_are_ignored(provider):
    results = provider._normalize_results({
        "results": [
            None,
            {},
            {
                "title": "Valid",
                "url": "https://example.com",
                "content": "Documentation",
                "score": 1.5,
            },
        ]
    })

    assert len(results) == 1
    assert results[0].score is None


def test_http_timeout_is_handled(provider, monkeypatch):
    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def post(self, *args, **kwargs):
            raise httpx.TimeoutException("timeout")

    monkeypatch.setattr(
        "app.ai.services.web_search.tavily.httpx.Client",
        lambda **kwargs: FakeClient(),
    )

    with pytest.raises(
        WebSearchProviderError,
        match="timed out",
    ):
        provider.search("backup software")


def test_http_error_is_handled(provider, monkeypatch):
    response = httpx.Response(
        429,
        request=httpx.Request(
            "POST",
            "https://api.tavily.com/search",
        ),
    )

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def post(self, *args, **kwargs):
            return response

    monkeypatch.setattr(
        "app.ai.services.web_search.tavily.httpx.Client",
        lambda **kwargs: FakeClient(),
    )

    with pytest.raises(WebSearchProviderError):
        provider.search("backup software")


def test_empty_search_results(provider):
    results = provider._normalize_results({"results": []})

    assert results == []
