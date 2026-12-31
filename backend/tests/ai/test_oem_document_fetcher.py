import socket
from types import SimpleNamespace

import pytest

from app.ai.services.web_search import document_fetcher as fetcher


def _dns_result(ip: str):
    return [
        (
            socket.AF_INET,
            socket.SOCK_STREAM,
            6,
            "",
            (ip, 443),
        )
    ]


def test_rejects_private_ip_resolution(monkeypatch):
    monkeypatch.setattr(
        fetcher.socket,
        "getaddrinfo",
        lambda *args, **kwargs: _dns_result("192.168.1.10"),
    )

    with pytest.raises(fetcher.UnsafeDocumentURL):
        fetcher._validate_public_hostname("oem.example.com")


def test_rejects_loopback_ip_resolution(monkeypatch):
    monkeypatch.setattr(
        fetcher.socket,
        "getaddrinfo",
        lambda *args, **kwargs: _dns_result("127.0.0.1"),
    )

    with pytest.raises(fetcher.UnsafeDocumentURL):
        fetcher._validate_public_hostname("oem.example.com")


def test_rejects_ip_literal():
    with pytest.raises(fetcher.UnsafeDocumentURL):
        fetcher._validate_public_hostname("127.0.0.1")


def test_rejects_non_https_url():
    with pytest.raises(fetcher.UnsafeDocumentURL):
        fetcher._validate_url("http://example.com/document.pdf")


def test_rejects_url_with_credentials():
    with pytest.raises(fetcher.UnsafeDocumentURL):
        fetcher._validate_url(
            "https://user:password@example.com/document.pdf"
        )


def test_rejects_non_standard_port():
    with pytest.raises(fetcher.UnsafeDocumentURL):
        fetcher._validate_url("https://example.com:8443/document.pdf")


def test_rejects_unapproved_domain():
    with pytest.raises(fetcher.UnsafeDocumentURL):
        fetcher._validate_allowed_domain(
            "malicious-example.com",
            {"example.com"},
        )


def test_accepts_approved_subdomain():
    fetcher._validate_allowed_domain(
        "downloads.example.com",
        {"example.com"},
    )


def test_rejects_lookalike_domain():
    with pytest.raises(fetcher.UnsafeDocumentURL):
        fetcher._validate_allowed_domain(
            "example.com.malicious.org",
            {"example.com"},
        )


def test_accepts_valid_pdf_signature():
    fetcher._validate_content(
        b"%PDF-1.7 test",
        "application/pdf",
        ".pdf",
    )


def test_rejects_invalid_pdf_signature():
    with pytest.raises(fetcher.DocumentFetchError):
        fetcher._validate_content(
            b"not a pdf",
            "application/pdf",
            ".pdf",
        )


def test_rejects_unsupported_content_type():
    with pytest.raises(fetcher.DocumentFetchError):
        fetcher._validate_content(
            b"test",
            "text/html",
            ".pdf",
        )


def test_rejects_content_type_extension_mismatch():
    with pytest.raises(fetcher.DocumentFetchError):
        fetcher._validate_content(
            b"%PDF-1.7 test",
            "application/pdf",
            ".docx",
        )


def test_rejects_oversized_content_length():
    class FakeResponse:
        headers = {
            "content-length": str(fetcher.MAX_DOWNLOAD_BYTES + 1)
        }

    with pytest.raises(fetcher.DocumentFetchError):
        fetcher._read_bounded_response(FakeResponse())


def test_rejects_empty_response():
    class FakeResponse:
        headers = {}

        def iter_bytes(self, chunk_size):
            return iter(())

    with pytest.raises(fetcher.DocumentFetchError):
        fetcher._read_bounded_response(FakeResponse())


def test_rejects_oversized_stream():
    class FakeResponse:
        headers = {}

        def iter_bytes(self, chunk_size):
            yield b"x" * fetcher.MAX_DOWNLOAD_BYTES
            yield b"x"

    with pytest.raises(fetcher.DocumentFetchError):
        fetcher._read_bounded_response(FakeResponse())


def test_rejects_redirect_to_unapproved_domain(monkeypatch):
    monkeypatch.setattr(
        fetcher,
        "get_settings",
        lambda: SimpleNamespace(TAVILY_SEARCH_TIMEOUT_SECONDS=5.0),
    )
    monkeypatch.setattr(
        fetcher.socket,
        "getaddrinfo",
        lambda *args, **kwargs: _dns_result("93.184.216.34"),
    )

    class FakeResponse:
        status_code = 302
        headers = {"location": "https://malicious.example/document.pdf"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def stream(self, *args, **kwargs):
            return FakeResponse()

    monkeypatch.setattr(
        fetcher.httpx,
        "Client",
        lambda **kwargs: FakeClient(),
    )

    with pytest.raises(fetcher.UnsafeDocumentURL):
        fetcher.fetch_and_extract_oem_document(
            "https://docs.example.com/document.pdf",
            {"example.com"},
        )
