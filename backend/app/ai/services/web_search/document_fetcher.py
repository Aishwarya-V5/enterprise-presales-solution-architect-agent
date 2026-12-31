"""Securely retrieve and extract official OEM technical documents."""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import socket
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from app.core.config import get_settings
from app.ai.services.web_search.pinned_transport import (
    DNSPinnedHTTPTransport,
)
from app.ingestion.pipeline import parse_document
from app.ingestion.schemas import ParsedDocument


logger = logging.getLogger(__name__)

MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024
MAX_REDIRECTS = 3
CHUNK_SIZE = 64 * 1024

ALLOWED_CONTENT_TYPES = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
}

FILE_SIGNATURES = {
    ".pdf": (b"%PDF-",),
    ".docx": (b"PK\x03\x04",),
    ".xlsx": (b"PK\x03\x04",),
}


class DocumentFetchError(Exception):
    """Raised when an external document cannot be safely retrieved."""


class UnsafeDocumentURL(DocumentFetchError):
    """Raised when a document URL violates retrieval security policy."""


@dataclass(frozen=True)
class FetchedOEMDocument:
    source_url: str
    retrieved_at: datetime
    content_hash: str
    content_type: str
    file_size: int
    parsed_document: ParsedDocument


def _validate_public_hostname(hostname: str) -> None:
    """Reject IP literals and hostnames resolving to unsafe IP addresses."""

    if not hostname:
        raise UnsafeDocumentURL("Document URL has no hostname.")

    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        raise UnsafeDocumentURL("IP-literal document URLs are not permitted.")

    try:
        addresses = socket.getaddrinfo(
            hostname,
            443,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise UnsafeDocumentURL(
            "Document hostname could not be resolved."
        ) from exc

    if not addresses:
        raise UnsafeDocumentURL("Document hostname has no valid addresses.")

    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])

        if not ip.is_global:
            raise UnsafeDocumentURL(
                "Document hostname resolves to a non-public IP address."
            )


def _validate_url(url: str) -> str:
    """Validate HTTPS URLs before making outbound requests."""

    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise UnsafeDocumentURL("Invalid document URL.") from exc

    if (
        parsed.scheme.lower() != "https"
        or not hostname
        or parsed.username
        or parsed.password
        or port not in (None, 443)
        or parsed.fragment
    ):
        raise UnsafeDocumentURL(
            "Only valid HTTPS document URLs are permitted."
        )

    _validate_public_hostname(hostname)

    return url


def _validate_content(
    content: bytes,
    content_type: str,
    suffix: str,
) -> None:
    """Validate document MIME type and basic file signature."""

    expected_suffix = ALLOWED_CONTENT_TYPES.get(content_type)

    if expected_suffix is None or suffix != expected_suffix:
        raise DocumentFetchError("Unsupported document content type.")

    signatures = FILE_SIGNATURES[suffix]

    if not any(content.startswith(signature) for signature in signatures):
        raise DocumentFetchError("Downloaded file signature is invalid.")


def _validate_allowed_domain(hostname: str, allowed_domains: set[str]) -> None:
    """Require an exact approved OEM domain or its subdomain."""

    normalized = hostname.lower().rstrip(".")

    allowed = {
        domain.lower().strip().lstrip(".").rstrip(".")
        for domain in allowed_domains
        if domain.strip()
    }

    if not any(
        normalized == domain or normalized.endswith("." + domain)
        for domain in allowed
    ):
        raise UnsafeDocumentURL("Document host is not an approved OEM domain.")


def _read_bounded_response(response: httpx.Response) -> bytes:
    """Read a response without exceeding the configured size limit."""

    content_length = response.headers.get("content-length")

    if content_length:
        try:
            declared_size = int(content_length)
        except ValueError as exc:
            raise DocumentFetchError("Invalid Content-Length header.") from exc

        if declared_size < 0 or declared_size > MAX_DOWNLOAD_BYTES:
            raise DocumentFetchError(
                "Document exceeds the download size limit."
            )

    chunks: list[bytes] = []
    total_size = 0

    for chunk in response.iter_bytes(chunk_size=CHUNK_SIZE):
        total_size += len(chunk)

        if total_size > MAX_DOWNLOAD_BYTES:
            raise DocumentFetchError(
                "Document exceeds the download size limit."
            )

        chunks.append(chunk)

    if total_size == 0:
        raise DocumentFetchError("Downloaded document is empty.")

    return b"".join(chunks)


def fetch_and_extract_oem_document(
    source_url: str,
    allowed_domains: set[str],
) -> FetchedOEMDocument:
    """Download and parse a document from an approved OEM domain.

    Redirects are validated manually. The document is temporarily written
    to disk because the existing ingestion parsers accept filesystem paths.
    """

    settings = get_settings()
    current_url = source_url

    try:
        timeout = httpx.Timeout(
            settings.TAVILY_SEARCH_TIMEOUT_SECONDS,
            connect=10.0,
        )

        transport = DNSPinnedHTTPTransport(
            verify=True,
            trust_env=False,
        )

        with httpx.Client(
            transport=transport,
            timeout=timeout,
            follow_redirects=False,
            headers={
                "User-Agent": "EnterprisePresales-Agent/1.0",
                "Accept": (
                    "application/pdf,"
                    "application/vnd.openxmlformats-officedocument."
                    "wordprocessingml.document,"
                    "application/vnd.openxmlformats-officedocument."
                    "spreadsheetml.sheet"
                ),
            },
        ) as client:
            for redirect_count in range(MAX_REDIRECTS + 1):
                _validate_url(current_url)

                hostname = urlsplit(current_url).hostname

                if hostname is None:
                    raise UnsafeDocumentURL("Document URL has no hostname.")

                _validate_allowed_domain(hostname, allowed_domains)

                with client.stream("GET", current_url) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        if redirect_count >= MAX_REDIRECTS:
                            raise DocumentFetchError(
                                "Document redirect limit exceeded."
                            )

                        location = response.headers.get("location")

                        if not location:
                            raise DocumentFetchError(
                                "Redirect response has no destination."
                            )

                        current_url = str(
                            httpx.URL(current_url).join(location)
                        )
                        continue

                    response.raise_for_status()

                    content_type = (
                        response.headers.get("content-type", "")
                        .split(";", 1)[0]
                        .strip()
                        .lower()
                    )

                    suffix = ALLOWED_CONTENT_TYPES.get(content_type)

                    if suffix is None:
                        raise DocumentFetchError(
                            "Unsupported document content type."
                        )

                    content = _read_bounded_response(response)
                    _validate_content(content, content_type, suffix)

                    retrieved_at = datetime.now(timezone.utc)
                    content_hash = hashlib.sha256(content).hexdigest()

                    with tempfile.TemporaryDirectory(
                        prefix="oem-document-"
                    ) as temporary_directory:
                        file_path = Path(temporary_directory) / f"source{suffix}"

                        file_path.write_bytes(content)

                        parsed_document = parse_document(file_path)

                        if not parsed_document.blocks:
                            raise DocumentFetchError(
                                "OEM document contains no extractable content."
                            )

                    return FetchedOEMDocument(
                        source_url=source_url,
                        retrieved_at=retrieved_at,
                        content_hash=content_hash,
                        content_type=content_type,
                        file_size=len(content),
                        parsed_document=parsed_document,
                    )

        raise DocumentFetchError("Document retrieval did not complete.")

    except DocumentFetchError:
        raise
    except (httpx.HTTPError, OSError, ValueError) as exc:
        logger.warning(
            "OEM document retrieval failed: error_type=%s",
            type(exc).__name__,
        )
        raise DocumentFetchError(
            "Unable to retrieve or extract the OEM document."
        ) from exc
