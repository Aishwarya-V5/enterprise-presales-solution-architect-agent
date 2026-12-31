"""DNS-pinned HTTP transport for secure external document retrieval."""

from __future__ import annotations

import ipaddress
import logging
import socket
from typing import Iterable

import httpcore
import httpx
from httpcore._backends.sync import SyncBackend


logger = logging.getLogger(__name__)


class UnsafeDestinationError(httpcore.ConnectError):
    """Raised when a destination resolves to an unsafe IP address."""


class DNSPinnedSyncBackend(SyncBackend):
    """Connect directly to validated DNS results.

    The original hostname remains in the HTTP request URL, allowing
    HTTPCore to retain normal TLS SNI and certificate verification.
    """

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[tuple] | None = None,
    ):
        try:
            literal_ip = ipaddress.ip_address(host)
        except ValueError:
            literal_ip = None

        if literal_ip is not None:
            raise UnsafeDestinationError(
                "IP-literal destinations are not permitted."
            )

        try:
            resolved = socket.getaddrinfo(
                host,
                port,
                type=socket.SOCK_STREAM,
            )
        except socket.gaierror as exc:
            raise httpcore.ConnectError(
                "Destination hostname could not be resolved."
            ) from exc

        if not resolved:
            raise httpcore.ConnectError(
                "Destination hostname returned no addresses."
            )

        addresses: list[tuple] = []
        seen: set[tuple] = set()

        for family, socktype, proto, canonname, sockaddr in resolved:
            try:
                ip = ipaddress.ip_address(sockaddr[0])
            except ValueError as exc:
                raise UnsafeDestinationError(
                    "DNS returned an invalid IP address."
                ) from exc

            if not ip.is_global:
                raise UnsafeDestinationError(
                    "Destination resolves to a non-public IP address."
                )

            key = (family, ip.compressed, port)

            if key not in seen:
                seen.add(key)
                addresses.append(
                    (
                        family,
                        socktype,
                        proto,
                        canonname,
                        sockaddr,
                    )
                )

        if not addresses:
            raise httpcore.ConnectError(
                "Destination has no permitted addresses."
            )

        last_error: Exception | None = None

        for family, socktype, proto, canonname, sockaddr in addresses:
            validated_ip = sockaddr[0]

            try:
                return super().connect_tcp(
                    host=validated_ip,
                    port=port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except httpcore.ConnectTimeout:
                raise
            except httpcore.ConnectError as exc:
                last_error = exc
                continue

        raise httpcore.ConnectError(
            "Could not connect to any validated destination IP."
        ) from last_error


class DNSPinnedHTTPTransport(httpx.HTTPTransport):
    """HTTPX transport using connection-time DNS validation."""

    def __init__(self, **kwargs):
        if kwargs.get("proxy") is not None:
            raise ValueError(
                "DNS-pinned transport does not support HTTP proxies."
            )

        kwargs.setdefault("trust_env", False)

        super().__init__(**kwargs)

        # HTTPX 0.29.0 / HTTPCore 1.0.9 compatibility boundary.
        self._pool._network_backend = DNSPinnedSyncBackend()

        logger.debug("DNS-pinned HTTP transport initialized.")
