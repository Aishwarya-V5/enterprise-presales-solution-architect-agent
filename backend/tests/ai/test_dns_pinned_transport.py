import socket

import pytest
from httpcore._backends.sync import SyncBackend

from app.ai.services.web_search.pinned_transport import (
    DNSPinnedHTTPTransport,
    DNSPinnedSyncBackend,
    UnsafeDestinationError,
)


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


def test_backend_connects_to_validated_ip(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: _dns_result("93.184.216.34"),
    )
    connections = []

    def fake_connect(self, **kwargs):
        connections.append(kwargs)
        return "connected"

    monkeypatch.setattr(SyncBackend, "connect_tcp", fake_connect)

    result = DNSPinnedSyncBackend().connect_tcp(
        "docs.example.com",
        443,
    )

    assert result == "connected"
    assert connections[0]["host"] == "93.184.216.34"


def test_backend_rejects_mixed_public_and_private_answers(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: (
            _dns_result("93.184.216.34")
            + _dns_result("192.168.1.10")
        ),
    )

    with pytest.raises(UnsafeDestinationError):
        DNSPinnedSyncBackend().connect_tcp(
            "docs.example.com",
            443,
        )


def test_transport_rejects_proxy_configuration():
    with pytest.raises(ValueError, match="does not support HTTP proxies"):
        DNSPinnedHTTPTransport(proxy="http://proxy.example.com")


def test_transport_installs_dns_pinned_backend():
    transport = DNSPinnedHTTPTransport()

    try:
        assert isinstance(
            transport._pool._network_backend,
            DNSPinnedSyncBackend,
        )
    finally:
        transport.close()
