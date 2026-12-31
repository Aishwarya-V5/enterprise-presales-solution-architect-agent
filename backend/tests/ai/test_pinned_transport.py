import socket

import httpcore
import pytest

from httpcore._backends.sync import SyncBackend

from app.ai.services.web_search.pinned_transport import (
    DNSPinnedHTTPTransport,
    DNSPinnedSyncBackend,
    UnsafeDestinationError,
)


def _dns_result(ip: str):
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    return [
        (
            family,
            socket.SOCK_STREAM,
            socket.IPPROTO_TCP,
            "",
            (ip, 443),
        )
    ]


def test_connects_using_validated_public_ip(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: _dns_result("93.184.216.34"),
    )

    captured = {}

    def fake_connect(self, **kwargs):
        captured.update(kwargs)
        return "connected"

    monkeypatch.setattr(SyncBackend, "connect_tcp", fake_connect)

    backend = DNSPinnedSyncBackend()

    result = backend.connect_tcp(
        host="docs.example.com",
        port=443,
        timeout=10,
    )

    assert result == "connected"
    assert captured["host"] == "93.184.216.34"
    assert captured["port"] == 443


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "10.0.0.5",
        "172.16.0.1",
        "192.168.1.10",
        "169.254.169.254",
        "::1",
        "fc00::1",
        "fe80::1",
    ],
)
def test_rejects_non_public_addresses(monkeypatch, ip):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: _dns_result(ip),
    )

    backend = DNSPinnedSyncBackend()

    with pytest.raises(UnsafeDestinationError):
        backend.connect_tcp("docs.example.com", 443)


def test_rejects_mixed_public_and_private_dns(monkeypatch):
    results = (
        _dns_result("93.184.216.34")
        + _dns_result("127.0.0.1")
    )

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: results,
    )

    backend = DNSPinnedSyncBackend()

    with pytest.raises(UnsafeDestinationError):
        backend.connect_tcp("docs.example.com", 443)


def test_rejects_ip_literal_destination():
    backend = DNSPinnedSyncBackend()

    with pytest.raises(UnsafeDestinationError):
        backend.connect_tcp("127.0.0.1", 443)


def test_rejects_unresolvable_hostname(monkeypatch):
    def fail_resolution(*args, **kwargs):
        raise socket.gaierror("DNS lookup failed")

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        fail_resolution,
    )

    backend = DNSPinnedSyncBackend()

    with pytest.raises(httpcore.ConnectError):
        backend.connect_tcp("docs.example.com", 443)


def test_transport_installs_pinned_backend():
    transport = DNSPinnedHTTPTransport(
        verify=True,
        trust_env=False,
    )

    try:
        assert isinstance(
            transport._pool._network_backend,
            DNSPinnedSyncBackend,
        )
    finally:
        transport.close()


def test_transport_rejects_proxy():
    with pytest.raises(ValueError):
        DNSPinnedHTTPTransport(
            proxy="http://127.0.0.1:8080",
        )
