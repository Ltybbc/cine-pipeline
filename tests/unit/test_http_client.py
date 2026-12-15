"""Unit tests for loopback-safe HTTP client helper (`trust_env=False` for localhost)."""

from __future__ import annotations

import pytest

from cine_pipeline.http_client import is_local_service_url, is_loopback_url, make_http_client


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.0.0.1:11434/v1", True),
        ("http://localhost:11434/api/tags", True),
        ("http://[::1]:11434/v1", True),
        ("http://127.0.1.1:8080/health", True),
        ("https://api.openai.com/v1/audio/transcriptions", False),
        ("https://generativelanguage.googleapis.com/v1beta", False),
        ("http://192.168.1.50:11434/v1", False),
        ("not-a-url", False),
    ],
)
def test_is_loopback_url(url: str, expected: bool) -> None:
    assert is_loopback_url(url) is expected


def test_make_http_client_sets_trust_env_false_for_loopback() -> None:
    for local_url in (
        "http://127.0.0.1:11434/v1",
        "http://localhost:8765/healthz",
        "http://[::1]:11434/api/tags",
    ):
        with make_http_client(local_url, timeout=5.0) as client:
            assert client._trust_env is False


def test_make_http_client_keeps_trust_env_true_for_external_urls() -> None:
    with make_http_client("https://api.openai.com/v1", timeout=5.0) as client:
        assert client._trust_env is True


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.0.0.1:11434/v1", True),
        ("http://localhost:11434/v1", True),
        ("http://host.docker.internal:11434/v1", True),
        ("http://ollama:11434/v1", True),
        ("https://api.openai.com/v1", False),
    ],
)
def test_is_local_service_url_and_proxy_bypass_for_docker_hosts(url: str, expected: bool) -> None:
    assert is_local_service_url(url) is expected
    with make_http_client(url, timeout=5.0) as client:
        assert client._trust_env is (not expected)
