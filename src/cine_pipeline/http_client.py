"""Loopback-safe HTTP client factory for local services and optional external APIs."""

from __future__ import annotations

import ipaddress
from collections.abc import Mapping
from urllib.parse import urlparse

import httpx


def is_loopback_url(url: str) -> bool:
    """Return True when *url* targets a loopback host (`localhost`, `127.0.0.0/8`, `::1`)."""
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return False
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def make_http_client(
    base_url: str,
    *,
    timeout: float | httpx.Timeout = 30.0,
    headers: Mapping[str, str] | None = None,
) -> httpx.Client:
    """Create an `httpx.Client` with `trust_env=False` for loopback URLs."""
    trust_env = not is_loopback_url(base_url)
    return httpx.Client(
        timeout=timeout,
        trust_env=trust_env,
        headers=dict(headers) if headers is not None else None,
    )
