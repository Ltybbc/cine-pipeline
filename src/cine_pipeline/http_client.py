"""Loopback-safe HTTP client factory for local services and optional external APIs."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping
from urllib.parse import urlparse

import httpx

LOCAL_SERVICE_HOSTNAMES: frozenset[str] = frozenset({"host.docker.internal", "ollama"})
_VERSIONED_OPENAI_PATH_RE = re.compile(r"/(?:v\d+(?:alpha|beta)?(?:/openai)?|openai)$")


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


def is_local_service_url(url: str) -> bool:
    """Return True for loopback or Docker-local hosts (`host.docker.internal`, `ollama`)."""
    if is_loopback_url(url):
        return True
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").strip().lower()
    return hostname in LOCAL_SERVICE_HOSTNAMES


def openai_endpoint_url(base_url: str, leaf: str) -> str:
    """Resolve an OpenAI-compatible *leaf* endpoint (e.g. `chat/completions`) from *base_url*."""
    base = base_url.strip().rstrip("/")
    clean_leaf = leaf.strip().lstrip("/")
    if base.endswith(f"/{clean_leaf}"):
        return base
    parsed = urlparse(base)
    path = (parsed.path or "").rstrip("/")
    if _VERSIONED_OPENAI_PATH_RE.search(path):
        return f"{base}/{clean_leaf}"
    return f"{base}/v1/{clean_leaf}"


def make_http_client(
    base_url: str,
    *,
    timeout: float | httpx.Timeout = 30.0,
    headers: Mapping[str, str] | None = None,
) -> httpx.Client:
    """Create an `httpx.Client` with `trust_env=False` for loopback and Docker-local URLs."""
    trust_env = not is_local_service_url(base_url)
    return httpx.Client(
        timeout=timeout,
        trust_env=trust_env,
        headers=dict(headers) if headers is not None else None,
    )
