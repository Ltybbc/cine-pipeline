"""Unit tests for LLM providers (OpenAICompat / Ollama, Gemini) and ProviderRegistry."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from cine_pipeline.providers import (
    GeminiLLMProvider,
    LLMResponseFormatError,
    OpenAICompatLLMProvider,
    ProviderError,
    ProviderRegistry,
    strip_thinking_and_fences,
)
from cine_pipeline.schemas import (
    LengthCompressionResponse,
    ModelsProfileConfig,
    ProviderMode,
    StageProviderConfig,
)
from cine_pipeline.secrets_store import SecretsStore


class _SamplePayload(BaseModel):
    answer: str
    count: int


def test_strip_thinking_and_fences_handles_think_and_markdown() -> None:
    raw = (
        "<think>internal reasoning about <tags> and JSON</think>\n"
        "Here is the JSON:\n"
        "```json\n"
        '{"answer": "ok", "count": 2}\n'
        "```\n"
    )
    cleaned = strip_thinking_and_fences(raw)
    assert json.loads(cleaned) == {"answer": "ok", "count": 2}


def test_openai_compat_uses_loopback_client_timeout_and_clean_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_timeouts: list[httpx.Timeout] = []
    captured_trust_env: list[bool] = []
    captured_payloads: list[dict[str, Any]] = []
    captured_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            captured_headers.append(dict(request.headers))
            captured_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "<think>secret chain</think>\n"
                                    "```json\n"
                                    '{"answer": "привет", "count": 3}\n'
                                    "```"
                                )
                            }
                        }
                    ]
                },
            )
        if request.url.path == "/api/generate":
            captured_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    from cine_pipeline.providers import llm as llm_mod

    def fake_make_http_client(
        base_url: str,
        *,
        timeout: float | httpx.Timeout = 30.0,
        headers: dict[str, str] | None = None,
    ) -> httpx.Client:
        from cine_pipeline.http_client import is_loopback_url

        trust_env = not is_loopback_url(base_url)
        captured_trust_env.append(trust_env)
        if isinstance(timeout, httpx.Timeout):
            captured_timeouts.append(timeout)
        return httpx.Client(
            transport=transport,
            timeout=timeout,
            trust_env=trust_env,
            headers=headers,
        )

    monkeypatch.setattr(llm_mod, "make_http_client", fake_make_http_client)

    cfg = StageProviderConfig(
        mode=ProviderMode.LOCAL_CUSTOM,
        provider_id="openai_compat",
        api_base_url="http://127.0.0.1:11434/v1",
        model_name="qwen3:8b",
        extra_params={
            "think": False,
            "timeout_sec": 420.0,
            "unload_keep_alive": True,
            "internal_flag": "should_not_leak",
        },
    )
    provider = OpenAICompatLLMProvider(cfg)
    result = provider.complete_json("System", "User", _SamplePayload)
    assert result == _SamplePayload(answer="привет", count=3)

    assert captured_trust_env == [False]
    assert captured_timeouts[0].read == 420.0
    assert captured_timeouts[0].connect == 10.0
    assert "authorization" not in {k.lower() for k in captured_headers[0]}

    req_body = captured_payloads[0]
    assert req_body["model"] == "qwen3:8b"
    assert req_body["reasoning_effort"] == "none"
    assert "think" not in req_body
    assert req_body["temperature"] == 0.2
    assert "timeout_sec" not in req_body
    assert "unload_keep_alive" not in req_body
    assert "internal_flag" not in req_body

    provider.unload()
    assert captured_payloads[-1] == {"model": "qwen3:8b", "keep_alive": 0}


def test_openai_compat_default_timeout_is_300s(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_timeouts: list[httpx.Timeout] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"answer": "ok", "count": 1}'}}]},
        )

    transport = httpx.MockTransport(handler)
    from cine_pipeline.providers import llm as llm_mod

    def fake_make_http_client(
        _base_url: str,
        *,
        timeout: float | httpx.Timeout = 30.0,
        headers: dict[str, str] | None = None,
    ) -> httpx.Client:
        assert isinstance(timeout, httpx.Timeout)
        captured_timeouts.append(timeout)
        return httpx.Client(transport=transport, timeout=timeout, headers=headers)

    monkeypatch.setattr(llm_mod, "make_http_client", fake_make_http_client)

    provider = OpenAICompatLLMProvider(ModelsProfileConfig().llm)
    res = provider.complete_json("Sys", "Usr", _SamplePayload)
    assert res.count == 1
    assert captured_timeouts[0].read == 300.0


def test_openai_compat_format_retry_max_one_and_no_spoiler_in_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = {"n": 0}
    secret_marker = "SECRET_RAW_LLM_SPOILER"

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": f"not json {secret_marker}"}}]},
        )

    transport = httpx.MockTransport(handler)
    from cine_pipeline.providers import llm as llm_mod

    monkeypatch.setattr(
        llm_mod,
        "make_http_client",
        lambda *_a, **kw: httpx.Client(transport=transport, timeout=kw.get("timeout", 30.0)),
    )

    provider = OpenAICompatLLMProvider(ModelsProfileConfig().llm)
    with pytest.raises(LLMResponseFormatError) as exc_info:
        provider.complete_json("Sys", "Usr", _SamplePayload)

    assert attempts["n"] == 2
    assert secret_marker not in str(exc_info.value)


def test_openai_compat_format_retry_succeeds_on_second_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        content = (
            "broken json" if attempts["n"] == 1 else '{"answer": "fixed", "count": 7}'
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    transport = httpx.MockTransport(handler)
    from cine_pipeline.providers import llm as llm_mod

    monkeypatch.setattr(
        llm_mod,
        "make_http_client",
        lambda *_a, **kw: httpx.Client(transport=transport, timeout=kw.get("timeout", 30.0)),
    )

    provider = OpenAICompatLLMProvider(ModelsProfileConfig().llm)
    res = provider.complete_json("Sys", "Usr", _SamplePayload)
    assert attempts["n"] == 2
    assert res == _SamplePayload(answer="fixed", count=7)


def test_registry_resolves_default_llm_and_optional_gemini(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    default_registry = ProviderRegistry(ModelsProfileConfig())
    default_llm = default_registry.get_llm()
    assert isinstance(default_llm, OpenAICompatLLMProvider)

    # Mock `google.genai` and `google.genai.types`
    fake_google = types.ModuleType("google")
    fake_genai = types.ModuleType("google.genai")
    fake_types = types.ModuleType("google.genai.types")

    class FakeGenConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeHttpOptions:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            return types.SimpleNamespace(
                parsed=_SamplePayload(answer="gemini_ok", count=9),
                text='{"answer": "gemini_ok", "count": 9}',
            )

    class FakeClient:
        def __init__(self, api_key: str, **_kwargs: Any) -> None:
            assert api_key == "gem_test_key_123"
            self.models = FakeModels()

    fake_types.GenerateContentConfig = FakeGenConfig  # type: ignore[attr-defined]
    fake_types.HttpOptions = FakeHttpOptions  # type: ignore[attr-defined]
    fake_genai.Client = FakeClient  # type: ignore[attr-defined]
    fake_google.genai = fake_genai  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    secrets = SecretsStore(tmp_path / ".secrets.json")
    secrets.set("GEMINI_API_KEY", "gem_test_key_123")

    gem_cfg = StageProviderConfig(
        mode=ProviderMode.EXTERNAL_API,
        provider_id="gemini",
        model_name="gemini-2.5-flash",
        secret_name="GEMINI_API_KEY",
    )
    gem_registry = ProviderRegistry(ModelsProfileConfig(llm=gem_cfg), secrets=secrets)
    gem_llm = gem_registry.get_llm()
    assert isinstance(gem_llm, GeminiLLMProvider)
    out = gem_llm.complete_json("Sys", "Usr", _SamplePayload)
    assert out == _SamplePayload(answer="gemini_ok", count=9)
    gem_llm.unload()

    # Gemini in LOCAL_CUSTOM mode must be rejected by ProviderRegistry
    bad_cfg = StageProviderConfig(
        mode=ProviderMode.LOCAL_CUSTOM,
        provider_id="gemini",
        model_name="gemini-2.5-flash",
    )
    bad_reg = ProviderRegistry(ModelsProfileConfig(llm=bad_cfg))
    with pytest.raises(ProviderError):
        bad_reg.get_llm()


def test_openai_compat_local_custom_non_loopback_healthcheck_and_unload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests_seen: list[tuple[str, str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append((request.method, str(request.url), request.content))
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    from cine_pipeline.providers import llm as llm_mod

    monkeypatch.setattr(
        llm_mod,
        "make_http_client",
        lambda *_a, **kw: httpx.Client(transport=transport, timeout=kw.get("timeout", 5.0)),
    )

    cfg = StageProviderConfig(
        mode=ProviderMode.LOCAL_CUSTOM,
        provider_id="openai_compat",
        api_base_url="http://ollama:11434/v1",
        model_name="qwen3:8b",
        extra_params={"think": False},
    )
    provider = OpenAICompatLLMProvider(cfg)
    ok, detail = provider.healthcheck()
    assert ok is True
    assert "qwen3:8b" in detail

    provider.unload()
    assert requests_seen[-1][0] == "POST"
    assert requests_seen[-1][1] == "http://ollama:11434/api/generate"
    assert json.loads(requests_seen[-1][2].decode("utf-8")) == {
        "model": "qwen3:8b",
        "keep_alive": 0,
    }


def test_strip_thinking_and_fences_handles_orphan_close_think_and_trailing_prose() -> None:
    raw_fenced = (
        "<think>Reasoning with {braces} and [1] brackets</think>\n"
        "Here is the compressed JSON:\n"
        "```json\n"
        '{"lines": [{"segment_id": 0, "text_ru": "Коротко"}]}\n'
        "```\n"
        "Note: shortened to fit [0]."
    )
    assert json.loads(strip_thinking_and_fences(raw_fenced)) == {
        "lines": [{"segment_id": 0, "text_ru": "Коротко"}]
    }

    raw_orphan_close = (
        "internal reasoning with {stray} and [1]\n"
        "</think>\n"
        '{"lines": [{"segment_id": 2, "text_ru": "Готово"}]}'
    )
    assert json.loads(strip_thinking_and_fences(raw_orphan_close)) == {
        "lines": [{"segment_id": 2, "text_ru": "Готово"}]
    }

    raw_unfenced_prose = (
        "Result for item [1]: "
        '{"lines": [{"segment_id": 3, "text_ru": "Ок"}]} '
        "Done."
    )
    assert json.loads(strip_thinking_and_fences(raw_unfenced_prose)) == {
        "lines": [{"segment_id": 3, "text_ru": "Ок"}]
    }


@pytest.mark.parametrize(
    "raw_content",
    [
        (
            "<think>drafting</think>\n"
            "```json\n"
            '{"lines": [{"segment_id": 0, "text_ru": "Коротко"}]}\n'
            "```\n"
            "Trailing note"
        ),
        (
            "<think>thinking</think>\n"
            "```json\n"
            '[{"segment_id": 0, "text_ru": "Коротко"}]\n'
            "```"
        ),
    ],
)
def test_openai_compat_qwen3_parses_length_compression_with_think_fences_or_bare_list(
    monkeypatch: pytest.MonkeyPatch,
    raw_content: str,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": raw_content}}]},
        )

    transport = httpx.MockTransport(handler)
    from cine_pipeline.providers import llm as llm_mod

    monkeypatch.setattr(
        llm_mod,
        "make_http_client",
        lambda *_a, **kw: httpx.Client(transport=transport, timeout=kw.get("timeout", 30.0)),
    )

    provider = OpenAICompatLLMProvider(ModelsProfileConfig().llm)
    res = provider.complete_json("Sys", "Usr", LengthCompressionResponse)
    assert len(res.lines) == 1
    assert res.lines[0].segment_id == 0
    assert res.lines[0].text_ru == "Коротко"
