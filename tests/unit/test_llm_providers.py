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


@pytest.mark.parametrize("reasoning_key", ["reasoning", "reasoning_content"])
def test_openai_compat_qwen3_extracts_json_from_reasoning_when_content_empty(
    monkeypatch: pytest.MonkeyPatch,
    reasoning_key: str,
) -> None:
    from cine_pipeline.schemas import GlossaryBlockUpdateResponse

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            reasoning_key: (
                                "<think>Let me structure the glossary</think>\n"
                                "```json\n"
                                '{"film_title": null, "entries": [{"source_term": "Stark", '
                                '"target_term": "Старк", "category": null, "notes": null, '
                                '"aliases": null}], "speakers": [{"speaker_id": "SPEAKER_00", '
                                '"gender": null, "age_group": null, "formality": null, '
                                '"tone": null, "match_signals": null}], "style_notes": null}\n'
                                "```"
                            ),
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    from cine_pipeline.providers import llm as llm_mod

    monkeypatch.setattr(
        llm_mod,
        "make_http_client",
        lambda *_a, **kw: httpx.Client(transport=transport, timeout=kw.get("timeout", 30.0)),
    )

    provider = OpenAICompatLLMProvider(ModelsProfileConfig().llm)
    res = provider.complete_json("Sys", "Usr", GlossaryBlockUpdateResponse)
    assert len(res.entries) == 1
    assert res.entries[0].source_term == "Stark"
    assert res.entries[0].category == "term"
    assert res.entries[0].notes == ""
    assert res.entries[0].aliases == []
    assert len(res.speakers) == 1
    assert res.speakers[0].gender == "unknown"
    assert res.speakers[0].age_group == "adult"
    assert res.speakers[0].formality == "unknown"
    assert res.speakers[0].tone == ""
    assert res.speakers[0].match_signals == {}
    assert res.style_notes == ""


def test_openai_compat_schema_retry_hints_and_structural_error_no_spoilers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_user_prompts: list[str] = []
    secret_spoiler = "SECRET_SPOILER_TEXT_VALUE"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_user_prompts.append(body["messages"][-1]["content"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": f'{{"answer": "{secret_spoiler}", "count": "not_an_int"}}'
                        }
                    }
                ]
            },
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

    assert len(seen_user_prompts) == 2
    assert "count:int_parsing" in seen_user_prompts[1]
    assert secret_spoiler not in seen_user_prompts[1]

    err_msg = str(exc_info.value)
    assert "reason=schema_validation_error" in err_msg
    assert "count:int_parsing" in err_msg
    assert secret_spoiler not in err_msg


def test_gemini_sanitizes_schemas_and_falls_back_on_schema_value_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from cine_pipeline.schemas import ChunkTranslationResponse, GlossaryBlockUpdateResponse

    captured_configs: list[dict[str, Any]] = []
    calls = {"n": 0}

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
        def generate_content(self, **kwargs: Any) -> Any:
            calls["n"] += 1
            cfg_obj = kwargs["config"]
            captured_configs.append(dict(cfg_obj.kwargs))
            # Simulate local schema rejection on first call when response_schema is present
            if calls["n"] == 1 and "response_schema" in cfg_obj.kwargs:
                raise ValueError("additionalProperties is not supported")
            if calls["n"] <= 2:
                return types.SimpleNamespace(
                    parsed=None,
                    text='{"entries": [], "speakers": [], "style_notes": ""}',
                )
            return types.SimpleNamespace(
                parsed=None,
                text=(
                    '{"chunk_index": 0, "lines": [{"segment_id": 0, "start": 0.0, '
                    '"end": 1.5, "speaker": "SPEAKER_00", "text_ru": "Привет", '
                    '"duration_ratio": 0.8}]}'
                ),
            )

    class FakeClient:
        def __init__(self, api_key: str, **_kwargs: Any) -> None:
            del api_key
            self.models = FakeModels()

    fake_types.GenerateContentConfig = FakeGenConfig  # type: ignore[attr-defined]
    fake_types.HttpOptions = FakeHttpOptions  # type: ignore[attr-defined]
    fake_genai.Client = FakeClient  # type: ignore[attr-defined]
    fake_google.genai = fake_genai  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    secrets = SecretsStore(tmp_path / ".secrets.json")
    secrets.set("GEMINI_API_KEY", "gem_test_key_456")

    gem_cfg = StageProviderConfig(
        mode=ProviderMode.EXTERNAL_API,
        provider_id="gemini",
        model_name="gemini-2.5-flash",
        secret_name="GEMINI_API_KEY",
    )
    provider = GeminiLLMProvider(gem_cfg, secrets=secrets)

    glossary_res = provider.complete_json("Sys", "Usr", GlossaryBlockUpdateResponse)
    assert glossary_res.entries == []
    # 1st attempt used sanitized schema; 2nd fell back to no response_schema
    assert "response_schema" in captured_configs[0]
    assert "additionalProperties" not in json.dumps(captured_configs[0]["response_schema"])
    assert "response_schema" not in captured_configs[1]

    chunk_res = provider.complete_json("Sys", "Usr", ChunkTranslationResponse)
    assert len(chunk_res.lines) == 1
    assert "exclusiveMinimum" not in json.dumps(captured_configs[2]["response_schema"])


def test_openai_compat_chunk_translation_compact_null_coercion_and_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import ValidationError

    from cine_pipeline.schemas import ChunkTranslationResponse, TranslatedLine

    with pytest.raises(ValidationError):
        TranslatedLine(segment_id=0, start=5.0, end=2.0, speaker="S0", text_ru="x")

    payloads = [
        json.dumps(
            {
                "lines": [
                    {
                        "segment_id": 0,
                        "text_ru": "Привет.",
                        "duration_ratio": 0.0,
                        "retry_count": None,
                    },
                    {
                        "segment_id": 1,
                        "start": 5.0,
                        "end": 2.0,
                        "speaker": None,
                        "text_ru": "Пока.",
                        "retry_count": 2,
                    },
                ],
                "new_glossary_entries": [
                    {"source_term": "Stark", "target_term": "Старк"},
                    {"source_term": "Broken"},
                ],
                "warnings_count": None,
            }
        ),
        json.dumps(
            {
                "chunk_index": None,
                "target_lines": [{"id": 3, "text": "Из target_lines"}],
                "new_glossary_entries": None,
            }
        ),
        json.dumps([{"segment_id": 4, "text_ru": "Голый список"}]),
    ]
    idx = {"i": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        content = payloads[idx["i"]]
        idx["i"] += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    transport = httpx.MockTransport(handler)
    from cine_pipeline.providers import llm as llm_mod

    monkeypatch.setattr(
        llm_mod,
        "make_http_client",
        lambda *_a, **kw: httpx.Client(transport=transport, timeout=kw.get("timeout", 30.0)),
    )

    provider = OpenAICompatLLMProvider(ModelsProfileConfig().llm)

    res0 = provider.complete_json("Sys", "Usr", ChunkTranslationResponse)
    assert res0.chunk_index == 0
    assert res0.warnings_count == 0
    assert len(res0.lines) == 2
    assert res0.lines[0].duration_ratio is None
    assert res0.lines[0].retry_count == 0
    assert res0.lines[1].start == 5.0
    assert res0.lines[1].end == 5.0
    assert res0.lines[1].retry_count == 1
    assert len(res0.new_glossary_entries) == 1
    assert res0.new_glossary_entries[0].source_term == "Stark"

    res1 = provider.complete_json("Sys", "Usr", ChunkTranslationResponse)
    assert res1.chunk_index == 0
    assert [ln.segment_id for ln in res1.lines] == [3]
    assert res1.lines[0].text_ru == "Из target_lines"
    assert res1.new_glossary_entries == []

    res2 = provider.complete_json("Sys", "Usr", ChunkTranslationResponse)
    assert [ln.segment_id for ln in res2.lines] == [4]
    assert res2.lines[0].text_ru == "Голый список"


def test_openai_compat_extracts_final_json_after_stray_braces_in_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cine_pipeline.schemas import ChunkTranslationResponse

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "",
                            "reasoning": (
                                'Drafting: {"draft": 1} now final output:\n'
                                '{"chunk_index": 0, '
                                '"lines": [{"segment_id": 7, "text_ru": "Готово"}]}'
                            ),
                        },
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    from cine_pipeline.providers import llm as llm_mod

    monkeypatch.setattr(
        llm_mod,
        "make_http_client",
        lambda *_a, **kw: httpx.Client(transport=transport, timeout=kw.get("timeout", 30.0)),
    )

    provider = OpenAICompatLLMProvider(ModelsProfileConfig().llm)
    res = provider.complete_json("Sys", "Usr", ChunkTranslationResponse)
    assert [ln.segment_id for ln in res.lines] == [7]
    assert res.lines[0].text_ru == "Готово"


def test_openai_compat_finish_reason_length_retry_hint_and_diagnostic_no_spoilers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cine_pipeline.schemas import ChunkTranslationResponse

    seen_prompts: list[str] = []
    secret_spoiler = "SECRET_TRUNCATED_DIALOGUE"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_prompts.append(body["messages"][-1]["content"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "content": (
                                '{"chunk_index": 0, "lines": [{"segment_id": 0, '
                                f'"text_ru": "{secret_spoiler}'
                            )
                        },
                    }
                ]
            },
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
        provider.complete_json("Sys", "Usr", ChunkTranslationResponse)

    assert len(seen_prompts) == 2
    assert "truncated or incomplete" in seen_prompts[1]
    assert secret_spoiler not in seen_prompts[1]

    err_msg = str(exc_info.value)
    assert "finish_reason=length" in err_msg
    assert "reason=json_parse_error" in err_msg
    assert secret_spoiler not in err_msg


def test_openai_compat_seed_num_ctx_docker_ollama_and_gemini_openai_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cine_pipeline.providers import llm as llm_mod

    seen_urls: list[str] = []
    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        if request.url.path == "/api/generate":
            seen_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"done": True})
        seen_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"answer": "ok", "count": 1}'}}]},
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        llm_mod,
        "make_http_client",
        lambda *_a, **kw: httpx.Client(transport=transport, headers=kw.get("headers")),
    )

    # 1. Docker-local host.docker.internal with seed + num_ctx + options merge
    local_cfg = StageProviderConfig(
        mode=ProviderMode.LOCAL_CUSTOM,
        provider_id="openai_compat",
        api_base_url="http://host.docker.internal:11434/v1",
        model_name="qwen3:8b",
        extra_params={"think": False, "seed": 42, "num_ctx": 8192, "options": {"top_k": 20}},
    )
    local_llm = OpenAICompatLLMProvider(local_cfg)
    assert local_llm.complete_json("Sys", "Usr", _SamplePayload).count == 1
    assert seen_bodies[0]["seed"] == 42
    assert seen_bodies[0]["options"] == {"top_k": 20, "num_ctx": 8192}
    local_llm.unload()
    assert seen_urls[-1] == "http://host.docker.internal:11434/api/generate"

    # 2. Gemini OpenAI-compat endpoint must NOT double-insert /v1/
    seen_urls.clear()
    gemini_compat_cfg = StageProviderConfig(
        mode=ProviderMode.EXTERNAL_API,
        provider_id="openai_compat",
        api_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        model_name="gemini-2.5-flash",
        secret_name="GEMINI_API_KEY",
    )
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    gem_compat = OpenAICompatLLMProvider(gemini_compat_cfg)
    ok, _detail = gem_compat.healthcheck()
    assert ok is True
    assert seen_urls[-1] == "https://generativelanguage.googleapis.com/v1beta/openai/models"
    gem_compat.complete_json("Sys", "Usr", _SamplePayload)
    assert seen_urls[-1] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


def test_gemini_sdk_forwards_seed_in_generate_content_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_configs: list[dict[str, Any]] = []

    class FakeGenConfig:
        def __init__(self, **kwargs: Any) -> None:
            captured_configs.append(kwargs)

    class FakeModels:
        def generate_content(self, **_kw: Any) -> Any:
            return types.SimpleNamespace(text='{"answer": "ok", "count": 2}', parsed=None)

    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = lambda **_kw: types.SimpleNamespace(models=FakeModels())  # type: ignore[attr-defined]
    fake_types = types.ModuleType("google.genai.types")
    fake_types.GenerateContentConfig = FakeGenConfig  # type: ignore[attr-defined]
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-sdk")

    cfg = StageProviderConfig(
        mode=ProviderMode.EXTERNAL_API,
        provider_id="gemini",
        model_name="gemini-2.5-flash",
        secret_name="GEMINI_API_KEY",
        extra_params={"seed": 123, "temperature": 0.35},
    )
    provider = GeminiLLMProvider(cfg)
    assert provider.complete_json("Sys", "Usr", _SamplePayload).count == 2
    assert captured_configs[0]["seed"] == 123
    assert captured_configs[0]["temperature"] == 0.35
