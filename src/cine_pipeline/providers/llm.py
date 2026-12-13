"""LLM providers for Stage S04 (local Ollama / OpenAI-compatible and optional Gemini)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, TypeVar
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ValidationError

from cine_pipeline.http_client import is_loopback_url, make_http_client
from cine_pipeline.providers.base import BaseProvider, ProviderError, ProviderNotAvailableError
from cine_pipeline.schemas import ProviderMode

TModel = TypeVar("TModel", bound=BaseModel)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CLOSE_THINK_RE = re.compile(r"</think>", re.IGNORECASE)
_DANGLING_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*(.*?)\s*```", re.DOTALL)

ALLOWED_OPENAI_EXTRA_KEYS: frozenset[str] = frozenset(
    {"think", "reasoning_effort", "temperature", "top_p", "max_tokens", "options"}
)


class LLMResponseFormatError(ProviderError):
    """Raised when an LLM fails to return valid structured JSON after format retry."""


def _extract_json_value(text: str) -> str | None:
    """Extract the first valid JSON object or dict-list slice from *text*."""
    candidate = text.strip()
    if not candidate:
        return None

    try:
        parsed = json.loads(candidate)
    except ValueError:
        parsed = None
    if isinstance(parsed, (dict, list)):
        return candidate

    decoder = json.JSONDecoder()
    fallback_list: str | None = None
    for idx, ch in enumerate(candidate):
        if ch not in ("{", "["):
            continue
        try:
            obj, end_idx = decoder.raw_decode(candidate, idx)
        except ValueError:
            continue
        slice_text = candidate[idx:end_idx].strip()
        if isinstance(obj, dict):
            return slice_text
        if isinstance(obj, list):
            if obj and all(isinstance(item, dict) for item in obj):
                return slice_text
            if fallback_list is None:
                fallback_list = slice_text
    return fallback_list


def strip_thinking_and_fences(raw_text: str) -> str:
    """Remove `<think>...</think>` blocks, markdown code fences, and surrounding prose."""
    cleaned = raw_text.lstrip("\ufeff")
    cleaned = _THINK_BLOCK_RE.sub("", cleaned)

    close_matches = list(_CLOSE_THINK_RE.finditer(cleaned))
    if close_matches:
        cleaned = cleaned[close_matches[-1].end() :]

    cleaned = _DANGLING_THINK_RE.sub("", cleaned).strip()

    fence_matches = list(_CODE_FENCE_RE.finditer(cleaned))
    if fence_matches:
        for match in fence_matches:
            inner = match.group(1).strip()
            extracted = _extract_json_value(inner)
            if extracted is not None:
                return extracted
        cleaned = fence_matches[0].group(1).strip()

    extracted = _extract_json_value(cleaned)
    if extracted is not None:
        return extracted

    if cleaned and not cleaned.startswith(("{", "[")):
        obj_start = cleaned.find("{")
        arr_start = cleaned.find("[")
        candidates = [idx for idx in (obj_start, arr_start) if idx != -1]
        if candidates:
            start_idx = min(candidates)
            open_ch = cleaned[start_idx]
            close_ch = "}" if open_ch == "{" else "]"
            end_idx = cleaned.rfind(close_ch)
            if end_idx > start_idx:
                cleaned = cleaned[start_idx : end_idx + 1].strip()

    return cleaned


def _validate_structured_json(cleaned: str, response_model: type[TModel]) -> TModel:
    """Validate *cleaned* JSON into *response_model*, wrapping bare `lines` lists when needed."""
    try:
        return response_model.model_validate_json(cleaned)
    except (ValidationError, ValueError) as first_exc:
        try:
            parsed = json.loads(cleaned)
        except ValueError:
            raise first_exc from None
        if list(response_model.model_fields) == ["lines"] and isinstance(parsed, list):
            return response_model.model_validate({"lines": parsed})
        raise first_exc from None


def _build_timeout(extra_params: Mapping[str, Any]) -> httpx.Timeout:
    raw_timeout = extra_params.get("timeout_sec", 300.0)
    try:
        read_timeout = float(raw_timeout)
    except (TypeError, ValueError) as exc:
        raise ProviderError("Invalid timeout_sec value for LLM provider") from exc
    if read_timeout <= 0.0:
        raise ProviderError("timeout_sec must be > 0 for LLM provider")
    return httpx.Timeout(connect=10.0, read=read_timeout, write=30.0, pool=10.0)


class BaseLLMProvider(BaseProvider, ABC):
    """Abstract interface for structured JSON LLM completion providers."""

    @abstractmethod
    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        """Execute a structured JSON completion and validate into *response_model*."""

    def unload(self) -> None:
        """Release any held model resources (safe no-op by default)."""
        return None


class OpenAICompatLLMProvider(BaseLLMProvider):
    """Default local-first OpenAI-compatible provider (Ollama `qwen3:8b`, `think: False`)."""

    def _base_url(self) -> str:
        base = (self.config.api_base_url or "").strip().rstrip("/")
        if not base:
            raise ProviderError("api_base_url is required for OpenAICompatLLMProvider")
        return base

    def _chat_completions_url(self) -> str:
        base = self._base_url()
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    def _origin_url(self) -> str:
        base = self._base_url()
        parsed = urlparse(base)
        if not parsed.scheme or not parsed.netloc:
            return base
        return f"{parsed.scheme}://{parsed.netloc}"

    def _resolve_secret_key_name(self) -> str:
        return self.config.secret_name or "OPENAI_API_KEY"

    def _resolve_api_key(self) -> str | None:
        if self.config.secret_name is None and self.config.mode != ProviderMode.EXTERNAL_API:
            return None
        key_name = self._resolve_secret_key_name()
        if self.secrets is not None:
            return self.secrets.get(key_name)
        raw = os.environ.get(key_name)
        return raw.strip() if raw and raw.strip() else None

    def _requires_api_key(self) -> bool:
        if self.config.mode == ProviderMode.EXTERNAL_API:
            return True
        if self.config.secret_name is not None:
            base = (self.config.api_base_url or "").strip()
            return not (base and is_loopback_url(base))
        return False

    def _is_local_ollama_target(self) -> bool:
        raw_base = (self.config.api_base_url or "").strip()
        if not raw_base:
            return False
        return self.config.mode == ProviderMode.LOCAL_CUSTOM or is_loopback_url(raw_base)

    def _build_payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        for key, value in self.config.extra_params.items():
            if key not in ALLOWED_OPENAI_EXTRA_KEYS:
                continue
            if key == "think":
                if not bool(value) and "reasoning_effort" not in self.config.extra_params:
                    payload["reasoning_effort"] = "none"
            elif key == "reasoning_effort":
                if isinstance(value, str) and value.strip():
                    payload["reasoning_effort"] = value.strip()
            elif key in ("temperature", "top_p"):
                payload[key] = float(value)
            elif key == "max_tokens":
                payload[key] = int(value)
            elif key == "options" and isinstance(value, Mapping):
                payload["options"] = dict(value)
        return payload

    @staticmethod
    def _extract_message_content(data: Any) -> str:
        if not isinstance(data, dict):
            raise LLMResponseFormatError("LLM response payload is not a JSON object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMResponseFormatError("LLM response payload missing choices")
        first = choices[0]
        if not isinstance(first, dict):
            raise LLMResponseFormatError("LLM response choice is not an object")
        message = first.get("message")
        if not isinstance(message, dict):
            raise LLMResponseFormatError("LLM response choice missing message")
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and isinstance(item.get("text"), str)
            ]
            return "".join(parts)
        raise LLMResponseFormatError("LLM response message content is missing")

    def healthcheck(self) -> tuple[bool, str]:
        """Verify base URL, optional secret, and server/model reachability."""
        raw_base = (self.config.api_base_url or "").strip()
        if not raw_base:
            return (False, "api_base_url is not configured for openai_compat LLM")

        api_key = self._resolve_api_key()
        if self._requires_api_key() and not api_key:
            return (
                False,
                f"Missing secret '{self._resolve_secret_key_name()}' for external LLM API",
            )

        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        base = self._base_url()
        if self._is_local_ollama_target():
            tags_url = f"{self._origin_url()}/api/tags"
            try:
                with make_http_client(tags_url, timeout=2.5, headers=headers) as client:
                    resp = client.get(tags_url)
                if resp.status_code == 200:
                    payload = resp.json()
                    models_raw = payload.get("models", []) if isinstance(payload, dict) else []
                    names = [
                        item["name"]
                        for item in models_raw
                        if isinstance(item, dict) and isinstance(item.get("name"), str)
                    ]
                    expected = self.config.model_name
                    if expected in names or any(n.startswith(f"{expected}:") for n in names):
                        return (True, f"Ollama LLM ready ({expected})")
                    return (
                        False,
                        f"Ollama online at {tags_url}, but model '{expected}' not found",
                    )
            except (httpx.HTTPError, ValueError):
                pass

        models_url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
        try:
            with make_http_client(models_url, timeout=2.5, headers=headers) as client:
                resp = client.get(models_url)
            if resp.status_code == 200:
                return (True, f"openai_compat LLM ready ({self.config.model_name})")
            return (False, f"openai_compat LLM returned HTTP {resp.status_code}")
        except httpx.HTTPError as exc:
            return (False, f"openai_compat LLM unreachable: {type(exc).__name__}")

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        """Call `/v1/chat/completions`, strip thinking/fences, and validate with max 1 retry."""
        url = self._chat_completions_url()
        api_key = self._resolve_api_key()
        if self._requires_api_key() and not api_key:
            raise ProviderError(
                f"Missing required secret '{self._resolve_secret_key_name()}' for LLM API"
            )

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        full_system = (
            f"{system_prompt.rstrip()}\n\n"
            "Return ONLY a single valid JSON object matching this JSON Schema "
            "(no markdown fences, no commentary):\n"
            f"{schema_json}"
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": full_system},
            {"role": "user", "content": user_prompt},
        ]
        timeout = _build_timeout(self.config.extra_params)

        with make_http_client(url, timeout=timeout, headers=headers) as client:
            for attempt in range(2):
                payload = self._build_payload(messages)
                try:
                    resp = client.post(url, json=payload)
                    resp.raise_for_status()
                except httpx.HTTPError as exc:
                    raise ProviderError(
                        f"OpenAI-compat LLM request failed: {type(exc).__name__}"
                    ) from None

                try:
                    body = resp.json()
                except ValueError:
                    raise LLMResponseFormatError(
                        "OpenAI-compat LLM returned non-JSON HTTP body"
                    ) from None

                raw_content = self._extract_message_content(body)
                cleaned = strip_thinking_and_fences(raw_content)
                try:
                    return _validate_structured_json(cleaned, response_model)
                except (ValidationError, ValueError):
                    if attempt == 0:
                        messages = [
                            {"role": "system", "content": full_system},
                            {
                                "role": "user",
                                "content": (
                                    f"{user_prompt}\n\n"
                                    "IMPORTANT: Your previous response was not valid JSON "
                                    "matching the required schema. Output ONLY raw valid JSON."
                                ),
                            },
                        ]
                        continue
                    raise LLMResponseFormatError(
                        "LLM returned invalid JSON after format retry"
                    ) from None

        raise LLMResponseFormatError("LLM failed to produce valid JSON")

    def unload(self) -> None:
        """Request Ollama to unload the model from VRAM (`keep_alive: 0`) for local/custom."""
        if not self._is_local_ollama_target():
            return None
        if not bool(self.config.extra_params.get("unload_keep_alive", True)):
            return None

        generate_url = f"{self._origin_url()}/api/generate"
        try:
            with make_http_client(generate_url, timeout=2.0) as client:
                client.post(
                    generate_url,
                    json={"model": self.config.model_name, "keep_alive": 0},
                )
        except httpx.HTTPError:
            return None


class GeminiLLMProvider(BaseLLMProvider):
    """Strictly optional external Google Gemini adapter (`from google import genai`)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._client: Any = None

    def _resolve_secret_key_name(self) -> str:
        return self.config.secret_name or "GEMINI_API_KEY"

    def _resolve_api_key(self) -> str | None:
        key_name = self._resolve_secret_key_name()
        if self.secrets is not None:
            return self.secrets.get(key_name)
        raw = os.environ.get(key_name)
        return raw.strip() if raw and raw.strip() else None

    def healthcheck(self) -> tuple[bool, str]:
        """Verify `google-genai` availability, mode, and `GEMINI_API_KEY`."""
        if self.config.mode != ProviderMode.EXTERNAL_API:
            return (False, "GeminiLLMProvider requires ProviderMode.EXTERNAL_API")
        if importlib.util.find_spec("google.genai") is None:
            return (False, "google-genai package is not installed")
        if not self._resolve_api_key():
            return (False, f"Missing secret '{self._resolve_secret_key_name()}' for Gemini API")
        return (True, f"Gemini LLM ready ({self.config.model_name})")

    def _get_client(self) -> tuple[Any, Any]:
        if self.config.mode != ProviderMode.EXTERNAL_API:
            raise ProviderError("GeminiLLMProvider requires ProviderMode.EXTERNAL_API")
        api_key = self._resolve_api_key()
        if not api_key:
            raise ProviderError(
                f"Missing required secret '{self._resolve_secret_key_name()}' for Gemini API"
            )

        try:
            genai = importlib.import_module("google.genai")
            types = importlib.import_module("google.genai.types")
        except ImportError as exc:
            raise ProviderNotAvailableError(
                "google-genai package is not installed; install `google-genai`"
            ) from exc

        if self._client is None:
            raw_timeout = float(self.config.extra_params.get("timeout_sec", 300.0))
            if raw_timeout <= 0.0:
                raise ProviderError("timeout_sec must be > 0 for GeminiLLMProvider")
            http_options_cls = getattr(types, "HttpOptions", None)
            if callable(http_options_cls):
                try:
                    self._client = genai.Client(
                        api_key=api_key,
                        http_options=http_options_cls(timeout=int(raw_timeout * 1000)),
                    )
                except TypeError:
                    self._client = genai.Client(api_key=api_key)
            else:
                self._client = genai.Client(api_key=api_key)
        return self._client, types

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        """Call `client.models.generate_content` with Pydantic `response_schema`."""
        client, types = self._get_client()

        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "response_mime_type": "application/json",
            "response_schema": response_model,
            "temperature": float(self.config.extra_params.get("temperature", 0.2)),
        }
        if "top_p" in self.config.extra_params:
            config_kwargs["top_p"] = float(self.config.extra_params["top_p"])
        if "max_tokens" in self.config.extra_params:
            config_kwargs["max_output_tokens"] = int(self.config.extra_params["max_tokens"])

        gen_config = types.GenerateContentConfig(**config_kwargs)

        prompt_text = user_prompt
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=self.config.model_name,
                    contents=prompt_text,
                    config=gen_config,
                )
            except Exception as exc:
                raise ProviderError(f"Gemini LLM request failed: {type(exc).__name__}") from None

            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, response_model):
                return parsed
            if isinstance(parsed, dict):
                try:
                    return response_model.model_validate(parsed)
                except ValidationError:
                    pass

            raw_text = str(getattr(response, "text", "") or "")
            cleaned = strip_thinking_and_fences(raw_text)
            try:
                return _validate_structured_json(cleaned, response_model)
            except (ValidationError, ValueError):
                if attempt == 0:
                    prompt_text = (
                        f"{user_prompt}\n\n"
                        "IMPORTANT: Return ONLY valid JSON matching the requested schema."
                    )
                    continue
                raise LLMResponseFormatError(
                    "Gemini LLM returned invalid JSON after format retry"
                ) from None

        raise LLMResponseFormatError("Gemini LLM failed to produce valid JSON")

    def unload(self) -> None:
        """Drop cached Gemini client reference."""
        self._client = None
