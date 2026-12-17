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

from cine_pipeline.http_client import is_local_service_url, make_http_client, openai_endpoint_url
from cine_pipeline.providers.base import BaseProvider, ProviderError, ProviderNotAvailableError
from cine_pipeline.schemas import ProviderMode

TModel = TypeVar("TModel", bound=BaseModel)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CLOSE_THINK_RE = re.compile(r"</think>", re.IGNORECASE)
_DANGLING_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*(.*?)\s*```", re.DOTALL)
_FINISH_REASON_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

ALLOWED_OPENAI_EXTRA_KEYS: frozenset[str] = frozenset(
    {
        "think",
        "reasoning_effort",
        "temperature",
        "top_p",
        "max_tokens",
        "seed",
        "num_ctx",
        "options",
    }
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


def _strip_thinking_blocks(raw_text: str) -> str:
    """Remove `<think>...</think>`, orphan `</think>`, and dangling `<think>` blocks."""
    cleaned = raw_text.lstrip("\ufeff")
    cleaned = _THINK_BLOCK_RE.sub("", cleaned)

    close_matches = list(_CLOSE_THINK_RE.finditer(cleaned))
    if close_matches:
        cleaned = cleaned[close_matches[-1].end() :]

    return _DANGLING_THINK_RE.sub("", cleaned).strip()


def _scan_json_slices(text: str) -> list[str]:
    """Return all top-level JSON object/array slices decoded from *text*."""
    candidate = text.strip()
    if not candidate:
        return []
    decoder = json.JSONDecoder()
    slices: list[str] = []
    idx = 0
    length = len(candidate)
    while idx < length:
        if candidate[idx] not in ("{", "["):
            idx += 1
            continue
        try:
            obj, end_idx = decoder.raw_decode(candidate, idx)
        except ValueError:
            idx += 1
            continue
        if isinstance(obj, (dict, list)):
            slices.append(candidate[idx:end_idx].strip())
        idx = max(idx + 1, end_idx)
    return slices


def _extract_all_json_values(raw_text: str) -> list[str]:
    """Extract all candidate JSON objects/arrays after stripping think blocks and fences."""
    cleaned = _strip_thinking_blocks(raw_text)
    seen: set[str] = set()
    results: list[str] = []

    for match in _CODE_FENCE_RE.finditer(cleaned):
        for item in _scan_json_slices(match.group(1)):
            if item not in seen:
                seen.add(item)
                results.append(item)

    for item in _scan_json_slices(cleaned):
        if item not in seen:
            seen.add(item)
            results.append(item)

    return results


def strip_thinking_and_fences(raw_text: str) -> str:
    """Remove `<think>...</think>` blocks, markdown code fences, and surrounding prose."""
    cleaned = _strip_thinking_blocks(raw_text)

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
        if "lines" in response_model.model_fields and isinstance(parsed, list):
            return response_model.model_validate({"lines": parsed})
        raise first_exc from None


def _format_validation_error_fields(exc: ValidationError, *, max_fields: int = 8) -> list[str]:
    """Return spoiler-free `field.path:error_type` items from a Pydantic `ValidationError`."""
    items: list[str] = []
    for err in exc.errors()[:max_fields]:
        loc = err.get("loc", ())
        path = ".".join(str(part) for part in loc) if loc else "<root>"
        err_type = str(err.get("type", "validation_error"))
        items.append(f"{path}:{err_type}")
    return items


def _is_json_parse_failure(exc: Exception) -> bool:
    """Return True when *exc* represents malformed JSON syntax rather than field validation."""
    if not isinstance(exc, ValidationError):
        return True
    errors = exc.errors()
    return bool(errors) and all(err.get("type") == "json_invalid" for err in errors)


def _summarize_format_failure(
    exc: Exception,
    *,
    content_len: int,
    reasoning_len: int,
    used_reasoning: bool,
    finish_reason: str | None = None,
) -> str:
    """Build a Zero-Spoiler structural diagnostic summary for JSON/schema failures."""
    if content_len == 0 and reasoning_len == 0:
        base = "reason=empty_response content_len=0 reasoning_len=0"
        return f"{base} finish_reason={finish_reason}" if finish_reason else base
    parts: list[str] = []
    if isinstance(exc, ValidationError) and not _is_json_parse_failure(exc):
        fields = _format_validation_error_fields(exc)
        parts.append("reason=schema_validation_error")
        if fields:
            parts.append(f"fields=[{', '.join(fields)}]")
    else:
        parts.append("reason=json_parse_error")
    parts.append(f"content_len={content_len}")
    parts.append(f"reasoning_len={reasoning_len}")
    if used_reasoning:
        parts.append("used_reasoning=True")
    if finish_reason:
        parts.append(f"finish_reason={finish_reason}")
    return " ".join(parts)


def _schema_needs_gemini_sanitization(node: Any) -> bool:
    """Return True if *node* contains JSON Schema keywords rejected by Gemini Developer API."""
    if isinstance(node, dict):
        if any(k in node for k in ("additionalProperties", "exclusiveMinimum", "exclusiveMaximum")):
            return True
        return any(_schema_needs_gemini_sanitization(v) for v in node.values())
    if isinstance(node, list):
        return any(_schema_needs_gemini_sanitization(item) for item in node)
    return False


def _sanitize_gemini_schema_node(node: Any) -> Any:
    if isinstance(node, list):
        return [_sanitize_gemini_schema_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key == "additionalProperties":
            continue
        if key == "exclusiveMinimum":
            cleaned.setdefault("minimum", value)
            continue
        if key == "exclusiveMaximum":
            cleaned.setdefault("maximum", value)
            continue
        if key == "properties" and isinstance(value, dict):
            new_props: dict[str, Any] = {}
            removed_props: set[str] = set()
            for prop_name, prop_schema in value.items():
                if (
                    isinstance(prop_schema, dict)
                    and prop_schema.get("type") == "object"
                    and "additionalProperties" in prop_schema
                    and "properties" not in prop_schema
                ):
                    removed_props.add(prop_name)
                    continue
                new_props[prop_name] = _sanitize_gemini_schema_node(prop_schema)
            cleaned["properties"] = new_props
            if removed_props and isinstance(node.get("required"), list):
                cleaned["required"] = [
                    r for r in node["required"] if r not in removed_props
                ]
            continue
        if key == "required" and "required" in cleaned:
            continue
        cleaned[key] = _sanitize_gemini_schema_node(value)
    return cleaned


def _sanitize_gemini_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip/convert JSON Schema keywords unsupported by Gemini Developer API."""
    result = _sanitize_gemini_schema_node(schema)
    return result if isinstance(result, dict) else {}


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

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Execute a plain-text (non-JSON) completion; subclasses may override."""
        raise NotImplementedError("complete_text is not implemented for this LLM provider")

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
        return openai_endpoint_url(self._base_url(), "chat/completions")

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
            return not (base and is_local_service_url(base))
        return False

    def _is_local_ollama_target(self) -> bool:
        raw_base = (self.config.api_base_url or "").strip()
        if not raw_base:
            return False
        return self.config.mode == ProviderMode.LOCAL_CUSTOM or is_local_service_url(raw_base)

    def _build_payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        options_dict: dict[str, Any] = {}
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
            elif key == "seed" and value is not None:
                payload["seed"] = int(value)
            elif key == "num_ctx" and value is not None:
                options_dict["num_ctx"] = int(value)
            elif key == "options" and isinstance(value, Mapping):
                options_dict.update(dict(value))
        if options_dict:
            payload["options"] = options_dict
        return payload

    @staticmethod
    def _extract_text_field(raw: Any) -> str | None:
        if isinstance(raw, str):
            return raw
        if isinstance(raw, list):
            parts = [
                str(item.get("text", ""))
                for item in raw
                if isinstance(item, dict) and isinstance(item.get("text"), str)
            ]
            return "".join(parts)
        return None

    @classmethod
    def _extract_message_texts(cls, data: Any) -> tuple[str, str]:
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

        content_text = cls._extract_text_field(message.get("content"))
        reasoning_raw = (
            message.get("reasoning")
            if message.get("reasoning") is not None
            else message.get("reasoning_content")
        )
        reasoning_text = cls._extract_text_field(reasoning_raw)
        if content_text is None and reasoning_text is None:
            raise LLMResponseFormatError("LLM response message content is missing")
        return (content_text or "", reasoning_text or "")

    @classmethod
    def _extract_message_content(cls, data: Any) -> str:
        content_text, reasoning_text = cls._extract_message_texts(data)
        return content_text if content_text else reasoning_text

    @staticmethod
    def _extract_finish_reason(data: Any) -> str | None:
        if not isinstance(data, dict):
            return None
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        first = choices[0]
        if not isinstance(first, dict):
            return None
        raw_reason = first.get("finish_reason")
        if not isinstance(raw_reason, str):
            return None
        clean_reason = raw_reason.strip()
        if _FINISH_REASON_RE.match(clean_reason):
            return clean_reason
        return None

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

        models_url = openai_endpoint_url(base, "models")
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
                except httpx.HTTPStatusError as exc:
                    raise ProviderError(
                        f"OpenAI-compat LLM request failed: HTTP {exc.response.status_code}"
                    ) from None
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

                finish_reason = self._extract_finish_reason(body)
                raw_content, raw_reasoning = self._extract_message_texts(body)
                candidates: list[tuple[bool, str]] = []
                if raw_content.strip():
                    candidates.append((False, raw_content))
                if raw_reasoning.strip():
                    candidates.append((True, raw_reasoning))

                last_exc: Exception = ValueError("Empty LLM response")
                has_validation_err = False
                last_used_reasoning = False
                for is_reasoning, raw_candidate in candidates:
                    primary_cleaned = strip_thinking_and_fences(raw_candidate)
                    all_slices = _extract_all_json_values(raw_candidate)
                    candidate_strings = [primary_cleaned]
                    for sl in reversed(all_slices):
                        if sl != primary_cleaned:
                            candidate_strings.append(sl)

                    for candidate_str in candidate_strings:
                        try:
                            return _validate_structured_json(candidate_str, response_model)
                        except (ValidationError, ValueError) as exc:
                            if isinstance(exc, ValidationError) or not has_validation_err:
                                last_exc = exc
                                has_validation_err = isinstance(exc, ValidationError)
                            last_used_reasoning = is_reasoning

                if attempt == 0:
                    hints: list[str] = []
                    if isinstance(last_exc, ValidationError) and not _is_json_parse_failure(
                        last_exc
                    ):
                        fields = _format_validation_error_fields(last_exc)
                        if fields:
                            hints.append("Schema errors: " + ", ".join(fields) + ".")
                    if not raw_content.strip() and raw_reasoning.strip():
                        hints.append(
                            "Put the final JSON object directly in message content, not reasoning."
                        )
                    if finish_reason == "length" or (
                        _is_json_parse_failure(last_exc)
                        and bool(raw_content.strip() or raw_reasoning.strip())
                    ):
                        hints.append(
                            "Previous output was truncated or incomplete; keep JSON compact "
                            "and omit optional/null fields."
                        )
                    hint_suffix = (" " + " ".join(hints)) if hints else ""
                    messages = [
                        {"role": "system", "content": full_system},
                        {
                            "role": "user",
                            "content": (
                                f"{user_prompt}\n\n"
                                "IMPORTANT: Your previous response was not valid JSON "
                                f"matching the required schema.{hint_suffix} "
                                "Output ONLY raw valid JSON."
                            ),
                        },
                    ]
                    continue

                summary = _summarize_format_failure(
                    last_exc,
                    content_len=len(raw_content),
                    reasoning_len=len(raw_reasoning),
                    used_reasoning=last_used_reasoning,
                    finish_reason=finish_reason,
                )
                raise LLMResponseFormatError(
                    f"LLM returned invalid JSON after format retry ({summary})"
                ) from None

        raise LLMResponseFormatError("LLM failed to produce valid JSON")

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        """Call `/v1/chat/completions` without JSON constraints for single-line rescue."""
        url = self._chat_completions_url()
        api_key = self._resolve_api_key()
        if self._requires_api_key() and not api_key:
            raise ProviderError(
                f"Missing required secret '{self._resolve_secret_key_name()}' for LLM API"
            )

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt.rstrip()},
            {"role": "user", "content": user_prompt},
        ]
        payload = self._build_payload(messages)
        payload.pop("response_format", None)
        timeout = _build_timeout(self.config.extra_params)

        with make_http_client(url, timeout=timeout, headers=headers) as client:
            try:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise ProviderError(
                    f"OpenAI-compat LLM request failed: HTTP {exc.response.status_code}"
                ) from None
            except httpx.HTTPError as exc:
                raise ProviderError(
                    f"OpenAI-compat LLM request failed: {type(exc).__name__}"
                ) from None

        try:
            body = resp.json()
        except ValueError:
            raise ProviderError("OpenAI-compat LLM returned non-JSON HTTP body") from None

        raw_content, raw_reasoning = self._extract_message_texts(body)
        raw_text = raw_content.strip() or raw_reasoning.strip()
        cleaned = _strip_thinking_blocks(raw_text)
        fence = _CODE_FENCE_RE.search(cleaned)
        if fence:
            cleaned = fence.group(1).strip()
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        if not lines:
            return ""
        first_line = lines[0].strip().strip("\"'«»`")
        return re.sub(r"^\d+[\.)]\s*", "", first_line).strip()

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
        """Call `client.models.generate_content` with sanitized schema and JSON fallback."""
        client, types = self._get_client()

        raw_schema = response_model.model_json_schema()
        needs_sanitization = _schema_needs_gemini_sanitization(raw_schema)
        sanitized_schema = _sanitize_gemini_json_schema(raw_schema) if needs_sanitization else None
        schema_prompt_suffix = (
            "\n\nReturn ONLY a single valid JSON object matching this JSON Schema "
            "(no markdown fences, no commentary):\n"
            f"{json.dumps(sanitized_schema or raw_schema, ensure_ascii=False)}"
        )

        config_kwargs: dict[str, Any] = {
            "system_instruction": (
                f"{system_prompt.rstrip()}{schema_prompt_suffix}"
                if needs_sanitization
                else system_prompt
            ),
            "response_mime_type": "application/json",
            "response_schema": sanitized_schema if needs_sanitization else response_model,
            "temperature": float(self.config.extra_params.get("temperature", 0.2)),
        }
        if "top_p" in self.config.extra_params:
            config_kwargs["top_p"] = float(self.config.extra_params["top_p"])
        if "max_tokens" in self.config.extra_params:
            config_kwargs["max_output_tokens"] = int(self.config.extra_params["max_tokens"])
        if "seed" in self.config.extra_params and self.config.extra_params["seed"] is not None:
            config_kwargs["seed"] = int(self.config.extra_params["seed"])

        gen_config = types.GenerateContentConfig(**config_kwargs)

        prompt_text = user_prompt
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=self.config.model_name,
                    contents=prompt_text,
                    config=gen_config,
                )
            except (ValueError, ValidationError):
                fallback_kwargs = {
                    k: v for k, v in config_kwargs.items() if k != "response_schema"
                }
                fallback_kwargs["system_instruction"] = (
                    f"{system_prompt.rstrip()}{schema_prompt_suffix}"
                )
                gen_config = types.GenerateContentConfig(**fallback_kwargs)
                try:
                    response = client.models.generate_content(
                        model=self.config.model_name,
                        contents=prompt_text,
                        config=gen_config,
                    )
                except Exception as exc:
                    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                    status_suffix = f" (HTTP {status_code})" if isinstance(status_code, int) else ""
                    raise ProviderError(
                        f"Gemini LLM request failed: {type(exc).__name__}{status_suffix}"
                    ) from None
            except Exception as exc:
                status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                status_suffix = f" (HTTP {status_code})" if isinstance(status_code, int) else ""
                raise ProviderError(
                    f"Gemini LLM request failed: {type(exc).__name__}{status_suffix}"
                ) from None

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
            except (ValidationError, ValueError) as exc:
                if attempt == 0:
                    hint = ""
                    if isinstance(exc, ValidationError):
                        fields = _format_validation_error_fields(exc)
                        if fields:
                            hint = " Schema errors: " + ", ".join(fields) + "."
                    prompt_text = (
                        f"{user_prompt}\n\n"
                        f"IMPORTANT: Return ONLY valid JSON matching the requested schema.{hint}"
                    )
                    continue
                summary = _summarize_format_failure(
                    exc,
                    content_len=len(raw_text),
                    reasoning_len=0,
                    used_reasoning=False,
                )
                raise LLMResponseFormatError(
                    f"Gemini LLM returned invalid JSON after format retry ({summary})"
                ) from None

        raise LLMResponseFormatError("Gemini LLM failed to produce valid JSON")

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        """Call `client.models.generate_content` without JSON constraints for single-line rescue."""
        client, types = self._get_client()
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt.rstrip(),
            "temperature": float(self.config.extra_params.get("temperature", 0.2)),
        }
        if "top_p" in self.config.extra_params:
            config_kwargs["top_p"] = float(self.config.extra_params["top_p"])
        if "max_tokens" in self.config.extra_params:
            config_kwargs["max_output_tokens"] = int(self.config.extra_params["max_tokens"])
        if "seed" in self.config.extra_params and self.config.extra_params["seed"] is not None:
            config_kwargs["seed"] = int(self.config.extra_params["seed"])
        gen_config = types.GenerateContentConfig(**config_kwargs)
        try:
            response = client.models.generate_content(
                model=self.config.model_name,
                contents=user_prompt,
                config=gen_config,
            )
        except Exception as exc:
            status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            status_suffix = f" (HTTP {status_code})" if isinstance(status_code, int) else ""
            raise ProviderError(
                f"Gemini LLM request failed: {type(exc).__name__}{status_suffix}"
            ) from None

        raw_text = str(getattr(response, "text", "") or "")
        cleaned = _strip_thinking_blocks(raw_text)
        fence = _CODE_FENCE_RE.search(cleaned)
        if fence:
            cleaned = fence.group(1).strip()
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        if not lines:
            return ""
        first_line = lines[0].strip().strip("\"'«»`")
        return re.sub(r"^\d+[\.)]\s*", "", first_line).strip()

    def unload(self) -> None:
        """Drop cached Gemini client reference."""
        self._client = None
