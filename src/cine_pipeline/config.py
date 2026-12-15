"""Application settings and path-safety helpers for cine-pipeline."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from cine_pipeline.schemas import ModelsProfileConfig, ProviderMode

DEFAULT_LOCAL_LLM_BASE_URL = "http://127.0.0.1:11434/v1"
KNOWN_DEFAULT_LOCAL_LLM_URLS: frozenset[str] = frozenset(
    {
        "http://127.0.0.1:11434/v1",
        "http://localhost:11434/v1",
        "http://host.docker.internal:11434/v1",
        "http://ollama:11434/v1",
        "http://172.17.0.1:11434/v1",
    }
)


def derive_ollama_tags_url(base_url: str) -> str:
    """Validate *base_url* (`http`/`https`) and return its `{origin}/api/tags` URL."""
    clean = base_url.strip()
    if not clean:
        raise ValueError("base_url must not be empty")
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("base_url must be a valid http:// or https:// URL")
    trimmed = clean.rstrip("/")
    if trimmed.endswith("/chat/completions"):
        trimmed = trimmed[: -len("/chat/completions")]
    if trimmed.endswith("/v1"):
        trimmed = trimmed[:-3]
    return f"{trimmed}/api/tags"


def is_running_in_docker() -> bool:
    """Return True when executing inside a Docker container."""
    env_flag = os.environ.get("CINE_IN_DOCKER", "").strip().lower()
    if env_flag in ("1", "true", "yes"):
        return True
    if env_flag in ("0", "false", "no"):
        return False
    return Path("/.dockerenv").exists()


class AppSettings(BaseSettings):
    """Runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    local_llm_base_url: str = "http://127.0.0.1:11434/v1"
    local_llm_model: str = "qwen3:8b"

    hf_token: SecretStr | None = None
    cine_ui_password: SecretStr | None = None
    cine_api_token: SecretStr | None = None

    work_dir: Path = Path("work")
    models_dir: Path = Path("models")
    voice_bank_dir: Path = Path("assets/voice_bank")
    blind_mode: bool = True
    ui_host: str = "127.0.0.1"
    ui_port: int = 8000

    @field_validator("hf_token", "cine_ui_password", "cine_api_token", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def ollama_tags_url(self) -> str:
        """Return the Ollama `/api/tags` endpoint derived from `local_llm_base_url`."""
        return derive_ollama_tags_url(self.local_llm_base_url)

    def default_models_profile(self) -> ModelsProfileConfig:
        """Return default local-first `ModelsProfileConfig` using configured local LLM."""
        return ModelsProfileConfig.with_local_llm(
            api_base_url=self.local_llm_base_url,
            model_name=self.local_llm_model,
        )

    def env_llm_scope(self) -> str:
        """Return an environment-specific scope key for `LOCAL_LLM_BASE_URL` priority."""
        env_kind = "docker" if is_running_in_docker() else "native"
        clean_url = self.local_llm_base_url.strip().rstrip("/")
        return f"{env_kind}:{clean_url}"

    def secret_fallbacks(self) -> dict[str, str]:
        """Return non-empty optional secrets loaded from `.env` / settings."""
        mapping: dict[str, str] = {}
        for env_key, secret_val in (
            ("HF_TOKEN", self.hf_token),
            ("CINE_UI_PASSWORD", self.cine_ui_password),
            ("CINE_API_TOKEN", self.cine_api_token),
        ):
            if secret_val is not None:
                raw = secret_val.get_secret_value().strip()
                if raw:
                    mapping[env_key] = raw
        return mapping


def validate_path_within_root(path: Path | str, allowed_root: Path) -> Path:
    """Resolve *path* and ensure it remains strictly inside *allowed_root*."""
    root = allowed_root.resolve()
    raw = str(path)
    if not raw.strip():
        raise ValueError("Path must not be empty")

    # Reject explicit '..' traversal segments before resolving.
    posix_parts = PurePosixPath(raw.replace("\\", "/")).parts
    if ".." in posix_parts:
        raise ValueError("Path traversal ('..') is not permitted")

    candidate = Path(raw)
    target = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()

    if not target.is_relative_to(root):
        raise ValueError("Path escapes allowed root directory")
    return target


def apply_env_llm_priority(
    profile: ModelsProfileConfig,
    settings: AppSettings,
) -> ModelsProfileConfig:
    """Let `LOCAL_LLM_BASE_URL` override stale default URLs unless explicitly set for this env."""
    if (
        profile.llm.mode != ProviderMode.LOCAL_CUSTOM
        or profile.llm.provider_id != "openai_compat"
    ):
        return profile

    env_url = settings.local_llm_base_url.strip().rstrip("/")
    saved_url = (profile.llm.api_base_url or "").strip().rstrip("/")
    current_scope = settings.env_llm_scope()

    if not saved_url or (
        saved_url != env_url
        and saved_url in KNOWN_DEFAULT_LOCAL_LLM_URLS
        and profile.llm_url_env_scope != current_scope
    ):
        return profile.model_copy(
            update={
                "llm": profile.llm.model_copy(update={"api_base_url": settings.local_llm_base_url}),
            }
        )
    return profile


def get_settings() -> AppSettings:
    """Return a fresh `AppSettings` instance."""
    return AppSettings()
