"""Application settings and path-safety helpers for cine-pipeline."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from cine_pipeline.schemas import ModelsProfileConfig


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
        base = self.local_llm_base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return f"{base}/api/tags"

    def default_models_profile(self) -> ModelsProfileConfig:
        """Return default local-first `ModelsProfileConfig` using configured local LLM."""
        return ModelsProfileConfig.with_local_llm(
            api_base_url=self.local_llm_base_url,
            model_name=self.local_llm_model,
        )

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


def get_settings() -> AppSettings:
    """Return a fresh `AppSettings` instance."""
    return AppSettings()
