"""Optional secrets storage in `work/.secrets.json` with env priority and masking."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

DEFAULT_SECRET_KEYS: tuple[str, ...] = (
    "HF_TOKEN",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "ELEVENLABS_API_KEY",
    "CINE_UI_PASSWORD",
    "CINE_API_TOKEN",
)

FORBIDDEN_EXPORT_FILES: frozenset[str] = frozenset({".secrets.json", ".env"})


def is_secret_file(path: Path | str) -> bool:
    """Return True if *path* refers to a secret file that must never be exported."""
    return Path(path).name in FORBIDDEN_EXPORT_FILES


def mask_secret(value: str) -> str:
    """Return a non-reversible masked representation of *value*."""
    if len(value) <= 4:
        return "****"
    if len(value) <= 8:
        return f"{value[:2]}****"
    return f"{value[:4]}****{value[-2:]}"


class SecretsStore:
    """Manages optional API keys/tokens in `work/.secrets.json` with env override."""

    def __init__(
        self,
        secrets_path: Path = Path("work/.secrets.json"),
        *,
        env_fallbacks: Mapping[str, str] | None = None,
    ) -> None:
        self.secrets_path = secrets_path
        self._env_fallbacks: dict[str, str] = {}
        if env_fallbacks is not None:
            for key, val in env_fallbacks.items():
                clean_key = key.strip()
                clean_val = val.strip()
                if clean_key and clean_val:
                    self._env_fallbacks[clean_key] = clean_val

    def _read_file(self) -> dict[str, str]:
        if not self.secrets_path.exists():
            return {}
        try:
            raw = json.loads(self.secrets_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(raw, dict):
            return {}
        result: dict[str, str] = {}
        for key, val in raw.items():
            if isinstance(key, str) and isinstance(val, str) and val.strip():
                result[key] = val
        return result

    def _write_file(self, data: dict[str, str]) -> None:
        self.secrets_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.secrets_path.parent),
            prefix=".secrets.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_path, self.secrets_path)
            with contextlib.suppress(OSError):
                os.chmod(self.secrets_path, 0o600)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def get(self, key: str) -> str | None:
        """Return secret for *key*, prioritizing env vars, `.secrets.json`, then `.env`."""
        env_val = os.environ.get(key)
        if env_val is not None and env_val.strip():
            return env_val.strip()
        file_data = self._read_file()
        file_val = file_data.get(key)
        if file_val is not None and file_val.strip():
            return file_val.strip()
        fallback_val = self._env_fallbacks.get(key)
        if fallback_val is not None and fallback_val.strip():
            return fallback_val.strip()
        return None

    def set(self, key: str, value: str) -> None:
        """Persist *value* for *key* in `.secrets.json` atomically."""
        clean_key = key.strip()
        if not clean_key:
            raise ValueError("Secret key must not be empty")
        if not value.strip():
            raise ValueError("Secret value must not be empty")
        data = self._read_file()
        data[clean_key] = value.strip()
        self._write_file(data)

    def delete(self, key: str) -> bool:
        """Remove *key* from `.secrets.json` if present; return True if removed."""
        data = self._read_file()
        if key not in data:
            return False
        del data[key]
        self._write_file(data)
        return True

    def list_masked(
        self, extra_keys: Iterable[str] | None = None
    ) -> dict[str, dict[str, str | None]]:
        """Return `{key: {'source': ..., 'masked': ...}}` without ever exposing raw secrets."""
        file_data = self._read_file()
        ordered_keys: list[str] = list(DEFAULT_SECRET_KEYS)
        for key in file_data:
            if key not in ordered_keys:
                ordered_keys.append(key)
        for key in self._env_fallbacks:
            if key not in ordered_keys:
                ordered_keys.append(key)
        if extra_keys is not None:
            for key in extra_keys:
                if key not in ordered_keys:
                    ordered_keys.append(key)

        summary: dict[str, dict[str, str | None]] = {}
        for key in ordered_keys:
            env_val = os.environ.get(key)
            if env_val is not None and env_val.strip():
                summary[key] = {"source": "env", "masked": mask_secret(env_val.strip())}
                continue
            file_val = file_data.get(key)
            if file_val is not None and file_val.strip():
                summary[key] = {"source": "file", "masked": mask_secret(file_val.strip())}
                continue
            fallback_val = self._env_fallbacks.get(key)
            if fallback_val is not None and fallback_val.strip():
                summary[key] = {"source": "env", "masked": mask_secret(fallback_val.strip())}
                continue
            summary[key] = {"source": "unset", "masked": None}
        return summary
