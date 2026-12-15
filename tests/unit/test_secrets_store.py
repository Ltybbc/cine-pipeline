"""Unit tests for SecretsStore masking, env precedence, and path traversal protection."""

from __future__ import annotations

from pathlib import Path

import pytest

from cine_pipeline.config import validate_path_within_root
from cine_pipeline.secrets_store import SecretsStore, is_secret_file


def test_secrets_store_set_get_delete_and_env_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    store = SecretsStore(tmp_path / ".secrets.json")
    assert store.get("HF_TOKEN") is None

    store.set("HF_TOKEN", "hf_file_secret_987654")
    assert store.get("HF_TOKEN") == "hf_file_secret_987654"

    monkeypatch.setenv("HF_TOKEN", "hf_env_override_123456")
    assert store.get("HF_TOKEN") == "hf_env_override_123456"

    assert store.delete("HF_TOKEN") is True
    assert store.delete("HF_TOKEN") is False


def test_secrets_store_list_masked_never_leaks_raw_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_file_secret = "sk-file-super-secret-value-998877"
    raw_env_secret = "hf_env_super_secret_token_445566"
    monkeypatch.setenv("HF_TOKEN", raw_env_secret)

    store = SecretsStore(tmp_path / ".secrets.json")
    store.set("OPENAI_API_KEY", raw_file_secret)

    masked = store.list_masked()
    serialized = str(masked)
    assert raw_file_secret not in serialized
    assert raw_env_secret not in serialized
    assert "super-secret" not in serialized
    assert "super_secret" not in serialized

    assert masked["HF_TOKEN"]["source"] == "env"
    assert masked["HF_TOKEN"]["masked"] is not None
    assert "****" in masked["HF_TOKEN"]["masked"]

    assert masked["OPENAI_API_KEY"]["source"] == "file"
    assert masked["OPENAI_API_KEY"]["masked"] is not None
    assert "****" in masked["OPENAI_API_KEY"]["masked"]


def test_validate_path_within_root(tmp_path: Path) -> None:
    root = tmp_path / "voice_bank"
    root.mkdir()
    ok_path = validate_path_within_root("cast/hero/ref.wav", root)
    assert ok_path.is_relative_to(root.resolve())

    with pytest.raises(ValueError):
        validate_path_within_root("../outside.wav", root)

    with pytest.raises(ValueError):
        validate_path_within_root("cast/../../outside.wav", root)

    with pytest.raises(ValueError):
        validate_path_within_root(tmp_path / "other_dir" / "file.wav", root)


def test_is_secret_file_detection() -> None:
    assert is_secret_file(Path("work/.secrets.json")) is True
    assert is_secret_file(".env") is True
    assert is_secret_file("assets/voice_bank/hero.json") is False


def test_secrets_store_env_fallbacks_from_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    raw_fallback = "hf_dotenv_fallback_secret_776655"
    store = SecretsStore(
        tmp_path / ".secrets.json",
        env_fallbacks={"HF_TOKEN": raw_fallback},
    )
    assert store.get("HF_TOKEN") == raw_fallback

    masked = store.list_masked()
    assert masked["HF_TOKEN"]["source"] == "env"
    assert masked["HF_TOKEN"]["masked"] is not None
    assert "****" in str(masked["HF_TOKEN"]["masked"])
    assert raw_fallback not in str(masked)
    assert "OPENROUTER_API_KEY" in masked
    assert "DEEPSEEK_API_KEY" in masked
