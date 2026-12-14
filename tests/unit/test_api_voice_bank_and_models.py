"""Unit tests for voice bank API (CRUD, ZIP import/export, extract) and models/doctor API."""

from __future__ import annotations

import io
import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from cine_pipeline import cli
from cine_pipeline.api import create_app
from cine_pipeline.config import AppSettings
from cine_pipeline.providers.base import BaseProvider
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.schemas import ModelsProfileConfig, VoiceBankEntry, VoiceEntryType
from cine_pipeline.voice_bank import VoiceBankStore


class _FakeProvider(BaseProvider):
    def __init__(self, ok: bool = True, detail: str = "ready") -> None:
        self._ok = ok
        self._detail = detail

    def healthcheck(self) -> tuple[bool, str]:
        return (self._ok, self._detail)

    def unload(self) -> None:
        return None


def _make_settings(tmp_path: Path) -> AppSettings:
    return AppSettings(
        _env_file=None,  # type: ignore[call-arg]
        work_dir=tmp_path / "work",
        models_dir=tmp_path / "models",
        voice_bank_dir=tmp_path / "voice_bank",
    )


def test_voice_bank_crud_audio_export_and_zip_slip_rejection(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    store = VoiceBankStore(settings.voice_bank_dir)
    store.ensure_dirs()
    wav_path = store.cast_dir / "hero" / "ru_ref.wav"
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    # Place a forbidden secret file inside voice_bank dir to verify export_zip skips it
    (settings.voice_bank_dir / ".secrets.json").write_text(
        '{"OPENAI_API_KEY":"leak"}',
        encoding="utf-8",
    )

    app = create_app(settings=settings)
    with TestClient(app) as client:
        entry = VoiceBankEntry(
            id="hero",
            display_name="Герой",
            entry_type=VoiceEntryType.CAST,
            is_rumor=True,
            ru_ref_wav="cast/hero/ru_ref.wav",
            ru_ref_text="Тестовая реплика",
        )
        post_resp = client.post("/api/v1/voice-bank/entries", json=entry.model_dump(mode="json"))
        assert post_resp.status_code == 201

        list_resp = client.get("/api/v1/voice-bank")
        assert list_resp.status_code == 200
        assert len(list_resp.json()["cast"]) == 1
        assert list_resp.json()["cast"][0]["is_rumor"] is True

        audio_resp = client.get("/api/v1/voice-bank/audio/hero")
        assert audio_resp.status_code == 200
        assert audio_resp.headers["content-type"].startswith("audio/wav")

        # Export ZIP must exclude .secrets.json and .env
        export_resp = client.get("/api/v1/voice-bank/export")
        assert export_resp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(export_resp.content), "r") as zf:
            names = zf.namelist()
            assert "manifest.json" in names
            assert "cast/hero/ru_ref.wav" in names
            assert not any(".secrets.json" in n or ".env" in n for n in names)

        # Reject Zip Slip on import
        bad_zip_buf = io.BytesIO()
        with zipfile.ZipFile(bad_zip_buf, "w") as zf:
            zf.writestr("../evil.txt", "pwned")
            zf.writestr("manifest.json", json.dumps({"version": 1, "entries": []}))
        bad_import = client.post(
            "/api/v1/voice-bank/import",
            files={"file": ("evil.zip", bad_zip_buf.getvalue(), "application/zip")},
        )
        assert bad_import.status_code == 400

        # Valid import succeeds
        good_import = client.post(
            "/api/v1/voice-bank/import?merge=true",
            files={"file": ("voice_pack.zip", export_resp.content, "application/zip")},
        )
        assert good_import.status_code == 200
        assert good_import.json()["imported_entries"] == 1

        # Path traversal rejected in extract endpoint
        bad_extract = client.post(
            "/api/v1/voice-bank/extract",
            json={
                "entry_id": "evil",
                "display_name": "Evil",
                "ru_source_path": "../../outside.wav",
                "ru_ref_text": "текст",
            },
        )
        assert bad_extract.status_code == 400

        # Delete entry
        del_resp = client.delete("/api/v1/voice-bank/entries/hero")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True


def test_models_profile_local_files_healthcheck_and_doctor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    weight_file = settings.models_dir / "tts" / "custom_f5.pt"
    weight_file.parent.mkdir(parents=True, exist_ok=True)
    weight_file.write_bytes(b"weights")

    registry = ProviderRegistry(settings.default_models_profile(), models_dir=settings.models_dir)
    for stage_key in settings.default_models_profile().all_stages():
        registry.register_instance(stage_key, _FakeProvider(ok=True, detail="mock_ok"))

    # Mock CLI checks for /api/v1/system/doctor
    monkeypatch.setattr(cli.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            cmd,
            0,
            stdout="ffmpeg version 7.0\nvidstabdetect vidstabtransform\nh264_nvenc\nRTX 4090\n",
            stderr="",
        ),
    )

    class _FailClient:
        def __enter__(self) -> _FailClient:
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def get(self, *_args: Any, **_kwargs: Any) -> Any:
            raise httpx.ConnectError("offline")

    monkeypatch.setattr(cli, "make_http_client", lambda *_a, **_kw: _FailClient())

    app = create_app(settings=settings, registry=registry)
    with TestClient(app) as client:
        # Local files scan returns relative POSIX path
        files_resp = client.get("/api/v1/models/local-files")
        assert files_resp.status_code == 200
        assert files_resp.json()["files"][0]["path"] == "tts/custom_f5.pt"

        # Update profile and verify persistence
        new_profile = ModelsProfileConfig.with_local_llm(
            api_base_url="http://127.0.0.1:11434/v1",
            model_name="qwen3:14b",
        )
        put_resp = client.put(
            "/api/v1/models/profile",
            json=new_profile.model_dump(mode="json"),
        )
        assert put_resp.status_code == 200
        assert (settings.work_dir / "models_profile.json").exists()

        # Healthcheck picks up saved profile and runs on registry
        hc_resp = client.post("/api/v1/models/healthcheck", json={})
        assert hc_resp.status_code == 200
        assert hc_resp.json()["all_ok"] is True
        assert registry.profile.llm.model_name == "qwen3:14b"

        # Structured doctor report
        doc_resp = client.get("/api/v1/system/doctor")
        assert doc_resp.status_code == 200
        doc_data = doc_resp.json()
        assert doc_data["checks"]["ffmpeg"]["vidstab"] is True
        assert doc_data["checks"]["ffmpeg"]["nvenc"] is True
        assert doc_data["checks"]["sqlite_wal"]["journal_mode"] == "wal"

        # Verify all 4 U2 hardware presets + Cloud Gemini 4
        prof_resp = client.get("/api/v1/models/profile")
        assert prof_resp.status_code == 200
        presets = prof_resp.json()["presets"]
        assert set(presets.keys()) == {"local_8gb", "server_40gb", "server_80gb", "hybrid_gemini4"}
        assert presets["local_8gb"]["profile"]["vram_policy"] == "strict_unload"
        assert presets["local_8gb"]["profile"]["asr_primary"]["batch_size"] == 1
        assert presets["local_8gb"]["profile"]["audio_crowd"]["roformer_batch_size"] == 1
        assert presets["server_40gb"]["profile"]["vram_policy"] == "balanced_40gb"
        assert presets["server_40gb"]["profile"]["asr_primary"]["model_name"] == "large-v3"
        assert presets["server_40gb"]["profile"]["asr_primary"]["batch_size"] == 16
        assert presets["server_40gb"]["profile"]["audio_crowd"]["roformer_batch_size"] == 4
        assert presets["server_40gb"]["profile"]["llm"]["model_name"] == "gemma3:27b"
        assert presets["server_80gb"]["profile"]["vram_policy"] == "resident_80gb"
        assert presets["server_80gb"]["profile"]["asr_primary"]["batch_size"] == 32
        assert presets["server_80gb"]["profile"]["audio_crowd"]["roformer_batch_size"] == 8
        assert presets["hybrid_gemini4"]["profile"]["llm"]["provider_id"] == "gemini"
        assert presets["hybrid_gemini4"]["profile"]["llm"]["model_name"] == "gemini-4-hydrogen"
        assert presets["hybrid_gemini4"]["profile"]["llm"]["mode"] == "external_api"


def test_local_files_excludes_cache_and_ollama_and_extract_handles_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    (settings.models_dir / "cache" / "huggingface").mkdir(parents=True, exist_ok=True)
    (settings.models_dir / "cache" / "huggingface" / "blob.bin").write_bytes(b"x")
    (settings.models_dir / "ollama" / "blobs").mkdir(parents=True, exist_ok=True)
    (settings.models_dir / "ollama" / "blobs" / "sha256-abc").write_bytes(b"x")
    (settings.models_dir / "tts").mkdir(parents=True, exist_ok=True)
    (settings.models_dir / "tts" / "custom.safetensors").write_bytes(b"y")

    uploads_dir = settings.work_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    ru_src = uploads_dir / "actor.wav"
    ru_src.write_bytes(b"RIFF")

    app = create_app(settings=settings)
    with TestClient(app) as client:
        files_resp = client.get("/api/v1/models/local-files")
        assert files_resp.status_code == 200
        paths = [item["path"] for item in files_resp.json()["files"]]
        assert paths == ["tts/custom.safetensors"]

        def _raise_cpe(**_kwargs: Any) -> Any:
            raise subprocess.CalledProcessError(1, ["ffmpeg"])

        monkeypatch.setattr("cine_pipeline.api.voice_bank.extract_voice_bank_entry", _raise_cpe)
        err_500 = client.post(
            "/api/v1/voice-bank/extract",
            json={
                "entry_id": "actor_1",
                "display_name": "Actor 1",
                "ru_source_path": "uploads/actor.wav",
                "ru_ref_text": "SECRET_SPOILER_TEXT",
            },
        )
        assert err_500.status_code == 500
        assert "CalledProcessError" in err_500.json()["detail"]
        assert "SECRET_SPOILER_TEXT" not in err_500.text

        def _raise_val(**_kwargs: Any) -> Any:
            raise ValueError("SECRET_SPOILER_TEXT")

        monkeypatch.setattr("cine_pipeline.api.voice_bank.extract_voice_bank_entry", _raise_val)
        err_400 = client.post(
            "/api/v1/voice-bank/extract",
            json={
                "entry_id": "actor_1",
                "display_name": "Actor 1",
                "ru_source_path": "uploads/actor.wav",
                "ru_ref_text": "SECRET_SPOILER_TEXT",
            },
        )
        assert err_400.status_code == 400
        assert "SECRET_SPOILER_TEXT" not in err_400.text
