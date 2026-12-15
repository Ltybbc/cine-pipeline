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


def test_voice_bank_multipart_extract_and_enrich_embeddings_with_vram_unload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import numpy as np
    import numpy.typing as npt

    from cine_pipeline.providers.embeddings import BaseFaceProvider, BaseVoiceprintProvider
    from cine_pipeline.schemas import StageProviderConfig

    class _StubVP(BaseVoiceprintProvider):
        def __init__(self) -> None:
            super().__init__(StageProviderConfig(provider_id="pyannote", model_name="wespeaker"))
            self.calls = 0
            self.unload_calls = 0

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
            del audio_path
            self.calls += 1
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

        def unload(self) -> None:
            self.unload_calls += 1

    class _StubFace(BaseFaceProvider):
        def __init__(self) -> None:
            super().__init__(StageProviderConfig(provider_id="insightface", model_name="buffalo_l"))
            self.calls = 0
            self.unload_calls = 0

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_face_embeddings(self, image_path: Path) -> list[npt.NDArray[np.float32]]:
            self.calls += 1
            if "ref_01" in image_path.name:
                return [np.array([0.0, 1.0, 0.0], dtype=np.float32)]
            return [np.array([1.0, 0.0, 0.0], dtype=np.float32)]

        def unload(self) -> None:
            self.unload_calls += 1

    monkeypatch.setattr(
        "cine_pipeline.voice_bank.extractor.shutil.which",
        lambda name: "ffmpeg" if name == "ffmpeg" else None,
    )

    def fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"RIFF_MOCK")
        return None

    monkeypatch.setattr("cine_pipeline.voice_bank.extractor.subprocess.run", fake_run)

    settings = _make_settings(tmp_path)
    vp_stub = _StubVP()
    face_stub = _StubFace()
    # Use resident_80gb to prove API STILL unloads embedding providers with force=True!
    profile = ModelsProfileConfig(vram_policy="resident_80gb")
    registry = ProviderRegistry(profile, models_dir=settings.models_dir)
    registry.register_instance("voiceprint", vp_stub)
    registry.register_instance("face_recognition", face_stub)

    app = create_app(settings=settings, registry=registry)
    with TestClient(app) as client:
        # 1. Multipart /extract with ru_source_file + en_source_file + 2 face_files
        resp_ext = client.post(
            "/api/v1/voice-bank/extract",
            data={
                "entry_id": "full_hero",
                "display_name": "Full Hero",
                "entry_type": "cast",
                "gender": "male",
                "age_group": "adult",
                "ru_ref_text": "Реплика героя.",
                "start_sec": "0.0",
                "end_sec": "7.0",
                "en_start_sec": "1.0",
                "en_end_sec": "5.0",
            },
            files=[
                ("ru_source_file", ("ru.wav", b"RIFF_RU", "audio/wav")),
                ("en_source_file", ("en.wav", b"RIFF_EN", "audio/wav")),
                ("face_files", ("p1.jpg", b"JPG1", "image/jpeg")),
                ("face_files", ("p2.png", b"PNG2", "image/png")),
            ],
        )
        assert resp_ext.status_code == 200, resp_ext.text
        ext_data = resp_ext.json()
        assert ext_data["en_voiceprint_npy"] == "cast/full_hero/en_voiceprint.npy"
        assert ext_data["face_embedding_npy"] == "cast/full_hero/face_embedding.npy"
        assert len(ext_data["face_ref_images"]) == 2
        assert vp_stub.unload_calls == 1
        assert face_stub.unload_calls == 1

        # 2. Create RU-only entry `tony_stark` and enrich incrementally via /embeddings
        store = VoiceBankStore(settings.voice_bank_dir)
        ru_wav = store.resolve_asset_path("cast/tony_stark/ru_ref.wav")
        ru_wav.parent.mkdir(parents=True, exist_ok=True)
        ru_wav.write_bytes(b"RIFF_TONY")
        store.upsert_entry(
            VoiceBankEntry(
                id="tony_stark",
                display_name="Tony Stark",
                entry_type=VoiceEntryType.CAST,
                gender="male",
                ru_ref_wav="cast/tony_stark/ru_ref.wav",
                ru_ref_text="Я есть Железный человек.",
            )
        )

        # 2a. Add 2 face photos first
        resp_face = client.post(
            "/api/v1/voice-bank/entries/tony_stark/embeddings",
            files=[
                ("face_files", ("t1.jpg", b"JPG1", "image/jpeg")),
                ("face_files", ("t2.webp", b"WEBP2", "image/webp")),
            ],
        )
        assert resp_face.status_code == 200, resp_face.text
        d_face = resp_face.json()
        assert d_face["face_embedding_npy"] == "cast/tony_stark/face_embedding.npy"
        assert d_face["en_voiceprint_npy"] is None
        assert len(d_face["face_ref_images"]) == 2
        assert face_stub.unload_calls == 2
        assert vp_stub.unload_calls == 1

        # 2b. Add EN voiceprint later
        resp_en = client.post(
            "/api/v1/voice-bank/entries/tony_stark/embeddings",
            data={"en_start_sec": "2.0", "en_end_sec": "6.0"},
            files=[("en_source_file", ("tony_en.wav", b"RIFF_EN", "audio/wav"))],
        )
        assert resp_en.status_code == 200, resp_en.text
        d_en = resp_en.json()
        assert d_en["face_embedding_npy"] == "cast/tony_stark/face_embedding.npy"
        assert d_en["en_voiceprint_npy"] == "cast/tony_stark/en_voiceprint.npy"
        assert vp_stub.unload_calls == 2

        # 3. Error cases: 404 missing, 400 empty payload, 400 bad image format (blind safe)
        assert (
            client.post(
                "/api/v1/voice-bank/entries/missing_actor/embeddings",
                files=[("en_source_file", ("a.wav", b"x", "audio/wav"))],
            ).status_code
            == 404
        )
        empty_resp = client.post(
            "/api/v1/voice-bank/entries/tony_stark/embeddings",
            json={},
        )
        assert empty_resp.status_code == 400
        bad_fmt = client.post(
            "/api/v1/voice-bank/entries/tony_stark/embeddings",
            files=[("face_files", ("bad.txt", b"SECRET_NAME", "text/plain"))],
        )
        assert bad_fmt.status_code == 400
        assert "SECRET_NAME" not in bad_fmt.text


def test_u14_models_presets_ollama_tags_and_env_url_priority(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from cine_pipeline.api.models import load_saved_models_profile, save_models_profile
    from cine_pipeline.schemas import ProviderMode, StageProviderConfig

    # 1. Stale default 127.0.0.1 URL in saved profile is overridden by LOCAL_LLM_BASE_URL
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://host.docker.internal:11434/v1")
    monkeypatch.setenv("CINE_IN_DOCKER", "1")
    settings = _make_settings(tmp_path)
    stale_profile = ModelsProfileConfig.with_local_llm(
        api_base_url="http://127.0.0.1:11434/v1",
        model_name="qwen3:8b",
    )
    save_models_profile(settings, stale_profile)
    loaded = load_saved_models_profile(settings)
    assert loaded.llm.api_base_url == "http://host.docker.internal:11434/v1"

    # 2. Custom non-default URL (e.g. LM Studio :1234) is preserved
    custom_profile = ModelsProfileConfig.with_local_llm(
        api_base_url="http://127.0.0.1:1234/v1",
        model_name="qwen3:8b",
    )
    save_models_profile(settings, custom_profile)
    loaded_custom = load_saved_models_profile(settings)
    assert loaded_custom.llm.api_base_url == "http://127.0.0.1:1234/v1"

    # 3. Presets catalog + Ollama /api/tags + explicit PUT persistence in current env
    def fake_ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/tags"):
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "qwen3:8b", "size": 5200000000},
                        {"name": "gemma3:27b", "size": 17000000000},
                    ]
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(fake_ollama_handler)
    monkeypatch.setattr(
        "cine_pipeline.providers.presets.make_http_client",
        lambda _url, **kwargs: httpx.Client(transport=transport, headers=kwargs.get("headers")),
    )

    app = create_app(settings=settings)
    with TestClient(app) as client:
        presets_resp = client.get("/api/v1/models/presets")
        assert presets_resp.status_code == 200
        pdata = presets_resp.json()
        assert set(pdata["environment_profiles"].keys()) == {
            "windows_native",
            "docker_host_ollama",
            "docker_embedded_ollama",
            "cloud_api",
        }
        assert pdata["detected_environment"] == "docker_host_ollama"
        ep_urls = {ep["url"] for ep in pdata["endpoints"]}
        assert "http://127.0.0.1:11434/v1" in ep_urls
        assert "http://host.docker.internal:11434/v1" in ep_urls
        assert "http://127.0.0.1:1234/v1" in ep_urls
        assert "http://127.0.0.1:8000/v1" in ep_urls
        assert "llm" in pdata["stages"]
        assert "asr_primary" in pdata["stages"]
        assert "tts" in pdata["stages"]
        assert "gender_classifier" in pdata["stages"]
        assert "face_recognition" in pdata["stages"]

        tags_resp = client.get(
            "/api/v1/models/ollama-tags",
            params={"base_url": "http://127.0.0.1:11434/v1"},
        )
        assert tags_resp.status_code == 200
        tdata = tags_resp.json()
        assert tdata["ok"] is True
        assert [m["name"] for m in tdata["models"]] == ["qwen3:8b", "gemma3:27b"]

        bad_tags = client.get("/api/v1/models/ollama-tags", params={"base_url": "ftp://bad"})
        assert bad_tags.status_code == 400

        # Explicit PUT pins chosen default URL for this environment scope
        explicit_profile = ModelsProfileConfig(
            llm=StageProviderConfig(
                mode=loaded_custom.llm.mode,
                provider_id="openai_compat",
                api_base_url="http://127.0.0.1:11434/v1",
                model_name="qwen3:8b",
                extra_params={"think": False},
            )
        )
        put_resp = client.put(
            "/api/v1/models/profile",
            json=explicit_profile.model_dump(mode="json"),
        )
        assert put_resp.status_code == 200
        assert load_saved_models_profile(settings).llm.api_base_url == "http://127.0.0.1:11434/v1"

        # Cloud Gemini LLM profile in doctor must NOT probe Ollama /api/tags
        cloud_profile = ModelsProfileConfig(
            llm=StageProviderConfig(
                mode=ProviderMode.EXTERNAL_API,
                provider_id="gemini",
                model_name="gemini-2.5-flash",
                secret_name="GEMINI_API_KEY",
            )
        )
        save_models_profile(settings, cloud_profile)
        seen_ollama_calls: list[str] = []
        monkeypatch.setattr(
            "cine_pipeline.cli.check_ollama",
            lambda url, _m: seen_ollama_calls.append(url) or ("OK", "ok"),
        )
        doc_cloud = client.get("/api/v1/system/doctor")
        assert doc_cloud.status_code == 200
        assert seen_ollama_calls == []
        assert doc_cloud.json()["checks"]["ollama"]["provider"] == "gemini"

