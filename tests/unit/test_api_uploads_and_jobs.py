"""Unit tests for chunked uploads, job lifecycle, path traversal guards, and Zero-Spoiler SSE."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from cine_pipeline.api import create_app
from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.config import AppSettings
from cine_pipeline.schemas import ModelsProfileConfig, PipelineJobConfig, PipelineStage
from cine_pipeline.state import StateStore


def _make_settings(tmp_path: Path) -> AppSettings:
    return AppSettings(
        _env_file=None,  # type: ignore[call-arg]
        work_dir=tmp_path / "work",
        models_dir=tmp_path / "models",
        voice_bank_dir=tmp_path / "voice_bank",
    )


def test_chunked_upload_three_chunks_assembles_exact_file(tmp_path: Path) -> None:
    app = create_app(settings=_make_settings(tmp_path))
    payload = b"A" * 1024 + b"B" * 1024 + b"C" * 452
    chunk_size = 1024

    with TestClient(app) as client:
        init_resp = client.post(
            "/api/v1/uploads/init",
            json={
                "filename": "movie_sample.mkv",
                "total_size": len(payload),
                "chunk_size": chunk_size,
            },
        )
        assert init_resp.status_code == 201
        init_data = init_resp.json()
        upload_id = init_data["upload_id"]
        total_chunks = init_data["total_chunks"]
        assert total_chunks == 3

        # Out-of-range chunk index rejected
        bad_idx = client.put(
            f"/api/v1/uploads/{upload_id}/chunk/99",
            content=b"abc",
        )
        assert bad_idx.status_code == 400

        # Invalid upload_id rejected
        bad_id = client.put("/api/v1/uploads/..bad/chunk/0", content=b"abc")
        assert bad_id.status_code == 400

        for idx in range(total_chunks):
            piece = payload[idx * chunk_size : (idx + 1) * chunk_size]
            put_resp = client.put(
                f"/api/v1/uploads/{upload_id}/chunk/{idx}",
                content=piece,
                headers={"Content-Type": "application/octet-stream"},
            )
            assert put_resp.status_code == 200
            assert put_resp.json()["bytes_written"] == len(piece)

        complete_resp = client.post(f"/api/v1/uploads/{upload_id}/complete")
        assert complete_resp.status_code == 200
        assembled_path = Path(complete_resp.json()["path"])
        assert assembled_path.exists()
        assert assembled_path.read_bytes() == payload


def test_jobs_lifecycle_artifacts_traversal_and_zero_spoiler_sse(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    uploads_dir = settings.work_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    video_file = uploads_dir / "sample.mp4"
    video_file.write_bytes(b"fake-mp4")

    # Pre-save custom models profile so POST /api/v1/jobs picks it up automatically.
    saved_profile = ModelsProfileConfig.with_local_llm(
        api_base_url="http://127.0.0.1:11434/v1",
        model_name="qwen3:14b",
    )
    (settings.work_dir / "models_profile.json").write_text(
        saved_profile.model_dump_json(indent=2),
        encoding="utf-8",
    )

    spoiler = "SECRET_SPOILER_TEXT"

    def fake_runner(
        job_cfg: PipelineJobConfig,
        job_dir: Path,
        _settings: AppSettings,
        state: StateStore,
        logger: BlindLogger,
    ) -> None:
        logger.log_stage_start(PipelineStage.EXTRACT.value)
        logger.log_text(spoiler, stage=PipelineStage.EXTRACT.value)
        logger.log_event(
            "chunk_done",
            stage=PipelineStage.LLM_TRANSLATE.value,
            metrics={"segments_count": 7, "character": spoiler},
        )
        state.mark_done(PipelineStage.EXTRACT.value, duration_sec=0.1)
        logger.log_stage_end(PipelineStage.EXTRACT.value, duration_sec=0.1, status="done")
        logger.update_health(total_segments=7, translated_lines=7)
        (job_dir / "ru_subtitles.srt").write_text(
            "1\n00:00:00,000 --> 00:00:01,000\nПривет\n",
            encoding="utf-8",
        )
        (job_dir / "output_final.mkv").write_bytes(b"fake-mkv")
        raise RuntimeError(spoiler)

    app = create_app(settings=settings, job_runner=fake_runner)

    with TestClient(app) as client:
        # Reject .. traversal in input_video and job_id
        assert (
            client.post(
                "/api/v1/jobs",
                json={"job_id": "bad/../id", "input_video": str(video_file)},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/jobs",
                json={"job_id": "job_bad_path", "input_video": "../outside.mp4"},
            ).status_code
            == 400
        )

        # Create job without explicit models -> inherits work/models_profile.json
        create_resp = client.post(
            "/api/v1/jobs",
            json={
                "job_id": "job_test_01",
                "input_video": str(video_file),
                "blind_mode": True,
            },
        )
        assert create_resp.status_code == 201

        # Wait briefly for worker thread to finish
        for _ in range(50):
            job_data = client.get("/api/v1/jobs/job_test_01").json()
            if job_data["status"] == "failed":
                break
            time.sleep(0.02)

        assert job_data["status"] == "failed"
        assert job_data["error_type"] == "RuntimeError"
        assert spoiler not in json.dumps(job_data)

        # Verify saved models_profile.json was inherited into job_config.json
        persisted_cfg = PipelineJobConfig.model_validate_json(
            (settings.work_dir / "job_test_01" / "job_config.json").read_text(encoding="utf-8")
        )
        assert persisted_cfg.models.llm.model_name == "qwen3:14b"

        # Health report endpoint must also be Zero-Spoiler
        health_resp = client.get("/api/v1/jobs/job_test_01/health")
        assert health_resp.status_code == 200
        assert spoiler not in health_resp.text
        assert health_resp.json()["total_segments"] == 7

        # SSE stream: headers + Zero-Spoiler + clean termination
        with client.stream("GET", "/api/v1/jobs/job_test_01/events") as sse_resp:
            assert sse_resp.status_code == 200
            assert sse_resp.headers["content-type"].startswith("text/event-stream")
            assert sse_resp.headers.get("x-accel-buffering") == "no"
            sse_body = "".join(sse_resp.iter_text())

        assert "event: snapshot" in sse_body
        assert "event: job_end" in sse_body
        assert spoiler not in sse_body

        # Artifact download & path-traversal rejection
        assert client.get("/api/v1/jobs/job_test_01/artifacts/output_final.mkv").status_code == 200
        assert client.get("/api/v1/jobs/job_test_01/artifacts/ru_subtitles.srt").status_code == 200
        assert (
            client.get("/api/v1/jobs/job_test_01/artifacts/..%2F.secrets.json").status_code == 400
        )

        # Reset stage and resume
        reset_resp = client.post("/api/v1/jobs/job_test_01/reset/s01_extract")
        assert reset_resp.status_code == 200
        assert "s01_extract" in reset_resp.json()["progress"]["pending_stages"]

        resume_resp = client.post("/api/v1/jobs/job_test_01/resume")
        assert resume_resp.status_code == 200


def test_jobs_security_active_progress_and_s04_substage_reset(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    uploads_dir = settings.work_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    uploaded = uploads_dir / "clip.mp4"
    uploaded.write_bytes(b"fake-mp4")
    secret_file = settings.work_dir / ".secrets.json"
    secret_file.write_text('{"OPENAI_API_KEY": "secret"}', encoding="utf-8")

    def ok_runner(
        job_cfg: PipelineJobConfig,
        job_dir: Path,
        _settings: AppSettings,
        state: StateStore,
        logger: BlindLogger,
    ) -> None:
        del job_cfg, job_dir
        for st in (
            PipelineStage.EXTRACT.value,
            PipelineStage.AUDIO_STEMS.value,
            PipelineStage.ASR_DIARIZE.value,
            PipelineStage.LLM_TRANSLATE.value,
            PipelineStage.SUBTITLES.value,
            PipelineStage.TTS_DUB.value,
            PipelineStage.MIX_VIDEO.value,
        ):
            state.mark_done(st, duration_sec=0.05)
        state.mark_done("s04_repair", chunk_id="block_000")
        state.mark_done("s04_glossary", chunk_id="block_000")
        state.mark_done("s04_translate", chunk_id="chunk_000")
        logger.update_health(total_segments=5)

    app = create_app(settings=settings, job_runner=ok_runner)
    with TestClient(app) as client:
        # Reject absolute path outside work_dir (e.g. /etc/passwd) and .secrets.json
        assert (
            client.post(
                "/api/v1/jobs",
                json={"job_id": "bad_abs", "input_video": "/etc/passwd"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/jobs",
                json={"job_id": "bad_sec", "input_video": ".secrets.json"},
            ).status_code
            == 400
        )

        # Relative uploads/... resolves to absolute path inside work_dir; voice_bank_dir forced
        create_resp = client.post(
            "/api/v1/jobs",
            json={
                "job_id": "job_sec_01",
                "input_video": "uploads/clip.mp4",
                "voice_bank_dir": "/tmp/evil_voice_bank",
                "enable_sub_sync": False,
                "dub_voice_mode": "source_clone",
            },
        )
        assert create_resp.status_code == 201

        for _ in range(50):
            job_data = client.get("/api/v1/jobs/job_sec_01").json()
            if job_data["status"] == "done":
                break
            time.sleep(0.02)

        assert job_data["status"] == "done"
        assert job_data["progress"]["percent"] == 100.0

        cfg = PipelineJobConfig.model_validate_json(
            (settings.work_dir / "job_sec_01" / "job_config.json").read_text(encoding="utf-8")
        )
        assert Path(cfg.input_video) == uploaded.resolve()
        assert cfg.voice_bank_dir == str(settings.voice_bank_dir)

        # Resetting s04_llm_translate also clears s04_repair/s04_glossary/s04_translate
        reset_resp = client.post("/api/v1/jobs/job_sec_01/reset/s04_llm_translate")
        assert reset_resp.status_code == 200
        reset_data = reset_resp.json()
        assert reset_data["status"] == "partial"
        assert "s04_llm_translate" in reset_data["progress"]["pending_stages"]
        with StateStore(settings.work_dir / "job_sec_01" / "state.db") as st:
            assert not st.is_done("s04_repair", chunk_id="block_000")
            assert not st.is_done("s04_glossary", chunk_id="block_000")
            assert not st.is_done("s04_translate", chunk_id="chunk_000")


def test_resume_job_syncs_updated_models_profile_and_logs_event(tmp_path: Path) -> None:
    from cine_pipeline.api.models import save_models_profile
    from cine_pipeline.schemas import ModelsProfileConfig, ProviderMode, StageProviderConfig

    settings = _make_settings(tmp_path)
    uploads_dir = settings.work_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    (uploads_dir / "clip.mp4").write_bytes(b"fake-mp4")

    seen_llm_models: list[tuple[str, str]] = []

    def runner(
        job_cfg: PipelineJobConfig,
        job_dir: Path,
        _settings: AppSettings,
        state: StateStore,
        logger: BlindLogger,
    ) -> None:
        del job_dir, logger
        seen_llm_models.append((job_cfg.models.llm.provider_id, job_cfg.models.llm.model_name))
        state.mark_done(PipelineStage.EXTRACT.value, duration_sec=0.05)

    # Save initial Gemini profile for job creation
    initial_profile = ModelsProfileConfig(
        llm=StageProviderConfig(
            mode=ProviderMode.EXTERNAL_API,
            provider_id="gemini",
            model_name="gemini-2.5-flash",
            secret_name="GEMINI_API_KEY",
        )
    )
    save_models_profile(settings, initial_profile)

    app = create_app(settings=settings, job_runner=runner)
    with TestClient(app) as client:
        create_resp = client.post(
            "/api/v1/jobs",
            json={
                "job_id": "job_resume_sync",
                "input_video": "uploads/clip.mp4",
                "blind_mode": True,
            },
        )
        assert create_resp.status_code == 201
        for _ in range(50):
            if client.get("/api/v1/jobs/job_resume_sync").json()["status"] in ("done", "partial"):
                break
            time.sleep(0.02)

        assert seen_llm_models == [("gemini", "gemini-2.5-flash")]

        # Switch global models_profile.json to local qwen3:8b and resume
        local_profile = ModelsProfileConfig()
        save_models_profile(settings, local_profile)

        resume_resp = client.post("/api/v1/jobs/job_resume_sync/resume")
        assert resume_resp.status_code == 200
        for _ in range(50):
            if len(seen_llm_models) >= 2:
                break
            time.sleep(0.02)

        assert seen_llm_models[-1] == ("openai_compat", "qwen3:8b")
        persisted_cfg = PipelineJobConfig.model_validate_json(
            (settings.work_dir / "job_resume_sync" / "job_config.json").read_text(encoding="utf-8")
        )
        assert persisted_cfg.models.llm.provider_id == "openai_compat"
        assert persisted_cfg.models.llm.model_name == "qwen3:8b"
        log_text = (settings.work_dir / "job_resume_sync" / "pipeline.log").read_text(
            encoding="utf-8"
        )
        assert "models_profile_synced" in log_text
        job_snapshot = client.get("/api/v1/jobs/job_resume_sync").json()
        assert job_snapshot["input_video"] == "uploads/clip.mp4"
        assert job_snapshot["config"]["input_video"] == "uploads/clip.mp4"
        assert job_snapshot["config"]["external_subtitle_path"] is None


def test_job_manager_marks_running_stage_failed_on_exception(tmp_path: Path) -> None:
    settings = AppSettings(work_dir=tmp_path / "work", models_dir=tmp_path / "models")
    settings.work_dir.mkdir(parents=True, exist_ok=True)
    upload = settings.work_dir / "uploads" / "clip.mp4"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes(b"mp4")

    def failing_runner(
        job_cfg: PipelineJobConfig,
        job_dir: Path,
        app_settings: AppSettings,
        state: StateStore,
        logger: BlindLogger,
    ) -> None:
        del job_cfg, job_dir, app_settings, state
        logger.log_stage_start("s04_llm_translate")
        raise RuntimeError("Simulated S04 crash")

    app = create_app(settings=settings, job_runner=failing_runner)
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/jobs",
            json={"job_id": "job_fail_clean", "input_video": "uploads/clip.mp4"},
        )
        assert resp.status_code == 201
        for _ in range(50):
            st = client.get("/api/v1/jobs/job_fail_clean").json()["status"]
            if st == "failed":
                break
            time.sleep(0.02)

        health = client.get("/api/v1/jobs/job_fail_clean/health").json()
        assert health["stage_statuses"]["s04_llm_translate"] == "failed"


def test_create_job_applies_quality_preset_and_exposes_config(tmp_path: Path) -> None:
    settings = AppSettings(work_dir=tmp_path / "work", models_dir=tmp_path / "models")
    settings.work_dir.mkdir(parents=True, exist_ok=True)
    upload = settings.work_dir / "uploads" / "clip.mp4"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes(b"mp4")

    app = create_app(settings=settings, job_runner=lambda *_a, **_kw: None)
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/jobs?start=false",
            json={
                "job_id": "job_preset_api",
                "input_video": "uploads/clip.mp4",
                "quality_preset": "cinema",
                "enable_video_stabilize": False,
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        cfg = data["config"]
        assert cfg["quality_preset"] == "cinema"
        assert cfg["audio_cleanup_mode"] == "full"
        assert cfg["deep_cast_anchoring"] is True
        assert cfg["enable_video_cleanup"] is True
        assert cfg["enable_video_stabilize"] is False
        assert cfg["max_llm_length_retries"] == 1
