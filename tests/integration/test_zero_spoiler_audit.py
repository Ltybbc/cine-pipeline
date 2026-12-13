"""End-to-end Zero-Spoiler security audit with 6 canary markers across CLI, API, SSE, and ZIP."""

from __future__ import annotations

import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from conftest import (
    MockPipelineControls,
    build_mock_registry,
    generate_test_video,
    write_pcm_wav,
)
from fastapi.testclient import TestClient

from cine_pipeline.api import create_app
from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.config import AppSettings
from cine_pipeline.schemas import DubVoiceMode, PipelineJobConfig, VoiceBankEntry, VoiceEntryType
from cine_pipeline.secrets_store import SecretsStore
from cine_pipeline.stages import (
    run_s01_extract,
    run_s02_audio_stems,
    run_s03_asr_diarize,
    run_s04_llm_translate,
    run_s04b_subtitles,
    run_s04c_voice_match,
    run_s05_tts_dub,
    run_s06_mix_video,
)
from cine_pipeline.state import StateStore
from cine_pipeline.voice_bank import VoiceBankStore

CANARIES: tuple[str, ...] = (
    "CANARY_ASR_EN_9182",
    "CANARY_GLOSSARY_TERM_4410",
    "CANARY_CHAR_NAME_7731",
    "CANARY_REF_TEXT_5529",
    "CANARY_RU_LINE_8804",
    "CANARY_API_SECRET_3391",
)


def _assert_no_canaries(text: str, *, context: str) -> None:
    for marker in CANARIES:
        assert marker not in text, f"Zero-Spoiler violation: '{marker}' leaked in {context}"


def _wait_for_terminal_job(
    client: TestClient, job_id: str, timeout_sec: float = 45.0
) -> dict[str, object]:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/jobs/{job_id}")
        assert resp.status_code == 200
        payload = resp.json()
        if payload["status"] in ("done", "failed"):
            return dict(payload)
        time.sleep(0.15)
    raise TimeoutError(f"Job '{job_id}' did not reach terminal state within {timeout_sec}s")


def test_zero_spoiler_end_to_end_audit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    work_dir = tmp_path / "work"
    models_dir = tmp_path / "models"
    bank_dir = tmp_path / "voice_bank"

    # Place decoy .env and .secrets.json inside voice_bank & work_dir to test export exclusion
    secrets = SecretsStore(work_dir / ".secrets.json")
    secrets.set("OPENAI_API_KEY", "CANARY_API_SECRET_3391")
    (bank_dir / ".env").parent.mkdir(parents=True, exist_ok=True)
    (bank_dir / ".env").write_text("OPENAI_API_KEY=CANARY_API_SECRET_3391\n", encoding="utf-8")
    (bank_dir / ".secrets.json").write_text(
        '{"OPENAI_API_KEY": "CANARY_API_SECRET_3391"}', encoding="utf-8"
    )

    # Configure VoiceBank entry containing char name + ref text canaries
    store = VoiceBankStore(bank_dir)
    write_pcm_wav(store.resolve_asset_path("cast/canary_actor/ru_ref.wav"), duration_sec=1.2)
    vp_path = store.resolve_asset_path("cast/canary_actor/vp.npy")
    vp_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(vp_path, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    store.upsert_entry(
        VoiceBankEntry(
            id="canary_actor",
            display_name="CANARY_CHAR_NAME_7731",
            entry_type=VoiceEntryType.CAST,
            gender="male",
            age_group="adult",
            ru_ref_wav="cast/canary_actor/ru_ref.wav",
            ru_ref_text="CANARY_REF_TEXT_5529",
            en_voiceprint_npy="cast/canary_actor/vp.npy",
        )
    )

    uploads_dir = work_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    video_path = generate_test_video(uploads_dir / "audit_input.mp4", duration_sec=4.0)

    controls_ok = MockPipelineControls(
        asr_lines=[
            (0.2, 1.8, "SPEAKER_00", "Whisper heard CANARY_ASR_EN_9182 in the room."),
            (2.0, 3.5, "SPEAKER_01", "Second line without secrets."),
        ],
        glossary_source_term="CANARY_GLOSSARY_TERM_4410",
        glossary_target_term="CANARY_RU_LINE_8804",
        speaker0_name="CANARY_CHAR_NAME_7731",
        speaker1_name="CANARY_CHAR_NAME_7731",
        ru_translations={
            0: "Перевод CANARY_RU_LINE_8804.",
            1: "Вторая реплика.",
        },
    )
    controls_fail = MockPipelineControls(
        crash_s03_exception_msg=(
            "Artificial failure containing " + " ".join(CANARIES)
        )
    )

    def _job_runner(
        job_cfg: PipelineJobConfig,
        job_dir: Path,
        app_settings: AppSettings,
        state: StateStore,
        logger: BlindLogger,
    ) -> None:
        ctrl = controls_fail if job_cfg.job_id == "audit_fail" else controls_ok
        reg = build_mock_registry(
            job_cfg.models,
            ctrl,
            models_dir=app_settings.models_dir,
            secrets=SecretsStore(app_settings.work_dir / ".secrets.json"),
        )
        probe = run_s01_extract(job_cfg, job_dir, state, logger)
        stems = run_s02_audio_stems(job_cfg, job_dir, probe, reg, state, logger)
        transcript = run_s03_asr_diarize(job_cfg, job_dir, stems, reg, state, logger)
        run_s04_llm_translate(job_cfg, job_dir, transcript, reg, state, logger)
        run_s04b_subtitles(job_cfg, job_dir, None, state, logger)
        run_s04c_voice_match(job_cfg, job_dir, transcript, reg, state, logger)
        run_s05_tts_dub(job_cfg, job_dir, stems, reg, state, logger)
        run_s06_mix_video(job_cfg, job_dir, probe, stems, state, logger)

    settings = AppSettings(
        _env_file=None,  # type: ignore[call-arg]
        work_dir=work_dir,
        models_dir=models_dir,
        voice_bank_dir=bank_dir,
        blind_mode=True,
    )
    app = create_app(settings=settings, job_runner=_job_runner)

    with TestClient(app) as client:
        # 1. Successful Mode 2 job
        create_ok = client.post(
            "/api/v1/jobs",
            json={
                "job_id": "audit_ok",
                "input_video": str(video_path),
                "dub_voice_mode": DubVoiceMode.VOICE_BANK.value,
                "enable_video_cleanup": False,
                "blind_mode": True,
            },
        )
        assert create_ok.status_code == 201
        status_ok = _wait_for_terminal_job(client, "audit_ok")
        assert status_ok["status"] == "done"

        sse_ok = client.get("/api/v1/jobs/audit_ok/events?once=true")
        assert sse_ok.status_code == 200
        _assert_no_canaries(sse_ok.text, context="SSE audit_ok")

        job_ok = client.get("/api/v1/jobs/audit_ok")
        assert job_ok.status_code == 200
        _assert_no_canaries(job_ok.text, context="GET /jobs/audit_ok")

        health_ok = client.get("/api/v1/jobs/audit_ok/health")
        assert health_ok.status_code == 200
        _assert_no_canaries(health_ok.text, context="GET /jobs/audit_ok/health")

        # 2. Failing job whose raw exception message contains ALL 6 canaries
        create_fail = client.post(
            "/api/v1/jobs",
            json={
                "job_id": "audit_fail",
                "input_video": str(video_path),
                "enable_video_cleanup": False,
                "blind_mode": True,
            },
        )
        assert create_fail.status_code == 201
        status_fail = _wait_for_terminal_job(client, "audit_fail")
        assert status_fail["status"] == "failed"

        sse_fail = client.get("/api/v1/jobs/audit_fail/events?once=true")
        assert sse_fail.status_code == 200
        _assert_no_canaries(sse_fail.text, context="SSE audit_fail")

        job_fail = client.get("/api/v1/jobs/audit_fail")
        assert job_fail.status_code == 200
        _assert_no_canaries(job_fail.text, context="GET /jobs/audit_fail")

        health_fail = client.get("/api/v1/jobs/audit_fail/health")
        assert health_fail.status_code == 200
        _assert_no_canaries(health_fail.text, context="GET /jobs/audit_fail/health")

        # 3. Secrets endpoint never returns raw API secret
        secrets_resp = client.get("/api/v1/secrets")
        assert secrets_resp.status_code == 200
        _assert_no_canaries(secrets_resp.text, context="GET /secrets")

        # 4. Exported ZIP must not contain .env, .secrets.json, or raw API secret
        export_resp = client.get("/api/v1/voice-bank/export")
        assert export_resp.status_code == 200
        exported_zip = tmp_path / "exported_audit.zip"
        exported_zip.write_bytes(export_resp.content)
        with zipfile.ZipFile(exported_zip, "r") as zf:
            names = zf.namelist()
            assert not any(Path(n).name in (".env", ".secrets.json") for n in names)
            for member in names:
                if member.endswith(".json"):
                    assert "CANARY_API_SECRET_3391" not in zf.read(member).decode("utf-8")

    # 5. Check stdout, stderr, pipeline.log, and health_report.json on disk
    captured = capsys.readouterr()
    _assert_no_canaries(captured.out, context="stdout")
    _assert_no_canaries(captured.err, context="stderr")

    for jid in ("audit_ok", "audit_fail"):
        log_file = work_dir / jid / "pipeline.log"
        health_file = work_dir / jid / "health_report.json"
        assert log_file.exists()
        assert health_file.exists()
        _assert_no_canaries(log_file.read_text(encoding="utf-8"), context=f"{jid}/pipeline.log")
        _assert_no_canaries(
            health_file.read_text(encoding="utf-8"), context=f"{jid}/health_report.json"
        )
