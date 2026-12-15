"""Unit tests for Human-in-the-Loop review API (`/review`, `/audio_clip`) and stage reset."""

from __future__ import annotations

import io
import json
import threading
import time
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from cine_pipeline.api import create_app
from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.config import AppSettings
from cine_pipeline.schemas import (
    DubVoiceMode,
    PipelineJobConfig,
    PipelineStage,
    SpeakerVoiceAssignment,
    TranscriptSegment,
    TranslatedLine,
    VoiceBankEntry,
    VoiceEntryType,
    VoiceMatchResult,
)
from cine_pipeline.stages.s04_llm_translate import load_translated_lines
from cine_pipeline.state import StateStore
from cine_pipeline.voice_bank.store import VoiceBankStore


def _make_settings(tmp_path: Path) -> AppSettings:
    return AppSettings(
        _env_file=None,  # type: ignore[call-arg]
        work_dir=tmp_path / "work",
        models_dir=tmp_path / "models",
        voice_bank_dir=tmp_path / "voice_bank",
    )


def _write_pcm_wav(path: Path, duration_sec: float, *, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = max(1, int(round(duration_sec * sample_rate)))
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    samples = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _seed_voice_bank(settings: AppSettings) -> VoiceBankStore:
    store = VoiceBankStore(settings.voice_bank_dir)
    _write_pcm_wav(store.resolve_asset_path("cast/neo/ru_ref.wav"), 1.0)
    _write_pcm_wav(store.resolve_asset_path("cast/trinity/ru_ref.wav"), 1.0)
    _write_pcm_wav(store.resolve_asset_path("archetypes/arch_male_1/ru_ref.wav"), 1.0)
    store.upsert_entry(
        VoiceBankEntry(
            id="neo",
            display_name="Томас Андерсон",
            entry_type=VoiceEntryType.CAST,
            gender="male",
            age_group="adult",
            ru_ref_wav="cast/neo/ru_ref.wav",
            ru_ref_text="Привет, Морфеус.",
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="trinity",
            display_name="Тринити",
            entry_type=VoiceEntryType.CAST,
            gender="female",
            age_group="adult",
            ru_ref_wav="cast/trinity/ru_ref.wav",
            ru_ref_text="Иди за белым кроликом.",
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_male_1",
            display_name="Мужской архетип 1",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            age_group="adult",
            ru_ref_wav="archetypes/arch_male_1/ru_ref.wav",
            ru_ref_text="Тестовый архетип.",
        )
    )
    return store


def _seed_completed_job(settings: AppSettings, job_id: str = "job_review_01") -> Path:
    uploads_dir = settings.work_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    video_path = uploads_dir / "movie.mp4"
    video_path.write_bytes(b"fake-mp4")

    job_dir = settings.work_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    cfg = PipelineJobConfig(
        job_id=job_id,
        input_video=str(video_path),
        work_dir=str(settings.work_dir),
        voice_bank_dir=str(settings.voice_bank_dir),
        dub_voice_mode=DubVoiceMode.VOICE_BANK,
        blind_mode=True,
    )
    (job_dir / "job_config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    repaired_dir = job_dir / PipelineStage.LLM_TRANSLATE.value
    repaired_dir.mkdir(parents=True, exist_ok=True)
    segs = [
        TranscriptSegment(id=0, start=0.5, end=1.8, speaker="SPEAKER_00", text="Wake up, Neo."),
        TranscriptSegment(id=1, start=2.0, end=3.4, speaker="SPEAKER_00", text="Follow me."),
        TranscriptSegment(id=2, start=3.8, end=5.0, speaker="SPEAKER_01", text="Who is there?"),
    ]
    (repaired_dir / "transcript_repaired.json").write_text(
        json.dumps([s.model_dump(mode="json") for s in segs], indent=2),
        encoding="utf-8",
    )

    lines = [
        TranslatedLine(
            segment_id=0,
            start=0.5,
            end=1.8,
            speaker="SPEAKER_00",
            text_ru="Проснись, Нео.",
            accented_text_ru="Просн+ись, Н+ео.",
        ),
        TranslatedLine(
            segment_id=1,
            start=2.0,
            end=3.4,
            speaker="SPEAKER_00",
            text_ru="Иди за мной.",
            accented_text_ru="Ид+и за мн+ой.",
        ),
        TranslatedLine(
            segment_id=2,
            start=3.8,
            end=5.0,
            speaker="SPEAKER_01",
            text_ru="Кто там?",
            accented_text_ru="Кт+о т+ам?",
        ),
    ]
    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump(mode="json") for ln in lines], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    voice_map = VoiceMatchResult(
        assignments=[
            SpeakerVoiceAssignment(
                speaker_id="SPEAKER_00",
                voice_entry_id="arch_male_1",
                is_fallback_archetype=True,
                match_method="archetype_fallback",
                pitch_semitones=-0.7,
            ),
            SpeakerVoiceAssignment(
                speaker_id="SPEAKER_01",
                voice_entry_id="trinity",
                is_fallback_archetype=False,
                match_method="face",
                pitch_semitones=0.0,
            ),
        ],
        total_speakers=2,
        matched_cast_count=1,
        fallback_archetype_count=1,
    )
    map_text = voice_map.model_dump_json(indent=2)
    (job_dir / "speaker_voice_map.json").write_text(map_text, encoding="utf-8")
    s04c_dir = job_dir / PipelineStage.VOICE_MATCH.value
    s04c_dir.mkdir(parents=True, exist_ok=True)
    (s04c_dir / "summary.json").write_text(map_text, encoding="utf-8")

    with StateStore(job_dir / "state.db") as state:
        for st in (
            PipelineStage.EXTRACT.value,
            PipelineStage.AUDIO_STEMS.value,
            PipelineStage.ASR_DIARIZE.value,
            PipelineStage.LLM_TRANSLATE.value,
            PipelineStage.SUBTITLES.value,
            PipelineStage.VOICE_MATCH.value,
            PipelineStage.TTS_DUB.value,
            PipelineStage.MIX_VIDEO.value,
        ):
            state.mark_done(st, duration_sec=0.1)
        state.mark_done(PipelineStage.TTS_DUB.value, chunk_id="seg_000000")
        state.mark_done(PipelineStage.TTS_DUB.value, chunk_id="seg_000001")
        state.mark_done(PipelineStage.TTS_DUB.value, chunk_id="seg_000002")
    return job_dir


def test_review_get_and_post_updates_lines_voice_map_and_resets_downstream_stages(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    _seed_voice_bank(settings)
    job_dir = _seed_completed_job(settings)

    app = create_app(settings=settings)
    with TestClient(app) as client:
        # 1. GET /review returns lines, EN hints, current voice_id, and available_voices
        get_resp = client.get("/api/v1/jobs/job_review_01/review")
        assert get_resp.status_code == 200
        payload = get_resp.json()
        assert payload["job_id"] == "job_review_01"
        assert payload["has_audio"] is False
        assert len(payload["lines"]) == 3
        assert payload["lines"][0]["en_text"] == "Wake up, Neo."
        assert payload["lines"][0]["ru_text"] == "Проснись, Нео."
        assert payload["lines"][0]["voice_id"] == "arch_male_1"
        assert payload["lines"][0]["archetype"] == "arch_male_1"
        assert payload["lines"][2]["cast_id"] == "trinity"
        voice_ids = {v["id"] for v in payload["available_voices"]}
        assert voice_ids == {"neo", "trinity", "arch_male_1"}

        # 2. POST /review edits line 0 text and overrides line 1's voice only
        spoiler_ru = "СЕКРЕТНАЯ_РЕПЛИКА_991"
        post_resp = client.post(
            "/api/v1/jobs/job_review_01/review",
            json={
                "lines": [
                    {"id": 0, "ru_text": spoiler_ru, "voice_override": "arch_male_1"},
                    {"id": 1, "ru_text": "Иди за мной.", "voice_override": "neo"},
                ]
            },
        )
        assert post_resp.status_code == 200
        post_data = post_resp.json()
        assert post_data["review_saved"] is True
        assert post_data["edited_lines"] == 1
        assert post_data["voice_overrides_count"] == 1
        assert set(post_data["stages_reset"]) == {
            "s04b_subtitles",
            "s05_tts_dub",
            "s06_mix_video",
        }
        assert spoiler_ru not in json.dumps(post_data, ensure_ascii=False)

        # Verify persisted translated_lines.json and speaker_voice_map.json
        updated_lines = load_translated_lines(job_dir / "translated_lines.json")
        assert updated_lines[0].text_ru == spoiler_ru
        assert updated_lines[0].accented_text_ru is None
        assert updated_lines[0].voice_override is None
        assert updated_lines[1].voice_override == "neo"
        assert updated_lines[2].voice_override is None

        updated_map = VoiceMatchResult.model_validate_json(
            (job_dir / "speaker_voice_map.json").read_text(encoding="utf-8")
        )
        assert updated_map.line_voice_overrides == {"1": "neo"}
        summary_map = VoiceMatchResult.model_validate_json(
            (job_dir / "s04c_voice_match" / "summary.json").read_text(encoding="utf-8")
        )
        assert summary_map.line_voice_overrides == {"1": "neo"}

        # Verify S01..S04c remain done while S04b, S05 (incl. chunks), S06 are reset
        with StateStore(job_dir / "state.db") as state:
            for kept in (
                PipelineStage.EXTRACT.value,
                PipelineStage.AUDIO_STEMS.value,
                PipelineStage.ASR_DIARIZE.value,
                PipelineStage.LLM_TRANSLATE.value,
                PipelineStage.VOICE_MATCH.value,
            ):
                assert state.is_done(kept) is True
            for reset_st in (
                PipelineStage.SUBTITLES.value,
                PipelineStage.TTS_DUB.value,
                PipelineStage.MIX_VIDEO.value,
            ):
                assert state.is_done(reset_st) is False
            assert state.is_done(PipelineStage.TTS_DUB.value, chunk_id="seg_000000") is False

        # Zero-Spoiler check on pipeline.log and health_report.json
        log_text = (job_dir / "pipeline.log").read_text(encoding="utf-8")
        health_text = (job_dir / "health_report.json").read_text(encoding="utf-8")
        assert "review_saved" in log_text
        assert spoiler_ru not in log_text
        assert spoiler_ru not in health_text
        assert "Wake up, Neo." not in log_text

        # 3. Bulk update all lines of SPEAKER_00 to "neo" consolidates into speaker assignment
        bulk_resp = client.post(
            "/api/v1/jobs/job_review_01/review",
            json={
                "lines": [
                    {"id": 0, "voice_override": "neo"},
                    {"id": 1, "voice_override": "neo"},
                ]
            },
        )
        assert bulk_resp.status_code == 200
        assert bulk_resp.json()["voice_overrides_count"] == 0
        consolidated_map = VoiceMatchResult.model_validate_json(
            (job_dir / "speaker_voice_map.json").read_text(encoding="utf-8")
        )
        spk0 = next(a for a in consolidated_map.assignments if a.speaker_id == "SPEAKER_00")
        assert spk0.voice_entry_id == "neo"
        assert spk0.match_method == "manual_override"
        assert spk0.pitch_semitones == 0.0
        assert consolidated_map.line_voice_overrides == {}


def test_review_validation_errors_and_running_job_conflict(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    _seed_voice_bank(settings)
    _seed_completed_job(settings, job_id="job_val")

    started = threading.Event()
    release = threading.Event()

    def blocking_runner(
        job_cfg: PipelineJobConfig,
        job_dir: Path,
        _settings: AppSettings,
        state: StateStore,
        logger: BlindLogger,
    ) -> None:
        del job_cfg, job_dir, state, logger
        started.set()
        release.wait(timeout=5.0)

    app = create_app(settings=settings, job_runner=blocking_runner)
    with TestClient(app) as client:
        # Unknown voice_override -> 400
        assert (
            client.post(
                "/api/v1/jobs/job_val/review",
                json={"lines": [{"id": 0, "voice_override": "nonexistent_actor"}]},
            ).status_code
            == 400
        )
        # Unknown segment_id -> 400
        assert (
            client.post(
                "/api/v1/jobs/job_val/review",
                json={"lines": [{"id": 999, "ru_text": "Текст"}]},
            ).status_code
            == 400
        )
        # Empty ru_text -> 400
        assert (
            client.post(
                "/api/v1/jobs/job_val/review",
                json={"lines": [{"id": 0, "ru_text": "   "}]},
            ).status_code
            == 400
        )

        # Missing translated_lines.json -> 404
        empty_job_dir = settings.work_dir / "job_no_lines"
        empty_job_dir.mkdir(parents=True, exist_ok=True)
        cfg = PipelineJobConfig(
            job_id="job_no_lines",
            input_video=str(settings.work_dir / "uploads" / "movie.mp4"),
            work_dir=str(settings.work_dir),
            voice_bank_dir=str(settings.voice_bank_dir),
        )
        (empty_job_dir / "job_config.json").write_text(cfg.model_dump_json(), encoding="utf-8")
        assert client.get("/api/v1/jobs/job_no_lines/review").status_code == 404

        # Running job -> 409 Conflict
        resume_resp = client.post("/api/v1/jobs/job_val/resume")
        assert resume_resp.status_code == 200
        assert started.wait(timeout=3.0)
        try:
            conflict_resp = client.post(
                "/api/v1/jobs/job_val/review",
                json={"lines": [{"id": 0, "ru_text": "Обновлено"}]},
            )
            assert conflict_resp.status_code == 409
        finally:
            release.set()
            for _ in range(50):
                if client.get("/api/v1/jobs/job_val").json()["status"] not in ("running", "queued"):
                    break
                time.sleep(0.02)


def test_audio_clip_slices_wav_and_validates_bounds(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    job_dir = _seed_completed_job(settings, job_id="job_audio")

    app = create_app(settings=settings)
    with TestClient(app) as client:
        # Missing audio -> 404
        assert client.get("/api/v1/jobs/job_audio/audio_clip?start=0.0&end=1.0").status_code == 404

        # Write 3.0s WAV to s02_audio_stems/02_vocals_raw.wav
        vocals_raw = job_dir / PipelineStage.AUDIO_STEMS.value / "02_vocals_raw.wav"
        _write_pcm_wav(vocals_raw, 3.0, sample_rate=16000)

        # GET /review now reports has_audio=True
        assert client.get("/api/v1/jobs/job_audio/review").json()["has_audio"] is True

        # Valid 1.25s slice
        clip_resp = client.get("/api/v1/jobs/job_audio/audio_clip?start=0.5&end=1.75")
        assert clip_resp.status_code == 200
        assert clip_resp.headers["content-type"].startswith("audio/wav")
        with wave.open(io.BytesIO(clip_resp.content), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() == 16000
            dur = wf.getnframes() / float(wf.getframerate())
            assert abs(dur - 1.25) < 0.02

        # Invalid ranges -> 400
        assert client.get("/api/v1/jobs/job_audio/audio_clip?start=2.0&end=1.0").status_code == 400
        assert client.get("/api/v1/jobs/job_audio/audio_clip?start=0.0&end=40.0").status_code == 400
        assert client.get("/api/v1/jobs/job_audio/audio_clip?start=5.0&end=6.0").status_code == 400
