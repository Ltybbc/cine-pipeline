"""End-to-end integration tests for Mode 1 and Mode 2 using real FFmpeg & FFprobe."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from conftest import (
    MockPipelineControls,
    build_mock_registry,
    generate_test_video,
    probe_mkv_streams,
    write_pcm_wav,
)

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.schemas import DubVoiceMode, PipelineJobConfig, VoiceBankEntry, VoiceEntryType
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


def _save_npy(store: VoiceBankStore, rel_posix: str, vec: list[float]) -> str:
    target = store.resolve_asset_path(rel_posix)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, np.array(vec, dtype=np.float32))
    return rel_posix


def test_e2e_mode1_subtitles_only_real_ffmpeg(tmp_path: Path) -> None:
    video_path = generate_test_video(tmp_path / "input_m1.mp4", duration_sec=4.5)
    work_dir = tmp_path / "work"
    job_id = "e2e_mode1"
    job_dir = work_dir / job_id

    cfg = PipelineJobConfig(
        job_id=job_id,
        input_video=str(video_path),
        work_dir=str(work_dir),
        enable_tts_dub=False,
        enable_video_cleanup=False,
        enable_video_stabilize=False,
        blind_mode=True,
    )
    controls = MockPipelineControls()
    registry = build_mock_registry(cfg.models, controls, models_dir=tmp_path / "models")
    logger = BlindLogger(job_id=job_id, blind_mode=True, log_path=job_dir / "pipeline.log")

    with StateStore(job_dir / "state.db") as state:
        probe = run_s01_extract(cfg, job_dir, state, logger)
        stems = run_s02_audio_stems(cfg, job_dir, probe, registry, state, logger)
        transcript = run_s03_asr_diarize(cfg, job_dir, stems, registry, state, logger)
        run_s04_llm_translate(cfg, job_dir, transcript, registry, state, logger)
        subs = run_s04b_subtitles(cfg, job_dir, None, state, logger)
        mix = run_s06_mix_video(cfg, job_dir, probe, stems, state, logger)

    assert subs.lines_exported == 3
    assert mix.has_ru_dub is False
    assert mix.has_cleaned_original_audio is True
    assert mix.original_cleaned_wav == "original_cleaned.wav"
    assert mix.has_original_audio is True
    assert mix.has_ass_subtitles is True
    assert mix.has_srt_subtitles is True

    out_mkv = job_dir / mix.output_final_mkv
    assert out_mkv.is_file()

    probed = probe_mkv_streams(out_mkv)
    streams = probed["streams"]
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    sub_streams = [s for s in streams if s.get("codec_type") == "subtitle"]

    assert len(video_streams) == 1
    assert len(audio_streams) == 2
    assert [s["tags"]["language"] for s in audio_streams] == ["eng", "eng"]
    assert [s["tags"]["title"] for s in audio_streams] == [
        "Original Audio (Cleaned)",
        "Original Audio",
    ]
    assert [s["disposition"]["default"] for s in audio_streams] == [1, 0]
    assert len(sub_streams) >= 1
    assert all(s["tags"]["language"] == "rus" for s in sub_streams)


def test_e2e_mode2_voice_bank_zip_and_dub_real_ffmpeg(tmp_path: Path) -> None:
    # Build source voice bank, export ZIP, and import into target voice bank
    src_bank = VoiceBankStore(tmp_path / "src_voice_bank")
    write_pcm_wav(src_bank.resolve_asset_path("cast/alex/ru_ref.wav"), duration_sec=1.5)
    vp_alex = _save_npy(src_bank, "cast/alex/vp.npy", [1.0, 0.0, 0.0])
    fe_alex = _save_npy(src_bank, "cast/alex/face.npy", [1.0, 0.0, 0.0])
    src_bank.upsert_entry(
        VoiceBankEntry(
            id="alex",
            display_name="Alex",
            entry_type=VoiceEntryType.CAST,
            gender="male",
            age_group="adult",
            ru_ref_wav="cast/alex/ru_ref.wav",
            ru_ref_text="Проверка голоса Алекс.",
            en_voiceprint_npy=vp_alex,
            face_embedding_npy=fe_alex,
        )
    )
    write_pcm_wav(
        src_bank.resolve_asset_path("archetypes/female_adult/ru_ref.wav"),
        duration_sec=1.5,
    )
    src_bank.upsert_entry(
        VoiceBankEntry(
            id="female_adult",
            display_name="Женский архетип",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="female",
            age_group="adult",
            ru_ref_wav="archetypes/female_adult/ru_ref.wav",
            ru_ref_text="Пример женского архетипа.",
        )
    )
    zip_path = tmp_path / "voice_pack.zip"
    src_bank.export_zip(zip_path)

    target_bank_dir = tmp_path / "target_voice_bank"
    target_bank = VoiceBankStore(target_bank_dir)
    imported = target_bank.import_zip(zip_path, merge=False)
    assert len(imported.entries) == 2

    video_path = generate_test_video(tmp_path / "input_m2.mp4", duration_sec=5.0)
    work_dir = tmp_path / "work"
    job_id = "e2e_mode2"
    job_dir = work_dir / job_id

    cfg = PipelineJobConfig(
        job_id=job_id,
        input_video=str(video_path),
        work_dir=str(work_dir),
        dub_voice_mode=DubVoiceMode.VOICE_BANK,
        voice_bank_dir=str(target_bank_dir),
        enable_tts_dub=True,
        enable_video_cleanup=False,
        enable_video_stabilize=False,
        blind_mode=True,
    )
    # Segment 0 is longer than slot (2.2s vs 1.2s) so real FFmpeg atempo executes
    controls = MockPipelineControls(tts_duration_by_id={0: 2.2, 1: 1.0, 2: 1.1})
    registry = build_mock_registry(cfg.models, controls, models_dir=tmp_path / "models")
    logger = BlindLogger(job_id=job_id, blind_mode=True, log_path=job_dir / "pipeline.log")

    with StateStore(job_dir / "state.db") as state:
        probe = run_s01_extract(cfg, job_dir, state, logger)
        stems = run_s02_audio_stems(cfg, job_dir, probe, registry, state, logger)
        transcript = run_s03_asr_diarize(cfg, job_dir, stems, registry, state, logger)
        run_s04_llm_translate(cfg, job_dir, transcript, registry, state, logger)
        run_s04b_subtitles(cfg, job_dir, None, state, logger)
        match_res = run_s04c_voice_match(cfg, job_dir, transcript, registry, state, logger)
        tts_res = run_s05_tts_dub(cfg, job_dir, stems, registry, state, logger)
        mix_res = run_s06_mix_video(cfg, job_dir, probe, stems, state, logger)

    assert match_res.matched_cast_count == 1
    assert match_res.fallback_archetype_count == 1
    assert tts_res.synthesized_lines == 3
    assert tts_res.atempo_adjusted_count >= 1
    assert mix_res.has_ru_dub is True
    assert mix_res.has_cleaned_original_audio is True
    assert mix_res.original_cleaned_wav == "original_cleaned.wav"
    assert mix_res.has_original_audio is True

    out_mkv = job_dir / mix_res.output_final_mkv
    assert out_mkv.is_file()

    probed = probe_mkv_streams(out_mkv)
    streams = probed["streams"]
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    sub_streams = [s for s in streams if s.get("codec_type") == "subtitle"]

    assert len(video_streams) == 1
    audio_langs = [s["tags"]["language"] for s in audio_streams]
    assert audio_langs == ["rus", "eng", "eng"]
    assert [s["tags"]["title"] for s in audio_streams] == [
        "Russian Dub",
        "Original Audio (Cleaned)",
        "Original Audio",
    ]
    assert [s["disposition"]["default"] for s in audio_streams] == [1, 0, 0]
    assert len(sub_streams) >= 1
    assert all(s["tags"]["language"] == "rus" for s in sub_streams)
