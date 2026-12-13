"""Integration tests for crash-resilient SQLite WAL checkpoint & resume."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import (
    MockPipelineControls,
    build_mock_registry,
    generate_test_video,
    probe_mkv_streams,
)

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.providers.base import ProviderError
from cine_pipeline.schemas import DubVoiceMode, PipelineJobConfig, PipelineStage
from cine_pipeline.stages import (
    run_s01_extract,
    run_s02_audio_stems,
    run_s03_asr_diarize,
    run_s04_llm_translate,
    run_s04b_subtitles,
    run_s05_tts_dub,
    run_s06_mix_video,
)
from cine_pipeline.stages import s04_llm_translate as s04_mod
from cine_pipeline.state import StateStore


def _run_all_stages(
    cfg: PipelineJobConfig,
    job_dir: Path,
    controls: MockPipelineControls,
    models_dir: Path,
) -> None:
    registry = build_mock_registry(cfg.models, controls, models_dir=models_dir)
    logger = BlindLogger(
        job_id=cfg.job_id, blind_mode=cfg.blind_mode, log_path=job_dir / "pipeline.log"
    )
    with StateStore(job_dir / "state.db") as state:
        probe = run_s01_extract(cfg, job_dir, state, logger)
        stems = run_s02_audio_stems(cfg, job_dir, probe, registry, state, logger)
        transcript = run_s03_asr_diarize(cfg, job_dir, stems, registry, state, logger)
        run_s04_llm_translate(cfg, job_dir, transcript, registry, state, logger)
        run_s04b_subtitles(cfg, job_dir, None, state, logger)
        run_s05_tts_dub(cfg, job_dir, stems, registry, state, logger)
        run_s06_mix_video(cfg, job_dir, probe, stems, state, logger)


def test_crash_mid_s04_and_mid_s05_then_resume_skips_completed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Use 2s translation chunks so 3 lines spanning 0..4.4s split into chunk_0000 and chunk_0001.
    monkeypatch.setattr(s04_mod, "CHUNK_DURATION_SEC", 2.0)

    video_path = generate_test_video(tmp_path / "crash_input.mp4", duration_sec=5.0)
    work_dir = tmp_path / "work"
    job_id = "crash_resume_job"
    job_dir = work_dir / job_id
    models_dir = tmp_path / "models"

    cfg = PipelineJobConfig(
        job_id=job_id,
        input_video=str(video_path),
        work_dir=str(work_dir),
        dub_voice_mode=DubVoiceMode.SOURCE_CLONE,
        enable_tts_dub=True,
        enable_video_cleanup=False,
        enable_video_stabilize=False,
        blind_mode=True,
    )

    # Run 1: Crash mid-S04 on chunk 2 (index 1)
    controls = MockPipelineControls(crash_s04_chunk_index=1)
    with pytest.raises(ProviderError):
        _run_all_stages(cfg, job_dir, controls, models_dir)

    assert controls.calls.get("s03_asr_primary") == 1
    assert controls.calls.get("s04_translate_chunk_0") == 1
    assert controls.calls.get("s04_translate_chunk_1") is None

    with StateStore(job_dir / "state.db") as state:
        assert state.is_done(PipelineStage.EXTRACT.value) is True
        assert state.is_done(PipelineStage.AUDIO_STEMS.value) is True
        assert state.is_done(PipelineStage.ASR_DIARIZE.value) is True
        tr_stage = "s04_translate"
        assert state.is_done(tr_stage, "chunk_0000") is True
        assert state.is_done(tr_stage, "chunk_0001") is False

    # Run 2 (Resume #1): S04 completes, then crash mid-S05 on line 2 (segment_id=1)
    controls.crash_s04_chunk_index = None
    controls.crash_s05_segment_id = 1
    with pytest.raises(ProviderError):
        _run_all_stages(cfg, job_dir, controls, models_dir)

    # S02, S03, and S04 chunk_0000 must NOT be re-executed
    assert controls.calls.get("s02_crowd") == 1
    assert controls.calls.get("s03_asr_primary") == 1
    assert controls.calls.get("s04_translate_chunk_0") == 1
    assert controls.calls.get("s04_translate_chunk_1") == 1
    assert controls.calls.get("s05_tts_seg_0") == 1
    assert controls.calls.get("s05_tts_seg_1") is None

    with StateStore(job_dir / "state.db") as state:
        assert state.is_done(PipelineStage.LLM_TRANSLATE.value) is True
        assert state.is_done(PipelineStage.TTS_DUB.value, "seg_000000") is True
        assert state.is_done(PipelineStage.TTS_DUB.value, "seg_000001") is False

    # Run 3 (Resume #2): Clear S05 crash hook -> finishes S05 and S06 cleanly
    controls.crash_s05_segment_id = None
    _run_all_stages(cfg, job_dir, controls, models_dir)

    # Completed stages & chunks remained skipped
    assert controls.calls.get("s02_crowd") == 1
    assert controls.calls.get("s03_asr_primary") == 1
    assert controls.calls.get("s04_translate_chunk_0") == 1
    assert controls.calls.get("s04_translate_chunk_1") == 1
    assert controls.calls.get("s05_tts_seg_0") == 1
    assert controls.calls.get("s05_tts_seg_1") == 1
    assert controls.calls.get("s05_tts_seg_2") == 1

    out_mkv = job_dir / "output_final.mkv"
    assert out_mkv.is_file()
    probed = probe_mkv_streams(out_mkv)
    audio_streams = [s for s in probed["streams"] if s.get("codec_type") == "audio"]
    audio_langs = [s["tags"]["language"] for s in audio_streams]
    assert audio_langs == ["rus", "eng", "eng"]
    assert [s["tags"]["title"] for s in audio_streams] == [
        "Russian Dub",
        "Original Audio (Cleaned)",
        "Original Audio",
    ]
