"""Unit tests for Zero-Spoiler BlindLogger and health_report.json generation."""

from __future__ import annotations

from pathlib import Path

import pytest

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.schemas import HealthReport


def test_blind_logger_suppresses_all_spoilers(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    log_file = tmp_path / "pipeline.log"
    report_file = tmp_path / "health_report.json"

    spoiler_transcript = "SPOILER_TRANSCRIPT_991"
    spoiler_character = "CHARACTER_NAME_X"
    spoiler_translation = "SECRET_RU_TRANSLATION"
    spoiler_exc = "SPOILER_IN_EXCEPTION_TEXT"

    logger = BlindLogger(job_id="job_blind_01", blind_mode=True, log_path=log_file)
    logger.log_stage_start("s03_asr_diarize")
    logger.log_text(spoiler_transcript, stage="s03_asr_diarize")
    logger.log_event(
        "chunk_done",
        stage="s04_llm_translate",
        metrics={
            "segments_count": 42,
            "character": spoiler_character,
            "translation": spoiler_translation,
            "status": "ok",
        },
    )
    logger.log_warning("llm_retry", stage="s04_llm_translate", detail=spoiler_translation)
    logger.log_error(RuntimeError(spoiler_exc), stage="s04_llm_translate")
    logger.log_stage_end("s03_asr_diarize", duration_sec=3.14, status="done")
    logger.update_health(total_segments=42, translated_lines=40, llm_retries=1)

    report = logger.write_health_report(report_file)
    captured = capsys.readouterr()
    log_contents = log_file.read_text(encoding="utf-8")
    report_contents = report_file.read_text(encoding="utf-8")

    all_outputs = "\n".join([captured.out, captured.err, log_contents, report_contents])
    for sentinel in (
        spoiler_transcript,
        spoiler_character,
        spoiler_translation,
        spoiler_exc,
    ):
        assert sentinel not in all_outputs

    parsed = HealthReport.model_validate_json(report_contents)
    assert parsed.blind_mode is True
    assert parsed.total_segments == 42
    assert parsed.translated_lines == 40
    assert parsed.llm_retries == 1
    assert parsed.warning_count == 1
    assert parsed.error_count == 1
    assert report.stage_statuses["s03_asr_diarize"] == "done"
    assert "RuntimeError" in log_contents


def test_blind_logger_restores_cumulative_health_report_after_resume(tmp_path: Path) -> None:
    from cine_pipeline.state import StateStore

    db_path = tmp_path / "state.db"
    with StateStore(db_path) as store:
        store.mark_done("s01_extract", duration_sec=1.2)
        store.mark_done(
            "s03_asr_diarize",
            duration_sec=4.5,
            metrics={
                "total_segments": 20,
                "suspect_segments": 2,
                "dropped_hallucinations": 1,
                "speakers_detected": 3,
                "speaker_collapse_warning": False,
                "high_suspect_rate_warning": False,
                "speech_coverage_pct": 62.5,
            },
        )
        store.mark_done(
            "s04_llm_translate",
            duration_sec=6.0,
            metrics={
                "repaired_segments": 1,
                "translated_lines": 19,
                "llm_retries": 2,
                "overflow_lines": 0,
                "gender_distribution": {"male": 2, "female": 1, "SECRET_CHAR_NAME": 1},
            },
        )

    # Simulate resume in a brand-new BlindLogger instance
    resumed_logger = BlindLogger(job_id="job_resume_health", blind_mode=True)
    with StateStore(db_path) as store:
        resumed_logger.restore_from_state(store)
        resumed_logger.update_health(
            tts_segments_synthesized=19,
            atempo_clamped_count=1,
            mean_atempo=1.06,
        )
        store.mark_done(
            "s05_tts_dub",
            duration_sec=5.0,
            metrics={
                "tts_segments_synthesized": 19,
                "atempo_clamped_count": 1,
                "mean_atempo": 1.06,
            },
        )

    report_path = tmp_path / "health_report.json"
    written = resumed_logger.write_health_report(report_path)
    raw_text = report_path.read_text(encoding="utf-8")
    assert "SECRET_CHAR_NAME" not in raw_text
    assert written.total_segments == 20
    assert written.translated_lines == 19
    assert written.tts_segments_synthesized == 19
    assert written.speech_coverage_pct == 62.5
    assert written.mean_atempo == 1.06
    assert written.gender_distribution == {"male": 2, "female": 1, "unknown": 1}
    assert written.stage_durations_sec == {
        "s01_extract": 1.2,
        "s03_asr_diarize": 4.5,
        "s04_llm_translate": 6.0,
    }
