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
