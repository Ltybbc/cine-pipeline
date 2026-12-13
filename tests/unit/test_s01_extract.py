"""Unit tests for Stage 01 (ffprobe + audio/subtitle extraction)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.schemas import MediaProbeResult, PipelineJobConfig, PipelineStage
from cine_pipeline.stages.s01_extract import parse_fps, run_s01_extract
from cine_pipeline.state import StateStore


def test_parse_fps() -> None:
    assert abs(parse_fps("24000/1001") - 23.976023976) < 1e-6
    assert parse_fps("25") == 25.0
    assert parse_fps("0/0") == 24.0
    assert parse_fps(None) == 24.0


def test_s01_extract_selects_english_streams_and_resumes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    video_file = tmp_path / "input_movie.mkv"
    video_file.write_bytes(b"fake_mkv")
    job_dir = tmp_path / "work" / "job_s01"

    spoiler_stream_title = "SECRET_MOVIE_TITLE_SPOILER_999"
    probe_payload: dict[str, Any] = {
        "format": {"duration": "123.45", "format_name": "matroska,webm"},
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "avg_frame_rate": "24000/1001",
                "pix_fmt": "yuv420p",
            },
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "sample_rate": "48000",
                "channels": 2,
                "tags": {"language": "rus", "title": spoiler_stream_title},
                "disposition": {"default": 1},
            },
            {
                "index": 2,
                "codec_type": "audio",
                "codec_name": "eac3",
                "sample_rate": "48000",
                "channels": 6,
                "tags": {"language": "eng", "title": spoiler_stream_title},
                "disposition": {"default": 0},
            },
            {
                "index": 3,
                "codec_type": "subtitle",
                "codec_name": "hdmv_pgs_subtitle",
                "tags": {"language": "eng"},
                "disposition": {"default": 1},
            },
            {
                "index": 4,
                "codec_type": "subtitle",
                "codec_name": "subrip",
                "tags": {"language": "eng", "title": spoiler_stream_title},
                "disposition": {"default": 0},
            },
        ],
    }

    calls: list[list[str]] = []

    monkeypatch.setattr(
        "cine_pipeline.stages.s01_extract.shutil.which",
        lambda name: f"/usr/bin/{name}",
    )

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert kwargs.get("shell", False) is False
        assert kwargs.get("check") is True
        calls.append(cmd)
        if "ffprobe" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(probe_payload), stderr="")
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"RIFF_FAKE")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("cine_pipeline.stages.s01_extract.subprocess.run", fake_run)

    cfg = PipelineJobConfig(
        job_id="job_s01",
        input_video=str(video_file),
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    log_path = job_dir / "pipeline.log"
    logger = BlindLogger(job_id="job_s01", blind_mode=True, log_path=log_path)

    with StateStore(job_dir / "state.db") as state:
        result = run_s01_extract(cfg, job_dir, state, logger)

        assert isinstance(result, MediaProbeResult)
        assert result.selected_audio_stream_index == 2
        assert result.selected_subtitle_stream_index == 4
        assert result.extracted_audio_wav == "s01_extract/source_audio.wav"
        assert result.extracted_subtitle_path == "s01_extract/embedded_sub.srt"
        assert state.is_done(PipelineStage.EXTRACT.value) is True
        assert state.get_artifact(PipelineStage.EXTRACT.value, "source_audio") == (
            "s01_extract/source_audio.wav"
        )
        assert len(calls) == 3  # ffprobe + audio extract + sub extract

        # Zero-Spoiler check: stream title must not appear in stdout/stderr/log
        captured = capsys.readouterr()
        log_text = log_path.read_text(encoding="utf-8")
        assert spoiler_stream_title not in captured.out
        assert spoiler_stream_title not in captured.err
        assert spoiler_stream_title not in log_text

        # Resumability check: second run must skip subprocess calls completely
        calls.clear()
        resumed = run_s01_extract(cfg, job_dir, state, logger)
        assert len(calls) == 0
        assert resumed == result
