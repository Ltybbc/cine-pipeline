"""Stage 01: Media probing via ffprobe and extraction of source audio & subtitles."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.schemas import (
    AudioStreamInfo,
    MediaProbeResult,
    PipelineJobConfig,
    PipelineStage,
    SubtitleSource,
    SubtitleStreamInfo,
    VideoStreamInfo,
)
from cine_pipeline.state import StateStore

_TEXT_SUBTITLE_CODECS: frozenset[str] = frozenset(
    {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text"}
)
_ENGLISH_LANGS: frozenset[str] = frozenset({"en", "eng", "english"})


def parse_fps(rate_str: str | None) -> float:
    """Parse an ffprobe frame-rate fraction string like `'24000/1001'` into float."""
    if not rate_str or not rate_str.strip():
        return 24.0
    try:
        frac = Fraction(rate_str.strip())
        if frac <= 0:
            return 24.0
        return float(frac)
    except (ValueError, ZeroDivisionError):
        return 24.0


def probe_media(input_video: Path, *, ffprobe_bin: str | None = None) -> dict[str, Any]:
    """Run `ffprobe` on *input_video* and return parsed JSON metadata."""
    ffprobe = ffprobe_bin if ffprobe_bin is not None else shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe not found in PATH")

    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(input_video),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    data = json.loads(proc.stdout)
    if not isinstance(data, dict):
        raise ValueError("ffprobe returned non-object JSON payload")
    return data


def _extract_lang_and_title(stream: dict[str, Any]) -> tuple[str | None, str | None, bool]:
    tags = stream.get("tags")
    lang: str | None = None
    title: str | None = None
    if isinstance(tags, dict):
        raw_lang = tags.get("language")
        if isinstance(raw_lang, str) and raw_lang.strip():
            lang = raw_lang.strip().lower()
        raw_title = tags.get("title")
        if isinstance(raw_title, str) and raw_title.strip():
            title = raw_title.strip()
    disposition = stream.get("disposition")
    is_default = bool(isinstance(disposition, dict) and disposition.get("default") == 1)
    return lang, title, is_default


def parse_probe_payload(
    payload: dict[str, Any],
) -> tuple[
    VideoStreamInfo | None,
    list[AudioStreamInfo],
    list[SubtitleStreamInfo],
    float,
    str,
]:
    """Parse raw `ffprobe` JSON into typed stream info models, duration, and format name."""
    fmt = payload.get("format")
    duration_sec = 0.0
    format_name = ""
    if isinstance(fmt, dict):
        raw_dur = fmt.get("duration")
        if raw_dur is not None:
            try:
                duration_sec = max(0.0, float(raw_dur))
            except (TypeError, ValueError):
                duration_sec = 0.0
        raw_fmt_name = fmt.get("format_name")
        if isinstance(raw_fmt_name, str):
            format_name = raw_fmt_name

    video: VideoStreamInfo | None = None
    audio_streams: list[AudioStreamInfo] = []
    subtitle_streams: list[SubtitleStreamInfo] = []

    raw_streams = payload.get("streams")
    streams = raw_streams if isinstance(raw_streams, list) else []
    for stream in streams:
        if not isinstance(stream, dict):
            continue
        codec_type = str(stream.get("codec_type", "")).lower()
        codec_name = str(stream.get("codec_name", "unknown")).lower()
        index_raw = stream.get("index")
        if not isinstance(index_raw, int) or index_raw < 0:
            continue

        if codec_type == "video" and video is None:
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            if width > 0 and height > 0:
                fps = parse_fps(
                    stream.get("avg_frame_rate") or stream.get("r_frame_rate")
                )
                pix_fmt = stream.get("pix_fmt")
                video = VideoStreamInfo(
                    index=index_raw,
                    codec_name=codec_name,
                    width=width,
                    height=height,
                    fps=fps,
                    pix_fmt=str(pix_fmt) if pix_fmt is not None else None,
                )
        elif codec_type == "audio":
            lang, title, is_default = _extract_lang_and_title(stream)
            sr_raw = stream.get("sample_rate")
            sample_rate = int(sr_raw) if sr_raw is not None else None
            ch_raw = stream.get("channels")
            channels = int(ch_raw) if ch_raw is not None else None
            audio_streams.append(
                AudioStreamInfo(
                    index=index_raw,
                    codec_name=codec_name,
                    sample_rate=sample_rate,
                    channels=channels,
                    language=lang,
                    title=title,
                    is_default=is_default,
                )
            )
        elif codec_type == "subtitle":
            lang, title, is_default = _extract_lang_and_title(stream)
            subtitle_streams.append(
                SubtitleStreamInfo(
                    index=index_raw,
                    codec_name=codec_name,
                    language=lang,
                    title=title,
                    is_default=is_default,
                    is_text_based=codec_name in _TEXT_SUBTITLE_CODECS,
                )
            )

    return video, audio_streams, subtitle_streams, duration_sec, format_name


def select_audio_stream(streams: Sequence[AudioStreamInfo]) -> AudioStreamInfo | None:
    """Select the preferred audio stream: English -> default -> first."""
    if not streams:
        return None
    for stream in streams:
        if stream.language and stream.language.lower() in _ENGLISH_LANGS:
            return stream
    for stream in streams:
        if stream.is_default:
            return stream
    return streams[0]


def select_subtitle_stream(streams: Sequence[SubtitleStreamInfo]) -> SubtitleStreamInfo | None:
    """Select the preferred text-based subtitle stream: English -> default -> first."""
    text_streams = [s for s in streams if s.is_text_based]
    if not text_streams:
        return None
    for stream in text_streams:
        if stream.language and stream.language.lower() in _ENGLISH_LANGS:
            return stream
    for stream in text_streams:
        if stream.is_default:
            return stream
    return text_streams[0]


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def run_s01_extract(
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    state: StateStore,
    logger: BlindLogger,
) -> MediaProbeResult:
    """Run S01 media probe and extract source audio + optional embedded text subtitles."""
    stage = PipelineStage.EXTRACT.value

    if state.is_done(stage):
        probe_rel = state.get_artifact(stage, "probe_json")
        if probe_rel is not None:
            probe_file = job_dir / probe_rel
            if probe_file.exists():
                logger.log_event("stage_skipped", stage=stage)
                return MediaProbeResult.model_validate_json(
                    probe_file.read_text(encoding="utf-8")
                )

    input_video = Path(job_cfg.input_video)
    if not input_video.exists():
        exc = FileNotFoundError("Input media file does not exist")
        state.mark_failed(stage, error_code=type(exc).__name__)
        logger.log_error(exc, stage=stage, error_code="input_missing")
        raise exc

    logger.log_stage_start(stage)
    t0 = time.monotonic()

    try:
        payload = probe_media(input_video)
        video, audio_streams, subtitle_streams, duration_sec, format_name = parse_probe_payload(
            payload
        )
        selected_audio = select_audio_stream(audio_streams)
        if selected_audio is None:
            raise RuntimeError("No audio stream found in input media")

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("ffmpeg not found in PATH")

        stage_dir = job_dir / stage
        stage_dir.mkdir(parents=True, exist_ok=True)

        audio_rel = f"{stage}/source_audio.wav"
        audio_out = job_dir / audio_rel
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(input_video),
                "-vn",
                "-map",
                f"0:{selected_audio.index}",
                "-ac",
                "2",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(audio_out),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )

        extracted_sub_rel: str | None = None
        selected_sub: SubtitleStreamInfo | None = None
        if job_cfg.enable_subtitles_extract and job_cfg.subtitle_source in (
            SubtitleSource.AUTO,
            SubtitleSource.INTERNAL_EMBEDDED,
        ):
            selected_sub = select_subtitle_stream(subtitle_streams)
            if selected_sub is not None:
                extracted_sub_rel = f"{stage}/embedded_sub.srt"
                sub_out = job_dir / extracted_sub_rel
                subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-i",
                        str(input_video),
                        "-vn",
                        "-an",
                        "-map",
                        f"0:{selected_sub.index}",
                        "-c:s",
                        "srt",
                        str(sub_out),
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=True,
                )

        result = MediaProbeResult(
            duration_sec=duration_sec,
            format_name=format_name,
            video=video,
            audio_streams=audio_streams,
            subtitle_streams=subtitle_streams,
            selected_audio_stream_index=selected_audio.index,
            selected_subtitle_stream_index=selected_sub.index if selected_sub else None,
            extracted_audio_wav=audio_rel,
            extracted_subtitle_path=extracted_sub_rel,
        )

        probe_rel = f"{stage}/probe.json"
        _atomic_write_text(job_dir / probe_rel, result.model_dump_json(indent=2) + "\n")

        state.save_artifact(stage, "probe_json", probe_rel)
        state.save_artifact(stage, "source_audio", audio_rel)
        if extracted_sub_rel is not None:
            state.save_artifact(stage, "embedded_sub", extracted_sub_rel)

        elapsed = time.monotonic() - t0
        s01_metrics: dict[str, int | float] = {
            "media_duration_sec": round(duration_sec, 4),
            "audio_streams": len(audio_streams),
            "subtitle_streams": len(subtitle_streams),
        }
        state.mark_done(stage, duration_sec=elapsed, metrics=s01_metrics)
        logger.log_stage_end(
            stage,
            duration_sec=elapsed,
            status="done",
            metrics={
                "media_duration_sec": round(duration_sec, 2),
                "audio_streams": len(audio_streams),
                "subtitle_streams": len(subtitle_streams),
                "has_embedded_sub": extracted_sub_rel is not None,
            },
        )
        return result
    except Exception as exc:
        state.mark_failed(stage, error_code=type(exc).__name__)
        logger.log_error(exc, stage=stage)
        raise
