"""Stage 04b: Export Russian `.srt` and styled `.ass` subtitles (`pysubs2` + stdlib fallback)."""

from __future__ import annotations

import importlib
import json
import os
import re
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.schemas import (
    PipelineJobConfig,
    PipelineStage,
    SubtitlesExportResult,
    TranslatedLine,
)
from cine_pipeline.stages.s04_llm_translate import load_translated_lines
from cine_pipeline.state import StateStore

_WHITESPACE_RE = re.compile(r"\s+")
MIN_SUBTITLE_DURATION_SEC = 1.2
MIN_SUBTITLE_GAP_SEC = 0.05
DEFAULT_MAX_SUBTITLE_LINE_CHARS = 42
DEFAULT_MAX_SUBTITLE_LINES = 2


def sync_lines_with_s05_placements(
    lines: Sequence[TranslatedLine],
    job_dir: Path,
) -> tuple[list[TranslatedLine], int]:
    """Align subtitle cue timings with actual S05 `placed_start` and `final_dur_sec`."""
    seg_dir = job_dir / PipelineStage.TTS_DUB.value / "segments"
    if not seg_dir.is_dir():
        return (list(lines), 0)

    synced: list[TranslatedLine] = []
    synced_count = 0
    for line in lines:
        meta_path = seg_dir / f"seg_{line.segment_id:06d}.meta.json"
        if not meta_path.is_file():
            synced.append(line)
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            synced.append(line)
            continue
        raw_start = meta.get("placed_start")
        raw_dur = meta.get("final_dur_sec")
        if not isinstance(raw_start, int | float) or not isinstance(raw_dur, int | float):
            synced.append(line)
            continue
        dur_sec = float(raw_dur)
        if dur_sec <= 0.0:
            synced.append(line)
            continue
        new_start = round(max(0.0, float(raw_start)), 4)
        new_end = round(max(new_start, new_start + dur_sec), 4)
        if abs(new_start - line.start) > 1e-3 or abs(new_end - line.end) > 1e-3:
            synced_count += 1
        synced.append(line.model_copy(update={"start": new_start, "end": new_end}))
    return (synced, synced_count)


def _export_subtitle_files(
    ordered_lines: Sequence[TranslatedLine],
    *,
    srt_path: Path | None,
    ass_path: Path | None,
) -> bool:
    if srt_path is None and ass_path is None:
        return False
    used_pysubs2 = _export_with_pysubs2(
        ordered_lines,
        srt_path=srt_path,
        ass_path=ass_path,
    )
    if not used_pysubs2:
        if srt_path is not None:
            _write_srt_fallback(ordered_lines, srt_path)
        if ass_path is not None:
            _write_ass_fallback(ordered_lines, ass_path)
    return used_pysubs2


def resync_subtitles_to_dub_timeline(
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    *,
    state: StateStore | None = None,
    logger: BlindLogger | None = None,
) -> SubtitlesExportResult | None:
    """Re-export `.srt`/`.ass` aligned to S05 placed dub timings when S05 metas exist."""
    if not (job_cfg.export_srt or job_cfg.export_ass):
        return None
    lines_file = job_dir / "translated_lines.json"
    seg_dir = job_dir / PipelineStage.TTS_DUB.value / "segments"
    if not lines_file.is_file() or not seg_dir.is_dir():
        return None
    if not any(seg_dir.glob("seg_*.meta.json")):
        return None

    stage = PipelineStage.SUBTITLES.value
    srt_rel = "ru_subtitles.srt" if job_cfg.export_srt else None
    ass_rel = "ru_subtitles.ass" if job_cfg.export_ass else None
    srt_path = (job_dir / srt_rel) if srt_rel is not None else None
    ass_path = (job_dir / ass_rel) if ass_rel is not None else None
    summary_path = job_dir / stage / "summary.json"

    raw_lines = load_translated_lines(lines_file)
    synced_lines, synced_count = sync_lines_with_s05_placements(raw_lines, job_dir)
    ordered_lines = split_long_subtitle_cues(synced_lines)
    ordered_lines = enforce_min_subtitle_duration(ordered_lines)

    used_pysubs2 = _export_subtitle_files(
        ordered_lines,
        srt_path=srt_path,
        ass_path=ass_path,
    )
    if state is not None:
        if srt_rel is not None:
            state.save_artifact(stage, "ru_subtitles_srt", srt_rel)
        if ass_rel is not None:
            state.save_artifact(stage, "ru_subtitles_ass", ass_rel)

    result = SubtitlesExportResult(
        srt_path=srt_rel,
        ass_path=ass_rel,
        lines_exported=len(ordered_lines),
        used_pysubs2=used_pysubs2,
    )
    _atomic_write_text(summary_path, result.model_dump_json(indent=2) + "\n")
    if logger is not None:
        logger.log_event(
            "subtitles_resynced_to_dub",
            stage=stage,
            metrics={
                "synced_lines": synced_count,
                "lines_exported": len(ordered_lines),
            },
        )
    return result


def split_long_subtitle_cues(
    lines: Sequence[TranslatedLine],
    *,
    max_line_chars: int = DEFAULT_MAX_SUBTITLE_LINE_CHARS,
    max_lines: int = DEFAULT_MAX_SUBTITLE_LINES,
) -> list[TranslatedLine]:
    """Split cues exceeding *max_lines* into consecutive <=2-line cues with proportional timing."""
    if not lines or max_lines < 1 or max_line_chars < 1:
        return list(lines)

    out: list[TranslatedLine] = []
    for line in lines:
        wrapped = wrap_subtitle_text(
            line.text_ru, max_line_chars=max_line_chars, max_lines=max_lines
        )
        if len(wrapped) <= max_lines:
            out.append(line)
            continue

        chunks_text: list[str] = []
        for idx in range(0, len(wrapped), max_lines):
            group = wrapped[idx : idx + max_lines]
            chunk_str = " ".join(part.strip() for part in group if part.strip()).strip()
            if chunk_str:
                chunks_text.append(chunk_str)

        if len(chunks_text) <= 1:
            out.append(line)
            continue

        start = max(0.0, float(line.start))
        end = max(start, float(line.end))
        total_dur = max(0.0, end - start)
        total_chars = sum(max(1, len(c)) for c in chunks_text)
        cursor = start
        for idx, chunk_str in enumerate(chunks_text):
            if idx == len(chunks_text) - 1:
                c_end = end
            else:
                frac = max(1, len(chunk_str)) / float(total_chars)
                c_end = min(end, cursor + total_dur * frac)
            out.append(
                line.model_copy(
                    update={
                        "start": round(cursor, 4),
                        "end": round(max(cursor, c_end), 4),
                        "text_ru": chunk_str,
                    }
                )
            )
            cursor = c_end
    return out


def enforce_min_subtitle_duration(
    lines: Sequence[TranslatedLine],
    *,
    min_duration_sec: float = MIN_SUBTITLE_DURATION_SEC,
    min_gap_sec: float = MIN_SUBTITLE_GAP_SEC,
) -> list[TranslatedLine]:
    """Extend short subtitle cues to >= `min_duration_sec` without overlapping the next cue."""
    ordered = sorted(lines, key=lambda ln: (ln.start, ln.end, ln.segment_id))
    adjusted: list[TranslatedLine] = []
    total = len(ordered)

    for idx, line in enumerate(ordered):
        start = max(0.0, line.start)
        end = max(start, line.end)
        target_end = start + min_duration_sec

        if end < target_end:
            if idx + 1 < total:
                next_start = max(0.0, ordered[idx + 1].start)
                max_allowed_end = next_start - min_gap_sec
                new_end = max(end, min(target_end, max_allowed_end))
            else:
                new_end = target_end
        else:
            new_end = end

        adjusted.append(
            line.model_copy(
                update={
                    "start": start,
                    "end": round(new_end, 4),
                }
            )
        )
    return adjusted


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


def wrap_subtitle_text(
    text: str,
    *,
    max_line_chars: int = 42,
    max_lines: int = 2,
) -> list[str]:
    """Wrap Russian subtitle text cleanly at word boundaries without dropping words."""
    clean = _WHITESPACE_RE.sub(" ", text.replace("\r", " ").replace("\n", " ")).strip()
    if not clean:
        return []
    if len(clean) <= max_line_chars:
        return [clean]

    words = clean.split(" ")
    if max_lines == 2 and len(clean) <= max_line_chars * 2 + 4 and len(words) >= 2:
        best_split: tuple[int, str, str] | None = None
        for idx in range(1, len(words)):
            left = " ".join(words[:idx])
            right = " ".join(words[idx:])
            if len(left) <= max_line_chars and len(right) <= max_line_chars:
                diff = abs(len(left) - len(right))
                if best_split is None or diff < best_split[0]:
                    best_split = (diff, left, right)
        if best_split is not None:
            return [best_split[1], best_split[2]]

    lines: list[str] = []
    current = ""
    for word in words:
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_line_chars:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _format_srt_ts(sec: float) -> str:
    clamped_ms = max(0, int(round(sec * 1000.0)))
    hours, rem = divmod(clamped_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _format_ass_ts(sec: float) -> str:
    clamped_cs = max(0, int(round(sec * 100.0)))
    hours, rem = divmod(clamped_cs, 360_000)
    minutes, rem = divmod(rem, 6_000)
    seconds, centis = divmod(rem, 100)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}.{centis:02d}"


def _escape_ass_text(text: str) -> str:
    wrapped = wrap_subtitle_text(text)
    escaped_lines = [line.replace("{", r"\{").replace("}", r"\}") for line in wrapped]
    return r"\N".join(escaped_lines)


def _format_srt_text(text: str) -> str:
    return "\n".join(wrap_subtitle_text(text))


def _write_srt_fallback(lines: Sequence[TranslatedLine], output_path: Path) -> None:
    blocks: list[str] = []
    for idx, line in enumerate(lines, start=1):
        start = max(0.0, line.start)
        end = max(start, line.end)
        body = _format_srt_text(line.text_ru)
        if not body:
            continue
        blocks.append(f"{idx}\n{_format_srt_ts(start)} --> {_format_srt_ts(end)}\n{body}\n")
    content = "\n".join(blocks)
    if content and not content.endswith("\n"):
        content += "\n"
    _atomic_write_text(output_path, content)


def _write_ass_fallback(lines: Sequence[TranslatedLine], output_path: Path) -> None:
    header = "\n".join(
        [
            "[Script Info]",
            "; Script generated by cine-pipeline",
            "ScriptType: v4.00+",
            "PlayResX: 1920",
            "PlayResY: 1080",
            "WrapStyle: 0",
            "ScaledBorderAndShadow: yes",
            "Collisions: Normal",
            "",
            "[V4+ Styles]",
            (
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding"
            ),
            (
                "Style: Default,DejaVu Sans,54.0,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,"
                "0,0,0,0,100.0,100.0,0.0,0.0,1,2.5,1.5,2,80,80,52,1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )
    events: list[str] = []
    for line in lines:
        start = max(0.0, line.start)
        end = max(start, line.end)
        body = _escape_ass_text(line.text_ru)
        if not body:
            continue
        speaker = line.speaker.replace(",", " ").strip()
        events.append(
            f"Dialogue: 0,{_format_ass_ts(start)},{_format_ass_ts(end)},"
            f"Default,{speaker},0,0,0,,{body}"
        )
    content = header + ("\n" + "\n".join(events) if events else "") + "\n"
    _atomic_write_text(output_path, content)


def _export_with_pysubs2(
    lines: Sequence[TranslatedLine],
    *,
    srt_path: Path | None,
    ass_path: Path | None,
) -> bool:
    try:
        pysubs2 = importlib.import_module("pysubs2")
    except ImportError:
        return False

    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = "1920"
    subs.info["PlayResY"] = "1080"
    subs.info["WrapStyle"] = "0"
    subs.info["ScaledBorderAndShadow"] = "yes"

    subs.styles["Default"] = pysubs2.SSAStyle(
        fontname="DejaVu Sans",
        fontsize=54.0,
        primarycolor=pysubs2.Color(255, 255, 255, 0),
        secondarycolor=pysubs2.Color(255, 255, 0, 0),
        outlinecolor=pysubs2.Color(0, 0, 0, 0),
        backcolor=pysubs2.Color(0, 0, 0, 128),
        bold=False,
        borderstyle=1,
        outline=2.5,
        shadow=1.5,
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=80,
        marginr=80,
        marginv=52,
    )

    for line in lines:
        wrapped = wrap_subtitle_text(line.text_ru)
        if not wrapped:
            continue
        start_ms = max(0, int(round(line.start * 1000.0)))
        end_ms = max(start_ms, int(round(line.end * 1000.0)))
        subs.append(
            pysubs2.SSAEvent(
                start=start_ms,
                end=end_ms,
                text=r"\N".join(wrapped),
                style="Default",
                name=line.speaker,
            )
        )
    subs.sort()

    for target_path, fmt in ((srt_path, "srt"), (ass_path, "ass")):
        if target_path is None:
            continue
        target_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(target_path.parent),
            prefix=f".{target_path.name}.",
            suffix=f".{fmt}.tmp",
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            subs.save(str(tmp_path), encoding="utf-8", format_=fmt)
            os.replace(tmp_path, target_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    return True


def run_s04b_subtitles(
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    translated_lines: Sequence[TranslatedLine] | None,
    state: StateStore,
    logger: BlindLogger,
) -> SubtitlesExportResult:
    """Export Russian `.srt` and styled `.ass` subtitles in `job_dir`."""
    stage = PipelineStage.SUBTITLES.value
    srt_rel = "ru_subtitles.srt" if job_cfg.export_srt else None
    ass_rel = "ru_subtitles.ass" if job_cfg.export_ass else None
    srt_path = (job_dir / srt_rel) if srt_rel is not None else None
    ass_path = (job_dir / ass_rel) if ass_rel is not None else None
    summary_path = job_dir / stage / "summary.json"

    outputs_ready = (
        (srt_path is None or srt_path.exists())
        and (ass_path is None or ass_path.exists())
        and summary_path.exists()
    )
    if state.is_done(stage) and outputs_ready:
        logger.log_event("stage_skipped", stage=stage)
        return SubtitlesExportResult.model_validate_json(summary_path.read_text(encoding="utf-8"))

    logger.log_stage_start(stage)
    t0 = time.monotonic()

    if translated_lines is None:
        lines_file = job_dir / "translated_lines.json"
        if not lines_file.exists():
            exc = FileNotFoundError("translated_lines.json from S04 is missing")
            state.mark_failed(stage, error_code=type(exc).__name__)
            logger.log_error(exc, stage=stage, error_code="translated_lines_missing")
            raise exc
        ordered_lines = load_translated_lines(lines_file)
        ordered_lines, _ = sync_lines_with_s05_placements(ordered_lines, job_dir)
    else:
        ordered_lines = list(translated_lines)

    ordered_lines = split_long_subtitle_cues(ordered_lines)
    ordered_lines = enforce_min_subtitle_duration(ordered_lines)

    used_pysubs2 = False
    if srt_path is not None or ass_path is not None:
        try:
            used_pysubs2 = _export_subtitle_files(
                ordered_lines,
                srt_path=srt_path,
                ass_path=ass_path,
            )
        except Exception as exc:
            state.mark_failed(stage, error_code=type(exc).__name__)
            logger.log_error(exc, stage=stage, error_code="subtitle_export_failed")
            raise

    if srt_rel is not None:
        state.save_artifact(stage, "ru_subtitles_srt", srt_rel)
    if ass_rel is not None:
        state.save_artifact(stage, "ru_subtitles_ass", ass_rel)

    result = SubtitlesExportResult(
        srt_path=srt_rel,
        ass_path=ass_rel,
        lines_exported=len(ordered_lines),
        used_pysubs2=used_pysubs2,
    )
    _atomic_write_text(summary_path, result.model_dump_json(indent=2) + "\n")

    elapsed = time.monotonic() - t0
    state.mark_done(stage, duration_sec=elapsed, metrics={"lines_exported": len(ordered_lines)})
    logger.log_stage_end(
        stage,
        duration_sec=elapsed,
        status="done",
        metrics={
            "lines_exported": len(ordered_lines),
            "exported_srt": srt_rel is not None,
            "exported_ass": ass_rel is not None,
            "used_pysubs2": used_pysubs2,
        },
    )
    return result
