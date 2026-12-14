"""Stage 03b: Subtitle alignment, 5-point verification, and diarization."""

from __future__ import annotations

import array
import difflib
import importlib
import math
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.providers.asr import BaseASRArbiterProvider
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.schemas import (
    AudioStemsResult,
    MediaProbeResult,
    PipelineJobConfig,
    PipelineStage,
    SegmentStatus,
    SubtitleSource,
    TranscriptRawResult,
    TranscriptSegment,
)
from cine_pipeline.stages.s03_asr_diarize import (
    assign_speakers_by_max_overlap,
    compute_speech_coverage_pct,
    run_s03_asr_diarize,
    slice_wav_segment,
)
from cine_pipeline.state import StateStore

_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SDH_BRACKET_RE = re.compile(r"\[[^\]]*\]")
_SDH_PAREN_RE = re.compile(r"\([^)]*\)")
_PUNCT_RE = re.compile(r"[^a-z0-9\s']+")
_WHITESPACE_RE = re.compile(r"\s+")
_SRT_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})"
)


@dataclass(frozen=True)
class SubtitleCue:
    """Single parsed subtitle cue with start/end in seconds and raw text."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class SubtitleVerificationResult:
    """Result of 5-point subtitle alignment verification."""

    sync_confidence: float
    offset_sec: float
    points_checked: int


def normalize_subtitle_text(text: str) -> str:
    """Strip ASS/HTML tags, SDH brackets/parens, punctuation, and lowercase for comparison."""
    cleaned = text.replace("\\N", " ").replace("\\n", " ").replace("\\h", " ")
    cleaned = _ASS_TAG_RE.sub(" ", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _SDH_BRACKET_RE.sub(" ", cleaned)
    cleaned = _SDH_PAREN_RE.sub(" ", cleaned)
    cleaned = cleaned.lower()
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _parse_srt_timestamp(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600.0 + int(m) * 60.0 + int(s) + int(ms) / 1000.0


def _format_srt_timestamp(sec: float) -> str:
    clamped_ms = max(0, int(round(sec * 1000.0)))
    hours, rem = divmod(clamped_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _parse_ass_timestamp(raw: str) -> float:
    parts = raw.strip().split(":")
    if len(parts) != 3:
        return 0.0
    hours = int(parts[0])
    minutes = int(parts[1])
    sec_parts = parts[2].split(".")
    seconds = int(sec_parts[0])
    centis = int(sec_parts[1]) if len(sec_parts) > 1 else 0
    return hours * 3600.0 + minutes * 60.0 + seconds + centis / 100.0


def _load_subtitles_fallback(path: Path) -> list[SubtitleCue]:
    raw_text = path.read_text(encoding="utf-8-sig", errors="replace")
    suffix = path.suffix.lower()
    cues: list[SubtitleCue] = []

    if suffix in (".ass", ".ssa"):
        for line in raw_text.splitlines():
            if not line.startswith("Dialogue:"):
                continue
            body = line[len("Dialogue:") :].lstrip()
            fields = body.split(",", 9)
            if len(fields) < 10:
                continue
            start = max(0.0, _parse_ass_timestamp(fields[1]))
            end = max(start, _parse_ass_timestamp(fields[2]))
            text = fields[9].replace("\\N", "\n").strip()
            cues.append(SubtitleCue(start=start, end=end, text=text))
        return cues

    blocks = re.split(r"\r?\n\r?\n+", raw_text.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        match = None
        time_line_idx = -1
        for idx, ln in enumerate(lines[:2]):
            m = _SRT_TIME_RE.search(ln)
            if m is not None:
                match = m
                time_line_idx = idx
                break
        if match is None:
            continue
        start = _parse_srt_timestamp(match.group(1), match.group(2), match.group(3), match.group(4))
        end = max(
            start,
            _parse_srt_timestamp(match.group(5), match.group(6), match.group(7), match.group(8)),
        )
        text = "\n".join(lines[time_line_idx + 1 :]).strip()
        cues.append(SubtitleCue(start=start, end=end, text=text))
    return cues


def load_subtitles(path: Path) -> list[SubtitleCue]:
    """Load `.srt` or `.ass` subtitles using `pysubs2` (or stdlib fallback if not installed)."""
    try:
        pysubs2 = importlib.import_module("pysubs2")
        subs = pysubs2.load(str(path), encoding="utf-8")
        cues: list[SubtitleCue] = []
        for ev in subs:
            is_comment = bool(getattr(ev, "is_comment", False))
            if is_comment or getattr(ev, "type", "Dialogue") == "Comment":
                continue
            start = max(0.0, float(ev.start) / 1000.0)
            end = max(start, float(ev.end) / 1000.0)
            plaintext = getattr(ev, "plaintext", None)
            text = str(plaintext if plaintext is not None else ev.text).strip()
            cues.append(SubtitleCue(start=start, end=end, text=text))
        return cues
    except ImportError:
        return _load_subtitles_fallback(path)


def shift_and_save_subtitles(
    source_path: Path,
    output_path: Path,
    offset_sec: float,
) -> list[SubtitleCue]:
    """Shift subtitle timestamps by *offset_sec* and save to *output_path*."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        pysubs2 = importlib.import_module("pysubs2")
        subs = pysubs2.load(str(source_path), encoding="utf-8")
        if abs(offset_sec) > 1e-6:
            subs.shift(s=offset_sec)
        for ev in subs:
            ev.start = max(0, int(ev.start))
            ev.end = max(int(ev.start), int(ev.end))
        subs.save(str(output_path), encoding="utf-8")
        return load_subtitles(output_path)
    except ImportError:
        cues = _load_subtitles_fallback(source_path)
        shifted: list[SubtitleCue] = []
        lines_out: list[str] = []
        for idx, cue in enumerate(cues, start=1):
            new_start = max(0.0, cue.start + offset_sec)
            new_end = max(new_start, cue.end + offset_sec)
            shifted.append(SubtitleCue(start=new_start, end=new_end, text=cue.text))
            lines_out.append(
                f"{idx}\n"
                f"{_format_srt_timestamp(new_start)} --> {_format_srt_timestamp(new_end)}\n"
                f"{cue.text}\n"
            )
        output_path.write_text("\n".join(lines_out), encoding="utf-8")
        return shifted


def _wav_duration_sec(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as handle:
        rate = handle.getframerate()
        frames = handle.getnframes()
        return frames / float(rate) if rate > 0 else 0.0


def _compute_rms_envelope(wav_path: Path, *, frame_sec: float = 0.05) -> list[float]:
    """Compute normalized RMS speech envelope in 50 ms bins using stdlib `wave` + `array`."""
    with wave.open(str(wav_path), "rb") as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        sampwidth = handle.getsampwidth()
        total_frames = handle.getnframes()
        if rate <= 0 or total_frames <= 0 or sampwidth != 2:
            return []

        step_frames = max(1, int(round(rate * frame_sec)))
        envelope: list[float] = []
        while True:
            raw = handle.readframes(step_frames)
            if not raw:
                break
            samples = array.array("h")
            samples.frombytes(raw)
            mono_vals = samples[::channels] if channels > 1 else samples
            if not mono_vals:
                continue
            mean_sq = sum(s * s for s in mono_vals) / len(mono_vals)
            envelope.append(math.sqrt(mean_sq) / 32768.0)

    if not envelope:
        return []
    peak = max(envelope)
    if peak > 0.0:
        return [val / peak for val in envelope]
    return envelope


def estimate_offset_from_wav(
    cues: Sequence[SubtitleCue],
    asr_wav: Path,
    *,
    frame_sec: float = 0.05,
    max_shift_sec: float = 15.0,
) -> float:
    """Deterministically estimate subtitle shift (seconds) by RMS speech-activity correlation."""
    if not cues or not asr_wav.exists():
        return 0.0

    envelope = _compute_rms_envelope(asr_wav, frame_sec=frame_sec)
    n_bins = len(envelope)
    if n_bins == 0:
        return 0.0

    # Binarize speech activity above 15% of normalized peak RMS
    speech_bins = [1.0 if val >= 0.15 else 0.0 for val in envelope]
    if sum(speech_bins) == 0.0:
        return 0.0

    sub_bins = [0.0] * n_bins
    for cue in cues:
        if not normalize_subtitle_text(cue.text):
            continue
        start_idx = max(0, int(round(cue.start / frame_sec)))
        end_idx = min(n_bins, int(round(cue.end / frame_sec)))
        for idx in range(start_idx, end_idx):
            sub_bins[idx] = 1.0

    if sum(sub_bins) == 0.0:
        return 0.0

    max_lag = int(round(max_shift_sec / frame_sec))
    best_lag = 0
    best_score = -1.0

    for lag in range(-max_lag, max_lag + 1):
        score = 0.0
        for idx in range(n_bins):
            shifted_idx = idx + lag
            if 0 <= shifted_idx < n_bins and sub_bins[idx] > 0.0 and speech_bins[shifted_idx] > 0.0:
                score += speech_bins[shifted_idx]
        # Slight preference for smaller |lag| on exact ties
        if score > best_score or (score == best_score and abs(lag) < abs(best_lag)):
            best_score = score
            best_lag = lag

    if best_score <= 0.0:
        return 0.0
    return round(best_lag * frame_sec, 3)


def align_subtitles_to_audio(
    source_sub_path: Path,
    asr_wav: Path,
    output_sub_path: Path,
) -> tuple[list[SubtitleCue], float, bool]:
    """Align subtitles to *asr_wav* using `ffsubsync` if available, else deterministic RMS shift."""
    original_cues = load_subtitles(source_sub_path)
    ffs_bin = shutil.which("ffsubsync") or shutil.which("ffs")
    if ffs_bin is not None:
        output_sub_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(
                [ffs_bin, str(asr_wav), "-i", str(source_sub_path), "-o", str(output_sub_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
            aligned_cues = load_subtitles(output_sub_path)
            deltas = [
                a.start - o.start
                for o, a in zip(original_cues, aligned_cues, strict=False)
            ]
            offset_sec = round(statistics.median(deltas), 4) if deltas else 0.0
            return aligned_cues, offset_sec, True
        except (OSError, subprocess.SubprocessError):
            pass

    offset_sec = estimate_offset_from_wav(original_cues, asr_wav)
    aligned_cues = shift_and_save_subtitles(source_sub_path, output_sub_path, offset_sec)
    return aligned_cues, offset_sec, False


def _text_similarity(expected_norm: str, recognized_norm: str) -> float:
    if not expected_norm and not recognized_norm:
        return 1.0
    if not expected_norm or not recognized_norm:
        return 0.0

    exp_tokens = expected_norm.split()
    rec_tokens = recognized_norm.split()
    exp_set = set(exp_tokens)
    rec_set = set(rec_tokens)
    overlap = len(exp_set & rec_set)
    precision = overlap / len(rec_set) if rec_set else 0.0
    recall = overlap / len(exp_set) if exp_set else 0.0
    token_f1 = (
        (2 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    )

    seq_ratio = difflib.SequenceMatcher(None, expected_norm, recognized_norm).ratio()
    return round(0.55 * token_f1 + 0.45 * seq_ratio, 4)


def verify_subtitle_alignment(
    cues: Sequence[SubtitleCue],
    asr_wav: Path,
    arbiter: BaseASRArbiterProvider,
    tmp_dir: Path,
    *,
    offset_sec: float = 0.0,
    num_points: int = 5,
    window_sec: float = 10.0,
) -> SubtitleVerificationResult:
    """Select up to 5 evenly distributed 10s speech segments and verify against `asr_arbiter`."""
    total_dur = _wav_duration_sec(asr_wav)
    valid_cues = [
        cue
        for cue in cues
        if normalize_subtitle_text(cue.text)
        and cue.end > 0.0
        and (total_dur <= 0.0 or cue.start < total_dur)
    ]
    if not valid_cues or total_dur <= 0.0:
        return SubtitleVerificationResult(
            sync_confidence=0.0,
            offset_sec=offset_sec,
            points_checked=0,
        )

    count = min(num_points, len(valid_cues))
    if count == 1:
        anchor_indices = [0]
    else:
        anchor_indices = [
            round(i * (len(valid_cues) - 1) / (count - 1)) for i in range(count)
        ]

    scores: list[float] = []
    for point_idx, cue_idx in enumerate(anchor_indices):
        anchor = valid_cues[cue_idx]
        center = 0.5 * (anchor.start + anchor.end)
        half_win = window_sec / 2.0
        w_start = max(0.0, center - half_win)
        w_end = min(total_dur, w_start + window_sec)
        if w_end - w_start < window_sec and w_start > 0.0:
            w_start = max(0.0, w_end - window_sec)

        slices = slice_wav_segment(
            asr_wav,
            w_start,
            w_end,
            tmp_dir,
            max_chunk_sec=max(window_sec, 10.0),
            prefix=f"sync_pt_{point_idx:02d}",
        )
        if not slices:
            scores.append(0.0)
            continue

        recognized_raw = " ".join(arbiter.recognize(s).strip() for s in slices).strip()
        recognized_norm = normalize_subtitle_text(recognized_raw)

        overlapping_texts = [
            normalize_subtitle_text(c.text)
            for c in valid_cues
            if c.end > w_start and c.start < w_end
        ]
        expected_norm = " ".join(t for t in overlapping_texts if t).strip()
        scores.append(_text_similarity(expected_norm, recognized_norm))

    confidence = round(sum(scores) / len(scores), 4) if scores else 0.0
    return SubtitleVerificationResult(
        sync_confidence=min(1.0, max(0.0, confidence)),
        offset_sec=round(offset_sec, 4),
        points_checked=len(scores),
    )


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


def _resolve_subtitle_input(
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    probe: MediaProbeResult,
    state: StateStore,
) -> Path | None:
    source = job_cfg.subtitle_source
    ext_path = Path(job_cfg.external_subtitle_path) if job_cfg.external_subtitle_path else None
    emb_rel = probe.extracted_subtitle_path or state.get_artifact(
        PipelineStage.EXTRACT.value, "embedded_sub"
    )
    emb_path = (job_dir / emb_rel) if emb_rel is not None else None

    if source == SubtitleSource.EXTERNAL_FILE:
        if ext_path is None or not ext_path.exists():
            raise FileNotFoundError("Configured external subtitle file does not exist")
        return ext_path

    if source == SubtitleSource.INTERNAL_EMBEDDED:
        if emb_path is None or not emb_path.exists():
            raise FileNotFoundError("Embedded subtitle file from S01 is missing")
        return emb_path

    if source == SubtitleSource.AUTO:
        if ext_path is not None and ext_path.exists():
            return ext_path
        if job_cfg.enable_subtitles_extract and emb_path is not None and emb_path.exists():
            return emb_path
        return None

    return None


def run_s03b_sub_sync(
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    probe: MediaProbeResult,
    registry: ProviderRegistry,
    state: StateStore,
    logger: BlindLogger,
) -> TranscriptRawResult:
    """Align & 5-point verify subtitles; fallback to S03 ASR on bad sync or diarize on good sync."""
    stage = PipelineStage.SUB_SYNC.value
    transcript_rel = "transcript_raw.json"
    transcript_path = job_dir / transcript_rel

    if state.is_done(stage) and transcript_path.exists():
        logger.log_event("stage_skipped", stage=stage)
        return TranscriptRawResult.model_validate_json(
            transcript_path.read_text(encoding="utf-8")
        )

    try:
        source_sub_path = _resolve_subtitle_input(job_cfg, job_dir, probe, state)
    except Exception as exc:
        state.mark_failed(stage, error_code=type(exc).__name__)
        logger.log_error(exc, stage=stage, error_code="subtitle_source_missing")
        raise

    if source_sub_path is None:
        return run_s03_asr_diarize(
            job_cfg, job_dir, _load_stems_result(job_dir, state), registry, state, logger
        )

    stems = _load_stems_result(job_dir, state)
    asr_wav = job_dir / stems.asr_16k_mono_wav
    if not asr_wav.exists():
        missing_err = FileNotFoundError("16 kHz mono ASR WAV from S02 is missing")
        state.mark_failed(stage, error_code=type(missing_err).__name__)
        logger.log_error(missing_err, stage=stage, error_code="asr_wav_missing")
        raise missing_err

    logger.log_stage_start(stage)
    t0 = time.monotonic()

    stage_dir = job_dir / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    aligned_rel = f"{stage}/aligned_sub.srt"
    aligned_path = job_dir / aligned_rel

    try:
        aligned_cues, offset_sec, _used_ffsubsync = align_subtitles_to_audio(
            source_sub_path, asr_wav, aligned_path
        )
    except Exception as exc:
        state.mark_failed(stage, chunk_id="align", error_code=type(exc).__name__)
        logger.log_error(exc, stage=stage, error_code="subtitle_align_failed")
        raise

    arbiter = registry.get_asr_arbiter()
    try:
        verification = verify_subtitle_alignment(
            aligned_cues,
            asr_wav,
            arbiter,
            stage_dir / "_tmp_verify",
            offset_sec=offset_sec,
        )
    except Exception as exc:
        if registry.is_cuda_oom(exc):
            registry.handle_cuda_oom()
        state.mark_failed(stage, chunk_id="verify", error_code=type(exc).__name__)
        logger.log_error(exc, stage=stage, error_code="subtitle_verify_failed")
        raise
    finally:
        registry.maybe_unload("asr_arbiter", arbiter)

    if verification.sync_confidence < 0.65 and job_cfg.fallback_to_asr_on_bad_sync:
        state.mark_done(
            stage,
            chunk_id="sync_fallback",
            meta={
                "fallback_to_asr": True,
                "sync_confidence": verification.sync_confidence,
                "offset_sec": verification.offset_sec,
            },
        )
        elapsed_sync = time.monotonic() - t0
        state.mark_done(
            stage,
            duration_sec=elapsed_sync,
            meta={
                "fallback_to_asr": True,
                "sync_confidence": verification.sync_confidence,
                "offset_sec": verification.offset_sec,
            },
        )
        logger.log_stage_end(
            stage,
            duration_sec=elapsed_sync,
            status="done",
            metrics={
                "sync_confidence": verification.sync_confidence,
                "offset_sec": verification.offset_sec,
                "fallback_to_asr": True,
            },
        )
        asr_result = run_s03_asr_diarize(job_cfg, job_dir, stems, registry, state, logger)
        updated_result = asr_result.model_copy(
            update={
                "sync_confidence": verification.sync_confidence,
                "offset_sec": verification.offset_sec,
                "fallback_to_asr": True,
            }
        )
        _atomic_write_text(transcript_path, updated_result.model_dump_json(indent=2) + "\n")
        return updated_result

    # Good sync (>= 0.65) or fallback disabled: convert cues to TranscriptSegment + diarize
    sub_segments = [
        TranscriptSegment(
            id=idx,
            start=cue.start,
            end=cue.end,
            text=cue.text,
            status=SegmentStatus.OK,
            source="subtitles",
        )
        for idx, cue in enumerate(aligned_cues)
        if cue.text.strip()
    ]

    diarizer = registry.get_diarization()
    try:
        if (
            job_cfg.diarization_min_speakers is not None
            or job_cfg.diarization_max_speakers is not None
        ):
            turns = diarizer.diarize(
                asr_wav,
                min_speakers=job_cfg.diarization_min_speakers,
                max_speakers=job_cfg.diarization_max_speakers,
            )
        else:
            turns = diarizer.diarize(asr_wav)
    except Exception as exc:
        if registry.is_cuda_oom(exc):
            registry.handle_cuda_oom()
        state.mark_failed(stage, chunk_id="diarization", error_code=type(exc).__name__)
        logger.log_error(exc, stage=stage, error_code="diarization_failed")
        raise
    finally:
        registry.maybe_unload("diarization", diarizer)

    final_segments = assign_speakers_by_max_overlap(sub_segments, turns)
    unique_speakers = len({seg.speaker for seg in final_segments})
    total_audio_dur = _wav_duration_sec(asr_wav)
    if total_audio_dur <= 0.0 and final_segments:
        total_audio_dur = max(seg.end for seg in final_segments)
    speaker_collapse_warning = bool(len(final_segments) >= 10 and unique_speakers <= 1)
    speech_coverage_pct = compute_speech_coverage_pct(final_segments, total_audio_dur)

    result = TranscriptRawResult(
        source="subtitles",
        language="en",
        segments=final_segments,
        speaker_turns=turns,
        total_segments_raw=len(final_segments),
        suspect_count=0,
        dropped_hallucinations=0,
        mean_avg_logprob=None,
        unique_speakers=unique_speakers,
        sync_confidence=verification.sync_confidence,
        offset_sec=verification.offset_sec,
        fallback_to_asr=False,
    )

    _atomic_write_text(transcript_path, result.model_dump_json(indent=2) + "\n")
    state.save_artifact(stage, "aligned_sub", aligned_rel)
    state.save_artifact(stage, "transcript_raw", transcript_rel)

    health_metrics: dict[str, int | float | bool] = {
        "total_segments": len(final_segments),
        "suspect_segments": 0,
        "dropped_hallucinations": 0,
        "speakers_detected": unique_speakers,
        "high_suspect_rate_warning": False,
        "speaker_collapse_warning": speaker_collapse_warning,
        "speech_coverage_pct": speech_coverage_pct,
    }
    logger.update_health(**health_metrics)

    elapsed = time.monotonic() - t0
    state.mark_done(
        stage,
        duration_sec=elapsed,
        meta={
            "fallback_to_asr": False,
            "sync_confidence": verification.sync_confidence,
            "offset_sec": verification.offset_sec,
        },
        metrics=health_metrics,
    )
    logger.log_stage_end(
        stage,
        duration_sec=elapsed,
        status="done",
        metrics={
            "sync_confidence": verification.sync_confidence,
            "offset_sec": verification.offset_sec,
            "fallback_to_asr": False,
            "total_segments_raw": len(final_segments),
            "unique_speakers": unique_speakers,
        },
    )
    return result


def _load_stems_result(job_dir: Path, state: StateStore) -> AudioStemsResult:
    stems_rel = state.get_artifact(PipelineStage.AUDIO_STEMS.value, "stems_json")
    if stems_rel is None:
        stems_rel = f"{PipelineStage.AUDIO_STEMS.value}/stems.json"
    stems_path = job_dir / stems_rel
    if not stems_path.exists():
        raise FileNotFoundError("S02 stems.json artifact is missing")
    return AudioStemsResult.model_validate_json(stems_path.read_text(encoding="utf-8"))
