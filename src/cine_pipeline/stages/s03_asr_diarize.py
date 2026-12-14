"""Stage 03: Anti-hallucination primary ASR, Parakeet arbitration, and speaker diarization."""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
import wave
from collections.abc import Sequence
from pathlib import Path

from pydantic import TypeAdapter

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.schemas import (
    AudioStemsResult,
    PipelineJobConfig,
    PipelineStage,
    SegmentStatus,
    SpeakerTurn,
    TranscriptRawResult,
    TranscriptSegment,
)
from cine_pipeline.state import StateStore

_PHANTOM_BLOCKLIST_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"thanks\s+for\s+watching", re.IGNORECASE),
    re.compile(r"\bsubscribe\b", re.IGNORECASE),
    re.compile(r"amara\.org", re.IGNORECASE),
    re.compile(r"[♪♫]"),
)
_WORD_TOKEN_RE = re.compile(r"[a-z0-9']+")
_SEGMENT_LIST_ADAPTER = TypeAdapter(list[TranscriptSegment])
_TURN_LIST_ADAPTER = TypeAdapter(list[SpeakerTurn])
DEFAULT_MERGE_MAX_GAP_SEC = 0.45
DEFAULT_MERGE_MAX_DURATION_SEC = 8.0


def _measure_wav_duration_sec(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
            if rate > 0:
                return float(frames) / float(rate)
    except (wave.Error, OSError, EOFError, ValueError):
        return 0.0
    return 0.0


def compute_speech_coverage_pct(
    segments: Sequence[TranscriptSegment],
    total_duration_sec: float,
) -> float:
    """Compute percentage of *total_duration_sec* covered by non-dropped speech intervals."""
    if total_duration_sec <= 0.0:
        return 0.0
    intervals = sorted(
        (max(0.0, seg.start), min(total_duration_sec, max(seg.start, seg.end)))
        for seg in segments
        if seg.status != SegmentStatus.DROPPED_HALLUCINATION and seg.end > seg.start
    )
    if not intervals:
        return 0.0

    merged_sec = 0.0
    cur_start, cur_end = intervals[0]
    for st, en in intervals[1:]:
        if st <= cur_end:
            cur_end = max(cur_end, en)
        else:
            merged_sec += max(0.0, cur_end - cur_start)
            cur_start, cur_end = st, en
    merged_sec += max(0.0, cur_end - cur_start)
    pct = (merged_sec / total_duration_sec) * 100.0
    return round(min(100.0, max(0.0, pct)), 2)


def _has_consecutive_ngram_repeat(text: str, *, min_repeats: int = 3, max_ngram: int = 6) -> bool:
    """Return True when any 1..max_ngram word sequence repeats >= *min_repeats* times in a row."""
    words = _WORD_TOKEN_RE.findall(text.lower())
    total = len(words)
    if total < min_repeats:
        return False

    for n in range(1, min(max_ngram, total // min_repeats) + 1):
        span = n * min_repeats
        for idx in range(total - span + 1):
            unit = words[idx : idx + n]
            if all(
                words[idx + rep * n : idx + (rep + 1) * n] == unit
                for rep in range(1, min_repeats)
            ):
                return True
    return False


def evaluate_segment_quality(seg: TranscriptSegment) -> SegmentStatus:
    """Evaluate a single ASR segment and flag `SUSPECT` if any anti-hallucination rule triggers."""
    stripped = seg.text.strip()
    if not stripped:
        return SegmentStatus.SUSPECT

    if seg.compression_ratio is not None and seg.compression_ratio > 2.2:
        return SegmentStatus.SUSPECT
    if seg.avg_logprob is not None and seg.avg_logprob < -0.75:
        return SegmentStatus.SUSPECT
    if seg.no_speech_prob is not None and seg.no_speech_prob > 0.55:
        return SegmentStatus.SUSPECT

    duration = max(seg.end - seg.start, 1e-3)
    chars_per_sec = len(stripped) / duration
    if chars_per_sec > 35.0:
        return SegmentStatus.SUSPECT

    if _has_consecutive_ngram_repeat(stripped, min_repeats=3, max_ngram=6):
        return SegmentStatus.SUSPECT

    if any(pattern.search(stripped) for pattern in _PHANTOM_BLOCKLIST_RES):
        return SegmentStatus.SUSPECT

    return SegmentStatus.OK


def slice_wav_segment(
    wav_path: Path,
    start_sec: float,
    end_sec: float,
    output_dir: Path,
    *,
    max_chunk_sec: float = 25.0,
    prefix: str = "seg",
) -> list[Path]:
    """Slice `[start_sec, end_sec]` from a WAV file using stdlib `wave`, splitting chunks >25s."""
    if max_chunk_sec <= 0.0:
        raise ValueError("max_chunk_sec must be > 0")

    output_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []

    with wave.open(str(wav_path), "rb") as src:
        params = src.getparams()
        framerate = params.framerate
        nframes = params.nframes
        if framerate <= 0 or nframes <= 0:
            return []

        total_dur = nframes / float(framerate)
        clamped_start = max(0.0, min(start_sec, total_dur))
        clamped_end = max(clamped_start, min(end_sec, total_dur))
        if clamped_end <= clamped_start:
            return []

        cursor = clamped_start
        chunk_idx = 0
        while cursor < clamped_end - 1e-6:
            chunk_end = min(clamped_end, cursor + max_chunk_sec)
            start_frame = int(round(cursor * framerate))
            end_frame = int(round(chunk_end * framerate))
            frame_count = max(0, min(end_frame, nframes) - start_frame)
            if frame_count <= 0:
                break

            src.setpos(start_frame)
            frames = src.readframes(frame_count)
            out_path = output_dir / f"{prefix}_{chunk_idx:03d}.wav"
            with wave.open(str(out_path), "wb") as dst:
                dst.setnchannels(params.nchannels)
                dst.setsampwidth(params.sampwidth)
                dst.setframerate(params.framerate)
                dst.writeframes(frames)
            written_paths.append(out_path)
            cursor = chunk_end
            chunk_idx += 1

    return written_paths


def assign_speakers_by_max_overlap(
    segments: Sequence[TranscriptSegment],
    turns: Sequence[SpeakerTurn],
) -> list[TranscriptSegment]:
    """Assign each segment the speaker with maximum total time overlap across diarization turns."""
    if not turns:
        return [seg.model_copy() for seg in segments]

    assigned: list[TranscriptSegment] = []
    for seg in segments:
        overlaps: dict[str, float] = {}
        for turn in turns:
            overlap = min(seg.end, turn.end) - max(seg.start, turn.start)
            if overlap > 0.0:
                overlaps[turn.speaker] = overlaps.get(turn.speaker, 0.0) + overlap

        if overlaps:
            best_speaker = min(
                overlaps.keys(),
                key=lambda spk: (-overlaps[spk], spk),
            )
            assigned.append(seg.model_copy(update={"speaker": best_speaker}))
        else:
            assigned.append(seg.model_copy())
    return assigned


def _weighted_optional_metric(
    val_a: float | None,
    dur_a: float,
    val_b: float | None,
    dur_b: float,
) -> float | None:
    if val_a is not None and val_b is not None:
        weight_a = max(dur_a, 1e-3)
        weight_b = max(dur_b, 1e-3)
        return (val_a * weight_a + val_b * weight_b) / (weight_a + weight_b)
    return val_a if val_a is not None else val_b


def merge_adjacent_same_speaker_segments(
    segments: Sequence[TranscriptSegment],
    *,
    max_gap_sec: float = DEFAULT_MERGE_MAX_GAP_SEC,
    max_duration_sec: float = DEFAULT_MERGE_MAX_DURATION_SEC,
) -> list[TranscriptSegment]:
    """Merge adjacent same-speaker OK segments when gap < max_gap_sec & span <= max_duration_sec."""
    if not segments:
        return []

    mergeable_statuses = (SegmentStatus.OK, SegmentStatus.REPAIRED)
    merged: list[TranscriptSegment] = []

    for seg in segments:
        if not merged:
            merged.append(seg.model_copy())
            continue

        prev = merged[-1]
        can_merge = (
            prev.status in mergeable_statuses
            and seg.status in mergeable_statuses
            and bool(prev.speaker.strip())
            and prev.speaker == seg.speaker
            and (seg.start - prev.end) < max_gap_sec
            and (max(prev.end, seg.end) - prev.start) <= (max_duration_sec + 1e-9)
        )
        if not can_merge:
            merged.append(seg.model_copy())
            continue

        prev_dur = max(0.0, prev.end - prev.start)
        seg_dur = max(0.0, seg.end - seg.start)
        combined_text = f"{prev.text.strip()} {seg.text.strip()}".strip()
        merged[-1] = prev.model_copy(
            update={
                "end": max(prev.end, seg.end),
                "text": combined_text,
                "words": [*prev.words, *seg.words],
                "avg_logprob": _weighted_optional_metric(
                    prev.avg_logprob, prev_dur, seg.avg_logprob, seg_dur
                ),
                "compression_ratio": _weighted_optional_metric(
                    prev.compression_ratio, prev_dur, seg.compression_ratio, seg_dur
                ),
                "no_speech_prob": _weighted_optional_metric(
                    prev.no_speech_prob, prev_dur, seg.no_speech_prob, seg_dur
                ),
            }
        )

    return [seg.model_copy(update={"id": idx}) for idx, seg in enumerate(merged)]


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


def _compute_mean_logprob(segments: Sequence[TranscriptSegment]) -> float | None:
    values = [seg.avg_logprob for seg in segments if seg.avg_logprob is not None]
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def run_s03_asr_diarize(
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    stems: AudioStemsResult,
    registry: ProviderRegistry,
    state: StateStore,
    logger: BlindLogger,
) -> TranscriptRawResult:
    """Run S03 primary ASR, Parakeet arbitration on SUSPECT segments, and speaker diarization."""
    stage = PipelineStage.ASR_DIARIZE.value
    transcript_rel = "transcript_raw.json"
    transcript_path = job_dir / transcript_rel

    if state.is_done(stage) and transcript_path.exists():
        logger.log_event("stage_skipped", stage=stage)
        return TranscriptRawResult.model_validate_json(
            transcript_path.read_text(encoding="utf-8")
        )

    asr_wav = job_dir / stems.asr_16k_mono_wav
    if not asr_wav.exists():
        exc = FileNotFoundError("16 kHz mono ASR WAV from S02 is missing")
        state.mark_failed(stage, error_code=type(exc).__name__)
        logger.log_error(exc, stage=stage, error_code="asr_wav_missing")
        raise exc

    logger.log_stage_start(stage)
    t0 = time.monotonic()

    stage_dir = job_dir / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    primary_ckpt = stage_dir / "01_primary_asr.json"
    arbiter_ckpt = stage_dir / "02_arbitrated.json"
    diarize_ckpt = stage_dir / "03_diarization.json"

    # Step 1: Primary ASR + quality evaluation
    if state.is_done(stage, "primary_asr") and primary_ckpt.exists():
        segments = _SEGMENT_LIST_ADAPTER.validate_json(primary_ckpt.read_text(encoding="utf-8"))
    else:
        primary = registry.get_asr_primary()
        try:
            raw_segments = primary.transcribe(asr_wav, language="en")
            segments = [
                seg.model_copy(update={"status": evaluate_segment_quality(seg)})
                for seg in raw_segments
            ]
            payload = json.dumps(
                [seg.model_dump(mode="json") for seg in segments],
                ensure_ascii=False,
                indent=2,
            )
            _atomic_write_text(primary_ckpt, payload + "\n")
            state.save_artifact(stage, "primary_asr_json", f"{stage}/01_primary_asr.json")
            state.mark_done(stage, chunk_id="primary_asr")
            logger.log_chunk_progress(stage, 1, 3)
        except Exception as exc:
            state.mark_failed(stage, chunk_id="primary_asr", error_code=type(exc).__name__)
            logger.log_error(exc, stage=stage, error_code="primary_asr_failed")
            raise
        finally:
            primary.unload()

    # Step 2: Arbitration on SUSPECT segments via Parakeet (25s chunked slicing)
    if state.is_done(stage, "arbitration") and arbiter_ckpt.exists():
        arbitrated_segments = _SEGMENT_LIST_ADAPTER.validate_json(
            arbiter_ckpt.read_text(encoding="utf-8")
        )
    else:
        suspect_indices = [
            idx for idx, seg in enumerate(segments) if seg.status == SegmentStatus.SUSPECT
        ]
        arbitrated_segments = [seg.model_copy() for seg in segments]
        if suspect_indices:
            arbiter = registry.get_asr_arbiter()
            tmp_slice_dir = stage_dir / "_tmp_arbiter_slices"
            try:
                for idx in suspect_indices:
                    seg = arbitrated_segments[idx]
                    slices = slice_wav_segment(
                        asr_wav,
                        seg.start,
                        seg.end,
                        tmp_slice_dir,
                        max_chunk_sec=25.0,
                        prefix=f"seg_{seg.id:05d}",
                    )
                    recognized_parts: list[str] = []
                    for slice_path in slices:
                        part = arbiter.recognize(slice_path).strip()
                        if part:
                            recognized_parts.append(part)
                    arbiter_text = " ".join(recognized_parts).strip()
                    if not arbiter_text:
                        arbitrated_segments[idx] = seg.model_copy(
                            update={
                                "status": SegmentStatus.DROPPED_HALLUCINATION,
                                "arbiter_text": None,
                                "arbiter_text_en": None,
                            }
                        )
                    else:
                        arbitrated_segments[idx] = seg.model_copy(
                            update={
                                "arbiter_text": arbiter_text,
                                "arbiter_text_en": arbiter_text,
                            }
                        )
            except Exception as exc:
                state.mark_failed(stage, chunk_id="arbitration", error_code=type(exc).__name__)
                logger.log_error(exc, stage=stage, error_code="arbitration_failed")
                raise
            finally:
                arbiter.unload()

        payload = json.dumps(
            [seg.model_dump(mode="json") for seg in arbitrated_segments],
            ensure_ascii=False,
            indent=2,
        )
        _atomic_write_text(arbiter_ckpt, payload + "\n")
        state.save_artifact(stage, "arbitrated_json", f"{stage}/02_arbitrated.json")
        state.mark_done(stage, chunk_id="arbitration")
        logger.log_chunk_progress(stage, 2, 3)

    # Step 3: Speaker diarization (pyannote)
    if state.is_done(stage, "diarization") and diarize_ckpt.exists():
        turns = _TURN_LIST_ADAPTER.validate_json(diarize_ckpt.read_text(encoding="utf-8"))
    else:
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
            payload = json.dumps(
                [turn.model_dump(mode="json") for turn in turns],
                ensure_ascii=False,
                indent=2,
            )
            _atomic_write_text(diarize_ckpt, payload + "\n")
            state.save_artifact(stage, "diarization_json", f"{stage}/03_diarization.json")
            state.mark_done(stage, chunk_id="diarization")
            logger.log_chunk_progress(stage, 3, 3)
        except Exception as exc:
            state.mark_failed(stage, chunk_id="diarization", error_code=type(exc).__name__)
            logger.log_error(exc, stage=stage, error_code="diarization_failed")
            raise
        finally:
            diarizer.unload()

    linked_segments = assign_speakers_by_max_overlap(arbitrated_segments, turns)
    final_segments = merge_adjacent_same_speaker_segments(linked_segments)

    total_segments_raw = len(final_segments)
    dropped_hallucinations = sum(
        1 for seg in final_segments if seg.status == SegmentStatus.DROPPED_HALLUCINATION
    )
    suspect_count = sum(
        1
        for seg in final_segments
        if seg.status in (SegmentStatus.SUSPECT, SegmentStatus.DROPPED_HALLUCINATION)
    )
    mean_avg_logprob = _compute_mean_logprob(final_segments)
    active_speakers = {
        seg.speaker
        for seg in final_segments
        if seg.status != SegmentStatus.DROPPED_HALLUCINATION
    }
    unique_speakers = len(active_speakers)
    total_audio_dur = _measure_wav_duration_sec(asr_wav)
    if total_audio_dur <= 0.0:
        probe_path = job_dir / PipelineStage.EXTRACT.value / "probe.json"
        if probe_path.exists():
            try:
                probe_data = json.loads(probe_path.read_text(encoding="utf-8"))
                total_audio_dur = float(probe_data.get("duration_sec") or 0.0)
            except (OSError, ValueError, TypeError):
                total_audio_dur = 0.0
    if total_audio_dur <= 0.0 and final_segments:
        total_audio_dur = max(seg.end for seg in final_segments)

    high_suspect_rate_warning = bool(
        total_segments_raw > 0 and (suspect_count / total_segments_raw) > 0.25
    )
    speaker_collapse_warning = bool(total_segments_raw >= 10 and unique_speakers <= 1)
    speech_coverage_pct = compute_speech_coverage_pct(final_segments, total_audio_dur)

    result = TranscriptRawResult(
        source="asr",
        language="en",
        segments=final_segments,
        speaker_turns=turns,
        total_segments_raw=total_segments_raw,
        suspect_count=suspect_count,
        dropped_hallucinations=dropped_hallucinations,
        mean_avg_logprob=mean_avg_logprob,
        unique_speakers=unique_speakers,
    )

    _atomic_write_text(transcript_path, result.model_dump_json(indent=2) + "\n")
    state.save_artifact(stage, "transcript_raw", transcript_rel)

    health_metrics: dict[str, int | float | bool] = {
        "total_segments": total_segments_raw,
        "suspect_segments": suspect_count,
        "dropped_hallucinations": dropped_hallucinations,
        "speakers_detected": unique_speakers,
        "high_suspect_rate_warning": high_suspect_rate_warning,
        "speaker_collapse_warning": speaker_collapse_warning,
        "speech_coverage_pct": speech_coverage_pct,
    }
    logger.update_health(**health_metrics)

    elapsed = time.monotonic() - t0
    state.mark_done(stage, duration_sec=elapsed, metrics=health_metrics)

    metrics: dict[str, int | float | bool] = {
        "total_segments_raw": total_segments_raw,
        "suspect_count": suspect_count,
        "dropped_hallucinations": dropped_hallucinations,
        "unique_speakers": unique_speakers,
        "high_suspect_rate_warning": high_suspect_rate_warning,
        "speaker_collapse_warning": speaker_collapse_warning,
        "speech_coverage_pct": speech_coverage_pct,
    }
    if mean_avg_logprob is not None:
        metrics["mean_avg_logprob"] = mean_avg_logprob

    logger.log_stage_end(stage, duration_sec=elapsed, status="done", metrics=metrics)
    return result
