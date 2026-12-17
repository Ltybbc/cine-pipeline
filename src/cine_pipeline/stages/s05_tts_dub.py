"""Stage 05: Russian TTS dubbing (SOURCE_CLONE & VOICE_BANK), atempo & numpy timeline."""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import numpy.typing as npt
from pydantic import TypeAdapter

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.io_utils import atomic_write_text as _atomic_write_text
from cine_pipeline.providers.base import (
    ProviderError,
    load_audio_tensor_soundfile,
    measure_wav_duration_sec,
    read_wav_mono_float32,
)
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.providers.tts import (
    BaseAccentizerProvider,
    BaseTTSProvider,
    normalize_short_tts_text,
    normalize_tts_text,
)
from cine_pipeline.schemas import (
    AudioStemsResult,
    DubVoiceMode,
    MissingLinesBackfillResponse,
    PipelineJobConfig,
    PipelineStage,
    TranscriptRawResult,
    TranscriptSegment,
    TranslatedLine,
    TTSDubResult,
    VoiceMatchResult,
)
from cine_pipeline.stages.s04_llm_translate import (
    _get_single_line_plaintext_prompt,
    _get_validate_retry_system_prompt,
    count_ru_syllables,
    load_translated_lines,
)
from cine_pipeline.stages.s04b_subtitles import resync_subtitles_to_dub_timeline
from cine_pipeline.state import StateStore
from cine_pipeline.text_norm import (
    transliterate_latin_to_ru_fallback,
    validate_target_language_line,
)
from cine_pipeline.voice_bank.store import VoiceBankStore

TIMELINE_SAMPLE_RATE = 44100
DEFAULT_FADE_IN_MS = 8.0
DEFAULT_FADE_OUT_MS = 40.0
DEFAULT_FADE_MS = DEFAULT_FADE_IN_MS
PAUSE_GUARD_SEC = 0.15
GAP_SLACK_GUARD_SEC = PAUSE_GUARD_SEC
GAP_SLACK_MAX_SEC = 0.80
PREV_PAUSE_GUARD_SEC = 0.06
MAX_LEAD_IN_SEC = 0.15
NATIVE_TTS_SPEED_MIN_TRIGGER = 1.04
NATIVE_TTS_SPEED_MAX = 1.15
ATEMPO_DEADBAND_MAX = 1.05
MIN_REF_CLIP_SEC = 6.0
MAX_REF_CLIP_SEC = 12.0
TARGET_REF_CLIP_SEC = 9.0
HARD_ATEMPO_MIN = 0.9
HARD_ATEMPO_MAX = 1.25
COLLISION_ATEMPO_HARD_MAX = 1.42
COLLISION_TRIM_LEAD_PAD_MS = 15.0
COLLISION_TRIM_TAIL_PAD_MS = 40.0
MIN_COLLISION_GAP_SEC = 0.02
MAX_COLLISION_SHIFT_SEC = 0.35
COLLISION_TAIL_FADE_MS = 45.0
SHORT_PHRASE_MAX_CHARS = 15
SHORT_PHRASE_MAX_WORDS = 2
TTS_ANOMALY_MAX_SYL_RATIO = 2.2
TTS_ANOMALY_MIN_EXCESS_SEC = 0.85

_SEGMENT_LIST_ADAPTER = TypeAdapter(list[TranscriptSegment])
_SAFE_SPEAKER_RE = re.compile(r"[^A-Za-z0-9_-]+")
_RUBBERBAND_AVAIL_CACHE: dict[str, bool] = {}


def _raise_stage_error(
    exc: Exception,
    *,
    blind_mode: bool,
    stage: str,
    error_code: str,
    state: StateStore,
    logger: BlindLogger,
    chunk_id: str | None = None,
) -> NoReturn:
    state.mark_failed(stage, chunk_id=chunk_id, error_code=type(exc).__name__)
    logger.log_error(exc, stage=stage, error_code=error_code)
    if blind_mode:
        raise ProviderError(f"S05 failure ({error_code}): {type(exc).__name__}") from None
    raise exc


def _read_wav_mono_float32(wav_path: Path) -> tuple[npt.NDArray[np.float32], int]:
    """Read a PCM WAV file as mono `float32` via `soundfile` (with `wave` fallback)."""
    return read_wav_mono_float32(wav_path)


def _write_wav_pcm16_mono(
    output_path: Path,
    samples: npt.NDArray[np.float32],
    sample_rate: int = TIMELINE_SAMPLE_RATE,
) -> None:
    """Atomically write mono `float32` samples as 16-bit PCM WAV."""
    clean = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(clean, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(output_path.parent),
        prefix=f".{output_path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _resample_linear(
    samples: npt.NDArray[np.float32],
    src_rate: int,
    dst_rate: int,
) -> npt.NDArray[np.float32]:
    if src_rate == dst_rate or samples.size == 0:
        return samples
    dst_len = max(1, int(round(samples.size * float(dst_rate) / float(src_rate))))
    src_idx = np.linspace(0.0, float(samples.size - 1), num=dst_len, dtype=np.float64)
    base_idx = np.arange(samples.size, dtype=np.float64)
    return np.interp(src_idx, base_idx, samples.astype(np.float64)).astype(np.float32)


def load_reference_wav_tensor(wav_path: Path) -> tuple[Any, int]:
    """Load reference WAV as `(torch.Tensor, sample_rate)` strictly via `soundfile`."""
    return load_audio_tensor_soundfile(wav_path)


def _measure_wav_duration_sec(wav_path: Path) -> float:
    return measure_wav_duration_sec(wav_path)


def trim_tts_edge_silence(
    wav_path: Path,
    *,
    threshold_dbfs: float = -45.0,
    pad_ms: float | None = None,
    lead_pad_ms: float = 25.0,
    tail_pad_ms: float = 100.0,
    min_kept_sec: float = 0.12,
    min_kept_ratio: float = 0.20,
    relative_drop_db: float = 32.0,
    floor_dbfs: float = -60.0,
) -> bool:
    """Trim dead leading/trailing silence using adaptive relative threshold & safe tail pad."""
    if not wav_path.is_file():
        return False
    try:
        samples, sample_rate = _read_wav_mono_float32(wav_path)
    except Exception:
        return False

    if sample_rate <= 0 or samples.size == 0:
        return False

    total_dur = float(samples.size) / float(sample_rate)
    if total_dur <= min_kept_sec:
        return False

    frame_samples = max(1, int(round(0.01 * sample_rate)))
    num_frames = samples.size // frame_samples
    if num_frames <= 0:
        return False

    frames = samples[: num_frames * frame_samples].reshape(num_frames, frame_samples)
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    p90_rms = float(np.percentile(frame_rms, 90))
    floor_thr = 10.0 ** (float(floor_dbfs) / 20.0)
    if p90_rms <= floor_thr:
        return False

    abs_thr = 10.0 ** (float(threshold_dbfs) / 20.0)
    rel_thr = p90_rms * (10.0 ** (-abs(float(relative_drop_db)) / 20.0))
    amp_thr = max(floor_thr, min(abs_thr, rel_thr))
    active_idx = np.flatnonzero(frame_rms >= amp_thr)
    if active_idx.size == 0:
        return False

    eff_lead_pad = pad_ms if pad_ms is not None else lead_pad_ms
    eff_tail_pad = pad_ms if pad_ms is not None else tail_pad_ms
    lead_pad_frames = max(1, int(math.ceil((eff_lead_pad / 1000.0) / 0.01)))
    tail_pad_frames = max(1, int(math.ceil((eff_tail_pad / 1000.0) / 0.01)))
    start_frame = max(0, int(active_idx[0]) - lead_pad_frames)
    end_frame = min(num_frames, int(active_idx[-1]) + 1 + tail_pad_frames)

    start_sample = start_frame * frame_samples
    end_sample = min(samples.size, end_frame * frame_samples)
    kept_samples = end_sample - start_sample
    kept_dur = float(kept_samples) / float(sample_rate)
    saved_dur = total_dur - kept_dur
    kept_ratio = float(kept_samples) / float(samples.size)

    # Guard against over-trimming brief reactions/laughter or negligible trims.
    if kept_dur < min_kept_sec:
        return False
    if total_dur <= 0.60 and kept_ratio < min_kept_ratio:
        return False
    if saved_dur < 0.04:
        return False

    _write_wav_pcm16_mono(wav_path, samples[start_sample:end_sample], sample_rate=sample_rate)
    return True


def normalize_text_for_tts(text_ru: str, *, target_language: str = "ru") -> str:
    """Normalize numbers, abbreviations, and punctuation for TTS."""
    return normalize_tts_text(text_ru, target_language=target_language)


def normalize_short_phrase_for_tts(text_ru: str, *, target_language: str = "ru") -> str:
    """Normalize punctuation/whitespace/numbers for short TTS phrases."""
    return normalize_short_tts_text(text_ru, target_language=target_language)


def _expected_tts_duration_sec(text_ru: str) -> float:
    syl = max(1, count_ru_syllables(text_ru))
    return max(0.35, float(syl) / 4.8)


def is_anomalous_tts_duration(text_ru: str, actual_dur_sec: float) -> bool:
    """Return True when synthesized WAV duration vastly exceeds expected syllable duration."""
    if not math.isfinite(actual_dur_sec) or actual_dur_sec <= 0.0:
        return False
    plain = re.sub(r"\+", "", text_ru).strip()
    if not plain or count_ru_syllables(plain) == 0:
        return False
    words = plain.split()
    if len(plain) >= SHORT_PHRASE_MAX_CHARS and len(words) > SHORT_PHRASE_MAX_WORDS:
        return False
    expected = _expected_tts_duration_sec(plain)
    return (
        actual_dur_sec > (expected * TTS_ANOMALY_MAX_SYL_RATIO)
        and (actual_dur_sec - expected) >= TTS_ANOMALY_MIN_EXCESS_SEC
    )


def _synthesize_with_short_phrase_guard(
    tts_provider: BaseTTSProvider,
    text_for_tts: str,
    raw_text_ru: str,
    ref_wav: Path,
    ref_text: str,
    raw_wav: Path,
    *,
    native_speed: float,
    segment_id: int,
    logger: BlindLogger,
    stage: str,
) -> float:
    """Synthesize TTS audio, normalize short phrases, and retry once on duration anomaly."""
    clean_text = (
        normalize_short_phrase_for_tts(text_for_tts or raw_text_ru)
        or text_for_tts
        or raw_text_ru
    )
    tts_provider.synthesize(
        clean_text,
        ref_wav,
        ref_text,
        raw_wav,
        speed=native_speed,
    )
    trim_tts_edge_silence(raw_wav)
    actual_dur = _measure_wav_duration_sec(raw_wav)

    if is_anomalous_tts_duration(raw_text_ru, actual_dur):
        expected = _expected_tts_duration_sec(raw_text_ru)
        logger.log_warning(
            "tts_short_phrase_anomaly_retry",
            stage=stage,
            detail=f"seg={segment_id} actual={actual_dur:.2f}s expected={expected:.2f}s",
        )
        retry_wav = raw_wav.with_name(f"{raw_wav.stem}_retry.wav")
        retry_kwargs: dict[str, Any] = {
            "speed": min(NATIVE_TTS_SPEED_MAX, max(native_speed, 1.08)),
        }
        try:
            sig = inspect.signature(tts_provider.synthesize)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if "seed" in sig.parameters or accepts_var_kw:
                retry_kwargs["seed"] = 42 + int(segment_id)
            if "nfe_step" in sig.parameters or accepts_var_kw:
                retry_kwargs["nfe_step"] = 40
            if "cfg_strength" in sig.parameters or accepts_var_kw:
                retry_kwargs["cfg_strength"] = 2.5
        except (TypeError, ValueError):
            pass

        try:
            tts_provider.synthesize(
                clean_text,
                ref_wav,
                ref_text,
                retry_wav,
                **retry_kwargs,
            )
            trim_tts_edge_silence(retry_wav)
            retry_dur = _measure_wav_duration_sec(retry_wav)
            if retry_dur >= 0.15 and abs(retry_dur - expected) < abs(actual_dur - expected):
                shutil.move(str(retry_wav), str(raw_wav))
                actual_dur = retry_dur
        finally:
            if retry_wav.exists():
                retry_wav.unlink(missing_ok=True)

    return actual_dur


def compute_gap_slack_sec(
    line_end: float,
    next_start: float | None,
    *,
    media_duration_sec: float | None = None,
    guard_sec: float = GAP_SLACK_GUARD_SEC,
    max_slack_sec: float | None = GAP_SLACK_MAX_SEC,
) -> float:
    """Return available post-slot pause slack while preserving a protective *guard_sec* buffer."""
    safe_end = float(line_end)
    safe_guard = max(0.0, float(guard_sec))
    if next_start is not None:
        raw = max(0.0, (float(next_start) - safe_guard) - safe_end)
        return min(raw, float(max_slack_sec)) if max_slack_sec is not None else raw
    if media_duration_sec is not None and media_duration_sec > safe_end:
        raw = max(0.0, (float(media_duration_sec) - safe_guard) - safe_end)
        return min(raw, float(max_slack_sec)) if max_slack_sec is not None else raw
    return float(max_slack_sec) if max_slack_sec is not None else math.inf


def compute_clamped_atempo(
    actual_dur: float,
    slot_dur: float,
    next_gap_sec: float,
    min_tempo: float = HARD_ATEMPO_MIN,
    max_tempo: float = HARD_ATEMPO_MAX,
    prev_gap_sec: float = 0.0,
    *,
    allow_slowdown: bool = True,
) -> tuple[float, bool]:
    """Compute time-stretch factor clamped strictly inside `[0.9, 1.25]`.

    Returns `(tempo, was_clamped)`. Uses both `prev_gap_sec` (lead-in silence) and
    `next_gap_sec` (trailing pause) so speech is not sped up unnecessarily when it fits.
    """
    eff_min = max(HARD_ATEMPO_MIN, min(float(min_tempo), float(max_tempo)))
    eff_max = min(HARD_ATEMPO_MAX, max(float(min_tempo), float(max_tempo)))

    if (
        not math.isfinite(actual_dur)
        or not math.isfinite(slot_dur)
        or actual_dur <= 0.0
        or slot_dur <= 0.0
    ):
        return (1.0, False)

    safe_prev = max(0.0, float(prev_gap_sec)) if math.isfinite(prev_gap_sec) else 0.0
    if math.isinf(next_gap_sec) and next_gap_sec > 0.0:
        available_dur = math.inf
    else:
        safe_gap = max(0.0, float(next_gap_sec)) if math.isfinite(next_gap_sec) else 0.0
        available_dur = slot_dur + safe_prev + safe_gap

    if actual_dur > available_dur:
        raw_tempo = actual_dur / available_dur
        if raw_tempo > eff_max:
            return (round(eff_max, 4), True)
        if raw_tempo > ATEMPO_DEADBAND_MAX:
            return (round(raw_tempo, 4), False)
        return (1.0, False)

    if allow_slowdown and actual_dur < slot_dur:
        raw_tempo = actual_dur / slot_dur
        if raw_tempo < 0.98:
            if raw_tempo < eff_min:
                return (round(eff_min, 4), True)
            return (round(raw_tempo, 4), False)

    return (1.0, False)


def compute_line_lead_in_avail(
    line_start: float,
    prev_placed_end_sec: float,
    *,
    is_first_line: bool,
) -> float:
    """Return available lead-in silence before *line_start* up to `0.15s` with `0.06s` guard."""
    safe_start = max(0.0, float(line_start))
    if is_first_line:
        return min(MAX_LEAD_IN_SEC, safe_start)
    earliest_allowed = max(0.0, float(prev_placed_end_sec)) + PREV_PAUSE_GUARD_SEC
    return min(MAX_LEAD_IN_SEC, max(0.0, safe_start - earliest_allowed), safe_start)


def compute_bidirectional_placement(
    line_start: float,
    slot_dur: float,
    actual_dur: float,
    lead_in_avail: float,
    next_gap_sec: float,
) -> float:
    """Shift placement up to *lead_in_avail* earlier when trailing pause alone is insufficient."""
    if not math.isfinite(actual_dur) or not math.isfinite(next_gap_sec):
        return max(0.0, float(line_start))
    forward_capacity = max(0.0, float(slot_dur)) + max(0.0, float(next_gap_sec))
    overflow = actual_dur - forward_capacity
    if overflow <= 0.0 or lead_in_avail <= 0.0:
        return max(0.0, float(line_start))
    borrow = min(lead_in_avail, overflow)
    return max(0.0, round(float(line_start) - borrow, 4))


def _compute_initial_native_speed(
    line: TranslatedLine,
    slot_dur: float,
    lead_in_avail: float,
    next_gap_sec: float,
) -> float:
    """Estimate smooth native F5-TTS `speed` (<= 1.15x) when predicted duration overflows."""
    if not math.isfinite(next_gap_sec):
        return 1.0

    if line.duration_ratio is not None and line.duration_ratio > 0.0:
        predicted_dur = max(0.05, slot_dur) * float(line.duration_ratio)
    else:
        syl = count_ru_syllables(line.text_ru)
        if syl <= 0:
            return 1.0
        predicted_dur = float(syl) / 4.8

    pause_credit = min(max(0.0, float(next_gap_sec)), GAP_SLACK_MAX_SEC)
    avail = max(0.05, slot_dur) + max(0.0, lead_in_avail) + pause_credit
    ratio = predicted_dur / avail
    if ratio <= NATIVE_TTS_SPEED_MIN_TRIGGER:
        return 1.0
    return round(min(NATIVE_TTS_SPEED_MAX, max(1.0, ratio)), 4)


def _has_rubberband_filter(ffmpeg_bin: str) -> bool:
    """Check and cache whether *ffmpeg_bin* supports the `rubberband` audio filter."""
    cached = _RUBBERBAND_AVAIL_CACHE.get(ffmpeg_bin)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=5,
        )
        stdout = getattr(proc, "stdout", "") or ""
        available = bool(re.search(r"\brubberband\b", stdout))
    except (OSError, subprocess.SubprocessError):
        available = False
    _RUBBERBAND_AVAIL_CACHE[ffmpeg_bin] = available
    return available


def build_time_stretch_filter(
    tempo: float,
    *,
    use_rubberband: bool,
    clip_dur_sec: float | None = None,
    pitch_semitones: float = 0.0,
) -> str:
    """Return FFmpeg `-filter:a` expression using `rubberband` or `atempo` fallback."""
    if use_rubberband:
        window_mode = "short" if (clip_dur_sec is not None and clip_dur_sec < 1.0) else "long"
        if abs(pitch_semitones) > 1e-4:
            pitch_scale = 2.0 ** (float(pitch_semitones) / 12.0)
            return (
                f"rubberband=tempo={tempo:.4f}:pitch={pitch_scale:.4f}:pitchq=quality:"
                f"window={window_mode}:formant=preserved:channels=together"
            )
        return (
            f"rubberband=tempo={tempo:.4f}:pitchq=quality:window={window_mode}:"
            "formant=preserved:channels=together"
        )
    return f"atempo={tempo:.4f}"


def _apply_atempo_ffmpeg(
    input_wav: Path,
    output_wav: Path,
    tempo: float,
    *,
    ffmpeg_bin: str | None = None,
    clip_dur_sec: float | None = None,
    pitch_semitones: float = 0.0,
) -> str:
    ffmpeg = ffmpeg_bin if ffmpeg_bin is not None else shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found in PATH")
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    def _run_with_filter(filter_expr: str) -> None:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(input_wav),
                "-filter:a",
                filter_expr,
                "-ar",
                str(TIMELINE_SAMPLE_RATE),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(output_wav),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )

    use_rb = _has_rubberband_filter(ffmpeg)
    if use_rb:
        try:
            _run_with_filter(
                build_time_stretch_filter(
                    tempo,
                    use_rubberband=True,
                    clip_dur_sec=clip_dur_sec,
                    pitch_semitones=pitch_semitones,
                )
            )
            return "rubberband"
        except subprocess.CalledProcessError:
            pass

    if abs(tempo - 1.0) <= 1e-4:
        shutil.copy2(input_wav, output_wav)
        return "none"

    _run_with_filter(
        build_time_stretch_filter(tempo, use_rubberband=False, clip_dur_sec=clip_dur_sec)
    )
    return "atempo"


def _apply_fade_edges(
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    fade_in_ms: float = DEFAULT_FADE_IN_MS,
    fade_out_ms: float | None = None,
) -> npt.NDArray[np.float32]:
    eff_fade_out_ms = fade_in_ms if fade_out_ms is None else fade_out_ms
    if samples.size < 4 or (fade_in_ms <= 0.0 and eff_fade_out_ms <= 0.0):
        return samples
    out = samples.copy()
    if fade_in_ms > 0.0:
        fade_in_samples = min(
            samples.size // 2,
            max(1, int(round((fade_in_ms / 1000.0) * sample_rate))),
        )
        in_ramp = np.linspace(0.0, 1.0, num=fade_in_samples, dtype=np.float32)
        out[:fade_in_samples] *= in_ramp
    if eff_fade_out_ms > 0.0:
        fade_out_samples = min(
            samples.size // 2,
            max(1, int(round((eff_fade_out_ms / 1000.0) * sample_rate))),
        )
        out_ramp = (
            0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, num=fade_out_samples, dtype=np.float32)))
        ).astype(np.float32)
        out[-fade_out_samples:] *= out_ramp
    return out


def _soft_peak_limit(
    samples: npt.NDArray[np.float32],
    *,
    threshold: float = 0.85,
    ceiling: float = 0.995,
) -> npt.NDArray[np.float32]:
    clean = np.nan_to_num(samples, nan=0.0, posinf=ceiling, neginf=-ceiling).astype(
        np.float32, copy=False
    )
    if clean.size == 0:
        return clean
    abs_vals = np.abs(clean)
    over = abs_vals > threshold
    if not np.any(over):
        return clean

    headroom = max(1e-4, ceiling - threshold)
    limited = clean.copy()
    excess = (abs_vals[over] - threshold) / headroom
    limited[over] = np.sign(clean[over]) * (threshold + headroom * np.tanh(excess))
    return np.clip(limited, -ceiling, ceiling).astype(np.float32, copy=False)


def assemble_dub_timeline(
    placements: Sequence[
        tuple[float, Path] | tuple[float, Path, float] | tuple[float, Path, float, float | None]
    ],
    output_wav: Path,
    *,
    sample_rate: int = TIMELINE_SAMPLE_RATE,
    fade_ms: float | None = None,
    fade_in_ms: float = DEFAULT_FADE_IN_MS,
    fade_out_ms: float = DEFAULT_FADE_OUT_MS,
    min_duration_sec: float = 0.0,
) -> float:
    """Place synthesized WAV clips onto a 44.1 kHz mono `float32` timeline without clipping."""
    loaded: list[tuple[int, npt.NDArray[np.float32]]] = []
    max_samples = max(1, int(round(max(0.0, min_duration_sec) * sample_rate)))
    eff_in_ms = fade_ms if fade_ms is not None else fade_in_ms
    eff_out_ms = fade_ms if fade_ms is not None else fade_out_ms

    for item in placements:
        clip_max_dur_sec: float | None = None
        if len(item) == 4:
            start_sec, wav_path, clip_fade_override_ms, clip_max_dur_sec = item
        elif len(item) == 3:
            start_sec, wav_path, clip_fade_override_ms = item
        else:
            start_sec, wav_path = item
            clip_fade_override_ms = None
        samples, src_rate = _read_wav_mono_float32(wav_path)
        if samples.size == 0:
            continue
        resampled = _resample_linear(samples, src_rate, sample_rate)
        if clip_max_dur_sec is not None and clip_max_dur_sec > 0.0:
            max_clip_samples = max(1, int(round(clip_max_dur_sec * sample_rate)))
            if resampled.size > max_clip_samples:
                resampled = resampled[:max_clip_samples]
        clip_dur_ms = (float(resampled.size) / float(sample_rate)) * 1000.0
        target_fade_out_ms = (
            float(clip_fade_override_ms)
            if clip_fade_override_ms is not None
            else eff_out_ms
        )
        clip_fade_out_ms = target_fade_out_ms
        if clip_fade_override_ms is not None and clip_fade_override_ms > 0.0:
            clip_fade_out_ms = min(target_fade_out_ms, max(DEFAULT_FADE_IN_MS, clip_dur_ms * 0.35))
        elif fade_ms is None and clip_dur_ms < 600.0 and eff_out_ms > 0.0:
            clip_fade_out_ms = min(eff_out_ms, max(DEFAULT_FADE_IN_MS, clip_dur_ms * 0.12))
        faded = _apply_fade_edges(
            resampled,
            sample_rate,
            fade_in_ms=eff_in_ms,
            fade_out_ms=clip_fade_out_ms,
        )
        start_idx = max(0, int(round(max(0.0, start_sec) * sample_rate)))
        max_samples = max(max_samples, start_idx + faded.size)
        loaded.append((start_idx, faded))

    timeline = np.zeros(max_samples, dtype=np.float32)
    for start_idx, clip in loaded:
        end_idx = start_idx + clip.size
        timeline[start_idx:end_idx] += clip

    limited = _soft_peak_limit(timeline)
    _write_wav_pcm16_mono(output_wav, limited, sample_rate=sample_rate)
    return round(float(limited.size) / float(sample_rate), 4)


@dataclass
class PlacedDubClip:
    """Mutable timeline placement descriptor for deterministic S05 collision resolution."""

    line: TranslatedLine
    placed_start: float
    raw_wav: Path
    final_wav: Path
    meta_path: Path
    actual_dur_sec: float
    final_dur_sec: float
    tempo: float
    pitch_semitones: float = 0.0
    atempo_adjusted: bool = False
    was_clamped: bool = False
    stretch_backend: str = "none"
    native_speed: float = 1.0
    fade_out_ms: float | None = None
    voice_override: str | None = None

    @property
    def effective_dur_sec(self) -> float:
        return self.final_dur_sec


def resolve_timeline_collisions(
    clips: Sequence[PlacedDubClip],
    *,
    max_shift_sec: float = MAX_COLLISION_SHIFT_SEC,
    min_gap_sec: float = MIN_COLLISION_GAP_SEC,
    max_tempo: float = HARD_ATEMPO_MAX,
    collision_max_tempo: float = COLLISION_ATEMPO_HARD_MAX,
) -> list[PlacedDubClip]:
    """Deterministically resolve overlapping Russian dub clips without clipping speech."""
    if len(clips) <= 1:
        return list(clips)

    eff_collision_max = max(float(max_tempo), float(collision_max_tempo))
    ordered = sorted(clips, key=lambda c: (c.line.start, c.line.end, c.line.segment_id))
    for idx in range(1, len(ordered)):
        prev = ordered[idx - 1]
        curr = ordered[idx]

        prev_end = prev.placed_start + prev.effective_dur_sec
        if prev_end + min_gap_sec <= curr.placed_start + 1e-4:
            continue

        # 1. Gently shift curr forward within [curr.line.start, curr.line.start + max_shift_sec]
        needed_start = prev_end + min_gap_sec
        max_curr_start = max(curr.placed_start, curr.line.start + max_shift_sec)
        if idx + 1 < len(ordered):
            next_limit = (
                ordered[idx + 1].line.start
                + max_shift_sec
                - curr.effective_dur_sec
                - min_gap_sec
            )
            if next_limit >= curr.line.start:
                max_curr_start = min(max_curr_start, max(curr.placed_start, next_limit))
        curr.placed_start = round(min(needed_start, max_curr_start), 4)

        prev_end = prev.placed_start + prev.effective_dur_sec
        if prev_end + min_gap_sec <= curr.placed_start + 1e-4:
            continue

        # 2. Trim strictly leading/trailing edge silence (never speech) on prev.raw_wav
        trimmed_silence = False
        if prev.raw_wav.exists():
            trimmed_silence = trim_tts_edge_silence(
                prev.raw_wav,
                lead_pad_ms=COLLISION_TRIM_LEAD_PAD_MS,
                tail_pad_ms=COLLISION_TRIM_TAIL_PAD_MS,
            )
            if trimmed_silence:
                prev.actual_dur_sec = _measure_wav_duration_sec(prev.raw_wav)
                if abs(prev.tempo - 1.0) <= 1e-4 and abs(prev.pitch_semitones) <= 1e-4:
                    shutil.copy2(prev.raw_wav, prev.final_wav)
                    prev.final_dur_sec = _measure_wav_duration_sec(prev.final_wav)

        # 3. Apply moderate collision-only speedup up to eff_collision_max (1.42x)
        available_for_prev = max(0.15, (curr.placed_start - min_gap_sec) - prev.placed_start)
        if (
            (prev.effective_dur_sec > available_for_prev + 1e-4 or trimmed_silence)
            and prev.raw_wav.exists()
            and prev.actual_dur_sec > 0.0
        ):
            target_tempo = prev.tempo
            if (
                prev.effective_dur_sec > available_for_prev + 1e-4
                and prev.tempo < eff_collision_max - 1e-4
            ):
                target_tempo = round(
                    min(
                        eff_collision_max,
                        max(prev.tempo, prev.actual_dur_sec / available_for_prev),
                    ),
                    4,
                )
            if target_tempo > prev.tempo + 0.01 or (
                trimmed_silence
                and (abs(target_tempo - 1.0) > 1e-4 or abs(prev.pitch_semitones) > 1e-4)
            ):
                prev.stretch_backend = _apply_atempo_ffmpeg(
                    prev.raw_wav,
                    prev.final_wav,
                    target_tempo,
                    clip_dur_sec=prev.actual_dur_sec,
                    pitch_semitones=prev.pitch_semitones,
                )
                prev.tempo = target_tempo
                prev.atempo_adjusted = abs(target_tempo - 1.0) > 1e-4
                prev.was_clamped = prev.was_clamped or (
                    prev.actual_dur_sec / max(target_tempo, 0.1) > available_for_prev + 1e-4
                )
                prev.final_dur_sec = _measure_wav_duration_sec(prev.final_wav)

        # 4. Zero-cut fallback: shift curr forward so prev is never truncated
        prev_end = prev.placed_start + prev.effective_dur_sec
        if prev_end + min_gap_sec > curr.placed_start + 1e-4:
            prev.fade_out_ms = max(prev.fade_out_ms or DEFAULT_FADE_OUT_MS, COLLISION_TAIL_FADE_MS)
            curr.placed_start = round(prev_end + min_gap_sec, 4)

    return ordered


def _write_clip_meta(clip: PlacedDubClip) -> None:
    meta_payload: dict[str, Any] = {
        "segment_id": clip.line.segment_id,
        "placed_start": clip.placed_start,
        "final_dur_sec": round(clip.effective_dur_sec, 4),
        "native_speed": clip.native_speed,
        "tempo": clip.tempo,
        "stretch_backend": clip.stretch_backend,
        "pitch_semitones": round(clip.pitch_semitones, 3),
        "atempo_adjusted": clip.atempo_adjusted,
        "was_clamped": clip.was_clamped,
        "actual_dur_sec": round(clip.actual_dur_sec, 4),
        "voice_override": clip.voice_override,
    }
    if clip.fade_out_ms is not None:
        meta_payload["fade_out_ms"] = clip.fade_out_ms
    _atomic_write_text(clip.meta_path, json.dumps(meta_payload, sort_keys=True) + "\n")


def _resolve_clean_vocals_path(
    job_dir: Path,
    stems: AudioStemsResult | None,
    state: StateStore,
) -> Path:
    candidates: list[Path] = []
    if stems is not None:
        candidates.append(job_dir / stems.vocals_clean_wav)
    art_vocals = state.get_artifact(PipelineStage.AUDIO_STEMS.value, "vocals_clean")
    if art_vocals is not None:
        candidates.append(job_dir / art_vocals)
    candidates.extend(
        [
            job_dir / "s02_audio_stems" / "03_vocals_clean.wav",
            job_dir / "s02_audio_stems" / "vocals_clean.wav",
        ]
    )
    if stems is not None:
        candidates.append(job_dir / stems.asr_16k_mono_wav)
    art_asr = state.get_artifact(PipelineStage.AUDIO_STEMS.value, "asr_16k_mono")
    if art_asr is not None:
        candidates.append(job_dir / art_asr)
    candidates.extend(
        [
            job_dir / "s02_audio_stems" / "04_asr_16k_mono.wav",
            job_dir / "s02_audio_stems" / "asr_16k_mono.wav",
            job_dir / "s01_extract" / "source_audio.wav",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No clean vocals or source audio WAV available for S05 reference")


def _load_source_segments(job_dir: Path) -> list[TranscriptSegment]:
    repaired_path = job_dir / PipelineStage.LLM_TRANSLATE.value / "transcript_repaired.json"
    if repaired_path.exists():
        return _SEGMENT_LIST_ADAPTER.validate_json(repaired_path.read_text(encoding="utf-8"))
    raw_path = job_dir / "transcript_raw.json"
    if raw_path.exists():
        raw_res = TranscriptRawResult.model_validate_json(raw_path.read_text(encoding="utf-8"))
        return list(raw_res.segments)
    return []


def extract_speaker_source_reference(
    speaker_id: str,
    segments: Sequence[TranscriptSegment],
    source_wav: Path,
    refs_dir: Path,
) -> tuple[Path, str]:
    """Extract a clean 6-12s reference clip and English `ref_text` for *speaker_id*."""
    safe_id = _SAFE_SPEAKER_RE.sub("_", speaker_id).strip("_") or "speaker"
    ref_wav = refs_dir / f"{safe_id}.wav"

    spk_segs = sorted(
        [s for s in segments if s.speaker == speaker_id and s.text.strip()],
        key=lambda s: (s.start, s.end, s.id),
    )
    if not spk_segs:
        spk_segs = sorted(
            [s for s in segments if s.text.strip()],
            key=lambda s: (s.start, s.end, s.id),
        )

    samples, sample_rate = _read_wav_mono_float32(source_wav)
    total_audio_dur = float(samples.size) / float(sample_rate) if sample_rate > 0 else 0.0

    chosen: list[TranscriptSegment] = []
    acc_dur = 0.0
    for seg in spk_segs:
        seg_dur = max(0.0, seg.end - seg.start)
        if seg_dur < 0.3:
            continue
        if acc_dur >= MIN_REF_CLIP_SEC and acc_dur + seg_dur > MAX_REF_CLIP_SEC:
            break
        chosen.append(seg)
        acc_dur += seg_dur
        if acc_dur >= TARGET_REF_CLIP_SEC:
            break

    if not chosen and spk_segs:
        chosen = [spk_segs[0]]

    slices: list[npt.NDArray[np.float32]] = []
    texts: list[str] = []
    max_samples = int(round(MAX_REF_CLIP_SEC * sample_rate))
    collected_samples = 0

    for seg in chosen:
        start_idx = max(0, int(round(seg.start * sample_rate)))
        end_idx = min(samples.size, int(round(seg.end * sample_rate)))
        if end_idx <= start_idx:
            continue
        remaining = max_samples - collected_samples
        if remaining <= 0:
            break
        chunk = samples[start_idx:end_idx][:remaining]
        if chunk.size > 0:
            slices.append(chunk)
            collected_samples += chunk.size
            texts.append(seg.text.strip())

    if not slices:
        fallback_dur = min(TARGET_REF_CLIP_SEC, total_audio_dur)
        take = min(samples.size, int(round(fallback_dur * sample_rate)))
        if take > 0:
            slices.append(samples[:take])
        else:
            slices.append(np.zeros(int(sample_rate * 0.5), dtype=np.float32))

    combined = np.concatenate(slices).astype(np.float32, copy=False)
    _write_wav_pcm16_mono(ref_wav, combined, sample_rate=sample_rate)
    ref_text = " ".join(t for t in texts if t).strip() or "Hello."
    return (ref_wav, ref_text)


def _load_speaker_pitch_map(job_cfg: PipelineJobConfig, job_dir: Path) -> dict[str, float]:
    """Load deterministic `pitch_semitones` per speaker from `speaker_voice_map.json`."""
    if job_cfg.dub_voice_mode != DubVoiceMode.VOICE_BANK:
        return {}
    map_path = job_dir / "speaker_voice_map.json"
    if not map_path.exists():
        return {}
    try:
        match_res = VoiceMatchResult.model_validate_json(map_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {
        a.speaker_id: float(a.pitch_semitones)
        for a in match_res.assignments
        if abs(float(a.pitch_semitones)) > 1e-4
    }


def _resolve_speaker_references(
    lines: Sequence[TranslatedLine],
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    stems: AudioStemsResult | None,
    state: StateStore,
    logger: BlindLogger,
) -> tuple[dict[str, tuple[Path, str]], int]:
    """Resolve `(ref_wav_path, ref_text)` per speaker with VOICE_BANK -> SOURCE_CLONE fallback."""
    stage = PipelineStage.TTS_DUB.value
    speakers = sorted({line.speaker for line in lines})
    refs_dir = job_dir / stage / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    segments: list[TranscriptSegment] | None = None
    source_wav: Path | None = None

    def _ensure_source_clone_inputs() -> tuple[list[TranscriptSegment], Path]:
        nonlocal segments, source_wav
        if segments is None:
            segments = _load_source_segments(job_dir)
        if source_wav is None:
            source_wav = _resolve_clean_vocals_path(job_dir, stems, state)
        return segments, source_wav

    voice_map_by_speaker: dict[str, str | None] = {}
    store: VoiceBankStore | None = None
    if job_cfg.dub_voice_mode == DubVoiceMode.VOICE_BANK:
        map_path = job_dir / "speaker_voice_map.json"
        if map_path.exists():
            match_res = VoiceMatchResult.model_validate_json(map_path.read_text(encoding="utf-8"))
            voice_map_by_speaker = {a.speaker_id: a.voice_entry_id for a in match_res.assignments}
        store = VoiceBankStore(Path(job_cfg.voice_bank_dir))

    resolved: dict[str, tuple[Path, str]] = {}
    fallback_count = 0

    for speaker_id in speakers:
        if job_cfg.dub_voice_mode == DubVoiceMode.VOICE_BANK and store is not None:
            entry_id = voice_map_by_speaker.get(speaker_id)
            if entry_id is not None:
                entry = store.get_entry(entry_id)
                if entry is not None:
                    ref_wav = store.resolve_asset_path(entry.ru_ref_wav)
                    if ref_wav.exists():
                        resolved[speaker_id] = (ref_wav, entry.ru_ref_text)
                        continue
            fallback_count += 1
            logger.log_warning("voice_bank_speaker_fallback", stage=stage)

        segs, src_wav = _ensure_source_clone_inputs()
        resolved[speaker_id] = extract_speaker_source_reference(speaker_id, segs, src_wav, refs_dir)

    return (resolved, fallback_count)


def _resolve_line_voice_overrides(
    lines: Sequence[TranslatedLine],
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    logger: BlindLogger,
) -> tuple[dict[int, tuple[Path, str]], dict[int, str]]:
    """Resolve per-line `voice_override` references and entry IDs from `VoiceBankStore`."""
    stage = PipelineStage.TTS_DUB.value
    map_overrides: dict[str, str] = {}
    map_path = job_dir / "speaker_voice_map.json"
    if map_path.exists():
        try:
            match_res = VoiceMatchResult.model_validate_json(map_path.read_text(encoding="utf-8"))
            map_overrides = dict(match_res.line_voice_overrides)
        except Exception:
            map_overrides = {}

    requested: dict[int, str] = {}
    for line in lines:
        override_id = line.voice_override or map_overrides.get(str(line.segment_id))
        if override_id:
            requested[line.segment_id] = override_id

    if not requested:
        return ({}, {})

    store = VoiceBankStore(Path(job_cfg.voice_bank_dir))
    cached_refs: dict[str, tuple[Path, str] | None] = {}
    resolved: dict[int, tuple[Path, str]] = {}
    resolved_ids: dict[int, str] = {}

    for seg_id, entry_id in requested.items():
        if entry_id not in cached_refs:
            ref_pair: tuple[Path, str] | None = None
            try:
                entry = store.get_entry(entry_id)
                if entry is not None:
                    ref_wav = store.resolve_asset_path(entry.ru_ref_wav)
                    if ref_wav.is_file():
                        ref_pair = (ref_wav, entry.ru_ref_text)
            except Exception:
                ref_pair = None
            cached_refs[entry_id] = ref_pair

        found = cached_refs[entry_id]
        if found is not None:
            resolved[seg_id] = found
            resolved_ids[seg_id] = entry_id
        else:
            logger.log_warning("voice_override_fallback", stage=stage)

    return (resolved, resolved_ids)


def run_s05_tts_dub(
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    stems: AudioStemsResult | None,
    registry: ProviderRegistry,
    state: StateStore,
    logger: BlindLogger,
) -> TTSDubResult:
    """Run S05 Russian TTS dubbing with per-line checkpoints and numpy timeline assembly."""
    stage = PipelineStage.TTS_DUB.value
    dub_rel = "ru_dub_track.wav"
    dub_path = job_dir / dub_rel
    stage_dir = job_dir / stage
    summary_path = stage_dir / "summary.json"

    if state.is_done(stage) and dub_path.exists() and summary_path.exists():
        logger.log_event("stage_skipped", stage=stage)
        return TTSDubResult.model_validate_json(summary_path.read_text(encoding="utf-8"))

    logger.log_stage_start(stage)
    t0 = time.monotonic()

    lines_file = job_dir / "translated_lines.json"
    if not lines_file.exists():
        exc = FileNotFoundError("translated_lines.json from S04 is missing")
        _raise_stage_error(
            exc,
            blind_mode=job_cfg.blind_mode,
            stage=stage,
            error_code="translated_lines_missing",
            state=state,
            logger=logger,
        )

    try:
        lines = sorted(
            load_translated_lines(lines_file),
            key=lambda ln: (ln.start, ln.end, ln.segment_id),
        )
    except Exception as exc:
        _raise_stage_error(
            exc,
            blind_mode=job_cfg.blind_mode,
            stage=stage,
            error_code="translated_lines_invalid",
            state=state,
            logger=logger,
        )

    if not lines:
        silent = np.zeros(int(round(0.1 * TIMELINE_SAMPLE_RATE)), dtype=np.float32)
        _write_wav_pcm16_mono(dub_path, silent, sample_rate=TIMELINE_SAMPLE_RATE)
        result = TTSDubResult(
            ru_dub_track_wav=dub_rel,
            synthesized_lines=0,
            atempo_adjusted_count=0,
            clamped_atempo_count=0,
            fallback_source_clone_speakers=0,
            dub_duration_sec=0.1,
            voice_mode=job_cfg.dub_voice_mode,
        )
        _atomic_write_text(summary_path, result.model_dump_json(indent=2) + "\n")
        state.save_artifact(stage, "ru_dub_track_wav", dub_rel)
        elapsed = time.monotonic() - t0
        state.mark_done(stage, duration_sec=elapsed)
        logger.log_stage_end(
            stage,
            duration_sec=elapsed,
            status="done",
            metrics={"synthesized_lines": 0, "dub_duration_sec": 0.1},
        )
        return result

    try:
        speaker_refs, fallback_speakers = _resolve_speaker_references(
            lines,
            job_cfg,
            job_dir,
            stems,
            state,
            logger,
        )
        speaker_pitches = _load_speaker_pitch_map(job_cfg, job_dir)
        line_voice_overrides, line_override_ids = _resolve_line_voice_overrides(
            lines, job_cfg, job_dir, logger
        )
    except Exception as exc:
        _raise_stage_error(
            exc,
            blind_mode=job_cfg.blind_mode,
            stage=stage,
            error_code="reference_resolution_failed",
            state=state,
            logger=logger,
        )

    accentizer: BaseAccentizerProvider | None = None
    tts_provider: BaseTTSProvider | None = None
    segments_dir = stage_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    target_lang = (job_cfg.target_language or "ru").strip().lower()
    source_lang = (job_cfg.source_language or "en").strip().lower()

    # Pre-TTS target-language validation gate (before loading TTS/accentizer under strict_unload)
    override_tts_texts: dict[int, str] = {}
    invalid_indices = [
        idx
        for idx, ln in enumerate(lines)
        if not validate_target_language_line(
            ln.text_ru, target_language=target_lang, source_language=source_lang
        )[0]
    ]
    if invalid_indices:
        llm_gate: Any = None
        lines_updated = False
        try:
            try:
                llm_gate = registry.get_llm()
            except Exception:
                llm_gate = None
            retry_sys = _get_validate_retry_system_prompt(source_lang, target_lang)
            pt_sys = _get_single_line_plaintext_prompt(source_lang, target_lang)
            for idx in invalid_indices:
                ln = lines[idx]
                fixed_text = ""
                repaired_by_llm = False
                if llm_gate is not None:
                    try:
                        user_msg = json.dumps(
                            {
                                "source_language": source_lang,
                                "target_language": target_lang,
                                "missing_lines": [
                                    {
                                        "segment_id": ln.segment_id,
                                        "speaker": ln.speaker,
                                        "text_en": ln.text_ru,
                                        "text_ru": "",
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        )
                        resp = llm_gate.complete_json(
                            retry_sys, user_msg, MissingLinesBackfillResponse
                        )
                        for p in resp.lines:
                            if p.segment_id == ln.segment_id and p.text_ru.strip():
                                fixed_text = p.text_ru.strip()
                                break
                    except Exception as exc:
                        fixed_text = ""
                        if isinstance(exc, ProviderError) and "HTTP" not in str(exc):
                            llm_gate = None
                    if fixed_text and not validate_target_language_line(
                        fixed_text, target_language=target_lang, source_language=source_lang
                    )[0]:
                        fixed_text = ""
                    if not fixed_text and llm_gate is not None:
                        try:
                            pt_cand = llm_gate.complete_text(pt_sys, ln.text_ru).strip()
                            if pt_cand and validate_target_language_line(
                                pt_cand, target_language=target_lang, source_language=source_lang
                            )[0]:
                                fixed_text = pt_cand
                        except Exception:
                            fixed_text = ""
                    repaired_by_llm = bool(fixed_text)
                if not fixed_text and target_lang == "ru":
                    fixed_text = transliterate_latin_to_ru_fallback(ln.text_ru)
                    logger.log_warning("tts_target_lang_fallback", stage=stage)
                if fixed_text and fixed_text != ln.text_ru:
                    override_tts_texts[ln.segment_id] = fixed_text
                    if repaired_by_llm:
                        lines[idx] = ln.model_copy(update={"text_ru": fixed_text})
                        lines_updated = True
        finally:
            if llm_gate is not None:
                registry.maybe_unload("llm", llm_gate)

        if lines_updated:
            _atomic_write_text(
                lines_file,
                json.dumps(
                    [ln.model_dump(mode="json") for ln in lines],
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
            )

    placed_clips: list[PlacedDubClip] = []
    synthesized_lines = 0
    prev_placed_end_sec = 0.0

    media_duration_sec: float | None = None
    probe_path = job_dir / PipelineStage.EXTRACT.value / "probe.json"
    if probe_path.exists():
        try:
            probe_data = json.loads(probe_path.read_text(encoding="utf-8"))
            raw_dur = float(probe_data.get("duration_sec") or 0.0)
            if math.isfinite(raw_dur) and raw_dur > 0.0:
                media_duration_sec = raw_dur
        except (OSError, ValueError, TypeError):
            media_duration_sec = None

    try:
        if target_lang == "ru":
            try:
                accentizer = registry.get_accentizer()
            except Exception:
                accentizer = None
                logger.log_warning("accentizer_unavailable_fallback", stage=stage)

        tts_provider = registry.get_tts()
        total_lines = len(lines)

        for idx, line in enumerate(lines):
            chunk_id = f"seg_{line.segment_id:06d}"
            raw_wav = segments_dir / f"{chunk_id}_raw.wav"
            final_wav = segments_dir / f"{chunk_id}.wav"
            meta_path = segments_dir / f"{chunk_id}.meta.json"

            expected_override = line_override_ids.get(line.segment_id)
            meta_loaded: dict[str, Any] | None = None
            if meta_path.exists():
                try:
                    loaded_obj = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_obj, dict):
                        meta_loaded = loaded_obj
                except Exception:
                    meta_loaded = None
            cached_override = (
                meta_loaded.get("voice_override") if meta_loaded is not None else None
            )
            override_matches = cached_override == expected_override

            if state.is_done(stage, chunk_id) and final_wav.exists() and override_matches:
                placed_start = line.start
                saved_tempo = 1.0
                measured_final_dur = _measure_wav_duration_sec(final_wav)
                actual_dur_saved = measured_final_dur
                saved_atempo_adj = False
                saved_clamped = False
                saved_backend = "none"
                saved_native_speed = 1.0
                saved_pitch = (
                    0.0
                    if line.segment_id in line_voice_overrides
                    else speaker_pitches.get(line.speaker, 0.0)
                )
                saved_fade_out_ms: float | None = None
                if meta_loaded is not None:
                    meta = meta_loaded
                    saved_atempo_adj = bool(meta.get("atempo_adjusted", False))
                    saved_clamped = bool(meta.get("was_clamped", False))
                    if isinstance(meta.get("placed_start"), int | float):
                        placed_start = float(meta["placed_start"])
                    if isinstance(meta.get("tempo"), int | float):
                        saved_tempo = max(0.1, float(meta["tempo"]))
                    if isinstance(meta.get("actual_dur_sec"), int | float):
                        actual_dur_saved = max(0.0, float(meta["actual_dur_sec"]))
                    if isinstance(meta.get("stretch_backend"), str):
                        saved_backend = meta["stretch_backend"]
                    if isinstance(meta.get("native_speed"), int | float):
                        saved_native_speed = float(meta["native_speed"])
                    if isinstance(meta.get("fade_out_ms"), int | float):
                        saved_fade_out_ms = float(meta["fade_out_ms"])
                clip = PlacedDubClip(
                    line=line,
                    placed_start=placed_start,
                    raw_wav=raw_wav,
                    final_wav=final_wav,
                    meta_path=meta_path,
                    actual_dur_sec=actual_dur_saved,
                    final_dur_sec=measured_final_dur,
                    tempo=saved_tempo,
                    pitch_semitones=saved_pitch,
                    atempo_adjusted=saved_atempo_adj,
                    was_clamped=saved_clamped,
                    stretch_backend=saved_backend,
                    native_speed=saved_native_speed,
                    fade_out_ms=saved_fade_out_ms,
                    voice_override=expected_override,
                )
                placed_clips.append(clip)
                prev_placed_end_sec = max(
                    prev_placed_end_sec, placed_start + clip.effective_dur_sec
                )
                synthesized_lines += 1
                continue
            if not override_matches:
                final_wav.unlink(missing_ok=True)
                raw_wav.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)

            try:
                raw_input_text = override_tts_texts.get(line.segment_id, line.text_ru)
                text_for_tts = (
                    normalize_text_for_tts(raw_input_text, target_language=target_lang)
                    or raw_input_text.strip()
                )
                if text_for_tts and accentizer is not None and target_lang == "ru":
                    try:
                        text_for_tts = accentizer.accentize(text_for_tts)
                    except Exception:
                        logger.log_warning("accentize_line_fallback", stage=stage)

                slot_dur = max(0.05, line.end - line.start)
                next_start = lines[idx + 1].start if idx + 1 < total_lines else None
                next_gap_sec = compute_gap_slack_sec(
                    line.end,
                    next_start,
                    media_duration_sec=media_duration_sec,
                    guard_sec=PAUSE_GUARD_SEC,
                    max_slack_sec=None,
                )
                lead_in_avail = compute_line_lead_in_avail(
                    line.start,
                    prev_placed_end_sec,
                    is_first_line=(idx == 0),
                )
                native_speed = _compute_initial_native_speed(
                    line, slot_dur, lead_in_avail, next_gap_sec
                )

                if line.segment_id in line_voice_overrides:
                    ref_wav, ref_text = line_voice_overrides[line.segment_id]
                else:
                    ref_wav, ref_text = speaker_refs[line.speaker]
                actual_dur = _synthesize_with_short_phrase_guard(
                    tts_provider,
                    text_for_tts or line.text_ru,
                    line.text_ru,
                    ref_wav,
                    ref_text,
                    raw_wav,
                    native_speed=native_speed,
                    segment_id=line.segment_id,
                    logger=logger,
                    stage=stage,
                )
                tempo, was_clamped = compute_clamped_atempo(
                    actual_dur,
                    slot_dur,
                    next_gap_sec,
                    min_tempo=job_cfg.atempo_min,
                    max_tempo=job_cfg.atempo_max,
                    prev_gap_sec=lead_in_avail,
                    allow_slowdown=False,
                )
                expected_post_dur = actual_dur / max(tempo, 0.1)
                placed_start = compute_bidirectional_placement(
                    line.start,
                    slot_dur,
                    expected_post_dur,
                    lead_in_avail,
                    next_gap_sec,
                )

                atempo_adjusted = abs(tempo - 1.0) > 1e-4
                pitch_semitones = (
                    0.0
                    if line.segment_id in line_voice_overrides
                    else speaker_pitches.get(line.speaker, 0.0)
                )
                needs_pitch = abs(pitch_semitones) > 1e-4
                stretch_backend = "none"
                if atempo_adjusted or needs_pitch:
                    stretch_backend = _apply_atempo_ffmpeg(
                        raw_wav,
                        final_wav,
                        tempo,
                        clip_dur_sec=actual_dur,
                        pitch_semitones=pitch_semitones,
                    )
                else:
                    shutil.copy2(raw_wav, final_wav)

                final_dur_sec = _measure_wav_duration_sec(final_wav)
                if idx > 0 and placed_start < prev_placed_end_sec + 0.02:
                    min_safe_start = prev_placed_end_sec + 0.02
                    max_allowed_start = line.start + 0.15
                    if idx + 1 < total_lines:
                        next_limit = (lines[idx + 1].start - PAUSE_GUARD_SEC) - final_dur_sec
                        max_allowed_start = min(max_allowed_start, max(placed_start, next_limit))
                    if min_safe_start <= max_allowed_start:
                        placed_start = round(min_safe_start, 4)

                clip_fade_out_ms: float | None = None
                if was_clamped:
                    hard_limit = (
                        lines[idx + 1].start - 0.02
                        if idx + 1 < total_lines
                        else media_duration_sec
                    )
                    if hard_limit is not None:
                        overflow_sec = (placed_start + final_dur_sec) - hard_limit
                        if overflow_sec > 0.0:
                            clip_fade_out_ms = round(
                                min(120.0, max(DEFAULT_FADE_OUT_MS, overflow_sec * 1000.0 * 0.6)),
                                2,
                            )

                prev_placed_end_sec = max(prev_placed_end_sec, placed_start + final_dur_sec)

                clip = PlacedDubClip(
                    line=line,
                    placed_start=placed_start,
                    raw_wav=raw_wav,
                    final_wav=final_wav,
                    meta_path=meta_path,
                    actual_dur_sec=actual_dur,
                    final_dur_sec=final_dur_sec,
                    tempo=tempo,
                    pitch_semitones=pitch_semitones,
                    atempo_adjusted=atempo_adjusted,
                    was_clamped=was_clamped,
                    stretch_backend=stretch_backend,
                    native_speed=native_speed,
                    fade_out_ms=clip_fade_out_ms,
                    voice_override=expected_override,
                )
                _write_clip_meta(clip)
                state.mark_done(
                    stage,
                    chunk_id=chunk_id,
                    meta={"tempo": tempo, "was_clamped": was_clamped},
                )
                placed_clips.append(clip)
                synthesized_lines += 1
                logger.log_chunk_progress(stage, idx + 1, total_lines)
            except Exception as exc:
                _raise_stage_error(
                    exc,
                    blind_mode=job_cfg.blind_mode,
                    stage=stage,
                    error_code="tts_segment_failed",
                    state=state,
                    logger=logger,
                    chunk_id=chunk_id,
                )

        eff_max_tempo = min(
            HARD_ATEMPO_MAX, max(float(job_cfg.atempo_min), float(job_cfg.atempo_max))
        )
        resolved_clips = resolve_timeline_collisions(
            placed_clips,
            max_shift_sec=MAX_COLLISION_SHIFT_SEC,
            min_gap_sec=MIN_COLLISION_GAP_SEC,
            max_tempo=eff_max_tempo,
            collision_max_tempo=max(eff_max_tempo, COLLISION_ATEMPO_HARD_MAX),
        )
        placements: list[
            tuple[float, Path] | tuple[float, Path, float] | tuple[float, Path, float, float | None]
        ] = []
        atempo_adjusted_count = 0
        clamped_atempo_count = 0
        tempos: list[float] = []
        for clip in resolved_clips:
            _write_clip_meta(clip)
            if clip.atempo_adjusted:
                atempo_adjusted_count += 1
            if clip.was_clamped:
                clamped_atempo_count += 1
            tempos.append(clip.tempo)
            if clip.fade_out_ms is not None:
                placements.append((clip.placed_start, clip.final_wav, clip.fade_out_ms))
            else:
                placements.append((clip.placed_start, clip.final_wav))

        dub_duration_sec = assemble_dub_timeline(placements, dub_path)
        if (job_cfg.export_srt or job_cfg.export_ass) and (
            (job_dir / "ru_subtitles.srt").exists()
            or (job_dir / "ru_subtitles.ass").exists()
            or state.is_done(PipelineStage.SUBTITLES.value)
        ):
            resync_subtitles_to_dub_timeline(job_cfg, job_dir, state=state, logger=logger)
    except ProviderError:
        raise
    except Exception as exc:
        if registry.is_cuda_oom(exc):
            registry.handle_cuda_oom()
        _raise_stage_error(
            exc,
            blind_mode=job_cfg.blind_mode,
            stage=stage,
            error_code="timeline_assembly_failed",
            state=state,
            logger=logger,
        )
    finally:
        if accentizer is not None:
            registry.maybe_unload("accentizer", accentizer)
        if tts_provider is not None:
            registry.maybe_unload("tts", tts_provider)

    mean_atempo = round(sum(tempos) / len(tempos), 4) if tempos else 1.0
    health_metrics: dict[str, int | float] = {
        "tts_segments_synthesized": synthesized_lines,
        "atempo_clamped_count": clamped_atempo_count,
        "mean_atempo": mean_atempo,
    }
    logger.update_health(**health_metrics)

    result = TTSDubResult(
        ru_dub_track_wav=dub_rel,
        synthesized_lines=synthesized_lines,
        atempo_adjusted_count=atempo_adjusted_count,
        clamped_atempo_count=clamped_atempo_count,
        fallback_source_clone_speakers=fallback_speakers,
        dub_duration_sec=dub_duration_sec,
        voice_mode=job_cfg.dub_voice_mode,
    )
    _atomic_write_text(summary_path, result.model_dump_json(indent=2) + "\n")
    state.save_artifact(stage, "ru_dub_track_wav", dub_rel)

    elapsed = time.monotonic() - t0
    state.mark_done(stage, duration_sec=elapsed, metrics=health_metrics)
    logger.log_stage_end(
        stage,
        duration_sec=elapsed,
        status="done",
        metrics={
            "synthesized_lines": synthesized_lines,
            "atempo_adjusted_count": atempo_adjusted_count,
            "clamped_atempo_count": clamped_atempo_count,
            "mean_atempo": mean_atempo,
            "fallback_source_clone_speakers": fallback_speakers,
            "dub_duration_sec": dub_duration_sec,
        },
    )
    return result
