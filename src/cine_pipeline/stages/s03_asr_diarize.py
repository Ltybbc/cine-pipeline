"""Stage 03: Anti-hallucination primary ASR, Parakeet arbitration, and speaker diarization."""

from __future__ import annotations

import contextlib
import difflib
import inspect
import json
import re
import shutil
import subprocess
import tempfile
import time
import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import TypeAdapter

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.io_utils import atomic_write_text as _atomic_write_text
from cine_pipeline.providers.asd import BaseActiveSpeakerProvider
from cine_pipeline.providers.asr import (
    PARAKEET_V3_SUPPORTED_LANGUAGES,
    BaseGenderClassifierProvider,
    estimate_vocal_f0_gender,
)
from cine_pipeline.providers.embeddings import BaseVoiceprintProvider, l2_normalize
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.schemas import (
    AudioStemsResult,
    PipelineJobConfig,
    PipelineStage,
    SegmentStatus,
    SpeakerTurn,
    TranscriptRawResult,
    TranscriptSegment,
    VoiceEntryType,
    WordTimestamp,
)
from cine_pipeline.stages.dynamic_cast import (
    DEFAULT_FACE_COS_THRESHOLD,
    DEFAULT_POST_MERGE_RESIDUAL_VOICE_THRESHOLD,
    DEFAULT_POST_MERGE_VOICE_THRESHOLD,
    DEFAULT_VOICE_COS_THRESHOLD,
    DynamicCastConfig,
    enroll_dynamic_audiovisual_cast,
    load_dynamic_cast_embeddings,
    save_dynamic_cast_artifacts,
)
from cine_pipeline.state import StateStore
from cine_pipeline.voice_bank.store import VoiceBankStore

_PHANTOM_BLOCKLIST_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"thanks\s+for\s+watching", re.IGNORECASE),
    re.compile(r"\bsubscribe\b", re.IGNORECASE),
    re.compile(r"amara\.org", re.IGNORECASE),
    re.compile(r"[♪♫]"),
)
_WORD_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)
_NON_LATIN_ALPHA_RE = re.compile(
    r"[\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0600-\u06FF\u0590-\u05FF]"
)
_ASCII_LATIN_ALPHA_RE = re.compile(r"[A-Za-z]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.?!])\s+")
_SEGMENT_LIST_ADAPTER = TypeAdapter(list[TranscriptSegment])
_TURN_LIST_ADAPTER = TypeAdapter(list[SpeakerTurn])
DEFAULT_MERGE_MAX_GAP_SEC = 0.45
DEFAULT_MERGE_MAX_DURATION_SEC = 8.0
DEFAULT_UNFINISHED_MERGE_MAX_GAP_SEC = 0.85
DEFAULT_UNFINISHED_MERGE_MAX_DURATION_SEC = 9.5
HARD_MERGE_MAX_GAP_SEC = 1.2
MAX_INTERNAL_PAUSE_SPLIT_SEC = 1.2
MAX_ASR_SEGMENT_DURATION_SEC = 9.0
MAX_ASR_SEGMENT_SENTENCES = 2
MIN_SPLIT_FRAGMENT_WORDS = 2
MIN_SPLIT_FRAGMENT_SEC = 0.80
MAX_SINGLE_WORD_FRAGMENT_SEC = 1.10
FRAGMENT_ATTACH_MAX_GAP_SEC = 0.45
ASR_COLLAPSE_MIN_MEDIA_SEC = 30.0
ASR_COLLAPSE_MIN_COVERAGE_PCT = 15.0
ASR_COLLAPSE_MEAN_LOGPROB = -1.5
ARBITER_LOW_LOGPROB_THRESHOLD = -0.65
ARBITER_MEAN_WORD_PROB_THRESHOLD = 0.50
ARBITER_LOW_WORD_PROB_THRESHOLD = 0.25
ARBITER_MIN_LOW_PROB_WORDS = 2
GENDER_SPLIT_CONFIDENCE_THRESHOLD = 0.80
GENDER_MIN_SPLIT_SEGMENT_SEC = 0.80
GENDER_SHORT_SEGMENT_WEIGHT = 0.35
GENDER_POOLED_MIN_TOTAL_SEC = 0.80
GENDER_POOLED_MAX_TOTAL_SEC = 10.0
MAX_WHISPER_HOTWORDS = 15
HEAD_RECOVERY_MIN_GAP_SEC = 0.75
HEAD_RECOVERY_MAX_WINDOW_SEC = 15.0
HEAD_RECOVERY_RMS_THRESHOLD = 0.008
HEAD_RECOVERY_QUIET_RMS_THRESHOLD = 0.0022
HEAD_RECOVERY_MIN_ACTIVE_FRAMES = 5
HEAD_RECOVERY_QUIET_MIN_ACTIVE_FRAMES = 4
HEAD_RECOVERY_MAX_CLUSTERS = 3
HEAD_RECOVERY_PRE_PAD_SEC = 0.15
TAIL_RECOVERY_MIN_GAP_SEC = 0.75
TAIL_RECOVERY_MAX_WINDOW_SEC = 25.0
TAIL_RECOVERY_RMS_THRESHOLD = 0.008
TAIL_RECOVERY_MIN_ACTIVE_FRAMES = 5
TAIL_RECOVERY_PRE_PAD_SEC = 0.15
TAIL_RECOVERY_SILENCE_PAD_SEC = 0.50
MID_GAP_MIN_SEC = 2.2
MID_GAP_MIN_SEGMENT_SEC = 0.60
MID_GAP_RMS_THRESHOLD = 0.0045
MID_GAP_QUIET_RMS_THRESHOLD = 0.0022
MID_GAP_MIN_ACTIVE_FRAMES = 5
MID_GAP_MAX_SPANS = 6
_TRAILING_CLOSERS = "\"'”’»)]"


def _is_hotword_compatible_with_language(term: str, *, language: str = "en") -> bool:
    if not term.strip():
        return False
    norm_lang = (language or "").strip().lower()
    if not norm_lang or norm_lang == "auto":
        return True
    if norm_lang.startswith("en"):
        return bool(_ASCII_LATIN_ALPHA_RE.search(term)) and not bool(
            _NON_LATIN_ALPHA_RE.search(term)
        )
    if norm_lang in ("ru", "uk") or norm_lang.startswith(("ru-", "uk-")):
        return bool(re.search(r"[\u0400-\u04FF]", term))
    return True


def load_voice_bank_hotwords(
    voice_bank_dir: Path,
    *,
    max_items: int = MAX_WHISPER_HOTWORDS,
    language: str = "en",
    selected_ids: Sequence[str] | None = None,
) -> list[str]:
    """Load up to *max_items* unique cast names/aliases matching *language* script."""
    if max_items <= 0 or not voice_bank_dir.exists():
        return []
    try:
        manifest = VoiceBankStore(voice_bank_dir).load_manifest()
    except Exception:
        return []

    selected_set = {item.strip() for item in selected_ids if item.strip()} if selected_ids else None
    seen: set[str] = set()
    names: list[str] = []
    for entry in manifest.entries:
        if entry.entry_type != VoiceEntryType.CAST:
            continue
        if selected_set is not None and entry.id not in selected_set:
            continue
        for candidate in (entry.display_name, *entry.aliases):
            name = candidate.strip()
            if not _is_hotword_compatible_with_language(name, language=language):
                continue
            key = name.lower()
            if key in seen:
                continue
            seen.add(key)
            names.append(name)
            if len(names) >= max_items:
                return names
    return names


def needs_arbiter_verification(seg: TranscriptSegment) -> bool:
    """Return True if *seg* is SUSPECT, low-logprob, low-mean-word, or >=2 low-prob words."""
    if seg.status == SegmentStatus.SUSPECT:
        return True
    if seg.avg_logprob is not None and seg.avg_logprob < ARBITER_LOW_LOGPROB_THRESHOLD:
        return True
    word_probs = [w.probability for w in seg.words if w.probability is not None]
    if word_probs:
        if (sum(word_probs) / len(word_probs)) < ARBITER_MEAN_WORD_PROB_THRESHOLD:
            return True
        if (
            sum(1 for p in word_probs if p < ARBITER_LOW_WORD_PROB_THRESHOLD)
            >= ARBITER_MIN_LOW_PROB_WORDS
        ):
            return True
    return (
        len(seg.words) <= 2
        and (seg.end - seg.start) >= 1.2
        and len(seg.text.strip()) <= 16
    )


def _ends_with_terminal_punctuation(text: str) -> bool:
    stripped = text.rstrip().rstrip(_TRAILING_CLOSERS).rstrip()
    return bool(stripped) and stripped[-1] in ".?!"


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


_CYRILLIC_ALPHA_RE = re.compile(r"[\u0400-\u04FF]")
_LATIN_EUROPE_LANGS: frozenset[str] = frozenset({"en", "de", "fr", "es", "it", "pt", "pl", "tr"})
_CYRILLIC_LANGS: frozenset[str] = frozenset({"ru", "uk"})


def _is_foreign_script_hallucination(text: str, *, language: str = "en") -> bool:
    """Return True when *text* is predominantly in an unexpected script for *language*."""
    norm_lang = (language or "").strip().lower().split("-", 1)[0]
    if not norm_lang or norm_lang == "auto":
        return False
    if norm_lang in _LATIN_EUROPE_LANGS:
        latin_cnt = len(_ASCII_LATIN_ALPHA_RE.findall(text))
        non_latin_cnt = len(_NON_LATIN_ALPHA_RE.findall(text))
        total_alpha = latin_cnt + non_latin_cnt
        if total_alpha == 0:
            return False
        return (non_latin_cnt / float(total_alpha)) > 0.50
    if norm_lang in _CYRILLIC_LANGS:
        cyr_cnt = len(_CYRILLIC_ALPHA_RE.findall(text))
        other_cnt = len(_ASCII_LATIN_ALPHA_RE.findall(text)) + len(
            re.findall(r"[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0600-\u06FF\u0590-\u05FF]", text)
        )
        total_alpha = cyr_cnt + other_cnt
        if total_alpha == 0:
            return False
        return (other_cnt / float(total_alpha)) > 0.50
    return False


def _is_non_latin_hallucination(text: str, *, language: str = "en") -> bool:
    """Backward-compatible alias for `_is_foreign_script_hallucination`."""
    return _is_foreign_script_hallucination(text, language=language)


def _has_high_non_latin_ratio(
    segments: Sequence[TranscriptSegment],
    *,
    language: str = "en",
    threshold: float = 0.30,
) -> bool:
    norm_lang = (language or "").strip().lower().split("-", 1)[0]
    if norm_lang not in _LATIN_EUROPE_LANGS:
        return False
    latin_cnt = 0
    non_latin_cnt = 0
    for seg in segments:
        if seg.status == SegmentStatus.DROPPED_HALLUCINATION:
            continue
        latin_cnt += len(_ASCII_LATIN_ALPHA_RE.findall(seg.text))
        non_latin_cnt += len(_NON_LATIN_ALPHA_RE.findall(seg.text))
    total = latin_cnt + non_latin_cnt
    if total == 0:
        return False
    return (non_latin_cnt / float(total)) > threshold


def _count_sentences(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    parts = [p for p in _SENTENCE_SPLIT_RE.split(stripped) if p.strip()]
    return max(1, len(parts))


def is_high_confidence_speech_segment(
    seg: TranscriptSegment,
    *,
    language: str = "en",
) -> bool:
    """Return True when *seg* is crisp, high-confidence speech that must not be dropped."""
    stripped = seg.text.strip()
    if not stripped:
        return False
    if any(pattern.search(stripped) for pattern in _PHANTOM_BLOCKLIST_RES):
        return False
    if _has_consecutive_ngram_repeat(stripped, min_repeats=3, max_ngram=6):
        return False
    if _is_foreign_script_hallucination(stripped, language=language):
        return False
    if seg.avg_logprob is None or seg.avg_logprob <= -0.40:
        return False
    if seg.no_speech_prob is not None and seg.no_speech_prob >= 0.60:
        return False
    if seg.compression_ratio is not None and seg.compression_ratio > 2.4:
        return False

    word_probs = [w.probability for w in seg.words if w.probability is not None]
    if word_probs:
        mean_word_prob = sum(word_probs) / float(len(word_probs))
        if mean_word_prob < 0.70 and not (mean_word_prob >= 0.65 and seg.avg_logprob > -0.35):
            return False
    return True


def evaluate_segment_quality(
    seg: TranscriptSegment,
    *,
    language: str = "en",
) -> SegmentStatus:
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
    if chars_per_sec > 35.0 and not (
        duration < 1.0 and is_high_confidence_speech_segment(seg, language=language)
    ):
        return SegmentStatus.SUSPECT

    if _has_consecutive_ngram_repeat(stripped, min_repeats=3, max_ngram=6):
        return SegmentStatus.SUSPECT

    if _is_foreign_script_hallucination(stripped, language=language):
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


def _scan_active_spans_in_window(
    wav_path: Path,
    window_start_sec: float,
    window_end_sec: float,
    *,
    rms_threshold: float,
    min_active_frames: int,
    pre_pad_sec: float,
    clamp_start_sec: float,
    clamp_end_sec: float,
    max_span_sec: float = 12.0,
    max_clusters: int = HEAD_RECOVERY_MAX_CLUSTERS,
) -> list[tuple[float, float]]:
    """Scan `[window_start_sec, window_end_sec]` in 20 ms frames and return clusters."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            if sr <= 0 or nframes <= 0 or sw != 2:
                return []
            total_dur = float(nframes) / float(sr)
            w_start = max(0.0, min(float(window_start_sec), total_dur))
            w_end = max(w_start, min(float(window_end_sec), total_dur))
            if (w_end - w_start) < 0.25:
                return []
            start_frame = int(round(w_start * sr))
            end_frame = int(round(w_end * sr))
            count = max(0, min(end_frame, nframes) - start_frame)
            if count <= 0:
                return []
            wf.setpos(start_frame)
            raw = wf.readframes(count)
    except (wave.Error, OSError, EOFError, ValueError):
        return []

    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    frame_samples = max(1, int(round(0.02 * sr)))
    num_frames = arr.size // frame_samples
    if num_frames < min_active_frames:
        return []

    frames = arr[: num_frames * frame_samples].reshape(num_frames, frame_samples)
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    active_idx = np.flatnonzero(frame_rms >= rms_threshold)
    if active_idx.size < min_active_frames:
        return []

    actual_search_start = float(start_frame) / float(sr)
    gap_frames = int(round(1.2 / 0.02))
    clusters: list[tuple[int, int, float]] = []
    c_start = int(active_idx[0])
    c_prev = c_start
    c_energy = float(frame_rms[c_start])
    c_count = 1
    for idx_val in active_idx[1:]:
        iv = int(idx_val)
        if (iv - c_prev) > gap_frames:
            if c_count >= min_active_frames:
                clusters.append((c_start, c_prev, c_energy))
            c_start = iv
            c_energy = float(frame_rms[iv])
            c_count = 1
        else:
            c_energy += float(frame_rms[iv])
            c_count += 1
        c_prev = iv
    if c_count >= min_active_frames:
        clusters.append((c_start, c_prev, c_energy))

    if len(clusters) >= 2:
        first_c = clusters[0]
        first_dur = (first_c[1] - first_c[0] + 1) * 0.02
        if first_c[0] * 0.02 < 0.35 and first_dur < 0.60:
            clusters = clusters[1:]

    if not clusters:
        clusters = [(int(active_idx[0]), int(active_idx[-1]), float(np.sum(frame_rms[active_idx])))]

    if len(clusters) > max_clusters:
        top = sorted(clusters, key=lambda item: (-item[2], item[0]))[:max_clusters]
        clusters = sorted(top, key=lambda item: item[0])

    spans: list[tuple[float, float]] = []
    for first_idx, last_idx, _energy in clusters:
        onset_sec = actual_search_start + float(first_idx) * 0.02
        offset_sec = actual_search_start + (float(last_idx) + 1.0) * 0.02
        span_start = max(clamp_start_sec, onset_sec - pre_pad_sec)
        span_end = min(clamp_end_sec, total_dur, offset_sec + 0.25)
        if (span_end - span_start) > max_span_sec:
            span_end = min(clamp_end_sec, total_dur, span_start + max_span_sec)
        if (span_end - span_start) >= 0.25:
            spans.append((round(span_start, 3), round(span_end, 3)))
    return spans


def _scan_active_span_in_window(
    wav_path: Path,
    window_start_sec: float,
    window_end_sec: float,
    *,
    rms_threshold: float,
    min_active_frames: int,
    pre_pad_sec: float,
    clamp_start_sec: float,
    clamp_end_sec: float,
    max_span_sec: float = 12.0,
) -> tuple[float, float] | None:
    """Scan `[window_start_sec, window_end_sec]` in 20 ms frames for speech energy."""
    spans = _scan_active_spans_in_window(
        wav_path,
        window_start_sec,
        window_end_sec,
        rms_threshold=rms_threshold,
        min_active_frames=min_active_frames,
        pre_pad_sec=pre_pad_sec,
        clamp_start_sec=clamp_start_sec,
        clamp_end_sec=clamp_end_sec,
        max_span_sec=max_span_sec,
        max_clusters=1,
    )
    return spans[0] if spans else None


def find_active_head_spans(
    wav_path: Path,
    before_sec: float,
    *,
    min_gap_sec: float = HEAD_RECOVERY_MIN_GAP_SEC,
    max_window_sec: float = HEAD_RECOVERY_MAX_WINDOW_SEC,
    rms_threshold: float = HEAD_RECOVERY_RMS_THRESHOLD,
    quiet_rms_threshold: float = HEAD_RECOVERY_QUIET_RMS_THRESHOLD,
    min_active_frames: int = HEAD_RECOVERY_MIN_ACTIVE_FRAMES,
    quiet_min_active_frames: int = HEAD_RECOVERY_QUIET_MIN_ACTIVE_FRAMES,
    pre_pad_sec: float = HEAD_RECOVERY_PRE_PAD_SEC,
    max_clusters: int = HEAD_RECOVERY_MAX_CLUSTERS,
) -> list[tuple[float, float]]:
    """Return chronological `(start_sec, end_sec)` spans of uncovered speech before *before_sec*."""
    safe_before = max(0.0, float(before_sec))
    if safe_before < min_gap_sec:
        return []
    win_start = max(0.0, safe_before - max_window_sec)
    spans = _scan_active_spans_in_window(
        wav_path,
        win_start,
        safe_before,
        rms_threshold=rms_threshold,
        min_active_frames=min_active_frames,
        pre_pad_sec=pre_pad_sec,
        clamp_start_sec=0.0,
        clamp_end_sec=safe_before,
        max_clusters=max_clusters,
    )
    prefix_end = (spans[0][0] - 0.5) if spans else safe_before
    if (prefix_end - win_start) >= 0.35 and len(spans) < max_clusters:
        quiet_spans = _scan_active_spans_in_window(
            wav_path,
            win_start,
            prefix_end,
            rms_threshold=quiet_rms_threshold,
            min_active_frames=quiet_min_active_frames,
            pre_pad_sec=pre_pad_sec,
            clamp_start_sec=0.0,
            clamp_end_sec=prefix_end,
            max_clusters=max(1, max_clusters - len(spans)),
        )
        spans = sorted([*quiet_spans, *spans], key=lambda item: item[0])
    return spans[:max_clusters]


def find_active_head_span(
    wav_path: Path,
    before_sec: float,
    *,
    min_gap_sec: float = HEAD_RECOVERY_MIN_GAP_SEC,
    max_window_sec: float = HEAD_RECOVERY_MAX_WINDOW_SEC,
    rms_threshold: float = HEAD_RECOVERY_RMS_THRESHOLD,
    min_active_frames: int = HEAD_RECOVERY_MIN_ACTIVE_FRAMES,
    pre_pad_sec: float = HEAD_RECOVERY_PRE_PAD_SEC,
) -> tuple[float, float] | None:
    """Return `(start_sec, end_sec)` of uncovered speech energy before *before_sec*, or `None`."""
    safe_before = max(0.0, float(before_sec))
    if safe_before < min_gap_sec:
        return None
    win_start = max(0.0, safe_before - max_window_sec)
    return _scan_active_span_in_window(
        wav_path,
        win_start,
        safe_before,
        rms_threshold=rms_threshold,
        min_active_frames=min_active_frames,
        pre_pad_sec=pre_pad_sec,
        clamp_start_sec=0.0,
        clamp_end_sec=safe_before,
    )


def find_active_tail_span(
    wav_path: Path,
    after_sec: float,
    *,
    min_gap_sec: float = TAIL_RECOVERY_MIN_GAP_SEC,
    max_window_sec: float = TAIL_RECOVERY_MAX_WINDOW_SEC,
    rms_threshold: float = TAIL_RECOVERY_RMS_THRESHOLD,
    min_active_frames: int = TAIL_RECOVERY_MIN_ACTIVE_FRAMES,
    pre_pad_sec: float = TAIL_RECOVERY_PRE_PAD_SEC,
) -> tuple[float, float] | None:
    """Return `(start_sec, end_sec)` of uncovered speech energy after *after_sec*, or `None`."""
    total_dur = _measure_wav_duration_sec(wav_path)
    if total_dur <= 0.0:
        return None
    safe_after = max(0.0, float(after_sec))
    if (total_dur - safe_after) < min_gap_sec:
        return None

    forward_end = min(total_dur, safe_after + max_window_sec)
    span = _scan_active_span_in_window(
        wav_path,
        safe_after,
        forward_end,
        rms_threshold=rms_threshold,
        min_active_frames=min_active_frames,
        pre_pad_sec=pre_pad_sec,
        clamp_start_sec=safe_after,
        clamp_end_sec=total_dur,
    )
    if span is not None:
        return span

    if (total_dur - safe_after) > max_window_sec:
        eof_start = max(safe_after, total_dur - 8.0)
        return _scan_active_span_in_window(
            wav_path,
            eof_start,
            total_dur,
            rms_threshold=rms_threshold,
            min_active_frames=min_active_frames,
            pre_pad_sec=pre_pad_sec,
            clamp_start_sec=safe_after,
            clamp_end_sec=total_dur,
        )
    return None


def find_active_mid_gaps(
    segments: Sequence[TranscriptSegment],
    wav_path: Path,
    *,
    fallback_wav_path: Path | None = None,
    diarization_turns: Sequence[SpeakerTurn] | None = None,
    min_gap_sec: float = MID_GAP_MIN_SEC,
    max_spans: int = MID_GAP_MAX_SPANS,
) -> list[tuple[float, float, Path]]:
    """Find uncovered interior gaps (`>= min_gap_sec`) with speech energy or diarization turns."""
    active = sorted(
        (
            s
            for s in segments
            if s.status != SegmentStatus.DROPPED_HALLUCINATION and s.text.strip()
        ),
        key=lambda s: (s.start, s.end, s.id),
    )
    if len(active) < 2:
        return []

    has_fb = (
        fallback_wav_path is not None
        and fallback_wav_path != wav_path
        and fallback_wav_path.exists()
    )
    candidates: list[tuple[float, float, Path]] = []

    for idx in range(1, len(active)):
        gap_start = active[idx - 1].end + 0.15
        gap_end = active[idx].start - 0.10
        if (gap_end - gap_start) < min_gap_sec:
            continue

        raw_spans: list[tuple[float, float]] = []
        if has_fb and fallback_wav_path is not None:
            raw_spans.extend(
                _scan_active_spans_in_window(
                    fallback_wav_path,
                    gap_start,
                    gap_end,
                    rms_threshold=MID_GAP_RMS_THRESHOLD,
                    min_active_frames=MID_GAP_MIN_ACTIVE_FRAMES,
                    pre_pad_sec=0.15,
                    clamp_start_sec=gap_start,
                    clamp_end_sec=gap_end,
                    max_clusters=3,
                )
            )
        raw_spans.extend(
            _scan_active_spans_in_window(
                wav_path,
                gap_start,
                gap_end,
                rms_threshold=MID_GAP_RMS_THRESHOLD,
                min_active_frames=MID_GAP_MIN_ACTIVE_FRAMES,
                pre_pad_sec=0.15,
                clamp_start_sec=gap_start,
                clamp_end_sec=gap_end,
                max_clusters=3,
            )
        )

        if diarization_turns:
            for turn in diarization_turns:
                t_st = max(gap_start, turn.start - 0.15)
                t_en = min(gap_end, turn.end + 0.15)
                if (t_en - t_st) >= 0.55:
                    raw_spans.append((round(t_st, 3), round(t_en, 3)))

        if not raw_spans:
            has_turn_overlap = bool(
                diarization_turns
                and any(
                    min(gap_end, t.end) - max(gap_start, t.start) >= 0.35
                    for t in diarization_turns
                )
            )
            quiet_src = (
                fallback_wav_path if (has_fb and fallback_wav_path is not None) else wav_path
            )
            if has_turn_overlap or _measure_span_rms(quiet_src, gap_start, gap_end) >= 0.0020:
                raw_spans.extend(
                    _scan_active_spans_in_window(
                        quiet_src,
                        gap_start,
                        gap_end,
                        rms_threshold=MID_GAP_QUIET_RMS_THRESHOLD,
                        min_active_frames=4,
                        pre_pad_sec=0.15,
                        clamp_start_sec=gap_start,
                        clamp_end_sec=gap_end,
                        max_clusters=3,
                    )
                )

        if not raw_spans:
            continue

        raw_spans.sort(key=lambda sp: (sp[0], sp[1]))
        merged_spans: list[tuple[float, float]] = [raw_spans[0]]
        for sp_st, sp_en in raw_spans[1:]:
            prev_st, prev_en = merged_spans[-1]
            if sp_st <= (prev_en + 0.25):
                merged_spans[-1] = (prev_st, max(prev_en, sp_en))
            else:
                merged_spans.append((sp_st, sp_en))

        for sp_st, sp_en in merged_spans:
            asr_rms = _measure_span_rms(wav_path, sp_st, sp_en) if wav_path.exists() else 0.0
            fb_rms = (
                _measure_span_rms(fallback_wav_path, sp_st, sp_en)
                if has_fb and fallback_wav_path is not None
                else 0.0
            )
            best_src = (
                fallback_wav_path
                if (
                    has_fb
                    and fallback_wav_path is not None
                    and (fb_rms >= asr_rms * 1.25 or asr_rms < 0.002)
                )
                else wav_path
            )
            t_st, t_en = _tighten_speech_span_by_rms(
                best_src,
                sp_st,
                sp_en,
                rms_threshold=MID_GAP_QUIET_RMS_THRESHOLD,
            )
            if (t_en - t_st) >= MID_GAP_MIN_SEGMENT_SEC:
                candidates.append((t_st, t_en, best_src))

    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[:max_spans]


_ARBITER_FILLER_TOKENS: frozenset[str] = frozenset(
    {
        "uh",
        "um",
        "erm",
        "er",
        "ah",
        "eh",
        "oh",
        "hmm",
        "mm",
        "mhm",
        "huh",
        "uhh",
        "umm",
        "aah",
        "ooh",
        "hm",
    }
)
_ARBITER_WEAK_TOKENS: frozenset[str] = _ARBITER_FILLER_TOKENS | frozenset(
    {"just", "as", "like", "so", "well", "and", "or", "the", "a", "an", "to", "of", "in"}
)


def _arbiter_filler_stats(text: str) -> tuple[float, int, int, list[str]]:
    tokens = [tok.lower() for tok in _WORD_TOKEN_RE.findall(text)]
    if not tokens:
        return (0.0, 0, 0, [])
    filler_count = sum(1 for tok in tokens if tok in _ARBITER_FILLER_TOKENS)
    content_count = sum(
        1 for tok in tokens if len(tok) >= 3 and tok not in _ARBITER_FILLER_TOKENS
    )
    filler_ratio = float(filler_count) / float(len(tokens))
    return (filler_ratio, filler_count, content_count, tokens)


def _has_confident_whisper_core(
    seg: TranscriptSegment,
    *,
    language: str = "en",
) -> tuple[bool, list[str]]:
    """Return `(has_confident_core, confident_words)` for non-poisoned Whisper segments."""
    cleaned = seg.text.strip()
    if not cleaned:
        return (False, [])
    if (
        _is_foreign_script_hallucination(cleaned, language=language)
        or _has_consecutive_ngram_repeat(cleaned, min_repeats=3, max_ngram=6)
        or any(p.search(cleaned) for p in _PHANTOM_BLOCKLIST_RES)
    ):
        return (False, [])

    confident_words: list[str] = []
    content_probs: list[float] = []
    word_probs: list[float] = []
    for w in seg.words:
        if w.probability is None:
            continue
        word_probs.append(float(w.probability))
        for tok in _WORD_TOKEN_RE.findall(w.word):
            low = tok.lower()
            if low in _ARBITER_FILLER_TOKENS:
                continue
            if len(tok) >= 4 and w.probability >= 0.90:
                confident_words.append(low)
            if len(tok) >= 3:
                content_probs.append(float(w.probability))

    low_prob_count = sum(1 for p in word_probs if p < ARBITER_LOW_WORD_PROB_THRESHOLD)
    mean_prob = (sum(word_probs) / float(len(word_probs))) if word_probs else 0.0
    if confident_words and (low_prob_count < ARBITER_MIN_LOW_PROB_WORDS or mean_prob >= 0.55):
        return (True, confident_words)
    if content_probs and low_prob_count < ARBITER_MIN_LOW_PROB_WORDS:
        high_share = sum(1 for p in content_probs if p >= 0.85) / float(len(content_probs))
        if high_share >= 0.50:
            return (True, [])
    return (False, [])


def _should_reject_arbiter_over_whisper(
    seg: TranscriptSegment,
    arbiter_text: str,
    *,
    language: str = "en",
) -> bool:
    """Reject filler/low-similarity Parakeet output that would corrupt confident Whisper words."""
    if not arbiter_text.strip():
        return False
    has_core, confident_words = _has_confident_whisper_core(seg, language=language)
    if not has_core:
        return False

    filler_ratio, filler_count, _content_cnt, arb_tokens = _arbiter_filler_stats(arbiter_text)
    if filler_ratio >= 0.35:
        return True

    w_norm = " ".join(_WORD_TOKEN_RE.findall(seg.text.lower()))
    a_norm = " ".join(arb_tokens)
    line_sim = difflib.SequenceMatcher(None, w_norm, a_norm).ratio() if (w_norm and a_norm) else 0.0

    if confident_words:
        any_preserved = False
        for cw in confident_words:
            best_tok_sim = max(
                (difflib.SequenceMatcher(None, cw, at).ratio() for at in arb_tokens),
                default=0.0,
            )
            if best_tok_sim >= 0.72:
                any_preserved = True
                break
        if not any_preserved and line_sim < 0.55:
            return True
    elif line_sim < 0.45 and filler_count >= 1:
        return True
    return False


def _score_arbiter_candidate(
    text: str,
    seg_dur: float,
    *,
    language: str = "en",
) -> tuple[int, int, int]:
    """Score non-hallucination arbiter text by validity, word count, and length."""
    cleaned = text.strip()
    if not cleaned:
        return (0, 0, 0)
    if (
        _has_consecutive_ngram_repeat(cleaned, min_repeats=3, max_ngram=6)
        or _is_foreign_script_hallucination(cleaned, language=language)
        or any(p.search(cleaned) for p in _PHANTOM_BLOCKLIST_RES)
    ):
        return (0, 0, 0)
    if (len(cleaned) / max(seg_dur, 0.25)) > 35.0:
        return (0, 0, 0)
    filler_ratio, filler_count, content_count, tokens = _arbiter_filler_stats(cleaned)
    if filler_count > 0 and (filler_ratio >= 0.50 or content_count == 0):
        return (0, 0, 0)
    if filler_count >= 2 and tokens and all(tok in _ARBITER_WEAK_TOKENS for tok in tokens):
        return (0, 0, 0)
    words = len(cleaned.split())
    return (1, min(words, 40), min(len(cleaned), 240))


def _write_padded_boundary_wav(
    wav_path: Path,
    start_sec: float,
    end_sec: float,
    out_path: Path,
    *,
    lead_silence_sec: float = 0.0,
    tail_silence_sec: float = TAIL_RECOVERY_SILENCE_PAD_SEC,
    normalize_quiet: bool = False,
) -> Path | None:
    """Slice `[start_sec, end_sec]` from *wav_path* with optional leading/trailing silence."""
    try:
        with wave.open(str(wav_path), "rb") as src:
            params = src.getparams()
            sr = params.framerate
            nframes = params.nframes
            if sr <= 0 or nframes <= 0 or params.sampwidth != 2:
                return None
            total_dur = float(nframes) / float(sr)
            st = max(0.0, min(start_sec, total_dur))
            en = max(st, min(end_sec, total_dur))
            start_frame = int(round(st * sr))
            end_frame = int(round(en * sr))
            frame_count = max(0, min(end_frame, nframes) - start_frame)
            if frame_count <= 0:
                return None
            src.setpos(start_frame)
            raw = src.readframes(frame_count)
    except (wave.Error, OSError, EOFError, ValueError):
        return None

    if normalize_quiet and raw:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if pcm.size > 0:
            rms_val = float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64))))
            peak_val = float(np.max(np.abs(pcm)))
            if rms_val < 0.015 and peak_val > 1e-4:
                gain = min(12.0, 0.50 / peak_val)
                pcm = np.clip(np.rint(pcm * gain * 32767.0), -32768, 32767).astype("<i2")
                raw = pcm.tobytes()

    lead_frames = max(0, int(round(lead_silence_sec * sr)))
    tail_frames = max(0, int(round(tail_silence_sec * sr)))
    lead_bytes = b"\x00" * (lead_frames * params.nchannels * params.sampwidth)
    tail_bytes = b"\x00" * (tail_frames * params.nchannels * params.sampwidth)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as dst:
        dst.setnchannels(params.nchannels)
        dst.setsampwidth(params.sampwidth)
        dst.setframerate(sr)
        dst.writeframes(lead_bytes + raw + tail_bytes)
    return out_path


def _write_padded_tail_wav(
    wav_path: Path,
    start_sec: float,
    end_sec: float,
    out_path: Path,
    *,
    silence_pad_sec: float = TAIL_RECOVERY_SILENCE_PAD_SEC,
) -> Path | None:
    """Slice `[start_sec, end_sec]` from *wav_path* and append trailing silence."""
    return _write_padded_boundary_wav(
        wav_path,
        start_sec,
        end_sec,
        out_path,
        lead_silence_sec=0.0,
        tail_silence_sec=silence_pad_sec,
    )


def _measure_span_rms(wav_path: Path, start_sec: float, end_sec: float) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            if sr <= 0 or nframes <= 0 or sw != 2:
                return 0.0
            total_dur = float(nframes) / float(sr)
            st = max(0.0, min(start_sec, total_dur))
            en = max(st, min(end_sec, total_dur))
            start_frame = int(round(st * sr))
            end_frame = int(round(en * sr))
            count = max(0, min(end_frame, nframes) - start_frame)
            if count <= 0:
                return 0.0
            wf.setpos(start_frame)
            raw = wf.readframes(count)
    except (wave.Error, OSError, EOFError, ValueError):
        return 0.0
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if nch > 1 and arr.size > 0:
        arr = arr.reshape(-1, nch).mean(axis=1)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))


def _tighten_speech_span_by_rms(
    wav_path: Path,
    start_sec: float,
    end_sec: float,
    *,
    rms_threshold: float = TAIL_RECOVERY_RMS_THRESHOLD,
) -> tuple[float, float]:
    """Tighten `[start_sec, end_sec]` to the dominant local speech burst by RMS energy."""
    if (end_sec - start_sec) <= 1.5:
        return (round(start_sec, 3), round(end_sec, 3))
    try:
        with wave.open(str(wav_path), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            if sr <= 0 or nframes <= 0 or sw != 2:
                return (round(start_sec, 3), round(end_sec, 3))
            total_dur = float(nframes) / float(sr)
            st = max(0.0, min(start_sec, total_dur))
            en = max(st, min(end_sec, total_dur))
            sf = int(round(st * sr))
            ef = int(round(en * sr))
            count = max(0, min(ef, nframes) - sf)
            if count <= 0:
                return (round(start_sec, 3), round(end_sec, 3))
            wf.setpos(sf)
            raw = wf.readframes(count)
    except (wave.Error, OSError, EOFError, ValueError):
        return (round(start_sec, 3), round(end_sec, 3))

    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if nch > 1 and arr.size > 0:
        arr = arr.reshape(-1, nch).mean(axis=1)
    frame_samples = max(1, int(round(0.02 * sr)))
    num_frames = arr.size // frame_samples
    if num_frames < 5:
        return (round(start_sec, 3), round(end_sec, 3))

    frames = arr[: num_frames * frame_samples].reshape(num_frames, frame_samples)
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    p90 = float(np.percentile(frame_rms, 90))
    eff_thr = max(rms_threshold, p90 * 0.25)
    active = np.flatnonzero(frame_rms >= eff_thr)
    if active.size < 3:
        return (round(start_sec, 3), round(end_sec, 3))

    gap_frames = int(round(1.0 / 0.02))
    clusters: list[tuple[int, int, float]] = []
    c_start = int(active[0])
    c_prev = c_start
    c_energy = float(frame_rms[c_start])
    for idx_val in active[1:]:
        iv = int(idx_val)
        if (iv - c_prev) > gap_frames:
            clusters.append((c_start, c_prev, c_energy))
            c_start = iv
            c_energy = float(frame_rms[iv])
        else:
            c_energy += float(frame_rms[iv])
        c_prev = iv
    clusters.append((c_start, c_prev, c_energy))
    best_c = max(clusters, key=lambda item: (item[2], -item[0]))
    base_t = float(sf) / float(sr)
    tight_start = max(st, base_t + float(best_c[0]) * 0.02 - 0.12)
    tight_end = min(en, base_t + (float(best_c[1]) + 1.0) * 0.02 + 0.18)
    if (tight_end - tight_start) < 0.30:
        return (round(start_sec, 3), round(end_sec, 3))
    return (round(tight_start, 3), round(tight_end, 3))


def _should_preserve_eof_tail_segment(
    seg: TranscriptSegment,
    audio_path: Path,
    total_dur: float,
) -> bool:
    """Return True when an EOF `SUSPECT` segment has real speech and clean metrics."""
    if total_dur <= 0.0 or seg.end < (total_dur - 1.75):
        return False
    stripped = seg.text.strip()
    if not stripped:
        return False
    if _has_consecutive_ngram_repeat(stripped, min_repeats=3, max_ngram=6):
        return False
    if any(p.search(stripped) for p in _PHANTOM_BLOCKLIST_RES):
        return False
    if seg.no_speech_prob is not None and seg.no_speech_prob >= 0.35:
        return False
    if seg.compression_ratio is not None and seg.compression_ratio > 2.0:
        return False
    has_confident_word = any(
        w.probability is not None and w.probability >= 0.70 for w in seg.words
    )
    has_decent_logprob = seg.avg_logprob is not None and seg.avg_logprob >= -1.0
    if not (has_confident_word or has_decent_logprob):
        return False
    return _measure_span_rms(audio_path, seg.start, seg.end) >= TAIL_RECOVERY_RMS_THRESHOLD


def split_segments_on_speaker_turns(
    segments: Sequence[TranscriptSegment],
    turns: Sequence[SpeakerTurn],
    *,
    min_turn_words: int = 2,
    min_turn_dur_sec: float = 0.60,
    min_punct_turn_dur_sec: float = 0.45,
    min_boundary_pause_sec: float = 0.15,
) -> list[TranscriptSegment]:
    """Split an ASR segment on word boundaries when *turns* show a genuine speaker change."""
    if not turns:
        return [seg.model_copy() for seg in segments]

    def _word_speaker(word: WordTimestamp, fallback: str) -> str:
        overlaps: dict[str, float] = {}
        for turn in turns:
            ov = min(word.end, turn.end) - max(word.start, turn.start)
            if ov > 0.0:
                overlaps[turn.speaker] = overlaps.get(turn.speaker, 0.0) + ov
        if overlaps:
            return min(overlaps.keys(), key=lambda spk: (-overlaps[spk], spk))
        return fallback

    def _is_valid_split(
        left_words: Sequence[WordTimestamp],
        right_words: Sequence[WordTimestamp],
    ) -> bool:
        if len(left_words) < min_turn_words or len(right_words) < min_turn_words:
            return False
        left_dur = max(0.0, left_words[-1].end - left_words[0].start)
        right_dur = max(0.0, right_words[-1].end - right_words[0].start)
        if left_dur >= min_turn_dur_sec and right_dur >= min_turn_dur_sec:
            return True
        if left_dur >= min_punct_turn_dur_sec and right_dur >= min_punct_turn_dur_sec:
            pause = max(0.0, right_words[0].start - left_words[-1].end)
            if (
                _ends_with_terminal_punctuation(left_words[-1].word)
                or pause >= min_boundary_pause_sec
            ):
                return True
        return False

    out: list[TranscriptSegment] = []
    for seg in segments:
        words = [w for w in seg.words if w.word.strip()]
        if (
            seg.status == SegmentStatus.DROPPED_HALLUCINATION
            or not seg.text.strip()
            or len(words) < (min_turn_words * 2)
        ):
            out.append(seg.model_copy())
            continue

        word_speakers = [_word_speaker(w, seg.speaker) for w in words]
        # Smooth out 1-word blips flanked by the same speaker on both sides
        for i in range(1, len(word_speakers) - 1):
            if (
                word_speakers[i - 1] == word_speakers[i + 1]
                and word_speakers[i] != word_speakers[i - 1]
            ):
                word_speakers[i] = word_speakers[i - 1]

        runs: list[tuple[str, list[WordTimestamp]]] = []
        for w, spk in zip(words, word_speakers, strict=True):
            if runs and runs[-1][0] == spk:
                runs[-1][1].append(w)
            else:
                runs.append((spk, [w]))

        if len(runs) <= 1:
            out.append(seg.model_copy())
            continue

        # Merge any run that fails the split guard into an adjacent run
        merged = True
        while merged and len(runs) > 1:
            merged = False
            for idx in range(len(runs) - 1):
                left_spk, left_w = runs[idx]
                right_spk, right_w = runs[idx + 1]
                if not _is_valid_split(left_w, right_w):
                    # Keep the speaker with larger total word duration
                    left_dur = sum(max(0.01, w.end - w.start) for w in left_w)
                    right_dur = sum(max(0.01, w.end - w.start) for w in right_w)
                    keep_spk = left_spk if left_dur >= right_dur else right_spk
                    runs[idx : idx + 2] = [(keep_spk, [*left_w, *right_w])]
                    merged = True
                    break

        if len(runs) <= 1:
            out.append(seg.model_copy())
            continue

        for run_spk, run_words in runs:
            child_start = round(max(seg.start, run_words[0].start), 3)
            child_end = round(max(child_start, run_words[-1].end), 3)
            child_text = _join_word_tokens(run_words) or seg.text.strip()
            child = seg.model_copy(
                update={
                    "start": child_start,
                    "end": child_end,
                    "speaker": run_spk,
                    "text": child_text,
                    "words": list(run_words),
                }
            )
            new_status = (
                SegmentStatus.SUSPECT
                if seg.status == SegmentStatus.SUSPECT
                else evaluate_segment_quality(child)
            )
            out.append(child.model_copy(update={"status": new_status}))

    return [seg.model_copy(update={"id": idx}) for idx, seg in enumerate(out)]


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


def _join_word_tokens(words: Sequence[WordTimestamp]) -> str:
    parts = [w.word.strip() for w in words if w.word.strip()]
    return " ".join(parts).strip()


def _is_short_fragment_words(words: Sequence[WordTimestamp]) -> bool:
    """Return True if *words* is a tiny non-terminal fragment (<2 words <=1.1s or <0.8s & 2w)."""
    n_words = len(words)
    if n_words == 0:
        return True
    dur = max(0.0, words[-1].end - words[0].start)
    if n_words < MIN_SPLIT_FRAGMENT_WORDS:
        return dur <= MAX_SINGLE_WORD_FRAGMENT_SEC
    if n_words >= 3:
        return False
    if dur >= MIN_SPLIT_FRAGMENT_SEC:
        return False
    return not _ends_with_terminal_punctuation(_join_word_tokens(words))


def _is_short_fragment_segment(seg: TranscriptSegment) -> bool:
    """Return True if *seg* is a tiny non-terminal fragment (<2 words <=1.1s or <0.8s & 2w)."""
    words = [w for w in seg.words if w.word.strip()]
    n_words = len(words) if words else len(seg.text.split())
    if n_words == 0:
        return True
    dur = max(0.0, seg.end - seg.start)
    if n_words < MIN_SPLIT_FRAGMENT_WORDS:
        return dur <= MAX_SINGLE_WORD_FRAGMENT_SEC
    if n_words >= 3:
        return False
    if dur >= MIN_SPLIT_FRAGMENT_SEC:
        return False
    return not _ends_with_terminal_punctuation(seg.text)


def _merge_two_asr_segments(
    left: TranscriptSegment,
    right: TranscriptSegment,
) -> TranscriptSegment:
    dur_l = max(0.0, left.end - left.start)
    dur_r = max(0.0, right.end - right.start)
    combined_text = f"{left.text.strip()} {right.text.strip()}".strip()
    merged = left.model_copy(
        update={
            "start": min(left.start, right.start),
            "end": max(left.end, right.end),
            "text": combined_text,
            "words": [*left.words, *right.words],
            "avg_logprob": _weighted_optional_metric(
                left.avg_logprob, dur_l, right.avg_logprob, dur_r
            ),
            "compression_ratio": _weighted_optional_metric(
                left.compression_ratio, dur_l, right.compression_ratio, dur_r
            ),
            "no_speech_prob": _weighted_optional_metric(
                left.no_speech_prob, dur_l, right.no_speech_prob, dur_r
            ),
        }
    )
    if left.status == SegmentStatus.SUSPECT or right.status == SegmentStatus.SUSPECT:
        new_status = SegmentStatus.SUSPECT
    else:
        new_status = evaluate_segment_quality(merged)
    return merged.model_copy(update={"status": new_status})


def _pick_word_split_index(
    words: Sequence[WordTimestamp],
    *,
    max_duration_sec: float,
) -> int:
    total = len(words)
    if total <= 1:
        return 1
    mid = total // 2
    sent_candidates: list[tuple[float, float, float, int]] = []
    pause_candidates: list[tuple[float, float, float, int]] = []
    comma_candidates: list[tuple[float, float, int]] = []
    fallback_candidates: list[tuple[float, float, int]] = []

    for idx in range(1, total):
        prev_w = words[idx - 1]
        curr_w = words[idx]
        left_slice = words[:idx]
        right_slice = words[idx:]
        frag_penalty = (
            10.0
            if (_is_short_fragment_words(left_slice) or _is_short_fragment_words(right_slice))
            else 0.0
        )
        gap = max(0.0, curr_w.start - prev_w.end)
        dist_mid = abs(idx - mid) / float(total)
        left_dur = prev_w.end - words[0].start
        right_dur = words[-1].end - curr_w.start
        balanced_penalty = (
            0.0 if (left_dur <= max_duration_sec and right_dur <= max_duration_sec) else 1.0
        )
        if _ends_with_terminal_punctuation(prev_w.word):
            sent_candidates.append(
                (frag_penalty, balanced_penalty, dist_mid - 0.15 * min(gap, 2.0), idx)
            )
        if gap >= 0.35:
            pause_candidates.append(
                (frag_penalty, balanced_penalty, -gap + 0.5 * dist_mid, idx)
            )
        stripped_prev = prev_w.word.rstrip()
        if stripped_prev.endswith((",", ";", ":", "—", "-")):
            comma_candidates.append((frag_penalty, dist_mid, idx))
        fallback_candidates.append((frag_penalty, dist_mid, idx))

    if sent_candidates and min(sent_candidates)[0] == 0.0:
        return min(sent_candidates)[3]
    if pause_candidates and min(pause_candidates)[0] == 0.0:
        return min(pause_candidates)[3]
    if comma_candidates and min(comma_candidates)[0] == 0.0:
        return min(comma_candidates)[2]
    if sent_candidates:
        return min(sent_candidates)[3]
    if pause_candidates:
        return min(pause_candidates)[3]
    if comma_candidates:
        return min(comma_candidates)[2]
    return min(fallback_candidates)[2]


def _split_word_group_recursive(
    seg: TranscriptSegment,
    words: Sequence[WordTimestamp],
    *,
    max_duration_sec: float,
    max_sentences: int,
) -> list[TranscriptSegment]:
    if not words:
        return []
    text = _join_word_tokens(words) or seg.text.strip()
    start = round(max(seg.start, words[0].start), 3)
    end = round(max(start, words[-1].end), 3)
    dur = end - start

    if len(words) >= 2 and (dur > max_duration_sec or _count_sentences(text) > max_sentences):
        split_idx = _pick_word_split_index(words, max_duration_sec=max_duration_sec)
        left_words = words[:split_idx]
        right_words = words[split_idx:]
        if left_words and right_words:
            return [
                *_split_word_group_recursive(
                    seg,
                    left_words,
                    max_duration_sec=max_duration_sec,
                    max_sentences=max_sentences,
                ),
                *_split_word_group_recursive(
                    seg,
                    right_words,
                    max_duration_sec=max_duration_sec,
                    max_sentences=max_sentences,
                ),
            ]

    child = seg.model_copy(
        update={
            "start": start,
            "end": end,
            "text": text,
            "words": list(words),
        }
    )
    new_status = evaluate_segment_quality(child)
    if seg.status == SegmentStatus.SUSPECT:
        new_status = SegmentStatus.SUSPECT
    return [child.model_copy(update={"status": new_status})]


def _split_text_without_words(
    seg: TranscriptSegment,
    *,
    max_duration_sec: float,
    max_sentences: int,
) -> list[TranscriptSegment]:
    text = seg.text.strip()
    dur = max(0.0, seg.end - seg.start)
    if not text or (dur <= max_duration_sec and _count_sentences(text) <= max_sentences):
        return [seg.model_copy()]

    pieces = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]
    if len(pieces) <= 1:
        toks = text.split()
        if len(toks) <= 1:
            return [seg.model_copy()]
        n_chunks = max(2, int(np.ceil(dur / max_duration_sec)))
        n_chunks = min(n_chunks, len(toks))
        chunk_size = max(1, (len(toks) + n_chunks - 1) // n_chunks)
        pieces = [" ".join(toks[i : i + chunk_size]) for i in range(0, len(toks), chunk_size)]

    grouped: list[str] = []
    cur = ""
    for piece in pieces:
        candidate = f"{cur} {piece}".strip() if cur else piece
        est_dur = dur * (len(candidate) / float(max(1, len(text))))
        if cur and (_count_sentences(candidate) > max_sentences or est_dur > max_duration_sec):
            grouped.append(cur)
            cur = piece
        else:
            cur = candidate
    if cur:
        grouped.append(cur)

    # Prevent 1-word non-terminal fragments from being split off without word timestamps
    consolidated: list[str] = []
    for chunk_txt in grouped:
        if (
            consolidated
            and not _ends_with_terminal_punctuation(consolidated[-1])
            and (
                len(chunk_txt.split()) < MIN_SPLIT_FRAGMENT_WORDS
                or len(consolidated[-1].split()) < MIN_SPLIT_FRAGMENT_WORDS
            )
        ):
            consolidated[-1] = f"{consolidated[-1]} {chunk_txt}".strip()
        else:
            consolidated.append(chunk_txt)
    grouped = consolidated

    if len(grouped) <= 1:
        return [seg.model_copy()]

    total_chars = sum(max(1, len(g)) for g in grouped)
    cursor = seg.start
    out: list[TranscriptSegment] = []
    for idx, chunk_txt in enumerate(grouped):
        if idx == len(grouped) - 1:
            chunk_end = seg.end
        else:
            frac = max(1, len(chunk_txt)) / float(total_chars)
            chunk_end = min(seg.end, cursor + dur * frac)
        child = seg.model_copy(
            update={
                "start": round(cursor, 3),
                "end": round(max(cursor, chunk_end), 3),
                "text": chunk_txt,
                "words": [],
            }
        )
        new_status = evaluate_segment_quality(child)
        if seg.status == SegmentStatus.SUSPECT:
            new_status = SegmentStatus.SUSPECT
        out.append(child.model_copy(update={"status": new_status}))
        cursor = chunk_end
    return out


def split_long_asr_segments(
    segments: Sequence[TranscriptSegment],
    *,
    max_pause_sec: float = MAX_INTERNAL_PAUSE_SPLIT_SEC,
    max_duration_sec: float = MAX_ASR_SEGMENT_DURATION_SEC,
    max_sentences: int = MAX_ASR_SEGMENT_SENTENCES,
) -> list[TranscriptSegment]:
    """Split long ASR monologues on word pauses (>1.2s), sentence bounds (>2), or >9s span."""
    if not segments:
        return []

    split_out: list[TranscriptSegment] = []
    for seg in segments:
        if seg.status == SegmentStatus.DROPPED_HALLUCINATION or not seg.text.strip():
            split_out.append(seg.model_copy())
            continue

        words = [w for w in seg.words if w.word.strip()]
        if len(words) < 2:
            split_out.extend(
                _split_text_without_words(
                    seg,
                    max_duration_sec=max_duration_sec,
                    max_sentences=max_sentences,
                )
            )
            continue

        pause_groups: list[list[WordTimestamp]] = [[words[0]]]
        for w in words[1:]:
            if (w.start - pause_groups[-1][-1].end) > max_pause_sec:
                pause_groups.append([w])
            else:
                pause_groups[-1].append(w)

        if len(pause_groups) > 1:
            merged_groups: list[list[WordTimestamp]] = []
            idx = 0
            while idx < len(pause_groups):
                grp = pause_groups[idx]
                if _is_short_fragment_words(grp):
                    can_attach_prev = (
                        bool(merged_groups)
                        and not _ends_with_terminal_punctuation(
                            _join_word_tokens(merged_groups[-1])
                        )
                        and (grp[0].start - merged_groups[-1][-1].end) <= 2.0
                        and (grp[-1].end - merged_groups[-1][0].start) <= (max_duration_sec + 1.5)
                    )
                    can_attach_next = (
                        idx + 1 < len(pause_groups)
                        and not _ends_with_terminal_punctuation(_join_word_tokens(grp))
                        and (pause_groups[idx + 1][0].start - grp[-1].end) <= 2.0
                        and (pause_groups[idx + 1][-1].end - grp[0].start)
                        <= (max_duration_sec + 1.5)
                    )
                    if can_attach_prev and can_attach_next:
                        prev_gap = grp[0].start - merged_groups[-1][-1].end
                        next_gap = pause_groups[idx + 1][0].start - grp[-1].end
                        if prev_gap <= next_gap:
                            merged_groups[-1].extend(grp)
                        else:
                            pause_groups[idx + 1] = [*grp, *pause_groups[idx + 1]]
                        idx += 1
                        continue
                    if can_attach_prev:
                        merged_groups[-1].extend(grp)
                        idx += 1
                        continue
                    if can_attach_next:
                        pause_groups[idx + 1] = [*grp, *pause_groups[idx + 1]]
                        idx += 1
                        continue
                merged_groups.append(grp)
                idx += 1
            pause_groups = merged_groups

        for grp in pause_groups:
            split_out.extend(
                _split_word_group_recursive(
                    seg,
                    grp,
                    max_duration_sec=max_duration_sec,
                    max_sentences=max_sentences,
                )
            )

    reattached: list[TranscriptSegment] = []
    for seg in split_out:
        if (
            not reattached
            or seg.status == SegmentStatus.DROPPED_HALLUCINATION
            or not seg.text.strip()
        ):
            reattached.append(seg)
            continue
        prev = reattached[-1]
        if prev.status == SegmentStatus.DROPPED_HALLUCINATION or not prev.text.strip():
            reattached.append(seg)
            continue
        gap = seg.start - prev.end
        combined_dur = max(prev.end, seg.end) - prev.start
        can_reattach = (
            prev.speaker == seg.speaker
            and gap <= FRAGMENT_ATTACH_MAX_GAP_SEC
            and combined_dur <= (max_duration_sec + 1.5)
            and not _ends_with_terminal_punctuation(prev.text)
            and (_is_short_fragment_segment(seg) or _is_short_fragment_segment(prev))
        )
        if can_reattach:
            reattached[-1] = _merge_two_asr_segments(prev, seg)
        else:
            reattached.append(seg)

    return [seg.model_copy(update={"id": idx}) for idx, seg in enumerate(reattached)]


def _is_asr_collapsed(
    segments: Sequence[TranscriptSegment],
    audio_path: Path,
    total_dur_sec: float,
    *,
    language: str = "en",
) -> bool:
    """Detect early ASR cutoff or severe logprob/script degradation on clips > 30s."""
    if total_dur_sec <= ASR_COLLAPSE_MIN_MEDIA_SEC:
        return False

    active = [
        s
        for s in segments
        if s.status != SegmentStatus.DROPPED_HALLUCINATION and s.text.strip()
    ]
    mean_lp = _compute_mean_logprob(active or segments)
    if mean_lp is not None and mean_lp < ASR_COLLAPSE_MEAN_LOGPROB:
        return True

    if _has_high_non_latin_ratio(active, language=language, threshold=0.30):
        return True

    cov_pct = compute_speech_coverage_pct(active, total_dur_sec)
    if cov_pct < ASR_COLLAPSE_MIN_COVERAGE_PCT:
        if not active:
            if _measure_span_rms(audio_path, 0.0, total_dur_sec) >= 0.006:
                return True
        else:
            last_end = max(s.end for s in active)
            if last_end < total_dur_sec * 0.45 and (
                _measure_span_rms(audio_path, min(total_dur_sec, last_end + 1.0), total_dur_sec)
                >= 0.008
            ):
                return True
    return False


def _score_asr_pass(
    segments: Sequence[TranscriptSegment],
    total_dur_sec: float,
    *,
    language: str = "en",
) -> tuple[int, float, float]:
    """Rank competing ASR passes: prefer target script, higher coverage, better logprob."""
    active = [
        s
        for s in segments
        if s.status != SegmentStatus.DROPPED_HALLUCINATION and s.text.strip()
    ]
    script_ok = 0 if _has_high_non_latin_ratio(active, language=language, threshold=0.30) else 1
    cov = compute_speech_coverage_pct(active, max(total_dur_sec, 1.0))
    lp = _compute_mean_logprob(active or segments)
    lp_score = lp if lp is not None else -10.0
    return (script_ok, cov, lp_score)


def merge_adjacent_same_speaker_segments(
    segments: Sequence[TranscriptSegment],
    *,
    max_gap_sec: float = DEFAULT_MERGE_MAX_GAP_SEC,
    max_duration_sec: float = DEFAULT_MERGE_MAX_DURATION_SEC,
    unfinished_max_gap_sec: float = DEFAULT_UNFINISHED_MERGE_MAX_GAP_SEC,
    unfinished_max_duration_sec: float = DEFAULT_UNFINISHED_MERGE_MAX_DURATION_SEC,
) -> list[TranscriptSegment]:
    """Merge adjacent same-speaker OK/REPAIRED segments with syntactic pause awareness."""
    if not segments:
        return []

    mergeable_statuses = (SegmentStatus.OK, SegmentStatus.REPAIRED)
    merged: list[TranscriptSegment] = []

    for seg in segments:
        if not merged:
            merged.append(seg.model_copy())
            continue

        prev = merged[-1]
        is_unfinished = not _ends_with_terminal_punctuation(prev.text)
        eff_max_gap = min(
            HARD_MERGE_MAX_GAP_SEC,
            unfinished_max_gap_sec if is_unfinished else max_gap_sec,
        )
        eff_max_dur = unfinished_max_duration_sec if is_unfinished else max_duration_sec
        combined_preview = f"{prev.text.strip()} {seg.text.strip()}".strip()

        can_merge = (
            prev.status in mergeable_statuses
            and seg.status in mergeable_statuses
            and bool(prev.speaker.strip())
            and prev.speaker == seg.speaker
            and (seg.start - prev.end) < eff_max_gap
            and (max(prev.end, seg.end) - prev.start) <= (eff_max_dur + 1e-9)
            and _count_sentences(combined_preview) <= MAX_ASR_SEGMENT_SENTENCES
        )
        if not can_merge:
            merged.append(seg.model_copy())
            continue

        prev_dur = max(0.0, prev.end - prev.start)
        seg_dur = max(0.0, seg.end - seg.start)
        combined_text = f"{prev.text.strip()} {seg.text.strip()}".strip()

        prev_conf = prev.gender_confidence or 0.0
        seg_conf = seg.gender_confidence or 0.0
        merged_gender: str | None
        merged_conf: float | None
        if (
            seg.detected_gender is not None
            and (prev.detected_gender is None or seg_conf > prev_conf)
        ):
            merged_gender = seg.detected_gender
            merged_conf = seg.gender_confidence
        else:
            merged_gender = prev.detected_gender
            merged_conf = prev.gender_confidence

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
                "detected_gender": merged_gender,
                "gender_confidence": merged_conf,
            }
        )

    return [seg.model_copy(update={"id": idx}) for idx, seg in enumerate(merged)]


def _compute_mean_logprob(segments: Sequence[TranscriptSegment]) -> float | None:
    values = [seg.avg_logprob for seg in segments if seg.avg_logprob is not None]
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _prepare_diarization_wav(
    job_dir: Path,
    stage_dir: Path,
    stems: AudioStemsResult,
    fallback_asr_wav: Path,
) -> Path:
    """Prepare a 16 kHz mono WAV from `02_vocals_raw.wav` (before dereverb), or fallback."""
    vocals_raw = job_dir / stems.vocals_raw_wav
    if not vocals_raw.exists():
        return fallback_asr_wav

    out_wav = stage_dir / "00_diarize_raw_16k_mono.wav"
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        try:
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(vocals_raw),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(out_wav),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
            if out_wav.exists() and out_wav.stat().st_size > 0:
                return out_wav
        except (OSError, subprocess.SubprocessError):
            pass

    try:
        with wave.open(str(vocals_raw), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sr == 16000 and nch == 1 and sw == 2:
            shutil.copy2(vocals_raw, out_wav)
            return out_wav
        if sw == 2 and sr > 0:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            mono = arr.reshape(-1, max(1, nch)).mean(axis=1)
            if sr != 16000 and mono.size > 0:
                dst_len = max(1, int(round(mono.size * 16000.0 / float(sr))))
                src_idx = np.linspace(0.0, float(mono.size - 1), num=dst_len, dtype=np.float64)
                mono = np.interp(
                    src_idx,
                    np.arange(mono.size, dtype=np.float64),
                    mono.astype(np.float64),
                ).astype(np.float32)
            pcm = np.clip(np.rint(mono * 32767.0), -32768, 32767).astype("<i2")
            with wave.open(str(out_wav), "wb") as dst:
                dst.setnchannels(1)
                dst.setsampwidth(2)
                dst.setframerate(16000)
                dst.writeframes(pcm.tobytes())
            return out_wav
    except Exception:
        pass

    return fallback_asr_wav


def _call_diarize(
    diarizer: Any,
    audio_path: Path,
    *,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    clustering_threshold: float | None = None,
) -> list[SpeakerTurn]:
    kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(diarizer.diarize)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if min_speakers is not None and (accepts_var_kw or "min_speakers" in params):
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None and (accepts_var_kw or "max_speakers" in params):
            kwargs["max_speakers"] = max_speakers
        if clustering_threshold is not None and (
            accepts_var_kw or "clustering_threshold" in params
        ):
            kwargs["clustering_threshold"] = clustering_threshold
    except (TypeError, ValueError):
        pass
    turns: list[SpeakerTurn] = diarizer.diarize(audio_path, **kwargs)
    return turns


def _build_pooled_speaker_wav(
    slices: Sequence[Path],
    out_path: Path,
    *,
    max_total_sec: float = GENDER_POOLED_MAX_TOTAL_SEC,
) -> Path | None:
    """Concatenate up to *max_total_sec* of a speaker's WAV slices with 80ms silence gaps."""
    loaded: list[tuple[int, int, int, np.ndarray]] = []
    target_params: tuple[int, int, int] | None = None
    for path in slices:
        if not path.is_file():
            continue
        try:
            with wave.open(str(path), "rb") as wf:
                nch = wf.getnchannels()
                sw = wf.getsampwidth()
                sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
        except (wave.Error, OSError, EOFError):
            continue
        if sw != 2 or sr <= 0 or nch < 1:
            continue
        if target_params is None:
            target_params = (nch, sw, sr)
        elif (nch, sw, sr) != target_params:
            continue
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        if arr.size == 0:
            continue
        loaded.append((nch, sw, sr, arr))

    if not loaded or target_params is None:
        return None

    nch, sw, sr = target_params
    loaded.sort(key=lambda item: item[3].size, reverse=True)
    max_samples = int(max_total_sec * sr * nch)
    gap_samples = int(0.08 * sr * nch)
    fade_frames = max(1, int(0.01 * sr))
    gap_arr = np.zeros(gap_samples, dtype=np.float32)

    parts: list[np.ndarray] = []
    total_samples = 0
    for _, _, _, arr in loaded:
        if total_samples >= max_samples:
            break
        remaining = max_samples - total_samples
        piece = arr[:remaining].copy()
        frames = piece.size // nch
        eff_fade = min(fade_frames, frames // 2)
        if eff_fade > 0:
            ramp = np.linspace(0.0, 1.0, eff_fade, dtype=np.float32)
            reshaped = piece[: frames * nch].reshape(frames, nch)
            reshaped[:eff_fade] *= ramp[:, None]
            reshaped[-eff_fade:] *= ramp[::-1, None]
        if parts:
            parts.append(gap_arr)
            total_samples += gap_arr.size
        parts.append(piece)
        total_samples += piece.size

    if not parts:
        return None
    combined = np.clip(np.rint(np.concatenate(parts)), -32768, 32767).astype("<i2")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as dst:
        dst.setnchannels(nch)
        dst.setsampwidth(sw)
        dst.setframerate(sr)
        dst.writeframes(combined.tobytes())
    return out_path


def fuse_gender_signals(
    onnx_label: str,
    onnx_conf: float,
    f0_label: str = "unknown",
    f0_conf: float = 0.0,
    f0_hz: float | None = None,
    visual_label: str = "unknown",
    visual_conf: float = 0.0,
    *,
    onnx_is_collapsed_male: bool = False,
) -> tuple[str, float]:
    """Fuse ONNX voice gender, voiced F0 pitch, and optional ASD visual gender safely."""
    norm_onnx = onnx_label if onnx_label in ("male", "female") else "unknown"
    norm_f0 = f0_label if f0_label in ("male", "female") else "unknown"
    norm_vis = visual_label if visual_label in ("male", "female") else "unknown"

    if norm_onnx == "unknown":
        if norm_f0 != "unknown" and norm_vis == norm_f0 and f0_conf >= 0.55 and visual_conf >= 0.55:
            return (norm_f0, round(min(0.95, max(f0_conf, visual_conf) + 0.08), 4))
        if norm_f0 != "unknown" and f0_conf >= 0.65:
            return (norm_f0, round(f0_conf, 4))
        if norm_vis != "unknown" and visual_conf >= 0.65:
            return (norm_vis, round(visual_conf, 4))
        return ("unknown", 0.0)

    if norm_f0 == "unknown" and norm_vis == "unknown":
        return (norm_onnx, round(float(onnx_conf), 4))

    if norm_onnx in (norm_f0, norm_vis):
        return (norm_onnx, round(min(0.99, max(float(onnx_conf), 0.85)), 4))

    # Conflict between ONNX and F0/visual: require strong multi-modal or collapse evidence.
    if norm_f0 != "unknown" and norm_vis == norm_f0 and f0_conf >= 0.65 and visual_conf >= 0.65:
        return (norm_f0, round(min(0.95, max(f0_conf, visual_conf)), 4))

    if norm_vis == "female" and visual_conf >= 0.80 and norm_f0 != "male":
        if onnx_is_collapsed_male or (norm_f0 == "female" and f0_conf >= 0.55):
            return ("female", round(min(0.95, max(float(visual_conf), float(f0_conf))), 4))
        if visual_conf >= 0.85 and norm_f0 == "unknown":
            return ("female", round(float(visual_conf) * 0.90, 4))

    if (
        onnx_is_collapsed_male
        and norm_onnx == "male"
        and norm_f0 == "female"
        and f0_hz is not None
        and f0_hz >= 180.0
        and f0_conf >= 0.72
    ):
        return ("female", round(float(f0_conf), 4))

    if float(onnx_conf) < 0.75:
        if norm_f0 != "unknown" and f0_conf >= 0.75:
            return (norm_f0, round(float(f0_conf), 4))
        if norm_vis != "unknown" and visual_conf >= 0.75:
            return (norm_vis, round(float(visual_conf), 4))

    return (norm_onnx, round(min(float(onnx_conf), 0.78), 4))


def apply_gender_classification_and_split(
    segments: Sequence[TranscriptSegment],
    audio_path: Path,
    gender_provider: BaseGenderClassifierProvider,
    tmp_dir: Path,
    *,
    confidence_threshold: float = GENDER_SPLIT_CONFIDENCE_THRESHOLD,
    fallback_audio_path: Path | None = None,
    enable_f0_fusion: bool = True,
    visual_gender_by_seg_id: Mapping[int, tuple[str, float]] | None = None,
    diarizen_cluster_by_seg_id: Mapping[int, str] | None = None,
    voiceprint_provider: BaseVoiceprintProvider | None = None,
    precomputed_voiceprints: Mapping[str, npt.NDArray[np.float32]] | None = None,
    on_screen_count_by_speaker: Mapping[str, int] | None = None,
) -> tuple[list[TranscriptSegment], dict[str, str], dict[str, int]]:
    """Classify segment gender via ONNX + voiced F0 + ASD visual fusion and split `_M`/`_F`."""
    primary_dur = _measure_wav_duration_sec(audio_path)
    fallback_dur = (
        _measure_wav_duration_sec(fallback_audio_path)
        if fallback_audio_path is not None
        and fallback_audio_path != audio_path
        and fallback_audio_path.exists()
        else 0.0
    )

    raw_preds: dict[int, tuple[str, float, str, float, float | None, float]] = {}
    slice_paths_by_idx: dict[int, Path] = {}
    for seg_pos, seg in enumerate(segments):
        if seg.status == SegmentStatus.DROPPED_HALLUCINATION or not seg.text.strip():
            continue

        p_start = max(0.0, min(seg.start, primary_dur))
        p_end = max(p_start, min(seg.end, primary_dur))
        p_span = p_end - p_start

        slice_src = audio_path
        slice_start, slice_end = p_start, p_end
        if (
            not (p_span >= 0.3 or (p_span > 1e-3 and fallback_dur <= 0.0))
            and fallback_audio_path is not None
            and fallback_dur > 0.0
        ):
            f_start = max(0.0, min(seg.start, fallback_dur))
            f_end = max(f_start, min(seg.end, fallback_dur))
            if (f_end - f_start) > p_span:
                slice_src = fallback_audio_path
                slice_start, slice_end = f_start, f_end

        if (slice_end - slice_start) <= 1e-3:
            continue

        slices = slice_wav_segment(
            slice_src,
            slice_start,
            slice_end,
            tmp_dir,
            max_chunk_sec=10.0,
            prefix=f"gender_{seg.id:05d}",
        )
        if not slices:
            continue
        slice_paths_by_idx[seg_pos] = slices[0]
        onnx_label, onnx_conf = gender_provider.classify_gender(slices[0])
        if enable_f0_fusion:
            f0_label, f0_conf, f0_hz = estimate_vocal_f0_gender(slices[0])
        else:
            f0_label, f0_conf, f0_hz = ("unknown", 0.0, None)
        raw_preds[seg_pos] = (
            onnx_label,
            onnx_conf,
            f0_label,
            f0_conf,
            f0_hz,
            slice_end - slice_start,
        )

    if visual_gender_by_seg_id is not None and on_screen_count_by_speaker is not None:
        filtered_visual_gender: dict[int, tuple[str, float]] = dict(visual_gender_by_seg_id)
        for seg_pos, seg in enumerate(segments):
            if seg.id not in filtered_visual_gender:
                continue
            if on_screen_count_by_speaker.get(seg.speaker) != 1:
                continue
            pred = raw_preds.get(seg_pos)
            if pred is None:
                continue
            onnx_label, onnx_conf = pred[0], pred[1]
            vis_label = filtered_visual_gender[seg.id][0]
            if (
                onnx_label in ("male", "female")
                and onnx_conf >= 0.90
                and vis_label in ("male", "female")
                and vis_label != onnx_label
            ):
                filtered_visual_gender.pop(seg.id, None)
        visual_gender_by_seg_id = filtered_visual_gender

    long_preds = [
        v
        for v in raw_preds.values()
        if v[5] >= GENDER_MIN_SPLIT_SEGMENT_SEC and v[0] != "unknown"
    ]
    seg_pos_by_id = {seg.id: idx for idx, seg in enumerate(segments)}
    vis_female_support_count = sum(
        1
        for seg_id, vg in (visual_gender_by_seg_id or {}).items()
        if vg[0] == "female"
        and vg[1] >= 0.75
        and (
            seg_pos_by_id.get(seg_id) not in raw_preds
            or raw_preds[seg_pos_by_id[seg_id]][2] != "male"
        )
    )
    has_strong_female_counter = any(
        (v[2] == "female" and v[4] is not None and v[4] >= 180.0 and v[3] >= 0.70)
        for v in raw_preds.values()
    ) or vis_female_support_count >= 2 or any(
        vg[0] == "female"
        and vg[1] >= 0.85
        and seg_pos_by_id.get(seg_id) in raw_preds
        and raw_preds[seg_pos_by_id[seg_id]][5] >= 1.2
        and raw_preds[seg_pos_by_id[seg_id]][2] != "male"
        for seg_id, vg in (visual_gender_by_seg_id or {}).items()
    )
    male_preds = [v for v in long_preds if v[0] == "male"]
    male_ratio = (len(male_preds) / float(len(long_preds))) if long_preds else 0.0
    mean_male_conf = (
        (sum(v[1] for v in male_preds) / float(len(male_preds))) if male_preds else 0.0
    )
    onnx_is_collapsed_male = (
        len(long_preds) >= 4
        and male_ratio >= 0.90
        and mean_male_conf >= 0.90
        and has_strong_female_counter
    )

    annotated: list[TranscriptSegment] = []
    for seg_pos, seg in enumerate(segments):
        pred = raw_preds.get(seg_pos)
        if pred is None:
            annotated.append(seg.model_copy())
            continue
        onnx_label, onnx_conf, f0_label, f0_conf, f0_hz, _span = pred
        vis_label, vis_conf = (
            visual_gender_by_seg_id.get(seg.id, ("unknown", 0.0))
            if visual_gender_by_seg_id is not None
            else ("unknown", 0.0)
        )
        if (
            onnx_label == "male"
            and onnx_conf >= 0.90
            and f0_label == "unknown"
            and _span < 1.2
            and not (vis_conf >= 0.85 and vis_female_support_count >= 2)
        ):
            vis_label, vis_conf = ("unknown", 0.0)
        fused_label, fused_conf = fuse_gender_signals(
            onnx_label,
            onnx_conf,
            f0_label,
            f0_conf,
            f0_hz,
            vis_label,
            vis_conf,
            onnx_is_collapsed_male=onnx_is_collapsed_male,
        )
        annotated.append(
            seg.model_copy(
                update={
                    "detected_gender": fused_label,
                    "gender_confidence": fused_conf,
                }
            )
        )

    diarizen_dom_gender: dict[str, str] = {}
    if diarizen_cluster_by_seg_id:
        cl_votes: dict[str, dict[str, float]] = {}
        for seg in annotated:
            if seg.status == SegmentStatus.DROPPED_HALLUCINATION or not seg.text.strip():
                continue
            cl_id = diarizen_cluster_by_seg_id.get(seg.id)
            if not cl_id or seg.detected_gender not in ("male", "female"):
                continue
            dur = max(0.1, seg.end - seg.start)
            conf = seg.gender_confidence or 0.0
            if dur >= GENDER_MIN_SPLIT_SEGMENT_SEC and conf >= 0.80:
                bucket = cl_votes.setdefault(cl_id, {"male": 0.0, "female": 0.0})
                bucket[seg.detected_gender] += dur * conf
        for cl_id, counts in cl_votes.items():
            if counts["male"] > counts["female"] and counts["male"] > 0.0:
                diarizen_dom_gender[cl_id] = "male"
            elif counts["female"] > counts["male"] and counts["female"] > 0.0:
                diarizen_dom_gender[cl_id] = "female"

    if diarizen_dom_gender and diarizen_cluster_by_seg_id:
        for seg_pos, seg in enumerate(annotated):
            if seg.status == SegmentStatus.DROPPED_HALLUCINATION or not seg.text.strip():
                continue
            pred = raw_preds.get(seg_pos)
            f0_lbl = pred[2] if pred is not None else "unknown"
            dur = max(0.0, seg.end - seg.start)
            conf = seg.gender_confidence or 0.0
            cl_id = diarizen_cluster_by_seg_id.get(seg.id)
            cl_dom = diarizen_dom_gender.get(cl_id) if cl_id else None
            if cl_dom in ("male", "female") and (
                seg.detected_gender == "unknown"
                or (dur < 1.0 and f0_lbl == "unknown" and conf < 0.65)
            ):
                annotated[seg_pos] = seg.model_copy(
                    update={"detected_gender": cl_dom, "gender_confidence": max(conf, 0.70)}
                )

    # Identify mixed-gender speakers: both confident male (>=0.80) AND confident female (>=0.80)
    # on sufficiently long (>=0.80s) speech segments.
    by_speaker: dict[str, list[int]] = {}
    for idx, seg in enumerate(annotated):
        if seg.status == SegmentStatus.DROPPED_HALLUCINATION or not seg.text.strip():
            continue
        by_speaker.setdefault(seg.speaker, []).append(idx)

    split_speakers: set[str] = set()
    dominant_gender_by_speaker: dict[str, str] = {}
    for spk, indices in by_speaker.items():
        has_conf_m = False
        has_conf_f = False
        has_confirmed_female_vis = False
        female_conf_indices: list[int] = []
        male_conf_indices: list[int] = []
        dur_m = 0.0
        dur_f = 0.0
        for idx in indices:
            seg = annotated[idx]
            conf = seg.gender_confidence or 0.0
            dur = max(0.1, seg.end - seg.start)
            dur_weight = 1.0 if dur >= GENDER_MIN_SPLIT_SEGMENT_SEC else GENDER_SHORT_SEGMENT_WEIGHT
            vis_lbl, vis_c = (
                visual_gender_by_seg_id.get(seg.id, ("unknown", 0.0))
                if visual_gender_by_seg_id is not None
                else ("unknown", 0.0)
            )
            pred_item = raw_preds.get(idx)
            f0_lbl = pred_item[2] if pred_item is not None else "unknown"
            if vis_lbl == "female" and vis_c >= 0.80 and f0_lbl != "male":
                has_confirmed_female_vis = True
            if seg.detected_gender == "male":
                dur_m += dur * max(conf, 0.1) * dur_weight
                if conf >= confidence_threshold and dur >= GENDER_MIN_SPLIT_SEGMENT_SEC:
                    has_conf_m = True
                    male_conf_indices.append(idx)
            elif seg.detected_gender == "female":
                dur_f += dur * max(conf, 0.1) * dur_weight
                if conf >= confidence_threshold and dur >= GENDER_MIN_SPLIT_SEGMENT_SEC:
                    has_conf_f = True
                    female_conf_indices.append(idx)

        if has_conf_m and has_conf_f and len(female_conf_indices) == 1:
            f_idx = female_conf_indices[0]
            f_seg = annotated[f_idx]
            f_dur = max(0.0, f_seg.end - f_seg.start)
            f_pred = raw_preds.get(f_idx)
            f_onnx_lbl = f_pred[0] if f_pred is not None else "unknown"
            f_onnx_conf = f_pred[1] if f_pred is not None else 0.0
            f_f0_lbl = f_pred[2] if f_pred is not None else "unknown"
            f_f0_conf = f_pred[3] if f_pred is not None else 0.0
            f_vis_lbl, f_vis_conf = (
                visual_gender_by_seg_id.get(f_seg.id, ("unknown", 0.0))
                if visual_gender_by_seg_id is not None
                else ("unknown", 0.0)
            )
            strong_audio_female = (
                f_onnx_lbl == "female"
                and f_onnx_conf >= 0.85
                and f_f0_lbl == "female"
                and f_f0_conf >= 0.65
            )
            strong_vis_female = (
                f_vis_lbl == "female" and f_vis_conf >= 0.85 and f_f0_lbl != "male"
            )
            is_noisy_or_short = (
                f_seg.status == SegmentStatus.SUSPECT or f_dur < 1.2
            )
            if is_noisy_or_short and not (strong_audio_female or strong_vis_female):
                has_conf_f = False
                annotated[f_idx] = f_seg.model_copy(
                    update={"detected_gender": "male", "gender_confidence": 0.70}
                )
            elif not (strong_audio_female or strong_vis_female) and dur_m > dur_f * 1.5:
                has_conf_f = False

        if has_conf_m and has_conf_f and voiceprint_provider is not None:
            any_unconfirmed_female = any(
                (
                    annotated[fi].status == SegmentStatus.SUSPECT
                    or (annotated[fi].end - annotated[fi].start) < 1.2
                    or raw_preds.get(fi) is None
                    or raw_preds[fi][0] != "female"
                    or raw_preds[fi][1] < 0.85
                    or raw_preds[fi][2] == "male"
                )
                and not (
                    visual_gender_by_seg_id is not None
                    and visual_gender_by_seg_id.get(
                        annotated[fi].id, ("unknown", 0.0)
                    )[0]
                    == "female"
                    and visual_gender_by_seg_id.get(
                        annotated[fi].id, ("unknown", 0.0)
                    )[1]
                    >= 0.85
                    and (raw_preds.get(fi) is None or raw_preds[fi][2] != "male")
                )
                for fi in female_conf_indices
            )
            m_slices = [
                slice_paths_by_idx[i] for i in male_conf_indices if i in slice_paths_by_idx
            ]
            f_slices = [
                slice_paths_by_idx[i] for i in female_conf_indices if i in slice_paths_by_idx
            ]
            m_dur = sum(
                max(0.0, annotated[i].end - annotated[i].start) for i in male_conf_indices
            )
            f_dur = sum(
                max(0.0, annotated[i].end - annotated[i].start) for i in female_conf_indices
            )
            if any_unconfirmed_female and m_slices and f_slices and m_dur >= 0.45 and f_dur >= 0.45:
                safe_spk = re.sub(r"[^A-Za-z0-9_.-]+", "_", spk) or "spk"
                m_wav = (
                    m_slices[0]
                    if len(m_slices) == 1
                    else _build_pooled_speaker_wav(m_slices, tmp_dir / f"split_m_{safe_spk}.wav")
                )
                f_wav = (
                    f_slices[0]
                    if len(f_slices) == 1
                    else _build_pooled_speaker_wav(f_slices, tmp_dir / f"split_f_{safe_spk}.wav")
                )
                if m_wav is not None and f_wav is not None:
                    with contextlib.suppress(Exception):
                        vp_m = l2_normalize(voiceprint_provider.extract_voiceprint(m_wav))
                        vp_f = l2_normalize(voiceprint_provider.extract_voiceprint(f_wav))
                        if float(np.dot(vp_m, vp_f)) >= 0.38:
                            has_conf_f = False
                            dom_g = "male" if dur_m >= dur_f else "female"
                            for fi in female_conf_indices:
                                annotated[fi] = annotated[fi].model_copy(
                                    update={"detected_gender": dom_g}
                                )

        if has_conf_m and has_conf_f:
            split_speakers.add(spk)
            dominant_gender_by_speaker[spk] = "male" if dur_m >= dur_f else "female"
        elif has_confirmed_female_vis and not has_conf_m and dur_f > 0.0:
            dominant_gender_by_speaker[spk] = "female"
        elif dur_m > dur_f and dur_m > 0.0:
            dominant_gender_by_speaker[spk] = "male"
        elif dur_f > dur_m and dur_f > 0.0:
            dominant_gender_by_speaker[spk] = "female"
        else:
            dominant_gender_by_speaker[spk] = "unknown"

        if dominant_gender_by_speaker[spk] == "unknown":
            spk_slices = [slice_paths_by_idx[i] for i in indices if i in slice_paths_by_idx]
            total_spk_dur = sum(
                max(0.0, annotated[i].end - annotated[i].start)
                for i in indices
                if i in slice_paths_by_idx
            )
            if len(spk_slices) >= 2 and total_spk_dur >= GENDER_POOLED_MIN_TOTAL_SEC:
                safe_spk = re.sub(r"[^A-Za-z0-9_.-]+", "_", spk) or "spk"
                pooled_wav = _build_pooled_speaker_wav(
                    spk_slices,
                    tmp_dir / f"gender_pooled_{safe_spk}.wav",
                )
                if pooled_wav is not None:
                    p_onnx_label, p_onnx_conf = gender_provider.classify_gender(pooled_wav)
                    if enable_f0_fusion:
                        p_f0_label, p_f0_conf, p_f0_hz = estimate_vocal_f0_gender(pooled_wav)
                    else:
                        p_f0_label, p_f0_conf, p_f0_hz = ("unknown", 0.0, None)
                    p_label, p_conf = fuse_gender_signals(
                        p_onnx_label,
                        p_onnx_conf,
                        p_f0_label,
                        p_f0_conf,
                        p_f0_hz,
                        onnx_is_collapsed_male=onnx_is_collapsed_male,
                    )
                    if p_label in ("male", "female") and p_conf > 0.0:
                        dominant_gender_by_speaker[spk] = p_label

    if split_speakers:
        for spk in split_speakers:
            dom = dominant_gender_by_speaker[spk]
            for idx in by_speaker[spk]:
                seg = annotated[idx]
                if seg.detected_gender == "male":
                    suffix = "_M"
                elif seg.detected_gender == "female":
                    suffix = "_F"
                else:
                    suffix = "_M" if dom == "male" else "_F"
                annotated[idx] = seg.model_copy(update={"speaker": f"{spk}{suffix}"})

    # Compute final speaker_genders and strictly numeric gender_distribution
    final_by_speaker: dict[str, list[TranscriptSegment]] = {}
    for seg in annotated:
        if seg.status == SegmentStatus.DROPPED_HALLUCINATION or not seg.text.strip():
            continue
        final_by_speaker.setdefault(seg.speaker, []).append(seg)

    speaker_genders: dict[str, str] = {}
    gender_distribution: dict[str, int] = {}
    for spk, spk_segs in sorted(final_by_speaker.items()):
        if spk.endswith("_M"):
            resolved = "male"
        elif spk.endswith("_F"):
            resolved = "female"
        else:
            dur_m = sum(
                max(0.1, s.end - s.start)
                * (s.gender_confidence or 0.5)
                * (
                    1.0
                    if (s.end - s.start) >= GENDER_MIN_SPLIT_SEGMENT_SEC
                    else GENDER_SHORT_SEGMENT_WEIGHT
                )
                for s in spk_segs
                if s.detected_gender == "male"
            )
            dur_f = sum(
                max(0.1, s.end - s.start)
                * (s.gender_confidence or 0.5)
                * (
                    1.0
                    if (s.end - s.start) >= GENDER_MIN_SPLIT_SEGMENT_SEC
                    else GENDER_SHORT_SEGMENT_WEIGHT
                )
                for s in spk_segs
                if s.detected_gender == "female"
            )
            if dur_m > dur_f and dur_m > 0.0:
                resolved = "male"
            elif dur_f > dur_m and dur_f > 0.0:
                resolved = "female"
            else:
                resolved = dominant_gender_by_speaker.get(spk, "unknown")
        speaker_genders[spk] = resolved
        gender_distribution[resolved] = gender_distribution.get(resolved, 0) + 1

    return annotated, speaker_genders, gender_distribution


def enforce_phrase_continuity_speakers(
    segments: Sequence[TranscriptSegment],
    speaker_genders: Mapping[str, str],
    *,
    max_gap_sec: float = 0.50,
    min_voice_cos: float = 0.25,
    audio_path: Path | None = None,
    voiceprint_provider: BaseVoiceprintProvider | None = None,
    speaker_voiceprints: Mapping[str, npt.NDArray[np.float32]] | None = None,
    tmp_dir: Path | None = None,
) -> tuple[list[TranscriptSegment], dict[str, str], dict[str, int]]:
    """Keep continuous phrases (`gap <= 0.5s`, no terminal `.?!`) on one speaker/gender."""
    active_indices = [
        idx
        for idx, seg in enumerate(segments)
        if seg.status != SegmentStatus.DROPPED_HALLUCINATION and seg.text.strip()
    ]
    if len(active_indices) <= 1:
        dist: dict[str, int] = {}
        genders_out: dict[str, str] = {}
        for idx in active_indices:
            spk = segments[idx].speaker
            if spk not in genders_out:
                g = speaker_genders.get(spk, segments[idx].detected_gender or "unknown")
                genders_out[spk] = g
                dist[g] = dist.get(g, 0) + 1
        return [s.model_copy() for s in segments], genders_out, dist

    working = [s.model_copy() for s in segments]
    spk_dur: dict[str, float] = {}
    for idx in active_indices:
        s = working[idx]
        spk_dur[s.speaker] = spk_dur.get(s.speaker, 0.0) + max(0.0, s.end - s.start)

    norm_spk_vps: dict[str, npt.NDArray[np.float32]] = {}
    if speaker_voiceprints:
        for k, v in speaker_voiceprints.items():
            norm_spk_vps[k] = l2_normalize(v)

    seg_vp_cache: dict[int, npt.NDArray[np.float32] | None] = {}

    def _get_seg_vp(
        seg: TranscriptSegment, work_tmp: Path | None
    ) -> npt.NDArray[np.float32] | None:
        if seg.id in seg_vp_cache:
            return seg_vp_cache[seg.id]
        if (
            voiceprint_provider is not None
            and audio_path is not None
            and audio_path.exists()
            and work_tmp is not None
            and (seg.end - seg.start) >= 0.50
        ):
            parts = slice_wav_segment(
                audio_path,
                seg.start,
                seg.end,
                work_tmp,
                max_chunk_sec=10.0,
                prefix=f"cont_{seg.id:05d}",
            )
            if parts:
                with contextlib.suppress(Exception):
                    vp = l2_normalize(voiceprint_provider.extract_voiceprint(parts[0]))
                    seg_vp_cache[seg.id] = vp
                    return vp
        if seg.speaker in norm_spk_vps:
            seg_vp_cache[seg.id] = norm_spk_vps[seg.speaker]
            return norm_spk_vps[seg.speaker]
        seg_vp_cache[seg.id] = None
        return None

    ordered_active = sorted(
        active_indices, key=lambda i: (working[i].start, working[i].end, working[i].id)
    )
    with tempfile.TemporaryDirectory(
        prefix="cine_cont_",
        dir=str(tmp_dir) if tmp_dir is not None else None,
    ) as tmp_str:
        work_tmp = Path(tmp_str)
        for pos in range(1, len(ordered_active)):
            prev_idx = ordered_active[pos - 1]
            curr_idx = ordered_active[pos]
            prev = working[prev_idx]
            curr = working[curr_idx]
            gap = curr.start - prev.end
            if gap > max_gap_sec or gap < -0.25:
                continue
            if _ends_with_terminal_punctuation(prev.text):
                continue
            if prev.speaker == curr.speaker:
                continue

            vp_prev = _get_seg_vp(prev, work_tmp)
            vp_curr = _get_seg_vp(curr, work_tmp)
            if (
                vp_prev is not None
                and vp_curr is not None
                and (prev.end - prev.start) >= 0.50
                and (curr.end - curr.start) >= 0.50
                and float(np.dot(vp_prev, vp_curr)) < min_voice_cos
            ):
                continue

            prev_score = (
                0 if prev.status == SegmentStatus.SUSPECT else 1,
                spk_dur.get(prev.speaker, 0.0),
                prev.end - prev.start,
            )
            curr_score = (
                0 if curr.status == SegmentStatus.SUSPECT else 1,
                spk_dur.get(curr.speaker, 0.0),
                curr.end - curr.start,
            )
            if curr_score > prev_score:
                anchor_spk = curr.speaker
                anchor_g = speaker_genders.get(anchor_spk, curr.detected_gender or "unknown")
                working[prev_idx] = prev.model_copy(
                    update={
                        "speaker": anchor_spk,
                        "detected_gender": (
                            anchor_g if anchor_g in ("male", "female") else prev.detected_gender
                        ),
                    }
                )
            else:
                anchor_spk = prev.speaker
                anchor_g = speaker_genders.get(anchor_spk, prev.detected_gender or "unknown")
                working[curr_idx] = curr.model_copy(
                    update={
                        "speaker": anchor_spk,
                        "detected_gender": (
                            anchor_g if anchor_g in ("male", "female") else curr.detected_gender
                        ),
                    }
                )

    final_genders: dict[str, str] = {}
    final_dist: dict[str, int] = {}
    seen_spks: set[str] = set()
    for idx in active_indices:
        s = working[idx]
        if s.speaker in seen_spks:
            continue
        seen_spks.add(s.speaker)
        g = speaker_genders.get(s.speaker) or s.detected_gender or "unknown"
        if s.speaker.endswith("_M"):
            g = "male"
        elif s.speaker.endswith("_F"):
            g = "female"
        final_genders[s.speaker] = g
        final_dist[g] = final_dist.get(g, 0) + 1

    return working, final_genders, final_dist


def consolidate_short_same_gender_speakers(
    segments: Sequence[TranscriptSegment],
    speaker_genders: Mapping[str, str],
    *,
    audio_path: Path | None = None,
    voiceprint_provider: BaseVoiceprintProvider | None = None,
    precomputed_voiceprints: Mapping[str, npt.NDArray[np.float32]] | None = None,
    precomputed_face_embeddings: Mapping[str, npt.NDArray[np.float32]] | None = None,
    diarizen_cluster_by_seg_id: Mapping[int, str] | None = None,
    tmp_dir: Path | None = None,
    on_screen_count_by_speaker: Mapping[str, int] | None = None,
) -> tuple[
    list[TranscriptSegment],
    dict[str, str],
    dict[str, int],
    dict[str, npt.NDArray[np.float32]],
    dict[str, npt.NDArray[np.float32]],
]:
    """Merge short/fragmented same-gender speakers by WeSpeaker, face, and DiariZen cluster."""
    by_speaker: dict[str, list[TranscriptSegment]] = {}
    for seg in segments:
        if seg.status == SegmentStatus.DROPPED_HALLUCINATION or not seg.text.strip():
            continue
        by_speaker.setdefault(seg.speaker, []).append(seg)

    resolved_genders: dict[str, str] = dict(speaker_genders)
    voice_embs: dict[str, npt.NDArray[np.float32]] = {}
    face_embs: dict[str, npt.NDArray[np.float32]] = {}
    if precomputed_voiceprints:
        for k, v in precomputed_voiceprints.items():
            voice_embs[k] = l2_normalize(v)
    if precomputed_face_embeddings:
        for k, v in precomputed_face_embeddings.items():
            face_embs[k] = l2_normalize(v)

    if len(by_speaker) <= 1:
        dist: dict[str, int] = {}
        for spk in by_speaker:
            g = resolved_genders.get(spk, "unknown")
            dist[g] = dist.get(g, 0) + 1
        return list(segments), resolved_genders, dist, voice_embs, face_embs

    with tempfile.TemporaryDirectory(
        prefix="cine_spk_consol_",
        dir=str(tmp_dir) if tmp_dir is not None else None,
    ) as work_tmp_str:
        work_tmp = Path(work_tmp_str)
        for spk, segs in sorted(by_speaker.items()):
            is_split = spk.endswith(("_M", "_F"))
            base_spk = spk[:-2] if is_split else spk
            if spk not in face_embs and not is_split and base_spk in face_embs:
                face_embs[spk] = face_embs[base_spk]

            need_fresh_vp = (
                voiceprint_provider is not None
                and audio_path is not None
                and audio_path.exists()
                and (spk not in voice_embs or is_split)
            )
            if need_fresh_vp and voiceprint_provider is not None and audio_path is not None:
                slices: list[Path] = []
                total_acc = 0.0
                for s_idx, s in enumerate(sorted(segs, key=lambda x: -(x.end - x.start))):
                    if total_acc >= 12.0:
                        break
                    if (s.end - s.start) < 0.25:
                        continue
                    part = slice_wav_segment(
                        audio_path,
                        s.start,
                        s.end,
                        work_tmp,
                        max_chunk_sec=min(12.0 - total_acc, 10.0),
                        prefix=f"cons_{spk}_{s_idx:03d}",
                    )
                    if part:
                        slices.extend(part)
                        total_acc += min(10.0, s.end - s.start)
                if slices:
                    safe_spk = re.sub(r"[^A-Za-z0-9_.-]+", "_", spk) or "spk"
                    pooled = (
                        slices[0]
                        if len(slices) == 1
                        else _build_pooled_speaker_wav(slices, work_tmp / f"pool_{safe_spk}.wav")
                    )
                    if pooled is not None:
                        with contextlib.suppress(Exception):
                            voice_embs[spk] = l2_normalize(
                                voiceprint_provider.extract_voiceprint(pooled)
                            )
            elif spk not in voice_embs and base_spk in voice_embs:
                voice_embs[spk] = voice_embs[base_spk]

    dom_cluster: dict[str, str | None] = {}
    for spk, segs in by_speaker.items():
        if not diarizen_cluster_by_seg_id:
            dom_cluster[spk] = None
            continue
        counts: dict[str, float] = {}
        for s in segs:
            cl = diarizen_cluster_by_seg_id.get(s.id)
            if cl:
                counts[cl] = counts.get(cl, 0.0) + max(0.1, s.end - s.start)
        dom_cluster[spk] = max(counts, key=lambda k: counts[k]) if counts else None

    spk_dur: dict[str, float] = {
        spk: sum(max(0.0, s.end - s.start) for s in segs)
        for spk, segs in by_speaker.items()
    }
    spk_cnt: dict[str, int] = {spk: len(segs) for spk, segs in by_speaker.items()}
    on_screen_counts: dict[str, int] | None = (
        dict(on_screen_count_by_speaker) if on_screen_count_by_speaker is not None else None
    )
    remap: dict[str, str] = {spk: spk for spk in by_speaker}

    while len(by_speaker) > 1:
        active_spks = sorted(by_speaker.keys())
        best_pair: tuple[str, str] | None = None
        best_score = -1.0

        for idx, spk_a in enumerate(active_spks):
            g_a = resolved_genders.get(spk_a, "unknown")
            short_a = spk_dur[spk_a] <= 8.0 or spk_cnt[spk_a] <= 4 or spk_a.endswith(("_M", "_F"))
            for spk_b in active_spks[idx + 1 :]:
                g_b = resolved_genders.get(spk_b, "unknown")
                if g_a in ("male", "female") and g_b in ("male", "female") and g_a != g_b:
                    continue
                short_b = (
                    spk_dur[spk_b] <= 8.0 or spk_cnt[spk_b] <= 4 or spk_b.endswith(("_M", "_F"))
                )

                va = voice_embs.get(spk_a)
                vb = voice_embs.get(spk_b)
                if va is None or vb is None:
                    continue
                voice_sim = float(np.dot(va, vb))

                fa = face_embs.get(spk_a)
                fb = face_embs.get(spk_b)
                face_sim = float(np.dot(fa, fb)) if (fa is not None and fb is not None) else -1.0
                same_cl = (
                    dom_cluster.get(spk_a) is not None
                    and dom_cluster.get(spk_a) == dom_cluster.get(spk_b)
                )

                both_residual_no_face = (
                    fa is None
                    and fb is None
                    and spk_a.startswith("SPEAKER_")
                    and spk_b.startswith("SPEAKER_")
                )
                shorter_spk = (
                    spk_b
                    if (spk_dur[spk_b], spk_cnt[spk_b]) < (spk_dur[spk_a], spk_cnt[spk_a])
                    else spk_a
                )
                shorter_single_on_screen = (
                    on_screen_counts is not None and on_screen_counts.get(shorter_spk, 0) <= 1
                )
                is_micro_a = (
                    spk_a.startswith("CHAR_") and spk_cnt[spk_a] < 2 and spk_dur[spk_a] < 3.0
                )
                is_micro_b = (
                    spk_b.startswith("CHAR_") and spk_cnt[spk_b] < 2 and spk_dur[spk_b] < 3.0
                )
                is_est_a = spk_cnt[spk_a] >= 2 or spk_dur[spk_a] >= 3.0
                is_est_b = spk_cnt[spk_b] >= 2 or spk_dur[spk_b] >= 3.0
                micro_to_established = (is_micro_a and is_est_b) or (is_micro_b and is_est_a)

                if both_residual_no_face:
                    can_merge = voice_sim >= 0.52
                elif fa is not None and fb is not None and face_sim < 0.20:
                    if same_cl and shorter_single_on_screen and voice_sim >= 0.34:
                        can_merge = True
                    elif micro_to_established:
                        can_merge = voice_sim >= (0.34 if same_cl else 0.40)
                    else:
                        can_merge = voice_sim >= 0.58
                elif short_a or short_b:
                    can_merge = (
                        voice_sim >= 0.42
                        or (
                            micro_to_established
                            and (fa is None or fb is None)
                            and voice_sim >= 0.38
                        )
                        or (same_cl and voice_sim >= 0.34)
                        or (face_sim >= 0.34 and voice_sim >= 0.24)
                    )
                else:
                    can_merge = voice_sim >= 0.48 or (face_sim >= 0.36 and voice_sim >= 0.30)
                if not can_merge:
                    continue
                score = voice_sim + 0.20 * max(0.0, face_sim) + (0.04 if same_cl else 0.0)
                if score > best_score:
                    best_score = score
                    best_pair = (spk_a, spk_b)

        if best_pair is None:
            break

        spk_a, spk_b = best_pair
        if (spk_dur[spk_b], spk_cnt[spk_b]) > (spk_dur[spk_a], spk_cnt[spk_a]):
            keep, drop = spk_b, spk_a
        else:
            keep, drop = spk_a, spk_b

        keep_dur = max(0.5, spk_dur[keep])
        drop_dur = max(0.5, spk_dur[drop])
        if keep in voice_embs and drop in voice_embs:
            voice_embs[keep] = l2_normalize(
                voice_embs[keep] * keep_dur + voice_embs[drop] * drop_dur
            )
        if keep in face_embs and drop in face_embs:
            if float(np.dot(face_embs[keep], face_embs[drop])) >= 0.20:
                face_embs[keep] = l2_normalize(
                    face_embs[keep] * keep_dur + face_embs[drop] * drop_dur
                )
        elif drop in face_embs and keep not in face_embs:
            face_embs[keep] = face_embs[drop]

        voice_embs.pop(drop, None)
        face_embs.pop(drop, None)
        by_speaker[keep].extend(by_speaker.pop(drop))
        spk_dur[keep] += spk_dur.pop(drop)
        spk_cnt[keep] += spk_cnt.pop(drop)
        if on_screen_counts is not None:
            on_screen_counts[keep] = on_screen_counts.get(keep, 0) + on_screen_counts.pop(drop, 0)
        if (
            resolved_genders.get(keep, "unknown") == "unknown"
            and resolved_genders.get(drop, "unknown") in ("male", "female")
        ):
            resolved_genders[keep] = resolved_genders[drop]
        resolved_genders.pop(drop, None)
        for src_spk, dst_spk in list(remap.items()):
            if dst_spk == drop:
                remap[src_spk] = keep

    updated_segments: list[TranscriptSegment] = []
    for seg in segments:
        if seg.status == SegmentStatus.DROPPED_HALLUCINATION or not seg.text.strip():
            updated_segments.append(seg.model_copy())
            continue
        target = remap.get(seg.speaker, seg.speaker)
        if target != seg.speaker:
            updated_segments.append(seg.model_copy(update={"speaker": target}))
        else:
            updated_segments.append(seg.model_copy())

    final_genders: dict[str, str] = {}
    final_dist: dict[str, int] = {}
    for spk in sorted(by_speaker.keys()):
        g = resolved_genders.get(spk, "unknown")
        final_genders[spk] = g
        final_dist[g] = final_dist.get(g, 0) + 1

    return updated_segments, final_genders, final_dist, voice_embs, face_embs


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
    diarize_wav = _prepare_diarization_wav(job_dir, stage_dir, stems, asr_wav)
    source_lang = (job_cfg.source_language or "en").strip().lower()

    # Step 1: Primary ASR + quality evaluation
    primary_supports_vad = False
    if state.is_done(stage, "primary_asr") and primary_ckpt.exists():
        segments = _SEGMENT_LIST_ADAPTER.validate_json(primary_ckpt.read_text(encoding="utf-8"))
        try:
            primary_probe = registry.get_asr_primary()
            sig_p = inspect.signature(primary_probe.transcribe)
            primary_supports_vad = "vad_filter" in sig_p.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_p.parameters.values()
            )
        except Exception:
            primary_supports_vad = False
    else:
        primary = registry.get_asr_primary()
        hotwords_list = load_voice_bank_hotwords(
            Path(job_cfg.voice_bank_dir),
            language=source_lang,
            selected_ids=job_cfg.selected_voice_bank_ids or None,
        )
        hotwords_str = ", ".join(hotwords_list) if hotwords_list else None
        try:
            transcribe_kwargs: dict[str, Any] = {"language": source_lang}
            supports_hotwords = False
            try:
                sig = inspect.signature(primary.transcribe)
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                supports_hotwords = "hotwords" in sig.parameters or accepts_var_kw
                primary_supports_vad = "vad_filter" in sig.parameters or accepts_var_kw
                supports_cond_prev = (
                    "condition_on_previous_text" in sig.parameters or accepts_var_kw
                )
                supports_hall_thresh = (
                    "hallucination_silence_threshold" in sig.parameters or accepts_var_kw
                )
            except (TypeError, ValueError):
                supports_hotwords = False
                primary_supports_vad = False
                supports_cond_prev = False
                supports_hall_thresh = False
            if hotwords_str is not None and supports_hotwords:
                transcribe_kwargs["hotwords"] = hotwords_str

            raw_segments = primary.transcribe(asr_wav, **transcribe_kwargs)
            segments = [
                seg.model_copy(
                    update={"status": evaluate_segment_quality(seg, language=source_lang)}
                )
                for seg in raw_segments
            ]

            total_asr_dur_init = _measure_wav_duration_sec(asr_wav)
            if _is_asr_collapsed(segments, asr_wav, total_asr_dur_init, language=source_lang):
                logger.log_warning("asr_collapse_retry", stage=stage)
                best_segments = segments
                best_score = _score_asr_pass(segments, total_asr_dur_init, language=source_lang)

                safe_kwargs: dict[str, Any] = {"language": source_lang}
                if supports_cond_prev:
                    safe_kwargs["condition_on_previous_text"] = False
                if supports_hall_thresh:
                    safe_kwargs["hallucination_silence_threshold"] = None

                retry_raw = primary.transcribe(asr_wav, **safe_kwargs)
                retry_segs = [
                    seg.model_copy(
                        update={"status": evaluate_segment_quality(seg, language=source_lang)}
                    )
                    for seg in retry_raw
                ]
                retry_score = _score_asr_pass(retry_segs, total_asr_dur_init, language=source_lang)
                if retry_score > best_score:
                    best_segments = retry_segs
                    best_score = retry_score

                if (
                    _is_asr_collapsed(
                        best_segments, asr_wav, total_asr_dur_init, language=source_lang
                    )
                    and diarize_wav != asr_wav
                    and diarize_wav.exists()
                ):
                    raw_fb = primary.transcribe(diarize_wav, **safe_kwargs)
                    fb_segs = [
                        seg.model_copy(
                            update={"status": evaluate_segment_quality(seg, language=source_lang)}
                        )
                        for seg in raw_fb
                    ]
                    fb_score = _score_asr_pass(fb_segs, total_asr_dur_init, language=source_lang)
                    if fb_score > best_score:
                        best_segments = fb_segs

                segments = best_segments

            segments = split_long_asr_segments(segments)

            if primary_supports_vad:
                if segments:
                    first_start = min(s.start for s in segments)
                    head_src = asr_wav
                    head_spans = find_active_head_spans(asr_wav, first_start)
                    if not head_spans and diarize_wav != asr_wav and diarize_wav.exists():
                        head_spans = find_active_head_spans(diarize_wav, first_start)
                        if head_spans:
                            head_src = diarize_wav
                    recovered_head: list[TranscriptSegment] = []
                    if head_spans:
                        lead_pad = 0.35
                        with tempfile.TemporaryDirectory(dir=str(stage_dir)) as head_tmp:
                            head_kwargs: dict[str, Any] = {
                                "language": source_lang,
                                "vad_filter": False,
                                "hallucination_silence_threshold": None,
                            }
                            if hotwords_str is not None and supports_hotwords:
                                head_kwargs["hotwords"] = hotwords_str
                            for span_idx, (h_start, h_end) in enumerate(head_spans):
                                head_wav = _write_padded_boundary_wav(
                                    head_src,
                                    h_start,
                                    h_end,
                                    Path(head_tmp) / f"head_asr_{span_idx}.wav",
                                    lead_silence_sec=lead_pad,
                                    tail_silence_sec=TAIL_RECOVERY_SILENCE_PAD_SEC,
                                    normalize_quiet=True,
                                )
                                head_raw = (
                                    primary.transcribe(head_wav, **head_kwargs)
                                    if head_wav is not None
                                    else []
                                )
                                if (
                                    not head_raw
                                    and head_src != diarize_wav
                                    and diarize_wav.exists()
                                ):
                                    head_fb_wav = _write_padded_boundary_wav(
                                        diarize_wav,
                                        h_start,
                                        h_end,
                                        Path(head_tmp) / f"head_asr_raw_{span_idx}.wav",
                                        lead_silence_sec=lead_pad,
                                        tail_silence_sec=TAIL_RECOVERY_SILENCE_PAD_SEC,
                                        normalize_quiet=True,
                                    )
                                    if head_fb_wav is not None:
                                        head_raw = primary.transcribe(head_fb_wav, **head_kwargs)
                                for h_seg in head_raw:
                                    h_text = h_seg.text.strip()
                                    if not h_text:
                                        continue
                                    if (
                                        h_seg.no_speech_prob is not None
                                        and h_seg.no_speech_prob >= 0.55
                                    ):
                                        continue
                                    if _has_consecutive_ngram_repeat(
                                        h_text, min_repeats=3, max_ngram=6
                                    ):
                                        continue
                                    if _is_foreign_script_hallucination(
                                        h_text, language=source_lang
                                    ):
                                        continue
                                    if any(p.search(h_text) for p in _PHANTOM_BLOCKLIST_RES):
                                        continue
                                    raw_abs_start = max(0.0, h_start + (h_seg.start - lead_pad))
                                    raw_abs_end = min(first_start, h_start + (h_seg.end - lead_pad))
                                    shifted_words = [
                                        WordTimestamp(
                                            start=max(
                                                0.0, h_start + (w.start - lead_pad)
                                            ),
                                            end=min(
                                                first_start,
                                                max(0.0, h_start + (w.end - lead_pad)),
                                            ),
                                            word=w.word,
                                            probability=w.probability,
                                        )
                                        for w in h_seg.words
                                        if w.word.strip()
                                    ]
                                    abs_start = (
                                        shifted_words[0].start if shifted_words else raw_abs_start
                                    )
                                    abs_end = (
                                        min(first_start, shifted_words[-1].end)
                                        if shifted_words
                                        else raw_abs_end
                                    )
                                    if (
                                        abs_start >= (first_start - 0.10)
                                        or abs_end <= (abs_start + 0.15)
                                    ):
                                        continue
                                    overlaps_existing = any(
                                        min(abs_end, prev.end) - max(abs_start, prev.start) > 0.15
                                        for prev in recovered_head
                                    )
                                    if overlaps_existing:
                                        continue
                                    recovered_head.append(
                                        h_seg.model_copy(
                                            update={
                                                "id": 0,
                                                "start": round(abs_start, 3),
                                                "end": round(abs_end, 3),
                                                "words": shifted_words,
                                                "status": SegmentStatus.SUSPECT,
                                            }
                                        )
                                    )
                    if recovered_head:
                        segments = [*recovered_head, *segments]

                last_end = max((s.end for s in segments), default=0.0)
                tail_src = asr_wav
                tail_span = find_active_tail_span(asr_wav, last_end)
                if tail_span is None and diarize_wav != asr_wav and diarize_wav.exists():
                    tail_span = find_active_tail_span(diarize_wav, last_end)
                    if tail_span is not None:
                        tail_src = diarize_wav
                if tail_span is not None:
                    span_start, span_end = tail_span
                    total_dur = _measure_wav_duration_sec(tail_src)
                    with tempfile.TemporaryDirectory(dir=str(stage_dir)) as tail_tmp:
                        tail_wav = _write_padded_tail_wav(
                            tail_src,
                            span_start,
                            span_end,
                            Path(tail_tmp) / "tail_asr.wav",
                        )
                        if tail_wav is not None:
                            tail_kwargs: dict[str, Any] = {
                                "language": source_lang,
                                "vad_filter": False,
                                "hallucination_silence_threshold": None,
                            }
                            if hotwords_str is not None and supports_hotwords:
                                tail_kwargs["hotwords"] = hotwords_str
                            tail_raw = primary.transcribe(tail_wav, **tail_kwargs)
                            for t_seg in tail_raw:
                                t_text = t_seg.text.strip()
                                if not t_text:
                                    continue
                                if _has_consecutive_ngram_repeat(
                                    t_text, min_repeats=3, max_ngram=6
                                ):
                                    continue
                                if _is_foreign_script_hallucination(t_text, language=source_lang):
                                    continue
                                if any(p.search(t_text) for p in _PHANTOM_BLOCKLIST_RES):
                                    continue
                                raw_abs_start = max(span_start, span_start + t_seg.start)
                                raw_abs_end = min(
                                    total_dur if total_dur > 0.0 else span_end,
                                    span_start + t_seg.end,
                                )
                                shifted_words = [
                                    WordTimestamp(
                                        start=max(span_start, span_start + w.start),
                                        end=min(
                                            total_dur if total_dur > 0.0 else span_end,
                                            span_start + w.end,
                                        ),
                                        word=w.word,
                                        probability=w.probability,
                                    )
                                    for w in t_seg.words
                                    if w.word.strip()
                                ]
                                abs_start = (
                                    shifted_words[0].start if shifted_words else raw_abs_start
                                )
                                abs_end = (
                                    shifted_words[-1].end if shifted_words else raw_abs_end
                                )
                                if abs_end <= last_end + 0.10 or abs_end <= abs_start:
                                    continue
                                candidate = t_seg.model_copy(
                                    update={
                                        "id": len(segments),
                                        "start": round(abs_start, 3),
                                        "end": round(abs_end, 3),
                                        "words": shifted_words,
                                    }
                                )
                                evaluate_segment_quality(candidate)
                                # Mark as SUSPECT so Step 2 Parakeet arbitration verifies it.
                                segments.append(
                                    candidate.model_copy(update={"status": SegmentStatus.SUSPECT})
                                )
                                last_end = max(last_end, abs_end)

                mid_fb_wav = (
                    diarize_wav if (diarize_wav != asr_wav and diarize_wav.exists()) else None
                )
                mid_gaps = find_active_mid_gaps(
                    segments,
                    asr_wav,
                    fallback_wav_path=mid_fb_wav,
                )
                if mid_gaps:
                    lead_pad = 0.25
                    with tempfile.TemporaryDirectory(dir=str(stage_dir)) as mid_tmp:
                        mid_kwargs: dict[str, Any] = {
                            "language": source_lang,
                            "vad_filter": False,
                            "hallucination_silence_threshold": None,
                        }
                        if hotwords_str is not None and supports_hotwords:
                            mid_kwargs["hotwords"] = hotwords_str
                        for gap_idx, (g_start, g_end, g_src) in enumerate(mid_gaps):
                            gap_wav = _write_padded_boundary_wav(
                                g_src,
                                g_start,
                                g_end,
                                Path(mid_tmp) / f"mid_asr_{gap_idx}.wav",
                                lead_silence_sec=lead_pad,
                                tail_silence_sec=TAIL_RECOVERY_SILENCE_PAD_SEC,
                                normalize_quiet=True,
                            )
                            gap_raw = (
                                primary.transcribe(gap_wav, **mid_kwargs)
                                if gap_wav is not None
                                else []
                            )
                            if (
                                not gap_raw
                                and g_src != diarize_wav
                                and diarize_wav.exists()
                            ):
                                gap_fb_wav = _write_padded_boundary_wav(
                                    diarize_wav,
                                    g_start,
                                    g_end,
                                    Path(mid_tmp) / f"mid_asr_raw_{gap_idx}.wav",
                                    lead_silence_sec=lead_pad,
                                    tail_silence_sec=TAIL_RECOVERY_SILENCE_PAD_SEC,
                                    normalize_quiet=True,
                                )
                                if gap_fb_wav is not None:
                                    gap_raw = primary.transcribe(gap_fb_wav, **mid_kwargs)
                            for m_seg in gap_raw:
                                m_text = m_seg.text.strip()
                                if len(m_text) < 4:
                                    continue
                                if (
                                    len(m_text.split()) < 2
                                    and m_seg.avg_logprob is not None
                                    and m_seg.avg_logprob < -0.80
                                ):
                                    continue
                                if m_seg.avg_logprob is not None and m_seg.avg_logprob < -0.95:
                                    continue
                                if (
                                    m_seg.no_speech_prob is not None
                                    and m_seg.no_speech_prob >= 0.55
                                ):
                                    continue
                                if _has_consecutive_ngram_repeat(
                                    m_text, min_repeats=3, max_ngram=6
                                ):
                                    continue
                                if _is_foreign_script_hallucination(m_text, language=source_lang):
                                    continue
                                if any(p.search(m_text) for p in _PHANTOM_BLOCKLIST_RES):
                                    continue
                                raw_abs_start = max(g_start, g_start + (m_seg.start - lead_pad))
                                raw_abs_end = min(g_end, g_start + (m_seg.end - lead_pad))
                                shifted_words = [
                                    WordTimestamp(
                                        start=max(g_start, g_start + (w.start - lead_pad)),
                                        end=min(g_end, max(g_start, g_start + (w.end - lead_pad))),
                                        word=w.word,
                                        probability=w.probability,
                                    )
                                    for w in m_seg.words
                                    if w.word.strip()
                                ]
                                abs_start = (
                                    shifted_words[0].start if shifted_words else raw_abs_start
                                )
                                abs_end = (
                                    min(g_end, shifted_words[-1].end)
                                    if shifted_words
                                    else raw_abs_end
                                )
                                if abs_end <= (abs_start + MID_GAP_MIN_SEGMENT_SEC):
                                    continue
                                overlaps_existing = any(
                                    min(abs_end, ex.end) - max(abs_start, ex.start) > 0.15
                                    for ex in segments
                                    if ex.status != SegmentStatus.DROPPED_HALLUCINATION
                                )
                                if overlaps_existing:
                                    continue
                                segments.append(
                                    m_seg.model_copy(
                                        update={
                                            "id": len(segments),
                                            "start": round(abs_start, 3),
                                            "end": round(abs_end, 3),
                                            "words": shifted_words,
                                            "status": SegmentStatus.SUSPECT,
                                        }
                                    )
                                )

            segments = split_long_asr_segments(segments)

            segments.sort(key=lambda s: (s.start, s.end))
            segments = [seg.model_copy(update={"id": i}) for i, seg in enumerate(segments)]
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
            if registry.is_cuda_oom(exc):
                registry.handle_cuda_oom()
            state.mark_failed(stage, chunk_id="primary_asr", error_code=type(exc).__name__)
            logger.log_error(exc, stage=stage, error_code="primary_asr_failed")
            raise
        finally:
            registry.maybe_unload("asr_primary", primary)

    total_asr_dur = _measure_wav_duration_sec(asr_wav)

    # Step 2: Arbitration on SUSPECT or low-confidence segments via Parakeet (25s chunked slicing)
    if state.is_done(stage, "arbitration") and arbiter_ckpt.exists():
        arbitrated_segments = _SEGMENT_LIST_ADAPTER.validate_json(
            arbiter_ckpt.read_text(encoding="utf-8")
        )
    else:
        arbiter_indices = [
            idx for idx, seg in enumerate(segments) if needs_arbiter_verification(seg)
        ]
        arbitrated_segments = [seg.model_copy() for seg in segments]
        first_covered_init = min(
            (
                s.start
                for s in arbitrated_segments
                if s.status != SegmentStatus.DROPPED_HALLUCINATION
            ),
            default=0.0,
        )
        last_covered_init = max(
            (
                s.end
                for s in arbitrated_segments
                if s.status != SegmentStatus.DROPPED_HALLUCINATION
            ),
            default=0.0,
        )
        has_head_gap = primary_supports_vad and bool(arbitrated_segments) and (
            bool(find_active_head_spans(asr_wav, first_covered_init))
            or (
                diarize_wav != asr_wav
                and diarize_wav.exists()
                and bool(find_active_head_spans(diarize_wav, first_covered_init))
            )
        )
        has_tail_gap = primary_supports_vad and (
            find_active_tail_span(asr_wav, last_covered_init) is not None
            or (
                diarize_wav != asr_wav
                and diarize_wav.exists()
                and find_active_tail_span(diarize_wav, last_covered_init) is not None
            )
        )
        mid_fb_init = diarize_wav if (diarize_wav != asr_wav and diarize_wav.exists()) else None
        has_mid_gap = primary_supports_vad and bool(
            find_active_mid_gaps(arbitrated_segments, asr_wav, fallback_wav_path=mid_fb_init)
        )
        arbiter_supports_lang = (
            source_lang == "auto" or source_lang in PARAKEET_V3_SUPPORTED_LANGUAGES
        )
        if arbiter_supports_lang and (
            arbiter_indices or has_head_gap or has_tail_gap or has_mid_gap
        ):
            arbiter = registry.get_asr_arbiter()
            try:
                arb_sig = inspect.signature(arbiter.recognize)
                arb_accepts_lang = "language" in arb_sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in arb_sig.parameters.values()
                )
            except (TypeError, ValueError):
                arb_accepts_lang = False

            def _run_arbiter_recognize(clip: Path) -> str:
                if arb_accepts_lang:
                    return arbiter.recognize(clip, language=source_lang).strip()
                return arbiter.recognize(clip).strip()

            tmp_slice_dir = stage_dir / "_tmp_arbiter_slices"
            try:
                for idx in arbiter_indices:
                    seg = arbitrated_segments[idx]
                    is_near_eof = (
                        total_asr_dur > 0.0
                        and seg.end >= (total_asr_dur - 1.75)
                        and (seg.end - seg.start) <= 24.0
                    )
                    if is_near_eof:
                        eof_wav = _write_padded_tail_wav(
                            asr_wav,
                            max(0.0, seg.start - 0.15),
                            seg.end,
                            tmp_slice_dir / f"seg_{seg.id:05d}_eof_pad.wav",
                        )
                        slices = [eof_wav] if eof_wav is not None else []
                    else:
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
                        part = _run_arbiter_recognize(slice_path)
                        if part:
                            recognized_parts.append(part)
                    arbiter_text = " ".join(recognized_parts).strip()

                    seg_dur = max(0.25, seg.end - seg.start)
                    asr_score = _score_arbiter_candidate(
                        arbiter_text, seg_dur, language=source_lang
                    )
                    if asr_score[0] == 0:
                        arbiter_text = ""

                    if diarize_wav != asr_wav and diarize_wav.exists():
                        asr_rms = _measure_span_rms(asr_wav, seg.start, seg.end)
                        raw_rms = _measure_span_rms(diarize_wav, seg.start, seg.end)
                        should_try_raw = (
                            seg.status == SegmentStatus.SUSPECT
                            or not arbiter_text
                            or len(arbiter_text.split()) <= 2
                            or raw_rms > (asr_rms * 1.15)
                        )
                        if should_try_raw:
                            if seg_dur <= 24.0:
                                raw_fb_wav = _write_padded_boundary_wav(
                                    diarize_wav,
                                    max(0.0, seg.start - 0.15),
                                    seg.end,
                                    tmp_slice_dir / f"seg_{seg.id:05d}_raw_dual_pad.wav",
                                    lead_silence_sec=0.15,
                                    tail_silence_sec=TAIL_RECOVERY_SILENCE_PAD_SEC,
                                    normalize_quiet=True,
                                )
                                raw_slices = [raw_fb_wav] if raw_fb_wav is not None else []
                            else:
                                raw_slices = slice_wav_segment(
                                    diarize_wav,
                                    seg.start,
                                    seg.end,
                                    tmp_slice_dir,
                                    max_chunk_sec=25.0,
                                    prefix=f"seg_{seg.id:05d}_raw_dual",
                                )
                            raw_parts: list[str] = []
                            for r_slice in raw_slices:
                                r_part = _run_arbiter_recognize(r_slice)
                                if r_part:
                                    raw_parts.append(r_part)
                            raw_cand = " ".join(raw_parts).strip()
                            raw_score = _score_arbiter_candidate(
                                raw_cand, seg_dur, language=source_lang
                            )
                            if raw_score > asr_score:
                                arbiter_text = raw_cand
                                asr_score = raw_score

                    if arbiter_text and _should_reject_arbiter_over_whisper(
                        seg, arbiter_text, language=source_lang
                    ):
                        kept_status = (
                            SegmentStatus.OK
                            if (seg.no_speech_prob is None or seg.no_speech_prob < 0.40)
                            else SegmentStatus.SUSPECT
                        )
                        arbitrated_segments[idx] = seg.model_copy(
                            update={
                                "status": kept_status,
                                "arbiter_text": None,
                                "arbiter_text_en": None,
                            }
                        )
                    elif not arbiter_text:
                        has_confident_core, _conf_words = _has_confident_whisper_core(
                            seg, language=source_lang
                        )
                        if seg.status == SegmentStatus.SUSPECT:
                            if is_high_confidence_speech_segment(seg, language=source_lang):
                                kept_status = (
                                    SegmentStatus.OK
                                    if (seg.no_speech_prob is None or seg.no_speech_prob < 0.35)
                                    else SegmentStatus.SUSPECT
                                )
                                arbitrated_segments[idx] = seg.model_copy(
                                    update={"status": kept_status}
                                )
                            elif has_confident_core or _should_preserve_eof_tail_segment(
                                seg, asr_wav, total_asr_dur
                            ):
                                arbitrated_segments[idx] = seg.model_copy()
                            else:
                                arbitrated_segments[idx] = seg.model_copy(
                                    update={
                                        "status": SegmentStatus.DROPPED_HALLUCINATION,
                                        "arbiter_text": None,
                                        "arbiter_text_en": None,
                                    }
                                )
                    else:
                        new_status = (
                            SegmentStatus.SUSPECT
                            if seg.status == SegmentStatus.OK
                            else seg.status
                        )
                        orig_is_poisoned = _is_foreign_script_hallucination(
                            seg.text, language=source_lang
                        ) or _has_consecutive_ngram_repeat(seg.text, min_repeats=3, max_ngram=6)
                        update_fields: dict[str, Any] = {
                            "status": new_status,
                            "arbiter_text": arbiter_text,
                            "arbiter_text_en": arbiter_text,
                        }
                        if orig_is_poisoned:
                            update_fields["text"] = arbiter_text
                        arbitrated_segments[idx] = seg.model_copy(update=update_fields)

                first_covered_start = min(
                    (
                        s.start
                        for s in arbitrated_segments
                        if s.status != SegmentStatus.DROPPED_HALLUCINATION
                    ),
                    default=0.0,
                )
                arbiter_head_spans = (
                    find_active_head_spans(asr_wav, first_covered_start)
                    if (primary_supports_vad and arbitrated_segments)
                    else []
                )
                if (
                    not arbiter_head_spans
                    and primary_supports_vad
                    and arbitrated_segments
                    and diarize_wav != asr_wav
                    and diarize_wav.exists()
                ):
                    arbiter_head_spans = find_active_head_spans(diarize_wav, first_covered_start)
                for span_idx, arbiter_head_span in enumerate(arbiter_head_spans):
                    h_start, h_end = _tighten_speech_span_by_rms(
                        asr_wav if asr_wav.exists() else diarize_wav,
                        arbiter_head_span[0],
                        arbiter_head_span[1],
                        rms_threshold=HEAD_RECOVERY_QUIET_RMS_THRESHOLD,
                    )
                    head_wav = _write_padded_boundary_wav(
                        asr_wav,
                        h_start,
                        h_end,
                        tmp_slice_dir / f"head_arbiter_{span_idx}.wav",
                        lead_silence_sec=0.25,
                        tail_silence_sec=TAIL_RECOVERY_SILENCE_PAD_SEC,
                        normalize_quiet=True,
                    )
                    head_text = _run_arbiter_recognize(head_wav) if head_wav is not None else ""
                    if not head_text and diarize_wav != asr_wav and diarize_wav.exists():
                        head_fb = _write_padded_boundary_wav(
                            diarize_wav,
                            h_start,
                            h_end,
                            tmp_slice_dir / f"head_arbiter_raw_{span_idx}.wav",
                            lead_silence_sec=0.25,
                            tail_silence_sec=TAIL_RECOVERY_SILENCE_PAD_SEC,
                            normalize_quiet=True,
                        )
                        if head_fb is not None:
                            head_text = _run_arbiter_recognize(head_fb)
                    if (
                        head_text
                        and not _has_consecutive_ngram_repeat(
                            head_text, min_repeats=3, max_ngram=6
                        )
                        and not _is_foreign_script_hallucination(head_text, language=source_lang)
                        and not any(p.search(head_text) for p in _PHANTOM_BLOCKLIST_RES)
                    ):
                        arbitrated_segments.append(
                            TranscriptSegment(
                                id=len(arbitrated_segments),
                                start=h_start,
                                end=h_end,
                                text=head_text,
                                arbiter_text=head_text,
                                arbiter_text_en=head_text,
                                status=SegmentStatus.SUSPECT,
                                source="asr",
                            )
                        )

                last_covered_end = max(
                    (
                        s.end
                        for s in arbitrated_segments
                        if s.status != SegmentStatus.DROPPED_HALLUCINATION
                    ),
                    default=0.0,
                )
                arbiter_tail_span = (
                    find_active_tail_span(asr_wav, last_covered_end)
                    if primary_supports_vad
                    else None
                )
                if (
                    arbiter_tail_span is None
                    and primary_supports_vad
                    and diarize_wav != asr_wav
                    and diarize_wav.exists()
                ):
                    arbiter_tail_span = find_active_tail_span(diarize_wav, last_covered_end)
                if arbiter_tail_span is not None:
                    span_start, span_end = _tighten_speech_span_by_rms(
                        asr_wav if asr_wav.exists() else diarize_wav,
                        arbiter_tail_span[0],
                        arbiter_tail_span[1],
                        rms_threshold=TAIL_RECOVERY_RMS_THRESHOLD,
                    )
                    tail_wav = _write_padded_tail_wav(
                        asr_wav,
                        span_start,
                        span_end,
                        tmp_slice_dir / "tail_arbiter.wav",
                    )
                    tail_text = _run_arbiter_recognize(tail_wav) if tail_wav is not None else ""
                    if not tail_text and diarize_wav != asr_wav and diarize_wav.exists():
                        tail_fb = _write_padded_tail_wav(
                            diarize_wav,
                            span_start,
                            span_end,
                            tmp_slice_dir / "tail_arbiter_raw.wav",
                        )
                        if tail_fb is not None:
                            tail_text = _run_arbiter_recognize(tail_fb)
                    if (
                        tail_text
                        and not _has_consecutive_ngram_repeat(
                            tail_text, min_repeats=3, max_ngram=6
                        )
                        and not _is_foreign_script_hallucination(tail_text, language=source_lang)
                        and not any(p.search(tail_text) for p in _PHANTOM_BLOCKLIST_RES)
                    ):
                        arbitrated_segments.append(
                            TranscriptSegment(
                                id=len(arbitrated_segments),
                                start=span_start,
                                end=span_end,
                                text=tail_text,
                                arbiter_text=tail_text,
                                arbiter_text_en=tail_text,
                                status=SegmentStatus.SUSPECT,
                                source="asr",
                            )
                        )

                arbiter_mid_gaps = (
                    find_active_mid_gaps(
                        arbitrated_segments,
                        asr_wav,
                        fallback_wav_path=mid_fb_init,
                    )
                    if primary_supports_vad
                    else []
                )
                for gap_idx, (g_start, g_end, g_src) in enumerate(arbiter_mid_gaps):
                    gap_wav = _write_padded_boundary_wav(
                        g_src,
                        g_start,
                        g_end,
                        tmp_slice_dir / f"mid_arbiter_{gap_idx}.wav",
                        lead_silence_sec=0.25,
                        tail_silence_sec=TAIL_RECOVERY_SILENCE_PAD_SEC,
                        normalize_quiet=True,
                    )
                    gap_text = _run_arbiter_recognize(gap_wav) if gap_wav is not None else ""
                    if not gap_text and g_src != diarize_wav and diarize_wav.exists():
                        gap_fb = _write_padded_boundary_wav(
                            diarize_wav,
                            g_start,
                            g_end,
                            tmp_slice_dir / f"mid_arbiter_raw_{gap_idx}.wav",
                            lead_silence_sec=0.25,
                            tail_silence_sec=TAIL_RECOVERY_SILENCE_PAD_SEC,
                            normalize_quiet=True,
                        )
                        if gap_fb is not None:
                            gap_text = _run_arbiter_recognize(gap_fb)
                    if (
                        len(gap_text) >= 4
                        and (g_end - g_start) >= MID_GAP_MIN_SEGMENT_SEC
                        and not _has_consecutive_ngram_repeat(
                            gap_text, min_repeats=3, max_ngram=6
                        )
                        and not _is_foreign_script_hallucination(gap_text, language=source_lang)
                        and not any(p.search(gap_text) for p in _PHANTOM_BLOCKLIST_RES)
                    ):
                        arbitrated_segments.append(
                            TranscriptSegment(
                                id=len(arbitrated_segments),
                                start=g_start,
                                end=g_end,
                                text=gap_text,
                                arbiter_text=gap_text,
                                arbiter_text_en=gap_text,
                                status=SegmentStatus.SUSPECT,
                                source="asr",
                            )
                        )
            except Exception as exc:
                if registry.is_cuda_oom(exc):
                    registry.handle_cuda_oom()
                state.mark_failed(stage, chunk_id="arbitration", error_code=type(exc).__name__)
                logger.log_error(exc, stage=stage, error_code="arbitration_failed")
                raise
            finally:
                registry.maybe_unload("asr_arbiter", arbiter)

        arbitrated_segments.sort(key=lambda s: (s.start, s.end))
        arbitrated_segments = [
            seg.model_copy(update={"id": i}) for i, seg in enumerate(arbitrated_segments)
        ]
        payload = json.dumps(
            [seg.model_dump(mode="json") for seg in arbitrated_segments],
            ensure_ascii=False,
            indent=2,
        )
        _atomic_write_text(arbiter_ckpt, payload + "\n")
        state.save_artifact(stage, "arbitrated_json", f"{stage}/02_arbitrated.json")
        state.mark_done(stage, chunk_id="arbitration")
        logger.log_chunk_progress(stage, 2, 3)

    total_audio_dur = total_asr_dur
    if total_audio_dur <= 0.0:
        probe_path = job_dir / PipelineStage.EXTRACT.value / "probe.json"
        if probe_path.exists():
            try:
                probe_data = json.loads(probe_path.read_text(encoding="utf-8"))
                total_audio_dur = float(probe_data.get("duration_sec") or 0.0)
            except (OSError, ValueError, TypeError):
                total_audio_dur = 0.0
    if total_audio_dur <= 0.0 and arbitrated_segments:
        total_audio_dur = max(seg.end for seg in arbitrated_segments)

    # Step 3: Speaker diarization (pyannote on 16k mono 02_vocals_raw.wav + collapse auto-retry)
    if state.is_done(stage, "diarization") and diarize_ckpt.exists():
        turns = _TURN_LIST_ADAPTER.validate_json(diarize_ckpt.read_text(encoding="utf-8"))
    else:
        diarizer = registry.get_diarization()
        try:
            turns = _call_diarize(
                diarizer,
                diarize_wav,
                min_speakers=job_cfg.diarization_min_speakers,
                max_speakers=job_cfg.diarization_max_speakers,
            )

            preview_linked = assign_speakers_by_max_overlap(arbitrated_segments, turns)
            active_preview = [
                s for s in preview_linked if s.status != SegmentStatus.DROPPED_HALLUCINATION
            ]
            unique_preview = len({s.speaker for s in active_preview})
            if (
                total_audio_dur > 45.0
                and len(active_preview) >= 10
                and job_cfg.diarization_min_speakers is None
                and unique_preview == 1
            ):
                logger.log_warning("diarization_collapse_retry", stage=stage)
                turns = _call_diarize(
                    diarizer,
                    diarize_wav,
                    min_speakers=2,
                    max_speakers=job_cfg.diarization_max_speakers,
                    clustering_threshold=0.45,
                )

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
            if registry.is_cuda_oom(exc):
                registry.handle_cuda_oom()
            state.mark_failed(stage, chunk_id="diarization", error_code=type(exc).__name__)
            logger.log_error(exc, stage=stage, error_code="diarization_failed")
            raise
        finally:
            if getattr(diarizer, "last_backend", None) == "pyannote_fallback":
                logger.log_warning(
                    "diarizen_pyannote_fallback",
                    stage=stage,
                    detail=getattr(diarizer, "last_fallback_reason", None),
                )
            registry.maybe_unload("diarization", diarizer)

    split_turn_segments = split_segments_on_speaker_turns(arbitrated_segments, turns)
    linked_segments = assign_speakers_by_max_overlap(split_turn_segments, turns)
    diarizen_cluster_by_seg_id: dict[int, str] = {
        seg.id: seg.speaker
        for seg in linked_segments
        if seg.status != SegmentStatus.DROPPED_HALLUCINATION and seg.text.strip()
    }

    visual_gender_by_seg_id: dict[int, tuple[str, float]] = {}
    on_screen_count_by_speaker: dict[str, int] = {}
    input_video_path = Path(job_cfg.input_video) if job_cfg.input_video.strip() else None
    if input_video_path is not None and input_video_path.exists():
        asd_provider: BaseActiveSpeakerProvider | None = None
        voiceprint_provider: BaseVoiceprintProvider | None = None
        try:
            asd_provider = registry.get_active_speaker()
            if asd_provider is not None:
                try:
                    vp_candidate = registry.get_voiceprint()
                    vp_ok, _vp_detail = vp_candidate.healthcheck()
                    if vp_ok:
                        voiceprint_provider = vp_candidate
                except Exception:
                    voiceprint_provider = None

                diar_extra = job_cfg.models.diarization.extra_params
                face_extra = job_cfg.models.face_recognition.extra_params
                face_cos = float(
                    diar_extra.get(
                        "face_cos_threshold",
                        face_extra.get("face_cos_threshold", DEFAULT_FACE_COS_THRESHOLD),
                    )
                )
                voice_cos = float(
                    diar_extra.get("voice_cos_threshold", DEFAULT_VOICE_COS_THRESHOLD)
                )
                post_merge_voice = float(
                    diar_extra.get(
                        "post_merge_voice_threshold", DEFAULT_POST_MERGE_VOICE_THRESHOLD
                    )
                )
                post_merge_residual = float(
                    diar_extra.get(
                        "post_merge_residual_voice_threshold",
                        DEFAULT_POST_MERGE_RESIDUAL_VOICE_THRESHOLD,
                    )
                )
                cast_cfg = DynamicCastConfig(
                    face_cos_threshold=face_cos,
                    voice_cos_threshold=voice_cos,
                    post_merge_voice_threshold=post_merge_voice,
                    post_merge_residual_voice_threshold=post_merge_residual,
                )
                cast_audio = diarize_wav if diarize_wav.exists() else asr_wav
                cast_result = enroll_dynamic_audiovisual_cast(
                    linked_segments,
                    video_path=input_video_path,
                    audio_path=cast_audio,
                    asd_provider=asd_provider,
                    voiceprint_provider=voiceprint_provider,
                    config=cast_cfg,
                    tmp_dir=stage_dir,
                )
                linked_segments = cast_result.segments
                visual_gender_by_seg_id = cast_result.visual_gender_by_seg_id
                on_screen_count_by_speaker = dict(cast_result.on_screen_count_by_speaker)
                save_dynamic_cast_artifacts(cast_result, stage_dir)
                state.save_artifact(stage, "dynamic_cast_json", f"{stage}/03b_dynamic_cast.json")
        except Exception:
            visual_gender_by_seg_id = {}
            on_screen_count_by_speaker = {}
        finally:
            if voiceprint_provider is not None:
                registry.maybe_unload("voiceprint", voiceprint_provider)
            if asd_provider is not None:
                registry.maybe_unload("active_speaker", asd_provider)

    pre_faces, pre_voices = load_dynamic_cast_embeddings(job_dir)
    speaker_genders: dict[str, str] = {}
    gender_distribution: dict[str, int] = {}
    gender_provider: BaseGenderClassifierProvider | None = None
    gender_vp_provider: BaseVoiceprintProvider | None = None
    try:
        gender_provider = registry.get_gender_classifier()
        try:
            vp_cand_g = registry.get_voiceprint()
            vp_ok_g, _ = vp_cand_g.healthcheck()
            if vp_ok_g:
                gender_vp_provider = vp_cand_g
        except Exception:
            gender_vp_provider = None
        gender_primary_wav = asr_wav if asr_wav.exists() else diarize_wav
        gender_fallback_wav = diarize_wav if gender_primary_wav != diarize_wav else None
        with tempfile.TemporaryDirectory(dir=str(stage_dir)) as gender_tmp:
            linked_segments, speaker_genders, gender_distribution = (
                apply_gender_classification_and_split(
                    linked_segments,
                    gender_primary_wav,
                    gender_provider,
                    Path(gender_tmp),
                    fallback_audio_path=gender_fallback_wav,
                    visual_gender_by_seg_id=visual_gender_by_seg_id or None,
                    diarizen_cluster_by_seg_id=diarizen_cluster_by_seg_id or None,
                    voiceprint_provider=gender_vp_provider,
                    precomputed_voiceprints=pre_voices or None,
                    on_screen_count_by_speaker=on_screen_count_by_speaker or None,
                )
            )
    except Exception as exc:
        if registry.is_cuda_oom(exc):
            registry.handle_cuda_oom()
        logger.log_warning("gender_classification_skipped", stage=stage)
    finally:
        if gender_vp_provider is not None:
            registry.maybe_unload("voiceprint", gender_vp_provider)
        if gender_provider is not None:
            registry.maybe_unload("gender_classifier", gender_provider)

    linked_segments, speaker_genders, gender_distribution = enforce_phrase_continuity_speakers(
        linked_segments,
        speaker_genders,
        audio_path=diarize_wav if diarize_wav.exists() else asr_wav,
        speaker_voiceprints=pre_voices or None,
        tmp_dir=stage_dir,
    )

    has_split_speakers = any(
        s.speaker.endswith(("_M", "_F")) or s.speaker.startswith("CHAR_")
        for s in linked_segments
        if s.status != SegmentStatus.DROPPED_HALLUCINATION
    )
    if pre_voices or pre_faces or has_split_speakers:
        consol_vp_provider: BaseVoiceprintProvider | None = None
        try:
            try:
                vp_cand = registry.get_voiceprint()
                vp_ok, _ = vp_cand.healthcheck()
                if vp_ok:
                    consol_vp_provider = vp_cand
            except Exception:
                consol_vp_provider = None

            if consol_vp_provider is not None or pre_voices or pre_faces:
                consol_audio = diarize_wav if diarize_wav.exists() else asr_wav
                (
                    linked_segments,
                    speaker_genders,
                    gender_distribution,
                    consol_voices,
                    consol_faces,
                ) = consolidate_short_same_gender_speakers(
                    linked_segments,
                    speaker_genders,
                    audio_path=consol_audio,
                    voiceprint_provider=consol_vp_provider,
                    precomputed_voiceprints=pre_voices or None,
                    precomputed_face_embeddings=pre_faces or None,
                    diarizen_cluster_by_seg_id=diarizen_cluster_by_seg_id or None,
                    tmp_dir=stage_dir,
                    on_screen_count_by_speaker=on_screen_count_by_speaker or None,
                )
                npz_path = stage_dir / "03b_dynamic_cast_embeddings.npz"
                if npz_path.exists() and (consol_voices or consol_faces):
                    active_spks = {
                        s.speaker
                        for s in linked_segments
                        if s.status != SegmentStatus.DROPPED_HALLUCINATION and s.text.strip()
                    }
                    arrays: dict[str, npt.NDArray[np.float32]] = {}
                    for spk in sorted(active_spks):
                        if spk in consol_faces:
                            arrays[f"face__{spk}"] = consol_faces[spk]
                        if spk in consol_voices:
                            arrays[f"voice__{spk}"] = consol_voices[spk]
                    if arrays:
                        savez_fn: Any = np.savez
                        savez_fn(npz_path, **arrays)
        except Exception:
            pass
        finally:
            if consol_vp_provider is not None:
                registry.maybe_unload("voiceprint", consol_vp_provider)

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

    high_suspect_rate_warning = bool(
        total_segments_raw > 0 and (suspect_count / total_segments_raw) > 0.25
    )
    speaker_collapse_warning = bool(total_segments_raw >= 10 and unique_speakers <= 1)
    speech_coverage_pct = compute_speech_coverage_pct(final_segments, total_audio_dur)

    result = TranscriptRawResult(
        source="asr",
        language=source_lang,
        segments=final_segments,
        speaker_turns=turns,
        total_segments_raw=total_segments_raw,
        suspect_count=suspect_count,
        dropped_hallucinations=dropped_hallucinations,
        mean_avg_logprob=mean_avg_logprob,
        unique_speakers=unique_speakers,
        speaker_genders=speaker_genders,
    )

    _atomic_write_text(transcript_path, result.model_dump_json(indent=2) + "\n")
    state.save_artifact(stage, "transcript_raw", transcript_rel)

    health_metrics: dict[str, Any] = {
        "total_segments": total_segments_raw,
        "suspect_segments": suspect_count,
        "dropped_hallucinations": dropped_hallucinations,
        "speakers_detected": unique_speakers,
        "high_suspect_rate_warning": high_suspect_rate_warning,
        "speaker_collapse_warning": speaker_collapse_warning,
        "speech_coverage_pct": speech_coverage_pct,
        "gender_distribution": gender_distribution,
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
