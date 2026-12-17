"""Triple-signal speaker-to-voice-bank matching and 1-to-1 Kuhn-Munkres assignment."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cine_pipeline.providers.asd import BaseActiveSpeakerProvider
from cine_pipeline.providers.asr import estimate_vocal_f0_gender
from cine_pipeline.providers.embeddings import (
    BaseFaceProvider,
    BaseVoiceprintProvider,
    l2_normalize,
)
from cine_pipeline.schemas import (
    FilmGlossary,
    SegmentStatus,
    SpeakerMatchSignal,
    SpeakerProfile,
    SpeakerTurn,
    SpeakerVoiceAssignment,
    TranscriptSegment,
    VoiceBankEntry,
    VoiceEntryType,
    VoiceMatchResult,
)
from cine_pipeline.voice_bank.store import VoiceBankStore

DEFAULT_MAX_VOICE_SEC = 45.0
DEFAULT_NUM_KEYFRAMES = 12
DEFAULT_VOICE_MATCH_THRESHOLD = 0.55
DEFAULT_FACE_SIM_THRESHOLD = 0.42
DEFAULT_FACE_MATCH_MIN_SCORE = 0.50
DEFAULT_LOW_FRAME_FACE_MIN_SCORE = 0.58
DEFAULT_MIN_FACE_MATCH_RATIO = 0.40
DEFAULT_MIN_COMBINED_SCORE = 0.40
DEFAULT_SOLO_CLOSEUP_MIN_VOICE_COS = 0.28
DEFAULT_SESSION_ANCHOR_MIN_FACE_SCORE = 0.48
DEFAULT_SESSION_ANCHOR_MIN_SPEECH_SEC = 1.2
DEFAULT_SESSION_PROPAGATE_MIN_VOICE_COS = 0.70
DEFAULT_SESSION_PROPAGATE_MARGIN = 0.05
DEFAULT_LOCAL_ANCHOR_VOICE_THRESHOLD = 0.55
DEFAULT_LOCAL_ANCHOR_MARGIN = 0.06
DEFAULT_MULTI_CLUSTER_THRESHOLD = 0.62
DEFAULT_MULTI_CLUSTER_MARGIN = 0.08
DEFAULT_FACE_GENDER_OVERRIDE_THRESHOLD = 0.50
DEFAULT_FACE_GENDER_VOTE_RATIO = 0.80
DEFAULT_FACE_GENDER_MIN_FRAMES = 4
DEFAULT_FACE_GENDER_ASD_MIN_FRAMES = 2
DEFAULT_STRONG_MALE_ACOUSTIC_CONFIDENCE = 0.88
DEFAULT_DEEP_SCAN_BASE_FPS = 1.0
DEFAULT_DEEP_SCAN_WINDOW_SEC = 600.0
DEFAULT_DEEP_SCAN_MIN_FPS = 0.1
DEFAULT_LINE_OVERRIDE_FACE_MIN_SCORE = 0.58
DEFAULT_LINE_OVERRIDE_ASD_FACE_MIN_SCORE = 0.50
DEFAULT_LINE_OVERRIDE_CAST_MARGIN = 0.08
LARGE_RESIDUAL_MIN_SEGMENTS = 6
LARGE_RESIDUAL_MIN_DURATION_SEC = 15.0
LARGE_RESIDUAL_MIN_FACE_SEGMENTS = 2
SCENE_ADJACENCY_MAX_GAP_SEC = 5.0
ARCHETYPE_PITCH_SCHEDULE_SEMITONES: tuple[float, ...] = (0.0, -1.5, 1.5, -2.5, 2.5, -1.0, 1.0)

_MALE_ALIASES: frozenset[str] = frozenset({"m", "male", "man", "boy", "м", "муж", "мужской"})
_FEMALE_ALIASES: frozenset[str] = frozenset(
    {"f", "female", "woman", "girl", "ж", "жен", "женский"}
)
_AGE_GROUPS: dict[str, str] = {
    "child": "child",
    "kid": "child",
    "ребенок": "child",
    "ребёнок": "child",
    "teen": "teen",
    "teenager": "teen",
    "подросток": "teen",
    "young": "young_adult",
    "young_adult": "young_adult",
    "молодой": "young_adult",
    "adult": "adult",
    "взрослый": "adult",
    "middle": "adult",
    "elderly": "elderly",
    "senior": "elderly",
    "old": "elderly",
    "пожилой": "elderly",
}


def _normalize_gender(raw: str | None) -> str:
    if not raw:
        return "unknown"
    cleaned = raw.strip().lower()
    if cleaned in _MALE_ALIASES:
        return "male"
    if cleaned in _FEMALE_ALIASES:
        return "female"
    return "unknown"


def _normalize_age_group(raw: str | None) -> str:
    if not raw:
        return "unknown"
    return _AGE_GROUPS.get(raw.strip().lower(), "unknown")


def _normalize_name(raw: str | None) -> str:
    if not raw:
        return ""
    return " ".join(raw.strip().lower().split())


def _speaker_acoustic_gender_confidence(
    speaker_segments: Sequence[TranscriptSegment],
    target_gender: str,
) -> float:
    """Return median acoustic confidence for segments matching *target_gender*."""
    confs = [
        float(seg.gender_confidence)
        for seg in speaker_segments
        if _normalize_gender(seg.detected_gender) == target_gender
        and seg.gender_confidence is not None
    ]
    if not confs:
        return 0.0
    return float(np.median(confs))


def _infer_speaker_gender(
    speaker_id: str,
    profile: SpeakerProfile | None,
    speaker_segments: Sequence[TranscriptSegment],
) -> str:
    """Resolve effective speaker gender: `_M`/`_F` suffix > acoustic/hybrid > profile."""
    if speaker_id.endswith("_M"):
        return "male"
    if speaker_id.endswith("_F"):
        return "female"

    dur_m = 0.0
    dur_f = 0.0
    for seg in speaker_segments:
        seg_g = _normalize_gender(seg.detected_gender)
        if seg_g not in ("male", "female"):
            continue
        conf = seg.gender_confidence if seg.gender_confidence is not None else 0.5
        seg_len = max(0.1, seg.end - seg.start)
        dur_weight = 1.0 if seg_len >= 0.8 else 0.35
        weighted = seg_len * max(conf, 0.1) * dur_weight
        if seg_g == "male":
            dur_m += weighted
        else:
            dur_f += weighted
    if dur_m > dur_f and dur_m > 0.0:
        return "male"
    if dur_f > dur_m and dur_f > 0.0:
        return "female"

    if profile is not None:
        prof_det = _normalize_gender(profile.detected_gender)
        if prof_det != "unknown":
            return prof_det
        prof_g = _normalize_gender(profile.gender)
        if prof_g != "unknown":
            return prof_g
    return "unknown"


def solve_bipartite_assignment(weights: npt.NDArray[np.float64]) -> list[tuple[int, int]]:
    """Solve maximum-weight 1-to-1 bipartite matching via Kuhn-Munkres (no `scipy` needed)."""
    if weights.ndim != 2:
        raise ValueError("weights must be a 2D matrix")
    n_rows, n_cols = weights.shape
    if n_rows == 0 or n_cols == 0:
        return []

    size = max(n_rows, n_cols)
    padded = np.zeros((size, size), dtype=np.float64)
    padded[:n_rows, :n_cols] = np.maximum(weights, 0.0)

    max_val = float(np.max(padded))
    if max_val <= 0.0:
        return []

    cost = max_val - padded

    # Classic O(N^3) 1-indexed Hungarian algorithm on square cost matrix.
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)

    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (size + 1)
        used = [False] * (size + 1)
        row_costs = cost[i - 1]
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            row_i0 = cost[i0 - 1] if i0 > 0 else row_costs
            u_i0 = u[i0]
            for j in range(1, size + 1):
                if not used[j]:
                    cur = float(row_i0[j - 1]) - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    col_to_row = {j - 1: p[j] - 1 for j in range(1, size + 1) if p[j] > 0}
    pairs: list[tuple[int, int]] = []
    for col, row in col_to_row.items():
        if row < n_rows and col < n_cols and float(weights[row, col]) > 0.0:
            pairs.append((row, col))
    pairs.sort(key=lambda item: item[0])
    return pairs


def _is_gender_compatible(speaker_gender: str, candidate_gender: str) -> bool:
    """Return False when both genders are known (`male`/`female`) and opposite."""
    if speaker_gender in ("male", "female") and candidate_gender in ("male", "female"):
        return speaker_gender == candidate_gender
    return True


def _select_asd_candidate_segments(
    spk_segs: Sequence[TranscriptSegment],
    *,
    max_segments: int = 8,
) -> list[TranscriptSegment]:
    """Select earliest, latest, and longest segments `>= 0.5s` for ASD/solo-closeup checks."""
    eligible = [s for s in spk_segs if (s.end - s.start) >= 0.5]
    if len(eligible) <= max_segments:
        return sorted(eligible, key=lambda s: (s.start, s.end, s.id))

    by_time = sorted(eligible, key=lambda s: (s.start, s.end, s.id))
    chosen: list[TranscriptSegment] = [by_time[0], by_time[-1]]
    seen_ids = {s.id for s in chosen}
    by_dur = sorted(eligible, key=lambda s: (-(s.end - s.start), s.start, s.id))
    for seg in by_dur:
        if len(chosen) >= max_segments:
            break
        if seg.id not in seen_ids:
            chosen.append(seg)
            seen_ids.add(seg.id)
    return sorted(chosen, key=lambda s: (s.start, s.end, s.id))


def _select_diverse_keyframe_timestamps(
    segments: Sequence[TranscriptSegment],
    *,
    num_frames: int = DEFAULT_NUM_KEYFRAMES,
) -> list[float]:
    """Ensure multi-segment speakers get at least 1 frame across distinct `>=0.5s` segments."""
    ordered = sorted(
        [s for s in segments if s.end > s.start],
        key=lambda s: (s.start, s.end, s.id),
    )
    if num_frames <= 0 or not ordered:
        return []
    if len(ordered) == 1:
        return select_speaker_keyframe_timestamps(ordered, num_frames=num_frames)

    eligible = [s for s in ordered if (s.end - s.start) >= 0.5]
    if len(eligible) <= 1:
        return select_speaker_keyframe_timestamps(ordered, num_frames=num_frames)

    if len(eligible) <= num_frames:
        picked_segs = eligible
    else:
        idxs = sorted(
            {
                0,
                len(eligible) - 1,
                *(
                    int(round(i * (len(eligible) - 1) / max(1, num_frames - 1)))
                    for i in range(num_frames)
                ),
            }
        )[:num_frames]
        picked_segs = [eligible[i] for i in idxs]

    timestamps = [round((s.start + s.end) * 0.5, 3) for s in picked_segs]
    if len(timestamps) < num_frames:
        extra = select_speaker_keyframe_timestamps(ordered, num_frames=num_frames)
        for ts in extra:
            if len(timestamps) >= num_frames:
                break
            if all(abs(ts - existing) >= 0.05 for existing in timestamps):
                timestamps.append(ts)
        for ts in extra:
            if len(timestamps) >= num_frames:
                break
            timestamps.append(ts)
    return sorted(timestamps[:num_frames])


def _archetype_f0_penalty(entry: VoiceBankEntry, speaker_f0_hz: float | None) -> int:
    """Rank archetypes by pitch compatibility when speaker F0 is known."""
    if speaker_f0_hz is None or speaker_f0_hz <= 0.0:
        return 0
    eid = entry.id.lower()
    gender = _normalize_gender(entry.gender)
    age = _normalize_age_group(entry.age_group)
    if gender == "male":
        is_deep = "deep" in eid or "senior" in eid or age == "elderly"
        is_young = "young" in eid or age == "young_adult"
        is_hero = "hero" in eid or (not is_deep and not is_young)
        if speaker_f0_hz < 120.0:
            return 0 if is_deep else (1 if is_hero else 2)
        if speaker_f0_hz <= 155.0:
            return 0 if is_hero else (1 if is_deep else 2)
        return 0 if (is_young or "hero" in eid) else (1 if is_hero else 2)
    if gender == "female":
        is_senior = "senior" in eid or age == "elderly"
        is_young = "young" in eid or age == "young_adult"
        if speaker_f0_hz < 200.0:
            return 0 if (is_senior or not is_young) else 1
        return 0 if (is_young or not is_senior) else 1
    return 0


def compute_progressive_scan_timestamps(
    segments: Sequence[TranscriptSegment],
    duration_sec: float | None = None,
    *,
    base_fps: float = DEFAULT_DEEP_SCAN_BASE_FPS,
    window_sec: float = DEFAULT_DEEP_SCAN_WINDOW_SEC,
    min_fps: float = DEFAULT_DEEP_SCAN_MIN_FPS,
) -> list[tuple[int, float, TranscriptSegment]]:
    """Build progressive `(window_idx, ts, seg)` scan schedule halving FPS every 10 minutes."""
    ordered = sorted(
        [
            s
            for s in segments
            if s.end > s.start and s.status != SegmentStatus.DROPPED_HALLUCINATION
        ],
        key=lambda s: (s.start, s.end, s.id),
    )
    if not ordered:
        return []

    max_end = max(s.end for s in ordered)
    total_dur = max(max_end, float(duration_sec or 0.0))
    if total_dur <= 0.0:
        return []

    eff_window = max(10.0, float(window_sec))
    num_windows = max(1, int(np.ceil(total_dur / eff_window)))
    schedule: list[tuple[int, float, TranscriptSegment]] = []

    for win_idx in range(num_windows):
        win_start = win_idx * eff_window
        win_end = (win_idx + 1) * eff_window
        fps_k = max(float(min_fps), float(base_fps) / float(2**win_idx))
        step = 1.0 / max(1e-4, fps_k)

        win_segs = [s for s in ordered if s.end > win_start and s.start < win_end]
        if not win_segs:
            continue

        last_ts = -1e9
        for seg in win_segs:
            seg_st = max(win_start, seg.start)
            seg_en = min(win_end, seg.end)
            if seg_en <= seg_st:
                continue
            mid_ts = round((seg_st + seg_en) * 0.5, 3)
            if win_idx == 0 and (seg_en - seg_st) >= 0.4:
                cursor = max(seg_st + 0.1, last_ts + step if last_ts > -1e8 else seg_st + 0.1)
                added = False
                while cursor <= seg_en - 0.05:
                    schedule.append((win_idx, round(cursor, 3), seg))
                    last_ts = cursor
                    cursor += step
                    added = True
                if not added and (mid_ts - last_ts) >= min(0.5, step * 0.5):
                    schedule.append((win_idx, mid_ts, seg))
                    last_ts = mid_ts
            else:
                if last_ts < -1e8 or (mid_ts - last_ts) >= step - 1e-4:
                    schedule.append((win_idx, mid_ts, seg))
                    last_ts = mid_ts
                else:
                    cursor = last_ts + step
                    if cursor <= seg_en - 0.05:
                        schedule.append((win_idx, round(cursor, 3), seg))
                        last_ts = cursor
    return schedule


def filter_non_overlapping_intervals(
    segments: Sequence[TranscriptSegment],
    speaker_turns: Sequence[SpeakerTurn] | None,
    target_speaker: str,
    *,
    min_interval_sec: float = 0.45,
) -> list[tuple[float, float]]:
    """Return clean `(start, end)` speech spans for *target_speaker* excluding speaker overlaps."""
    own_spans = sorted(
        (
            (s.start, s.end)
            for s in segments
            if s.speaker == target_speaker
            and s.status != SegmentStatus.DROPPED_HALLUCINATION
            and (s.end - s.start) >= min_interval_sec
        ),
        key=lambda item: (item[0], item[1]),
    )
    if not own_spans:
        return []

    other_spans: list[tuple[float, float]] = [
        (s.start, s.end)
        for s in segments
        if s.speaker != target_speaker
        and s.status != SegmentStatus.DROPPED_HALLUCINATION
        and s.end > s.start
    ]
    if speaker_turns:
        for turn in speaker_turns:
            if turn.speaker != target_speaker and turn.end > turn.start:
                other_spans.append((turn.start, turn.end))

    if not other_spans:
        return own_spans

    clean_spans: list[tuple[float, float]] = []
    for st, en in own_spans:
        pieces: list[tuple[float, float]] = [(st, en)]
        for o_st, o_en in other_spans:
            if o_en <= st or o_st >= en:
                continue
            next_pieces: list[tuple[float, float]] = []
            for p_st, p_en in pieces:
                if o_en <= p_st or o_st >= p_en:
                    next_pieces.append((p_st, p_en))
                    continue
                if o_st > p_st:
                    next_pieces.append((p_st, o_st))
                if o_en < p_en:
                    next_pieces.append((o_en, p_en))
            pieces = next_pieces
        for p_st, p_en in pieces:
            if (p_en - p_st) >= min_interval_sec:
                clean_spans.append((round(p_st, 3), round(p_en, 3)))
    return clean_spans


def _build_speaker_audio_clip_from_intervals(
    audio_path: Path,
    intervals: Sequence[tuple[float, float]],
    output_wav: Path,
    *,
    max_duration_sec: float = 30.0,
) -> bool:
    if not intervals or not audio_path.exists():
        return False
    pseudo_segs = [
        TranscriptSegment(id=idx, start=st, end=en, speaker="ANCHOR", text="x")
        for idx, (st, en) in enumerate(intervals)
        if (en - st) >= 0.2
    ]
    return _build_speaker_audio_clip(
        audio_path,
        pseudo_segs,
        output_wav,
        max_duration_sec=max_duration_sec,
    )


def select_speaker_keyframe_timestamps(
    segments: Sequence[TranscriptSegment],
    *,
    num_frames: int = DEFAULT_NUM_KEYFRAMES,
) -> list[float]:
    """Select up to *num_frames* evenly distributed timestamps inside speaker segments."""
    if num_frames <= 0:
        return []
    ordered = sorted(
        [s for s in segments if s.end > s.start],
        key=lambda s: (s.start, s.end, s.id),
    )
    if not ordered:
        return []

    durations = [s.end - s.start for s in ordered]
    total_dur = sum(durations)
    if total_dur <= 0.0:
        return []

    cum_ends: list[float] = []
    running = 0.0
    for dur in durations:
        running += dur
        cum_ends.append(running)

    timestamps: list[float] = []
    for idx in range(num_frames):
        target_offset = ((idx + 0.5) / num_frames) * total_dur
        seg_idx = 0
        while seg_idx < len(cum_ends) - 1 and target_offset > cum_ends[seg_idx]:
            seg_idx += 1
        prev_cum = cum_ends[seg_idx - 1] if seg_idx > 0 else 0.0
        local_offset = target_offset - prev_cum
        seg = ordered[seg_idx]
        ts = min(seg.end, max(seg.start, seg.start + local_offset))
        timestamps.append(round(ts, 3))
    return timestamps


def _build_speaker_audio_clip(
    audio_path: Path,
    segments: Sequence[TranscriptSegment],
    output_wav: Path,
    *,
    max_duration_sec: float = DEFAULT_MAX_VOICE_SEC,
) -> bool:
    """Concatenate up to *max_duration_sec* of speaker speech into *output_wav*."""
    ordered = sorted(
        [s for s in segments if (s.end - s.start) >= 0.2],
        key=lambda s: (s.start, s.end, s.id),
    )
    if not ordered or not audio_path.exists():
        return False

    try:
        with wave.open(str(audio_path), "rb") as src:
            params = src.getparams()
            framerate = params.framerate
            nframes = params.nframes
            if framerate <= 0 or nframes <= 0:
                return False
            total_dur = nframes / float(framerate)
            collected: list[bytes] = []
            accumulated = 0.0
            for seg in ordered:
                if accumulated >= max_duration_sec:
                    break
                start_t = max(0.0, min(seg.start, total_dur))
                end_t = max(start_t, min(seg.end, total_dur))
                remaining = max_duration_sec - accumulated
                if end_t - start_t > remaining:
                    end_t = start_t + remaining
                start_frame = int(round(start_t * framerate))
                end_frame = int(round(end_t * framerate))
                count = max(0, min(end_frame, nframes) - start_frame)
                if count <= 0:
                    continue
                src.setpos(start_frame)
                collected.append(src.readframes(count))
                accumulated += count / float(framerate)

            if not collected or accumulated < 0.2:
                return False

            output_wav.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(output_wav), "wb") as dst:
                dst.setnchannels(params.nchannels)
                dst.setsampwidth(params.sampwidth)
                dst.setframerate(params.framerate)
                dst.writeframes(b"".join(collected))
            return True
    except wave.Error:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            return False
        first = ordered[0]
        dur = min(max_duration_sec, max(0.2, first.end - first.start))
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-ss",
                f"{max(0.0, first.start):.3f}",
                "-t",
                f"{dur:.3f}",
                "-i",
                str(audio_path),
                "-ac",
                "1",
                "-ar",
                "16000",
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
        return output_wav.exists() and output_wav.stat().st_size > 0


def _extract_keyframe_jpeg(
    input_video: Path,
    timestamp_sec: float,
    output_jpg: Path,
    *,
    ffmpeg_bin: str,
) -> bool:
    output_jpg.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{max(0.0, timestamp_sec):.3f}",
            "-i",
            str(input_video),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(output_jpg),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return output_jpg.exists()


def _compute_context_score(
    profile: SpeakerProfile | None,
    entry: VoiceBankEntry,
) -> float:
    if profile is None:
        return 0.0

    score = 0.0
    prof_gender = _normalize_gender(profile.gender)
    entry_gender = _normalize_gender(entry.gender)
    if prof_gender != "unknown" and entry_gender != "unknown":
        score += 0.10 if prof_gender == entry_gender else -0.35

    prof_age = _normalize_age_group(profile.age_group)
    entry_age = _normalize_age_group(entry.age_group)
    if prof_age != "unknown" and entry_age != "unknown":
        if prof_age == entry_age:
            score += 0.03
        elif {prof_age, entry_age} == {"child", "elderly"}:
            score -= 0.10

    prof_name = _normalize_name(profile.character_name)
    if prof_name:
        candidate_names = {
            _normalize_name(entry.display_name),
            _normalize_name(entry.id),
            *(_normalize_name(alias) for alias in entry.aliases),
        }
        candidate_names.discard("")
        if prof_name in candidate_names:
            score += 0.35

    return round(score, 4)


def _build_scene_adjacency_map(
    active_segments: Sequence[TranscriptSegment],
    *,
    max_gap_sec: float = SCENE_ADJACENCY_MAX_GAP_SEC,
) -> dict[str, set[str]]:
    """Build symmetric adjacency map for speakers appearing in consecutive or nearby segments."""
    ordered = sorted(active_segments, key=lambda s: (s.start, s.end, s.id))
    adj: dict[str, set[str]] = {}
    for idx in range(len(ordered) - 1):
        seg_a = ordered[idx]
        spk_a = seg_a.speaker
        for jdx in range(idx + 1, len(ordered)):
            seg_b = ordered[jdx]
            gap = seg_b.start - seg_a.end
            # Always link immediately consecutive different speakers; also link within max_gap_sec.
            if jdx > idx + 1 and gap > max_gap_sec:
                break
            spk_b = seg_b.speaker
            if spk_a != spk_b:
                adj.setdefault(spk_a, set()).add(spk_b)
                adj.setdefault(spk_b, set()).add(spk_a)
    return adj


def _build_archetype_pool(
    profile: SpeakerProfile | None,
    archetypes: Sequence[VoiceBankEntry],
    *,
    effective_gender: str = "unknown",
) -> tuple[list[VoiceBankEntry], str]:
    """Return `(pool, target_age_group)` expanding across adult ages before repeating."""
    eff_g = _normalize_gender(effective_gender)
    prof_gender = (
        eff_g if eff_g != "unknown" else _normalize_gender(profile.gender if profile else None)
    )
    prof_age = _normalize_age_group(profile.age_group if profile else None)

    if prof_gender != "unknown":
        by_gender = [e for e in archetypes if _normalize_gender(e.gender) == prof_gender]
        if by_gender:
            if prof_age == "child":
                children = [e for e in by_gender if _normalize_age_group(e.age_group) == "child"]
                if children:
                    return (children, prof_age)
            else:
                non_children = [
                    e for e in by_gender if _normalize_age_group(e.age_group) != "child"
                ]
                if non_children:
                    return (non_children, prof_age)
            return (by_gender, prof_age)

    if prof_age == "child":
        children = [e for e in archetypes if _normalize_age_group(e.age_group) == "child"]
        if children:
            return (children, prof_age)
    else:
        non_children = [e for e in archetypes if _normalize_age_group(e.age_group) != "child"]
        if non_children:
            return (non_children, prof_age)
    return (list(archetypes), prof_age)


def _compute_pitch_shift_semitones(reuse_rank: int) -> float:
    """Return deterministic pitch shift in semitones for 1st, 2nd, 3rd+ reuse of an archetype."""
    if reuse_rank <= 0:
        return 0.0
    if reuse_rank < len(ARCHETYPE_PITCH_SCHEDULE_SEMITONES):
        return ARCHETYPE_PITCH_SCHEDULE_SEMITONES[reuse_rank]
    mag = min(3.0, 1.5 + 0.5 * ((reuse_rank - 1) // 2))
    sign = -1.0 if (reuse_rank % 2 == 1) else 1.0
    return round(sign * mag, 2)


def _select_archetype_fallback(
    profile: SpeakerProfile | None,
    archetypes: Sequence[VoiceBankEntry],
    usage_counts: dict[str, int],
    *,
    effective_gender: str = "unknown",
    neighbor_entry_ids: set[str] | None = None,
    speaker_f0_hz: float | None = None,
) -> tuple[VoiceBankEntry | None, float]:
    """Pick the best archetype minimizing reuse & scene-neighbor collisions + pitch shift."""
    if not archetypes:
        return (None, 0.0)

    pool, prof_age = _build_archetype_pool(
        profile, archetypes, effective_gender=effective_gender
    )
    if not pool:
        return (None, 0.0)

    neighbors = neighbor_entry_ids or set()

    def _rank(entry: VoiceBankEntry) -> tuple[int, int, int, int, int, str]:
        usage = usage_counts.get(entry.id, 0)
        tier = 0 if usage == 0 else 1
        is_neighbor = 1 if entry.id in neighbors else 0
        f0_penalty = _archetype_f0_penalty(entry, speaker_f0_hz)
        age_mismatch = (
            0
            if (prof_age != "unknown" and _normalize_age_group(entry.age_group) == prof_age)
            else 1
        )
        return (tier, is_neighbor, usage, f0_penalty, age_mismatch, entry.id)

    chosen = min(pool, key=_rank)
    reuse_rank = usage_counts.get(chosen.id, 0)
    usage_counts[chosen.id] = reuse_rank + 1
    return (chosen, _compute_pitch_shift_semitones(reuse_rank))


@dataclass(frozen=True)
class _CandidateEval:
    signal: SpeakerMatchSignal
    eligible: bool
    match_method: str


def _evaluate_candidate(
    *,
    speaker_voiceprint: npt.NDArray[np.float32] | None,
    speaker_frame_faces: Sequence[list[npt.NDArray[np.float32]]],
    speaker_profile: SpeakerProfile | None,
    effective_speaker_gender: str = "unknown",
    entry: VoiceBankEntry,
    entry_voiceprint: npt.NDArray[np.float32] | None,
    entry_face_emb: npt.NDArray[np.float32] | None,
    voice_match_threshold: float,
    face_sim_threshold: float,
    min_face_match_ratio: float,
    min_combined_score: float,
    is_solo_closeup_only: bool = False,
    min_face_hits: int = 1,
    speaker_frame_seg_ids: Sequence[int | None] | None = None,
    face_match_min_score: float = DEFAULT_FACE_MATCH_MIN_SCORE,
    low_frame_face_min_score: float = DEFAULT_LOW_FRAME_FACE_MIN_SCORE,
    face_asd_confirmed: bool = False,
) -> _CandidateEval:
    entry_gender = _normalize_gender(entry.gender)
    if (
        effective_speaker_gender in ("male", "female")
        and entry_gender in ("male", "female")
        and effective_speaker_gender != entry_gender
    ):
        return _CandidateEval(
            signal=SpeakerMatchSignal(),
            eligible=False,
            match_method="unmatched",
        )

    voice_score = 0.0
    voice_confirmed = False
    if speaker_voiceprint is not None and entry_voiceprint is not None:
        voice_score = float(np.dot(speaker_voiceprint, entry_voiceprint))
        voice_confirmed = voice_score >= voice_match_threshold

    non_empty_frames = [frame_faces for frame_faces in speaker_frame_faces if frame_faces]
    frames_checked = len(non_empty_frames)
    face_score = 0.0
    face_match_ratio = 0.0
    face_confirmed = False
    if frames_checked > 0 and entry_face_emb is not None:
        per_frame_sims = [
            max((float(np.dot(face_vec, entry_face_emb)) for face_vec in frame_faces), default=0.0)
            for frame_faces in non_empty_frames
        ]
        hits = [sim for sim in per_frame_sims if sim >= face_sim_threshold]
        face_match_ratio = len(hits) / float(frames_checked)
        if hits:
            face_score = sum(hits) / float(len(hits))
        else:
            face_score = sum(per_frame_sims) / float(len(per_frame_sims))
        req_face_score = max(face_sim_threshold, face_match_min_score)
        if frames_checked <= 2 and not face_asd_confirmed:
            req_face_score = max(req_face_score, low_frame_face_min_score)
        face_confirmed = (
            face_score >= req_face_score and face_match_ratio >= min_face_match_ratio
        )
        if face_confirmed and min_face_hits > 1:
            if len(hits) < min_face_hits:
                face_confirmed = False
            elif (
                speaker_frame_seg_ids is not None
                and len(speaker_frame_seg_ids) == len(speaker_frame_faces)
            ):
                non_empty_seg_ids = [
                    seg_id
                    for frame_faces, seg_id in zip(
                        speaker_frame_faces, speaker_frame_seg_ids, strict=True
                    )
                    if frame_faces
                ]
                if any(seg_id is not None for seg_id in non_empty_seg_ids):
                    hit_seg_ids = {
                        seg_id
                        for sim, seg_id in zip(per_frame_sims, non_empty_seg_ids, strict=True)
                        if sim >= face_sim_threshold and seg_id is not None
                    }
                    if len(hit_seg_ids) < min_face_hits:
                        face_confirmed = False
        if (
            face_confirmed
            and is_solo_closeup_only
            and speaker_voiceprint is not None
            and entry_voiceprint is not None
            and voice_score < DEFAULT_SOLO_CLOSEUP_MIN_VOICE_COS
        ):
            face_confirmed = False

    context_score = _compute_context_score(speaker_profile, entry)

    if not (voice_confirmed or face_confirmed):
        signal = SpeakerMatchSignal(
            voice_score=round(voice_score, 4),
            face_score=round(face_score, 4),
            face_match_ratio=round(face_match_ratio, 4),
            face_frames_checked=frames_checked,
            context_score=round(context_score, 4),
            combined_score=0.0,
        )
        return _CandidateEval(signal=signal, eligible=False, match_method="unmatched")

    if voice_confirmed and face_confirmed:
        base_bio = 0.55 * voice_score + 0.45 * face_score * (0.85 + 0.15 * face_match_ratio)
        method = "triple" if context_score != 0.0 else "voice_face"
    elif voice_confirmed:
        face_bonus = (
            0.10 * face_score * face_match_ratio if face_score >= face_sim_threshold else 0.0
        )
        base_bio = voice_score + face_bonus
        method = "voice_context" if context_score > 0.0 else "voice"
    else:
        base_bio = face_score * (0.85 + 0.15 * face_match_ratio)
        method = "face_context" if context_score > 0.0 else "face"

    combined = round(max(0.0, base_bio + context_score), 4)
    eligible = combined >= min_combined_score
    signal = SpeakerMatchSignal(
        voice_score=round(voice_score, 4),
        face_score=round(face_score, 4),
        face_match_ratio=round(face_match_ratio, 4),
        face_frames_checked=frames_checked,
        context_score=round(context_score, 4),
        combined_score=combined if eligible else 0.0,
    )
    return _CandidateEval(
        signal=signal,
        eligible=eligible,
        match_method=method if eligible else "unmatched",
    )


def match_speakers_to_voice_bank(
    *,
    segments: Sequence[TranscriptSegment],
    store: VoiceBankStore,
    glossary: FilmGlossary | None = None,
    audio_path: Path | None = None,
    input_video: Path | None = None,
    voiceprint_provider: BaseVoiceprintProvider | None = None,
    face_provider: BaseFaceProvider | None = None,
    active_speaker_provider: BaseActiveSpeakerProvider | None = None,
    allow_rumor_voices: bool = True,
    selected_voice_bank_ids: Sequence[str] | None = None,
    deep_cast_anchoring: bool = False,
    local_anchor_voice_threshold: float = DEFAULT_LOCAL_ANCHOR_VOICE_THRESHOLD,
    multi_cluster_voice_threshold: float = DEFAULT_MULTI_CLUSTER_THRESHOLD,
    speaker_turns: Sequence[SpeakerTurn] | None = None,
    media_duration_sec: float | None = None,
    on_visual_phase_complete: Callable[[], None] | None = None,
    voiceprint_provider_factory: Callable[[], BaseVoiceprintProvider | None] | None = None,
    max_voice_sec: float = DEFAULT_MAX_VOICE_SEC,
    num_keyframes: int = DEFAULT_NUM_KEYFRAMES,
    voice_match_threshold: float = DEFAULT_VOICE_MATCH_THRESHOLD,
    face_sim_threshold: float = DEFAULT_FACE_SIM_THRESHOLD,
    min_face_match_ratio: float = DEFAULT_MIN_FACE_MATCH_RATIO,
    min_combined_score: float = DEFAULT_MIN_COMBINED_SCORE,
    keyframe_extractor: Callable[[Path, float, Path], bool] | None = None,
    precomputed_voiceprints: Mapping[str, npt.NDArray[np.float32]] | None = None,
    precomputed_face_embeddings: Mapping[str, npt.NDArray[np.float32]] | None = None,
) -> VoiceMatchResult:
    """Match each active `SPEAKER_XX` 1-to-1 against `cast/` using voice + face + context."""
    active_segments = [
        s for s in segments if s.status != SegmentStatus.DROPPED_HALLUCINATION and s.text.strip()
    ]
    speaker_ids = sorted({s.speaker for s in active_segments})
    if not speaker_ids:
        return VoiceMatchResult(deep_cast_anchoring_enabled=deep_cast_anchoring)

    segments_by_speaker: dict[str, list[TranscriptSegment]] = {spk: [] for spk in speaker_ids}
    for seg in active_segments:
        segments_by_speaker[seg.speaker].append(seg)

    profile_by_speaker: dict[str, SpeakerProfile] = {}
    if glossary is not None:
        for prof in glossary.speakers:
            profile_by_speaker[prof.speaker_id] = prof

    selected_set = (
        {item.strip() for item in selected_voice_bank_ids if item.strip()}
        if selected_voice_bank_ids
        else None
    )
    manifest = store.load_manifest()
    cast_entries = [
        entry
        for entry in manifest.entries
        if entry.entry_type == VoiceEntryType.CAST
        and (allow_rumor_voices or not entry.is_rumor)
        and (selected_set is None or entry.id in selected_set)
    ]
    archetypes = sorted(
        [entry for entry in manifest.entries if entry.entry_type == VoiceEntryType.ARCHETYPE],
        key=lambda e: e.id,
    )

    cast_voiceprints: dict[str, npt.NDArray[np.float32]] = {}
    cast_face_embs: dict[str, npt.NDArray[np.float32]] = {}
    for entry in cast_entries:
        if entry.en_voiceprint_npy is not None:
            vp_path = store.resolve_asset_path(entry.en_voiceprint_npy)
            if vp_path.exists():
                cast_voiceprints[entry.id] = l2_normalize(
                    np.load(vp_path, allow_pickle=False)
                )
        if entry.face_embedding_npy is not None:
            fe_path = store.resolve_asset_path(entry.face_embedding_npy)
            if fe_path.exists():
                cast_face_embs[entry.id] = l2_normalize(
                    np.load(fe_path, allow_pickle=False)
                )

    speaker_voiceprints: dict[str, npt.NDArray[np.float32] | None] = {
        spk: None for spk in speaker_ids
    }
    speaker_frame_faces: dict[str, list[list[npt.NDArray[np.float32]]]] = {
        spk: [] for spk in speaker_ids
    }
    speaker_frame_seg_ids: dict[str, list[int | None]] = {spk: [] for spk in speaker_ids}
    speaker_face_gender_votes: dict[str, list[str]] = {spk: [] for spk in speaker_ids}
    speaker_is_solo_closeup_only: dict[str, bool] = {spk: False for spk in speaker_ids}
    speaker_face_source: dict[str, str] = {spk: "none" for spk in speaker_ids}

    has_ffmpeg_or_extractor = keyframe_extractor is not None or shutil.which("ffmpeg") is not None
    can_extract_face = (
        face_provider is not None
        and input_video is not None
        and input_video.exists()
        and (bool(cast_face_embs) or (bool(archetypes) and has_ffmpeg_or_extractor))
    )
    can_extract_voice = (
        (voiceprint_provider is not None or voiceprint_provider_factory is not None)
        and audio_path is not None
        and audio_path.exists()
        and (bool(cast_voiceprints) or deep_cast_anchoring or bool(cast_face_embs))
    )

    ffmpeg_bin: str | None = None
    if can_extract_face and keyframe_extractor is None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            if cast_face_embs:
                raise RuntimeError("ffmpeg not found in PATH for face keyframe extraction")
            can_extract_face = False

    effective_profiles: dict[str, SpeakerProfile | None] = {}
    effective_genders: dict[str, str] = {}
    for spk in speaker_ids:
        raw_prof = profile_by_speaker.get(spk)
        eff_g = _infer_speaker_gender(spk, raw_prof, segments_by_speaker[spk])
        effective_genders[spk] = eff_g
        if raw_prof is not None:
            if eff_g in ("male", "female"):
                effective_profiles[spk] = raw_prof.model_copy(
                    update={"gender": eff_g, "detected_gender": eff_g}
                )
            else:
                effective_profiles[spk] = raw_prof
        elif eff_g != "unknown":
            effective_profiles[spk] = SpeakerProfile(
                speaker_id=spk, gender=eff_g, detected_gender=eff_g
            )
        else:
            effective_profiles[spk] = None

    entry_by_id: dict[str, VoiceBankEntry] = {entry.id: entry for entry in cast_entries}
    speaker_f0_hz: dict[str, float | None] = {spk: None for spk in speaker_ids}
    frames_scanned_total = 0
    early_exit_minute: float | None = None
    # (speaker_id, segment, face_sim) per cast_id for deep_cast_anchoring clean audio extraction
    deep_anchor_hits_by_cast: dict[str, list[tuple[str, TranscriptSegment, float]]] = {}
    seg_detected_cast_ids: dict[int, set[str]] = {}
    seg_dominant_cast_hits: dict[int, list[tuple[str, float, float, bool]]] = {}

    def _pick_dominant_face(obs_list: Sequence[Any]) -> Any | None:
        if not obs_list:
            return None
        if len(obs_list) == 1:
            cand = obs_list[0]
        else:
            sized: list[tuple[float, Any]] = []
            for obs in obs_list:
                if obs.bbox == (0.0, 0.0, 0.0, 0.0):
                    sized.append((0.0, obs))
                else:
                    fw = max(0.0, obs.bbox[2] - obs.bbox[0])
                    fh = max(0.0, obs.bbox[3] - obs.bbox[1])
                    sized.append((fw * fh, obs))
            sized.sort(key=lambda item: item[0], reverse=True)
            top_area, cand = sized[0]
            second_area = sized[1][0]
            if second_area <= 0.0 or top_area < (2.0 * second_area):
                return None
        if cand.bbox != (0.0, 0.0, 0.0, 0.0):
            fw = max(0.0, cand.bbox[2] - cand.bbox[0])
            fh = max(0.0, cand.bbox[3] - cand.bbox[1])
            if min(fw, fh) < 48.0 or (fw * fh) < 3200.0:
                return None
        return cand

    # Phase A: Visual face extraction & F0 estimation (before voiceprint loading for strict_unload)
    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for spk_idx, spk in enumerate(speaker_ids):
            spk_segs = segments_by_speaker[spk]
            if audio_path is not None and audio_path.exists():
                f0_wav = tmp_dir / f"spk_{spk_idx:03d}.wav"
                if _build_speaker_audio_clip(
                    audio_path,
                    spk_segs,
                    f0_wav,
                    max_duration_sec=min(max_voice_sec, 12.0),
                ):
                    _, _, est_f0 = estimate_vocal_f0_gender(f0_wav)
                    speaker_f0_hz[spk] = est_f0

            if (
                precomputed_face_embeddings is not None
                and spk in precomputed_face_embeddings
                and cast_face_embs
            ):
                eff_g_pre = effective_genders[spk]
                compat_pre_embs = {
                    cid: emb
                    for cid, emb in cast_face_embs.items()
                    if _is_gender_compatible(
                        eff_g_pre, _normalize_gender(entry_by_id[cid].gender)
                    )
                }
                pre_emb = l2_normalize(precomputed_face_embeddings[spk])
                best_pre_sim = max(
                    (float(np.dot(pre_emb, c_emb)) for c_emb in compat_pre_embs.values()),
                    default=-1.0,
                )
                if (compat_pre_embs and best_pre_sim >= face_sim_threshold) or not can_extract_face:
                    speaker_frame_faces[spk] = [[pre_emb]]
                    speaker_frame_seg_ids[spk] = [None]
                    speaker_face_source[spk] = "precomputed"
                    continue

            if (
                can_extract_face
                and face_provider is not None
                and input_video is not None
                and not deep_cast_anchoring
                and (keyframe_extractor is not None or ffmpeg_bin is not None)
            ):
                from cine_pipeline.stages.dynamic_cast import (
                    DynamicCastConfig,
                    is_confirmed_active_speaker,
                )

                confirmed_asd_frames: list[list[npt.NDArray[np.float32]]] = []
                confirmed_asd_seg_ids: list[int | None] = []
                confirmed_asd_genders: list[str] = []
                solo_closeup_frames: list[list[npt.NDArray[np.float32]]] = []
                solo_closeup_seg_ids: list[int | None] = []
                solo_closeup_genders: list[str] = []
                if active_speaker_provider is not None:
                    candidate_segs = _select_asd_candidate_segments(spk_segs, max_segments=8)
                    asd_cfg = DynamicCastConfig()
                    for seg in candidate_segs:
                        try:
                            obs = active_speaker_provider.analyze_segment(
                                input_video,
                                seg.start,
                                seg.end,
                                audio_path=audio_path,
                            )
                        except Exception:
                            obs = None
                        if obs is None or obs.active_face_embedding is None:
                            continue
                        obs_g = _normalize_gender(getattr(obs, "visual_gender", None))
                        if is_confirmed_active_speaker(obs, asd_cfg):
                            confirmed_asd_frames.append([l2_normalize(obs.active_face_embedding)])
                            confirmed_asd_seg_ids.append(seg.id)
                            if obs_g in ("male", "female"):
                                confirmed_asd_genders.append(obs_g)
                        elif obs.solo_closeup and obs.track_frames >= 2:
                            solo_closeup_frames.append([l2_normalize(obs.active_face_embedding)])
                            solo_closeup_seg_ids.append(seg.id)
                            if obs_g in ("male", "female"):
                                solo_closeup_genders.append(obs_g)

                asd_has_cast_hit = any(
                    float(np.dot(f_vec, c_emb)) >= face_sim_threshold
                    for frame_list in confirmed_asd_frames
                    for f_vec in frame_list
                    for c_emb in cast_face_embs.values()
                )
                if confirmed_asd_frames and asd_has_cast_hit:
                    speaker_frame_faces[spk] = confirmed_asd_frames
                    speaker_frame_seg_ids[spk] = confirmed_asd_seg_ids
                    speaker_face_gender_votes[spk].extend(confirmed_asd_genders)
                    speaker_face_source[spk] = "confirmed_asd"
                else:
                    solo_consensus_hit = False
                    if solo_closeup_frames and cast_face_embs:
                        for c_emb in cast_face_embs.values():
                            sims = [
                                float(np.dot(f_list[0], c_emb))
                                for f_list in solo_closeup_frames
                                if f_list
                            ]
                            hits = [s for s in sims if s >= face_sim_threshold]
                            if (
                                hits
                                and (sum(hits) / float(len(hits))) >= face_sim_threshold
                                and (len(hits) / float(len(sims))) >= min_face_match_ratio
                            ):
                                solo_consensus_hit = True
                                break

                    if solo_consensus_hit:
                        speaker_frame_faces[spk] = solo_closeup_frames
                        speaker_frame_seg_ids[spk] = solo_closeup_seg_ids
                        speaker_face_gender_votes[spk].extend(solo_closeup_genders)
                        speaker_is_solo_closeup_only[spk] = True
                        speaker_face_source[spk] = "solo_closeup"
                    else:
                        padded_segs = [
                            seg.model_copy(
                                update={
                                    "start": max(0.0, seg.start - 0.25),
                                    "end": seg.end + 0.25,
                                }
                            )
                            for seg in spk_segs
                        ]
                        timestamps = _select_diverse_keyframe_timestamps(
                            padded_segs, num_frames=num_keyframes
                        )
                        frames_embs: list[list[npt.NDArray[np.float32]]] = []
                        frames_seg_ids: list[int | None] = []
                        frames_genders: list[str] = []
                        for frame_idx, ts in enumerate(timestamps):
                            frame_jpg = tmp_dir / f"spk_{spk_idx:03d}_frame_{frame_idx:02d}.jpg"
                            extracted = (
                                keyframe_extractor(input_video, ts, frame_jpg)
                                if keyframe_extractor is not None
                                else _extract_keyframe_jpeg(
                                    input_video, ts, frame_jpg, ffmpeg_bin=str(ffmpeg_bin)
                                )
                            )
                            if not extracted:
                                continue
                            frames_scanned_total += 1
                            obs_list = face_provider.extract_face_observations(frame_jpg)
                            f_obs = _pick_dominant_face(obs_list)
                            if f_obs is None:
                                continue
                            frames_embs.append([l2_normalize(f_obs.embedding)])
                            obs_g = _normalize_gender(getattr(f_obs, "gender", None))
                            if obs_g in ("male", "female"):
                                frames_genders.append(obs_g)
                            owner_seg_id: int | None = None
                            for p_seg in padded_segs:
                                if p_seg.start <= ts <= p_seg.end:
                                    owner_seg_id = p_seg.id
                                    break
                            if owner_seg_id is None and padded_segs:
                                owner_seg_id = min(
                                    padded_segs,
                                    key=lambda p_seg: min(
                                        abs(ts - p_seg.start), abs(ts - p_seg.end)
                                    ),
                                ).id
                            frames_seg_ids.append(owner_seg_id)
                        kf_has_cast_hit = any(
                            float(np.dot(f_vec, c_emb)) >= face_sim_threshold
                            for frame_list in frames_embs
                            for f_vec in frame_list
                            for c_emb in cast_face_embs.values()
                        )
                        if kf_has_cast_hit or not confirmed_asd_frames:
                            speaker_frame_faces[spk] = frames_embs
                            speaker_frame_seg_ids[spk] = frames_seg_ids
                            speaker_face_gender_votes[spk].extend(frames_genders)
                            if frames_embs:
                                speaker_face_source[spk] = "keyframe"
                        else:
                            speaker_frame_faces[spk] = confirmed_asd_frames
                            speaker_frame_seg_ids[spk] = confirmed_asd_seg_ids
                            speaker_face_gender_votes[spk].extend(confirmed_asd_genders)
                            speaker_face_source[spk] = "confirmed_asd"

        if (
            deep_cast_anchoring
            and can_extract_face
            and face_provider is not None
            and input_video is not None
            and (keyframe_extractor is not None or ffmpeg_bin is not None)
        ):
            from cine_pipeline.stages.dynamic_cast import (
                DynamicCastConfig,
                is_confirmed_active_speaker,
            )

            asd_cfg = DynamicCastConfig()
            asd_cache: dict[int, bool] = {}
            asd_confirmed_cache: dict[int, bool] = {}
            schedule = compute_progressive_scan_timestamps(
                active_segments, duration_sec=media_duration_sec
            )
            target_face_cast_ids = set(cast_face_embs.keys())
            anchored_clean_dur: dict[str, float] = {}
            anchored_ready_cast: set[str] = set()
            clean_spans_by_spk: dict[str, list[tuple[float, float]]] = {
                spk: filter_non_overlapping_intervals(active_segments, speaker_turns, spk)
                for spk in speaker_ids
            }

            def _seg_clean_dur(spk_id: str, seg_obj: TranscriptSegment) -> float:
                total_ov = 0.0
                for c_st, c_en in clean_spans_by_spk.get(spk_id, ()):
                    ov = min(seg_obj.end, c_en) - max(seg_obj.start, c_st)
                    if ov > 0.0:
                        total_ov += ov
                return total_ov

            for scan_idx, (_win_idx, ts, seg) in enumerate(schedule):
                spk = seg.speaker
                frame_jpg = tmp_dir / f"deep_{scan_idx:05d}.jpg"
                extracted = (
                    keyframe_extractor(input_video, ts, frame_jpg)
                    if keyframe_extractor is not None
                    else _extract_keyframe_jpeg(
                        input_video, ts, frame_jpg, ffmpeg_bin=str(ffmpeg_bin)
                    )
                )
                if not extracted:
                    continue
                frames_scanned_total += 1
                obs_list = face_provider.extract_face_observations(frame_jpg)
                if cast_face_embs and obs_list:
                    for raw_obs in obs_list:
                        try:
                            raw_emb = l2_normalize(raw_obs.embedding)
                        except ValueError:
                            continue
                        for cid, c_emb in cast_face_embs.items():
                            if float(np.dot(raw_emb, c_emb)) >= face_sim_threshold:
                                seg_detected_cast_ids.setdefault(seg.id, set()).add(cid)

                f_obs = _pick_dominant_face(obs_list)
                if f_obs is None:
                    continue
                emb = l2_normalize(f_obs.embedding)
                speaker_frame_faces[spk].append([emb])
                speaker_frame_seg_ids[spk].append(seg.id)
                obs_g = _normalize_gender(getattr(f_obs, "gender", None))
                if obs_g in ("male", "female"):
                    speaker_face_gender_votes[spk].append(obs_g)
                if speaker_face_source[spk] == "none":
                    speaker_face_source[spk] = "keyframe"

                best_cid = ""
                best_sim = -1.0
                second_sim = -1.0
                for cid, c_emb in cast_face_embs.items():
                    sim = float(np.dot(emb, c_emb))
                    if sim > best_sim:
                        second_sim = best_sim
                        best_sim = sim
                        best_cid = cid
                    elif sim > second_sim:
                        second_sim = sim

                if (
                    active_speaker_provider is not None
                    and best_sim >= DEFAULT_SESSION_ANCHOR_MIN_FACE_SCORE
                    and seg.id not in asd_cache
                ):
                    try:
                        a_obs = active_speaker_provider.analyze_segment(
                            input_video, seg.start, seg.end, audio_path=audio_path
                        )
                        asd_confirmed = bool(
                            a_obs is not None and is_confirmed_active_speaker(a_obs, asd_cfg)
                        )
                        asd_confirmed_cache[seg.id] = asd_confirmed
                        asd_cache[seg.id] = bool(
                            a_obs is not None
                            and (
                                asd_confirmed
                                or (a_obs.solo_closeup and a_obs.track_frames >= 2)
                            )
                        )
                    except Exception:
                        asd_confirmed_cache[seg.id] = False
                        asd_cache[seg.id] = len(obs_list) == 1

                if best_cid:
                    seg_dominant_cast_hits.setdefault(seg.id, []).append(
                        (
                            best_cid,
                            best_sim,
                            second_sim,
                            bool(asd_confirmed_cache.get(seg.id, False)),
                        )
                    )

                if best_cid and best_sim >= DEFAULT_SESSION_ANCHOR_MIN_FACE_SCORE:
                    is_active = len(obs_list) == 1 or (
                        f_obs.bbox != (0.0, 0.0, 0.0, 0.0)
                    )
                    if active_speaker_provider is not None:
                        is_active = asd_cache[seg.id]

                    if is_active:
                        deep_anchor_hits_by_cast.setdefault(best_cid, []).append(
                            (spk, seg, best_sim)
                        )
                        anchored_clean_dur[best_cid] = anchored_clean_dur.get(
                            best_cid, 0.0
                        ) + _seg_clean_dur(spk, seg)
                        if anchored_clean_dur[best_cid] >= DEFAULT_SESSION_ANCHOR_MIN_SPEECH_SEC:
                            anchored_ready_cast.add(best_cid)

                if target_face_cast_ids and anchored_ready_cast >= target_face_cast_ids:
                    early_exit_minute = round(max(0.0, ts) / 60.0, 2)
                    break

    if on_visual_phase_complete is not None:
        on_visual_phase_complete()

    frames_checked_by_speaker: dict[str, int] = {
        spk: len([frame_faces for frame_faces in speaker_frame_faces[spk] if frame_faces])
        for spk in speaker_ids
    }

    # Face-driven gender override:
    # 1. Strong cast face match overrides acoustic gender
    # 2. InsightFace / ASD visual gender voting overrides non-cast speaker:
    #    - requires >=4 frames (or >=2 strictly for confirmed_asd) with >=0.80 vote ratio
    #    - never flips high-confidence acoustic male (>=0.88) to female on non-ASD frames
    cast_gender_overridden: set[str] = set()
    for spk in speaker_ids:
        if (
            frames_checked_by_speaker[spk] == 0
            or speaker_face_source[spk] == "precomputed"
            or not cast_face_embs
        ):
            continue
        best_entry: VoiceBankEntry | None = None
        best_face_score = -1.0
        best_ratio = 0.0
        non_empty = [ff for ff in speaker_frame_faces[spk] if ff]
        for entry in cast_entries:
            cast_emb = cast_face_embs.get(entry.id)
            if cast_emb is None:
                continue
            sims = [
                max((float(np.dot(fv, cast_emb)) for fv in ff), default=0.0) for ff in non_empty
            ]
            hits = [s for s in sims if s >= face_sim_threshold]
            ratio = len(hits) / float(len(non_empty))
            score = (sum(hits) / float(len(hits))) if hits else (sum(sims) / float(len(sims)))
            if (
                ratio >= min_face_match_ratio
                and score >= max(face_sim_threshold, DEFAULT_FACE_GENDER_OVERRIDE_THRESHOLD)
                and score > best_face_score
            ):
                best_face_score = score
                best_entry = entry
                best_ratio = ratio
        if best_entry is not None and best_ratio >= min_face_match_ratio:
            cast_gender = _normalize_gender(best_entry.gender)
            if cast_gender in ("male", "female"):
                cast_gender_overridden.add(spk)
                if effective_genders[spk] != cast_gender:
                    effective_genders[spk] = cast_gender
                    cur_prof = effective_profiles[spk]
                    if cur_prof is not None:
                        effective_profiles[spk] = cur_prof.model_copy(
                            update={"gender": cast_gender, "detected_gender": cast_gender}
                        )
                    else:
                        effective_profiles[spk] = SpeakerProfile(
                            speaker_id=spk, gender=cast_gender, detected_gender=cast_gender
                        )

    for spk in speaker_ids:
        if spk in cast_gender_overridden:
            continue
        if speaker_face_source[spk] == "precomputed":
            continue
        is_confirmed_asd = speaker_face_source[spk] == "confirmed_asd"
        min_req_frames = (
            DEFAULT_FACE_GENDER_ASD_MIN_FRAMES
            if is_confirmed_asd
            else DEFAULT_FACE_GENDER_MIN_FRAMES
        )
        if frames_checked_by_speaker[spk] < min_req_frames:
            continue
        votes = [v for v in speaker_face_gender_votes[spk] if v in ("male", "female")]
        if len(votes) < min_req_frames:
            continue
        male_cnt = sum(1 for v in votes if v == "male")
        female_cnt = len(votes) - male_cnt
        top_gender, top_cnt = (
            ("male", male_cnt) if male_cnt >= female_cnt else ("female", female_cnt)
        )
        if (
            (top_cnt / float(len(votes))) >= DEFAULT_FACE_GENDER_VOTE_RATIO
            and effective_genders[spk] != top_gender
        ):
            if (
                not is_confirmed_asd
                and effective_genders[spk] == "male"
                and top_gender == "female"
                and _speaker_acoustic_gender_confidence(segments_by_speaker[spk], "male")
                >= DEFAULT_STRONG_MALE_ACOUSTIC_CONFIDENCE
            ):
                continue
            effective_genders[spk] = top_gender
            cur_prof = effective_profiles[spk]
            if cur_prof is not None:
                effective_profiles[spk] = cur_prof.model_copy(
                    update={"gender": top_gender, "detected_gender": top_gender}
                )
            else:
                effective_profiles[spk] = SpeakerProfile(
                    speaker_id=spk, gender=top_gender, detected_gender=top_gender
                )

    # Phase B: Voiceprint extraction (after visual models unloaded under strict_unload)
    eff_voiceprint_provider = voiceprint_provider
    if (
        eff_voiceprint_provider is None
        and voiceprint_provider_factory is not None
        and can_extract_voice
    ):
        eff_voiceprint_provider = voiceprint_provider_factory()

    with tempfile.TemporaryDirectory() as vp_tmp_str:
        vp_tmp = Path(vp_tmp_str)
        for spk_idx, spk in enumerate(speaker_ids):
            if precomputed_voiceprints is not None and spk in precomputed_voiceprints:
                speaker_voiceprints[spk] = l2_normalize(precomputed_voiceprints[spk])
            elif (
                eff_voiceprint_provider is not None
                and audio_path is not None
                and audio_path.exists()
                and bool(cast_voiceprints)
            ):
                clip_wav = vp_tmp / f"spk_{spk_idx:03d}.wav"
                if _build_speaker_audio_clip(
                    audio_path,
                    segments_by_speaker[spk],
                    clip_wav,
                    max_duration_sec=max_voice_sec,
                ):
                    speaker_voiceprints[spk] = l2_normalize(
                        eff_voiceprint_provider.extract_voiceprint(clip_wav)
                    )

    duration_by_speaker: dict[str, float] = {
        spk: sum(max(0.0, s.end - s.start) for s in segments_by_speaker[spk])
        for spk in speaker_ids
    }
    n_spk = len(speaker_ids)
    n_cast = len(cast_entries)
    weight_matrix = np.zeros((n_spk, n_cast), dtype=np.float64)
    eval_grid: list[list[_CandidateEval]] = []

    for r_idx, spk in enumerate(speaker_ids):
        row_evals: list[_CandidateEval] = []
        spk_profile = effective_profiles[spk]
        eff_gender = effective_genders[spk]
        is_large_residual = (
            spk.startswith("SPEAKER_")
            and speaker_face_source[spk] != "precomputed"
            and (
                len(segments_by_speaker[spk]) >= LARGE_RESIDUAL_MIN_SEGMENTS
                or duration_by_speaker[spk] >= LARGE_RESIDUAL_MIN_DURATION_SEC
            )
        )
        min_hits = LARGE_RESIDUAL_MIN_FACE_SEGMENTS if is_large_residual else 1
        for c_idx, entry in enumerate(cast_entries):
            ev = _evaluate_candidate(
                speaker_voiceprint=speaker_voiceprints[spk],
                speaker_frame_faces=speaker_frame_faces[spk],
                speaker_profile=spk_profile,
                effective_speaker_gender=eff_gender,
                entry=entry,
                entry_voiceprint=cast_voiceprints.get(entry.id),
                entry_face_emb=cast_face_embs.get(entry.id),
                voice_match_threshold=voice_match_threshold,
                face_sim_threshold=face_sim_threshold,
                min_face_match_ratio=min_face_match_ratio,
                min_combined_score=min_combined_score,
                is_solo_closeup_only=speaker_is_solo_closeup_only[spk],
                min_face_hits=min_hits,
                speaker_frame_seg_ids=speaker_frame_seg_ids[spk],
                face_asd_confirmed=(speaker_face_source[spk] == "confirmed_asd"),
            )
            row_evals.append(ev)
            if ev.eligible:
                # Tiny deterministic tie-breaker preserves stable ordering on exact ties.
                weight_matrix[r_idx, c_idx] = ev.signal.combined_score + (1e-9 * (n_cast - c_idx))
        eval_grid.append(row_evals)

    # Global Conflict Resolution:
    # 1. Preliminary non-face matrix (for conflict/eviction detection)
    prelim_non_face_weights = np.zeros((n_spk, n_cast), dtype=np.float64)
    face_priority_weights = np.zeros((n_spk, n_cast), dtype=np.float64)
    non_face_weights = np.zeros((n_spk, n_cast), dtype=np.float64)
    for r_idx in range(n_spk):
        for c_idx in range(n_cast):
            ev = eval_grid[r_idx][c_idx]
            if not ev.eligible:
                continue
            tie = 1e-9 * (n_cast - c_idx)
            is_face = ev.match_method in ("face", "face_context", "voice_face", "triple")
            if is_face:
                face_priority_weights[r_idx, c_idx] = ev.signal.combined_score + tie
            else:
                non_face_weights[r_idx, c_idx] = ev.signal.combined_score + tie
                prelim_non_face_weights[r_idx, c_idx] = ev.signal.combined_score + tie

    prelim_non_face_pairs = dict(solve_bipartite_assignment(prelim_non_face_weights))
    prelim_cast_to_spk = {
        cast_entries[c_idx].id: speaker_ids[r_idx]
        for r_idx, c_idx in prelim_non_face_pairs.items()
    }

    # Tier 1: Face-confirmed 1-to-1 assignment (strictly prioritizes face over non-face)
    face_pairs = dict(solve_bipartite_assignment(face_priority_weights))
    matched_pairs: dict[int, int] = dict(face_pairs)
    claimed_cast_indices: set[int] = set(face_pairs.values())
    reassignments_count = 0
    for r_idx, c_idx in face_pairs.items():
        cid = cast_entries[c_idx].id
        winner_spk = speaker_ids[r_idx]
        prev_non_face_spk = prelim_cast_to_spk.get(cid)
        if prev_non_face_spk is not None and prev_non_face_spk != winner_spk:
            reassignments_count += 1

    # Tier 2: Non-face 1-to-1 assignment on remaining unassigned speakers & unclaimed cast
    rem_non_face_weights = np.zeros((n_spk, n_cast), dtype=np.float64)
    for r_idx in range(n_spk):
        if r_idx in matched_pairs:
            continue
        for c_idx in range(n_cast):
            if c_idx in claimed_cast_indices:
                continue
            rem_non_face_weights[r_idx, c_idx] = non_face_weights[r_idx, c_idx]
    rem_pairs = dict(solve_bipartite_assignment(rem_non_face_weights))
    for r_idx, c_idx in rem_pairs.items():
        matched_pairs[r_idx] = c_idx
        claimed_cast_indices.add(c_idx)

    adjacent_speakers = _build_scene_adjacency_map(active_segments)

    assignments_by_speaker: dict[str, SpeakerVoiceAssignment] = {}
    assigned_entry_by_speaker: dict[str, str] = {}
    matched_cast_count = 0
    matched_by_voice_count = 0
    matched_by_face_count = 0
    matched_rumor_count = 0
    fallback_archetype_count = 0
    cast_scores: list[float] = []
    unmatched_speakers: list[str] = []

    for r_idx, spk in enumerate(speaker_ids):
        matched_c_idx = matched_pairs.get(r_idx)
        if matched_c_idx is not None and eval_grid[r_idx][matched_c_idx].eligible:
            entry = cast_entries[matched_c_idx]
            ev = eval_grid[r_idx][matched_c_idx]
            matched_cast_count += 1
            if ev.signal.voice_score >= voice_match_threshold:
                matched_by_voice_count += 1
            if ev.match_method in ("face", "face_context", "voice_face", "triple"):
                matched_by_face_count += 1
            if entry.is_rumor:
                matched_rumor_count += 1
            cast_scores.append(ev.signal.combined_score)
            assigned_entry_by_speaker[spk] = entry.id
            assignments_by_speaker[spk] = SpeakerVoiceAssignment(
                speaker_id=spk,
                voice_entry_id=entry.id,
                is_fallback_archetype=False,
                is_rumor=entry.is_rumor,
                match_method=ev.match_method,
                effective_gender=effective_genders[spk],
                signals=ev.signal,
            )
        else:
            unmatched_speakers.append(spk)

    def _ensure_speaker_voiceprint(spk_id: str) -> npt.NDArray[np.float32] | None:
        existing = speaker_voiceprints.get(spk_id)
        if existing is not None:
            return existing
        if eff_voiceprint_provider is None or audio_path is None or not audio_path.exists():
            return None
        with tempfile.TemporaryDirectory() as vp_tmp_dir:
            clip_wav = Path(vp_tmp_dir) / "anchor_clip.wav"
            if not _build_speaker_audio_clip(
                audio_path,
                segments_by_speaker[spk_id],
                clip_wav,
                max_duration_sec=max_voice_sec,
            ):
                return None
            try:
                vp = l2_normalize(eff_voiceprint_provider.extract_voiceprint(clip_wav))
            except Exception:
                return None
            speaker_voiceprints[spk_id] = vp
            return vp

    # Pass 1 (Anchor): build aggregated clean-audio session voiceprints for face-matched cast
    session_voice_anchors: dict[str, tuple[npt.NDArray[np.float32], VoiceBankEntry, float]] = {}
    if (
        deep_cast_anchoring
        and deep_anchor_hits_by_cast
        and eff_voiceprint_provider is not None
        and audio_path is not None
        and audio_path.exists()
    ):
        with tempfile.TemporaryDirectory() as anchor_tmp_dir:
            anchor_tmp = Path(anchor_tmp_dir)
            for cid, hit_items in deep_anchor_hits_by_cast.items():
                entry_obj = entry_by_id.get(cid)
                if entry_obj is None:
                    continue
                by_spk_segs: dict[str, list[TranscriptSegment]] = {}
                max_face_sim = 0.0
                for hit_spk, hit_seg, hit_sim in hit_items:
                    max_face_sim = max(max_face_sim, hit_sim)
                    by_spk_segs.setdefault(hit_spk, []).append(hit_seg)
                weighted_embs: list[tuple[float, npt.NDArray[np.float32]]] = []
                for h_idx, (h_spk, h_segs) in enumerate(by_spk_segs.items()):
                    clean_ivs = filter_non_overlapping_intervals(
                        active_segments, speaker_turns, h_spk
                    )
                    seg_iv_list: list[tuple[float, float]] = []
                    for h_seg in h_segs:
                        for c_st, c_en in clean_ivs:
                            ov_st = max(h_seg.start, c_st)
                            ov_en = min(h_seg.end, c_en)
                            if (ov_en - ov_st) >= 0.45:
                                seg_iv_list.append((ov_st, ov_en))
                    if not seg_iv_list:
                        continue
                    clip_wav = anchor_tmp / f"deep_anchor_{cid}_{h_idx}.wav"
                    if _build_speaker_audio_clip_from_intervals(
                        audio_path, seg_iv_list, clip_wav, max_duration_sec=30.0
                    ):
                        try:
                            vp = l2_normalize(eff_voiceprint_provider.extract_voiceprint(clip_wav))
                            dur_w = sum(en - st for st, en in seg_iv_list)
                            weighted_embs.append((max(0.5, dur_w), vp))
                        except Exception:
                            pass
                if weighted_embs:
                    agg = sum(
                        (w * vec for w, vec in weighted_embs),
                        start=np.zeros_like(weighted_embs[0][1]),
                    )
                    session_voice_anchors[cid] = (l2_normalize(agg), entry_obj, max_face_sim)

    for r_idx, spk in enumerate(speaker_ids):
        matched_c_idx = matched_pairs.get(r_idx)
        if matched_c_idx is None or not eval_grid[r_idx][matched_c_idx].eligible:
            continue
        entry = cast_entries[matched_c_idx]
        ev = eval_grid[r_idx][matched_c_idx]
        if (
            entry.id not in session_voice_anchors
            and ev.signal.face_score >= DEFAULT_SESSION_ANCHOR_MIN_FACE_SCORE
            and _is_gender_compatible(effective_genders[spk], _normalize_gender(entry.gender))
            and duration_by_speaker[spk] >= DEFAULT_SESSION_ANCHOR_MIN_SPEECH_SEC
            and speaker_face_source[spk] in (
                "precomputed",
                "confirmed_asd",
                "solo_closeup",
                "keyframe",
            )
        ):
            vp_anchor = _ensure_speaker_voiceprint(spk)
            if vp_anchor is not None:
                prev_anchor = session_voice_anchors.get(entry.id)
                if prev_anchor is None or ev.signal.face_score > prev_anchor[2]:
                    session_voice_anchors[entry.id] = (vp_anchor, entry, ev.signal.face_score)

    free_anchor_thresh = float(local_anchor_voice_threshold)
    multi_thresh = float(multi_cluster_voice_threshold)
    claimed_cast_ids: set[str] = set(assigned_entry_by_speaker.values())
    unmatched_anchor_top2: dict[str, tuple[float, float]] = {}

    # Tier 3:
    # - 3a: High-confidence direct face match (>=2 frames) to an already-claimed cast entry
    # - 3b-free: Unclaimed cast via local voiceprint anchor (>= free_anchor_thresh, margin >= 0.06)
    # - 3b-multi: Claimed cast via local voiceprint anchor (>= multi_thresh, margin >= 0.08)
    if unmatched_speakers:
        after_face_unmatched: list[str] = []
        for spk in unmatched_speakers:
            r_idx = speaker_ids.index(spk)
            spk_checked = frames_checked_by_speaker[spk]

            best_face_ev: tuple[float, VoiceBankEntry, _CandidateEval] | None = None
            if spk_checked >= 2:
                for c_idx, entry in enumerate(cast_entries):
                    ev = eval_grid[r_idx][c_idx]
                    if (
                        ev.eligible
                        and ev.signal.face_frames_checked >= 2
                        and ev.signal.face_score >= multi_thresh
                        and ev.signal.face_match_ratio >= min_face_match_ratio
                        and (best_face_ev is None or ev.signal.face_score > best_face_ev[0])
                    ):
                        best_face_ev = (ev.signal.face_score, entry, ev)
            if best_face_ev is not None:
                _fscore, best_entry, best_ev = best_face_ev
                matched_cast_count += 1
                matched_by_face_count += 1
                if best_entry.is_rumor:
                    matched_rumor_count += 1
                cast_scores.append(best_ev.signal.combined_score)
                assigned_entry_by_speaker[spk] = best_entry.id
                claimed_cast_ids.add(best_entry.id)
                assignments_by_speaker[spk] = SpeakerVoiceAssignment(
                    speaker_id=spk,
                    voice_entry_id=best_entry.id,
                    is_fallback_archetype=False,
                    is_rumor=best_entry.is_rumor,
                    match_method=best_ev.match_method,
                    effective_gender=effective_genders[spk],
                    signals=best_ev.signal,
                )
                continue
            after_face_unmatched.append(spk)

        scored_anchors_by_spk: dict[str, list[tuple[float, VoiceBankEntry]]] = {}
        if after_face_unmatched and session_voice_anchors:
            for spk in after_face_unmatched:
                eff_g = effective_genders[spk]
                vp_cand = _ensure_speaker_voiceprint(spk)
                if vp_cand is None:
                    continue
                scored_anchors_by_spk[spk] = sorted(
                    (
                        (float(np.dot(vp_cand, anchor_vp)), anchor_entry)
                        for anchor_vp, anchor_entry, _ in session_voice_anchors.values()
                        if _is_gender_compatible(eff_g, _normalize_gender(anchor_entry.gender))
                    ),
                    key=lambda item: (-item[0], item[1].id),
                )

        # 3b-free: assign unclaimed cast characters 1-to-1 (best similarity first)
        free_candidates: list[tuple[float, float, str, VoiceBankEntry]] = []
        for spk in after_face_unmatched:
            scored_anchors = scored_anchors_by_spk.get(spk)
            if not scored_anchors:
                continue
            best_sim, best_entry = scored_anchors[0]
            if best_entry.id in claimed_cast_ids:
                continue
            second_sim = scored_anchors[1][0] if len(scored_anchors) > 1 else 0.0
            margin_ok = (len(scored_anchors) <= 1) or (
                (best_sim - second_sim) >= DEFAULT_LOCAL_ANCHOR_MARGIN
            )
            if best_sim >= free_anchor_thresh and margin_ok:
                free_candidates.append((best_sim, second_sim, spk, best_entry))
        free_candidates.sort(key=lambda item: (-item[0], item[2], item[3].id))

        assigned_in_3b: set[str] = set()
        for best_sim, second_sim, spk, best_entry in free_candidates:
            if spk in assigned_in_3b or best_entry.id in claimed_cast_ids:
                continue
            spk_checked = frames_checked_by_speaker[spk]
            ctx_score = _compute_context_score(effective_profiles[spk], best_entry)
            combined = round(max(0.0, best_sim + ctx_score), 4)
            matched_cast_count += 1
            matched_by_voice_count += 1
            if best_entry.is_rumor:
                matched_rumor_count += 1
            cast_scores.append(combined)
            assigned_entry_by_speaker[spk] = best_entry.id
            claimed_cast_ids.add(best_entry.id)
            assigned_in_3b.add(spk)
            assignments_by_speaker[spk] = SpeakerVoiceAssignment(
                speaker_id=spk,
                voice_entry_id=best_entry.id,
                is_fallback_archetype=False,
                is_rumor=best_entry.is_rumor,
                match_method="session_voice_anchor",
                effective_gender=effective_genders[spk],
                signals=SpeakerMatchSignal(
                    voice_score=round(best_sim, 4),
                    face_frames_checked=spk_checked,
                    context_score=round(ctx_score, 4),
                    combined_score=combined,
                    anchor_top1_score=round(best_sim, 4),
                    anchor_top2_score=round(second_sim, 4),
                ),
            )

        # 3b-multi: assign already-claimed cast characters to extra clusters
        remaining_unmatched: list[str] = []
        for spk in after_face_unmatched:
            if spk in assigned_in_3b:
                continue
            spk_checked = frames_checked_by_speaker[spk]
            scored_anchors = scored_anchors_by_spk.get(spk)
            if scored_anchors:
                best_sim, best_entry = scored_anchors[0]
                second_sim = scored_anchors[1][0] if len(scored_anchors) > 1 else 0.0
                margin_ok = (len(scored_anchors) <= 1) or (
                    (best_sim - second_sim) >= DEFAULT_MULTI_CLUSTER_MARGIN
                )
                if best_sim >= multi_thresh and margin_ok:
                    ctx_score = _compute_context_score(effective_profiles[spk], best_entry)
                    combined = round(max(0.0, best_sim + ctx_score), 4)
                    matched_cast_count += 1
                    matched_by_voice_count += 1
                    if best_entry.is_rumor:
                        matched_rumor_count += 1
                    cast_scores.append(combined)
                    assigned_entry_by_speaker[spk] = best_entry.id
                    assignments_by_speaker[spk] = SpeakerVoiceAssignment(
                        speaker_id=spk,
                        voice_entry_id=best_entry.id,
                        is_fallback_archetype=False,
                        is_rumor=best_entry.is_rumor,
                        match_method="session_voice_anchor",
                        effective_gender=effective_genders[spk],
                        signals=SpeakerMatchSignal(
                            voice_score=round(best_sim, 4),
                            face_frames_checked=spk_checked,
                            context_score=round(ctx_score, 4),
                            combined_score=combined,
                            anchor_top1_score=round(best_sim, 4),
                            anchor_top2_score=round(second_sim, 4),
                        ),
                    )
                    continue
                unmatched_anchor_top2[spk] = (round(best_sim, 4), round(second_sim, 4))
            remaining_unmatched.append(spk)
        unmatched_speakers = remaining_unmatched

    usage_counts: dict[str, int] = {}
    # Prioritize speakers with the longest total speech duration so main roles get unique voices.
    for spk in sorted(unmatched_speakers, key=lambda s: (-duration_by_speaker[s], s)):
        spk_checked = frames_checked_by_speaker[spk]
        neighbor_entries = {
            assigned_entry_by_speaker[nb]
            for nb in adjacent_speakers.get(spk, ())
            if nb in assigned_entry_by_speaker
        }
        archetype, pitch_semitones = _select_archetype_fallback(
            effective_profiles[spk],
            archetypes,
            usage_counts,
            effective_gender=effective_genders[spk],
            neighbor_entry_ids=neighbor_entries,
            speaker_f0_hz=speaker_f0_hz.get(spk),
        )
        top1_top2 = unmatched_anchor_top2.get(spk)
        anchor_sig_kw: dict[str, float] = (
            {"anchor_top1_score": top1_top2[0], "anchor_top2_score": top1_top2[1]}
            if top1_top2 is not None
            else {}
        )
        if archetype is not None:
            fallback_archetype_count += 1
            assigned_entry_by_speaker[spk] = archetype.id
            assignments_by_speaker[spk] = SpeakerVoiceAssignment(
                speaker_id=spk,
                voice_entry_id=archetype.id,
                is_fallback_archetype=True,
                is_rumor=archetype.is_rumor,
                match_method="archetype_fallback",
                effective_gender=effective_genders[spk],
                pitch_semitones=pitch_semitones,
                signals=SpeakerMatchSignal(face_frames_checked=spk_checked, **anchor_sig_kw),
            )
        else:
            assignments_by_speaker[spk] = SpeakerVoiceAssignment(
                speaker_id=spk,
                voice_entry_id=None,
                is_fallback_archetype=False,
                is_rumor=False,
                match_method="unmatched",
                effective_gender=effective_genders[spk],
                signals=SpeakerMatchSignal(face_frames_checked=spk_checked, **anchor_sig_kw),
            )

    assignments = [assignments_by_speaker[spk] for spk in speaker_ids]

    auto_line_overrides: dict[str, str] = {}
    if deep_cast_anchoring and cast_face_embs:
        fallback_speakers = {
            spk
            for spk, assignment in assignments_by_speaker.items()
            if assignment.is_fallback_archetype or assignment.match_method == "archetype_fallback"
        }
        for seg in active_segments:
            if seg.speaker not in fallback_speakers:
                continue
            seen_casts = seg_detected_cast_ids.get(seg.id, set())
            if len(seen_casts) != 1:
                continue
            only_cid = next(iter(seen_casts))
            dom_hits = [h for h in seg_dominant_cast_hits.get(seg.id, ()) if h[0] == only_cid]
            if not dom_hits:
                continue
            best_hit = max(dom_hits, key=lambda h: h[1])
            best_sim = best_hit[1]
            second_sim = best_hit[2]
            margin_ok = len(cast_face_embs) <= 1 or (
                (best_sim - second_sim) >= DEFAULT_LINE_OVERRIDE_CAST_MARGIN
            )
            if not margin_ok:
                continue
            has_confirmed_asd = any(h[3] for h in dom_hits)
            if best_sim >= DEFAULT_LINE_OVERRIDE_FACE_MIN_SCORE or (
                has_confirmed_asd and best_sim >= DEFAULT_LINE_OVERRIDE_ASD_FACE_MIN_SCORE
            ):
                auto_line_overrides[str(seg.id)] = only_cid

    mean_score = round(sum(cast_scores) / len(cast_scores), 4) if cast_scores else 0.0
    return VoiceMatchResult(
        speaker_voice_map_path="speaker_voice_map.json",
        assignments=assignments,
        line_voice_overrides=auto_line_overrides,
        total_speakers=len(speaker_ids),
        matched_cast_count=matched_cast_count,
        matched_by_voice_count=matched_by_voice_count,
        matched_by_face_count=matched_by_face_count,
        matched_rumor_count=matched_rumor_count,
        fallback_archetype_count=fallback_archetype_count,
        mean_match_score=mean_score,
        deep_cast_anchoring_enabled=deep_cast_anchoring,
        anchored_cast_count=len(session_voice_anchors),
        reassignments_count=reassignments_count,
        early_exit_minute=early_exit_minute,
        frames_scanned_total=frames_scanned_total,
    )
