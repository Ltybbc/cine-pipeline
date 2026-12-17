"""Dynamic audiovisual cast enrollment (`CHAR_01`, `CHAR_02`, ...) for S03 & S04c."""

from __future__ import annotations

import json
import os
import tempfile
import wave
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from cine_pipeline.io_utils import atomic_write_text as _atomic_write_text
from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider
from cine_pipeline.providers.embeddings import BaseVoiceprintProvider, l2_normalize
from cine_pipeline.schemas import PipelineStage, SegmentStatus, TranscriptSegment

DEFAULT_FACE_COS_THRESHOLD = 0.38
DEFAULT_VOICE_COS_THRESHOLD = 0.42
DEFAULT_POST_MERGE_VOICE_THRESHOLD = 0.45
DEFAULT_POST_MERGE_COMBINED_VOICE_THRESHOLD = 0.32
DEFAULT_POST_MERGE_RESIDUAL_VOICE_THRESHOLD = 0.36
DEFAULT_MIN_ASD_ACTIVE_SCORE = 0.45
DEFAULT_MIN_LIP_MOTION_SCORE = 0.024
DEFAULT_MIN_SEGMENT_SEC_FOR_CAST = 0.40
DEFAULT_OFFSCREEN_MARGIN = 0.04
DEFAULT_INERTIA_MAX_GAP_SEC = 3.0
DEFAULT_INERTIA_MIN_VOICE_COS = 0.30
DEFAULT_MIN_SEGMENT_SEC_FOR_VOICE_GUARD = 0.45
DEFAULT_OFFSCREEN_CLUSTER_MIN_SEG_VOICE_COS = 0.32
DEFAULT_MIN_CHAR_SEGMENTS = 2
DEFAULT_MIN_CHAR_TOTAL_DUR_SEC = 2.8
DEFAULT_MICRO_CHAR_MERGE_VOICE_THRESHOLD = 0.36
DEFAULT_MICRO_CHAR_DISTINCT_VOICE_MAX_COS = 0.25


@dataclass(frozen=True)
class DynamicCastConfig:
    """Configurable similarity and activity thresholds for audiovisual cast enrollment."""

    face_cos_threshold: float = DEFAULT_FACE_COS_THRESHOLD
    voice_cos_threshold: float = DEFAULT_VOICE_COS_THRESHOLD
    post_merge_voice_threshold: float = DEFAULT_POST_MERGE_VOICE_THRESHOLD
    post_merge_combined_voice_threshold: float = DEFAULT_POST_MERGE_COMBINED_VOICE_THRESHOLD
    post_merge_residual_voice_threshold: float = DEFAULT_POST_MERGE_RESIDUAL_VOICE_THRESHOLD
    min_asd_active_score: float = DEFAULT_MIN_ASD_ACTIVE_SCORE
    min_lip_motion_score: float = DEFAULT_MIN_LIP_MOTION_SCORE
    min_segment_sec: float = DEFAULT_MIN_SEGMENT_SEC_FOR_CAST
    offscreen_margin: float = DEFAULT_OFFSCREEN_MARGIN
    inertia_max_gap_sec: float = DEFAULT_INERTIA_MAX_GAP_SEC
    inertia_min_voice_cos: float = DEFAULT_INERTIA_MIN_VOICE_COS
    min_segment_sec_for_voice_guard: float = DEFAULT_MIN_SEGMENT_SEC_FOR_VOICE_GUARD
    offscreen_cluster_min_seg_voice_cos: float = DEFAULT_OFFSCREEN_CLUSTER_MIN_SEG_VOICE_COS
    min_char_segments: int = DEFAULT_MIN_CHAR_SEGMENTS
    min_char_total_dur_sec: float = DEFAULT_MIN_CHAR_TOTAL_DUR_SEC
    micro_char_merge_voice_threshold: float = DEFAULT_MICRO_CHAR_MERGE_VOICE_THRESHOLD
    micro_char_distinct_voice_max_cos: float = DEFAULT_MICRO_CHAR_DISTINCT_VOICE_MAX_COS


@dataclass
class DynamicCharacterProfile:
    """In-job audiovisual profile for a single dynamically enrolled character (`CHAR_xx`)."""

    char_id: str
    face_embeddings: list[npt.NDArray[np.float32]] = field(default_factory=list)
    voice_embeddings: list[npt.NDArray[np.float32]] = field(default_factory=list)
    visual_gender_votes: dict[str, float] = field(
        default_factory=lambda: {"male": 0.0, "female": 0.0}
    )
    visual_gender_dur_totals: dict[str, float] = field(
        default_factory=lambda: {"male": 0.0, "female": 0.0}
    )
    on_screen_seg_ids: list[int] = field(default_factory=list)
    off_screen_seg_ids: list[int] = field(default_factory=list)

    @property
    def face_centroid(self) -> npt.NDArray[np.float32]:
        """Return L2-normalized mean ArcFace embedding for this character."""
        return l2_normalize(np.mean(self.face_embeddings, axis=0))

    @property
    def voice_centroid(self) -> npt.NDArray[np.float32] | None:
        """Return L2-normalized mean WeSpeaker voiceprint if available, else `None`."""
        if not self.voice_embeddings:
            return None
        return l2_normalize(np.mean(self.voice_embeddings, axis=0))

    def resolved_visual_gender(self) -> tuple[str, float]:
        """Return `(gender, confidence)` aggregated across all on-screen detections."""
        male_w = float(self.visual_gender_votes.get("male", 0.0))
        female_w = float(self.visual_gender_votes.get("female", 0.0))
        total = male_w + female_w
        if total <= 0.0:
            return ("unknown", 0.0)
        if male_w >= female_w:
            winner = "male"
            winner_w = male_w
        else:
            winner = "female"
            winner_w = female_w
        vote_share = winner_w / total
        winner_dur = float(self.visual_gender_dur_totals.get(winner, 0.0))
        if winner_dur > 0.0:
            mean_conf = min(1.0, winner_w / winner_dur)
            conf = min(0.95, vote_share * mean_conf)
        else:
            conf = min(0.95, vote_share)
        return (winner, round(conf, 4))


@dataclass
class DynamicCastResult:
    """Output of dynamic audiovisual cast enrollment with Zero-Spoiler telemetry."""

    segments: list[TranscriptSegment]
    visual_gender_by_seg_id: dict[int, tuple[str, float]]
    profiles: dict[str, DynamicCharacterProfile]
    enrolled_characters: int
    on_screen_segments: int
    off_screen_voice_matched_segments: int
    diarizen_fallback_segments: int
    config: DynamicCastConfig
    post_merged_profiles: int = 0
    post_merged_clusters: int = 0
    pruned_micro_profiles: int = 0
    on_screen_count_by_speaker: dict[str, int] = field(default_factory=dict)


def is_confirmed_active_speaker(
    obs: ActiveSpeakerObservation | None,
    cfg: DynamicCastConfig,
) -> bool:
    """Return True when *obs* confirms an on-screen active speaking face."""
    if obs is None or obs.active_face_embedding is None:
        return False
    if obs.backend == "insightface_lip_fallback":
        if obs.track_frames == 1:
            return False
        if obs.lip_motion_score > 0.0:
            return (
                obs.lip_motion_score >= cfg.min_lip_motion_score
                and obs.active_score >= cfg.min_asd_active_score
            )
        if obs.track_frames > 0:
            return False
        return obs.active_score >= 0.75
    return obs.active_score >= cfg.min_asd_active_score


def _slice_wav_for_voiceprint(
    wav_path: Path,
    start_sec: float,
    end_sec: float,
    out_path: Path,
    *,
    max_duration_sec: float = 12.0,
) -> bool:
    """Slice `[start_sec, end_sec]` (capped at *max_duration_sec*) into *out_path*."""
    if not wav_path.exists() or end_sec <= start_sec:
        return False
    try:
        with wave.open(str(wav_path), "rb") as src:
            params = src.getparams()
            sr = params.framerate
            nframes = params.nframes
            if sr <= 0 or nframes <= 0:
                return False
            total_dur = float(nframes) / float(sr)
            st = max(0.0, min(float(start_sec), total_dur))
            en = max(st, min(float(end_sec), total_dur, st + max_duration_sec))
            start_frame = int(round(st * sr))
            end_frame = int(round(en * sr))
            count = max(0, min(end_frame, nframes) - start_frame)
            if count < int(0.2 * sr):
                return False
            src.setpos(start_frame)
            raw = src.readframes(count)
    except (wave.Error, OSError, EOFError, ValueError):
        return False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as dst:
        dst.setnchannels(params.nchannels)
        dst.setsampwidth(params.sampwidth)
        dst.setframerate(sr)
        dst.writeframes(raw)
    return True


def _extract_segment_voiceprint(
    voiceprint_provider: BaseVoiceprintProvider,
    audio_path: Path,
    start_sec: float,
    end_sec: float,
    tmp_wav: Path,
) -> npt.NDArray[np.float32] | None:
    if not _slice_wav_for_voiceprint(audio_path, start_sec, end_sec, tmp_wav):
        return None
    try:
        vec = voiceprint_provider.extract_voiceprint(tmp_wav)
        return l2_normalize(vec)
    except Exception:
        return None


def _genders_conflict(
    g1: tuple[str, float],
    g2: tuple[str, float],
    *,
    min_conf: float = 0.70,
) -> bool:
    """Return True when two confident visual gender estimates disagree (`male` vs `female`)."""
    l1, c1 = g1
    l2, c2 = g2
    return (
        l1 in ("male", "female")
        and l2 in ("male", "female")
        and l1 != l2
        and c1 >= min_conf
        and c2 >= min_conf
    )


def _build_cluster_voiceprint(
    voiceprint_provider: BaseVoiceprintProvider,
    audio_path: Path,
    segs: Sequence[TranscriptSegment],
    out_wav: Path,
    *,
    max_duration_sec: float = 12.0,
) -> npt.NDArray[np.float32] | None:
    """Concatenate active slices of *segs* (longest first) and extract a pooled voiceprint."""
    if not audio_path.exists():
        return None
    ordered = sorted(
        (s for s in segs if (s.end - s.start) >= 0.20),
        key=lambda s: (-(s.end - s.start), s.start, s.id),
    )
    if not ordered:
        return None
    try:
        with wave.open(str(audio_path), "rb") as src:
            params = src.getparams()
            sr = params.framerate
            nframes = params.nframes
            if sr <= 0 or nframes <= 0:
                return None
            total_dur = float(nframes) / float(sr)
            collected: list[bytes] = []
            acc = 0.0
            for seg in ordered:
                if acc >= max_duration_sec:
                    break
                st = max(0.0, min(float(seg.start), total_dur))
                en = max(st, min(float(seg.end), total_dur))
                rem = max_duration_sec - acc
                if (en - st) > rem:
                    en = st + rem
                sf = int(round(st * sr))
                ef = int(round(en * sr))
                cnt = max(0, min(ef, nframes) - sf)
                if cnt <= 0:
                    continue
                src.setpos(sf)
                collected.append(src.readframes(cnt))
                acc += float(cnt) / float(sr)
        if not collected or acc < 0.30:
            return None
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as dst:
            dst.setnchannels(params.nchannels)
            dst.setsampwidth(params.sampwidth)
            dst.setframerate(params.framerate)
            dst.writeframes(b"".join(collected))
        vec = voiceprint_provider.extract_voiceprint(out_wav)
        return l2_normalize(vec)
    except Exception:
        return None


def _profile_total_count(prof: DynamicCharacterProfile) -> int:
    return len(prof.on_screen_seg_ids) + len(prof.off_screen_seg_ids)


def post_merge_dynamic_profiles(
    profiles: dict[str, DynamicCharacterProfile],
    assigned_speaker: dict[int, str],
    cfg: DynamicCastConfig,
) -> tuple[dict[str, DynamicCharacterProfile], dict[int, str], int]:
    """Iteratively merge fragmented `CHAR_xx` profiles by WeSpeaker & audiovisual similarity."""
    if len(profiles) <= 1:
        return profiles, assigned_speaker, 0

    merged_count = 0
    working = dict(profiles)
    updated_assign = dict(assigned_speaker)

    while len(working) > 1:
        char_ids = sorted(working.keys())
        best_pair: tuple[str, str] | None = None
        best_score = -1.0

        for idx, cid_a in enumerate(char_ids):
            prof_a = working[cid_a]
            vc_a = prof_a.voice_centroid
            fc_a = prof_a.face_centroid
            vg_a = prof_a.resolved_visual_gender()
            for cid_b in char_ids[idx + 1 :]:
                prof_b = working[cid_b]
                if _genders_conflict(vg_a, prof_b.resolved_visual_gender()):
                    continue
                vc_b = prof_b.voice_centroid
                if vc_a is None or vc_b is None:
                    # In face-only mode, preserve explicit face_cos_threshold.
                    continue

                voice_sim = float(np.dot(vc_a, vc_b))
                face_sim = float(np.dot(fc_a, prof_b.face_centroid))

                is_short = (
                    (_profile_total_count(prof_a) <= 2 and len(prof_a.on_screen_seg_ids) <= 1)
                    or (_profile_total_count(prof_b) <= 2 and len(prof_b.on_screen_seg_ids) <= 1)
                )
                if face_sim < 0.20:
                    can_merge = voice_sim >= max(0.55, cfg.post_merge_voice_threshold + 0.10)
                elif is_short:
                    can_merge = voice_sim >= max(0.36, cfg.post_merge_voice_threshold - 0.09) or (
                        face_sim >= max(0.33, cfg.face_cos_threshold - 0.05)
                        and voice_sim >= 0.25
                    )
                else:
                    can_merge = voice_sim >= cfg.post_merge_voice_threshold or (
                        face_sim >= max(0.30, cfg.face_cos_threshold - 0.08)
                        and voice_sim >= cfg.post_merge_combined_voice_threshold
                    )
                if not can_merge:
                    continue

                pair_score = voice_sim + 0.25 * max(0.0, face_sim)
                if pair_score > best_score:
                    best_score = pair_score
                    best_pair = (cid_a, cid_b)

        if best_pair is None:
            break

        cid_a, cid_b = best_pair
        prof_a, prof_b = working[cid_a], working[cid_b]
        count_a, count_b = _profile_total_count(prof_a), _profile_total_count(prof_b)
        if count_b > count_a:
            keep_id, drop_id = cid_b, cid_a
        else:
            keep_id, drop_id = cid_a, cid_b

        keep_prof = working[keep_id]
        drop_prof = working.pop(drop_id)
        keep_prof.face_embeddings.extend(drop_prof.face_embeddings)
        keep_prof.voice_embeddings.extend(drop_prof.voice_embeddings)
        keep_prof.on_screen_seg_ids.extend(drop_prof.on_screen_seg_ids)
        keep_prof.off_screen_seg_ids.extend(drop_prof.off_screen_seg_ids)
        for g_lbl in ("male", "female"):
            keep_prof.visual_gender_votes[g_lbl] = keep_prof.visual_gender_votes.get(
                g_lbl, 0.0
            ) + drop_prof.visual_gender_votes.get(g_lbl, 0.0)
            keep_prof.visual_gender_dur_totals[g_lbl] = keep_prof.visual_gender_dur_totals.get(
                g_lbl, 0.0
            ) + drop_prof.visual_gender_dur_totals.get(g_lbl, 0.0)
        for seg_id, spk in list(updated_assign.items()):
            if spk == drop_id:
                updated_assign[seg_id] = keep_id
        merged_count += 1

    if merged_count == 0:
        return working, updated_assign, 0

    # Compact renumbering in deterministic order of earliest appearance
    ordered_profs = sorted(
        working.values(),
        key=lambda p: (
            min((*p.on_screen_seg_ids, *p.off_screen_seg_ids), default=0),
            p.char_id,
        ),
    )
    renumbered: dict[str, DynamicCharacterProfile] = {}
    id_remap: dict[str, str] = {}
    for idx, prof in enumerate(ordered_profs, start=1):
        new_id = f"CHAR_{idx:02d}"
        id_remap[prof.char_id] = new_id
        prof.char_id = new_id
        renumbered[new_id] = prof

    for seg_id, spk in list(updated_assign.items()):
        if spk in id_remap:
            updated_assign[seg_id] = id_remap[spk]

    return renumbered, updated_assign, merged_count


def prune_micro_dynamic_profiles(
    profiles: dict[str, DynamicCharacterProfile],
    assigned_speaker: dict[int, str],
    active_segments: Sequence[TranscriptSegment],
    residual_by_spk: dict[str, list[TranscriptSegment]],
    cluster_voiceprints: dict[str, npt.NDArray[np.float32]],
    cluster_visual_genders: dict[str, tuple[str, float]],
    seg_voiceprints: dict[int, npt.NDArray[np.float32]],
    cfg: DynamicCastConfig,
) -> tuple[dict[str, DynamicCharacterProfile], dict[int, str], int]:
    """Merge or dissolve single-line micro `CHAR_xx` profiles lacking strong distinctness."""
    if not profiles:
        return profiles, assigned_speaker, 0

    seg_by_id = {s.id: s for s in active_segments}

    def _profile_dur(prof: DynamicCharacterProfile) -> float:
        total = 0.0
        for sid in (*prof.on_screen_seg_ids, *prof.off_screen_seg_ids):
            seg = seg_by_id.get(sid)
            if seg is not None:
                total += max(0.0, seg.end - seg.start)
        return total

    def _is_micro(prof: DynamicCharacterProfile) -> bool:
        return (
            _profile_total_count(prof) < cfg.min_char_segments
            and _profile_dur(prof) < cfg.min_char_total_dur_sec
        )

    working = dict(profiles)
    updated_assign = dict(assigned_speaker)
    pruned_count = 0

    for cid in sorted(list(working.keys())):
        prof = working.get(cid)
        if prof is None or not _is_micro(prof):
            continue
        vc = prof.voice_centroid
        if vc is None:
            continue
        vg = prof.resolved_visual_gender()

        # 1. Soft merge into nearest compatible established CHAR_yy
        best_target: str | None = None
        best_sim = -1.0
        for other_id, other_prof in sorted(working.items()):
            if other_id == cid or _is_micro(other_prof):
                continue
            if _genders_conflict(vg, other_prof.resolved_visual_gender()):
                continue
            other_vc = other_prof.voice_centroid
            if other_vc is None:
                continue
            sim = float(np.dot(vc, other_vc))
            if sim >= cfg.micro_char_merge_voice_threshold and sim > best_sim:
                best_sim = sim
                best_target = other_id

        if best_target is not None:
            keep_prof = working[best_target]
            drop_prof = working.pop(cid)
            if float(np.dot(drop_prof.face_centroid, keep_prof.face_centroid)) >= 0.20:
                keep_prof.face_embeddings.extend(drop_prof.face_embeddings)
            keep_prof.voice_embeddings.extend(drop_prof.voice_embeddings)
            keep_prof.on_screen_seg_ids.extend(drop_prof.on_screen_seg_ids)
            keep_prof.off_screen_seg_ids.extend(drop_prof.off_screen_seg_ids)
            for g_lbl in ("male", "female"):
                keep_prof.visual_gender_votes[g_lbl] = keep_prof.visual_gender_votes.get(
                    g_lbl, 0.0
                ) + drop_prof.visual_gender_votes.get(g_lbl, 0.0)
                keep_prof.visual_gender_dur_totals[g_lbl] = keep_prof.visual_gender_dur_totals.get(
                    g_lbl, 0.0
                ) + drop_prof.visual_gender_dur_totals.get(g_lbl, 0.0)
            for sid in (*drop_prof.on_screen_seg_ids, *drop_prof.off_screen_seg_ids):
                updated_assign[sid] = best_target
            pruned_count += 1
            continue

        # 2. Check if there is strong confirmation that this micro profile is truly distinct
        comparable_sims: list[float] = []
        for other_id, other_prof in working.items():
            if other_id == cid:
                continue
            if _genders_conflict(vg, other_prof.resolved_visual_gender()):
                continue
            other_vc = other_prof.voice_centroid
            if other_vc is not None:
                comparable_sims.append(float(np.dot(vc, other_vc)))

        seg_ids = [*prof.on_screen_seg_ids, *prof.off_screen_seg_ids]
        for sid in seg_ids:
            seg_obj = seg_by_id.get(sid)
            if seg_obj is None:
                continue
            cl_vp = cluster_voiceprints.get(seg_obj.speaker)
            if cl_vp is not None and not _genders_conflict(
                vg, cluster_visual_genders.get(seg_obj.speaker, ("unknown", 0.0))
            ):
                comparable_sims.append(float(np.dot(vc, cl_vp)))

        is_strongly_distinct = (
            not comparable_sims or max(comparable_sims) < cfg.micro_char_distinct_voice_max_cos
        )
        if is_strongly_distinct:
            continue

        # Dissolve unconfirmed micro-CHAR_xx back to its original DiariZen cluster
        working.pop(cid, None)
        for sid in seg_ids:
            updated_assign.pop(sid, None)
            seg_obj = seg_by_id.get(sid)
            if seg_obj is not None:
                bucket = residual_by_spk.setdefault(seg_obj.speaker, [])
                if all(existing.id != seg_obj.id for existing in bucket):
                    bucket.append(seg_obj)
                if seg_obj.speaker not in cluster_voiceprints:
                    vps = [
                        seg_voiceprints[s.id]
                        for s in bucket
                        if s.id in seg_voiceprints
                    ]
                    if vps:
                        cluster_voiceprints[seg_obj.speaker] = l2_normalize(np.mean(vps, axis=0))
        pruned_count += 1

    if pruned_count == 0:
        return working, updated_assign, 0

    ordered_profs = sorted(
        working.values(),
        key=lambda p: (
            min((*p.on_screen_seg_ids, *p.off_screen_seg_ids), default=0),
            p.char_id,
        ),
    )
    renumbered: dict[str, DynamicCharacterProfile] = {}
    id_remap: dict[str, str] = {}
    for idx, prof in enumerate(ordered_profs, start=1):
        new_id = f"CHAR_{idx:02d}"
        id_remap[prof.char_id] = new_id
        prof.char_id = new_id
        renumbered[new_id] = prof

    for sid, spk in list(updated_assign.items()):
        if spk in id_remap:
            updated_assign[sid] = id_remap[spk]

    return renumbered, updated_assign, pruned_count


def enroll_dynamic_audiovisual_cast(
    segments: Sequence[TranscriptSegment],
    *,
    video_path: Path,
    audio_path: Path,
    asd_provider: BaseActiveSpeakerProvider,
    voiceprint_provider: BaseVoiceprintProvider | None = None,
    config: DynamicCastConfig | None = None,
    tmp_dir: Path | None = None,
) -> DynamicCastResult:
    """Enroll on-screen speakers (`CHAR_01`, ...) via ASD+ArcFace+WeSpeaker & match off-screen."""
    cfg = config or DynamicCastConfig()
    profiles: dict[str, DynamicCharacterProfile] = {}
    assigned_speaker: dict[int, str] = {}
    observations_by_seg_id: dict[int, ActiveSpeakerObservation] = {}
    seg_voiceprints: dict[int, npt.NDArray[np.float32]] = {}
    on_screen_count = 0
    off_screen_matched = 0
    diarizen_fallback = 0
    post_merged_profiles = 0
    post_merged_clusters = 0
    pruned_micro_profiles = 0

    active_segments = [
        seg
        for seg in segments
        if seg.status != SegmentStatus.DROPPED_HALLUCINATION and seg.text.strip()
    ]

    with tempfile.TemporaryDirectory(
        prefix="cine_dyncast_",
        dir=str(tmp_dir) if tmp_dir is not None else None,
    ) as work_tmp_str:
        work_tmp = Path(work_tmp_str)

        # Phase A: On-screen active speaker enrollment (face + visual gender + voiceprint)
        for seg in active_segments:
            if (seg.end - seg.start) < cfg.min_segment_sec:
                continue
            try:
                obs = asd_provider.analyze_segment(
                    video_path,
                    seg.start,
                    seg.end,
                    audio_path=audio_path,
                )
            except Exception:
                obs = None
            if obs is not None:
                observations_by_seg_id[seg.id] = obs

            if not is_confirmed_active_speaker(obs, cfg):
                continue
            assert obs is not None and obs.active_face_embedding is not None

            try:
                face_emb = l2_normalize(obs.active_face_embedding)
            except ValueError:
                continue

            v_emb: npt.NDArray[np.float32] | None = None
            if voiceprint_provider is not None:
                vp_wav = work_tmp / f"on_{seg.id:05d}.wav"
                v_emb = _extract_segment_voiceprint(
                    voiceprint_provider, audio_path, seg.start, seg.end, vp_wav
                )
                if v_emb is not None:
                    seg_voiceprints[seg.id] = v_emb

            obs_gender = (obs.visual_gender, float(obs.visual_gender_confidence))

            best_char_id: str | None = None
            best_face_sim = -1.0
            best_av_char_id: str | None = None
            best_av_score = -1.0

            for char_id, prof in profiles.items():
                face_sim = float(np.dot(face_emb, prof.face_centroid))
                if face_sim > best_face_sim:
                    best_face_sim = face_sim
                    best_char_id = char_id

                vc = prof.voice_centroid
                if (
                    v_emb is not None
                    and vc is not None
                    and face_sim >= max(0.28, cfg.face_cos_threshold - 0.08)
                    and not _genders_conflict(obs_gender, prof.resolved_visual_gender())
                ):
                    voice_sim = float(np.dot(v_emb, vc))
                    if voice_sim >= cfg.post_merge_voice_threshold:
                        av_score = face_sim + voice_sim
                        if av_score > best_av_score:
                            best_av_score = av_score
                            best_av_char_id = char_id

            if best_char_id is not None and best_face_sim >= cfg.face_cos_threshold:
                profile = profiles[best_char_id]
            elif best_av_char_id is not None:
                profile = profiles[best_av_char_id]
            else:
                new_id = f"CHAR_{len(profiles) + 1:02d}"
                profile = DynamicCharacterProfile(char_id=new_id)
                profiles[new_id] = profile

            profile.face_embeddings.append(face_emb)
            profile.on_screen_seg_ids.append(seg.id)
            if obs.visual_gender in ("male", "female") and obs.visual_gender_confidence > 0.0:
                dur_w = max(0.5, seg.end - seg.start)
                weight = float(obs.visual_gender_confidence) * dur_w
                profile.visual_gender_votes[obs.visual_gender] = (
                    profile.visual_gender_votes.get(obs.visual_gender, 0.0) + weight
                )
                profile.visual_gender_dur_totals[obs.visual_gender] = (
                    profile.visual_gender_dur_totals.get(obs.visual_gender, 0.0) + dur_w
                )
            if v_emb is not None:
                profile.voice_embeddings.append(v_emb)

            assigned_speaker[seg.id] = profile.char_id
            on_screen_count += 1

        # Phase B: Off-screen segments matched via WeSpeaker against enrolled CHAR_xx profiles
        voice_centroids: dict[str, npt.NDArray[np.float32]] = {}
        for char_id, prof in profiles.items():
            vc = prof.voice_centroid
            if vc is not None:
                voice_centroids[char_id] = vc

        for seg in active_segments:
            if seg.id in assigned_speaker:
                continue
            if (
                voiceprint_provider is not None
                and voice_centroids
                and (seg.end - seg.start) >= cfg.min_segment_sec
            ):
                vp_wav = work_tmp / f"off_{seg.id:05d}.wav"
                v_emb = _extract_segment_voiceprint(
                    voiceprint_provider, audio_path, seg.start, seg.end, vp_wav
                )
                if v_emb is not None:
                    seg_voiceprints[seg.id] = v_emb
                    scored = sorted(
                        (
                            (float(np.dot(v_emb, centroid)), char_id)
                            for char_id, centroid in voice_centroids.items()
                        ),
                        key=lambda item: (-item[0], item[1]),
                    )
                    if scored:
                        best_sim, best_cid = scored[0]
                        second_sim = scored[1][0] if len(scored) > 1 else -1.0
                        margin_ok = (
                            len(scored) == 1 or (best_sim - second_sim) >= cfg.offscreen_margin
                        )
                        if best_sim >= cfg.voice_cos_threshold and margin_ok:
                            assigned_speaker[seg.id] = best_cid
                            profiles[best_cid].off_screen_seg_ids.append(seg.id)
                            off_screen_matched += 1
                            continue
            diarizen_fallback += 1

        # Phase B2: Pooled DiariZen cluster -> CHAR_xx matching for remaining unassigned segments
        residual_by_spk: dict[str, list[TranscriptSegment]] = {}
        for seg in active_segments:
            if seg.id not in assigned_speaker:
                residual_by_spk.setdefault(seg.speaker, []).append(seg)

        cluster_voiceprints: dict[str, npt.NDArray[np.float32]] = {}
        cluster_visual_genders: dict[str, tuple[str, float]] = {}
        for orig_spk, cl_segs in sorted(residual_by_spk.items()):
            male_w = 0.0
            female_w = 0.0
            for s in cl_segs:
                s_obs = observations_by_seg_id.get(s.id)
                if (
                    is_confirmed_active_speaker(s_obs, cfg)
                    and s_obs is not None
                    and s_obs.visual_gender in ("male", "female")
                    and s_obs.visual_gender_confidence >= 0.65
                ):
                    w = float(s_obs.visual_gender_confidence) * max(0.5, s.end - s.start)
                    if s_obs.visual_gender == "male":
                        male_w += w
                    else:
                        female_w += w
            if male_w > female_w and male_w > 0.0:
                cluster_visual_genders[orig_spk] = (
                    "male",
                    round(min(0.95, male_w / (male_w + female_w)), 4),
                )
            elif female_w > male_w and female_w > 0.0:
                cluster_visual_genders[orig_spk] = (
                    "female",
                    round(min(0.95, female_w / (male_w + female_w)), 4),
                )
            else:
                cluster_visual_genders[orig_spk] = ("unknown", 0.0)

            cached_vecs = [seg_voiceprints[s.id] for s in cl_segs if s.id in seg_voiceprints]
            eligible_cnt = sum(1 for s in cl_segs if (s.end - s.start) >= cfg.min_segment_sec)
            if cached_vecs and len(cached_vecs) >= max(1, eligible_cnt):
                cluster_voiceprints[orig_spk] = l2_normalize(np.mean(cached_vecs, axis=0))
            elif voiceprint_provider is not None:
                safe_spk = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in orig_spk)
                cl_vp = _build_cluster_voiceprint(
                    voiceprint_provider,
                    audio_path,
                    cl_segs,
                    work_tmp / f"cluster_{safe_spk}.wav",
                )
                if cl_vp is not None:
                    cluster_voiceprints[orig_spk] = cl_vp
                elif cached_vecs:
                    cluster_voiceprints[orig_spk] = l2_normalize(np.mean(cached_vecs, axis=0))

        if voice_centroids:
            for orig_spk, cl_segs in sorted(residual_by_spk.items()):
                cl_vp = cluster_voiceprints.get(orig_spk)
                if cl_vp is None:
                    continue
                # Skip single-segment clusters whose cached vector already failed Phase B
                if len(cl_segs) == 1 and cl_segs[0].id in seg_voiceprints:
                    continue
                scored = sorted(
                    (
                        (float(np.dot(cl_vp, centroid)), char_id)
                        for char_id, centroid in voice_centroids.items()
                    ),
                    key=lambda item: (-item[0], item[1]),
                )
                if not scored:
                    continue
                best_sim, best_cid = scored[0]
                second_sim = scored[1][0] if len(scored) > 1 else -1.0
                margin_ok = len(scored) == 1 or (best_sim - second_sim) >= cfg.offscreen_margin
                if best_sim >= cfg.voice_cos_threshold and margin_ok:
                    char_centroid = voice_centroids[best_cid]
                    absorbed_segs: list[TranscriptSegment] = []
                    kept_residual_segs: list[TranscriptSegment] = []
                    for s in cl_segs:
                        s_vp = seg_voiceprints.get(s.id)
                        if (
                            s_vp is None
                            and voiceprint_provider is not None
                            and (s.end - s.start) >= cfg.min_segment_sec_for_voice_guard
                        ):
                            s_vp = _extract_segment_voiceprint(
                                voiceprint_provider,
                                audio_path,
                                s.start,
                                s.end,
                                work_tmp / f"cl_guard_{s.id:05d}.wav",
                            )
                            if s_vp is not None:
                                seg_voiceprints[s.id] = s_vp
                        if (
                            s_vp is not None
                            and float(np.dot(s_vp, char_centroid))
                            < cfg.offscreen_cluster_min_seg_voice_cos
                        ):
                            kept_residual_segs.append(s)
                        else:
                            absorbed_segs.append(s)

                    if absorbed_segs:
                        for s in absorbed_segs:
                            assigned_speaker[s.id] = best_cid
                            profiles[best_cid].off_screen_seg_ids.append(s.id)
                        off_screen_matched += len(absorbed_segs)
                        diarizen_fallback = max(0, diarizen_fallback - len(absorbed_segs))
                        if kept_residual_segs:
                            residual_by_spk[orig_spk] = kept_residual_segs
                            kept_vps = [
                                seg_voiceprints[s.id]
                                for s in kept_residual_segs
                                if s.id in seg_voiceprints
                            ]
                            if kept_vps:
                                cluster_voiceprints[orig_spk] = l2_normalize(
                                    np.mean(kept_vps, axis=0)
                                )
                            else:
                                cluster_voiceprints.pop(orig_spk, None)
                        else:
                            residual_by_spk.pop(orig_spk, None)
                            cluster_voiceprints.pop(orig_spk, None)

        # Phase B1b: Contextual speaker inertia & DiariZen cluster continuity before post-merge
        ordered_active = sorted(active_segments, key=lambda s: (s.start, s.end, s.id))
        orig_speaker_by_seg_id = {s.id: s.speaker for s in ordered_active}
        for pos, seg in enumerate(ordered_active):
            if seg.id in assigned_speaker:
                continue
            obs = observations_by_seg_id.get(seg.id)
            if is_confirmed_active_speaker(obs, cfg):
                continue

            prev_match: tuple[float, str, str] | None = None
            for p_idx in range(pos - 1, -1, -1):
                p_seg = ordered_active[p_idx]
                gap = seg.start - p_seg.end
                if gap > cfg.inertia_max_gap_sec:
                    break
                p_cid = assigned_speaker.get(p_seg.id)
                if p_cid is not None:
                    prev_match = (max(0.0, gap), p_cid, orig_speaker_by_seg_id[p_seg.id])
                    break

            next_match: tuple[float, str, str] | None = None
            for n_idx in range(pos + 1, len(ordered_active)):
                n_seg = ordered_active[n_idx]
                gap = n_seg.start - seg.end
                if gap > cfg.inertia_max_gap_sec:
                    break
                n_cid = assigned_speaker.get(n_seg.id)
                if n_cid is not None:
                    next_match = (max(0.0, gap), n_cid, orig_speaker_by_seg_id[n_seg.id])
                    break

            candidate_cid: str | None = None
            seg_orig_spk = orig_speaker_by_seg_id[seg.id]
            if prev_match is not None and prev_match[2] == seg_orig_spk:
                candidate_cid = prev_match[1]
            elif next_match is not None and next_match[2] == seg_orig_spk:
                candidate_cid = next_match[1]
            elif (
                prev_match is not None
                and next_match is not None
                and prev_match[1] == next_match[1]
                and prev_match[0] <= 1.5
                and next_match[0] <= 1.5
                and (seg.end - seg.start) <= 2.5
            ):
                candidate_cid = prev_match[1]

            if candidate_cid is None or candidate_cid not in profiles:
                continue

            prof = profiles[candidate_cid]
            if is_confirmed_active_speaker(obs, cfg) and obs is not None and _genders_conflict(
                (obs.visual_gender, float(obs.visual_gender_confidence)),
                prof.resolved_visual_gender(),
            ):
                continue

            v_emb = seg_voiceprints.get(seg.id)
            if (
                v_emb is None
                and voiceprint_provider is not None
                and (seg.end - seg.start) >= cfg.min_segment_sec_for_voice_guard
            ):
                v_emb = _extract_segment_voiceprint(
                    voiceprint_provider,
                    audio_path,
                    seg.start,
                    seg.end,
                    work_tmp / f"inertia_{seg.id:05d}.wav",
                )
                if v_emb is not None:
                    seg_voiceprints[seg.id] = v_emb
            vc = prof.voice_centroid
            if (
                v_emb is not None
                and vc is not None
                and float(np.dot(v_emb, vc)) < cfg.inertia_min_voice_cos
            ):
                continue

            assigned_speaker[seg.id] = candidate_cid
            prof.off_screen_seg_ids.append(seg.id)
            off_screen_matched += 1
            diarizen_fallback = max(0, diarizen_fallback - 1)
            if seg_orig_spk in residual_by_spk:
                residual_by_spk[seg_orig_spk] = [
                    s for s in residual_by_spk[seg_orig_spk] if s.id != seg.id
                ]
                if not residual_by_spk[seg_orig_spk]:
                    residual_by_spk.pop(seg_orig_spk, None)
                    cluster_voiceprints.pop(seg_orig_spk, None)

        # Phase B3a: Iterative CHAR_xx <-> CHAR_xx post-merge
        profiles, assigned_speaker, post_merged_profiles = post_merge_dynamic_profiles(
            profiles, assigned_speaker, cfg
        )

        # Phase B3a-micro: Merge or dissolve single-line micro CHAR_xx profiles
        if voiceprint_provider is not None and profiles:
            prev_assigned_count = len(assigned_speaker)
            profiles, assigned_speaker, pruned_micro_profiles = prune_micro_dynamic_profiles(
                profiles,
                assigned_speaker,
                active_segments,
                residual_by_spk,
                cluster_voiceprints,
                cluster_visual_genders,
                seg_voiceprints,
                cfg,
            )
            dissolved_count = max(0, prev_assigned_count - len(assigned_speaker))
            if dissolved_count > 0:
                diarizen_fallback += dissolved_count

        # Phase B3b-pre: Recover residual segments when >=50% of cluster belongs to a CHAR_xx
        if residual_by_spk and profiles:
            orig_total_dur: dict[str, float] = {}
            orig_char_dur: dict[str, dict[str, float]] = {}
            for seg in active_segments:
                seg_dur = max(0.1, seg.end - seg.start)
                orig_total_dur[seg.speaker] = orig_total_dur.get(seg.speaker, 0.0) + seg_dur
                cid = assigned_speaker.get(seg.id)
                if cid is not None and cid in profiles:
                    by_c = orig_char_dur.setdefault(seg.speaker, {})
                    by_c[cid] = by_c.get(cid, 0.0) + seg_dur

            for orig_spk in sorted(list(residual_by_spk.keys())):
                rec_segs = residual_by_spk.get(orig_spk)
                if not rec_segs:
                    continue
                total_dur = orig_total_dur.get(orig_spk, 0.0)
                char_durs = orig_char_dur.get(orig_spk)
                if total_dur <= 0.0 or not char_durs:
                    continue
                dom_cid, dom_dur = max(char_durs.items(), key=lambda kv: (kv[1], kv[0]))
                if (dom_dur / total_dur) < 0.50:
                    continue
                dom_prof = profiles.get(dom_cid)
                dom_vc = dom_prof.voice_centroid if dom_prof is not None else None
                cl_vp = cluster_voiceprints.get(orig_spk)
                if dom_prof is None or dom_vc is None or cl_vp is None:
                    continue
                cl_vg = cluster_visual_genders.get(orig_spk, ("unknown", 0.0))
                if _genders_conflict(cl_vg, dom_prof.resolved_visual_gender()):
                    continue
                if float(np.dot(cl_vp, dom_vc)) < 0.32:
                    continue
                for s in rec_segs:
                    assigned_speaker[s.id] = dom_cid
                    dom_prof.off_screen_seg_ids.append(s.id)
                off_screen_matched += len(rec_segs)
                diarizen_fallback = max(0, diarizen_fallback - len(rec_segs))
                residual_by_spk.pop(orig_spk, None)
                cluster_voiceprints.pop(orig_spk, None)

        # Phase B3b: Iterative residual SPEAKER_xx <-> SPEAKER_xx post-merge
        if len(residual_by_spk) > 1 and len(cluster_voiceprints) > 1:
            working_clusters = dict(residual_by_spk)
            working_vps = {
                spk: vp for spk, vp in cluster_voiceprints.items() if spk in working_clusters
            }
            while len(working_vps) > 1:
                cl_ids = sorted(working_vps.keys())
                best_cl_pair: tuple[str, str] | None = None
                best_cl_sim = -1.0
                for idx, spk_a in enumerate(cl_ids):
                    vg_a = cluster_visual_genders.get(spk_a, ("unknown", 0.0))
                    dur_a = sum(max(0.0, s.end - s.start) for s in working_clusters[spk_a])
                    for spk_b in cl_ids[idx + 1 :]:
                        vg_b = cluster_visual_genders.get(spk_b, ("unknown", 0.0))
                        if _genders_conflict(vg_a, vg_b):
                            continue
                        dur_b = sum(max(0.0, s.end - s.start) for s in working_clusters[spk_b])
                        req_sim = (
                            max(0.48, cfg.post_merge_residual_voice_threshold + 0.12)
                            if (dur_a >= 5.0 and dur_b >= 5.0)
                            else cfg.post_merge_residual_voice_threshold
                        )
                        sim = float(np.dot(working_vps[spk_a], working_vps[spk_b]))
                        if sim >= req_sim and sim > best_cl_sim:
                            best_cl_sim = sim
                            best_cl_pair = (spk_a, spk_b)
                if best_cl_pair is None:
                    break
                spk_a, spk_b = best_cl_pair
                dur_a = sum(max(0.0, s.end - s.start) for s in working_clusters[spk_a])
                dur_b = sum(max(0.0, s.end - s.start) for s in working_clusters[spk_b])
                keep_spk, drop_spk = (spk_b, spk_a) if dur_b > dur_a else (spk_a, spk_b)
                dropped_segs = working_clusters.pop(drop_spk)
                working_clusters[keep_spk].extend(dropped_segs)
                vp_keep = working_vps[keep_spk]
                vp_drop = working_vps.pop(drop_spk)
                working_vps[keep_spk] = l2_normalize(
                    vp_keep * max(1.0, dur_a if keep_spk == spk_a else dur_b)
                    + vp_drop * max(1.0, dur_b if drop_spk == spk_b else dur_a)
                )
                for s in dropped_segs:
                    assigned_speaker[s.id] = keep_spk
                post_merged_clusters += 1

    # Phase C: Propagate unified visual gender per CHAR_xx only (no silent-face leakage)
    visual_gender_by_seg_id: dict[int, tuple[str, float]] = {}
    updated_segments: list[TranscriptSegment] = []
    for seg in segments:
        new_spk = assigned_speaker.get(seg.id, seg.speaker)
        if new_spk in profiles:
            v_gender, v_conf = profiles[new_spk].resolved_visual_gender()
            if v_gender in ("male", "female") and v_conf >= 0.65:
                visual_gender_by_seg_id[seg.id] = (v_gender, v_conf)

        if new_spk != seg.speaker:
            updated_segments.append(seg.model_copy(update={"speaker": new_spk}))
        else:
            updated_segments.append(seg.model_copy())

    return DynamicCastResult(
        segments=updated_segments,
        visual_gender_by_seg_id=visual_gender_by_seg_id,
        profiles=profiles,
        enrolled_characters=len(profiles),
        on_screen_segments=on_screen_count,
        off_screen_voice_matched_segments=off_screen_matched,
        diarizen_fallback_segments=diarizen_fallback,
        config=cfg,
        post_merged_profiles=post_merged_profiles,
        post_merged_clusters=post_merged_clusters,
        pruned_micro_profiles=pruned_micro_profiles,
        on_screen_count_by_speaker={
            cid: len(prof.on_screen_seg_ids) for cid, prof in profiles.items()
        },
    )


def save_dynamic_cast_artifacts(result: DynamicCastResult, stage_dir: Path) -> None:
    """Write Zero-Spoiler numeric telemetry (`03b_dynamic_cast.json`) and centroid `.npz`."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    char_summaries: list[dict[str, Any]] = []
    npz_payload: dict[str, npt.NDArray[np.float32]] = {}

    for char_id, prof in sorted(result.profiles.items()):
        v_gender, v_conf = prof.resolved_visual_gender()
        char_summaries.append(
            {
                "char_id": char_id,
                "visual_gender": v_gender,
                "visual_gender_confidence": v_conf,
                "on_screen_count": len(prof.on_screen_seg_ids),
                "off_screen_count": len(prof.off_screen_seg_ids),
                "has_voice_centroid": prof.voice_centroid is not None,
            }
        )
        npz_payload[f"face__{char_id}"] = prof.face_centroid
        if prof.voice_centroid is not None:
            npz_payload[f"voice__{char_id}"] = prof.voice_centroid

    summary_payload = {
        "enrolled_characters": result.enrolled_characters,
        "on_screen_segments": result.on_screen_segments,
        "off_screen_voice_matched_segments": result.off_screen_voice_matched_segments,
        "diarizen_fallback_segments": result.diarizen_fallback_segments,
        "post_merged_profiles": result.post_merged_profiles,
        "post_merged_clusters": result.post_merged_clusters,
        "pruned_micro_profiles": result.pruned_micro_profiles,
        "thresholds": {
            "face_cos_threshold": result.config.face_cos_threshold,
            "voice_cos_threshold": result.config.voice_cos_threshold,
            "post_merge_voice_threshold": result.config.post_merge_voice_threshold,
            "post_merge_residual_voice_threshold": (
                result.config.post_merge_residual_voice_threshold
            ),
            "min_asd_active_score": result.config.min_asd_active_score,
            "min_lip_motion_score": result.config.min_lip_motion_score,
        },
        "characters": char_summaries,
    }

    json_path = stage_dir / "03b_dynamic_cast.json"
    _atomic_write_text(json_path, json.dumps(summary_payload, indent=2) + "\n")

    if npz_payload:
        npz_path = stage_dir / "03b_dynamic_cast_embeddings.npz"
        fd_npz, tmp_npz_name = tempfile.mkstemp(
            dir=str(stage_dir), prefix=".03b_cast_emb.", suffix=".tmp.npz"
        )
        os.close(fd_npz)
        tmp_npz_path = Path(tmp_npz_name)
        try:
            with tmp_npz_path.open("wb") as npz_handle:
                cast(Any, np.savez)(npz_handle, **npz_payload)
            os.replace(tmp_npz_path, npz_path)
        except Exception:
            if tmp_npz_path.exists():
                tmp_npz_path.unlink(missing_ok=True)
            raise


def load_dynamic_cast_embeddings(
    job_dir: Path,
) -> tuple[dict[str, npt.NDArray[np.float32]], dict[str, npt.NDArray[np.float32]]]:
    """Load `(face_by_char, voice_by_char)` from S03 `03b_dynamic_cast_embeddings.npz`."""
    npz_path = job_dir / PipelineStage.ASR_DIARIZE.value / "03b_dynamic_cast_embeddings.npz"
    if not npz_path.is_file():
        return ({}, {})

    face_map: dict[str, npt.NDArray[np.float32]] = {}
    voice_map: dict[str, npt.NDArray[np.float32]] = {}
    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            for key in archive.files:
                if key.startswith("face__"):
                    face_map[key.removeprefix("face__")] = l2_normalize(archive[key])
                elif key.startswith("voice__"):
                    voice_map[key.removeprefix("voice__")] = l2_normalize(archive[key])
    except Exception:
        return ({}, {})
    return (face_map, voice_map)
