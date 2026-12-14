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

from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider
from cine_pipeline.providers.embeddings import BaseVoiceprintProvider, l2_normalize
from cine_pipeline.schemas import PipelineStage, SegmentStatus, TranscriptSegment

DEFAULT_FACE_COS_THRESHOLD = 0.42
DEFAULT_VOICE_COS_THRESHOLD = 0.50
DEFAULT_MIN_ASD_ACTIVE_SCORE = 0.28
DEFAULT_MIN_LIP_MOTION_SCORE = 0.012
DEFAULT_MIN_SEGMENT_SEC_FOR_CAST = 0.40
DEFAULT_OFFSCREEN_MARGIN = 0.04


@dataclass(frozen=True)
class DynamicCastConfig:
    """Configurable similarity and activity thresholds for audiovisual cast enrollment."""

    face_cos_threshold: float = DEFAULT_FACE_COS_THRESHOLD
    voice_cos_threshold: float = DEFAULT_VOICE_COS_THRESHOLD
    min_asd_active_score: float = DEFAULT_MIN_ASD_ACTIVE_SCORE
    min_lip_motion_score: float = DEFAULT_MIN_LIP_MOTION_SCORE
    min_segment_sec: float = DEFAULT_MIN_SEGMENT_SEC_FOR_CAST
    offscreen_margin: float = DEFAULT_OFFSCREEN_MARGIN


@dataclass
class DynamicCharacterProfile:
    """In-job audiovisual profile for a single dynamically enrolled character (`CHAR_xx`)."""

    char_id: str
    face_embeddings: list[npt.NDArray[np.float32]] = field(default_factory=list)
    voice_embeddings: list[npt.NDArray[np.float32]] = field(default_factory=list)
    visual_gender_votes: dict[str, float] = field(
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
            return ("male", round(min(0.95, male_w / total), 4))
        return ("female", round(min(0.95, female_w / total), 4))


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


def is_confirmed_active_speaker(
    obs: ActiveSpeakerObservation | None,
    cfg: DynamicCastConfig,
) -> bool:
    """Return True when *obs* confirms an on-screen active speaking face."""
    if obs is None or obs.active_face_embedding is None:
        return False
    if obs.backend == "insightface_lip_fallback":
        if obs.lip_motion_score > 0.0:
            return (
                obs.lip_motion_score >= cfg.min_lip_motion_score
                and obs.active_score >= cfg.min_asd_active_score
            )
        return obs.active_score >= 0.45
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
    on_screen_count = 0
    off_screen_matched = 0
    diarizen_fallback = 0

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

            best_char_id: str | None = None
            best_face_sim = -1.0
            for char_id, prof in profiles.items():
                sim = float(np.dot(face_emb, prof.face_centroid))
                if sim > best_face_sim:
                    best_face_sim = sim
                    best_char_id = char_id

            if best_char_id is not None and best_face_sim >= cfg.face_cos_threshold:
                profile = profiles[best_char_id]
            else:
                new_id = f"CHAR_{len(profiles) + 1:02d}"
                profile = DynamicCharacterProfile(char_id=new_id)
                profiles[new_id] = profile

            profile.face_embeddings.append(face_emb)
            profile.on_screen_seg_ids.append(seg.id)
            if obs.visual_gender in ("male", "female") and obs.visual_gender_confidence > 0.0:
                weight = float(obs.visual_gender_confidence) * max(0.5, seg.end - seg.start)
                profile.visual_gender_votes[obs.visual_gender] = (
                    profile.visual_gender_votes.get(obs.visual_gender, 0.0) + weight
                )

            if voiceprint_provider is not None:
                vp_wav = work_tmp / f"on_{seg.id:05d}.wav"
                v_emb = _extract_segment_voiceprint(
                    voiceprint_provider, audio_path, seg.start, seg.end, vp_wav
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
                    scored = sorted(
                        (
                            (float(np.dot(v_emb, centroid)), char_id)
                            for char_id, centroid in voice_centroids.items()
                        ),
                        key=lambda item: (-item[0], item[1]),
                    )
                    best_sim, best_cid = scored[0]
                    second_sim = scored[1][0] if len(scored) > 1 else -1.0
                    margin_ok = len(scored) == 1 or (best_sim - second_sim) >= cfg.offscreen_margin
                    if best_sim >= cfg.voice_cos_threshold and margin_ok:
                        assigned_speaker[seg.id] = best_cid
                        profiles[best_cid].off_screen_seg_ids.append(seg.id)
                        off_screen_matched += 1
                        continue
            diarizen_fallback += 1

    # Phase C: Propagate unified visual gender per CHAR_xx & rebuild segment list
    visual_gender_by_seg_id: dict[int, tuple[str, float]] = {}
    updated_segments: list[TranscriptSegment] = []
    for seg in segments:
        new_spk = assigned_speaker.get(seg.id, seg.speaker)
        if new_spk in profiles:
            v_gender, v_conf = profiles[new_spk].resolved_visual_gender()
            if v_gender in ("male", "female") and v_conf >= 0.55:
                visual_gender_by_seg_id[seg.id] = (v_gender, v_conf)
        else:
            obs = observations_by_seg_id.get(seg.id)
            if (
                obs is not None
                and obs.visual_gender in ("male", "female")
                and obs.visual_gender_confidence >= 0.60
            ):
                visual_gender_by_seg_id[seg.id] = (
                    obs.visual_gender,
                    obs.visual_gender_confidence,
                )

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
        "thresholds": {
            "face_cos_threshold": result.config.face_cos_threshold,
            "voice_cos_threshold": result.config.voice_cos_threshold,
            "min_asd_active_score": result.config.min_asd_active_score,
            "min_lip_motion_score": result.config.min_lip_motion_score,
        },
        "characters": char_summaries,
    }

    json_path = stage_dir / "03b_dynamic_cast.json"
    fd, tmp_name = tempfile.mkstemp(dir=str(stage_dir), prefix=".03b_cast.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(summary_payload, indent=2) + "\n")
        os.replace(tmp_path, json_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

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
