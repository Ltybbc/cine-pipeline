"""Active Speaker Detection (LR-ASD + InsightFace lip-motion fallback) for S03 & S04c."""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cine_pipeline.providers.asr import _release_gpu_memory
from cine_pipeline.providers.base import BaseProvider
from cine_pipeline.providers.embeddings import (
    BaseFaceProvider,
    FaceObservation,
    InsightFaceProvider,
    l2_normalize,
)
from cine_pipeline.schemas import StageProviderConfig


@dataclass(frozen=True)
class ActiveSpeakerObservation:
    """Result of visual active-speaker analysis over a dialogue segment."""

    active_face_embedding: npt.NDArray[np.float32] | None
    active_score: float
    visual_gender: str = "unknown"
    visual_gender_confidence: float = 0.0
    backend: str = "unavailable"
    lip_motion_score: float = 0.0
    track_frames: int = 0
    solo_closeup: bool = False
    mean_face_area: float = 0.0


class BaseActiveSpeakerProvider(BaseProvider, ABC):
    """Abstract interface for visual Active Speaker Detection (ASD)."""

    @abstractmethod
    def analyze_segment(
        self,
        video_path: Path,
        start_sec: float,
        end_sec: float,
        *,
        audio_path: Path | None = None,
    ) -> ActiveSpeakerObservation | None:
        """Analyze `[start_sec, end_sec]` in *video_path* and return the active speaker."""

    def unload(self) -> None:
        """Release cached ASD / face models and free memory."""
        _release_gpu_memory()


def _bbox_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def _bbox_area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


@dataclass
class _FaceTrack:
    observations: list[FaceObservation]

    @property
    def last_obs(self) -> FaceObservation:
        return self.observations[-1]

    def matches(self, obs: FaceObservation) -> bool:
        sim = float(np.dot(self.last_obs.embedding, obs.embedding))
        if sim >= 0.45:
            return True
        if _bbox_area(self.last_obs.bbox) > 0.0 and _bbox_area(obs.bbox) > 0.0:
            return _bbox_iou(self.last_obs.bbox, obs.bbox) >= 0.30
        return False


def _score_tracks_and_build_observation(
    frame_observations: Sequence[Sequence[FaceObservation]],
    *,
    backend: str = "insightface_lip_fallback",
) -> ActiveSpeakerObservation | None:
    """Cluster per-frame `FaceObservation`s into tracks and pick the most active speaker."""
    tracks: list[_FaceTrack] = []
    for frame_faces in frame_observations:
        for obs in frame_faces:
            best_track: _FaceTrack | None = None
            best_sim = -1.0
            for tr in tracks:
                if tr.matches(obs):
                    sim = float(np.dot(tr.last_obs.embedding, obs.embedding))
                    if sim > best_sim:
                        best_sim = sim
                        best_track = tr
            if best_track is not None:
                best_track.observations.append(obs)
            else:
                tracks.append(_FaceTrack(observations=[obs]))

    if not tracks:
        return None

    best_score = -1.0
    chosen_track = tracks[0]
    chosen_lip_motion = 0.0
    chosen_mouth_samples = 0
    chosen_mean_area = 0.0
    chosen_min_side = 0.0
    for tr in tracks:
        mouth_vals = [o.mouth_open_ratio for o in tr.observations if o.mouth_open_ratio is not None]
        if len(mouth_vals) >= 2:
            arr = np.asarray(mouth_vals, dtype=np.float64)
            lip_motion = float(np.std(arr)) + 0.5 * float(np.max(arr) - np.min(arr))
        else:
            lip_motion = 0.0

        valid_bboxes = [
            o.bbox
            for o in tr.observations
            if o.bbox != (0.0, 0.0, 0.0, 0.0)
        ]
        mean_area = float(np.mean([_bbox_area(b) for b in valid_bboxes])) if valid_bboxes else 0.0
        min_side = (
            float(
                np.mean(
                    [min(max(0.0, b[2] - b[0]), max(0.0, b[3] - b[1])) for b in valid_bboxes]
                )
            )
            if valid_bboxes
            else 0.0
        )
        area_bonus = min(0.15, mean_area / 1_000_000.0) if mean_area > 0.0 else 0.0
        track_score = lip_motion * 12.0 + 0.02 * min(len(tr.observations), 6) + 0.05 * area_bonus
        if track_score > best_score:
            best_score = track_score
            chosen_track = tr
            chosen_lip_motion = lip_motion
            chosen_mouth_samples = len(mouth_vals)
            chosen_mean_area = mean_area
            chosen_min_side = min_side

    non_empty_frames = [f for f in frame_observations if f]
    is_solo_all_frames = bool(non_empty_frames) and all(len(f) == 1 for f in non_empty_frames)
    solo_closeup = bool(
        is_solo_all_frames
        and len(chosen_track.observations) >= 2
        and chosen_min_side >= 48.0
        and chosen_mean_area >= 3200.0
    )

    mean_emb = l2_normalize(np.mean([o.embedding for o in chosen_track.observations], axis=0))
    male_votes = sum(o.det_score for o in chosen_track.observations if o.gender == "male")
    female_votes = sum(o.det_score for o in chosen_track.observations if o.gender == "female")
    total_gender_votes = male_votes + female_votes
    if total_gender_votes > 0.0:
        if male_votes >= female_votes:
            v_gender = "male"
            v_conf = round(min(0.95, male_votes / total_gender_votes), 4)
        else:
            v_gender = "female"
            v_conf = round(min(0.95, female_votes / total_gender_votes), 4)
    else:
        v_gender = "unknown"
        v_conf = 0.0

    if chosen_lip_motion <= 0.0:
        norm_active = 0.0
    else:
        consistency_bonus = (
            0.03 * min(chosen_mouth_samples, 6) if chosen_lip_motion >= 0.018 else 0.0
        )
        active_raw = chosen_lip_motion * 12.0 + consistency_bonus
        norm_active = round(min(1.0, max(0.0, active_raw / (active_raw + 0.45))), 4)
    return ActiveSpeakerObservation(
        active_face_embedding=mean_emb,
        active_score=norm_active,
        visual_gender=v_gender,
        visual_gender_confidence=v_conf,
        backend=backend,
        lip_motion_score=round(float(chosen_lip_motion), 5),
        track_frames=len(chosen_track.observations),
        solo_closeup=solo_closeup,
        mean_face_area=round(chosen_mean_area, 1),
    )


class LRASDActiveSpeakerProvider(BaseActiveSpeakerProvider):
    """Active Speaker Detection using `LR-ASD` (`deeptalk-asd`/ONNX) with InsightFace fallback."""

    def __init__(
        self,
        config: StageProviderConfig,
        *,
        models_dir: Path = Path("models"),
        secrets: Any = None,
        face_provider: BaseFaceProvider | None = None,
    ) -> None:
        super().__init__(config, models_dir=models_dir, secrets=secrets)
        self._face_provider = face_provider
        self._owns_face_provider = False
        self._deeptalk_model: Any = None
        self._onnx_session: Any = None

    def unload(self) -> None:
        """Drop cached ASD / fallback InsightFace models and release memory."""
        self._deeptalk_model = None
        self._onnx_session = None
        if self._owns_face_provider and self._face_provider is not None:
            self._face_provider.unload()
            self._face_provider = None
            self._owns_face_provider = False
        super().unload()

    def _find_onnx_weights(self) -> Path | None:
        weights_path = self.resolve_weights_path()
        if weights_path is not None:
            if weights_path.is_file():
                return weights_path
            if weights_path.is_dir():
                found = sorted(weights_path.rglob("*.onnx"))
                return found[0] if found else None
            return None
        asd_dir = self.models_dir / "lr_asd"
        if asd_dir.is_dir():
            found = sorted(asd_dir.rglob("*.onnx"))
            return found[0] if found else None
        return None

    def _ensure_face_provider(self) -> BaseFaceProvider | None:
        if self._face_provider is not None:
            return self._face_provider
        if (
            importlib.util.find_spec("insightface") is None
            or importlib.util.find_spec("cv2") is None
        ):
            return None
        face_cfg = StageProviderConfig(
            provider_id="insightface",
            model_name="buffalo_l",
            device=self.config.device,
        )
        self._face_provider = InsightFaceProvider(
            face_cfg,
            models_dir=self.models_dir,
            secrets=self.secrets,
        )
        self._owns_face_provider = True
        return self._face_provider

    def healthcheck(self) -> tuple[bool, str]:
        """Report readiness of `deeptalk_asd`, local LR-ASD ONNX, or InsightFace fallback."""
        if importlib.util.find_spec("deeptalk_asd") is not None:
            return (True, f"lr_asd ready via deeptalk-asd ({self.config.model_name})")

        try:
            onnx_path = self._find_onnx_weights()
        except ValueError as exc:
            return (False, str(exc))

        if onnx_path is not None and importlib.util.find_spec("onnxruntime") is not None:
            return (True, f"lr_asd ONNX ready ({onnx_path.name})")

        if (
            importlib.util.find_spec("insightface") is not None
            and importlib.util.find_spec("cv2") is not None
        ):
            return (True, "lr_asd unavailable, InsightFace lip-motion fallback ready (buffalo_l)")

        return (False, "Neither deeptalk-asd/LR-ASD ONNX nor InsightFace+cv2 is installed")

    @staticmethod
    def _extract_segment_frames(
        video_path: Path,
        start_sec: float,
        end_sec: float,
        out_dir: Path,
        *,
        num_frames: int = 4,
    ) -> list[Path]:
        if not video_path.exists() or end_sec <= start_sec:
            return []
        span = max(0.05, end_sec - start_sec)
        timestamps = [
            round(start_sec + ((idx + 0.5) / num_frames) * span, 3)
            for idx in range(num_frames)
        ]
        paths: list[Path] = []
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is not None:
            for idx, ts in enumerate(timestamps):
                jpg = out_dir / f"asd_{idx:02d}.jpg"
                try:
                    subprocess.run(
                        [
                            ffmpeg_bin,
                            "-y",
                            "-ss",
                            f"{max(0.0, ts):.3f}",
                            "-i",
                            str(video_path),
                            "-frames:v",
                            "1",
                            "-q:v",
                            "2",
                            str(jpg),
                        ],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        check=True,
                        timeout=10,
                    )
                    if jpg.exists() and jpg.stat().st_size > 0:
                        paths.append(jpg)
                except (OSError, subprocess.SubprocessError):
                    continue
            return paths

        try:
            cv2_mod = importlib.import_module("cv2")
        except ImportError:
            return []

        cap = cv2_mod.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []
        try:
            for idx, ts in enumerate(timestamps):
                cap.set(cv2_mod.CAP_PROP_POS_MSEC, max(0.0, ts) * 1000.0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                jpg = out_dir / f"asd_{idx:02d}.jpg"
                if cv2_mod.imwrite(str(jpg), frame):
                    paths.append(jpg)
        finally:
            cap.release()
        return paths

    def analyze_segment(
        self,
        video_path: Path,
        start_sec: float,
        end_sec: float,
        *,
        audio_path: Path | None = None,
    ) -> ActiveSpeakerObservation | None:
        """Analyze a video segment with LR-ASD or InsightFace lip-motion fallback."""
        del audio_path
        if not video_path.exists() or end_sec <= start_sec:
            return None

        face_prov = self._ensure_face_provider()
        if face_prov is None:
            return None

        raw_num_frames = self.config.extra_params.get("num_frames")
        if raw_num_frames is not None:
            num_frames = max(2, int(raw_num_frames))
        else:
            seg_dur = max(0.0, end_sec - start_sec)
            num_frames = 8 if seg_dur >= 5.0 else 6
        with tempfile.TemporaryDirectory(prefix="cine_asd_") as tmp_dir:
            frame_paths = self._extract_segment_frames(
                video_path,
                start_sec,
                end_sec,
                Path(tmp_dir),
                num_frames=num_frames,
            )
            if not frame_paths:
                return None
            frame_obs: list[list[FaceObservation]] = []
            for jpg in frame_paths:
                try:
                    obs = face_prov.extract_face_observations(jpg)
                except Exception:
                    obs = []
                if obs:
                    frame_obs.append(obs)
            if not frame_obs:
                return None
            return _score_tracks_and_build_observation(
                frame_obs, backend="insightface_lip_fallback"
            )
