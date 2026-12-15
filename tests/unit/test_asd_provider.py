"""Unit tests for Active Speaker Detection (LR-ASD + InsightFace lip-motion fallback)."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from cine_pipeline.providers import (
    BaseFaceProvider,
    FaceObservation,
    LRASDActiveSpeakerProvider,
    ProviderRegistry,
)
from cine_pipeline.schemas import ModelsProfileConfig, StageProviderConfig


class _StubFaceObsProvider(BaseFaceProvider):
    def __init__(self, frames_obs: list[list[FaceObservation]]) -> None:
        super().__init__(StageProviderConfig(provider_id="insightface", model_name="buffalo_l"))
        self._frames_obs = list(frames_obs)
        self.calls = 0
        self.unloaded = False

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "ok")

    def extract_face_embeddings(self, image_path: Path) -> list[np.ndarray]:
        return [obs.embedding for obs in self.extract_face_observations(image_path)]

    def extract_face_observations(self, image_path: Path) -> list[FaceObservation]:
        del image_path
        idx = min(self.calls, len(self._frames_obs) - 1)
        self.calls += 1
        return self._frames_obs[idx]

    def unload(self) -> None:
        self.unloaded = True


def test_lrasd_insightface_lip_fallback_picks_speaking_face_and_gender(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "scene.mp4"
    video.write_bytes(b"dummy-video")

    # Background male face (static closed mouth) vs foreground female face (varying mouth aperture)
    bg_male = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    fg_female = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    frames_seq = [
        [
            FaceObservation(
                embedding=bg_male,
                bbox=(10.0, 10.0, 110.0, 110.0),
                det_score=0.95,
                gender="male",
                mouth_open_ratio=0.010,
            ),
            FaceObservation(
                embedding=fg_female,
                bbox=(200.0, 50.0, 320.0, 190.0),
                det_score=0.98,
                gender="female",
                mouth_open_ratio=0.015,
            ),
        ],
        [
            FaceObservation(
                embedding=bg_male,
                bbox=(10.0, 10.0, 110.0, 110.0),
                det_score=0.95,
                gender="male",
                mouth_open_ratio=0.011,
            ),
            FaceObservation(
                embedding=fg_female,
                bbox=(202.0, 50.0, 322.0, 190.0),
                det_score=0.97,
                gender="female",
                mouth_open_ratio=0.085,
            ),
        ],
        [
            FaceObservation(
                embedding=bg_male,
                bbox=(10.0, 10.0, 110.0, 110.0),
                det_score=0.95,
                gender="male",
                mouth_open_ratio=0.010,
            ),
            FaceObservation(
                embedding=fg_female,
                bbox=(201.0, 51.0, 321.0, 191.0),
                det_score=0.99,
                gender="female",
                mouth_open_ratio=0.025,
            ),
        ],
    ]

    monkeypatch.setattr(
        LRASDActiveSpeakerProvider,
        "_extract_segment_frames",
        staticmethod(
            lambda _v, _s, _e, out_dir, num_frames=4: [
                (out_dir / f"f_{i}.jpg") for i in range(3)
            ]
        ),
    )

    face_stub = _StubFaceObsProvider(frames_seq)
    asd = LRASDActiveSpeakerProvider(
        StageProviderConfig(provider_id="lr_asd", model_name="lr-asd-ava"),
        models_dir=tmp_path / "models",
        face_provider=face_stub,
    )

    obs = asd.analyze_segment(video, 1.0, 3.5)
    assert obs is not None
    assert obs.backend == "insightface_lip_fallback"
    assert obs.visual_gender == "female"
    assert obs.visual_gender_confidence > 0.90
    assert obs.active_face_embedding is not None
    assert float(np.dot(obs.active_face_embedding, fg_female)) > 0.99
    assert obs.active_score > 0.25
    assert obs.lip_motion_score > 0.012


def test_lrasd_missing_video_or_deps_returns_none_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: (
            None
            if name in ("deeptalk_asd", "insightface", "cv2")
            else real_find_spec(name)
        ),
    )
    reg = ProviderRegistry(ModelsProfileConfig(), models_dir=tmp_path / "models")
    asd = reg.get_active_speaker()
    assert asd is not None
    ok, _detail = asd.healthcheck()
    assert ok is False

    # Missing video -> None without raising
    assert asd.analyze_segment(tmp_path / "missing.mp4", 0.0, 2.0) is None

    # Present video but missing insightface/cv2 -> None without raising
    vid = tmp_path / "present.mp4"
    vid.write_bytes(b"video")
    assert asd.analyze_segment(vid, 0.0, 2.0) is None

    # Registry override works cleanly
    fake_mod = types.ModuleType("deeptalk_asd")
    monkeypatch.setitem(sys.modules, "deeptalk_asd", fake_mod)
    assert isinstance(asd, LRASDActiveSpeakerProvider)
    asd.unload()


def test_lrasd_silent_face_and_single_frame_flash_get_zero_active_score(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cine_pipeline.stages.dynamic_cast import DynamicCastConfig, is_confirmed_active_speaker

    video = tmp_path / "trailer.mp4"
    video.write_bytes(b"dummy-video")
    face_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    # Case 1: 6 frames of a static closed-mouth face (mouth_open_ratio identical)
    static_frames = [
        [
            FaceObservation(
                embedding=face_vec,
                bbox=(100.0, 50.0, 400.0, 400.0),
                det_score=0.99,
                gender="female",
                mouth_open_ratio=0.015,
            )
        ]
        for _ in range(6)
    ]
    monkeypatch.setattr(
        LRASDActiveSpeakerProvider,
        "_extract_segment_frames",
        staticmethod(
            lambda _v, _s, _e, out_dir, num_frames=4: [(out_dir / f"s_{i}.jpg") for i in range(6)]
        ),
    )
    asd_static = LRASDActiveSpeakerProvider(
        StageProviderConfig(provider_id="lr_asd", model_name="lr-asd-ava"),
        models_dir=tmp_path / "models",
        face_provider=_StubFaceObsProvider(static_frames),
    )
    obs_static = asd_static.analyze_segment(video, 0.0, 2.0)
    assert obs_static is not None
    assert obs_static.lip_motion_score == 0.0
    assert obs_static.active_score == 0.0
    assert obs_static.track_frames == 6
    assert is_confirmed_active_speaker(obs_static, DynamicCastConfig()) is False

    # Case 2: Single-frame flash in a trailer cut
    flash_frames = [
        [
            FaceObservation(
                embedding=face_vec,
                bbox=(100.0, 50.0, 400.0, 400.0),
                det_score=0.99,
                gender="male",
                mouth_open_ratio=0.09,
            )
        ]
    ]
    monkeypatch.setattr(
        LRASDActiveSpeakerProvider,
        "_extract_segment_frames",
        staticmethod(lambda _v, _s, _e, out_dir, num_frames=4: [out_dir / "f_0.jpg"]),
    )
    asd_flash = LRASDActiveSpeakerProvider(
        StageProviderConfig(provider_id="lr_asd", model_name="lr-asd-ava"),
        models_dir=tmp_path / "models",
        face_provider=_StubFaceObsProvider(flash_frames),
    )
    obs_flash = asd_flash.analyze_segment(video, 2.0, 3.0)
    assert obs_flash is not None
    assert obs_flash.lip_motion_score == 0.0
    assert obs_flash.active_score == 0.0
    assert obs_flash.track_frames == 1
    assert is_confirmed_active_speaker(obs_flash, DynamicCastConfig()) is False
