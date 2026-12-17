"""Unit tests for dynamic audiovisual cast enrollment (`CHAR_01`, `CHAR_02`, ...)."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import numpy.typing as npt

from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider
from cine_pipeline.providers.embeddings import BaseVoiceprintProvider
from cine_pipeline.schemas import SegmentStatus, StageProviderConfig, TranscriptSegment
from cine_pipeline.stages.dynamic_cast import (
    DynamicCastConfig,
    enroll_dynamic_audiovisual_cast,
    load_dynamic_cast_embeddings,
    save_dynamic_cast_artifacts,
)


def _write_tone_wav(path: Path, dur_sec: float = 12.0, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    pcm = (0.25 * np.sin(2.0 * np.pi * 200.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class _StubASD(BaseActiveSpeakerProvider):
    def __init__(self, obs_by_start: dict[float, ActiveSpeakerObservation | None]) -> None:
        super().__init__(StageProviderConfig(provider_id="lr_asd", model_name="lr-asd-ava"))
        self._obs_by_start = obs_by_start

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "ok")

    def analyze_segment(
        self,
        video_path: Path,
        start_sec: float,
        end_sec: float,
        *,
        audio_path: Path | None = None,
    ) -> ActiveSpeakerObservation | None:
        del video_path, end_sec, audio_path
        for k, v in self._obs_by_start.items():
            if abs(k - start_sec) < 0.05:
                return v
        return None


class _StubVoiceprint(BaseVoiceprintProvider):
    def __init__(self, vectors_in_order: list[npt.NDArray[np.float32]]) -> None:
        super().__init__(StageProviderConfig(provider_id="pyannote", model_name="wespeaker"))
        self._vectors = list(vectors_in_order)
        self._idx = 0

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "ok")

    def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
        del audio_path
        vec = self._vectors[min(self._idx, len(self._vectors) - 1)]
        self._idx += 1
        return vec


def test_dynamic_cast_separates_faces_unifies_shots_and_matches_offscreen(
    tmp_path: Path,
) -> None:
    video = tmp_path / "scene.mp4"
    video.write_bytes(b"video")
    audio = tmp_path / "audio.wav"
    _write_tone_wav(audio, dur_sec=14.0)

    face_a1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    face_a2 = np.array([0.96, 0.28, 0.0], dtype=np.float32)  # cos ~0.96 with face_a1
    face_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)  # orthogonal to face_a

    voice_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    voice_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    voice_unknown = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    segments = [
        # seg 0: on-screen Character A (male), DiariZen wrongly gave SPEAKER_00
        TranscriptSegment(id=0, start=0.0, end=2.0, speaker="SPEAKER_00", text="SECRET_LINE_0"),
        # seg 1: on-screen Character B (female), DiariZen ALSO wrongly gave SPEAKER_00
        TranscriptSegment(id=1, start=2.5, end=4.5, speaker="SPEAKER_00", text="SECRET_LINE_1"),
        # seg 2: on-screen Character A in another shot
        TranscriptSegment(id=2, start=5.0, end=7.0, speaker="SPEAKER_01", text="SECRET_LINE_2"),
        # seg 3: off-screen (no active face), voice matches Character A
        TranscriptSegment(id=3, start=7.5, end=9.5, speaker="SPEAKER_99", text="SECRET_LINE_3"),
        # seg 4: off-screen (no active face), unknown voice -> falls back to SPEAKER_02
        TranscriptSegment(id=4, start=10.0, end=12.0, speaker="SPEAKER_02", text="SECRET_LINE_4"),
    ]

    asd = _StubASD(
        {
            0.0: ActiveSpeakerObservation(
                active_face_embedding=face_a1,
                active_score=0.75,
                visual_gender="male",
                visual_gender_confidence=0.92,
                backend="insightface_lip_fallback",
                lip_motion_score=0.04,
            ),
            2.5: ActiveSpeakerObservation(
                active_face_embedding=face_b,
                active_score=0.78,
                visual_gender="female",
                visual_gender_confidence=0.90,
                backend="insightface_lip_fallback",
                lip_motion_score=0.045,
            ),
            5.0: ActiveSpeakerObservation(
                active_face_embedding=face_a2,
                active_score=0.72,
                visual_gender="male",
                visual_gender_confidence=0.88,
                backend="insightface_lip_fallback",
                lip_motion_score=0.035,
            ),
            7.5: ActiveSpeakerObservation(
                active_face_embedding=face_b,
                active_score=0.10,
                visual_gender="female",
                visual_gender_confidence=0.80,
                backend="insightface_lip_fallback",
                lip_motion_score=0.002,  # closed-mouth background face -> off-screen
            ),
            10.0: None,
        }
    )
    vp = _StubVoiceprint([voice_a, voice_b, voice_a, voice_a, voice_unknown])

    result = enroll_dynamic_audiovisual_cast(
        segments,
        video_path=video,
        audio_path=audio,
        asd_provider=asd,
        voiceprint_provider=vp,
        config=DynamicCastConfig(face_cos_threshold=0.42, voice_cos_threshold=0.50),
    )

    assert result.enrolled_characters == 2
    assert result.on_screen_segments == 3
    assert result.off_screen_voice_matched_segments == 1
    assert result.diarizen_fallback_segments == 1

    # Different active faces were NOT merged despite sharing SPEAKER_00
    assert result.segments[0].speaker == "CHAR_01"
    assert result.segments[1].speaker == "CHAR_02"
    # Same face across shots unified into CHAR_01
    assert result.segments[2].speaker == "CHAR_01"
    # Off-screen matched to CHAR_01 via WeSpeaker
    assert result.segments[3].speaker == "CHAR_01"
    # Unknown off-screen voice kept DiariZen fallback
    assert result.segments[4].speaker == "SPEAKER_02"

    assert result.visual_gender_by_seg_id[0][0] == "male"
    assert result.visual_gender_by_seg_id[1][0] == "female"
    assert result.visual_gender_by_seg_id[3][0] == "male"

    # Artifacts & Zero-Spoiler verification
    job_dir = tmp_path / "job"
    stage_dir = job_dir / "s03_asr_diarize"
    save_dynamic_cast_artifacts(result, stage_dir)
    json_blob = (stage_dir / "03b_dynamic_cast.json").read_text(encoding="utf-8")
    assert "SECRET_LINE_" not in json_blob

    face_map, voice_map = load_dynamic_cast_embeddings(job_dir)
    assert set(face_map.keys()) == {"CHAR_01", "CHAR_02"}
    assert set(voice_map.keys()) == {"CHAR_01", "CHAR_02"}


def test_dynamic_cast_configurable_thresholds_and_dropped_skip(tmp_path: Path) -> None:
    video = tmp_path / "scene.mp4"
    video.write_bytes(b"video")
    audio = tmp_path / "audio.wav"
    _write_tone_wav(audio, dur_sec=6.0)

    face_1 = np.array([1.0, 0.0], dtype=np.float32)
    face_2 = np.array([0.6, 0.8], dtype=np.float32)  # cos = 0.60 with face_1

    segments = [
        TranscriptSegment(id=0, start=0.0, end=1.5, speaker="SPEAKER_00", text="One"),
        TranscriptSegment(id=1, start=2.0, end=3.5, speaker="SPEAKER_00", text="Two"),
        TranscriptSegment(
            id=2,
            start=4.0,
            end=5.0,
            speaker="SPEAKER_00",
            text="Dropped",
            status=SegmentStatus.DROPPED_HALLUCINATION,
        ),
    ]
    asd = _StubASD(
        {
            0.0: ActiveSpeakerObservation(
                active_face_embedding=face_1,
                active_score=0.70,
                lip_motion_score=0.03,
                backend="insightface_lip_fallback",
            ),
            2.0: ActiveSpeakerObservation(
                active_face_embedding=face_2,
                active_score=0.70,
                lip_motion_score=0.03,
                backend="insightface_lip_fallback",
            ),
        }
    )

    # With strict face_cos_threshold=0.75, cos=0.60 splits into 2 characters
    strict_res = enroll_dynamic_audiovisual_cast(
        segments,
        video_path=video,
        audio_path=audio,
        asd_provider=asd,
        config=DynamicCastConfig(face_cos_threshold=0.75),
    )
    assert strict_res.enrolled_characters == 2
    assert [s.speaker for s in strict_res.segments[:2]] == ["CHAR_01", "CHAR_02"]
    assert strict_res.segments[2].speaker == "SPEAKER_00"

    # With default face_cos_threshold=0.42, cos=0.60 merges into 1 character
    relaxed_res = enroll_dynamic_audiovisual_cast(
        segments,
        video_path=video,
        audio_path=audio,
        asd_provider=asd,
        config=DynamicCastConfig(face_cos_threshold=0.42),
    )
    assert relaxed_res.enrolled_characters == 1
    assert [s.speaker for s in relaxed_res.segments[:2]] == ["CHAR_01", "CHAR_01"]


def test_dynamic_cast_post_merge_profiles_clusters_and_gender_guard(tmp_path: Path) -> None:
    video = tmp_path / "scene.mp4"
    video.write_bytes(b"video")
    audio = tmp_path / "audio.wav"
    _write_tone_wav(audio, dur_sec=16.0)

    # Same male actor in two different shots (face_cos=0.25 < 0.38, voice_cos=0.80 >= 0.45)
    # plus a female actor with similar voice timbre (must NOT merge due to gender conflict!).
    face_m1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    face_m2 = np.array([0.25, 0.968, 0.0], dtype=np.float32)
    face_fem = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    voice_m1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    voice_m2 = np.array([0.80, 0.60, 0.0], dtype=np.float32)  # cos=0.80 with voice_m1
    voice_fem = np.array([0.90, 0.436, 0.0], dtype=np.float32)  # high voice sim, but female!
    voice_res1 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    voice_res2 = np.array([0.0, 0.2, 0.98], dtype=np.float32)  # cos=0.98 with voice_res1

    segments = [
        TranscriptSegment(id=0, start=0.0, end=2.0, speaker="SPEAKER_00", text="SECRET_M1"),
        TranscriptSegment(id=1, start=2.5, end=4.5, speaker="SPEAKER_01", text="SECRET_M2"),
        TranscriptSegment(id=2, start=5.0, end=7.0, speaker="SPEAKER_02", text="SECRET_FEM"),
        # Two residual off-screen clusters with orthogonal voice to CHARs, but matching each other:
        TranscriptSegment(id=3, start=7.5, end=9.5, speaker="SPEAKER_10", text="SECRET_R1"),
        TranscriptSegment(id=4, start=10.0, end=12.5, speaker="SPEAKER_11", text="SECRET_R2"),
    ]
    asd = _StubASD(
        {
            0.0: ActiveSpeakerObservation(
                active_face_embedding=face_m1,
                active_score=0.80,
                visual_gender="male",
                visual_gender_confidence=0.95,
                backend="insightface_lip_fallback",
                lip_motion_score=0.04,
            ),
            2.5: ActiveSpeakerObservation(
                active_face_embedding=face_m2,
                active_score=0.78,
                visual_gender="male",
                visual_gender_confidence=0.92,
                backend="insightface_lip_fallback",
                lip_motion_score=0.04,
            ),
            5.0: ActiveSpeakerObservation(
                active_face_embedding=face_fem,
                active_score=0.82,
                visual_gender="female",
                visual_gender_confidence=0.95,
                backend="insightface_lip_fallback",
                lip_motion_score=0.04,
            ),
        }
    )
    vp = _StubVoiceprint([voice_m1, voice_m2, voice_fem, voice_res1, voice_res2])
    res = enroll_dynamic_audiovisual_cast(
        segments,
        video_path=video,
        audio_path=audio,
        asd_provider=asd,
        voiceprint_provider=vp,
    )

    assert res.post_merged_profiles == 1
    assert res.post_merged_clusters == 1
    assert res.enrolled_characters == 2
    assert res.segments[0].speaker == "CHAR_01"
    assert res.segments[1].speaker == "CHAR_01"
    assert res.segments[2].speaker == "CHAR_02"
    assert res.visual_gender_by_seg_id[2][0] == "female"
    # Longer residual cluster (SPEAKER_11, 2.5s) absorbs SPEAKER_10 (2.0s)
    assert res.segments[3].speaker == "SPEAKER_11"
    assert res.segments[4].speaker == "SPEAKER_11"

    stage_dir = tmp_path / "job" / "s03_asr_diarize"
    save_dynamic_cast_artifacts(res, stage_dir)
    blob = (stage_dir / "03b_dynamic_cast.json").read_text(encoding="utf-8")
    assert "SECRET_" not in blob
    assert '"post_merged_profiles": 1' in blob
    assert '"post_merged_clusters": 1' in blob


def test_dynamic_cast_contextual_inertia_preserves_monologue_speaker(tmp_path: Path) -> None:
    video = tmp_path / "movie.mp4"
    video.write_bytes(b"mp4")
    audio = tmp_path / "audio.wav"
    _write_tone_wav(audio, dur_sec=20.0)

    face_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    voice_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    voice_other = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    # seg 0 (off-screen, SPEAKER_02), seg 1 (on-screen CHAR_01, SPEAKER_02), seg 2 (SPEAKER_01)
    segments = [
        TranscriptSegment(id=0, start=2.0, end=4.0, speaker="SPEAKER_02", text="Back to camera."),
        TranscriptSegment(id=1, start=6.0, end=10.0, speaker="SPEAKER_02", text="On screen."),
        TranscriptSegment(id=2, start=14.0, end=17.0, speaker="SPEAKER_01", text="Other speaker."),
    ]
    asd = _StubASD(
        {
            6.0: ActiveSpeakerObservation(
                active_face_embedding=face_a,
                active_score=0.80,
                visual_gender="male",
                visual_gender_confidence=0.95,
                backend="insightface_lip_fallback",
                lip_motion_score=0.04,
            ),
        }
    )
    # Phase A: seg 1 -> voice_a; Phase B: seg 0 -> ambiguous (0.35 < 0.42), seg 2 -> voice_other
    ambiguous_a = np.array([0.35, 0.0, 0.93], dtype=np.float32)
    vp = _StubVoiceprint([voice_a, ambiguous_a, voice_other])
    res = enroll_dynamic_audiovisual_cast(
        segments,
        video_path=video,
        audio_path=audio,
        asd_provider=asd,
        voiceprint_provider=vp,
    )
    assert res.segments[0].speaker == "CHAR_01"
    assert res.segments[1].speaker == "CHAR_01"
    assert res.segments[2].speaker == "SPEAKER_01"


def test_dynamic_cast_rejects_silent_trailer_faces_and_merges_offscreen_narrator(
    tmp_path: Path,
) -> None:
    video = tmp_path / "trailer.mp4"
    video.write_bytes(b"mp4")
    audio = tmp_path / "audio.wav"
    _write_tone_wav(audio, dur_sec=14.0)

    face_m = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    face_f = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    # Two narrator clusters with cosine ~0.38 (>= 0.36 residual threshold, < 0.45 strict threshold)
    vp_n1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vp_n2 = np.array([0.38, 0.925, 0.0], dtype=np.float32)

    segments = [
        TranscriptSegment(id=0, start=0.0, end=2.0, speaker="SPEAKER_01", text="Narrator A1"),
        TranscriptSegment(id=1, start=2.5, end=3.4, speaker="SPEAKER_02", text="Narrator B1"),
        TranscriptSegment(id=2, start=4.0, end=6.5, speaker="SPEAKER_02", text="Narrator B2"),
    ]
    asd = _StubASD(
        {
            0.0: ActiveSpeakerObservation(
                active_face_embedding=face_m,
                active_score=0.0,
                visual_gender="male",
                visual_gender_confidence=0.95,
                backend="insightface_lip_fallback",
                lip_motion_score=0.0,
                track_frames=6,
            ),
            2.5: ActiveSpeakerObservation(
                active_face_embedding=face_f,
                active_score=0.0,
                visual_gender="female",
                visual_gender_confidence=0.95,
                backend="insightface_lip_fallback",
                lip_motion_score=0.0,
                track_frames=6,
            ),
            4.0: ActiveSpeakerObservation(
                active_face_embedding=face_f,
                active_score=0.48,
                visual_gender="female",
                visual_gender_confidence=0.95,
                backend="insightface_lip_fallback",
                lip_motion_score=0.005,
                track_frames=1,  # 1-frame flash must be rejected
            ),
        }
    )
    vp = _StubVoiceprint([vp_n1, vp_n2])
    res = enroll_dynamic_audiovisual_cast(
        segments,
        video_path=video,
        audio_path=audio,
        asd_provider=asd,
        voiceprint_provider=vp,
    )

    assert res.enrolled_characters == 0
    assert res.on_screen_segments == 0
    assert res.post_merged_clusters == 1
    # No silent-face visual_gender leakage onto off-screen narrator segments
    assert res.visual_gender_by_seg_id == {}
    # Longer SPEAKER_02 absorbs SPEAKER_01
    assert [s.speaker for s in res.segments] == ["SPEAKER_02", "SPEAKER_02", "SPEAKER_02"]


def test_dynamic_cast_no_visual_gender_confidence_inflation_and_short_merge(
    tmp_path: Path,
) -> None:
    import pytest

    from cine_pipeline.stages.dynamic_cast import DynamicCharacterProfile

    prof = DynamicCharacterProfile(char_id="CHAR_01")
    prof.visual_gender_votes["female"] = 0.50 * 0.9
    prof.visual_gender_dur_totals["female"] = 0.9
    g_label, g_conf = prof.resolved_visual_gender()
    assert g_label == "female"
    assert g_conf == pytest.approx(0.50, abs=0.01)

    video = tmp_path / "short_merge.mp4"
    video.write_bytes(b"mp4")
    audio = tmp_path / "short_merge.wav"
    _write_tone_wav(audio, dur_sec=8.0)

    f1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # Slightly different angle (0.34 < 0.38) + similar voice (0.40) -> short profile merges!
    f2 = np.array([0.34, 0.94, 0.0], dtype=np.float32)
    vp1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vp2 = np.array([0.40, 0.916, 0.0], dtype=np.float32)

    segments = [
        TranscriptSegment(id=0, start=0.0, end=2.5, speaker="SPEAKER_00", text="Main line."),
        TranscriptSegment(id=1, start=3.0, end=4.0, speaker="SPEAKER_00", text="Short."),
    ]
    asd = _StubASD(
        {
            0.0: ActiveSpeakerObservation(
                active_face_embedding=f1,
                active_score=0.8,
                visual_gender="male",
                visual_gender_confidence=0.95,
                backend="insightface_lip_fallback",
                lip_motion_score=0.04,
                track_frames=4,
            ),
            3.0: ActiveSpeakerObservation(
                active_face_embedding=f2,
                active_score=0.8,
                visual_gender="male",
                visual_gender_confidence=0.95,
                backend="insightface_lip_fallback",
                lip_motion_score=0.04,
                track_frames=4,
            ),
        }
    )
    vp = _StubVoiceprint([vp1, vp2])
    res = enroll_dynamic_audiovisual_cast(
        segments,
        video_path=video,
        audio_path=audio,
        asd_provider=asd,
        voiceprint_provider=vp,
    )
    assert res.enrolled_characters == 1
    assert [s.speaker for s in res.segments] == ["CHAR_01", "CHAR_01"]


def test_u10_offscreen_short_segment_not_absorbed_on_wespeaker_conflict(tmp_path: Path) -> None:
    from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider
    from cine_pipeline.providers.embeddings import BaseVoiceprintProvider
    from cine_pipeline.schemas import StageProviderConfig
    from cine_pipeline.stages.dynamic_cast import DynamicCastConfig, enroll_dynamic_audiovisual_cast

    class _MockASD(BaseActiveSpeakerProvider):
        def __init__(self) -> None:
            super().__init__(StageProviderConfig(provider_id="lr_asd", model_name="lr_asd"))

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def analyze_segment(
            self,
            video_path: Path,
            start_sec: float,
            end_sec: float,
            *,
            audio_path: Path | None = None,
        ) -> ActiveSpeakerObservation | None:
            del video_path, end_sec, audio_path
            if round(start_sec, 1) == 0.0:
                return ActiveSpeakerObservation(
                    active_face_embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    active_score=0.90,
                    visual_gender="male",
                    visual_gender_confidence=0.95,
                    backend="lr_asd",
                    lip_motion_score=0.05,
                    track_frames=5,
                )
            return None

    class _ConflictVP(BaseVoiceprintProvider):
        def __init__(self) -> None:
            super().__init__(StageProviderConfig(provider_id="wespeaker", model_name="wespeaker"))

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
            name = audio_path.name
            # Segment 1 (short 0.8s off-screen) has orthogonal voiceprint to CHAR_01 (Segment 0)
            if "00001" in name:
                return np.array([0.0, 1.0, 0.0], dtype=np.float32)
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"mp4")
    audio = tmp_path / "audio.wav"
    _write_tone_wav(audio, 4.0)

    segs = [
        TranscriptSegment(id=0, start=0.0, end=2.0, speaker="SPEAKER_00", text="Thor speaks."),
        TranscriptSegment(id=1, start=2.5, end=3.3, speaker="SPEAKER_00", text="Cap offscreen."),
    ]
    res = enroll_dynamic_audiovisual_cast(
        segs,
        video_path=video,
        audio_path=audio,
        asd_provider=_MockASD(),
        voiceprint_provider=_ConflictVP(),
        config=DynamicCastConfig(),
        tmp_dir=tmp_path,
    )
    assert res.segments[0].speaker == "CHAR_01"
    assert res.segments[1].speaker == "SPEAKER_00"


def test_u11_short_distinct_faces_do_not_merge(tmp_path: Path) -> None:
    from cine_pipeline.stages.dynamic_cast import (
        DynamicCastConfig,
        DynamicCharacterProfile,
        post_merge_dynamic_profiles,
    )

    del tmp_path
    p1 = DynamicCharacterProfile(
        char_id="CHAR_01",
        face_embeddings=[np.array([1.0, 0.0, 0.0], dtype=np.float32)],
        voice_embeddings=[np.array([1.0, 0.0, 0.0], dtype=np.float32)],
        on_screen_seg_ids=[0],
    )
    p2 = DynamicCharacterProfile(
        char_id="CHAR_02",
        face_embeddings=[np.array([0.05, 0.998, 0.0], dtype=np.float32)],
        voice_embeddings=[np.array([0.40, 0.916, 0.0], dtype=np.float32)],
        on_screen_seg_ids=[1],
    )
    merged_profs, _, merged_cnt = post_merge_dynamic_profiles(
        {"CHAR_01": p1, "CHAR_02": p2},
        {0: "CHAR_01", 1: "CHAR_02"},
        DynamicCastConfig(),
    )
    assert merged_cnt == 0
    assert len(merged_profs) == 2


def test_u11_substantial_residual_clusters_do_not_merge_at_038(tmp_path: Path) -> None:
    video = tmp_path / "resid.mp4"
    video.write_bytes(b"mp4")
    audio = tmp_path / "resid.wav"
    _write_tone_wav(audio, dur_sec=16.0)

    vp_n1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vp_n2 = np.array([0.38, 0.925, 0.0], dtype=np.float32)
    segments = [
        TranscriptSegment(id=0, start=0.0, end=6.0, speaker="SPEAKER_01", text="Narrator one."),
        TranscriptSegment(id=1, start=7.0, end=13.0, speaker="SPEAKER_02", text="Narrator two."),
    ]
    asd = _StubASD({})
    vp = _StubVoiceprint([vp_n1, vp_n2])
    res = enroll_dynamic_audiovisual_cast(
        segments,
        video_path=video,
        audio_path=audio,
        asd_provider=asd,
        voiceprint_provider=vp,
    )
    assert res.post_merged_clusters == 0
    assert [s.speaker for s in res.segments] == ["SPEAKER_01", "SPEAKER_02"]


def test_u11_dominant_char_recovers_residual_segments_from_same_cluster(tmp_path: Path) -> None:
    from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider
    from cine_pipeline.providers.embeddings import BaseVoiceprintProvider
    from cine_pipeline.schemas import StageProviderConfig

    class _MockASD(BaseActiveSpeakerProvider):
        def __init__(self) -> None:
            super().__init__(StageProviderConfig(provider_id="lr_asd", model_name="lr_asd"))

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def analyze_segment(
            self,
            video_path: Path,
            start_sec: float,
            end_sec: float,
            *,
            audio_path: Path | None = None,
        ) -> ActiveSpeakerObservation | None:
            del video_path, end_sec, audio_path
            if round(start_sec, 1) == 8.0:
                return ActiveSpeakerObservation(
                    active_face_embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    active_score=0.90,
                    visual_gender="male",
                    visual_gender_confidence=0.95,
                    backend="lr_asd",
                    lip_motion_score=0.05,
                    track_frames=5,
                )
            return None

    class _ClusterVP(BaseVoiceprintProvider):
        def __init__(self) -> None:
            super().__init__(StageProviderConfig(provider_id="wespeaker", model_name="wespeaker"))

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
            name = audio_path.name
            if "00000" in name or "SPEAKER_01" in name:
                return np.array([1.0, 0.0, 0.0], dtype=np.float32)
            if "00001" in name:
                return np.array([0.0, 1.0, 0.0], dtype=np.float32)
            # Residual SPEAKER_02 has cos ~0.35 with CHAR_01 (< 0.42 Phase B, >= 0.32 recovery)
            return np.array([0.35, 0.35, 0.869], dtype=np.float32)

    video = tmp_path / "thor_scene.mp4"
    video.write_bytes(b"mp4")
    audio = tmp_path / "thor_scene.wav"
    _write_tone_wav(audio, dur_sec=22.0)

    segs = [
        TranscriptSegment(id=0, start=0.0, end=6.0, speaker="SPEAKER_01", text="Intro line."),
        TranscriptSegment(id=1, start=8.0, end=16.0, speaker="SPEAKER_02", text="Thor main."),
        TranscriptSegment(id=2, start=17.0, end=20.0, speaker="SPEAKER_02", text="Thor tail."),
    ]
    res = enroll_dynamic_audiovisual_cast(
        segs,
        video_path=video,
        audio_path=audio,
        asd_provider=_MockASD(),
        voiceprint_provider=_ClusterVP(),
        tmp_dir=tmp_path,
    )
    assert [s.speaker for s in res.segments] == ["SPEAKER_01", "CHAR_01", "CHAR_01"]


def test_dynamic_cast_prunes_unconfirmed_micro_char_and_keeps_distinct_voice(
    tmp_path: Path,
) -> None:
    video = tmp_path / "micro_prune.mp4"
    video.write_bytes(b"mp4")
    audio = tmp_path / "micro_prune.wav"
    _write_tone_wav(audio, dur_sec=14.0)

    face_main = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    face_side = np.array([0.05, 0.998, 0.0], dtype=np.float32)  # face_sim < 0.20 (side angle)
    face_other = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    vp_main = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # Side-angle short line has cos=0.38 (>= 0.36 micro merge threshold) -> merges into CHAR_01
    vp_side = np.array([0.38, 0.925, 0.0], dtype=np.float32)
    # Distinct short voice has cos=0.0 (< 0.25) -> kept as separate CHAR_02
    vp_distinct = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    segs = [
        TranscriptSegment(id=0, start=0.0, end=2.0, speaker="SPEAKER_00", text="Main one."),
        TranscriptSegment(id=1, start=2.5, end=4.5, speaker="SPEAKER_00", text="Main two."),
        TranscriptSegment(id=2, start=5.0, end=6.2, speaker="SPEAKER_01", text="Side shot."),
        TranscriptSegment(id=3, start=7.0, end=8.2, speaker="SPEAKER_02", text="Distinct."),
    ]
    asd = _StubASD(
        {
            0.0: ActiveSpeakerObservation(
                active_face_embedding=face_main,
                active_score=0.85,
                visual_gender="male",
                visual_gender_confidence=0.95,
                backend="lr_asd",
                lip_motion_score=0.05,
                track_frames=4,
            ),
            2.5: ActiveSpeakerObservation(
                active_face_embedding=face_main,
                active_score=0.85,
                visual_gender="male",
                visual_gender_confidence=0.95,
                backend="lr_asd",
                lip_motion_score=0.05,
                track_frames=4,
            ),
            5.0: ActiveSpeakerObservation(
                active_face_embedding=face_side,
                active_score=0.85,
                visual_gender="male",
                visual_gender_confidence=0.95,
                backend="lr_asd",
                lip_motion_score=0.05,
                track_frames=4,
            ),
            7.0: ActiveSpeakerObservation(
                active_face_embedding=face_other,
                active_score=0.85,
                visual_gender="male",
                visual_gender_confidence=0.95,
                backend="lr_asd",
                lip_motion_score=0.05,
                track_frames=4,
            ),
        }
    )
    vp = _StubVoiceprint([vp_main, vp_main, vp_side, vp_distinct])
    res = enroll_dynamic_audiovisual_cast(
        segs,
        video_path=video,
        audio_path=audio,
        asd_provider=asd,
        voiceprint_provider=vp,
        tmp_dir=tmp_path,
    )
    assert res.enrolled_characters == 2
    assert res.pruned_micro_profiles == 1
    assert [s.speaker for s in res.segments] == ["CHAR_01", "CHAR_01", "CHAR_01", "CHAR_02"]
    # Face centroid of CHAR_01 must not be contaminated by side-angle face_side
    assert float(np.dot(res.profiles["CHAR_01"].face_centroid, face_main)) > 0.99
