"""Unit tests for triple-signal matcher, S04c stage, and Zero-Spoiler telemetry."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.providers import BaseFaceProvider, BaseVoiceprintProvider, ProviderRegistry
from cine_pipeline.schemas import (
    FilmGlossary,
    ModelsProfileConfig,
    PipelineJobConfig,
    PipelineStage,
    SpeakerProfile,
    StageProviderConfig,
    TranscriptRawResult,
    TranscriptSegment,
    VoiceBankEntry,
    VoiceEntryType,
)
from cine_pipeline.stages.s04c_voice_match import run_s04c_voice_match
from cine_pipeline.state import StateStore
from cine_pipeline.voice_bank import (
    VoiceBankStore,
    match_speakers_to_voice_bank,
    solve_bipartite_assignment,
)


def _write_pcm_wav(path: Path, duration_sec: float = 4.0, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(duration_sec * sample_rate))
    samples = np.zeros(n_samples, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


class StubVoiceprintProvider(BaseVoiceprintProvider):
    def __init__(
        self,
        config: StageProviderConfig,
        *,
        vectors_by_index: list[npt.NDArray[np.float32]],
        **kwargs: Any,
    ) -> None:
        super().__init__(config, **kwargs)
        self.vectors_by_index = vectors_by_index
        self.calls = 0
        self.unloaded = False

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "stub_vp")

    def extract_voiceprint(self, _audio_path: Path) -> npt.NDArray[np.float32]:
        idx = min(self.calls, len(self.vectors_by_index) - 1)
        self.calls += 1
        return self.vectors_by_index[idx]

    def unload(self) -> None:
        self.unloaded = True


class StubFaceProvider(BaseFaceProvider):
    def __init__(
        self,
        config: StageProviderConfig,
        *,
        frames_sequence: list[list[npt.NDArray[np.float32]]],
        **kwargs: Any,
    ) -> None:
        super().__init__(config, **kwargs)
        self.frames_sequence = frames_sequence
        self.calls = 0
        self.unloaded = False

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "stub_face")

    def extract_face_embeddings(self, _image_path: Path) -> list[npt.NDArray[np.float32]]:
        idx = min(self.calls, len(self.frames_sequence) - 1)
        self.calls += 1
        return self.frames_sequence[idx]

    def unload(self) -> None:
        self.unloaded = True


def _save_npy(store: VoiceBankStore, rel_posix: str, vec: list[float]) -> str:
    target = store.resolve_asset_path(rel_posix)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, np.array(vec, dtype=np.float32))
    return rel_posix


def test_face_only_ratio_threshold_035_rejected_045_accepted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = VoiceBankStore(tmp_path / "voice_bank")
    actor_emb = _save_npy(store, "cast/actor_a/face.npy", [1.0, 0.0, 0.0])
    store.upsert_entry(
        VoiceBankEntry(
            id="actor_a",
            display_name="Actor A",
            gender="male",
            ru_ref_wav="cast/actor_a/ru_ref.wav",
            ru_ref_text="Фраза",
            face_embedding_npy=actor_emb,
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_male",
            display_name="Male Archetype",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            ru_ref_wav="archetypes/arch_male/ru_ref.wav",
            ru_ref_text="Архетип",
        )
    )

    video = tmp_path / "movie.mp4"
    video.write_bytes(b"dummy")
    monkeypatch.setattr(
        "cine_pipeline.voice_bank.matcher.shutil.which",
        lambda name: "ffmpeg" if name == "ffmpeg" else None,
    )

    def fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        Path(cmd[-1]).write_bytes(b"jpg")
        return None

    monkeypatch.setattr("cine_pipeline.voice_bank.matcher.subprocess.run", fake_run)

    segments = [
        TranscriptSegment(id=0, start=0.0, end=5.0, speaker="SPEAKER_00", text="Hello there"),
    ]
    glossary = FilmGlossary(
        speakers=[SpeakerProfile(speaker_id="SPEAKER_00", gender="male", character_name="Actor A")]
    )

    # 7/20 = 0.35 < 0.40 -> face-only MUST be rejected even with gender+name context bonus!
    match_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    miss_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    frames_035 = [[match_vec]] * 7 + [[miss_vec]] * 13
    face_035 = StubFaceProvider(
        StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
        frames_sequence=frames_035,
    )
    res_035 = match_speakers_to_voice_bank(
        segments=segments,
        store=store,
        glossary=glossary,
        input_video=video,
        face_provider=face_035,
        num_keyframes=20,
    )
    assert res_035.assignments[0].voice_entry_id == "arch_male"
    assert res_035.assignments[0].is_fallback_archetype is True
    assert res_035.matched_cast_count == 0

    # 9/20 = 0.45 >= 0.40 -> accepted!
    frames_045 = [[match_vec]] * 9 + [[miss_vec]] * 11
    face_045 = StubFaceProvider(
        StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
        frames_sequence=frames_045,
    )
    res_045 = match_speakers_to_voice_bank(
        segments=segments,
        store=store,
        glossary=glossary,
        input_video=video,
        face_provider=face_045,
        num_keyframes=20,
    )
    assert res_045.assignments[0].voice_entry_id == "actor_a"
    assert res_045.assignments[0].is_fallback_archetype is False
    assert res_045.assignments[0].signals.face_match_ratio == pytest.approx(0.45, abs=1e-4)
    assert res_045.matched_by_face_count == 1


def test_bipartite_1_to_1_conflict_and_rumor_and_empty_archetype_fallback(
    tmp_path: Path,
) -> None:
    # Verify non-greedy Hungarian optimality directly as well:
    # spk0: [0.9, 0.8], spk1: [0.85, 0.1] -> spk0->cast1 (0.8) + spk1->cast0 (0.85) = 1.65!
    pairs = solve_bipartite_assignment(np.array([[0.9, 0.8], [0.85, 0.1]], dtype=np.float64))
    assert pairs == [(0, 1), (1, 0)]

    store = VoiceBankStore(tmp_path / "voice_bank")
    vp_a = _save_npy(store, "cast/star_a/vp.npy", [1.0, 0.0, 0.0])
    vp_b = _save_npy(store, "cast/rumor_b/vp.npy", [0.6, 0.8, 0.0])
    store.upsert_entry(
        VoiceBankEntry(
            id="star_a",
            display_name="Star A",
            is_rumor=False,
            gender="female",
            ru_ref_wav="cast/star_a/ru_ref.wav",
            ru_ref_text="Привет",
            en_voiceprint_npy=vp_a,
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="rumor_b",
            display_name="Rumor B",
            is_rumor=True,
            gender="female",
            ru_ref_wav="cast/rumor_b/ru_ref.wav",
            ru_ref_text="Слух",
            en_voiceprint_npy=vp_b,
        )
    )

    wav_path = tmp_path / "asr.wav"
    _write_pcm_wav(wav_path, duration_sec=6.0)
    segments = [
        TranscriptSegment(id=0, start=0.0, end=2.0, speaker="SPEAKER_00", text="First speaker"),
        TranscriptSegment(id=1, start=2.0, end=4.0, speaker="SPEAKER_01", text="Second speaker"),
        TranscriptSegment(id=2, start=4.0, end=6.0, speaker="SPEAKER_02", text="Third speaker"),
    ]

    # SPEAKER_00 matches star_a (0.98) and rumor_b (~0.77)
    # SPEAKER_01 matches star_a (0.85) and rumor_b (0.51 < 0.55)
    # Optimal 1-to-1 assigns star_a -> SPEAKER_01 and rumor_b -> SPEAKER_00!
    # SPEAKER_02 has orthogonal vector -> unmatched (empty archetypes/ -> voice_entry_id=None).
    vp_provider = StubVoiceprintProvider(
        StageProviderConfig(provider_id="pyannote", model_name="wespeaker"),
        vectors_by_index=[
            np.array([0.98, 0.199, 0.0], dtype=np.float32),
            np.array([0.85, -0.526, 0.0], dtype=np.float32),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
        ],
    )
    res = match_speakers_to_voice_bank(
        segments=segments,
        store=store,
        audio_path=wav_path,
        voiceprint_provider=vp_provider,
        allow_rumor_voices=True,
    )
    by_spk = {a.speaker_id: a for a in res.assignments}
    assert by_spk["SPEAKER_00"].voice_entry_id == "rumor_b"
    assert by_spk["SPEAKER_00"].is_rumor is True
    assert by_spk["SPEAKER_01"].voice_entry_id == "star_a"
    assert by_spk["SPEAKER_02"].voice_entry_id is None
    assert by_spk["SPEAKER_02"].match_method == "unmatched"
    assert res.matched_cast_count == 2
    assert res.matched_rumor_count == 1
    assert res.fallback_archetype_count == 0


def test_archetype_fallback_round_robin_by_gender(tmp_path: Path) -> None:
    store = VoiceBankStore(tmp_path / "voice_bank")
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_f1",
            display_name="Female 1",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="female",
            ru_ref_wav="archetypes/arch_f1/ru_ref.wav",
            ru_ref_text="Ж1",
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_f2",
            display_name="Female 2",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="female",
            ru_ref_wav="archetypes/arch_f2/ru_ref.wav",
            ru_ref_text="Ж2",
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_m1",
            display_name="Male 1",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            ru_ref_wav="archetypes/arch_m1/ru_ref.wav",
            ru_ref_text="М1",
        )
    )

    segments = [
        TranscriptSegment(id=0, start=0.0, end=1.0, speaker="SPEAKER_00", text="One"),
        TranscriptSegment(id=1, start=1.0, end=2.0, speaker="SPEAKER_01", text="Two"),
        TranscriptSegment(id=2, start=2.0, end=3.0, speaker="SPEAKER_02", text="Three"),
    ]
    glossary = FilmGlossary(
        speakers=[
            SpeakerProfile(speaker_id="SPEAKER_00", gender="female"),
            SpeakerProfile(speaker_id="SPEAKER_01", gender="female"),
            SpeakerProfile(speaker_id="SPEAKER_02", gender="male"),
        ]
    )
    res = match_speakers_to_voice_bank(segments=segments, store=store, glossary=glossary)
    by_spk = {a.speaker_id: a for a in res.assignments}
    assert by_spk["SPEAKER_00"].voice_entry_id == "arch_f1"
    assert by_spk["SPEAKER_01"].voice_entry_id == "arch_f2"
    assert by_spk["SPEAKER_02"].voice_entry_id == "arch_m1"
    assert res.fallback_archetype_count == 3


def test_run_s04c_checkpoint_unload_and_zero_spoiler_audit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_name = "SECRET_CHARACTER_NAME"
    secret_ref = "SECRET_REF_LINE"

    bank_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(bank_dir)
    vp_rel = _save_npy(store, "cast/hero/en_vp.npy", [1.0, 0.0, 0.0])
    face_rel = _save_npy(store, "cast/hero/face.npy", [0.0, 1.0, 0.0])
    store.upsert_entry(
        VoiceBankEntry(
            id="hero",
            display_name=secret_name,
            aliases=[secret_name],
            gender="male",
            ru_ref_wav="cast/hero/ru_ref.wav",
            ru_ref_text=secret_ref,
            en_voiceprint_npy=vp_rel,
            face_embedding_npy=face_rel,
        )
    )

    job_dir = tmp_path / "work" / "job1"
    wav_path = job_dir / "s02_audio_stems" / "asr_16k_mono.wav"
    _write_pcm_wav(wav_path, duration_sec=4.0)
    video_path = tmp_path / "movie.mkv"
    video_path.write_bytes(b"video")

    monkeypatch.setattr(
        "cine_pipeline.voice_bank.matcher.shutil.which",
        lambda name: "ffmpeg" if name == "ffmpeg" else None,
    )
    monkeypatch.setattr(
        "cine_pipeline.voice_bank.matcher.subprocess.run",
        lambda cmd, **_kwargs: Path(cmd[-1]).write_bytes(b"jpg"),
    )

    glossary = FilmGlossary(
        speakers=[
            SpeakerProfile(speaker_id="SPEAKER_00", character_name=secret_name, gender="male")
        ]
    )
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "glossary.json").write_text(glossary.model_dump_json(indent=2), encoding="utf-8")

    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(id=0, start=0.0, end=3.5, speaker="SPEAKER_00", text="Dialogue"),
        ],
        unique_speakers=1,
    )

    vp_stub = StubVoiceprintProvider(
        StageProviderConfig(provider_id="pyannote", model_name="wespeaker"),
        vectors_by_index=[np.array([1.0, 0.0, 0.0], dtype=np.float32)],
    )
    face_stub = StubFaceProvider(
        StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
        frames_sequence=[[np.array([0.0, 1.0, 0.0], dtype=np.float32)]],
    )

    registry = ProviderRegistry(ModelsProfileConfig())
    registry.register_instance("voiceprint", vp_stub)
    registry.register_instance("face_recognition", face_stub)

    job_cfg = PipelineJobConfig(
        job_id="job1",
        input_video=str(video_path),
        work_dir=str(tmp_path / "work"),
        voice_bank_dir=str(bank_dir),
        blind_mode=True,
    )

    log_path = job_dir / "pipeline.log"
    health_path = job_dir / "health_report.json"
    logger = BlindLogger(job_id="job1", blind_mode=True, log_path=log_path)

    with StateStore(job_dir / "state.db") as state:
        res1 = run_s04c_voice_match(job_cfg, job_dir, transcript, registry, state, logger)
        assert vp_stub.unloaded is True
        assert face_stub.unloaded is True
        assert state.is_done(PipelineStage.VOICE_MATCH.value) is True
        assert (job_dir / "speaker_voice_map.json").exists()
        assert res1.matched_cast_count == 1
        assert res1.assignments[0].match_method == "triple"

        # Second call skips cleanly via checkpoint.
        vp_stub.calls = 0
        res2 = run_s04c_voice_match(job_cfg, job_dir, transcript, registry, state, logger)
        assert vp_stub.calls == 0
        assert res2.matched_cast_count == 1

    logger.write_health_report(health_path)
    captured = capsys.readouterr()
    log_text = log_path.read_text(encoding="utf-8")
    health_text = health_path.read_text(encoding="utf-8")
    health_data = json.loads(health_text)

    assert health_data["voice_bank_matched"] == 1
    for text_blob in (captured.out, captured.err, log_text, health_text):
        assert secret_name not in text_blob
        assert secret_ref not in text_blob


def test_s04c_resolve_speaker_audio_prefers_s02_canonical_stems_over_source_audio(
    tmp_path: Path,
) -> None:
    from cine_pipeline.stages.s04c_voice_match import _resolve_speaker_audio_path

    job_dir = tmp_path / "job"
    src_audio = job_dir / "s01_extract" / "source_audio.wav"
    src_audio.parent.mkdir(parents=True, exist_ok=True)
    src_audio.write_bytes(b"RIFF_NOISY")

    canonical_asr = job_dir / "s02_audio_stems" / "04_asr_16k_mono.wav"
    canonical_asr.parent.mkdir(parents=True, exist_ok=True)
    canonical_asr.write_bytes(b"RIFF_CLEAN_16K")

    with StateStore(job_dir / "state.db") as state:
        assert _resolve_speaker_audio_path(job_dir, state) == canonical_asr
        state.save_artifact(
            "s02_audio_stems",
            "asr_16k_mono",
            "s02_audio_stems/04_asr_16k_mono.wav",
        )
        assert _resolve_speaker_audio_path(job_dir, state) == canonical_asr


def test_voice_matcher_hard_gender_protection_blocks_opposite_sex(tmp_path: Path) -> None:
    from cine_pipeline.voice_bank import match_speakers_to_voice_bank

    bank_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(bank_dir)
    _write_pcm_wav(store.resolve_asset_path("cast/male_actor/ru_ref.wav"), 2.0)
    _write_pcm_wav(store.resolve_asset_path("archetypes/female_arch/ru_ref.wav"), 2.0)
    vp_male = store.resolve_asset_path("cast/male_actor/vp.npy")
    vp_male.parent.mkdir(parents=True, exist_ok=True)
    np.save(vp_male, np.array([1.0, 0.0, 0.0], dtype=np.float32))

    store.upsert_entry(
        VoiceBankEntry(
            id="male_actor",
            display_name="Male Actor",
            entry_type=VoiceEntryType.CAST,
            gender="male",
            ru_ref_wav="cast/male_actor/ru_ref.wav",
            ru_ref_text="Привет",
            en_voiceprint_npy="cast/male_actor/vp.npy",
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="female_arch",
            display_name="Female Archetype",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="female",
            ru_ref_wav="archetypes/female_arch/ru_ref.wav",
            ru_ref_text="Привет",
        )
    )

    audio_path = tmp_path / "audio.wav"
    _write_pcm_wav(audio_path, 3.0)
    # Even with identical voiceprint (score=1.0), female speaker MUST NOT get male_actor
    vp_stub = StubVoiceprintProvider(
        StageProviderConfig(provider_id="pyannote", model_name="wespeaker"),
        vectors_by_index=[np.array([1.0, 0.0, 0.0], dtype=np.float32)],
    )
    segments = [
        TranscriptSegment(
            id=0,
            start=0.0,
            end=2.5,
            speaker="SPEAKER_00_F",
            text="Hello",
            detected_gender="female",
            gender_confidence=0.95,
        )
    ]
    res = match_speakers_to_voice_bank(
        segments=segments,
        store=store,
        audio_path=audio_path,
        voiceprint_provider=vp_stub,
    )
    assert res.matched_cast_count == 0
    assert res.fallback_archetype_count == 1
    assert res.assignments[0].voice_entry_id == "female_arch"


def test_voice_matcher_prefers_hybrid_gender_and_asd_active_face_and_logs_archetypes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cine_pipeline.providers import ActiveSpeakerObservation, BaseActiveSpeakerProvider

    bank_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(bank_dir)
    _write_pcm_wav(store.resolve_asset_path("archetypes/arch_f/ru_ref.wav"), 2.0)
    _write_pcm_wav(store.resolve_asset_path("archetypes/arch_m/ru_ref.wav"), 2.0)
    face_f = _save_npy(store, "cast/heroine/face.npy", [0.0, 1.0, 0.0])
    _write_pcm_wav(store.resolve_asset_path("cast/heroine/ru_ref.wav"), 2.0)

    store.upsert_entry(
        VoiceBankEntry(
            id="heroine",
            display_name="Heroine",
            entry_type=VoiceEntryType.CAST,
            gender="female",
            ru_ref_wav="cast/heroine/ru_ref.wav",
            ru_ref_text="Привет",
            face_embedding_npy=face_f,
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_f",
            display_name="Female Arch",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="female",
            ru_ref_wav="archetypes/arch_f/ru_ref.wav",
            ru_ref_text="Ж",
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_m",
            display_name="Male Arch",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            ru_ref_wav="archetypes/arch_m/ru_ref.wav",
            ru_ref_text="М",
        )
    )

    # Wrong LLM profile says "male", but acoustic/hybrid segments say "female" -> female wins!
    glossary = FilmGlossary(
        speakers=[
            SpeakerProfile(speaker_id="SPEAKER_00", gender="male"),
            SpeakerProfile(speaker_id="SPEAKER_01", gender="male"),
        ]
    )
    segments = [
        TranscriptSegment(
            id=0,
            start=0.0,
            end=2.5,
            speaker="SPEAKER_00",
            text="Line A",
            detected_gender="female",
            gender_confidence=0.90,
        ),
        TranscriptSegment(
            id=1,
            start=3.0,
            end=5.5,
            speaker="SPEAKER_00",
            text="Line B",
            detected_gender="female",
            gender_confidence=0.88,
        ),
        TranscriptSegment(
            id=2,
            start=6.0,
            end=8.5,
            speaker="SPEAKER_00",
            text="Line C",
            detected_gender="female",
            gender_confidence=0.92,
        ),
        TranscriptSegment(
            id=3,
            start=9.0,
            end=11.0,
            speaker="SPEAKER_01",
            text="Line D",
            detected_gender="female",
            gender_confidence=0.85,
        ),
    ]

    class _StubASD(BaseActiveSpeakerProvider):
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
            del video_path, start_sec, end_sec, audio_path
            return ActiveSpeakerObservation(
                active_face_embedding=np.array([0.0, 1.0, 0.0], dtype=np.float32),
                active_score=0.85,
                visual_gender="female",
                visual_gender_confidence=0.95,
                backend="insightface_lip_fallback",
            )

    job_dir = tmp_path / "work" / "job_asd_s04c"
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "glossary.json").write_text(glossary.model_dump_json(indent=2), encoding="utf-8")
    video = tmp_path / "movie.mp4"
    video.write_bytes(b"video")
    monkeypatch.setattr(
        "cine_pipeline.voice_bank.matcher.shutil.which",
        lambda name: "ffmpeg" if name == "ffmpeg" else None,
    )
    monkeypatch.setattr(
        "cine_pipeline.voice_bank.matcher.subprocess.run",
        lambda cmd, **_kwargs: Path(cmd[-1]).write_bytes(b"jpg"),
    )

    transcript = TranscriptRawResult(segments=segments, unique_speakers=2)
    face_stub = StubFaceProvider(
        StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
        frames_sequence=[[np.array([1.0, 0.0, 0.0], dtype=np.float32)]],
    )
    asd_stub = _StubASD(StageProviderConfig(provider_id="lr_asd", model_name="lr-asd-ava"))
    reg = ProviderRegistry(ModelsProfileConfig())
    reg.register_instance("face_recognition", face_stub)
    reg.register_instance("active_speaker", asd_stub)

    job_cfg = PipelineJobConfig(
        job_id="job_asd_s04c",
        input_video=str(video),
        work_dir=str(tmp_path / "work"),
        voice_bank_dir=str(bank_dir),
        blind_mode=True,
    )
    logger = BlindLogger(job_id="job_asd_s04c", blind_mode=True)
    with StateStore(job_dir / "state.db") as state:
        res = run_s04c_voice_match(job_cfg, job_dir, transcript, reg, state, logger)

    by_spk = {a.speaker_id: a for a in res.assignments}
    assert by_spk["SPEAKER_00"].voice_entry_id == "heroine"
    assert by_spk["SPEAKER_01"].voice_entry_id == "arch_f"
    assert logger.health.voice_bank_matched == 1
    assert logger.health.voice_bank_archetypes_assigned == 1


def test_archetype_priority_by_duration_cross_age_expansion_adjacency_and_pitch_shifts(
    tmp_path: Path,
) -> None:
    store = VoiceBankStore(tmp_path / "voice_bank")
    for entry in (
        VoiceBankEntry(
            id="arch_m_adult",
            display_name="Male Adult",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            age_group="adult",
            ru_ref_wav="archetypes/arch_m_adult/ru_ref.wav",
            ru_ref_text="МА",
        ),
        VoiceBankEntry(
            id="arch_m_young",
            display_name="Male Young",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            age_group="young",
            ru_ref_wav="archetypes/arch_m_young/ru_ref.wav",
            ru_ref_text="МЮ",
        ),
        VoiceBankEntry(
            id="arch_m_child",
            display_name="Male Child",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            age_group="child",
            ru_ref_wav="archetypes/arch_m_child/ru_ref.wav",
            ru_ref_text="МР",
        ),
    ):
        store.upsert_entry(entry)

    # 4 adult male speakers vs 2 non-child male archetypes:
    # SPEAKER_02 speaks longest (8s) -> gets arch_m_adult (0.0 st)
    # SPEAKER_01 speaks 2nd (5s) -> gets arch_m_young (0.0 st, cross-age expansion)
    # SPEAKER_00 speaks 3rd (2s) & adjacent to SPEAKER_02 -> gets arch_m_young (-1.5 st)
    # SPEAKER_03 speaks 4th (1s) & adjacent to SPEAKER_01 -> gets arch_m_adult (-1.5 st)
    segments = [
        TranscriptSegment(id=0, start=0.0, end=2.0, speaker="SPEAKER_00", text="Short"),
        TranscriptSegment(id=1, start=2.5, end=10.5, speaker="SPEAKER_02", text="Lead"),
        TranscriptSegment(id=2, start=20.0, end=25.0, speaker="SPEAKER_01", text="Second"),
        TranscriptSegment(id=3, start=25.5, end=26.5, speaker="SPEAKER_03", text="Minor"),
    ]
    glossary = FilmGlossary(
        speakers=[
            SpeakerProfile(speaker_id=f"SPEAKER_{i:02d}", gender="male", age_group="adult")
            for i in range(4)
        ]
    )
    res = match_speakers_to_voice_bank(segments=segments, store=store, glossary=glossary)
    by_spk = {a.speaker_id: a for a in res.assignments}

    assert by_spk["SPEAKER_02"].voice_entry_id == "arch_m_adult"
    assert by_spk["SPEAKER_02"].pitch_semitones == 0.0
    assert by_spk["SPEAKER_01"].voice_entry_id == "arch_m_young"
    assert by_spk["SPEAKER_01"].pitch_semitones == 0.0
    assert by_spk["SPEAKER_00"].voice_entry_id == "arch_m_young"
    assert by_spk["SPEAKER_00"].pitch_semitones == -1.5
    assert by_spk["SPEAKER_03"].voice_entry_id == "arch_m_adult"
    assert by_spk["SPEAKER_03"].pitch_semitones == -1.5
    assert all(a.voice_entry_id != "arch_m_child" for a in res.assignments)


def test_s04c_matches_enriched_cast_with_dynamic_cast_char_and_offscreen_speaker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cine_pipeline.voice_bank import enrich_voice_bank_entry

    bank_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(bank_dir)
    _write_pcm_wav(store.resolve_asset_path("cast/tony_stark/ru_ref.wav"), 2.0)
    _write_pcm_wav(store.resolve_asset_path("cast/jarvis/ru_ref.wav"), 2.0)
    store.upsert_entry(
        VoiceBankEntry(
            id="tony_stark",
            display_name="Tony Stark",
            entry_type=VoiceEntryType.CAST,
            gender="male",
            ru_ref_wav="cast/tony_stark/ru_ref.wav",
            ru_ref_text="Привет.",
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="jarvis",
            display_name="Jarvis",
            entry_type=VoiceEntryType.CAST,
            gender="male",
            ru_ref_wav="cast/jarvis/ru_ref.wav",
            ru_ref_text="Слушаюсь.",
        )
    )

    en_tony = tmp_path / "tony_en.wav"
    en_jarvis = tmp_path / "jarvis_en.wav"
    _write_pcm_wav(en_tony, 2.0)
    _write_pcm_wav(en_jarvis, 2.0)
    photo_tony = tmp_path / "tony.jpg"
    photo_tony.write_bytes(b"jpg")

    monkeypatch.setattr(
        "cine_pipeline.voice_bank.extractor.shutil.which",
        lambda name: "ffmpeg" if name == "ffmpeg" else None,
    )
    monkeypatch.setattr(
        "cine_pipeline.voice_bank.extractor.subprocess.run",
        lambda cmd, **_kw: Path(cmd[-1]).write_bytes(b"RIFF_WAV"),
    )

    vec_tony_face = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vec_tony_voice = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vec_jarvis_voice = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    enrich_voice_bank_entry(
        store=store,
        entry_id="tony_stark",
        face_images=[photo_tony],
        face_provider=StubFaceProvider(
            StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
            frames_sequence=[[vec_tony_face]],
        ),
        en_source_path=en_tony,
        voiceprint_provider=StubVoiceprintProvider(
            StageProviderConfig(provider_id="pyannote", model_name="wespeaker"),
            vectors_by_index=[vec_tony_voice],
        ),
    )
    enrich_voice_bank_entry(
        store=store,
        entry_id="jarvis",
        en_source_path=en_jarvis,
        voiceprint_provider=StubVoiceprintProvider(
            StageProviderConfig(provider_id="pyannote", model_name="wespeaker"),
            vectors_by_index=[vec_jarvis_voice],
        ),
    )

    job_dir = tmp_path / "work" / "job_enriched"
    asr_wav = job_dir / "s02_audio_stems" / "04_asr_16k_mono.wav"
    _write_pcm_wav(asr_wav, 6.0)
    s03_dir = job_dir / "s03_asr_diarize"
    s03_dir.mkdir(parents=True, exist_ok=True)
    # CHAR_01 has precomputed face + voice centroids from S03 dynamic cast
    np.savez(
        s03_dir / "03b_dynamic_cast_embeddings.npz",
        face__CHAR_01=vec_tony_face,
        voice__CHAR_01=vec_tony_voice,
    )

    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=2.5,
                speaker="CHAR_01",
                text="On screen",
                detected_gender="male",
            ),
            TranscriptSegment(
                id=1,
                start=3.0,
                end=5.5,
                speaker="SPEAKER_02",
                text="Off screen",
                detected_gender="male",
            ),
        ],
        unique_speakers=2,
    )
    # Live voiceprint stub for off-screen SPEAKER_02 (CHAR_01 uses precomputed voice__CHAR_01)
    live_vp = StubVoiceprintProvider(
        StageProviderConfig(provider_id="pyannote", model_name="wespeaker"),
        vectors_by_index=[vec_jarvis_voice],
    )
    reg = ProviderRegistry(ModelsProfileConfig())
    reg.register_instance("voiceprint", live_vp)

    job_cfg = PipelineJobConfig(
        job_id="job_enriched",
        input_video="",
        work_dir=str(tmp_path / "work"),
        voice_bank_dir=str(bank_dir),
        blind_mode=True,
    )
    with StateStore(job_dir / "state.db") as state:
        res = run_s04c_voice_match(
            job_cfg, job_dir, transcript, reg, state, BlindLogger(job_id="job_enriched")
        )

    by_spk = {a.speaker_id: a for a in res.assignments}
    assert by_spk["CHAR_01"].voice_entry_id == "tony_stark"
    assert by_spk["CHAR_01"].match_method == "triple"
    assert by_spk["SPEAKER_02"].voice_entry_id == "jarvis"
    assert by_spk["SPEAKER_02"].match_method == "voice_context"
    assert res.matched_cast_count == 2
    assert res.matched_by_face_count == 1
    assert res.matched_by_voice_count == 2
    assert live_vp.unloaded is True


def test_matcher_excludes_empty_frames_and_falls_back_from_bad_precomputed_face(
    tmp_path: Path,
) -> None:
    bank_dir = tmp_path / "vb"
    store = VoiceBankStore(bank_dir)
    _write_pcm_wav(store.resolve_asset_path("cast/thor/ru_ref.wav"), 2.0)
    thor_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    thor_face_npy = _save_npy(store, "cast/thor/face.npy", thor_vec.tolist())
    store.upsert_entry(
        VoiceBankEntry(
            id="thor",
            display_name="Thor",
            gender="male",
            ru_ref_wav="cast/thor/ru_ref.wav",
            ru_ref_text="Я Тор.",
            face_embedding_npy=thor_face_npy,
        )
    )

    dummy_video = tmp_path / "clip.mp4"
    dummy_video.write_bytes(b"mp4")
    # 12 frames: 9 frames have NO faces ([]), 2 frames have Thor, 1 frame has non-Thor face
    wrong_face = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    frames_seq: list[list[npt.NDArray[np.float32]]] = (
        [[]] * 9 + [[thor_vec], [thor_vec], [wrong_face]]
    )
    bad_precomputed = {"CHAR_01": wrong_face}

    res = match_speakers_to_voice_bank(
        segments=[
            TranscriptSegment(
                id=0, start=0.0, end=5.0, speaker="CHAR_01", text="Line", detected_gender="male"
            )
        ],
        store=store,
        input_video=dummy_video,
        face_provider=StubFaceProvider(
            StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
            frames_sequence=frames_seq,
        ),
        precomputed_face_embeddings=bad_precomputed,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res.matched_cast_count == 1
    assert res.assignments[0].voice_entry_id == "thor"
    assert res.assignments[0].signals.face_frames_checked == 3
    assert res.assignments[0].signals.face_match_ratio == pytest.approx(2.0 / 3.0, abs=0.01)


def test_matcher_skips_multiface_frames_without_asd_and_blocks_opposite_gender_precomputed(
    tmp_path: Path,
) -> None:
    bank_dir = tmp_path / "vb"
    store = VoiceBankStore(bank_dir)
    _write_pcm_wav(store.resolve_asset_path("cast/natasha/ru_ref.wav"), 2.0)
    _write_pcm_wav(store.resolve_asset_path("cast/tony/ru_ref.wav"), 2.0)
    _write_pcm_wav(store.resolve_asset_path("archetypes/arch_male/ru_ref.wav"), 2.0)

    nat_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tony_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    store.upsert_entry(
        VoiceBankEntry(
            id="natasha",
            display_name="Natasha",
            gender="female",
            ru_ref_wav="cast/natasha/ru_ref.wav",
            ru_ref_text="Наташа.",
            face_embedding_npy=_save_npy(store, "cast/natasha/face.npy", nat_vec.tolist()),
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="tony",
            display_name="Tony",
            gender="male",
            ru_ref_wav="cast/tony/ru_ref.wav",
            ru_ref_text="Тони.",
            face_embedding_npy=_save_npy(store, "cast/tony/face.npy", tony_vec.tolist()),
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_male",
            display_name="Male Archetype",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            ru_ref_wav="archetypes/arch_male/ru_ref.wav",
            ru_ref_text="Архетип.",
        )
    )

    dummy_video = tmp_path / "party.mp4"
    dummy_video.write_bytes(b"mp4")
    # Male speaker has a bad precomputed female face (nat_vec) + 2 multi-face party frames
    # with nat_vec & tony_vec -> must skip multi-face frames and NOT match natasha!
    frames_seq: list[list[npt.NDArray[np.float32]]] = [
        [nat_vec, tony_vec],
        [nat_vec, tony_vec],
        [tony_vec],
    ]
    res = match_speakers_to_voice_bank(
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=5.0,
                speaker="CHAR_01",
                text="Party line",
                detected_gender="male",
            )
        ],
        store=store,
        input_video=dummy_video,
        face_provider=StubFaceProvider(
            StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
            frames_sequence=frames_seq,
        ),
        precomputed_face_embeddings={"CHAR_01": nat_vec},
        num_keyframes=3,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res.assignments[0].voice_entry_id == "tony"
    assert res.assignments[0].signals.face_frames_checked == 1


def test_matcher_asd_priority_over_solo_closeup_and_solo_closeup_fallback(
    tmp_path: Path,
) -> None:
    from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider

    bank_dir = tmp_path / "vb"
    store = VoiceBankStore(bank_dir)
    _write_pcm_wav(store.resolve_asset_path("cast/thor/ru_ref.wav"), 2.0)
    _write_pcm_wav(store.resolve_asset_path("cast/tony/ru_ref.wav"), 2.0)

    thor_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tony_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    store.upsert_entry(
        VoiceBankEntry(
            id="thor",
            display_name="Thor",
            gender="male",
            ru_ref_wav="cast/thor/ru_ref.wav",
            ru_ref_text="Тор.",
            face_embedding_npy=_save_npy(store, "cast/thor/face.npy", thor_vec.tolist()),
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="tony",
            display_name="Tony",
            gender="male",
            ru_ref_wav="cast/tony/ru_ref.wav",
            ru_ref_text="Тони.",
            face_embedding_npy=_save_npy(store, "cast/tony/face.npy", tony_vec.tolist()),
        )
    )

    class _StubASD(BaseActiveSpeakerProvider):
        def __init__(self, obs_by_start: dict[float, ActiveSpeakerObservation]) -> None:
            super().__init__(StageProviderConfig(provider_id="lr_asd", model_name="lr_asd"))
            self._obs = obs_by_start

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
            return self._obs.get(round(start_sec, 1))

    dummy_video = tmp_path / "trailer.mp4"
    dummy_video.write_bytes(b"mp4")
    empty_face = StubFaceProvider(
        StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
        frames_sequence=[],
    )

    # Case 1: Speaker A has confirmed ASD (tony) on seg 0 AND silent solo_closeup (thor) on seg 1.
    # Strict ASD priority MUST pick tony, never thor!
    asd_priority = _StubASD(
        {
            0.0: ActiveSpeakerObservation(
                active_face_embedding=tony_vec,
                active_score=0.75,
                visual_gender="male",
                visual_gender_confidence=0.95,
                backend="insightface_lip_fallback",
                lip_motion_score=0.04,
                track_frames=4,
            ),
            3.0: ActiveSpeakerObservation(
                active_face_embedding=thor_vec,
                active_score=0.18,
                visual_gender="male",
                visual_gender_confidence=0.95,
                backend="insightface_lip_fallback",
                lip_motion_score=0.008,
                track_frames=5,
                solo_closeup=True,
                mean_face_area=14000.0,
            ),
        }
    )
    res1 = match_speakers_to_voice_bank(
        segments=[
            TranscriptSegment(
                id=0, start=0.0, end=2.0, speaker="CHAR_01", text="One", detected_gender="male"
            ),
            TranscriptSegment(
                id=1, start=3.0, end=5.0, speaker="CHAR_01", text="Two", detected_gender="male"
            ),
        ],
        store=store,
        input_video=dummy_video,
        face_provider=empty_face,
        active_speaker_provider=asd_priority,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res1.assignments[0].voice_entry_id == "tony"

    # Case 2: No confirmed ASD frames, only solo_closeup (thor) -> fallback matches thor!
    asd_solo_only = _StubASD(
        {
            3.0: ActiveSpeakerObservation(
                active_face_embedding=thor_vec,
                active_score=0.18,
                visual_gender="male",
                visual_gender_confidence=0.95,
                backend="insightface_lip_fallback",
                lip_motion_score=0.008,
                track_frames=6,
                solo_closeup=True,
                mean_face_area=14000.0,
            ),
        }
    )
    res2 = match_speakers_to_voice_bank(
        segments=[
            TranscriptSegment(
                id=0, start=0.0, end=2.0, speaker="CHAR_01", text="One", detected_gender="male"
            ),
            TranscriptSegment(
                id=1, start=3.0, end=5.0, speaker="CHAR_01", text="Two", detected_gender="male"
            ),
        ],
        store=store,
        input_video=dummy_video,
        face_provider=empty_face,
        active_speaker_provider=asd_solo_only,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res2.assignments[0].voice_entry_id == "thor"


def test_matcher_assigns_distinct_archetypes_with_f0_guidance(tmp_path: Path) -> None:
    from cine_pipeline.voice_bank.matcher import _select_archetype_fallback

    archetypes = [
        VoiceBankEntry(
            id="arch_male_adult_deep_1",
            display_name="Deep",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            age_group="adult",
            ru_ref_wav="archetypes/d/ru_ref.wav",
            ru_ref_text="Д.",
        ),
        VoiceBankEntry(
            id="arch_male_adult_hero",
            display_name="Hero",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            age_group="adult",
            ru_ref_wav="archetypes/h/ru_ref.wav",
            ru_ref_text="Х.",
        ),
        VoiceBankEntry(
            id="arch_male_young",
            display_name="Young",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            age_group="young",
            ru_ref_wav="archetypes/y/ru_ref.wav",
            ru_ref_text="Ю.",
        ),
    ]
    usage: dict[str, int] = {}
    a1, _ = _select_archetype_fallback(
        None, archetypes, usage, effective_gender="male", speaker_f0_hz=105.0
    )
    a2, _ = _select_archetype_fallback(
        None, archetypes, usage, effective_gender="male", speaker_f0_hz=105.0
    )
    a3, _ = _select_archetype_fallback(
        None, archetypes, usage, effective_gender="male", speaker_f0_hz=165.0
    )
    assert a1 is not None and a1.id == "arch_male_adult_deep_1"
    assert a2 is not None and a2.id == "arch_male_adult_hero"
    assert a3 is not None and a3.id == "arch_male_young"
    assert len({a1.id, a2.id, a3.id}) == 3


def test_u10_solo_closeup_rejected_on_wespeaker_voice_conflict(tmp_path: Path) -> None:
    from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider

    bank_dir = tmp_path / "vb"
    store = VoiceBankStore(bank_dir)
    _write_pcm_wav(store.resolve_asset_path("cast/thor/ru_ref.wav"), 2.0)
    _write_pcm_wav(store.resolve_asset_path("archetypes/arch_male/ru_ref.wav"), 2.0)

    thor_face = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    thor_voice = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    cap_voice = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    store.upsert_entry(
        VoiceBankEntry(
            id="thor",
            display_name="Thor",
            gender="male",
            ru_ref_wav="cast/thor/ru_ref.wav",
            ru_ref_text="Тор.",
            face_embedding_npy=_save_npy(store, "cast/thor/face.npy", thor_face.tolist()),
            en_voiceprint_npy=_save_npy(store, "cast/thor/voice.npy", thor_voice.tolist()),
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_male",
            display_name="Male Arch",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            ru_ref_wav="archetypes/arch_male/ru_ref.wav",
            ru_ref_text="Арх.",
        )
    )

    class _SoloASD(BaseActiveSpeakerProvider):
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
            del video_path, start_sec, end_sec, audio_path
            return ActiveSpeakerObservation(
                active_face_embedding=thor_face,
                active_score=0.18,
                visual_gender="male",
                visual_gender_confidence=0.95,
                backend="insightface_lip_fallback",
                lip_motion_score=0.008,
                track_frames=6,
                solo_closeup=True,
                mean_face_area=14000.0,
            )

    dummy_video = tmp_path / "clip.mp4"
    dummy_video.write_bytes(b"mp4")
    empty_face = StubFaceProvider(
        StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
        frames_sequence=[],
    )
    res = match_speakers_to_voice_bank(
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=2.0,
                speaker="SPEAKER_01",
                text="Offscreen line",
                detected_gender="male",
            )
        ],
        store=store,
        input_video=dummy_video,
        face_provider=empty_face,
        active_speaker_provider=_SoloASD(),
        precomputed_voiceprints={"SPEAKER_01": cap_voice},
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res.assignments[0].voice_entry_id == "arch_male"
    assert res.assignments[0].is_fallback_archetype is True


def test_u11_live_face_fallback_when_asd_misses_cast(tmp_path: Path) -> None:
    from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider

    bank_dir = tmp_path / "vb"
    store = VoiceBankStore(bank_dir)
    _write_pcm_wav(store.resolve_asset_path("cast/steve/ru_ref.wav"), 2.0)

    steve_face = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    other_face = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    store.upsert_entry(
        VoiceBankEntry(
            id="steve",
            display_name="Steve",
            gender="male",
            ru_ref_wav="cast/steve/ru_ref.wav",
            ru_ref_text="Стив.",
            face_embedding_npy=_save_npy(store, "cast/steve/face.npy", steve_face.tolist()),
        )
    )

    class _WrongASD(BaseActiveSpeakerProvider):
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
            del video_path, start_sec, end_sec, audio_path
            return ActiveSpeakerObservation(
                active_face_embedding=other_face,
                active_score=0.80,
                visual_gender="male",
                visual_gender_confidence=0.95,
                backend="insightface_lip_fallback",
                lip_motion_score=0.05,
                track_frames=4,
            )

    dummy_video = tmp_path / "clip.mp4"
    dummy_video.write_bytes(b"mp4")
    kf_face = StubFaceProvider(
        StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
        frames_sequence=[[steve_face], [steve_face]],
    )
    res = match_speakers_to_voice_bank(
        segments=[
            TranscriptSegment(
                id=0, start=0.0, end=2.0, speaker="CHAR_01", text="One", detected_gender="male"
            ),
            TranscriptSegment(
                id=1, start=2.5, end=4.5, speaker="CHAR_01", text="Two", detected_gender="male"
            ),
        ],
        store=store,
        input_video=dummy_video,
        face_provider=kf_face,
        active_speaker_provider=_WrongASD(),
        num_keyframes=2,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res.assignments[0].voice_entry_id == "steve"
    assert res.assignments[0].is_fallback_archetype is False


def test_u11_anchor_and_propagate_session_voiceprint_and_gender_guard(tmp_path: Path) -> None:
    from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider
    from cine_pipeline.providers.embeddings import BaseVoiceprintProvider

    bank_dir = tmp_path / "vb"
    store = VoiceBankStore(bank_dir)
    _write_pcm_wav(store.resolve_asset_path("cast/thor/ru_ref.wav"), 2.0)
    _write_pcm_wav(store.resolve_asset_path("archetypes/arch_male/ru_ref.wav"), 2.0)
    _write_pcm_wav(store.resolve_asset_path("archetypes/arch_female/ru_ref.wav"), 2.0)

    thor_face = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    thor_voice = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    other_male_voice = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    female_voice = np.array([0.99, 0.14, 0.0], dtype=np.float32)

    store.upsert_entry(
        VoiceBankEntry(
            id="thor",
            display_name="Thor",
            gender="male",
            ru_ref_wav="cast/thor/ru_ref.wav",
            ru_ref_text="Тор.",
            face_embedding_npy=_save_npy(store, "cast/thor/face.npy", thor_face.tolist()),
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_male",
            display_name="Male Arch",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            ru_ref_wav="archetypes/arch_male/ru_ref.wav",
            ru_ref_text="М.",
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_female",
            display_name="Female Arch",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="female",
            ru_ref_wav="archetypes/arch_female/ru_ref.wav",
            ru_ref_text="Ж.",
        )
    )
    manifest_before = store.manifest_path.read_bytes()

    class _ThorASD(BaseActiveSpeakerProvider):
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
                    active_face_embedding=thor_face,
                    active_score=0.90,
                    visual_gender="male",
                    visual_gender_confidence=0.95,
                    backend="lr_asd",
                    lip_motion_score=0.05,
                    track_frames=5,
                )
            return None

    class _SessionVP(BaseVoiceprintProvider):
        def __init__(self) -> None:
            super().__init__(StageProviderConfig(provider_id="wespeaker", model_name="wespeaker"))

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
            del audio_path
            return thor_voice

    dummy_video = tmp_path / "scene.mp4"
    dummy_video.write_bytes(b"mp4")
    audio_wav = tmp_path / "audio.wav"
    _write_pcm_wav(audio_wav, 12.0)

    res = match_speakers_to_voice_bank(
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=2.5,
                speaker="CHAR_01",
                text="On screen.",
                detected_gender="male",
            ),
            TranscriptSegment(
                id=1,
                start=3.0,
                end=5.0,
                speaker="SPEAKER_01",
                text="Off screen.",
                detected_gender="male",
            ),
            TranscriptSegment(
                id=2,
                start=6.0,
                end=8.0,
                speaker="SPEAKER_02",
                text="Female off.",
                detected_gender="female",
            ),
            TranscriptSegment(
                id=3,
                start=9.0,
                end=11.0,
                speaker="SPEAKER_03",
                text="Other male.",
                detected_gender="male",
            ),
        ],
        store=store,
        audio_path=audio_wav,
        input_video=dummy_video,
        voiceprint_provider=_SessionVP(),
        face_provider=StubFaceProvider(
            StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
            frames_sequence=[[]],
        ),
        active_speaker_provider=_ThorASD(),
        precomputed_voiceprints={
            "SPEAKER_01": thor_voice,
            "SPEAKER_02": female_voice,
            "SPEAKER_03": other_male_voice,
        },
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )

    by_spk = {a.speaker_id: a for a in res.assignments}
    # CHAR_01 anchored by face -> SPEAKER_01 (off-screen male) propagated to thor!
    assert by_spk["CHAR_01"].voice_entry_id == "thor"
    assert by_spk["SPEAKER_01"].voice_entry_id == "thor"
    assert by_spk["SPEAKER_01"].match_method == "session_voice_anchor"
    assert by_spk["SPEAKER_01"].is_fallback_archetype is False
    # Opposite-gender SPEAKER_02 must NOT match male anchor even with high voice cosine
    assert by_spk["SPEAKER_02"].voice_entry_id == "arch_female"
    assert by_spk["SPEAKER_02"].is_fallback_archetype is True
    # Orthogonal male SPEAKER_03 falls back to male archetype
    assert by_spk["SPEAKER_03"].voice_entry_id == "arch_male"
    assert by_spk["SPEAKER_03"].is_fallback_archetype is True
    assert res.matched_cast_count == 2
    assert res.matched_by_voice_count == 1
    assert res.fallback_archetype_count == 2

    # Permanent manifest.json on disk must remain untouched
    assert store.manifest_path.read_bytes() == manifest_before
    reloaded = store.load_manifest()
    thor_entry = next(e for e in reloaded.entries if e.id == "thor")
    assert thor_entry.en_voiceprint_npy is None


def test_u12_session_propagate_accepts_035_with_margin_and_large_residual_requires_two_segments(
    tmp_path: Path,
) -> None:
    import wave

    from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider
    from cine_pipeline.providers.embeddings import BaseVoiceprintProvider
    from cine_pipeline.schemas import StageProviderConfig, VoiceEntryType
    from cine_pipeline.voice_bank.matcher import match_speakers_to_voice_bank

    bank_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(bank_dir)
    thor_face = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    steve_face = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    for eid, name, fvec in (("thor", "Thor", thor_face), ("steve_rogers", "Steve", steve_face)):
        emb_p = bank_dir / "cast" / f"{eid}_face.npy"
        emb_p.parent.mkdir(parents=True, exist_ok=True)
        np.save(emb_p, fvec)
        store.upsert_entry(
            VoiceBankEntry(
                id=eid,
                display_name=name,
                entry_type=VoiceEntryType.CAST,
                gender="male",
                ru_ref_wav=f"cast/{eid}.wav",
                ru_ref_text="Привет.",
                face_embedding_npy=f"cast/{eid}_face.npy",
            )
        )
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_male",
            display_name="Arch Male",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            ru_ref_wav="archetypes/arch_male.wav",
            ru_ref_text="Привет.",
        )
    )

    audio_wav = tmp_path / "audio.wav"
    sr = 16000
    with wave.open(str(audio_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.zeros(20 * sr, dtype=np.int16).tobytes())
    dummy_video = tmp_path / "movie.mp4"
    dummy_video.write_bytes(b"mp4")

    thor_voice = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    char03_voice = np.array([0.36, 0.93295, 0.0], dtype=np.float32)  # cos=0.36 >= 0.35
    res_voice = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    class _NoopVP(BaseVoiceprintProvider):
        def __init__(self) -> None:
            super().__init__(StageProviderConfig(provider_id="wespeaker", model_name="wespeaker"))

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
            del audio_path
            return res_voice

    class _MixedASD(BaseActiveSpeakerProvider):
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
        ) -> ActiveSpeakerObservation:
            del video_path, audio_path
            if start_sec < 3.0:
                return ActiveSpeakerObservation(
                    active_score=0.9,
                    lip_motion_score=0.05,
                    visual_gender="male",
                    visual_gender_confidence=0.95,
                    active_face_embedding=thor_face,
                    track_frames=5,
                    backend="lr_asd",
                )
            # Only segment #1 (3.0..4.0s) of SPEAKER_00 has a stray steve_face hit; #2..#6 none
            if 3.0 <= start_sec < 4.5:
                return ActiveSpeakerObservation(
                    active_score=0.9,
                    lip_motion_score=0.05,
                    visual_gender="male",
                    visual_gender_confidence=0.95,
                    active_face_embedding=steve_face,
                    track_frames=5,
                    backend="lr_asd",
                )
            return ActiveSpeakerObservation(active_score=0.0, backend="lr_asd")

    segments = [
        TranscriptSegment(
            id=0, start=0.0, end=2.5, speaker="CHAR_01", text="Thor speaks.", detected_gender="male"
        ),
        TranscriptSegment(
            id=1, start=3.0, end=4.0, speaker="SPEAKER_00", text="R1.", detected_gender="male"
        ),
        TranscriptSegment(
            id=2, start=5.0, end=6.0, speaker="SPEAKER_00", text="R2.", detected_gender="male"
        ),
        TranscriptSegment(
            id=3, start=6.5, end=7.5, speaker="SPEAKER_00", text="R3.", detected_gender="male"
        ),
        TranscriptSegment(
            id=4, start=8.0, end=9.0, speaker="SPEAKER_00", text="R4.", detected_gender="male"
        ),
        TranscriptSegment(
            id=5, start=9.5, end=10.5, speaker="SPEAKER_00", text="R5.", detected_gender="male"
        ),
        TranscriptSegment(
            id=6, start=11.0, end=12.0, speaker="SPEAKER_00", text="R6.", detected_gender="male"
        ),
        TranscriptSegment(
            id=7,
            start=13.0,
            end=15.0,
            speaker="CHAR_03",
            text="Thor offscreen.",
            detected_gender="male",
        ),
    ]

    res = match_speakers_to_voice_bank(
        segments=segments,
        store=store,
        audio_path=audio_wav,
        input_video=dummy_video,
        voiceprint_provider=_NoopVP(),
        face_provider=StubFaceProvider(
            StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
            frames_sequence=[[]],
        ),
        active_speaker_provider=_MixedASD(),
        precomputed_voiceprints={
            "CHAR_01": thor_voice,
            "CHAR_03": char03_voice,
            "SPEAKER_00": res_voice,
        },
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    by_spk = {a.speaker_id: a for a in res.assignments}
    # Pass 2 at 0.36 (>= 0.35) matches CHAR_03 to thor
    assert by_spk["CHAR_03"].voice_entry_id == "thor"
    assert by_spk["CHAR_03"].match_method == "session_voice_anchor"
    # Large residual SPEAKER_00 (>= 6 segments) must NOT match steve_rogers from 1-segment hit
    assert by_spk["SPEAKER_00"].voice_entry_id == "arch_male"
    assert by_spk["SPEAKER_00"].is_fallback_archetype is True
