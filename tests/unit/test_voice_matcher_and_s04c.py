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
    char03_voice = np.array([0.36, 0.93295, 0.0], dtype=np.float32)  # cos=0.36 < 0.70 (rejected)
    char04_voice = np.array([0.75, 0.66144, 0.0], dtype=np.float32)  # cos=0.75 >= 0.70 (accepted)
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
            text="Thor low sim.",
            detected_gender="male",
        ),
        TranscriptSegment(
            id=8,
            start=15.5,
            end=17.5,
            speaker="CHAR_04",
            text="Thor high sim.",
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
            "CHAR_04": char04_voice,
            "SPEAKER_00": res_voice,
        },
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    by_spk = {a.speaker_id: a for a in res.assignments}
    # Pass 2 at 0.36 (< 0.70) must NOT match CHAR_03 to thor
    assert by_spk["CHAR_03"].voice_entry_id == "arch_male"
    assert by_spk["CHAR_03"].is_fallback_archetype is True
    # Pass 2 at 0.75 (>= 0.70) matches CHAR_04 to thor via session_voice_anchor
    assert by_spk["CHAR_04"].voice_entry_id == "thor"
    assert by_spk["CHAR_04"].match_method == "session_voice_anchor"
    # Large residual SPEAKER_00 (>= 6 segments) must NOT match steve_rogers from 1-segment hit
    assert by_spk["SPEAKER_00"].voice_entry_id == "arch_male"
    assert by_spk["SPEAKER_00"].is_fallback_archetype is True


def test_u15_cast_filter_face_gender_override_and_retroactive_reassignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wave

    from cine_pipeline.blind_log import BlindLogger
    from cine_pipeline.providers import ProviderRegistry
    from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider
    from cine_pipeline.providers.embeddings import BaseVoiceprintProvider
    from cine_pipeline.schemas import (
        ModelsProfileConfig,
        PipelineJobConfig,
        StageProviderConfig,
        TranscriptRawResult,
        VoiceEntryType,
    )
    from cine_pipeline.stages.s04c_voice_match import run_s04c_voice_match
    from cine_pipeline.state import StateStore

    bank_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(bank_dir)
    thor_face = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    tony_face = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    thor_voice = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tony_voice = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    for eid, name, fvec, vvec in (
        ("thor", "Thor", thor_face, thor_voice),
        ("tony", "Tony", tony_face, tony_voice),
    ):
        f_path = bank_dir / "cast" / f"{eid}_face.npy"
        v_path = bank_dir / "cast" / f"{eid}_voice.npy"
        r_path = bank_dir / "cast" / f"{eid}.wav"
        f_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(f_path, fvec)
        np.save(v_path, vvec)
        r_path.write_bytes(b"RIFF0000WAVEfmt ")
        store.upsert_entry(
            VoiceBankEntry(
                id=eid,
                display_name=name,
                entry_type=VoiceEntryType.CAST,
                gender="male",
                ru_ref_wav=f"cast/{eid}.wav",
                ru_ref_text="Привет.",
                face_embedding_npy=f"cast/{eid}_face.npy",
                en_voiceprint_npy=f"cast/{eid}_voice.npy",
            )
        )
    arch_wav = bank_dir / "archetypes" / "arch_male.wav"
    arch_wav.parent.mkdir(parents=True, exist_ok=True)
    arch_wav.write_bytes(b"RIFF0000WAVEfmt ")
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

    job_dir = tmp_path / "work" / "job_u15_cast"
    (job_dir / "s02_audio_stems").mkdir(parents=True, exist_ok=True)
    audio_wav = job_dir / "s02_audio_stems" / "04_vocals_dereverb.wav"
    with wave.open(str(audio_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000 * 10, dtype=np.int16).tobytes())

    # Prior speaker_voice_map.json where SPEAKER_00 tentatively had thor
    from cine_pipeline.schemas import SpeakerVoiceAssignment, VoiceMatchResult

    prior_map = VoiceMatchResult(
        mode="voice_bank",
        assignments=[
            SpeakerVoiceAssignment(
                speaker_id="SPEAKER_00",
                voice_entry_id="thor",
                ru_ref_wav="cast/thor.wav",
                ru_ref_text="Привет.",
                match_method="voice_only",
            ),
            SpeakerVoiceAssignment(
                speaker_id="SPEAKER_01",
                voice_entry_id="arch_male",
                ru_ref_wav="archetypes/arch_male.wav",
                ru_ref_text="Привет.",
                match_method="archetype_fallback",
            ),
        ],
    )
    (job_dir / "speaker_voice_map.json").write_text(
        prior_map.model_dump_json(indent=2), encoding="utf-8"
    )

    # Stale S05 cache for segment 0 (SPEAKER_00, reassigned)
    s05_dir = job_dir / "s05_tts_dub" / "segments"
    s05_dir.mkdir(parents=True, exist_ok=True)
    stale_seg0 = s05_dir / "seg_000000_raw.wav"
    stale_seg0.write_bytes(b"stale")

    dummy_video = tmp_path / "movie.mp4"
    dummy_video.write_bytes(b"mp4")

    class _StaticVP(BaseVoiceprintProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
            del audio_path
            # SPEAKER_00 weak voice vs thor; SPEAKER_01 distinct voice + strong thor face
            return np.array([0.85, 0.52678, 0.0], dtype=np.float32)

    class _ThorFaceOnSpk1ASD(BaseActiveSpeakerProvider):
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
            if start_sec >= 4.0:
                return ActiveSpeakerObservation(
                    active_score=0.92,
                    lip_motion_score=0.06,
                    visual_gender="male",
                    visual_gender_confidence=0.95,
                    active_face_embedding=thor_face,
                    track_frames=5,
                    backend="lr_asd",
                )
            return ActiveSpeakerObservation(active_score=0.0, track_frames=1, backend="lr_asd")

    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(
                id=0,
                start=0.5,
                end=3.0,
                speaker="SPEAKER_00",
                text="Offscreen.",
                detected_gender="male",
            ),
            TranscriptSegment(
                id=1,
                start=4.5,
                end=7.5,
                speaker="SPEAKER_01",
                text="High pitch male!",
                # Misclassified acoustically; must be overridden by Thor face
                detected_gender="female",
            ),
        ],
        speaker_genders={"SPEAKER_00": "male", "SPEAKER_01": "female"},
    )
    cfg = PipelineJobConfig(
        job_id="job_u15_cast",
        input_video=str(dummy_video),
        work_dir=str(tmp_path / "work"),
        voice_bank_dir=str(bank_dir),
        selected_voice_bank_ids=["thor"],  # Cast Filter: exclude tony
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance(
        "voiceprint",
        _StaticVP(StageProviderConfig(provider_id="wespeaker", model_name="w")),
    )
    reg.register_instance(
        "face_recognition",
        StubFaceProvider(
            StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
            frames_sequence=[[]],
        ),
    )
    reg.register_instance(
        "active_speaker",
        _ThorFaceOnSpk1ASD(StageProviderConfig(provider_id="lr_asd", model_name="lr_asd")),
    )

    monkeypatch.setattr(
        "cine_pipeline.voice_bank.matcher._extract_keyframe_jpeg",
        lambda _vid, _ts, out, **_kw: (out.write_bytes(b"jpg") > 0),
    )

    with StateStore(job_dir / "state.db") as state:
        res = run_s04c_voice_match(
            cfg,
            job_dir,
            transcript,
            reg,
            state,
            BlindLogger(job_id="job_u15_cast"),
        )

    by_spk = {a.speaker_id: a for a in res.assignments}
    # Cast filter excluded tony; face override flipped SPEAKER_01 to male and gave thor
    assert by_spk["SPEAKER_01"].voice_entry_id == "thor"
    assert by_spk["SPEAKER_01"].signals.face_frames_checked > 0
    # SPEAKER_00 could not keep thor -> fallback to arch_male, stale S05 cache invalidated
    assert by_spk["SPEAKER_00"].voice_entry_id == "arch_male"
    assert not stale_seg0.exists()


def test_u15_deep_cast_anchoring_progressive_fps_and_early_exit(
    tmp_path: Path,
) -> None:
    import wave

    from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider
    from cine_pipeline.providers.embeddings import BaseVoiceprintProvider
    from cine_pipeline.schemas import StageProviderConfig, VoiceEntryType
    from cine_pipeline.voice_bank.matcher import (
        compute_progressive_scan_timestamps,
        filter_non_overlapping_intervals,
        match_speakers_to_voice_bank,
    )

    # 1. Verify progressive FPS schedule across 10-min windows: 1.0 -> 0.5 -> 0.25 -> >= 0.1
    seg_w0 = [TranscriptSegment(id=0, start=0.0, end=10.0, speaker="S0", text="A")]
    seg_w1 = [TranscriptSegment(id=1, start=600.0, end=610.0, speaker="S0", text="B")]
    seg_w2 = [TranscriptSegment(id=2, start=1200.0, end=1210.0, speaker="S0", text="C")]
    seg_w5 = [TranscriptSegment(id=3, start=3600.0, end=3620.0, speaker="S0", text="D")]
    t_w0 = compute_progressive_scan_timestamps(seg_w0, duration_sec=3620.0)
    t_w1 = compute_progressive_scan_timestamps(seg_w1, duration_sec=3620.0)
    t_w2 = compute_progressive_scan_timestamps(seg_w2, duration_sec=3620.0)
    t_w5 = compute_progressive_scan_timestamps(seg_w5, duration_sec=3620.0)
    assert len(t_w0) >= 8
    assert len(t_w1) < len(t_w0)
    assert len(t_w2) <= len(t_w1)
    assert len(t_w5) >= 1

    # 2. Verify non-overlapping interval filter removes overlapping speaker ranges
    from cine_pipeline.schemas import SpeakerTurn

    clean_iv = filter_non_overlapping_intervals(
        [
            TranscriptSegment(id=0, start=0.0, end=4.0, speaker="S0", text="A"),
            TranscriptSegment(id=1, start=6.0, end=10.0, speaker="S0", text="B"),
        ],
        [SpeakerTurn(start=2.0, end=5.0, speaker="S1")],
        "S0",
    )
    assert clean_iv == [(0.0, 2.0), (6.0, 10.0)]

    # 3. Verify deep_cast_anchoring early exit once all Cast Filter members are anchored
    bank_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(bank_dir)
    thor_face = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    f_path = bank_dir / "cast" / "thor_face.npy"
    f_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(f_path, thor_face)
    store.upsert_entry(
        VoiceBankEntry(
            id="thor",
            display_name="Thor",
            entry_type=VoiceEntryType.CAST,
            gender="male",
            ru_ref_wav="cast/thor.wav",
            ru_ref_text="Привет.",
            face_embedding_npy="cast/thor_face.npy",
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
    with wave.open(str(audio_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000 * 6, dtype=np.int16).tobytes())
    dummy_video = tmp_path / "movie.mp4"
    dummy_video.write_bytes(b"mp4")

    thor_voice = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    class _AnchoredVP(BaseVoiceprintProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
            del audio_path
            return thor_voice

    class _ThorASD(BaseActiveSpeakerProvider):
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
            if start_sec < 10.0:
                return ActiveSpeakerObservation(
                    active_score=0.95,
                    lip_motion_score=0.08,
                    visual_gender="male",
                    visual_gender_confidence=0.95,
                    active_face_embedding=thor_face,
                    track_frames=5,
                    backend="lr_asd",
                )
            raise AssertionError("Should have exited early before scanning later segments!")

    segments = [
        TranscriptSegment(
            id=0, start=0.5, end=3.5, speaker="SPEAKER_00", text="First.", detected_gender="male"
        ),
        TranscriptSegment(
            id=1,
            start=120.0,
            end=123.0,
            speaker="SPEAKER_01",
            text="Later.",
            detected_gender="male",
        ),
    ]
    res = match_speakers_to_voice_bank(
        segments=segments,
        store=store,
        audio_path=audio_wav,
        input_video=dummy_video,
        voiceprint_provider=_AnchoredVP(
            StageProviderConfig(provider_id="wespeaker", model_name="w")
        ),
        face_provider=StubFaceProvider(
            StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
            frames_sequence=[[thor_face]],
        ),
        active_speaker_provider=_ThorASD(
            StageProviderConfig(provider_id="lr_asd", model_name="lr_asd")
        ),
        selected_voice_bank_ids=["thor"],
        deep_cast_anchoring=True,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res.deep_cast_anchoring_enabled is True
    assert res.anchored_cast_count == 1
    assert res.early_exit_minute is not None


def test_v10_insightface_gender_override_outside_cast_and_cache_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wave

    from cine_pipeline.blind_log import BlindLogger
    from cine_pipeline.providers import ProviderRegistry
    from cine_pipeline.providers.embeddings import BaseFaceProvider, FaceObservation
    from cine_pipeline.schemas import (
        FilmGlossary,
        ModelsProfileConfig,
        PipelineJobConfig,
        SpeakerProfile,
        SpeakerVoiceAssignment,
        StageProviderConfig,
        TranscriptRawResult,
        VoiceEntryType,
        VoiceMatchResult,
    )
    from cine_pipeline.stages.s04c_voice_match import run_s04c_voice_match
    from cine_pipeline.state import StateStore

    bank_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(bank_dir)
    for eid, gender in (("arch_male", "male"), ("arch_female", "female")):
        wav_p = bank_dir / "archetypes" / f"{eid}.wav"
        wav_p.parent.mkdir(parents=True, exist_ok=True)
        wav_p.write_bytes(b"RIFF0000WAVEfmt ")
        store.upsert_entry(
            VoiceBankEntry(
                id=eid,
                display_name=eid,
                entry_type=VoiceEntryType.ARCHETYPE,
                gender=gender,
                ru_ref_wav=f"archetypes/{eid}.wav",
                ru_ref_text="Привет.",
            )
        )

    job_dir = tmp_path / "work" / "job_face_gender"
    (job_dir / "s02_audio_stems").mkdir(parents=True, exist_ok=True)
    audio_wav = job_dir / "s02_audio_stems" / "03_vocals_clean.wav"
    with wave.open(str(audio_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000 * 6, dtype=np.int16).tobytes())

    # Existing glossary + prior map + stale S05 cache from earlier acoustic female classification
    glossary_path = job_dir / "glossary.json"
    glossary_path.write_text(
        FilmGlossary(
            speakers=[
                SpeakerProfile(
                    speaker_id="SPEAKER_00",
                    gender="female",
                    detected_gender="female",
                )
            ]
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    prior_map = VoiceMatchResult(
        assignments=[
            SpeakerVoiceAssignment(
                speaker_id="SPEAKER_00",
                voice_entry_id="arch_female",
                is_fallback_archetype=True,
                match_method="archetype_fallback",
                effective_gender="female",
            )
        ]
    )
    (job_dir / "speaker_voice_map.json").write_text(
        prior_map.model_dump_json(indent=2), encoding="utf-8"
    )
    s05_dir = job_dir / "s05_tts_dub" / "segments"
    s05_dir.mkdir(parents=True, exist_ok=True)
    stale_wav = s05_dir / "seg_000000.wav"
    stale_wav.write_bytes(b"stale_female_tts")

    dummy_video = tmp_path / "movie.mp4"
    dummy_video.write_bytes(b"mp4")

    class _GenderFaceProvider(BaseFaceProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_face_embeddings(self, image_path: Path) -> list[npt.NDArray[np.float32]]:
            del image_path
            return [np.array([1.0, 0.0, 0.0], dtype=np.float32)]

        def extract_face_observations(self, image_path: Path) -> list[FaceObservation]:
            del image_path
            return [
                FaceObservation(
                    embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    bbox=(10.0, 10.0, 150.0, 150.0),
                    det_score=0.95,
                    gender="male",
                )
            ]

    reg = ProviderRegistry(ModelsProfileConfig())
    reg.register_instance(
        "face_recognition",
        _GenderFaceProvider(StageProviderConfig(provider_id="insightface", model_name="buffalo_l")),
    )
    monkeypatch.setattr(
        "cine_pipeline.voice_bank.matcher._extract_keyframe_jpeg",
        lambda _vid, _ts, out, **_kw: (out.write_bytes(b"jpg") > 0),
    )

    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(
                id=0,
                start=0.5,
                end=2.5,
                speaker="SPEAKER_00",
                text="High pitched male voice.",
                detected_gender="female",
            ),
            TranscriptSegment(
                id=1,
                start=3.0,
                end=5.0,
                speaker="SPEAKER_00",
                text="Second line.",
                detected_gender="female",
            ),
        ],
        speaker_genders={"SPEAKER_00": "female"},
    )
    cfg = PipelineJobConfig(
        job_id="job_face_gender",
        input_video=str(dummy_video),
        work_dir=str(tmp_path / "work"),
        voice_bank_dir=str(bank_dir),
    )
    with StateStore(job_dir / "state.db") as state:
        res = run_s04c_voice_match(
            cfg,
            job_dir,
            transcript,
            reg,
            state,
            BlindLogger(job_id="job_face_gender"),
        )

    assert res.assignments[0].voice_entry_id == "arch_male"
    assert res.assignments[0].effective_gender == "male"
    assert not stale_wav.exists()
    updated_glossary = FilmGlossary.model_validate_json(glossary_path.read_text(encoding="utf-8"))
    assert updated_glossary.speakers[0].gender == "male"
    assert updated_glossary.speakers[0].detected_gender == "male"


def test_v10_reaction_frame_guard_low_frames_and_min_face_score(tmp_path: Path) -> None:
    from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider

    bank_dir = tmp_path / "vb"
    store = VoiceBankStore(bank_dir)
    _write_pcm_wav(store.resolve_asset_path("cast/steve/ru_ref.wav"), 2.0)
    _write_pcm_wav(store.resolve_asset_path("archetypes/arch_male/ru_ref.wav"), 2.0)

    steve_face = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # cos = 0.54 (< 0.58 reaction guard at <=2 frames, >= 0.50 at >=3 frames)
    mid_face = np.array([0.54, float(np.sqrt(1.0 - 0.54**2)), 0.0], dtype=np.float32)
    # cos = 0.60 (>= 0.58 passes even at <=2 frames)
    strong_face = np.array([0.60, float(np.sqrt(1.0 - 0.60**2)), 0.0], dtype=np.float32)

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

    dummy_video = tmp_path / "clip.mp4"
    dummy_video.write_bytes(b"mp4")

    # 1. 2 frames without ASD at 0.54 (< 0.58) -> rejected as potential reaction frame
    res_low2 = match_speakers_to_voice_bank(
        segments=[
            TranscriptSegment(
                id=0, start=0.0, end=2.0, speaker="SPEAKER_00", text="One", detected_gender="male"
            )
        ],
        store=store,
        input_video=dummy_video,
        face_provider=StubFaceProvider(
            StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
            frames_sequence=[[mid_face], [mid_face]],
        ),
        num_keyframes=2,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res_low2.assignments[0].voice_entry_id == "arch_male"

    # 2. 2 frames without ASD at 0.60 (>= 0.58) -> accepted
    res_high2 = match_speakers_to_voice_bank(
        segments=[
            TranscriptSegment(
                id=0, start=0.0, end=2.0, speaker="SPEAKER_00", text="One", detected_gender="male"
            )
        ],
        store=store,
        input_video=dummy_video,
        face_provider=StubFaceProvider(
            StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
            frames_sequence=[[strong_face], [strong_face]],
        ),
        num_keyframes=2,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res_high2.assignments[0].voice_entry_id == "steve"

    # 3. 2 frames WITH confirmed ASD at 0.54 (>= 0.50) -> accepted
    class _ConfirmedASD(BaseActiveSpeakerProvider):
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
            del video_path, start_sec, end_sec, audio_path
            return ActiveSpeakerObservation(
                active_face_embedding=mid_face,
                active_score=0.92,
                visual_gender="male",
                visual_gender_confidence=0.95,
                lip_motion_score=0.07,
                track_frames=5,
                backend="lr_asd",
            )

    res_asd2 = match_speakers_to_voice_bank(
        segments=[
            TranscriptSegment(
                id=0, start=0.0, end=2.0, speaker="SPEAKER_00", text="One", detected_gender="male"
            ),
            TranscriptSegment(
                id=1, start=2.5, end=4.5, speaker="SPEAKER_00", text="Two", detected_gender="male"
            ),
        ],
        store=store,
        input_video=dummy_video,
        face_provider=StubFaceProvider(
            StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
            frames_sequence=[],
        ),
        active_speaker_provider=_ConfirmedASD(
            StageProviderConfig(provider_id="lr_asd", model_name="lr_asd")
        ),
        num_keyframes=2,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res_asd2.assignments[0].voice_entry_id == "steve"


def test_v10_split_local_anchor_thresholds_and_top2_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import wave

    from cine_pipeline.blind_log import BlindLogger
    from cine_pipeline.providers import ProviderRegistry
    from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider
    from cine_pipeline.providers.embeddings import (
        BaseFaceProvider,
        BaseVoiceprintProvider,
        FaceObservation,
    )
    from cine_pipeline.schemas import ModelsProfileConfig, PipelineJobConfig, TranscriptRawResult
    from cine_pipeline.stages.s04c_voice_match import run_s04c_voice_match
    from cine_pipeline.state import StateStore

    bank_dir = tmp_path / "vb"
    store = VoiceBankStore(bank_dir)
    _write_pcm_wav(store.resolve_asset_path("cast/thor/ru_ref.wav"), 2.0)
    _write_pcm_wav(store.resolve_asset_path("cast/tony/ru_ref.wav"), 2.0)
    _write_pcm_wav(store.resolve_asset_path("archetypes/arch_male/ru_ref.wav"), 2.0)

    thor_face = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tony_face = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    thor_voice = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tony_voice = np.array([0.0, 1.0, 0.0], dtype=np.float32)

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
            id="tony",
            display_name="Tony",
            gender="male",
            ru_ref_wav="cast/tony/ru_ref.wav",
            ru_ref_text="Тони.",
            face_embedding_npy=_save_npy(store, "cast/tony/face.npy", tony_face.tolist()),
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

    job_dir = tmp_path / "work" / "job_anchors"
    (job_dir / "s02_audio_stems").mkdir(parents=True, exist_ok=True)
    audio_wav = job_dir / "s02_audio_stems" / "03_vocals_clean.wav"
    with wave.open(str(audio_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000 * 10, dtype=np.int16).tobytes())
    dummy_video = tmp_path / "scene.mp4"
    dummy_video.write_bytes(b"mp4")

    class _AnchorVP(BaseVoiceprintProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
            del audio_path
            return thor_voice

    class _ThorASD(BaseActiveSpeakerProvider):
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
                    active_score=0.95,
                    visual_gender="male",
                    visual_gender_confidence=0.95,
                    lip_motion_score=0.06,
                    track_frames=5,
                    backend="lr_asd",
                )
            return None

    # 1. Single anchored cast (anchored_cast_count == 1): top2 == 0.0, margin_ok == True
    v_059 = np.array([0.59, 0.0, float(np.sqrt(1.0 - 0.59**2))], dtype=np.float32)
    v_064 = np.array([0.64, 0.0, float(np.sqrt(1.0 - 0.64**2))], dtype=np.float32)

    res_single = match_speakers_to_voice_bank(
        segments=[
            TranscriptSegment(
                id=0, start=0.0, end=2.5, speaker="CHAR_01", text="Thor", detected_gender="male"
            ),
            TranscriptSegment(
                id=1, start=3.0, end=5.0, speaker="SPEAKER_01", text="Low", detected_gender="male"
            ),
            TranscriptSegment(
                id=2, start=6.0, end=8.0, speaker="SPEAKER_02", text="Mid", detected_gender="male"
            ),
        ],
        store=store,
        audio_path=audio_wav,
        input_video=dummy_video,
        voiceprint_provider=_AnchorVP(StageProviderConfig(provider_id="wespeaker", model_name="w")),
        face_provider=StubFaceProvider(
            StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
            frames_sequence=[[]],
        ),
        active_speaker_provider=_ThorASD(
            StageProviderConfig(provider_id="lr_asd", model_name="lr_asd")
        ),
        precomputed_voiceprints={"SPEAKER_01": v_059, "SPEAKER_02": v_064},
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    by_spk = {a.speaker_id: a for a in res_single.assignments}
    assert res_single.anchored_cast_count == 1
    assert by_spk["CHAR_01"].voice_entry_id == "thor"
    assert by_spk["SPEAKER_01"].voice_entry_id == "arch_male"
    assert by_spk["SPEAKER_01"].signals.anchor_top1_score == pytest.approx(0.59, abs=1e-3)
    assert by_spk["SPEAKER_01"].signals.anchor_top2_score == pytest.approx(0.0, abs=1e-4)
    assert by_spk["SPEAKER_02"].voice_entry_id == "thor"
    assert by_spk["SPEAKER_02"].match_method == "session_voice_anchor"

    # 2. Free-anchor threshold (0.55, margin >= 0.06) via deep_cast_anchoring
    class _DualAnchorVP(BaseVoiceprintProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
            if "tony" in audio_path.name:
                return tony_voice
            return thor_voice

    class _DualASD(BaseActiveSpeakerProvider):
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
            del video_path, start_sec, end_sec, audio_path
            return ActiveSpeakerObservation(
                active_face_embedding=thor_face,
                active_score=0.95,
                visual_gender="male",
                visual_gender_confidence=0.95,
                lip_motion_score=0.06,
                track_frames=5,
                backend="lr_asd",
            )

    v_free_tony = np.array([0.45, 0.57, float(np.sqrt(1.0 - 0.45**2 - 0.57**2))], dtype=np.float32)
    v_tight_thor = np.array(
        [0.64, 0.58, float(np.sqrt(1.0 - 0.64**2 - 0.58**2))], dtype=np.float32
    )

    class _DualFace(BaseFaceProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_face_embeddings(self, image_path: Path) -> list[npt.NDArray[np.float32]]:
            del image_path
            return [thor_face]

        def extract_face_observations(self, image_path: Path) -> list[FaceObservation]:
            emb = tony_face if "00001" in image_path.name else thor_face
            return [
                FaceObservation(
                    embedding=emb,
                    bbox=(10.0, 10.0, 160.0, 160.0),
                    det_score=0.95,
                    gender="male",
                )
            ]

    res_dual = match_speakers_to_voice_bank(
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=2.0,
                speaker="SPEAKER_00",
                text="Thor on",
                detected_gender="male",
            ),
            TranscriptSegment(
                id=1,
                start=3.0,
                end=5.0,
                speaker="SPEAKER_03",
                text="Tony on",
                detected_gender="male",
            ),
            TranscriptSegment(
                id=2,
                start=6.0,
                end=8.0,
                speaker="SPEAKER_01",
                text="Free tony",
                detected_gender="male",
            ),
            TranscriptSegment(
                id=3,
                start=9.0,
                end=11.0,
                speaker="SPEAKER_02",
                text="Tight thor",
                detected_gender="male",
            ),
        ],
        store=store,
        audio_path=audio_wav,
        input_video=dummy_video,
        voiceprint_provider=_DualAnchorVP(
            StageProviderConfig(provider_id="wespeaker", model_name="w")
        ),
        face_provider=_DualFace(
            StageProviderConfig(provider_id="insightface", model_name="buffalo_l")
        ),
        active_speaker_provider=_DualASD(
            StageProviderConfig(provider_id="lr_asd", model_name="lr_asd")
        ),
        deep_cast_anchoring=True,
        precomputed_voiceprints={
            "SPEAKER_00": thor_voice,
            "SPEAKER_03": np.array([0.0, 0.0, 1.0], dtype=np.float32),
            "SPEAKER_01": v_free_tony,
            "SPEAKER_02": v_tight_thor,
        },
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    by_dual = {a.speaker_id: a for a in res_dual.assignments}
    assert by_dual["SPEAKER_01"].voice_entry_id == "tony"
    assert by_dual["SPEAKER_01"].match_method == "session_voice_anchor"
    assert by_dual["SPEAKER_02"].voice_entry_id == "arch_male"
    assert by_dual["SPEAKER_02"].signals.anchor_top1_score == pytest.approx(0.64, abs=1e-3)
    assert by_dual["SPEAKER_02"].signals.anchor_top2_score == pytest.approx(0.58, abs=1e-3)

    # 3. Verify run_s04c_voice_match logs local_anchor_unmatched_top2 in pipeline.log (Zero-Spoiler)
    log_path = job_dir / "pipeline.log"
    reg = ProviderRegistry(ModelsProfileConfig())
    reg.register_instance(
        "voiceprint", _AnchorVP(StageProviderConfig(provider_id="wespeaker", model_name="w"))
    )
    reg.register_instance(
        "face_recognition",
        StubFaceProvider(
            StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
            frames_sequence=[[]],
        ),
    )
    reg.register_instance(
        "active_speaker",
        _ThorASD(StageProviderConfig(provider_id="lr_asd", model_name="lr_asd")),
    )
    monkeypatch.setattr(
        "cine_pipeline.voice_bank.matcher._extract_keyframe_jpeg",
        lambda _vid, _ts, out, **_kw: (out.write_bytes(b"jpg") > 0),
    )
    monkeypatch.setattr(
        "cine_pipeline.stages.s04c_voice_match.load_dynamic_cast_embeddings",
        lambda _jd: ({}, {"SPEAKER_01": v_059}),
    )
    cfg = PipelineJobConfig(
        job_id="job_anchors",
        input_video=str(dummy_video),
        work_dir=str(tmp_path / "work"),
        voice_bank_dir=str(bank_dir),
        blind_mode=True,
    )
    tr = TranscriptRawResult(
        segments=[
            TranscriptSegment(
                id=0, start=0.0, end=2.5, speaker="CHAR_01", text="Thor", detected_gender="male"
            ),
            TranscriptSegment(
                id=1, start=3.0, end=5.0, speaker="SPEAKER_01", text="Low", detected_gender="male"
            ),
        ]
    )
    with StateStore(job_dir / "state.db") as state:
        run_s04c_voice_match(
            cfg,
            job_dir,
            tr,
            reg,
            state,
            BlindLogger(job_id="job_anchors", blind_mode=True, log_path=log_path),
        )
    log_text = log_path.read_text(encoding="utf-8")
    assert "Thor" not in log_text
    assert "Tony" not in log_text
    events = [json.loads(line) for line in log_text.splitlines() if line]
    anchor_logs = [e for e in events if e.get("event") == "local_anchor_unmatched_top2"]
    assert len(anchor_logs) == 1
    assert anchor_logs[0]["metrics"]["top1_sim"] == pytest.approx(0.59, abs=1e-3)
    assert anchor_logs[0]["metrics"]["top2_sim"] == pytest.approx(0.0, abs=1e-4)


def test_non_cast_gender_override_guards_strong_male_and_requires_min_frames(
    tmp_path: Path,
) -> None:
    from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider
    from cine_pipeline.providers.embeddings import BaseFaceProvider, FaceObservation

    bank_dir = tmp_path / "vb"
    store = VoiceBankStore(bank_dir)
    for eid, gender in (("arch_male", "male"), ("arch_female", "female")):
        _write_pcm_wav(store.resolve_asset_path(f"archetypes/{eid}.wav"), 2.0)
        store.upsert_entry(
            VoiceBankEntry(
                id=eid,
                display_name=eid,
                entry_type=VoiceEntryType.ARCHETYPE,
                gender=gender,
                ru_ref_wav=f"archetypes/{eid}.wav",
                ru_ref_text="Привет.",
            )
        )

    dummy_video = tmp_path / "movie.mp4"
    dummy_video.write_bytes(b"mp4")

    class _SeqGenderFaceProvider(BaseFaceProvider):
        def __init__(self, genders: list[str]) -> None:
            super().__init__(StageProviderConfig(provider_id="insightface", model_name="buffalo_l"))
            self._genders = genders
            self._idx = 0

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_face_embeddings(self, image_path: Path) -> list[npt.NDArray[np.float32]]:
            del image_path
            return [np.array([1.0, 0.0, 0.0], dtype=np.float32)]

        def extract_face_observations(self, image_path: Path) -> list[FaceObservation]:
            del image_path
            g = self._genders[min(self._idx, len(self._genders) - 1)]
            self._idx += 1
            return [
                FaceObservation(
                    embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    bbox=(10.0, 10.0, 150.0, 150.0),
                    det_score=0.95,
                    gender=g,
                )
            ]

    # 1. Strong acoustic male (0.99) with 2 non-ASD female reaction frames -> stays male
    male_segs = [
        TranscriptSegment(
            id=0,
            start=0.0,
            end=2.5,
            speaker="SPEAKER_00",
            text="Deep line.",
            detected_gender="male",
            gender_confidence=0.99,
        )
    ]
    res_male_2f = match_speakers_to_voice_bank(
        segments=male_segs,
        store=store,
        input_video=dummy_video,
        face_provider=_SeqGenderFaceProvider(["female", "female"]),
        num_keyframes=2,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res_male_2f.assignments[0].effective_gender == "male"
    assert res_male_2f.assignments[0].voice_entry_id == "arch_male"

    # 2. Strong acoustic male (0.99) even with 5 non-ASD female reaction frames -> still stays male
    res_male_5f = match_speakers_to_voice_bank(
        segments=male_segs,
        store=store,
        input_video=dummy_video,
        face_provider=_SeqGenderFaceProvider(["female"] * 5),
        num_keyframes=5,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res_male_5f.assignments[0].effective_gender == "male"
    assert res_male_5f.assignments[0].voice_entry_id == "arch_male"

    # 3. Youthful male voice misclassified as female:
    #    - 2 non-ASD male frames (< 4) -> stays female
    #    - 3/4 = 0.75 (< 0.80) -> stays female
    #    - 4/5 = 0.80 (>= 4 frames, >= 0.80) -> flips female -> male
    youth_segs = [
        TranscriptSegment(
            id=0,
            start=0.0,
            end=2.5,
            speaker="SPEAKER_00",
            text="Youthful line.",
            detected_gender="female",
            gender_confidence=0.82,
        )
    ]
    res_youth_2f = match_speakers_to_voice_bank(
        segments=youth_segs,
        store=store,
        input_video=dummy_video,
        face_provider=_SeqGenderFaceProvider(["male", "male"]),
        num_keyframes=2,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res_youth_2f.assignments[0].effective_gender == "female"
    assert res_youth_2f.assignments[0].voice_entry_id == "arch_female"

    res_youth_75 = match_speakers_to_voice_bank(
        segments=youth_segs,
        store=store,
        input_video=dummy_video,
        face_provider=_SeqGenderFaceProvider(["male", "male", "male", "female"]),
        num_keyframes=4,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res_youth_75.assignments[0].effective_gender == "female"
    assert res_youth_75.assignments[0].voice_entry_id == "arch_female"

    res_youth_80 = match_speakers_to_voice_bank(
        segments=youth_segs,
        store=store,
        input_video=dummy_video,
        face_provider=_SeqGenderFaceProvider(["male", "male", "male", "male", "female"]),
        num_keyframes=5,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res_youth_80.assignments[0].effective_gender == "male"
    assert res_youth_80.assignments[0].voice_entry_id == "arch_male"

    # 4. Confirmed ASD with 2/2 frames overrides gender (requires cast_face_embs to enter ASD path)
    _write_pcm_wav(store.resolve_asset_path("cast/heroine/ru_ref.wav"), 2.0)
    store.upsert_entry(
        VoiceBankEntry(
            id="heroine",
            display_name="Heroine",
            entry_type=VoiceEntryType.CAST,
            gender="female",
            ru_ref_wav="cast/heroine/ru_ref.wav",
            ru_ref_text="Привет.",
            face_embedding_npy=_save_npy(store, "cast/heroine/face.npy", [0.0, 1.0, 0.0]),
        )
    )

    class _ConfirmedMaleASD(BaseActiveSpeakerProvider):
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
            del video_path, start_sec, end_sec, audio_path
            return ActiveSpeakerObservation(
                active_face_embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                active_score=0.92,
                lip_motion_score=0.07,
                visual_gender="male",
                visual_gender_confidence=0.95,
                track_frames=5,
                backend="lr_asd",
            )

    asd_segs = [
        TranscriptSegment(
            id=0,
            start=0.0,
            end=2.0,
            speaker="SPEAKER_00",
            text="Line 1.",
            detected_gender="female",
            gender_confidence=0.80,
        ),
        TranscriptSegment(
            id=1,
            start=3.0,
            end=5.0,
            speaker="SPEAKER_00",
            text="Line 2.",
            detected_gender="female",
            gender_confidence=0.80,
        ),
    ]
    res_asd_2f = match_speakers_to_voice_bank(
        segments=asd_segs,
        store=store,
        input_video=dummy_video,
        face_provider=_SeqGenderFaceProvider(["female", "female"]),
        active_speaker_provider=_ConfirmedMaleASD(
            StageProviderConfig(provider_id="lr_asd", model_name="lr_asd")
        ),
        num_keyframes=2,
        keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
    )
    assert res_asd_2f.assignments[0].effective_gender == "male"
    assert res_asd_2f.assignments[0].voice_entry_id == "arch_male"


def test_deep_cast_anchoring_line_voice_overrides_for_mixed_cluster_and_s04c_propagation(
    tmp_path: Path,
) -> None:
    import json

    from cine_pipeline.blind_log import BlindLogger
    from cine_pipeline.providers import ProviderRegistry
    from cine_pipeline.providers.asd import ActiveSpeakerObservation, BaseActiveSpeakerProvider
    from cine_pipeline.providers.embeddings import (
        BaseFaceProvider,
        BaseVoiceprintProvider,
        FaceObservation,
    )
    from cine_pipeline.schemas import (
        DubVoiceMode,
        ModelsProfileConfig,
        PipelineJobConfig,
        TranslatedLine,
    )
    from cine_pipeline.stages.s04c_voice_match import run_s04c_voice_match
    from cine_pipeline.state import StateStore

    job_dir = tmp_path / "work" / "job_line_ov"
    job_dir.mkdir(parents=True, exist_ok=True)
    bank_dir = tmp_path / "vb"
    store = VoiceBankStore(bank_dir)

    hero_face = [1.0, 0.0, 0.0]
    vill_face = [0.0, 1.0, 0.0]
    for cid, name, face_vec in (("hero", "Hero", hero_face), ("villain", "Villain", vill_face)):
        _write_pcm_wav(store.resolve_asset_path(f"cast/{cid}/ru_ref.wav"), 2.0)
        store.upsert_entry(
            VoiceBankEntry(
                id=cid,
                display_name=name,
                entry_type=VoiceEntryType.CAST,
                gender="male",
                ru_ref_wav=f"cast/{cid}/ru_ref.wav",
                ru_ref_text="Привет.",
                face_embedding_npy=_save_npy(store, f"cast/{cid}/face.npy", face_vec),
            )
        )
    _write_pcm_wav(store.resolve_asset_path("archetypes/arch_male.wav"), 2.0)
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

    video = tmp_path / "movie.mp4"
    video.write_bytes(b"mp4")
    audio = job_dir / "s02_audio_stems" / "03_vocals_clean.wav"
    _write_pcm_wav(audio, 12.0)

    # SPEAKER_00 is a mixed cluster:
    # - seg 0: Hero face ~0.95 (no ASD needed, >= 0.58) -> override="hero"
    # - seg 1: Both Hero and Villain faces appear -> NO override (competing cast faces)
    # - seg 2: Villain face ~0.52 + confirmed_asd=True (>= 0.50) -> override="villain"
    # - seg 3: Unrelated face -> NO override
    # Because frames are mixed across segs, SPEAKER_00 falls back to arch_male,
    # while seg 0 and seg 2 get per-line overrides!
    segs = [
        TranscriptSegment(
            id=0,
            start=0.0,
            end=2.0,
            speaker="SPEAKER_00",
            text="Hero line.",
            detected_gender="male",
        ),
        TranscriptSegment(
            id=1,
            start=3.0,
            end=5.0,
            speaker="SPEAKER_00",
            text="Crowd line.",
            detected_gender="male",
        ),
        TranscriptSegment(
            id=2,
            start=6.0,
            end=8.0,
            speaker="SPEAKER_00",
            text="Villain line.",
            detected_gender="male",
        ),
        TranscriptSegment(
            id=3,
            start=9.0,
            end=11.0,
            speaker="SPEAKER_00",
            text="Extra line 1.",
            detected_gender="male",
        ),
        TranscriptSegment(
            id=4,
            start=12.0,
            end=14.0,
            speaker="SPEAKER_00",
            text="Extra line 2.",
            detected_gender="male",
        ),
        TranscriptSegment(
            id=5,
            start=15.0,
            end=17.0,
            speaker="SPEAKER_00",
            text="Extra line 3.",
            detected_gender="male",
        ),
    ]

    class _MixedFaceProvider(BaseFaceProvider):
        def __init__(self) -> None:
            super().__init__(StageProviderConfig(provider_id="insightface", model_name="buffalo_l"))
            self.call_idx = 0

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_face_embeddings(self, image_path: Path) -> list[npt.NDArray[np.float32]]:
            del image_path
            return []

        def extract_face_observations(self, image_path: Path) -> list[FaceObservation]:
            del image_path
            idx = self.call_idx
            self.call_idx += 1
            if idx < 2:
                return [
                    FaceObservation(
                        embedding=np.array([0.96, 0.28, 0.0], dtype=np.float32),
                        bbox=(10.0, 10.0, 200.0, 200.0),
                        det_score=0.95,
                        gender="male",
                    )
                ]
            if idx < 4:
                return [
                    FaceObservation(
                        embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
                        bbox=(10.0, 10.0, 220.0, 220.0),
                        det_score=0.95,
                        gender="male",
                    ),
                    FaceObservation(
                        embedding=np.array([0.0, 1.0, 0.0], dtype=np.float32),
                        bbox=(240.0, 10.0, 340.0, 110.0),
                        det_score=0.90,
                        gender="male",
                    ),
                ]
            if idx < 6:
                return [
                    FaceObservation(
                        embedding=np.array([0.0, 0.52, 0.854], dtype=np.float32),
                        bbox=(10.0, 10.0, 200.0, 200.0),
                        det_score=0.95,
                        gender="male",
                    )
                ]
            return [
                FaceObservation(
                    embedding=np.array([0.0, 0.0, 1.0], dtype=np.float32),
                    bbox=(10.0, 10.0, 200.0, 200.0),
                    det_score=0.95,
                    gender="male",
                )
            ]

    class _Seg2ASD(BaseActiveSpeakerProvider):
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
            if abs(start_sec - 6.0) < 0.2:
                return ActiveSpeakerObservation(
                    active_face_embedding=np.array([0.0, 0.52, 0.854], dtype=np.float32),
                    active_score=0.90,
                    lip_motion_score=0.05,
                    visual_gender="male",
                    visual_gender_confidence=0.95,
                    track_frames=4,
                    backend="lr_asd",
                )
            return None

    (job_dir / "translated_lines.json").write_text(
        json.dumps(
            [
                TranslatedLine(
                    segment_id=s.id, start=s.start, end=s.end, speaker=s.speaker, text_ru="Привет."
                ).model_dump(mode="json")
                for s in segs
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (job_dir / "transcript_raw.json").write_text(
        TranscriptRawResult(segments=segs).model_dump_json(indent=2),
        encoding="utf-8",
    )
    s05_seg_dir = job_dir / "s05_tts_dub" / "segments"
    s05_seg_dir.mkdir(parents=True, exist_ok=True)
    (s05_seg_dir / "seg_000000.wav").write_bytes(b"OLD_WAV")

    cfg = PipelineJobConfig(
        job_id="job_line_ov",
        input_video=str(video),
        work_dir=str(tmp_path / "work"),
        voice_bank_dir=str(bank_dir),
        dub_voice_mode=DubVoiceMode.VOICE_BANK,
        deep_cast_anchoring=True,
    )
    class _MixedVP(BaseVoiceprintProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
            if "deep_anchor_hero" in audio_path.name:
                return np.array([1.0, 0.0, 0.0], dtype=np.float32)
            if "deep_anchor_villain" in audio_path.name:
                return np.array([0.0, 1.0, 0.0], dtype=np.float32)
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)

    reg = ProviderRegistry(ModelsProfileConfig())
    reg.register_instance("face_recognition", _MixedFaceProvider())
    reg.register_instance(
        "active_speaker",
        _Seg2ASD(StageProviderConfig(provider_id="lr_asd", model_name="a")),
    )
    reg.register_instance(
        "voiceprint",
        _MixedVP(StageProviderConfig(provider_id="pyannote", model_name="wespeaker")),
    )

    def _fake_extract(_v: Path, _t: float, out: Path, **_kw: Any) -> bool:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"jpg")
        return True

    monkeypatch_ext = pytest.MonkeyPatch()
    monkeypatch_ext.setattr(
        "cine_pipeline.voice_bank.matcher._extract_keyframe_jpeg",
        _fake_extract,
    )
    try:
        log_path = job_dir / "pipeline.log"
        logger = BlindLogger(job_id="job_line_ov", blind_mode=True, log_path=log_path)
        with StateStore(job_dir / "state.db") as state:
            res = run_s04c_voice_match(cfg, job_dir, None, reg, state, logger)
    finally:
        monkeypatch_ext.undo()

    assert res.assignments[0].match_method == "archetype_fallback"
    assert res.line_voice_overrides == {"0": "hero", "2": "villain"}

    updated_lines = json.loads((job_dir / "translated_lines.json").read_text(encoding="utf-8"))
    by_sid = {item["segment_id"]: item["voice_override"] for item in updated_lines}
    assert by_sid == {0: "hero", 1: None, 2: "villain", 3: None, 4: None, 5: None}

    # S05 cached wav for seg 0 invalidated
    assert not (s05_seg_dir / "seg_000000.wav").exists()
    assert logger.health.voice_bank_line_overrides_count == 2
    assert "Hero" not in log_path.read_text(encoding="utf-8")
    assert '"voice_bank_line_overrides_count": 2' in log_path.read_text(encoding="utf-8")
