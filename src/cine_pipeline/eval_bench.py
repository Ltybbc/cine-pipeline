"""Deterministic CPU-compatible quality & invariant evaluation bench."""

from __future__ import annotations

import io
import math
import os
import tempfile
import wave
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.providers.asr import (
    BaseASRArbiterProvider,
    BaseASRProvider,
    BaseDiarizationProvider,
)
from cine_pipeline.providers.embeddings import BaseFaceProvider, BaseVoiceprintProvider
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.schemas import (
    AudioStemsResult,
    FilmGlossary,
    MediaProbeResult,
    ModelsProfileConfig,
    PipelineJobConfig,
    PipelineStage,
    SegmentStatus,
    SpeakerProfile,
    SpeakerTurn,
    StageProviderConfig,
    SubtitleSource,
    TranscriptSegment,
    VoiceBankEntry,
    VoiceEntryType,
)
from cine_pipeline.stages.s03_asr_diarize import evaluate_segment_quality
from cine_pipeline.stages.s03b_sub_sync import (
    SubtitleCue,
    estimate_offset_from_wav,
    run_s03b_sub_sync,
)
from cine_pipeline.stages.s05_tts_dub import (
    HARD_ATEMPO_MAX,
    HARD_ATEMPO_MIN,
    compute_clamped_atempo,
)
from cine_pipeline.state import StateStore
from cine_pipeline.voice_bank.matcher import match_speakers_to_voice_bank
from cine_pipeline.voice_bank.store import VoiceBankStore


class ASRHallucinationEvalMetrics(BaseModel):
    """Numeric precision/recall/F1 metrics for S03 anti-hallucination detector."""

    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    tn: int = Field(ge=0)
    fn: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    passed: bool


class SubSyncEvalMetrics(BaseModel):
    """Numeric offset error and fallback verification for S03b subtitle sync."""

    expected_offset_sec: float
    estimated_offset_sec: float
    offset_err_sec: float = Field(ge=0.0)
    fallback_sync_confidence: float = Field(ge=0.0, le=1.0)
    fallback_triggered: bool
    passed: bool


class AtempoClampEvalMetrics(BaseModel):
    """Numeric invariant verification for S05 `atempo` clamping in `[0.9, 1.2]`."""

    cases_tested: int = Field(ge=1)
    clamped_count: int = Field(ge=0)
    min_observed: float
    max_observed: float
    violations: int = Field(ge=0)
    passed: bool


class VoiceMatcherEvalMetrics(BaseModel):
    """Numeric 1-to-1 triple-signal VoiceMatcher accuracy and threshold metrics."""

    total_speakers: int = Field(ge=0)
    correct_assignments: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)
    face_threshold_passed: bool
    rumor_inclusion_passed: bool
    rumor_exclusion_passed: bool
    archetype_fallback_passed: bool
    passed: bool


class EvalReport(BaseModel):
    """Zero-Spoiler numeric quality evaluation report (`eval_report.json`)."""

    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    passed: bool
    asr_hallucination: ASRHallucinationEvalMetrics
    sub_sync: SubSyncEvalMetrics
    atempo_clamp: AtempoClampEvalMetrics
    voice_matcher: VoiceMatcherEvalMetrics


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _write_speech_burst_wav(
    wav_path: Path,
    *,
    duration_sec: float,
    bursts: list[tuple[float, float]],
    sample_rate: int = 16000,
) -> None:
    n_samples = int(round(duration_sec * sample_rate))
    signal = np.zeros(n_samples, dtype=np.float32)
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    for start_s, end_s in bursts:
        i0 = max(0, int(round(start_s * sample_rate)))
        i1 = min(n_samples, int(round(end_s * sample_rate)))
        if i1 > i0:
            signal[i0:i1] = 0.6 * np.sin(2.0 * np.pi * 440.0 * t[i0:i1])

    pcm = (np.clip(signal, -1.0, 1.0) * 32767.0).astype(np.int16)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


class _EvalStubArbiter(BaseASRArbiterProvider):
    def __init__(self, config: StageProviderConfig, text: str) -> None:
        super().__init__(config)
        self._text = text

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "eval_arbiter")

    def recognize(self, _audio_path: Path) -> str:
        return self._text


class _EvalStubASR(BaseASRProvider):
    def healthcheck(self) -> tuple[bool, str]:
        return (True, "eval_asr")

    def transcribe(
        self,
        _audio_path: Path,
        *,
        language: str = "en",
        hotwords: str | None = None,
    ) -> list[TranscriptSegment]:
        del language, hotwords
        return [
            TranscriptSegment(id=0, start=3.0, end=5.0, text="Completely different speech."),
        ]


class _EvalStubDiarizer(BaseDiarizationProvider):
    def healthcheck(self) -> tuple[bool, str]:
        return (True, "eval_diarizer")

    def diarize(
        self,
        _audio_path: Path,
        *,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        clustering_threshold: float | None = None,
    ) -> list[SpeakerTurn]:
        del min_speakers, max_speakers, clustering_threshold
        return [SpeakerTurn(start=0.0, end=16.0, speaker="SPEAKER_00")]


class _EvalStubVoiceprint(BaseVoiceprintProvider):
    def __init__(self, config: StageProviderConfig, by_call: list[npt.NDArray[np.float32]]) -> None:
        super().__init__(config)
        self._by_call = by_call
        self._idx = 0

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "eval_vp")

    def extract_voiceprint(self, _audio_path: Path) -> npt.NDArray[np.float32]:
        vec = self._by_call[min(self._idx, len(self._by_call) - 1)]
        self._idx += 1
        return vec


class _EvalStubFace(BaseFaceProvider):
    def __init__(
        self,
        config: StageProviderConfig,
        frames_sequence: list[list[npt.NDArray[np.float32]]],
    ) -> None:
        super().__init__(config)
        self._frames = frames_sequence
        self._idx = 0

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "eval_face")

    def extract_face_embeddings(self, _image_path: Path) -> list[npt.NDArray[np.float32]]:
        embs = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return embs


def eval_asr_hallucination() -> ASRHallucinationEvalMetrics:
    """Evaluate `evaluate_segment_quality()` on synthetic normal & hallucinated segments."""
    cases: list[tuple[TranscriptSegment, bool]] = [
        (TranscriptSegment(id=0, start=0.0, end=2.5, text="We need to leave before dawn."), False),
        (TranscriptSegment(id=1, start=3.0, end=5.2, text="Where did you put the keys?"), False),
        (
            TranscriptSegment(
                id=2,
                start=6.0,
                end=8.5,
                text="Check the perimeter and report back.",
                compression_ratio=1.4,
                avg_logprob=-0.22,
                no_speech_prob=0.05,
            ),
            False,
        ),
        (
            TranscriptSegment(
                id=3,
                start=9.0,
                end=11.0,
                text="I hear footsteps near the gate.",
                compression_ratio=1.2,
                avg_logprob=-0.35,
                no_speech_prob=0.10,
            ),
            False,
        ),
        (TranscriptSegment(id=4, start=12.0, end=14.0, text="Hold the line, stay calm."), False),
        (
            TranscriptSegment(id=5, start=15.0, end=17.5, text="Everything is ready for launch."),
            False,
        ),
        # Hallucinations / suspect cases
        (
            TranscriptSegment(
                id=6, start=18.0, end=20.0, text="you know you know you know you know"
            ),
            True,
        ),
        (
            TranscriptSegment(
                id=7, start=21.0, end=23.0, text="Thanks for watching and please subscribe!"
            ),
            True,
        ),
        (
            TranscriptSegment(
                id=8, start=24.0, end=26.0, text="Subtitles by amara.org community"
            ),
            True,
        ),
        (TranscriptSegment(id=9, start=27.0, end=28.0, text="♪ music playing ♪"), True),
        (
            TranscriptSegment(
                id=10,
                start=29.0,
                end=31.0,
                text="Normal looking words.",
                compression_ratio=2.5,
            ),
            True,
        ),
        (
            TranscriptSegment(
                id=11,
                start=32.0,
                end=34.0,
                text="Low confidence murmur.",
                avg_logprob=-0.95,
            ),
            True,
        ),
        (
            TranscriptSegment(
                id=12,
                start=35.0,
                end=37.0,
                text="Silent room noise.",
                no_speech_prob=0.80,
            ),
            True,
        ),
        (
            TranscriptSegment(
                id=13,
                start=38.0,
                end=38.4,
                text="This sentence is way too fast for four hundred milliseconds.",
            ),
            True,
        ),
        (TranscriptSegment(id=14, start=39.0, end=40.0, text="   "), True),
    ]

    tp = fp = tn = fn = 0
    for seg, expected_suspect in cases:
        predicted_suspect = evaluate_segment_quality(seg) == SegmentStatus.SUSPECT
        if predicted_suspect and expected_suspect:
            tp += 1
        elif predicted_suspect and not expected_suspect:
            fp += 1
        elif not predicted_suspect and not expected_suspect:
            tn += 1
        else:
            fn += 1

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1 = (
        round((2.0 * precision * recall) / (precision + recall), 4)
        if (precision + recall) > 0.0
        else 0.0
    )
    return ASRHallucinationEvalMetrics(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        passed=(precision >= 0.99 and recall >= 0.99),
    )


def eval_sub_sync() -> SubSyncEvalMetrics:
    """Evaluate RMS subtitle offset estimation and low-confidence ASR fallback."""
    with tempfile.TemporaryDirectory(prefix="cine_eval_sync_") as tmp_str:
        tmp_dir = Path(tmp_str)
        asr_wav = tmp_dir / "s02_audio_stems" / "04_asr_16k_mono.wav"
        bursts = [(3.0, 5.0), (7.5, 9.5), (12.0, 14.0)]
        _write_speech_burst_wav(asr_wav, duration_sec=16.0, bursts=bursts)

        expected_offset = 2.0
        cues = [
            SubtitleCue(start=1.0, end=3.0, text="First line of dialogue."),
            SubtitleCue(start=5.5, end=7.5, text="Second line of dialogue."),
            SubtitleCue(start=10.0, end=12.0, text="Third line of dialogue."),
        ]
        estimated_offset = estimate_offset_from_wav(cues, asr_wav)
        offset_err = round(abs(estimated_offset - expected_offset), 4)

        # Fallback test: misaligned text -> low sync_confidence -> fallback_to_asr=True
        job_dir = tmp_dir / "job"
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "s02_audio_stems").mkdir(parents=True, exist_ok=True)
        _write_speech_burst_wav(
            job_dir / "s02_audio_stems" / "04_asr_16k_mono.wav",
            duration_sec=16.0,
            bursts=bursts,
        )
        ext_sub = tmp_dir / "bad_sync.srt"
        ext_sub.write_text(
            "1\n00:00:03,000 --> 00:00:05,000\nAlpha bravo charlie delta\n\n"
            "2\n00:00:07,500 --> 00:00:09,500\nEcho foxtrot golf hotel\n",
            encoding="utf-8",
        )
        stems = AudioStemsResult(
            source_audio="s01_extract/source_audio.wav",
            crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
            vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
            me_stem_wav="s02_audio_stems/02_me_stem.wav",
            vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
            asr_16k_mono_wav="s02_audio_stems/04_asr_16k_mono.wav",
        )
        (job_dir / "s02_audio_stems" / "stems.json").write_text(
            stems.model_dump_json(indent=2), encoding="utf-8"
        )
        probe = MediaProbeResult(
            duration_sec=16.0,
            extracted_audio_wav="s01_extract/source_audio.wav",
        )
        job_cfg = PipelineJobConfig(
            job_id="eval_sync",
            input_video="dummy.mp4",
            work_dir=str(tmp_dir),
            subtitle_source=SubtitleSource.EXTERNAL_FILE,
            external_subtitle_path=str(ext_sub),
            fallback_to_asr_on_bad_sync=True,
            blind_mode=True,
        )
        profile = ModelsProfileConfig()
        registry = ProviderRegistry(profile)
        registry.register_instance(
            "asr_arbiter",
            _EvalStubArbiter(profile.asr_arbiter, "unrelated quantum astrophysics lecture"),
        )
        registry.register_instance("asr_primary", _EvalStubASR(profile.asr_primary))
        registry.register_instance("diarization", _EvalStubDiarizer(profile.diarization))

        logger = BlindLogger(job_id="eval_sync", blind_mode=True, stream=io.StringIO())
        with StateStore(job_dir / "state.db") as state:
            state.save_artifact(
                PipelineStage.AUDIO_STEMS.value, "stems_json", "s02_audio_stems/stems.json"
            )
            res = run_s03b_sub_sync(job_cfg, job_dir, probe, registry, state, logger)

        sync_conf = float(res.sync_confidence if res.sync_confidence is not None else 0.0)
        fallback_ok = bool(res.fallback_to_asr and sync_conf < 0.65)
        passed = (offset_err <= 0.15) and fallback_ok

        return SubSyncEvalMetrics(
            expected_offset_sec=expected_offset,
            estimated_offset_sec=estimated_offset,
            offset_err_sec=offset_err,
            fallback_sync_confidence=sync_conf,
            fallback_triggered=res.fallback_to_asr,
            passed=passed,
        )


def eval_atempo_clamp() -> AtempoClampEvalMetrics:
    """Verify `compute_clamped_atempo()` stays strictly within `[0.9, 1.25]` across extremes."""
    cases: list[tuple[float, float, float, float, float]] = [
        (0.2, 2.0, 0.0, 0.9, 1.25),
        (1.0, 5.0, 0.0, 0.9, 1.25),
        (10.0, 1.0, 0.0, 0.9, 1.25),
        (25.0, 2.0, 0.5, 0.9, 1.25),
        (2.0, 2.0, 0.0, 0.9, 1.25),
        (2.3, 2.0, 0.0, 0.9, 1.25),
        (2.3, 2.0, 1.0, 0.9, 1.25),
        (1.9, 2.0, 0.0, 0.9, 1.25),
        # Attempted out-of-bounds min/max must still clamp to [0.9, 1.25]
        (0.1, 4.0, 0.0, 0.5, 2.0),
        (40.0, 1.0, 0.0, 0.5, 2.0),
        (0.0, 2.0, 0.0, 0.9, 1.25),
        (-1.0, 2.0, 0.0, 0.9, 1.25),
        (math.nan, 2.0, 0.0, 0.9, 1.25),
        (math.inf, 2.0, 0.0, 0.9, 1.25),
    ]

    tempos: list[float] = []
    clamped_count = 0
    violations = 0
    for actual_dur, slot_dur, next_gap, mn, mx in cases:
        tempo, was_clamped = compute_clamped_atempo(actual_dur, slot_dur, next_gap, mn, mx)
        tempos.append(tempo)
        if was_clamped:
            clamped_count += 1
        if tempo < HARD_ATEMPO_MIN or tempo > HARD_ATEMPO_MAX:
            violations += 1

    return AtempoClampEvalMetrics(
        cases_tested=len(cases),
        clamped_count=clamped_count,
        min_observed=min(tempos),
        max_observed=max(tempos),
        violations=violations,
        passed=(violations == 0 and clamped_count > 0),
    )


def eval_voice_matcher() -> VoiceMatcherEvalMetrics:
    """Evaluate 1-to-1 triple-signal VoiceMatcher (voice, face >=0.40, rumor, archetypes)."""
    with tempfile.TemporaryDirectory(prefix="cine_eval_vm_") as tmp_str:
        tmp_dir = Path(tmp_str)
        store = VoiceBankStore(tmp_dir / "voice_bank")

        def _save_vec(rel: str, vec: list[float]) -> str:
            path = store.resolve_asset_path(rel)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.array(vec, dtype=np.float32))
            return rel

        vp_a = _save_vec("cast/actor_voice/vp.npy", [1.0, 0.0, 0.0, 0.0])
        fe_b = _save_vec("cast/actor_face/face.npy", [0.0, 1.0, 0.0, 0.0])
        vp_rumor = _save_vec("cast/actor_rumor/vp.npy", [0.0, 0.0, 1.0, 0.0])

        for entry in (
            VoiceBankEntry(
                id="actor_voice",
                display_name="Voice Cast",
                gender="male",
                ru_ref_wav="cast/actor_voice/ru_ref.wav",
                ru_ref_text="Пример",
                en_voiceprint_npy=vp_a,
            ),
            VoiceBankEntry(
                id="actor_face",
                display_name="Face Cast",
                gender="female",
                ru_ref_wav="cast/actor_face/ru_ref.wav",
                ru_ref_text="Пример",
                face_embedding_npy=fe_b,
            ),
            VoiceBankEntry(
                id="actor_rumor",
                display_name="Rumor Cast",
                is_rumor=True,
                gender="male",
                ru_ref_wav="cast/actor_rumor/ru_ref.wav",
                ru_ref_text="Пример",
                en_voiceprint_npy=vp_rumor,
            ),
            VoiceBankEntry(
                id="arch_male",
                display_name="Arch Male",
                entry_type=VoiceEntryType.ARCHETYPE,
                gender="male",
                age_group="adult",
                ru_ref_wav="archetypes/arch_male/ru_ref.wav",
                ru_ref_text="Пример",
            ),
        ):
            wav_p = store.resolve_asset_path(entry.ru_ref_wav)
            _write_speech_burst_wav(wav_p, duration_sec=0.5, bursts=[(0.0, 0.4)])
            store.upsert_entry(entry)

        audio_wav = tmp_dir / "audio.wav"
        _write_speech_burst_wav(
            audio_wav,
            duration_sec=8.0,
            bursts=[(0.0, 1.5), (2.0, 3.5), (4.0, 5.5), (6.0, 7.5)],
        )
        dummy_video = tmp_dir / "movie.mp4"
        dummy_video.write_bytes(b"mp4")

        segments = [
            TranscriptSegment(id=0, start=0.0, end=1.5, speaker="SPEAKER_00", text="Line zero"),
            TranscriptSegment(id=1, start=2.0, end=3.5, speaker="SPEAKER_01", text="Line one"),
            TranscriptSegment(id=2, start=4.0, end=5.5, speaker="SPEAKER_02", text="Line two"),
            TranscriptSegment(id=3, start=6.0, end=7.5, speaker="SPEAKER_03", text="Line three"),
        ]
        glossary = FilmGlossary(
            speakers=[
                SpeakerProfile(speaker_id="SPEAKER_00", gender="male", age_group="adult"),
                SpeakerProfile(speaker_id="SPEAKER_01", gender="female", age_group="adult"),
                SpeakerProfile(speaker_id="SPEAKER_02", gender="male", age_group="adult"),
                SpeakerProfile(speaker_id="SPEAKER_03", gender="male", age_group="adult"),
            ]
        )

        vp_vectors = [
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),  # SPEAKER_00 -> actor_voice
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),  # SPEAKER_01 -> unmatched by voice
            np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),  # SPEAKER_02 -> actor_rumor
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),  # SPEAKER_03 -> archetype fallback
        ]
        # 12 frames per speaker:
        # SPEAKER_01 gets 6/12 = 0.50 (>= 0.40) match to actor_face
        # SPEAKER_03 gets 3/12 = 0.25 (< 0.40) match to actor_face -> must fallback to arch_male
        face_hit = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        face_miss = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        frames_seq: list[list[npt.NDArray[np.float32]]] = (
            [[face_miss]] * 12
            + [[face_hit]] * 6
            + [[face_miss]] * 6
            + [[face_miss]] * 12
            + [[face_hit]] * 3
            + [[face_miss]] * 9
        )

        profile = ModelsProfileConfig()
        res_rumor_on = match_speakers_to_voice_bank(
            segments=segments,
            store=store,
            glossary=glossary,
            audio_path=audio_wav,
            input_video=dummy_video,
            voiceprint_provider=_EvalStubVoiceprint(profile.voiceprint, vp_vectors),
            face_provider=_EvalStubFace(profile.face_recognition, frames_seq),
            allow_rumor_voices=True,
            keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
        )
        by_spk_on = {a.speaker_id: a for a in res_rumor_on.assignments}
        expected_on = {
            "SPEAKER_00": "actor_voice",
            "SPEAKER_01": "actor_face",
            "SPEAKER_02": "actor_rumor",
            "SPEAKER_03": "arch_male",
        }
        correct = sum(
            1 for spk, exp_id in expected_on.items() if by_spk_on[spk].voice_entry_id == exp_id
        )
        face_ok = (
            by_spk_on["SPEAKER_01"].voice_entry_id == "actor_face"
            and by_spk_on["SPEAKER_01"].signals.face_match_ratio >= 0.40
            and by_spk_on["SPEAKER_03"].voice_entry_id == "arch_male"
        )
        rumor_in_ok = (
            by_spk_on["SPEAKER_02"].voice_entry_id == "actor_rumor"
            and by_spk_on["SPEAKER_02"].is_rumor is True
        )
        arch_ok = (
            by_spk_on["SPEAKER_03"].voice_entry_id == "arch_male"
            and by_spk_on["SPEAKER_03"].is_fallback_archetype is True
        )

        res_rumor_off = match_speakers_to_voice_bank(
            segments=segments,
            store=store,
            glossary=glossary,
            audio_path=audio_wav,
            input_video=dummy_video,
            voiceprint_provider=_EvalStubVoiceprint(profile.voiceprint, vp_vectors),
            face_provider=_EvalStubFace(profile.face_recognition, frames_seq),
            allow_rumor_voices=False,
            keyframe_extractor=lambda _v, _t, out: (out.write_bytes(b"jpg") > 0),
        )
        by_spk_off = {a.speaker_id: a for a in res_rumor_off.assignments}
        rumor_ex_ok = by_spk_off["SPEAKER_02"].voice_entry_id != "actor_rumor"

        accuracy = round(correct / float(len(expected_on)), 4)
        passed = (
            accuracy == 1.0 and face_ok and rumor_in_ok and rumor_ex_ok and arch_ok
        )
        return VoiceMatcherEvalMetrics(
            total_speakers=len(expected_on),
            correct_assignments=correct,
            accuracy=accuracy,
            face_threshold_passed=face_ok,
            rumor_inclusion_passed=rumor_in_ok,
            rumor_exclusion_passed=rumor_ex_ok,
            archetype_fallback_passed=arch_ok,
            passed=passed,
        )


def run_eval_benchmark(output_path: Path | None = None) -> EvalReport:
    """Run all deterministic CPU quality benchmarks and optionally save `eval_report.json`."""
    asr_res = eval_asr_hallucination()
    sync_res = eval_sub_sync()
    atempo_res = eval_atempo_clamp()
    vm_res = eval_voice_matcher()

    overall = (
        asr_res.passed and sync_res.passed and atempo_res.passed and vm_res.passed
    )
    report = EvalReport(
        passed=overall,
        asr_hallucination=asr_res,
        sub_sync=sync_res,
        atempo_clamp=atempo_res,
        voice_matcher=vm_res,
    )
    if output_path is not None:
        _atomic_write_text(output_path, report.model_dump_json(indent=2) + "\n")
    return report
