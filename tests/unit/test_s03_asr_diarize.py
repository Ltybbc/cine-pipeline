"""Unit tests for Stage 03 (ASR quality, Parakeet arbitration, diarization, Zero-Spoiler)."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.providers import (
    BaseASRArbiterProvider,
    BaseASRProvider,
    BaseDiarizationProvider,
    ProviderRegistry,
)
from cine_pipeline.schemas import (
    AudioStemsResult,
    ModelsProfileConfig,
    PipelineJobConfig,
    PipelineStage,
    SegmentStatus,
    SpeakerTurn,
    StageProviderConfig,
    TranscriptSegment,
)
from cine_pipeline.stages.s03_asr_diarize import (
    assign_speakers_by_max_overlap,
    evaluate_segment_quality,
    merge_adjacent_same_speaker_segments,
    run_s03_asr_diarize,
    slice_wav_segment,
)
from cine_pipeline.state import StateStore


def _write_sine_wav(path: Path, *, duration_sec: float, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total_frames = int(round(duration_sec * sample_rate))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        frames = bytearray()
        for idx in range(total_frames):
            sample = int(8000 * math.sin(2.0 * math.pi * 440.0 * idx / sample_rate))
            frames.extend(struct.pack("<h", sample))
        handle.writeframes(bytes(frames))


@pytest.mark.parametrize(
    ("seg", "expected"),
    [
        (
            TranscriptSegment(
                id=0,
                start=0.0,
                end=2.0,
                text="Normal clean line.",
                compression_ratio=1.2,
                avg_logprob=-0.2,
                no_speech_prob=0.1,
            ),
            SegmentStatus.OK,
        ),
        (
            TranscriptSegment(id=1, start=0.0, end=2.0, text="Bad ratio.", compression_ratio=2.3),
            SegmentStatus.SUSPECT,
        ),
        (
            TranscriptSegment(id=2, start=0.0, end=2.0, text="Low logprob.", avg_logprob=-0.8),
            SegmentStatus.SUSPECT,
        ),
        (
            TranscriptSegment(id=3, start=0.0, end=2.0, text="No speech.", no_speech_prob=0.6),
            SegmentStatus.SUSPECT,
        ),
        (
            TranscriptSegment(id=4, start=0.0, end=1.0, text="A" * 36),
            SegmentStatus.SUSPECT,
        ),
        (
            TranscriptSegment(id=5, start=0.0, end=3.0, text="yeah yeah yeah right"),
            SegmentStatus.SUSPECT,
        ),
        (
            TranscriptSegment(id=6, start=0.0, end=4.0, text="go away go away go away"),
            SegmentStatus.SUSPECT,
        ),
        (
            TranscriptSegment(id=7, start=0.0, end=2.0, text="Thanks for watching!"),
            SegmentStatus.SUSPECT,
        ),
        (
            TranscriptSegment(id=8, start=0.0, end=2.0, text="Please subscribe now"),
            SegmentStatus.SUSPECT,
        ),
        (
            TranscriptSegment(id=9, start=0.0, end=2.0, text="Subtitles by amara.org"),
            SegmentStatus.SUSPECT,
        ),
        (
            TranscriptSegment(id=10, start=0.0, end=2.0, text="♪ music playing ♪"),
            SegmentStatus.SUSPECT,
        ),
    ],
)
def test_evaluate_segment_quality_rules(seg: TranscriptSegment, expected: SegmentStatus) -> None:
    assert evaluate_segment_quality(seg) == expected


def test_assign_speakers_by_max_overlap() -> None:
    segments = [
        TranscriptSegment(id=0, start=1.0, end=5.0, text="Line one"),
        TranscriptSegment(id=1, start=6.0, end=8.0, text="Line two"),
    ]
    turns = [
        SpeakerTurn(start=0.0, end=2.0, speaker="SPEAKER_00"),
        SpeakerTurn(start=2.0, end=5.0, speaker="SPEAKER_01"),
    ]
    linked = assign_speakers_by_max_overlap(segments, turns)
    assert linked[0].speaker == "SPEAKER_01"
    assert linked[1].speaker == "SPEAKER_00"


def test_slice_wav_segment_splits_over_25s(tmp_path: Path) -> None:
    wav_path = tmp_path / "long.wav"
    _write_sine_wav(wav_path, duration_sec=32.0)
    slices = slice_wav_segment(wav_path, 0.0, 32.0, tmp_path / "slices", max_chunk_sec=25.0)
    assert len(slices) == 2
    durations: list[float] = []
    for s in slices:
        with wave.open(str(s), "rb") as h:
            durations.append(h.getnframes() / float(h.getframerate()))
    assert pytest.approx(durations[0], abs=0.05) == 25.0
    assert pytest.approx(durations[1], abs=0.05) == 7.0


class _FakeASR(BaseASRProvider):
    def __init__(
        self, cfg: StageProviderConfig, segments: list[TranscriptSegment], log: list[str]
    ) -> None:
        super().__init__(cfg)
        self._segments = segments
        self._log = log

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "ok")

    def transcribe(self, audio_path: Path, *, language: str = "en") -> list[TranscriptSegment]:
        self._log.append("primary_transcribe")
        return list(self._segments)

    def unload(self) -> None:
        self._log.append("primary_unload")
        super().unload()


class _FakeArbiter(BaseASRArbiterProvider):
    def __init__(
        self,
        cfg: StageProviderConfig,
        responses: list[str],
        log: list[str],
    ) -> None:
        super().__init__(cfg)
        self._responses = list(responses)
        self._log = log
        self.calls: list[float] = []

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "ok")

    def recognize(self, audio_path: Path) -> str:
        with wave.open(str(audio_path), "rb") as h:
            self.calls.append(h.getnframes() / float(h.getframerate()))
        self._log.append("arbiter_recognize")
        return self._responses.pop(0) if self._responses else ""

    def unload(self) -> None:
        self._log.append("arbiter_unload")
        super().unload()


class _FakeDiarizer(BaseDiarizationProvider):
    def __init__(
        self,
        cfg: StageProviderConfig,
        turns: list[SpeakerTurn],
        log: list[str],
        *,
        crash_msg: str | None = None,
    ) -> None:
        super().__init__(cfg)
        self._turns = turns
        self._log = log
        self._crash_msg = crash_msg

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "ok")

    def diarize(self, audio_path: Path) -> list[SpeakerTurn]:
        self._log.append("diarize")
        if self._crash_msg is not None:
            raise RuntimeError(self._crash_msg)
        return list(self._turns)

    def unload(self) -> None:
        self._log.append("diarizer_unload")
        super().unload()


def test_s03_arbitration_slicing_unload_resume_and_zero_spoiler(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "work" / "job_s03"
    asr_wav_rel = "s02_audio_stems/04_asr_16k_mono.wav"
    _write_sine_wav(job_dir / asr_wav_rel, duration_sec=36.0)

    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
        asr_16k_mono_wav=asr_wav_rel,
    )
    cfg = PipelineJobConfig(
        job_id="job_s03",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    spoiler_text_1 = "SECRET_PLOT_TWIST_HELLO"
    spoiler_text_2 = "Thanks for watching SECRET_OUTRO"
    spoiler_text_3 = "SPOILER_LONG_MONOLOGUE"
    spoiler_crash = "CRASH_SPOILER_PHRASE_999"

    raw_segments = [
        TranscriptSegment(
            id=0, start=0.5, end=2.5, text=spoiler_text_1, avg_logprob=-0.2, compression_ratio=1.1
        ),
        TranscriptSegment(
            id=1, start=3.0, end=5.0, text=spoiler_text_2, avg_logprob=-0.2, compression_ratio=1.1
        ),
        TranscriptSegment(
            id=2, start=5.5, end=35.5, text=spoiler_text_3, avg_logprob=-0.95, compression_ratio=1.1
        ),
    ]
    turns = [
        SpeakerTurn(start=0.0, end=4.0, speaker="SPEAKER_01"),
        SpeakerTurn(start=5.0, end=36.0, speaker="SPEAKER_02"),
    ]

    profile = ModelsProfileConfig()
    call_log: list[str] = []
    arbiter = _FakeArbiter(profile.asr_arbiter, ["", "Part one", "part two"], call_log)

    reg_fail = ProviderRegistry(profile)
    reg_fail.register_instance("asr_primary", _FakeASR(profile.asr_primary, raw_segments, call_log))
    reg_fail.register_instance("asr_arbiter", arbiter)
    reg_fail.register_instance(
        "diarization",
        _FakeDiarizer(profile.diarization, turns, call_log, crash_msg=spoiler_crash),
    )

    log_path = job_dir / "pipeline.log"
    logger = BlindLogger(job_id="job_s03", blind_mode=True, log_path=log_path)

    with StateStore(job_dir / "state.db") as state:
        with pytest.raises(RuntimeError):
            run_s03_asr_diarize(cfg, job_dir, stems, reg_fail, state, logger)

        assert state.is_done(PipelineStage.ASR_DIARIZE.value, chunk_id="primary_asr") is True
        assert state.is_done(PipelineStage.ASR_DIARIZE.value, chunk_id="arbitration") is True
        assert state.is_done(PipelineStage.ASR_DIARIZE.value, chunk_id="diarization") is False

    # Verify >25s segment was sliced into <=25s chunks and models were unloaded between steps
    assert len(arbiter.calls) == 3
    assert all(dur <= 25.05 for dur in arbiter.calls)
    assert "primary_unload" in call_log
    assert "arbiter_unload" in call_log
    assert "diarizer_unload" in call_log

    # Resume: primary_asr & arbitration must be skipped, only diarization runs
    call_log.clear()
    reg_ok = ProviderRegistry(profile)
    reg_ok.register_instance("asr_primary", _FakeASR(profile.asr_primary, raw_segments, call_log))
    reg_ok.register_instance("asr_arbiter", _FakeArbiter(profile.asr_arbiter, [], call_log))
    reg_ok.register_instance("diarization", _FakeDiarizer(profile.diarization, turns, call_log))

    with StateStore(job_dir / "state.db") as resumed_state:
        result = run_s03_asr_diarize(cfg, job_dir, stems, reg_ok, resumed_state, logger)

    assert call_log == ["diarize", "diarizer_unload"]
    assert result.total_segments_raw == 3
    assert result.dropped_hallucinations == 1
    assert result.suspect_count == 2
    assert result.unique_speakers == 2

    assert result.segments[0].status == SegmentStatus.OK
    assert result.segments[0].speaker == "SPEAKER_01"
    assert result.segments[1].status == SegmentStatus.DROPPED_HALLUCINATION
    assert result.segments[1].arbiter_text_en is None
    assert result.segments[2].status == SegmentStatus.SUSPECT
    assert result.segments[2].arbiter_text_en == "Part one part two"
    assert result.segments[2].speaker == "SPEAKER_02"
    assert (job_dir / "transcript_raw.json").exists()

    # Zero-Spoiler check across stdout, stderr, and pipeline.log
    captured = capsys.readouterr()
    log_contents = log_path.read_text(encoding="utf-8")
    for secret_str in (spoiler_text_1, spoiler_text_2, spoiler_text_3, spoiler_crash):
        assert secret_str not in captured.out
        assert secret_str not in captured.err
        assert secret_str not in log_contents


def test_merge_adjacent_same_speaker_segments_rules() -> None:
    segments = [
        # 0 & 1: same speaker, gap 0.30s < 0.45s, total 3.3s <= 8.0s -> MERGE
        TranscriptSegment(
            id=0, start=0.0, end=1.5, speaker="SPEAKER_00", text="Hello there.", avg_logprob=-0.2
        ),
        TranscriptSegment(
            id=1, start=1.8, end=3.3, speaker="SPEAKER_00", text="How are you?", avg_logprob=-0.4
        ),
        # 2: same speaker, gap 0.50s >= 0.45s -> DO NOT MERGE
        TranscriptSegment(
            id=2, start=3.8, end=5.0, speaker="SPEAKER_00", text="After pause.", avg_logprob=-0.2
        ),
        # 3: different speaker, gap 0.10s -> DO NOT MERGE
        TranscriptSegment(
            id=3, start=5.1, end=9.0, speaker="SPEAKER_01", text="I am fine.", avg_logprob=-0.2
        ),
        # 4: same speaker as 3, gap 0.10s, combined 9.0 -> 13.5 is 8.4s > 8.0s -> DO NOT MERGE
        TranscriptSegment(
            id=4, start=9.1, end=13.5, speaker="SPEAKER_01", text="Long reply.", avg_logprob=-0.2
        ),
        # 5: SUSPECT segment -> DO NOT MERGE with 4 or 6
        TranscriptSegment(
            id=5,
            start=13.6,
            end=14.2,
            speaker="SPEAKER_01",
            text="Suspect bit",
            status=SegmentStatus.SUSPECT,
        ),
        # 6: OK segment after SUSPECT
        TranscriptSegment(
            id=6, start=14.3, end=15.0, speaker="SPEAKER_01", text="Clean bit.", avg_logprob=-0.1
        ),
    ]

    merged = merge_adjacent_same_speaker_segments(segments)
    assert len(merged) == 6
    assert [seg.id for seg in merged] == [0, 1, 2, 3, 4, 5]
    assert merged[0].start == 0.0
    assert merged[0].end == 3.3
    assert merged[0].text == "Hello there. How are you?"
    assert merged[1].text == "After pause."
    assert merged[2].text == "I am fine."
    assert merged[3].text == "Long reply."
    assert merged[4].status == SegmentStatus.SUSPECT
    assert merged[5].text == "Clean bit."


def test_s03_merges_short_segments_and_forwards_speaker_bounds(tmp_path: Path) -> None:
    job_dir = tmp_path / "work" / "job_s03_merge"
    asr_wav_rel = "s02_audio_stems/04_asr_16k_mono.wav"
    _write_sine_wav(job_dir / asr_wav_rel, duration_sec=10.0)

    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
        asr_16k_mono_wav=asr_wav_rel,
    )
    cfg = PipelineJobConfig(
        job_id="job_s03_merge",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        diarization_min_speakers=2,
        diarization_max_speakers=5,
        blind_mode=True,
    )

    raw_segments = [
        TranscriptSegment(id=0, start=0.2, end=1.2, text="First part.", avg_logprob=-0.2),
        TranscriptSegment(id=1, start=1.5, end=2.5, text="Second part.", avg_logprob=-0.2),
        TranscriptSegment(id=2, start=3.2, end=4.2, text="Other speaker.", avg_logprob=-0.2),
    ]
    turns = [
        SpeakerTurn(start=0.0, end=2.8, speaker="SPEAKER_00"),
        SpeakerTurn(start=3.0, end=5.0, speaker="SPEAKER_01"),
    ]

    captured_bounds: list[tuple[int | None, int | None]] = []

    class _BoundedDiarizer(BaseDiarizationProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def diarize(
            self,
            audio_path: Path,
            *,
            min_speakers: int | None = None,
            max_speakers: int | None = None,
        ) -> list[SpeakerTurn]:
            del audio_path
            captured_bounds.append((min_speakers, max_speakers))
            return list(turns)

    profile = ModelsProfileConfig()
    call_log: list[str] = []
    reg = ProviderRegistry(profile)
    reg.register_instance("asr_primary", _FakeASR(profile.asr_primary, raw_segments, call_log))
    reg.register_instance("asr_arbiter", _FakeArbiter(profile.asr_arbiter, [], call_log))
    reg.register_instance("diarization", _BoundedDiarizer(profile.diarization))

    logger = BlindLogger(job_id="job_s03_merge", blind_mode=True)
    with StateStore(job_dir / "state.db") as state:
        res = run_s03_asr_diarize(cfg, job_dir, stems, reg, state, logger)

    assert captured_bounds == [(2, 5)]
    assert res.total_segments_raw == 2
    assert res.unique_speakers == 2
    assert res.segments[0].text == "First part. Second part."
    assert res.segments[0].start == 0.2
    assert res.segments[0].end == 2.5
    assert res.segments[1].text == "Other speaker."


def test_merge_adjacent_same_speaker_syntactic_rules() -> None:
    segments = [
        # Unfinished sentence (no . ? !) with 0.70s gap (< 0.85s) and 9.0s span (<= 9.5s) -> MERGE
        TranscriptSegment(id=0, start=0.0, end=4.0, speaker="SPEAKER_00", text="Wait until I"),
        TranscriptSegment(
            id=1, start=4.7, end=9.0, speaker="SPEAKER_00", text="open the door."
        ),
        # Terminal punctuation (.) with 0.70s gap (>= 0.45s) -> DO NOT MERGE
        TranscriptSegment(
            id=2, start=9.7, end=11.0, speaker="SPEAKER_00", text="Next sentence."
        ),
    ]
    merged = merge_adjacent_same_speaker_segments(segments)
    assert len(merged) == 2
    assert merged[0].text == "Wait until I open the door."
    assert merged[0].start == 0.0
    assert merged[0].end == 9.0
    assert merged[1].text == "Next sentence."


def test_s03_diarize_uses_vocals_raw_and_auto_retries_on_collapse(tmp_path: Path) -> None:
    job_dir = tmp_path / "work" / "job_s03_retry"
    asr_wav_rel = "s02_audio_stems/04_asr_16k_mono.wav"
    vocals_raw_rel = "s02_audio_stems/02_vocals_raw.wav"
    _write_sine_wav(job_dir / asr_wav_rel, duration_sec=50.0, sample_rate=16000)
    _write_sine_wav(job_dir / vocals_raw_rel, duration_sec=50.0, sample_rate=48000)

    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav=vocals_raw_rel,
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
        asr_16k_mono_wav=asr_wav_rel,
    )
    cfg = PipelineJobConfig(
        job_id="job_s03_retry",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    raw_segments = [
        TranscriptSegment(
            id=i,
            start=i * 4.5,
            end=i * 4.5 + 2.0,
            text=f"Line {i}.",
            avg_logprob=-0.2,
            compression_ratio=1.1,
        )
        for i in range(10)
    ]

    diarize_calls: list[dict[str, object]] = []

    class _CollapseThenSplitDiarizer(BaseDiarizationProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def diarize(
            self,
            audio_path: Path,
            *,
            min_speakers: int | None = None,
            max_speakers: int | None = None,
            clustering_threshold: float | None = None,
        ) -> list[SpeakerTurn]:
            with wave.open(str(audio_path), "rb") as wf:
                sr = wf.getframerate()
                nch = wf.getnchannels()
            diarize_calls.append(
                {
                    "name": audio_path.name,
                    "sr": sr,
                    "nch": nch,
                    "min_speakers": min_speakers,
                    "max_speakers": max_speakers,
                    "threshold": clustering_threshold,
                }
            )
            if len(diarize_calls) == 1:
                return [SpeakerTurn(start=0.0, end=50.0, speaker="SPEAKER_00")]
            return [
                SpeakerTurn(start=0.0, end=22.0, speaker="SPEAKER_00"),
                SpeakerTurn(start=22.0, end=50.0, speaker="SPEAKER_01"),
            ]

    profile = ModelsProfileConfig()
    call_log: list[str] = []
    reg = ProviderRegistry(profile)
    reg.register_instance("asr_primary", _FakeASR(profile.asr_primary, raw_segments, call_log))
    reg.register_instance("asr_arbiter", _FakeArbiter(profile.asr_arbiter, [], call_log))
    reg.register_instance("diarization", _CollapseThenSplitDiarizer(profile.diarization))

    logger = BlindLogger(job_id="job_s03_retry", blind_mode=True)
    with StateStore(job_dir / "state.db") as state:
        res = run_s03_asr_diarize(cfg, job_dir, stems, reg, state, logger)

    assert len(diarize_calls) == 2
    assert diarize_calls[0]["name"] == "00_diarize_raw_16k_mono.wav"
    assert diarize_calls[0]["sr"] == 16000
    assert diarize_calls[0]["nch"] == 1
    assert diarize_calls[1]["min_speakers"] == 2
    assert diarize_calls[1]["threshold"] == 0.45
    assert res.unique_speakers == 2
    assert logger.health.speaker_collapse_warning is False


def test_s03_mixed_speaker_gender_split_and_zero_spoiler(tmp_path: Path) -> None:
    from cine_pipeline.providers import BaseGenderClassifierProvider

    job_dir = tmp_path / "work" / "job_s03_gender"
    asr_wav_rel = "s02_audio_stems/04_asr_16k_mono.wav"
    _write_sine_wav(job_dir / asr_wav_rel, duration_sec=12.0, sample_rate=16000)

    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
        asr_16k_mono_wav=asr_wav_rel,
    )
    cfg = PipelineJobConfig(
        job_id="job_s03_gender",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    raw_segments = [
        TranscriptSegment(id=0, start=0.2, end=2.0, text="Male line.", avg_logprob=-0.2),
        TranscriptSegment(id=1, start=3.0, end=5.0, text="Female line.", avg_logprob=-0.2),
        TranscriptSegment(id=2, start=6.0, end=8.0, text="Uncertain line.", avg_logprob=-0.2),
    ]
    turns = [SpeakerTurn(start=0.0, end=10.0, speaker="SPEAKER_00")]

    class _FakeGender(BaseGenderClassifierProvider):
        def __init__(self, c: StageProviderConfig) -> None:
            super().__init__(c)
            self._preds = [("male", 0.92), ("female", 0.90), ("unknown", 0.45)]

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def classify_gender(self, audio_path: Path) -> tuple[str, float]:
            del audio_path
            return self._preds.pop(0) if self._preds else ("unknown", 0.0)

    profile = ModelsProfileConfig()
    call_log: list[str] = []
    reg = ProviderRegistry(profile)
    reg.register_instance("asr_primary", _FakeASR(profile.asr_primary, raw_segments, call_log))
    reg.register_instance("asr_arbiter", _FakeArbiter(profile.asr_arbiter, [], call_log))
    reg.register_instance("diarization", _FakeDiarizer(profile.diarization, turns, call_log))
    reg.register_instance("gender_classifier", _FakeGender(profile.gender_classifier))

    logger = BlindLogger(job_id="job_s03_gender", blind_mode=True)
    with StateStore(job_dir / "state.db") as state:
        res = run_s03_asr_diarize(cfg, job_dir, stems, reg, state, logger)

    # All segments must be assigned to _M or _F (no orphaned SPEAKER_00)
    speakers = [seg.speaker for seg in res.segments]
    assert speakers[0] == "SPEAKER_00_M"
    assert speakers[1] == "SPEAKER_00_F"
    assert speakers[2] in ("SPEAKER_00_M", "SPEAKER_00_F")
    assert "SPEAKER_00" not in speakers
    assert res.unique_speakers == 2
    assert res.speaker_genders == {"SPEAKER_00_M": "male", "SPEAKER_00_F": "female"}
    assert logger.health.gender_distribution == {"male": 1, "female": 1}


def test_s03_hotwords_from_voice_bank_and_expanded_arbiter(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from cine_pipeline.schemas import VoiceBankEntry, VoiceEntryType, WordTimestamp
    from cine_pipeline.voice_bank import VoiceBankStore

    bank_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(bank_dir)
    for i in range(18):
        wav = store.resolve_asset_path(f"cast/actor_{i}/ru_ref.wav")
        _write_sine_wav(wav, duration_sec=0.5, sample_rate=16000)
        store.upsert_entry(
            VoiceBankEntry(
                id=f"actor_{i}",
                display_name=f"CANARY_CAST_NAME_{i}",
                entry_type=VoiceEntryType.CAST,
                ru_ref_wav=f"cast/actor_{i}/ru_ref.wav",
                ru_ref_text="тест",
            )
        )

    job_dir = tmp_path / "work" / "job_s03_hw"
    asr_wav_rel = "s02_audio_stems/04_asr_16k_mono.wav"
    _write_sine_wav(job_dir / asr_wav_rel, duration_sec=10.0, sample_rate=16000)

    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
        asr_16k_mono_wav=asr_wav_rel,
    )
    cfg = PipelineJobConfig(
        job_id="job_s03_hw",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        voice_bank_dir=str(bank_dir),
        blind_mode=True,
    )

    captured_hotwords: list[str | None] = []

    class _HotwordASR(BaseASRProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def transcribe(
            self,
            audio_path: Path,
            *,
            language: str = "en",
            hotwords: str | None = None,
        ) -> list[TranscriptSegment]:
            del audio_path, language
            captured_hotwords.append(hotwords)
            return [
                # avg_logprob -0.70 (< -0.65) -> triggers arbiter!
                TranscriptSegment(id=0, start=0.0, end=2.0, text="Borderline", avg_logprob=-0.70),
                # mean word prob (0.40 + 0.45) / 2 = 0.425 (< 0.50) -> triggers arbiter!
                TranscriptSegment(
                    id=1,
                    start=2.1,
                    end=3.5,
                    text="Low mean",
                    avg_logprob=-0.20,
                    words=[
                        WordTimestamp(start=2.1, end=2.7, word="Low", probability=0.40),
                        WordTimestamp(start=2.8, end=3.5, word="mean", probability=0.45),
                    ],
                ),
                # >=2 words < 0.25 (even though mean >= 0.50) -> triggers arbiter!
                TranscriptSegment(
                    id=2,
                    start=3.6,
                    end=5.0,
                    text="Two bad words",
                    avg_logprob=-0.20,
                    words=[
                        WordTimestamp(start=3.6, end=3.9, word="Two", probability=0.15),
                        WordTimestamp(start=4.0, end=4.4, word="bad", probability=0.20),
                        WordTimestamp(start=4.5, end=5.0, word="words", probability=0.95),
                    ],
                ),
                # Single low-prob article (0.20) with good neighbors & logprob -0.50 -> stays OK
                TranscriptSegment(
                    id=3,
                    start=5.1,
                    end=6.0,
                    text="A normal line",
                    avg_logprob=-0.50,
                    words=[
                        WordTimestamp(start=5.1, end=5.2, word="A", probability=0.20),
                        WordTimestamp(start=5.3, end=5.6, word="normal", probability=0.90),
                        WordTimestamp(start=5.7, end=6.0, word="line", probability=0.92),
                    ],
                ),
            ]

    call_log: list[str] = []
    profile = ModelsProfileConfig()
    arbiter = _FakeArbiter(profile.asr_arbiter, ["Arbiter 0", "Arbiter 1", "Arbiter 2"], call_log)
    reg = ProviderRegistry(profile)
    reg.register_instance("asr_primary", _HotwordASR(profile.asr_primary))
    reg.register_instance("asr_arbiter", arbiter)
    reg.register_instance(
        "diarization",
        _FakeDiarizer(
            profile.diarization,
            [SpeakerTurn(start=0.0, end=6.0, speaker="SPEAKER_00")],
            call_log,
        ),
    )

    log_path = job_dir / "pipeline.log"
    logger = BlindLogger(job_id="job_s03_hw", blind_mode=True, log_path=log_path)
    with StateStore(job_dir / "state.db") as state:
        res = run_s03_asr_diarize(cfg, job_dir, stems, reg, state, logger)

    assert len(captured_hotwords) == 1 and captured_hotwords[0] is not None
    hw_items = [item.strip() for item in captured_hotwords[0].split(",")]
    assert len(hw_items) == 15
    assert len(arbiter.calls) == 3
    assert res.segments[0].arbiter_text_en == "Arbiter 0"
    assert res.segments[1].arbiter_text_en == "Arbiter 1"
    assert res.segments[2].arbiter_text_en == "Arbiter 2"
    assert res.segments[3].arbiter_text_en is None
    assert res.segments[3].status == SegmentStatus.OK

    captured = capsys.readouterr()
    log_text = log_path.read_text(encoding="utf-8")
    assert "CANARY_CAST_NAME_0" not in captured.out
    assert "CANARY_CAST_NAME_0" not in log_text


def test_s03_gender_uses_clean_asr_wav_and_guards_short_wav_bounds(tmp_path: Path) -> None:
    from cine_pipeline.providers import BaseGenderClassifierProvider
    from cine_pipeline.stages.s03_asr_diarize import apply_gender_classification_and_split

    job_dir = tmp_path / "work" / "job_s03_gender_bounds"
    asr_wav_rel = "s02_audio_stems/04_asr_16k_mono.wav"
    vocals_raw_rel = "s02_audio_stems/02_vocals_raw.wav"
    # Clean ASR WAV is shorter (3.0s) than raw vocals WAV (8.0s)
    _write_sine_wav(job_dir / asr_wav_rel, duration_sec=3.0, sample_rate=16000)
    _write_sine_wav(job_dir / vocals_raw_rel, duration_sec=8.0, sample_rate=16000)

    seen_durations: list[float] = []

    class _RecordingGender(BaseGenderClassifierProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def classify_gender(self, audio_path: Path) -> tuple[str, float]:
            import wave

            with wave.open(str(audio_path), "rb") as wf:
                seen_durations.append(wf.getnframes() / float(wf.getframerate()))
            return ("female", 0.91)

    segments = [
        # Inside 3.0s clean WAV -> uses clean WAV
        TranscriptSegment(id=0, start=0.5, end=2.0, text="Inside clean", speaker="SPEAKER_00"),
        # Beyond 3.0s clean WAV -> safely falls back to 8.0s raw WAV
        TranscriptSegment(id=1, start=4.0, end=6.0, text="Beyond clean", speaker="SPEAKER_00"),
        # Beyond both WAVs -> safely skipped without error
        TranscriptSegment(id=2, start=10.0, end=12.0, text="Out of bounds", speaker="SPEAKER_00"),
    ]
    provider = _RecordingGender(
        StageProviderConfig(
            provider_id="onnx_gender",
            model_name="prithivMLmods/Common-Voice-Gender-Detection-ONNX",
        )
    )
    annotated, genders, dist = apply_gender_classification_and_split(
        segments,
        job_dir / asr_wav_rel,
        provider,
        tmp_path / "gender_tmp",
        fallback_audio_path=job_dir / vocals_raw_rel,
    )

    assert len(seen_durations) == 2
    assert seen_durations[0] == pytest.approx(1.5, abs=0.05)
    assert seen_durations[1] == pytest.approx(2.0, abs=0.05)
    assert annotated[0].detected_gender == "female"
    assert annotated[1].detected_gender == "female"
    assert annotated[2].detected_gender is None
    assert genders == {"SPEAKER_00": "female"}
    assert dist == {"female": 1}


def test_s03_short_segment_does_not_false_split_and_pooled_fallback_resolves_unknown(
    tmp_path: Path,
) -> None:
    from cine_pipeline.providers import BaseGenderClassifierProvider
    from cine_pipeline.stages.s03_asr_diarize import apply_gender_classification_and_split

    asr_wav = tmp_path / "04_asr_16k_mono.wav"
    _write_sine_wav(asr_wav, duration_sec=10.0, sample_rate=16000)

    class _ShortAndPooledGender(BaseGenderClassifierProvider):
        def __init__(self, c: StageProviderConfig) -> None:
            super().__init__(c)
            self.calls: list[str] = []

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def classify_gender(self, audio_path: Path) -> tuple[str, float]:
            self.calls.append(audio_path.name)
            if audio_path.name.startswith("gender_pooled_"):
                return ("female", 0.91)
            # seg 0 (0.5s): noisy male 0.99; seg 1 (2.0s): female 0.92; seg 2 & 3: unknown
            if audio_path.name.startswith("gender_00000"):
                return ("male", 0.99)
            if audio_path.name.startswith("gender_00001"):
                return ("female", 0.92)
            return ("unknown", 0.0)

    segments = [
        # SPEAKER_00: 0.5s noisy male (<0.80s) + 2.0s confident female -> must NOT split!
        TranscriptSegment(id=0, start=0.0, end=0.5, text="Uh.", speaker="SPEAKER_00"),
        TranscriptSegment(id=1, start=1.0, end=3.0, text="I am sure.", speaker="SPEAKER_00"),
        # SPEAKER_01: two short segments returning unknown -> pooled fallback resolves female
        TranscriptSegment(id=2, start=4.0, end=4.6, text="Wait.", speaker="SPEAKER_01"),
        TranscriptSegment(id=3, start=5.0, end=5.7, text="Look!", speaker="SPEAKER_01"),
    ]

    provider = _ShortAndPooledGender(
        StageProviderConfig(
            provider_id="onnx_gender",
            model_name="prithivMLmods/Common-Voice-Gender-Detection-ONNX",
        )
    )
    annotated, genders, dist = apply_gender_classification_and_split(
        segments,
        asr_wav,
        provider,
        tmp_path / "gender_tmp",
    )

    assert [s.speaker for s in annotated] == [
        "SPEAKER_00",
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_01",
    ]
    assert genders == {"SPEAKER_00": "female", "SPEAKER_01": "female"}
    assert dist == {"female": 2}
    assert any(name.startswith("gender_pooled_SPEAKER_01") for name in provider.calls)


def test_s03_hybrid_gender_fusion_collapse_override_and_outlier_guard(tmp_path: Path) -> None:
    import wave

    import numpy as np

    from cine_pipeline.providers import BaseGenderClassifierProvider
    from cine_pipeline.stages.s03_asr_diarize import (
        apply_gender_classification_and_split,
        fuse_gender_signals,
    )

    # 1. Unit checks on fuse_gender_signals
    # Noisy single-frame F0 outlier must NOT override confident ONNX without collapse/visual
    lbl_keep, conf_keep = fuse_gender_signals(
        "male", 0.96, "female", 0.78, 190.0, onnx_is_collapsed_male=False
    )
    assert lbl_keep == "male"
    assert conf_keep <= 0.78

    # Collapsed ONNX male + strong voiced female F0 (>=180 Hz) -> overrides to female
    lbl_ov, conf_ov = fuse_gender_signals(
        "male", 0.999, "female", 0.80, 208.0, onnx_is_collapsed_male=True
    )
    assert lbl_ov == "female"
    assert conf_ov >= 0.80

    # Two independent modalities (F0 + visual) agreeing -> overrides ONNX
    lbl_mm, _ = fuse_gender_signals("male", 0.95, "female", 0.70, 195.0, "female", 0.72)
    assert lbl_mm == "female"

    # 2. End-to-end apply_gender_classification_and_split with collapsed ONNX male on mixed WAV
    sr = 16000
    wav_path = tmp_path / "mixed_dialog.wav"
    chunks = []
    for freq in (115.0, 120.0, 118.0, 210.0):
        t = np.arange(int(sr * 1.5), dtype=np.float64) / sr
        sig = (
            0.5 * np.sin(2.0 * np.pi * freq * t)
            + 0.3 * np.sin(2.0 * np.pi * (2.0 * freq) * t)
        )
        chunks.append(np.clip(sig * 12000.0, -32768, 32767).astype("<i2"))
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.concatenate(chunks).tobytes())

    class _CollapsedMaleOnnx(BaseGenderClassifierProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def classify_gender(self, audio_path: Path) -> tuple[str, float]:
            del audio_path
            return ("male", 0.999)

    segments = [
        TranscriptSegment(id=0, start=0.0, end=1.4, text="M1", speaker="SPEAKER_00"),
        TranscriptSegment(id=1, start=1.5, end=2.9, text="M2", speaker="SPEAKER_00"),
        TranscriptSegment(id=2, start=3.0, end=4.4, text="M3", speaker="SPEAKER_01"),
        TranscriptSegment(id=3, start=4.5, end=5.9, text="F1", speaker="SPEAKER_02"),
    ]
    prov = _CollapsedMaleOnnx(
        StageProviderConfig(provider_id="onnx_gender", model_name="onnx")
    )
    annotated, genders, dist = apply_gender_classification_and_split(
        segments, wav_path, prov, tmp_path / "g_tmp"
    )
    assert annotated[3].detected_gender == "female"
    assert genders["SPEAKER_02"] == "female"
    assert dist.get("female", 0) == 1


def test_s03_recovers_uncovered_tail_utterance_and_verifies_via_arbiter(tmp_path: Path) -> None:
    import wave

    import numpy as np

    from cine_pipeline.stages.s03_asr_diarize import find_active_tail_span

    job_dir = tmp_path / "work" / "job_tail"
    asr_wav_rel = "s02_audio_stems/04_asr_16k_mono.wav"
    asr_wav = job_dir / asr_wav_rel
    asr_wav.parent.mkdir(parents=True, exist_ok=True)

    # 10s WAV: [0..6s] speech, [6..8.2s] silence, [8.2..9.6s] tail speech, [9.6..10.0s] silence
    sr = 16000
    samples = np.zeros(10 * sr, dtype=np.float32)
    t1 = np.arange(int(5.5 * sr), dtype=np.float32) / sr
    samples[: int(5.5 * sr)] = 0.25 * np.sin(2.0 * np.pi * 220.0 * t1)
    t2 = np.arange(int(1.4 * sr), dtype=np.float32) / sr
    samples[int(8.2 * sr) : int(9.6 * sr)] = 0.25 * np.sin(2.0 * np.pi * 240.0 * t2)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(asr_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    span = find_active_tail_span(asr_wav, after_sec=5.5)
    assert span is not None
    assert 8.0 <= span[0] <= 8.2
    assert 9.6 <= span[1] <= 9.95

    class _TailMissWhisper(BaseASRProvider):
        def __init__(self, cfg: StageProviderConfig) -> None:
            super().__init__(cfg)
            self.calls: list[dict[str, object]] = []

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def transcribe(
            self,
            audio_path: Path,
            *,
            language: str = "en",
            vad_filter: bool = True,
            hallucination_silence_threshold: float | None = 2.0,
        ) -> list[TranscriptSegment]:
            self.calls.append(
                {
                    "path": audio_path.name,
                    "language": language,
                    "vad_filter": vad_filter,
                    "hst": hallucination_silence_threshold,
                }
            )
            if vad_filter:
                return [
                    TranscriptSegment(
                        id=0, start=0.2, end=5.5, text="Main line.", avg_logprob=-0.2
                    )
                ]
            return [
                TranscriptSegment(
                    id=0, start=0.1, end=1.3, text="Tail line.", avg_logprob=-0.65
                )
            ]

    class _TailArbiter(BaseASRArbiterProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def recognize(self, audio_path: Path) -> str:
            del audio_path
            return "Tail line confirmed"

    class _TailDiarizer(BaseDiarizationProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def diarize(self, audio_path: Path) -> list[SpeakerTurn]:
            del audio_path
            return [
                SpeakerTurn(start=0.0, end=6.0, speaker="SPEAKER_00"),
                SpeakerTurn(start=8.0, end=9.8, speaker="SPEAKER_01"),
            ]

    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
        asr_16k_mono_wav=asr_wav_rel,
    )
    cfg = PipelineJobConfig(
        job_id="job_tail",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    profile = ModelsProfileConfig()
    asr_p = _TailMissWhisper(profile.asr_primary)
    reg = ProviderRegistry(profile)
    reg.register_instance("asr_primary", asr_p)
    reg.register_instance("asr_arbiter", _TailArbiter(profile.asr_arbiter))
    reg.register_instance("diarization", _TailDiarizer(profile.diarization))

    with StateStore(job_dir / "state.db") as state:
        res = run_s03_asr_diarize(
            cfg, job_dir, stems, reg, state, BlindLogger(job_id="job_tail", blind_mode=True)
        )

    assert len(asr_p.calls) == 2
    assert asr_p.calls[1]["vad_filter"] is False
    assert asr_p.calls[1]["hst"] is None
    assert len(res.segments) == 2
    assert res.segments[1].start >= 8.0
    assert res.segments[1].speaker == "SPEAKER_01"
    assert res.segments[1].status == SegmentStatus.SUSPECT
    assert res.segments[1].arbiter_text_en == "Tail line confirmed"


def test_s03_arbiter_tail_fallback_and_phantom_drop(tmp_path: Path) -> None:
    import wave

    import numpy as np

    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
        asr_16k_mono_wav="s02_audio_stems/04_asr_16k_mono.wav",
    )

    def _make_tail_wav(wav_path: Path) -> None:
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        sr = 16000
        samples = np.zeros(10 * sr, dtype=np.float32)
        t1 = np.arange(int(5.5 * sr), dtype=np.float32) / sr
        samples[: int(5.5 * sr)] = 0.25 * np.sin(2.0 * np.pi * 220.0 * t1)
        t2 = np.arange(int(1.4 * sr), dtype=np.float32) / sr
        samples[int(8.2 * sr) : int(9.6 * sr)] = 0.25 * np.sin(2.0 * np.pi * 240.0 * t2)
        pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    class _EmptyTailWhisper(BaseASRProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def transcribe(
            self,
            audio_path: Path,
            *,
            language: str = "en",
            vad_filter: bool = True,
            hallucination_silence_threshold: float | None = 2.0,
        ) -> list[TranscriptSegment]:
            del audio_path, language, hallucination_silence_threshold
            if vad_filter:
                return [TranscriptSegment(id=0, start=0.2, end=5.5, text="Main line.")]
            return []

    class _FixedArbiter(BaseASRArbiterProvider):
        def __init__(self, cfg: StageProviderConfig, reply: str) -> None:
            super().__init__(cfg)
            self._reply = reply

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def recognize(self, audio_path: Path) -> str:
            del audio_path
            return self._reply

    class _FixedDiarizer(BaseDiarizationProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def diarize(self, audio_path: Path) -> list[SpeakerTurn]:
            del audio_path
            return [SpeakerTurn(start=0.0, end=10.0, speaker="SPEAKER_00")]

    profile = ModelsProfileConfig()

    # Case 1: Whisper returns empty on tail, Parakeet recovers real tail phrase -> SUSPECT
    job_1 = tmp_path / "work" / "job_tail_arb_ok"
    _make_tail_wav(job_1 / stems.asr_16k_mono_wav)
    reg_1 = ProviderRegistry(profile)
    reg_1.register_instance("asr_primary", _EmptyTailWhisper(profile.asr_primary))
    reg_1.register_instance("asr_arbiter", _FixedArbiter(profile.asr_arbiter, "Last words"))
    reg_1.register_instance("diarization", _FixedDiarizer(profile.diarization))
    cfg_1 = PipelineJobConfig(
        job_id="job_tail_arb_ok",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
    )
    with StateStore(job_1 / "state.db") as st1:
        res1 = run_s03_asr_diarize(
            cfg_1, job_1, stems, reg_1, st1, BlindLogger(job_id="job_tail_arb_ok")
        )
    assert len(res1.segments) == 2
    assert res1.segments[1].status == SegmentStatus.SUSPECT
    assert res1.segments[1].arbiter_text_en == "Last words"

    # Case 2: Parakeet returns phantom outro -> ignored, no hallucinated tail added
    job_2 = tmp_path / "work" / "job_tail_arb_drop"
    _make_tail_wav(job_2 / stems.asr_16k_mono_wav)
    reg_2 = ProviderRegistry(profile)
    reg_2.register_instance("asr_primary", _EmptyTailWhisper(profile.asr_primary))
    reg_2.register_instance(
        "asr_arbiter", _FixedArbiter(profile.asr_arbiter, "Thanks for watching")
    )
    reg_2.register_instance("diarization", _FixedDiarizer(profile.diarization))
    cfg_2 = PipelineJobConfig(
        job_id="job_tail_arb_drop",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
    )
    with StateStore(job_2 / "state.db") as st2:
        res2 = run_s03_asr_diarize(
            cfg_2, job_2, stems, reg_2, st2, BlindLogger(job_id="job_tail_arb_drop")
        )
    assert len(res2.segments) == 1


def test_s03_preserves_eof_tail_segment_when_arbiter_returns_empty(tmp_path: Path) -> None:
    import numpy as np

    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
        asr_16k_mono_wav="s02_audio_stems/04_asr_16k_mono.wav",
    )
    job_dir = tmp_path / "work" / "job_eof_preserve"
    asr_wav = job_dir / stems.asr_16k_mono_wav
    asr_wav.parent.mkdir(parents=True, exist_ok=True)
    sr = 16000
    samples = np.zeros(10 * sr, dtype=np.float32)
    t_all = np.arange(10 * sr, dtype=np.float32) / sr
    samples[: int(5.0 * sr)] = 0.25 * np.sin(2.0 * np.pi * 220.0 * t_all[: int(5.0 * sr)])
    samples[int(8.3 * sr) : int(9.8 * sr)] = 0.20 * np.sin(
        2.0 * np.pi * 240.0 * t_all[int(8.3 * sr) : int(9.8 * sr)]
    )
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(asr_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    from cine_pipeline.schemas import WordTimestamp

    class _EofWhisper(BaseASRProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def transcribe(self, audio_path: Path, *, language: str = "en") -> list[TranscriptSegment]:
            del audio_path, language
            return [
                TranscriptSegment(id=0, start=0.2, end=5.0, text="Main line.", avg_logprob=-0.2),
                TranscriptSegment(
                    id=1,
                    start=8.3,
                    end=9.8,
                    text="Final real line.",
                    avg_logprob=-0.88,
                    no_speech_prob=0.0,
                    compression_ratio=0.8,
                    words=[WordTimestamp(start=9.2, end=9.8, word="line.", probability=0.95)],
                ),
            ]

    seen_arb_durs: list[float] = []

    class _EmptyArbiter(BaseASRArbiterProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def recognize(self, audio_path: Path) -> str:
            with wave.open(str(audio_path), "rb") as wf:
                seen_arb_durs.append(wf.getnframes() / float(wf.getframerate()))
            return ""

    class _Diarizer(BaseDiarizationProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def diarize(self, audio_path: Path) -> list[SpeakerTurn]:
            del audio_path
            return [SpeakerTurn(start=0.0, end=10.0, speaker="SPEAKER_00")]

    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("asr_primary", _EofWhisper(profile.asr_primary))
    reg.register_instance("asr_arbiter", _EmptyArbiter(profile.asr_arbiter))
    reg.register_instance("diarization", _Diarizer(profile.diarization))
    cfg = PipelineJobConfig(
        job_id="job_eof_preserve",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
    )
    with StateStore(job_dir / "state.db") as st:
        res = run_s03_asr_diarize(
            cfg, job_dir, stems, reg, st, BlindLogger(job_id="job_eof_preserve")
        )

    assert len(res.segments) == 2
    assert res.segments[1].status == SegmentStatus.SUSPECT
    assert res.segments[1].text == "Final real line."
    # EOF slice passed to arbiter had 0.50s trailing silence pad + 0.15s pre-pad
    assert seen_arb_durs and seen_arb_durs[0] >= 2.0


def test_s03_female_visual_protection_against_collapsed_onnx_and_short_offscreen(
    tmp_path: Path,
) -> None:
    import wave

    import numpy as np

    from cine_pipeline.providers import BaseGenderClassifierProvider
    from cine_pipeline.stages.s03_asr_diarize import (
        apply_gender_classification_and_split,
        fuse_gender_signals,
    )

    # Confirmed female visual (>=0.85) with unknown F0 is protected from male ONNX
    lbl_vis, conf_vis = fuse_gender_signals("male", 0.78, "unknown", 0.0, 151.0, "female", 0.95)
    assert lbl_vis == "female"
    assert conf_vis >= 0.80

    # Deep male F0 (110 Hz) + male ONNX still overrides female visual (e.g. long-haired male)
    lbl_male, _ = fuse_gender_signals("male", 0.95, "male", 0.76, 110.0, "female", 0.95)
    assert lbl_male == "male"

    sr = 16000
    wav_path = tmp_path / "female_short_offscreen.wav"
    t = np.arange(int(6.0 * sr), dtype=np.float64) / sr
    sig = 0.4 * np.sin(2.0 * np.pi * 155.0 * t)  # neutral/ambiguous F0 zone
    pcm = np.clip(sig * 12000.0, -32768, 32767).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    class _NoisyMaleOnnx(BaseGenderClassifierProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def classify_gender(self, audio_path: Path) -> tuple[str, float]:
            del audio_path
            return ("male", 0.78)

    segments = [
        TranscriptSegment(id=0, start=0.0, end=1.4, text="Line 1", speaker="CHAR_01"),
        TranscriptSegment(id=1, start=1.5, end=2.0, text="Short", speaker="CHAR_01"),
    ]
    prov = _NoisyMaleOnnx(StageProviderConfig(provider_id="onnx_gender", model_name="onnx"))
    _ann, genders, dist = apply_gender_classification_and_split(
        segments,
        wav_path,
        prov,
        tmp_path / "g_tmp",
        visual_gender_by_seg_id={0: ("female", 0.95), 1: ("female", 0.95)},
    )
    assert genders["CHAR_01"] == "female"
    assert dist == {"female": 1}


def test_s03_recovers_head_utterance_and_drops_unconfirmed_music_intro(tmp_path: Path) -> None:
    import wave

    import numpy as np

    from cine_pipeline.stages.s03_asr_diarize import (
        find_active_head_span,
        find_active_tail_span,
    )

    sr = 16000
    # 1. Forward tail scan catches speech at 10.0..11.5s inside a 32s clip after last_seg=6.0s
    long_wav = tmp_path / "long_outro.wav"
    long_samples = np.zeros(32 * sr, dtype=np.float32)
    t_mid = np.arange(int(1.5 * sr), dtype=np.float32) / sr
    long_samples[int(10.0 * sr) : int(11.5 * sr)] = 0.25 * np.sin(2.0 * np.pi * 220.0 * t_mid)
    with wave.open(str(long_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(long_samples * 32767.0, -32768, 32767).astype(np.int16).tobytes())
    mid_span = find_active_tail_span(long_wav, after_sec=6.0)
    assert mid_span is not None
    assert 9.8 <= mid_span[0] <= 10.1
    assert 11.4 <= mid_span[1] <= 11.8

    # 2. Head recovery captures [1.2..2.4s] before first_seg=4.0s and drops music-only intro
    job_dir = tmp_path / "work" / "job_head"
    asr_wav_rel = "s02_audio_stems/04_asr_16k_mono.wav"
    asr_wav = job_dir / asr_wav_rel
    asr_wav.parent.mkdir(parents=True, exist_ok=True)
    samples = np.zeros(8 * sr, dtype=np.float32)
    t_h = np.arange(int(1.2 * sr), dtype=np.float32) / sr
    samples[int(1.2 * sr) : int(2.4 * sr)] = 0.25 * np.sin(2.0 * np.pi * 210.0 * t_h)
    t_m = np.arange(int(3.0 * sr), dtype=np.float32) / sr
    samples[int(4.0 * sr) : int(7.0 * sr)] = 0.25 * np.sin(2.0 * np.pi * 190.0 * t_m)
    with wave.open(str(asr_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(samples * 32767.0, -32768, 32767).astype(np.int16).tobytes())

    h_span = find_active_head_span(asr_wav, before_sec=4.0)
    assert h_span is not None
    assert 1.0 <= h_span[0] <= 1.25
    assert 2.4 <= h_span[1] <= 2.7

    class _HeadMissWhisper(BaseASRProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def transcribe(
            self,
            audio_path: Path,
            *,
            language: str = "en",
            vad_filter: bool = True,
            hallucination_silence_threshold: float | None = 2.0,
        ) -> list[TranscriptSegment]:
            del audio_path, language, hallucination_silence_threshold
            if vad_filter:
                return [
                    TranscriptSegment(id=0, start=4.0, end=7.0, text="Main line.", avg_logprob=-0.2)
                ]
            # Head slice has 0.35s lead silence pad; return line at 0.35..1.55
            return [
                TranscriptSegment(
                    id=0, start=0.35, end=1.55, text="Opening line.", avg_logprob=-0.5
                )
            ]

    class _HeadArbiter(BaseASRArbiterProvider):
        def __init__(self, confirm: bool) -> None:
            super().__init__(StageProviderConfig(provider_id="onnx_asr", model_name="parakeet"))
            self._confirm = confirm

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def recognize(self, audio_path: Path) -> str:
            del audio_path
            return "Opening line confirmed" if self._confirm else ""

    class _HeadDiarizer(BaseDiarizationProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def diarize(self, audio_path: Path) -> list[SpeakerTurn]:
            del audio_path
            return [
                SpeakerTurn(start=1.0, end=2.6, speaker="SPEAKER_00"),
                SpeakerTurn(start=4.0, end=7.0, speaker="SPEAKER_01"),
            ]

    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
        asr_16k_mono_wav=asr_wav_rel,
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("asr_primary", _HeadMissWhisper(profile.asr_primary))
    reg.register_instance("asr_arbiter", _HeadArbiter(confirm=True))
    reg.register_instance("diarization", _HeadDiarizer(profile.diarization))
    cfg = PipelineJobConfig(
        job_id="job_head", input_video="movie.mkv", work_dir=str(tmp_path / "work")
    )
    with StateStore(job_dir / "state.db") as st:
        res_ok = run_s03_asr_diarize(
            cfg, job_dir, stems, reg, st, BlindLogger(job_id="job_head")
        )
    assert len(res_ok.segments) == 2
    assert res_ok.segments[0].start < 2.0
    assert res_ok.segments[0].arbiter_text_en == "Opening line confirmed"

    # Unconfirmed music intro (empty Parakeet) is dropped as DROPPED_HALLUCINATION
    job_dir_drop = tmp_path / "work" / "job_head_drop"
    asr_wav_drop = job_dir_drop / asr_wav_rel
    asr_wav_drop.parent.mkdir(parents=True, exist_ok=True)
    asr_wav_drop.write_bytes(asr_wav.read_bytes())
    reg_drop = ProviderRegistry(profile)
    reg_drop.register_instance("asr_primary", _HeadMissWhisper(profile.asr_primary))
    reg_drop.register_instance("asr_arbiter", _HeadArbiter(confirm=False))
    reg_drop.register_instance("diarization", _HeadDiarizer(profile.diarization))
    cfg_drop = PipelineJobConfig(
        job_id="job_head_drop", input_video="movie.mkv", work_dir=str(tmp_path / "work")
    )
    with StateStore(job_dir_drop / "state.db") as st_drop:
        res_drop = run_s03_asr_diarize(
            cfg_drop, job_dir_drop, stems, reg_drop, st_drop, BlindLogger(job_id="job_head_drop")
        )
    assert res_drop.segments[0].status == SegmentStatus.DROPPED_HALLUCINATION
    assert res_drop.dropped_hallucinations == 1


def test_s03_hotwords_skips_cyrillic_and_collapse_retry_recovers(tmp_path: Path) -> None:
    from cine_pipeline.schemas import VoiceBankEntry, VoiceEntryType
    from cine_pipeline.stages.s03_asr_diarize import load_voice_bank_hotwords
    from cine_pipeline.voice_bank import VoiceBankStore

    bank_dir = tmp_path / "vb"
    store = VoiceBankStore(bank_dir)
    _write_sine_wav(
        store.resolve_asset_path("cast/thor/ru_ref.wav"), duration_sec=0.5, sample_rate=16000
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="thor",
            display_name="Тор",
            aliases=["Thor"],
            entry_type=VoiceEntryType.CAST,
            ru_ref_wav="cast/thor/ru_ref.wav",
            ru_ref_text="Гром.",
        )
    )
    hw = load_voice_bank_hotwords(bank_dir, language="en")
    assert hw == ["Thor"]

    job_dir = tmp_path / "work" / "job_collapse"
    asr_wav_rel = "s02_audio_stems/04_asr_16k_mono.wav"
    raw_voc_rel = "s02_audio_stems/02_vocals_raw.wav"
    _write_sine_wav(job_dir / asr_wav_rel, duration_sec=40.0, sample_rate=16000)
    _write_sine_wav(job_dir / raw_voc_rel, duration_sec=40.0, sample_rate=16000)
    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav=raw_voc_rel,
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
        asr_16k_mono_wav=asr_wav_rel,
    )

    calls: list[tuple[str, str | None]] = []

    class _CollapseThenRecoverASR(BaseASRProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def transcribe(
            self,
            audio_path: Path,
            *,
            language: str = "en",
            hotwords: str | None = None,
            vad_filter: bool = True,
            condition_on_previous_text: bool = False,
            hallucination_silence_threshold: float | None = 2.0,
        ) -> list[TranscriptSegment]:
            del language, vad_filter, condition_on_previous_text, hallucination_silence_threshold
            calls.append((audio_path.name, hotwords))
            if hotwords is not None:
                return [
                    TranscriptSegment(
                        id=0, start=1.0, end=5.0, text="Тор Тор привет", avg_logprob=-4.1
                    )
                ]
            if audio_path.name == "04_asr_16k_mono.wav":
                return [
                    TranscriptSegment(
                        id=0, start=1.0, end=5.0, text="Line one.", avg_logprob=-0.25
                    ),
                    TranscriptSegment(
                        id=1, start=10.0, end=25.0, text="Line two.", avg_logprob=-0.20
                    ),
                ]
            return []

    class _SimpleArbiter(BaseASRArbiterProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def recognize(self, audio_path: Path) -> str:
            del audio_path
            return "Recovered line"

    class _SimpleDiarizer(BaseDiarizationProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def diarize(self, audio_path: Path, **_kw: object) -> list[SpeakerTurn]:
            del audio_path
            return [SpeakerTurn(start=0.0, end=40.0, speaker="SPEAKER_00")]

    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("asr_primary", _CollapseThenRecoverASR(profile.asr_primary))
    reg.register_instance("asr_arbiter", _SimpleArbiter(profile.asr_arbiter))
    reg.register_instance("diarization", _SimpleDiarizer(profile.diarization))
    cfg = PipelineJobConfig(
        job_id="job_collapse",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        voice_bank_dir=str(bank_dir),
    )
    with StateStore(job_dir / "state.db") as st:
        res = run_s03_asr_diarize(cfg, job_dir, stems, reg, st, BlindLogger(job_id="job_collapse"))

    assert calls[0] == ("04_asr_16k_mono.wav", "Thor")
    assert calls[1] == ("04_asr_16k_mono.wav", None)
    assert any(seg.text == "Line one." for seg in res.segments)
    assert res.mean_avg_logprob is not None and res.mean_avg_logprob > -1.0


def test_s03_split_long_asr_segments_and_anti_merge_guards() -> None:
    from cine_pipeline.schemas import WordTimestamp
    from cine_pipeline.stages.s03_asr_diarize import (
        merge_adjacent_same_speaker_segments,
        split_long_asr_segments,
    )

    words = [
        WordTimestamp(start=46.0, end=46.5, word="First"),
        WordTimestamp(start=46.6, end=47.2, word="sentence."),
        # 5.0s pause > 1.2s
        WordTimestamp(start=52.2, end=52.7, word="Second"),
        WordTimestamp(start=52.8, end=53.4, word="sentence."),
        WordTimestamp(start=54.0, end=54.5, word="Third"),
        WordTimestamp(start=54.6, end=55.2, word="sentence."),
        WordTimestamp(start=56.0, end=56.5, word="Fourth"),
        WordTimestamp(start=56.6, end=57.2, word="sentence."),
    ]
    long_seg = TranscriptSegment(
        id=0,
        start=46.0,
        end=57.2,
        speaker="SPEAKER_00",
        text="First sentence. Second sentence. Third sentence. Fourth sentence.",
        words=words,
        status=SegmentStatus.OK,
    )
    split_segs = split_long_asr_segments([long_seg])
    assert len(split_segs) >= 3
    assert split_segs[0].start == pytest.approx(46.0, abs=0.01)
    assert split_segs[0].end == pytest.approx(47.2, abs=0.01)
    assert split_segs[1].start == pytest.approx(52.2, abs=0.01)
    for seg in split_segs:
        assert (seg.end - seg.start) <= 9.0

    # Merging must refuse gaps > 1.2s and must refuse > 2 sentences
    gap_pair = [
        TranscriptSegment(
            id=0, start=0.0, end=1.0, speaker="S0", text="One", status=SegmentStatus.OK
        ),
        TranscriptSegment(
            id=1, start=2.3, end=3.3, speaker="S0", text="Two.", status=SegmentStatus.OK
        ),
    ]
    assert len(merge_adjacent_same_speaker_segments(gap_pair)) == 2

    many_sent = [
        TranscriptSegment(
            id=0, start=0.0, end=2.0, speaker="S0", text="One. Two.", status=SegmentStatus.OK
        ),
        TranscriptSegment(
            id=1, start=2.1, end=3.5, speaker="S0", text="Three.", status=SegmentStatus.OK
        ),
    ]
    assert len(merge_adjacent_same_speaker_segments(many_sent)) == 2


def test_s03_unicode_repeat_filter_and_tail_cluster_word_timestamps(tmp_path: Path) -> None:
    import numpy as np

    from cine_pipeline.stages.s03_asr_diarize import (
        _has_consecutive_ngram_repeat,
        evaluate_segment_quality,
        find_active_tail_span,
    )

    assert _has_consecutive_ngram_repeat("Тор, Тор, Тор", min_repeats=3, max_ngram=6) is True
    assert _has_consecutive_ngram_repeat("Thor Thor Thor", min_repeats=3, max_ngram=6) is True
    cyr_seg = TranscriptSegment(id=0, start=9.8, end=13.9, text="Тор, Тор, Тор")
    assert evaluate_segment_quality(cyr_seg) == SegmentStatus.SUSPECT

    # Tail WAV (114s): residue at 105.2-105.5s, silence 105.5-111.5s, speech at 111.8-112.9s
    tail_wav = tmp_path / "tail_cluster.wav"
    sr = 16000
    n_samples = int(114.0 * sr)
    samples = np.zeros(n_samples, dtype=np.int16)
    t_res = np.arange(int(0.25 * sr), dtype=np.float32) / float(sr)
    samples[int(105.2 * sr) : int(105.2 * sr) + t_res.size] = (
        0.15 * np.sin(2.0 * np.pi * 200.0 * t_res) * 32767.0
    ).astype(np.int16)
    t_sp = np.arange(int(1.1 * sr), dtype=np.float32) / float(sr)
    samples[int(111.8 * sr) : int(111.8 * sr) + t_sp.size] = (
        0.45 * np.sin(2.0 * np.pi * 220.0 * t_sp) * 32767.0
    ).astype(np.int16)
    with wave.open(str(tail_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())

    span = find_active_tail_span(tail_wav, after_sec=105.21)
    assert span is not None
    # Must isolate the 111.8s speech cluster instead of pulling start back to 105.21s!
    assert span[0] >= 111.5
    assert span[1] >= 112.8


def test_split_long_asr_segments_prevents_one_word_fragments_and_keeps_isolated_lines() -> None:
    from cine_pipeline.schemas import WordTimestamp
    from cine_pipeline.stages.s03_asr_diarize import split_long_asr_segments

    # Case 1: Long unfinished sentence followed by a 1-word continuation after a >1.2s pause
    # and a 1-word fragment on a 0.0s boundary -> must NOT leave 1-word dangling fragments.
    words_long = [
        WordTimestamp(start=0.0, end=0.5, word="You"),
        WordTimestamp(start=0.6, end=1.1, word="never"),
        WordTimestamp(start=1.2, end=1.8, word="really"),
        WordTimestamp(start=1.9, end=2.5, word="know"),
        WordTimestamp(start=4.0, end=4.4, word="now"),  # 1.5s pause, 1-word tail
    ]
    segs_in = [
        TranscriptSegment(
            id=0,
            start=0.0,
            end=4.4,
            speaker="SPEAKER_00",
            text="You never really know now",
            words=words_long,
            status=SegmentStatus.OK,
        ),
        TranscriptSegment(
            id=1,
            start=4.4,
            end=5.0,
            speaker="SPEAKER_00",
            text="miracle",
            words=[WordTimestamp(start=4.4, end=5.0, word="miracle")],
            status=SegmentStatus.OK,
        ),
        # Genuinely isolated 1-word line after > 0.45s pause -> must stay separate
        TranscriptSegment(
            id=2,
            start=7.5,
            end=8.2,
            speaker="SPEAKER_00",
            text="Wait.",
            words=[WordTimestamp(start=7.5, end=8.2, word="Wait.")],
            status=SegmentStatus.OK,
        ),
    ]
    out = split_long_asr_segments(segs_in)
    assert len(out) == 2
    assert out[0].text == "You never really know now miracle"
    assert out[0].start == pytest.approx(0.0, abs=0.01)
    assert out[0].end == pytest.approx(5.0, abs=0.01)
    assert out[1].text == "Wait."


def test_s03_short_phrase_gender_guard_and_speaker_consolidation(tmp_path: Path) -> None:
    import numpy as np

    from cine_pipeline.providers.asr import BaseGenderClassifierProvider
    from cine_pipeline.stages.s03_asr_diarize import (
        apply_gender_classification_and_split,
        consolidate_short_same_gender_speakers,
    )

    wav = tmp_path / "audio.wav"
    _write_sine_wav(wav, duration_sec=10.0)

    class _AllMaleOnnx(BaseGenderClassifierProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def classify_gender(self, audio_path: Path) -> tuple[str, float]:
            del audio_path
            return ("male", 0.99)

    # 4 segments in same DiariZen cluster; seg 3 is 0.9s with noisy visual female=0.95 (no f0)
    # -> short-phrase guard must NOT split CHAR_01 into CHAR_01_F!
    segs = [
        TranscriptSegment(id=0, start=0.2, end=2.0, speaker="CHAR_01", text="One."),
        TranscriptSegment(id=1, start=2.2, end=4.0, speaker="CHAR_01", text="Two."),
        TranscriptSegment(id=2, start=4.2, end=6.0, speaker="CHAR_01", text="Three."),
        TranscriptSegment(id=3, start=6.2, end=7.1, speaker="CHAR_01", text="Short."),
    ]
    annotated, genders, _dist = apply_gender_classification_and_split(
        segs,
        wav,
        _AllMaleOnnx(StageProviderConfig(provider_id="onnx_gender", model_name="g")),
        tmp_path,
        enable_f0_fusion=False,
        visual_gender_by_seg_id={3: ("female", 0.95)},
        diarizen_cluster_by_seg_id={
            0: "SPEAKER_02",
            1: "SPEAKER_02",
            2: "SPEAKER_02",
            3: "SPEAKER_02",
        },
    )
    assert all(s.speaker == "CHAR_01" for s in annotated)
    assert genders == {"CHAR_01": "male"}

    # Now test consolidate_short_same_gender_speakers:
    # CHAR_01 (male, long) + CHAR_02_M (male, short, same voiceprint) -> merged;
    # CHAR_03 (female, short, same voiceprint) -> NOT merged (opposite gender!).
    v_m = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    segs_c = [
        TranscriptSegment(id=0, start=0.0, end=7.0, speaker="CHAR_01", text="Main male."),
        TranscriptSegment(id=1, start=7.5, end=9.0, speaker="CHAR_02_M", text="Short male."),
        TranscriptSegment(id=2, start=9.2, end=10.5, speaker="CHAR_03", text="Short female."),
    ]
    merged_segs, merged_g, merged_d, _ve, _fe = consolidate_short_same_gender_speakers(
        segs_c,
        {"CHAR_01": "male", "CHAR_02_M": "male", "CHAR_03": "female"},
        precomputed_voiceprints={"CHAR_01": v_m, "CHAR_02_M": v_m, "CHAR_03": v_m},
    )
    assert [s.speaker for s in merged_segs] == ["CHAR_01", "CHAR_01", "CHAR_03"]
    assert merged_g == {"CHAR_01": "male", "CHAR_03": "female"}
    assert merged_d == {"male": 1, "female": 1}


def test_s03_quiet_intro_multi_cluster_head_recovery_and_sparse_arbiter(tmp_path: Path) -> None:
    import wave

    import numpy as np

    from cine_pipeline.schemas import WordTimestamp
    from cine_pipeline.stages.s03_asr_diarize import (
        find_active_head_spans,
        needs_arbiter_verification,
    )

    wav = tmp_path / "quiet_intro.wav"
    sr = 16000
    samples = np.zeros(16 * sr, dtype=np.float32)
    # Quiet speech at [2.0, 3.4] (RMS ~ 0.004) + louder breath/noise at [7.0, 8.2] (RMS ~ 0.03)
    t_q = np.arange(int(1.4 * sr), dtype=np.float32) / sr
    samples[int(2.0 * sr) : int(3.4 * sr)] = 0.0055 * np.sin(2.0 * np.pi * 210.0 * t_q)
    t_l = np.arange(int(1.2 * sr), dtype=np.float32) / sr
    samples[int(7.0 * sr) : int(8.2 * sr)] = 0.045 * np.sin(2.0 * np.pi * 190.0 * t_l)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    spans = find_active_head_spans(wav, before_sec=12.0)
    assert len(spans) == 2
    assert spans[0][0] <= 2.0 and spans[0][1] >= 3.4
    assert spans[1][0] <= 7.0 and spans[1][1] >= 8.2

    sparse_seg = TranscriptSegment(
        id=0,
        start=86.2,
        end=87.6,
        text="soon.",
        avg_logprob=-0.35,
        words=[WordTimestamp(start=86.3, end=86.8, word="soon.", probability=0.98)],
    )
    assert needs_arbiter_verification(sparse_seg) is True


def test_u10_enforce_phrase_continuity_prevents_split_without_terminal_punct(
    tmp_path: Path,
) -> None:
    from cine_pipeline.providers.embeddings import BaseVoiceprintProvider
    from cine_pipeline.stages.s03_asr_diarize import enforce_phrase_continuity_speakers

    class _CompatVP(BaseVoiceprintProvider):
        def __init__(self, cos_mode: str = "same") -> None:
            super().__init__(StageProviderConfig(provider_id="wespeaker", model_name="wespeaker"))
            self.cos_mode = cos_mode

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
            name = audio_path.name
            if self.cos_mode == "conflict" and "00001" in name:
                return np.array([0.0, 1.0, 0.0], dtype=np.float32)
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    wav = tmp_path / "audio.wav"
    _write_sine_wav(wav, duration_sec=4.0)

    segs = [
        TranscriptSegment(
            id=0,
            start=0.0,
            end=1.5,
            speaker="SPEAKER_01_F",
            text="Wait for",
            detected_gender="female",
            status=SegmentStatus.OK,
        ),
        TranscriptSegment(
            id=1,
            start=1.5,
            end=3.0,
            speaker="CHAR_05_M",
            text="me now.",
            detected_gender="male",
            status=SegmentStatus.OK,
        ),
        TranscriptSegment(
            id=2,
            start=3.05,
            end=4.0,
            speaker="CHAR_05_M",
            text="Go!",
            detected_gender="male",
            status=SegmentStatus.OK,
        ),
    ]
    genders = {"SPEAKER_01_F": "female", "CHAR_05_M": "male"}

    # Same WeSpeaker voice -> continuous phrase (0.0s gap, no terminal punct) merges to CHAR_05_M
    fixed, fixed_g, fixed_dist = enforce_phrase_continuity_speakers(
        segs,
        genders,
        audio_path=wav,
        voiceprint_provider=_CompatVP("same"),
        tmp_dir=tmp_path,
    )
    assert [s.speaker for s in fixed] == ["CHAR_05_M", "CHAR_05_M", "CHAR_05_M"]
    assert fixed[0].detected_gender == "male"
    assert fixed_dist == {"male": 1}

    # Conflicting WeSpeaker voices -> keep separate speakers
    kept, kept_g, kept_dist = enforce_phrase_continuity_speakers(
        segs,
        genders,
        audio_path=wav,
        voiceprint_provider=_CompatVP("conflict"),
        tmp_dir=tmp_path,
    )
    assert [s.speaker for s in kept] == ["SPEAKER_01_F", "CHAR_05_M", "CHAR_05_M"]
    assert kept_dist == {"female": 1, "male": 1}


def test_u10_gender_split_blocks_single_suspect_female_and_wespeaker_conflict(
    tmp_path: Path,
) -> None:
    from cine_pipeline.providers.asr import BaseGenderClassifierProvider
    from cine_pipeline.providers.embeddings import BaseVoiceprintProvider
    from cine_pipeline.stages.s03_asr_diarize import apply_gender_classification_and_split

    class _StubGender(BaseGenderClassifierProvider):
        def __init__(self) -> None:
            super().__init__(StageProviderConfig(provider_id="gender_onnx", model_name="test"))

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def classify_gender(self, audio_path: Path) -> tuple[str, float]:
            if "00001" in audio_path.name:
                return ("female", 0.92)
            return ("male", 0.96)

    class _SameMaleVP(BaseVoiceprintProvider):
        def __init__(self) -> None:
            super().__init__(StageProviderConfig(provider_id="wespeaker", model_name="wespeaker"))

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
            del audio_path
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    wav = tmp_path / "spk.wav"
    _write_sine_wav(wav, duration_sec=6.0)

    segs = [
        TranscriptSegment(
            id=0,
            start=0.0,
            end=1.5,
            speaker="SPEAKER_00",
            text="First line.",
            status=SegmentStatus.OK,
        ),
        TranscriptSegment(
            id=1,
            start=1.8,
            end=3.0,
            speaker="SPEAKER_00",
            text="Noisy line",
            status=SegmentStatus.SUSPECT,
        ),
        TranscriptSegment(
            id=2,
            start=3.5,
            end=5.5,
            speaker="SPEAKER_00",
            text="Third line.",
            status=SegmentStatus.OK,
        ),
    ]
    out_segs, out_g, out_dist = apply_gender_classification_and_split(
        segs,
        wav,
        _StubGender(),
        tmp_path,
        enable_f0_fusion=False,
        voiceprint_provider=_SameMaleVP(),
    )
    assert all(s.speaker == "SPEAKER_00" for s in out_segs)
    assert out_g == {"SPEAKER_00": "male"}
    assert out_dist == {"male": 1}


def test_u10_find_active_mid_gaps_and_dual_stem_arbiter(tmp_path: Path) -> None:
    from cine_pipeline.stages.s03_asr_diarize import find_active_mid_gaps

    asr_wav = tmp_path / "04_asr_16k_mono.wav"
    raw_wav = tmp_path / "00_diarize_raw_16k_mono.wav"
    # Build 10s WAVs: asr_wav is silent in [3.0, 6.0], raw_wav has speech tone in [3.5, 5.0]
    sr = 16000
    n_samples = 10 * sr
    asr_pcm = np.zeros(n_samples, dtype=np.float32)
    raw_pcm = np.zeros(n_samples, dtype=np.float32)
    t_mid = np.arange(int(1.5 * sr), dtype=np.float32) / float(sr)
    tone = 0.08 * np.sin(2.0 * np.pi * 220.0 * t_mid)
    raw_pcm[int(3.5 * sr) : int(5.0 * sr)] = tone

    for path, samples in ((asr_wav, asr_pcm), (raw_wav, raw_pcm)):
        pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())

    segs = [
        TranscriptSegment(
            id=0, start=0.5, end=2.0, speaker="S0", text="Start.", status=SegmentStatus.OK
        ),
        TranscriptSegment(
            id=1, start=7.0, end=8.5, speaker="S0", text="End.", status=SegmentStatus.OK
        ),
    ]
    gaps = find_active_mid_gaps(segs, asr_wav, fallback_wav_path=raw_wav)
    assert len(gaps) == 1
    g_start, g_end, g_src = gaps[0]
    assert 3.2 <= g_start <= 3.7
    assert 4.8 <= g_end <= 5.3
    assert g_src == raw_wav


def test_u11_consolidate_short_same_gender_blocks_distinct_faces(tmp_path: Path) -> None:
    from cine_pipeline.providers.embeddings import BaseVoiceprintProvider
    from cine_pipeline.schemas import StageProviderConfig
    from cine_pipeline.stages.s03_asr_diarize import consolidate_short_same_gender_speakers

    del tmp_path

    class _NoopVP(BaseVoiceprintProvider):
        def __init__(self) -> None:
            super().__init__(StageProviderConfig(provider_id="wespeaker", model_name="wespeaker"))

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
            del audio_path
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    segs = [
        TranscriptSegment(id=0, start=0.0, end=1.5, speaker="CHAR_01", text="Short one."),
        TranscriptSegment(id=1, start=2.0, end=3.5, speaker="CHAR_02", text="Short two."),
    ]
    pre_voices = {
        "CHAR_01": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "CHAR_02": np.array([0.42, 0.907, 0.0], dtype=np.float32),
    }
    pre_faces = {
        "CHAR_01": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "CHAR_02": np.array([0.05, 0.998, 0.0], dtype=np.float32),
    }
    out_segs, out_g, out_dist, _, _ = consolidate_short_same_gender_speakers(
        segs,
        {"CHAR_01": "male", "CHAR_02": "male"},
        precomputed_voiceprints=pre_voices,
        precomputed_face_embeddings=pre_faces,
        diarizen_cluster_by_seg_id={0: "SPEAKER_00", 1: "SPEAKER_00"},
        voiceprint_provider=_NoopVP(),
    )
    assert [s.speaker for s in out_segs] == ["CHAR_01", "CHAR_02"]
    assert out_g == {"CHAR_01": "male", "CHAR_02": "male"}
    assert out_dist == {"male": 2}


def test_u11_find_active_mid_gaps_skips_dense_dialogue_under_22s(tmp_path: Path) -> None:
    from cine_pipeline.stages.s03_asr_diarize import find_active_mid_gaps

    asr_wav = tmp_path / "asr.wav"
    sr = 16000
    n_samples = 8 * sr
    pcm = np.zeros(n_samples, dtype=np.float32)
    t_mid = np.arange(int(0.8 * sr), dtype=np.float32) / float(sr)
    pcm[int(2.2 * sr) : int(3.0 * sr)] = 0.08 * np.sin(2.0 * np.pi * 220.0 * t_mid)
    pcm16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(asr_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    segs = [
        TranscriptSegment(id=0, start=0.5, end=1.8, speaker="S0", text="Dense one."),
        TranscriptSegment(id=1, start=3.6, end=5.0, speaker="S0", text="Dense two."),
    ]
    # Gap between 1.8 and 3.6 is 1.8s (< 2.2s MID_GAP_MIN_SEC) -> must be skipped
    assert find_active_mid_gaps(segs, asr_wav) == []


def test_u12_single_shot_visual_gender_does_not_override_strong_acoustic_gender(
    tmp_path: Path,
) -> None:
    import wave

    from cine_pipeline.providers.asr import BaseGenderClassifierProvider
    from cine_pipeline.schemas import StageProviderConfig
    from cine_pipeline.stages.s03_asr_diarize import apply_gender_classification_and_split

    wav = tmp_path / "asr.wav"
    sr = 16000
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.zeros(8 * sr, dtype=np.int16)).tobytes())

    class _MaleOnnx(BaseGenderClassifierProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def classify_gender(self, audio_path: Path) -> tuple[str, float]:
            del audio_path
            return ("male", 0.95)

    segs = [
        TranscriptSegment(id=0, start=0.2, end=2.0, speaker="CHAR_02", text="Cutaway line."),
        TranscriptSegment(id=1, start=2.2, end=4.0, speaker="CHAR_02", text="Offscreen line."),
    ]
    annotated, genders, dist = apply_gender_classification_and_split(
        segs,
        wav,
        _MaleOnnx(StageProviderConfig(provider_id="onnx_gender", model_name="g")),
        tmp_path,
        enable_f0_fusion=False,
        visual_gender_by_seg_id={0: ("female", 0.95), 1: ("female", 0.95)},
        on_screen_count_by_speaker={"CHAR_02": 1},
    )
    assert [s.detected_gender for s in annotated] == ["male", "male"]
    assert genders == {"CHAR_02": "male"}
    assert dist == {"male": 1}

    # With >= 2 on-screen confirmations, visual female gender still applies as before.
    annotated_multi, genders_multi, _ = apply_gender_classification_and_split(
        segs,
        wav,
        _MaleOnnx(StageProviderConfig(provider_id="onnx_gender", model_name="g")),
        tmp_path,
        enable_f0_fusion=False,
        visual_gender_by_seg_id={0: ("female", 0.95), 1: ("female", 0.95)},
        on_screen_count_by_speaker={"CHAR_02": 2},
    )
    assert [s.detected_gender for s in annotated_multi] == ["female", "female"]
    assert genders_multi == {"CHAR_02": "female"}


def test_u12_consolidate_same_cluster_single_on_screen_and_residual_guard(
    tmp_path: Path,
) -> None:
    from cine_pipeline.stages.s03_asr_diarize import consolidate_short_same_gender_speakers

    del tmp_path
    # 1) Same DiariZen cluster + shorter speaker has on_screen_count <= 1 -> merges despite
    #    face_sim < 0.20
    segs_same_cl = [
        TranscriptSegment(id=0, start=0.0, end=6.0, speaker="CHAR_01", text="Main line."),
        TranscriptSegment(id=1, start=7.0, end=8.5, speaker="CHAR_03", text="Cutaway line."),
    ]
    v_main = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v_cut = np.array([0.36, 0.93295, 0.0], dtype=np.float32)
    f_main = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    f_cut = np.array([0.05, 0.99875, 0.0], dtype=np.float32)
    out_segs, out_g, out_dist, _, _ = consolidate_short_same_gender_speakers(
        segs_same_cl,
        {"CHAR_01": "male", "CHAR_03": "male"},
        precomputed_voiceprints={"CHAR_01": v_main, "CHAR_03": v_cut},
        precomputed_face_embeddings={"CHAR_01": f_main, "CHAR_03": f_cut},
        diarizen_cluster_by_seg_id={0: "SPEAKER_02", 1: "SPEAKER_02"},
        on_screen_count_by_speaker={"CHAR_01": 1, "CHAR_03": 1},
    )
    assert [s.speaker for s in out_segs] == ["CHAR_01", "CHAR_01"]
    assert out_g == {"CHAR_01": "male"}
    assert out_dist == {"male": 1}

    # 2) Two residual SPEAKER_xx without faces: blocked at voice_sim=0.45 (<0.52), merged at 0.55
    segs_res = [
        TranscriptSegment(id=0, start=0.0, end=6.0, speaker="SPEAKER_00", text="Group one."),
        TranscriptSegment(id=1, start=7.0, end=9.0, speaker="SPEAKER_01", text="Group two."),
    ]
    v_045 = np.array([0.45, 0.89303, 0.0], dtype=np.float32)
    out_keep, _, _, _, _ = consolidate_short_same_gender_speakers(
        segs_res,
        {"SPEAKER_00": "male", "SPEAKER_01": "male"},
        precomputed_voiceprints={"SPEAKER_00": v_main, "SPEAKER_01": v_045},
    )
    assert [s.speaker for s in out_keep] == ["SPEAKER_00", "SPEAKER_01"]

    v_055 = np.array([0.55, 0.83516, 0.0], dtype=np.float32)
    out_merge, _, _, _, _ = consolidate_short_same_gender_speakers(
        segs_res,
        {"SPEAKER_00": "male", "SPEAKER_01": "male"},
        precomputed_voiceprints={"SPEAKER_00": v_main, "SPEAKER_01": v_055},
    )
    assert [s.speaker for s in out_merge] == ["SPEAKER_00", "SPEAKER_00"]


def test_u15_source_language_passed_to_whisper_and_arbiter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wave

    import numpy as np

    from cine_pipeline.blind_log import BlindLogger
    from cine_pipeline.providers import (
        BaseASRArbiterProvider,
        BaseASRProvider,
        BaseDiarizationProvider,
        ProviderRegistry,
    )
    from cine_pipeline.schemas import (
        AudioStemsResult,
        ModelsProfileConfig,
        PipelineJobConfig,
        SpeakerTurn,
        StageProviderConfig,
        SubtitleSource,
        TranscriptSegment,
        WordTimestamp,
    )
    from cine_pipeline.stages.s03_asr_diarize import run_s03_asr_diarize
    from cine_pipeline.state import StateStore

    seen_whisper_langs: list[str | None] = []
    seen_arbiter_langs: list[str | None] = []

    class _LangWhisper(BaseASRProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def transcribe(
            self,
            audio_path: Path,
            language: str | None = "en",
            hotwords: str | None = None,
            vad_filter: bool = True,
            hallucination_silence_threshold: float | None = 1.5,
        ) -> list[TranscriptSegment]:
            del audio_path, hotwords, vad_filter, hallucination_silence_threshold
            seen_whisper_langs.append(language)
            return [
                TranscriptSegment(
                    id=0,
                    start=0.5,
                    end=2.5,
                    text="Konnichiwa sekai",
                    avg_logprob=-0.85,
                    no_speech_prob=0.1,
                    words=[WordTimestamp(word="Konnichiwa", start=0.5, end=1.4, probability=0.4)],
                )
            ]

    class _LangArbiter(BaseASRArbiterProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def recognize(self, audio_path: Path, *, language: str | None = None) -> str:
            del audio_path
            seen_arbiter_langs.append(language)
            return "recognized"

    class _OneTurnDiarizer(BaseDiarizationProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def diarize(
            self,
            audio_path: Path,
            min_speakers: int | None = None,
            max_speakers: int | None = None,
        ) -> list[SpeakerTurn]:
            del audio_path, min_speakers, max_speakers
            return [SpeakerTurn(start=0.0, end=3.0, speaker="SPEAKER_00")]

    monkeypatch.setattr(
        "cine_pipeline.stages.s03_asr_diarize._prepare_diarization_wav",
        lambda _jd, _sd, _st, asr_w: asr_w,
    )

    job_dir = tmp_path / "work" / "job_lang_s03"
    (job_dir / "s02_audio_stems").mkdir(parents=True, exist_ok=True)
    vocals = job_dir / "s02_audio_stems" / "04_vocals_dereverb.wav"
    with wave.open(str(vocals), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes((np.ones(16000 * 4, dtype=np.int16) * 1000).tobytes())

    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_crowd_removed.wav",
        vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/04_vocals_dereverb.wav",
        asr_16k_mono_wav="s02_audio_stems/04_vocals_dereverb.wav",
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance(
        "asr_primary",
        _LangWhisper(StageProviderConfig(provider_id="faster_whisper", model_name="turbo")),
    )
    reg.register_instance(
        "asr_arbiter",
        _LangArbiter(StageProviderConfig(provider_id="onnx_asr", model_name="parakeet")),
    )
    reg.register_instance(
        "diarization",
        _OneTurnDiarizer(StageProviderConfig(provider_id="pyannote", model_name="p")),
    )

    cfg = PipelineJobConfig(
        job_id="job_lang_s03",
        input_video="in.mp4",
        work_dir=str(tmp_path / "work"),
        source_language="ja",
        subtitle_source=SubtitleSource.ASR_ONLY,
    )
    with StateStore(job_dir / "state.db") as state:
        run_s03_asr_diarize(cfg, job_dir, stems, reg, state, BlindLogger(job_id="job_lang_s03"))

    assert seen_whisper_langs[0] == "ja"
    # Parakeet does not support "ja", so arbiter should be skipped for ja
    assert seen_arbiter_langs == []


def test_u15_high_confidence_speech_preserved_from_hallucination_drop() -> None:
    from cine_pipeline.schemas import TranscriptSegment, WordTimestamp
    from cine_pipeline.stages.s03_asr_diarize import is_high_confidence_speech_segment

    high_conf_short = TranscriptSegment(
        id=0,
        start=1.0,
        end=1.45,
        text="Go!",
        avg_logprob=-0.25,
        no_speech_prob=0.05,
        words=[WordTimestamp(word="Go!", start=1.0, end=1.4, probability=0.92)],
    )
    assert is_high_confidence_speech_segment(high_conf_short) is True

    low_conf_noise = TranscriptSegment(
        id=1,
        start=2.0,
        end=2.4,
        text="uh",
        avg_logprob=-1.20,
        no_speech_prob=0.80,
        words=[WordTimestamp(word="uh", start=2.0, end=2.3, probability=0.20)],
    )
    assert is_high_confidence_speech_segment(low_conf_noise) is False


def test_v10_parakeet_arbiter_guard_preserves_confident_whisper_words(tmp_path: Path) -> None:
    import wave

    from cine_pipeline.blind_log import BlindLogger
    from cine_pipeline.providers import (
        BaseASRArbiterProvider,
        BaseASRProvider,
        BaseDiarizationProvider,
        ProviderRegistry,
    )
    from cine_pipeline.schemas import (
        AudioStemsResult,
        ModelsProfileConfig,
        PipelineJobConfig,
        SegmentStatus,
        SpeakerTurn,
        StageProviderConfig,
        TranscriptSegment,
        WordTimestamp,
    )
    from cine_pipeline.stages.s03_asr_diarize import run_s03_asr_diarize
    from cine_pipeline.state import StateStore

    job_dir = tmp_path / "job_arb_guard"
    stems_dir = job_dir / "s02_audio_stems"
    stems_dir.mkdir(parents=True, exist_ok=True)
    audio_wav = stems_dir / "04_asr_16k_mono.wav"
    with wave.open(str(audio_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x10\x00" * (16000 * 10))

    class _MockWhisper(BaseASRProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def transcribe(
            self, audio_path: Path, *, language: str | None = "en", hotwords: str | None = None
        ) -> list[TranscriptSegment]:
            del audio_path, language, hotwords
            return [
                TranscriptSegment(
                    id=0,
                    start=0.5,
                    end=2.0,
                    text="That was a tough decision.",
                    avg_logprob=-0.85,  # triggers SUSPECT due to noisy tail
                    words=[
                        WordTimestamp(word="That", start=0.5, end=0.7, probability=0.40),
                        WordTimestamp(word="was", start=0.7, end=0.9, probability=0.50),
                        WordTimestamp(word="a", start=0.9, end=1.0, probability=0.60),
                        WordTimestamp(word="tough", start=1.0, end=1.2, probability=0.70),
                        WordTimestamp(word="decision.", start=1.2, end=1.8, probability=0.95),
                    ],
                ),
                TranscriptSegment(
                    id=1,
                    start=2.5,
                    end=4.0,
                    text="We need more time.",
                    avg_logprob=-0.82,
                    words=[
                        WordTimestamp(word="We", start=2.5, end=2.8, probability=0.60),
                        WordTimestamp(word="need", start=2.8, end=3.1, probability=0.94),
                        WordTimestamp(word="more", start=3.1, end=3.5, probability=0.70),
                        WordTimestamp(word="time.", start=3.5, end=4.0, probability=0.80),
                    ],
                ),
                TranscriptSegment(
                    id=2,
                    start=5.0,
                    end=7.0,
                    text="muffled garbled words",
                    avg_logprob=-0.95,
                    words=[
                        WordTimestamp(word="muffled", start=5.1, end=5.6, probability=0.30),
                        WordTimestamp(word="garbled", start=5.7, end=6.2, probability=0.28),
                    ],
                ),
            ]

    class _MockParakeet(BaseASRArbiterProvider):
        def __init__(self) -> None:
            super().__init__(StageProviderConfig(provider_id="onnx_asr", model_name="parakeet"))
            self.idx = 0

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def recognize(self, audio_path: Path, *, language: str | None = None) -> str:
            del audio_path, language
            outputs = ["Other session.", "Um just as uh", "Meet me at dawn."]
            val = outputs[min(self.idx, len(outputs) - 1)]
            self.idx += 1
            return val

    class _MockDiar(BaseDiarizationProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def diarize(
            self,
            audio_path: Path,
            *,
            min_speakers: int | None = None,
            max_speakers: int | None = None,
            clustering_threshold: float | None = None,
        ) -> list[SpeakerTurn]:
            del audio_path, min_speakers, max_speakers, clustering_threshold
            return [SpeakerTurn(start=0.0, end=8.0, speaker="SPEAKER_00")]

    reg = ProviderRegistry(ModelsProfileConfig())
    reg.register_instance(
        "asr_primary",
        _MockWhisper(
            StageProviderConfig(provider_id="faster_whisper", model_name="large-v3-turbo")
        ),
    )
    reg.register_instance("asr_arbiter", _MockParakeet())
    reg.register_instance(
        "diarization",
        _MockDiar(StageProviderConfig(provider_id="diarizen", model_name="diarizen")),
    )

    cfg = PipelineJobConfig(
        job_id="job_arb_guard",
        input_video=str(tmp_path / "missing.mp4"),
        work_dir=str(tmp_path),
    )
    stems = AudioStemsResult(
        source_audio="s02_audio_stems/04_asr_16k_mono.wav",
        crowd_removed_wav="s02_audio_stems/04_asr_16k_mono.wav",
        vocals_raw_wav="s02_audio_stems/04_asr_16k_mono.wav",
        me_stem_wav="s02_audio_stems/04_asr_16k_mono.wav",
        vocals_clean_wav="s02_audio_stems/04_asr_16k_mono.wav",
        asr_16k_mono_wav="s02_audio_stems/04_asr_16k_mono.wav",
    )
    with StateStore(job_dir / "state.db") as state:
        res = run_s03_asr_diarize(
            cfg,
            job_dir,
            stems,
            reg,
            state,
            BlindLogger(job_id="job_arb_guard"),
        )
    by_id = {s.id: s for s in res.segments}
    # Confident Whisper words preserved; bad Parakeet candidates rejected without dropping segment
    assert by_id[0].text == "That was a tough decision."
    assert by_id[0].arbiter_text is None
    assert by_id[0].status != SegmentStatus.DROPPED_HALLUCINATION
    assert by_id[1].text == "We need more time."
    assert by_id[1].arbiter_text is None
    assert by_id[1].status != SegmentStatus.DROPPED_HALLUCINATION
    # Uncertain Whisper segment still receives Parakeet arbiter suggestion
    assert by_id[2].arbiter_text == "Meet me at dawn."


def test_split_segments_on_speaker_turns_and_micro_char_soft_merge() -> None:
    from cine_pipeline.schemas import SpeakerTurn, WordTimestamp
    from cine_pipeline.stages.s03_asr_diarize import (
        consolidate_short_same_gender_speakers,
        split_segments_on_speaker_turns,
    )

    # 1. Single ASR segment spanning two distinct speaker turns -> splits cleanly
    multi_turn_seg = TranscriptSegment(
        id=0,
        start=0.0,
        end=4.0,
        speaker="SPEAKER_00",
        text="Are you ready? Yes I am.",
        words=[
            WordTimestamp(start=0.0, end=0.5, word="Are"),
            WordTimestamp(start=0.5, end=0.9, word="you"),
            WordTimestamp(start=0.9, end=1.6, word="ready?"),
            WordTimestamp(start=2.0, end=2.5, word="Yes"),
            WordTimestamp(start=2.5, end=3.0, word="I"),
            WordTimestamp(start=3.0, end=3.8, word="am."),
        ],
    )
    turns = [
        SpeakerTurn(start=0.0, end=1.8, speaker="SPEAKER_00"),
        SpeakerTurn(start=1.9, end=4.0, speaker="SPEAKER_01"),
    ]
    split_segs = split_segments_on_speaker_turns([multi_turn_seg], turns)
    assert len(split_segs) == 2
    assert split_segs[0].speaker == "SPEAKER_00"
    assert split_segs[0].text == "Are you ready?"
    assert split_segs[1].speaker == "SPEAKER_01"
    assert split_segs[1].text == "Yes I am."

    # 2. Micro CHAR_02 (1 seg, 1.5s) merges into established CHAR_01 (2 segs) at voice_sim=0.42
    #    even across different DiariZen clusters & low face_sim, without contaminating face_emb
    v_est = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v_micro = np.array([0.42, 0.9075, 0.0], dtype=np.float32)
    f_est = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    f_micro = np.array([0.05, 0.9987, 0.0], dtype=np.float32)

    segs_m = [
        TranscriptSegment(id=0, start=0.0, end=2.0, speaker="CHAR_01", text="Line one."),
        TranscriptSegment(id=1, start=2.2, end=4.2, speaker="CHAR_01", text="Line two."),
        TranscriptSegment(id=2, start=5.0, end=6.5, speaker="CHAR_02", text="Micro shot."),
    ]
    merged_segs, merged_g, merged_d, _, merged_faces = consolidate_short_same_gender_speakers(
        segs_m,
        {"CHAR_01": "male", "CHAR_02": "male"},
        precomputed_voiceprints={"CHAR_01": v_est, "CHAR_02": v_micro},
        precomputed_face_embeddings={"CHAR_01": f_est, "CHAR_02": f_micro},
        diarizen_cluster_by_seg_id={0: "SPEAKER_00", 1: "SPEAKER_00", 2: "SPEAKER_01"},
    )
    assert [s.speaker for s in merged_segs] == ["CHAR_01", "CHAR_01", "CHAR_01"]
    assert merged_g == {"CHAR_01": "male"}
    assert merged_d == {"male": 1}
    assert float(np.dot(merged_faces["CHAR_01"], f_est)) > 0.99
