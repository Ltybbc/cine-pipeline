"""Unit tests for Stage 03 (ASR quality, Parakeet arbitration, diarization, Zero-Spoiler)."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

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
