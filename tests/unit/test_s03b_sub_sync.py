"""Unit tests for Stage 03b (subtitle alignment, 5-point verification, fallback, Zero-Spoiler)."""

from __future__ import annotations

import math
import struct
import subprocess
import sys
import types
import wave
from pathlib import Path
from typing import Any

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
    MediaProbeResult,
    ModelsProfileConfig,
    PipelineJobConfig,
    PipelineStage,
    SpeakerTurn,
    StageProviderConfig,
    SubtitleSource,
    TranscriptSegment,
)
from cine_pipeline.stages.s03b_sub_sync import (
    align_subtitles_to_audio,
    normalize_subtitle_text,
    run_s03b_sub_sync,
)
from cine_pipeline.state import StateStore


def _write_pulsed_wav(
    path: Path,
    *,
    duration_sec: float,
    speech_windows: list[tuple[float, float]],
    sample_rate: int = 16000,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total_frames = int(round(duration_sec * sample_rate))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        frames = bytearray()
        for idx in range(total_frames):
            t = idx / float(sample_rate)
            active = any(s <= t <= e for s, e in speech_windows)
            amp = 14000 if active else 0
            sample = int(amp * math.sin(2.0 * math.pi * 440.0 * t))
            frames.extend(struct.pack("<h", sample))
        handle.writeframes(bytes(frames))


def _write_srt(path: Path, entries: list[tuple[float, float, str]]) -> None:
    def fmt(sec: float) -> str:
        ms = max(0, int(round(sec * 1000)))
        h, rem = divmod(ms, 3_600_000)
        m, rem = divmod(rem, 60_000)
        s, rem_ms = divmod(rem, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{rem_ms:03d}"

    blocks: list[str] = []
    for idx, (start, end, text) in enumerate(entries, start=1):
        blocks.append(f"{idx}\n{fmt(start)} --> {fmt(end)}\n{text}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(blocks), encoding="utf-8")


class _StubArbiter(BaseASRArbiterProvider):
    def __init__(self, cfg: StageProviderConfig, responses: list[str]) -> None:
        super().__init__(cfg)
        self._responses = list(responses)
        self.call_count = 0

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "ok")

    def recognize(self, audio_path: Path) -> str:
        self.call_count += 1
        return self._responses.pop(0) if self._responses else ""


class _StubDiarizer(BaseDiarizationProvider):
    def __init__(self, cfg: StageProviderConfig, turns: list[SpeakerTurn]) -> None:
        super().__init__(cfg)
        self._turns = turns

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "ok")

    def diarize(self, audio_path: Path) -> list[SpeakerTurn]:
        return list(self._turns)


class _StubASR(BaseASRProvider):
    def __init__(self, cfg: StageProviderConfig, segments: list[TranscriptSegment]) -> None:
        super().__init__(cfg)
        self._segments = segments
        self.called = False

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "ok")

    def transcribe(self, audio_path: Path, *, language: str = "en") -> list[TranscriptSegment]:
        self.called = True
        return list(self._segments)


def test_normalize_subtitle_text_strips_sdh_and_tags() -> None:
    raw = r"{\i1}<i>[DOOR SLAMS]</i> Hello, world! (sighs)\NIt's me..."
    assert normalize_subtitle_text(raw) == "hello world it's me"


def test_deterministic_offset_recovers_plus_2_5_seconds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr("cine_pipeline.stages.s03b_sub_sync.shutil.which", lambda _name: None)

    speech_windows = [(4.5, 6.5), (14.5, 16.5), (24.5, 26.5)]
    wav_path = tmp_path / "asr.wav"
    _write_pulsed_wav(wav_path, duration_sec=30.0, speech_windows=speech_windows)

    # Subtitles are 2.5s too early -> alignment should recover +2.5s shift
    sub_path = tmp_path / "early.srt"
    _write_srt(
        sub_path,
        [
            (2.0, 4.0, "First line"),
            (12.0, 14.0, "Second line"),
            (22.0, 24.0, "Third line"),
        ],
    )
    out_path = tmp_path / "aligned.srt"
    aligned, offset_sec, used_ffs = align_subtitles_to_audio(sub_path, wav_path, out_path)

    assert used_ffs is False
    assert abs(offset_sec - 2.5) <= 0.1
    assert abs(aligned[0].start - 4.5) <= 0.1


def test_ffsubsync_uses_list_args_without_shell(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sub_path = tmp_path / "in.srt"
    _write_srt(sub_path, [(1.0, 2.0, "Hello")])
    out_path = tmp_path / "out.srt"
    wav_path = tmp_path / "asr.wav"
    _write_pulsed_wav(wav_path, duration_sec=5.0, speech_windows=[(3.5, 4.5)])

    captured: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(
        "cine_pipeline.stages.s03b_sub_sync.shutil.which", lambda _n: "/usr/bin/ffsubsync"
    )

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured.append((cmd, kwargs))
        _write_srt(Path(cmd[-1]), [(3.5, 4.5, "Hello")])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("cine_pipeline.stages.s03b_sub_sync.subprocess.run", fake_run)
    aligned, offset_sec, used_ffs = align_subtitles_to_audio(sub_path, wav_path, out_path)

    assert used_ffs is True
    assert offset_sec == 2.5
    assert aligned[0].start == 3.5
    assert len(captured) == 1
    assert captured[0][1].get("shell", False) is False


def test_pysubs2_ass_loading_and_shifting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ass_path = tmp_path / "test.ass"
    ass_path.write_text(
        "[Events]\nDialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,Hi",
        encoding="utf-8",
    )
    out_path = tmp_path / "shifted.srt"
    wav_path = tmp_path / "asr.wav"
    _write_pulsed_wav(wav_path, duration_sec=10.0, speech_windows=[(3.5, 5.5)])

    class FakeEvent:
        def __init__(self) -> None:
            self.start = 1000
            self.end = 3000
            self.text = "Hi"
            self.plaintext = "Hi"
            self.is_comment = False
            self.type = "Dialogue"

    class FakeSSAFile(list[FakeEvent]):
        def shift(self, *, s: float = 0.0) -> None:
            for ev in self:
                ev.start += int(round(s * 1000))
                ev.end += int(round(s * 1000))

        def save(self, _path: str, **_kwargs: Any) -> None:
            pass

    ssa = FakeSSAFile([FakeEvent()])
    fake_pysubs2 = types.ModuleType("pysubs2")
    fake_pysubs2.load = lambda *_a, **_kw: ssa  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pysubs2", fake_pysubs2)
    monkeypatch.setattr("cine_pipeline.stages.s03b_sub_sync.shutil.which", lambda _n: None)

    aligned, offset_sec, _ = align_subtitles_to_audio(ass_path, wav_path, out_path)
    assert abs(offset_sec - 2.5) <= 0.1
    assert len(aligned) == 1


def _setup_s03b_job(
    tmp_path: Path,
    *,
    job_id: str,
    subtitle_source: SubtitleSource,
    cues: list[tuple[float, float, str]] | None,
) -> tuple[Path, PipelineJobConfig, MediaProbeResult, AudioStemsResult]:
    job_dir = tmp_path / "work" / job_id
    asr_wav_rel = "s02_audio_stems/04_asr_16k_mono.wav"
    speech_windows = [(c[0], c[1]) for c in cues] if cues else [(1.0, 2.0)]
    _write_pulsed_wav(job_dir / asr_wav_rel, duration_sec=60.0, speech_windows=speech_windows)

    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
        asr_16k_mono_wav=asr_wav_rel,
    )
    stems_path = job_dir / "s02_audio_stems" / "stems.json"
    stems_path.write_text(stems.model_dump_json(indent=2), encoding="utf-8")

    ext_sub_path: str | None = None
    emb_sub_rel: str | None = None
    if cues is not None and subtitle_source == SubtitleSource.EXTERNAL_FILE:
        sub_file = tmp_path / "external.srt"
        _write_srt(sub_file, cues)
        ext_sub_path = str(sub_file)
    elif cues is not None and subtitle_source == SubtitleSource.INTERNAL_EMBEDDED:
        emb_sub_rel = "s01_extract/embedded_sub.srt"
        _write_srt(job_dir / emb_sub_rel, cues)

    probe = MediaProbeResult(
        duration_sec=60.0,
        extracted_audio_wav="s01_extract/source_audio.wav",
        extracted_subtitle_path=emb_sub_rel,
    )
    cfg = PipelineJobConfig(
        job_id=job_id,
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        subtitle_source=subtitle_source,
        external_subtitle_path=ext_sub_path,
        blind_mode=True,
    )
    return job_dir, cfg, probe, stems


def test_s03b_good_sync_with_sdh_tags_runs_diarization_and_zero_spoiler(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setattr("cine_pipeline.stages.s03b_sub_sync.shutil.which", lambda _n: None)
    cues = [
        (5.0, 7.0, r"{\i1}[ALARM] First secret line (whispering)"),
        (15.0, 17.0, "<i>Second secret line</i>"),
        (25.0, 27.0, "Third secret line"),
        (35.0, 37.0, "Fourth secret line"),
        (45.0, 47.0, "Fifth secret line"),
    ]
    job_dir, cfg, probe, _stems = _setup_s03b_job(
        tmp_path,
        job_id="job_good_sync",
        subtitle_source=SubtitleSource.INTERNAL_EMBEDDED,
        cues=cues,
    )

    profile = ModelsProfileConfig()
    arbiter = _StubArbiter(
        profile.asr_arbiter,
        [
            "first secret line",
            "second secret line",
            "third secret line",
            "fourth secret line",
            "fifth secret line",
        ],
    )
    diarizer = _StubDiarizer(
        profile.diarization,
        [SpeakerTurn(start=0.0, end=60.0, speaker="SPEAKER_07")],
    )
    asr_primary = _StubASR(profile.asr_primary, [])

    registry = ProviderRegistry(profile)
    registry.register_instance("asr_arbiter", arbiter)
    registry.register_instance("diarization", diarizer)
    registry.register_instance("asr_primary", asr_primary)

    log_path = job_dir / "pipeline.log"
    logger = BlindLogger(job_id="job_good_sync", blind_mode=True, log_path=log_path)

    with StateStore(job_dir / "state.db") as state:
        state.save_artifact(
            PipelineStage.AUDIO_STEMS.value, "stems_json", "s02_audio_stems/stems.json"
        )
        result = run_s03b_sub_sync(cfg, job_dir, probe, registry, state, logger)
        assert state.is_done(PipelineStage.SUB_SYNC.value) is True

    assert arbiter.call_count == 5
    assert asr_primary.called is False
    assert result.fallback_to_asr is False
    assert result.sync_confidence is not None and result.sync_confidence >= 0.65
    assert result.segments[0].speaker == "SPEAKER_07"
    assert (job_dir / "transcript_raw.json").exists()

    captured = capsys.readouterr()
    log_text = log_path.read_text(encoding="utf-8")
    assert "First secret line" not in captured.out
    assert "First secret line" not in log_text
    assert "sync_confidence" in log_text


def test_s03b_bad_sync_triggers_fallback_to_s03(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr("cine_pipeline.stages.s03b_sub_sync.shutil.which", lambda _n: None)
    cues = [
        (5.0, 7.0, "Completely wrong subtitle text"),
        (15.0, 17.0, "Unrelated dialogue alpha"),
        (25.0, 27.0, "Unrelated dialogue beta"),
        (35.0, 37.0, "Unrelated dialogue gamma"),
        (45.0, 47.0, "Unrelated dialogue delta"),
    ]
    job_dir, cfg, probe, _stems = _setup_s03b_job(
        tmp_path,
        job_id="job_bad_sync",
        subtitle_source=SubtitleSource.EXTERNAL_FILE,
        cues=cues,
    )

    profile = ModelsProfileConfig()
    arbiter = _StubArbiter(
        profile.asr_arbiter,
        ["actual spoken words", "different audio", "something else", "nothing matching", "nope"],
    )
    diarizer = _StubDiarizer(
        profile.diarization,
        [SpeakerTurn(start=0.0, end=10.0, speaker="SPEAKER_03")],
    )
    asr_primary = _StubASR(
        profile.asr_primary,
        [TranscriptSegment(id=0, start=1.0, end=3.0, text="Actual spoken words", avg_logprob=-0.2)],
    )

    registry = ProviderRegistry(profile)
    registry.register_instance("asr_arbiter", arbiter)
    registry.register_instance("diarization", diarizer)
    registry.register_instance("asr_primary", asr_primary)

    logger = BlindLogger(job_id="job_bad_sync", blind_mode=True)
    with StateStore(job_dir / "state.db") as state:
        state.save_artifact(
            PipelineStage.AUDIO_STEMS.value, "stems_json", "s02_audio_stems/stems.json"
        )
        result = run_s03b_sub_sync(cfg, job_dir, probe, registry, state, logger)
        assert state.is_done(PipelineStage.SUB_SYNC.value, chunk_id="sync_fallback") is True
        assert state.is_done(PipelineStage.ASR_DIARIZE.value) is True

    assert asr_primary.called is True
    assert result.fallback_to_asr is True
    assert result.sync_confidence is not None and result.sync_confidence < 0.65
    assert result.segments[0].text == "Actual spoken words"
    assert result.segments[0].speaker == "SPEAKER_03"


def test_s03b_auto_without_subtitles_routes_cleanly_to_s03(tmp_path: Path) -> None:
    job_dir, cfg, probe, _stems = _setup_s03b_job(
        tmp_path,
        job_id="job_auto_no_sub",
        subtitle_source=SubtitleSource.AUTO,
        cues=None,
    )

    profile = ModelsProfileConfig()
    asr_primary = _StubASR(
        profile.asr_primary,
        [TranscriptSegment(id=0, start=1.0, end=2.0, text="Pure ASR", avg_logprob=-0.1)],
    )
    diarizer = _StubDiarizer(
        profile.diarization,
        [SpeakerTurn(start=0.0, end=5.0, speaker="SPEAKER_00")],
    )
    registry = ProviderRegistry(profile)
    registry.register_instance("asr_primary", asr_primary)
    registry.register_instance("diarization", diarizer)

    logger = BlindLogger(job_id="job_auto_no_sub", blind_mode=True)
    with StateStore(job_dir / "state.db") as state:
        state.save_artifact(
            PipelineStage.AUDIO_STEMS.value, "stems_json", "s02_audio_stems/stems.json"
        )
        result = run_s03b_sub_sync(cfg, job_dir, probe, registry, state, logger)
        assert state.is_done(PipelineStage.ASR_DIARIZE.value) is True

    assert asr_primary.called is True
    assert result.source == "asr"
    assert result.segments[0].text == "Pure ASR"
