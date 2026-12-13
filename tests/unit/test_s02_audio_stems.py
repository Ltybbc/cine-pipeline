"""Unit tests for Stage 02 (3-pass RoFormer separation + crash resumability)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.providers import BaseAudioSeparatorProvider, PassKind, ProviderRegistry
from cine_pipeline.schemas import (
    AudioStemsResult,
    MediaProbeResult,
    ModelsProfileConfig,
    PipelineJobConfig,
    PipelineStage,
    StageProviderConfig,
)
from cine_pipeline.stages.s02_audio_stems import run_s02_audio_stems
from cine_pipeline.state import StateStore


class FakeSeparatorProvider(BaseAudioSeparatorProvider):
    """Fake audio-separator provider recording calls and optionally failing on a pass."""

    def __init__(
        self,
        config: StageProviderConfig,
        call_log: list[PassKind],
        *,
        fail_on: PassKind | None = None,
        fail_message: str = "SPOILER_CRASH_LINE_XYZ",
    ) -> None:
        super().__init__(config)
        self.call_log = call_log
        self.fail_on = fail_on
        self.fail_message = fail_message

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "fake-ok")

    def separate(
        self,
        input_audio: Path,
        output_dir: Path,
        *,
        pass_kind: PassKind,
    ) -> tuple[Path, Path]:
        self.call_log.append(pass_kind)
        if self.fail_on == pass_kind:
            raise RuntimeError(self.fail_message)
        assert input_audio.exists()
        output_dir.mkdir(parents=True, exist_ok=True)
        if pass_kind == "crowd":
            p = output_dir / "stem_(No Crowd)_mel.wav"
            s = output_dir / "stem_(Crowd)_mel.wav"
        elif pass_kind == "vocals":
            p = output_dir / "stem_(Vocals)_bs.wav"
            s = output_dir / "stem_(Instrumental)_bs.wav"
        else:
            p = output_dir / "stem_(noreverb)_deverb.wav"
            s = output_dir / "stem_(reverb)_deverb.wav"
        p.write_bytes(b"RIFF_PRIMARY")
        s.write_bytes(b"RIFF_SECONDARY")
        return (p, s)


def _setup_probe(job_dir: Path) -> MediaProbeResult:
    audio_rel = "s01_extract/source_audio.wav"
    audio_path = job_dir / audio_rel
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_bytes(b"RIFF_SOURCE")
    return MediaProbeResult(duration_sec=90.0, extracted_audio_wav=audio_rel)


def _mock_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    ffmpeg_calls: list[list[str]] = []
    monkeypatch.setattr(
        "cine_pipeline.stages.s02_audio_stems.shutil.which",
        lambda name: f"/usr/bin/{name}",
    )

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert kwargs.get("shell", False) is False
        assert kwargs.get("check") is True
        ffmpeg_calls.append(cmd)
        out = Path(cmd[-1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"RIFF_16K_MONO")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("cine_pipeline.stages.s02_audio_stems.subprocess.run", fake_run)
    return ffmpeg_calls


def test_s02_audio_stems_crash_and_resume_skips_completed_passes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "work" / "job_s02"
    probe = _setup_probe(job_dir)
    ffmpeg_calls = _mock_ffmpeg(monkeypatch)
    cfg = PipelineJobConfig(
        job_id="job_s02",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )

    profile = ModelsProfileConfig()
    call_log: list[PassKind] = []
    spoiler_exc = "SPOILER_SECRET_LINE_XYZ"

    # Run 1: Pass 1 and Pass 2 succeed, Pass 3 crashes with spoiler in exception text.
    reg_fail = ProviderRegistry(profile)
    reg_fail.register_instance(
        "audio_crowd", FakeSeparatorProvider(profile.audio_crowd, call_log)
    )
    reg_fail.register_instance(
        "audio_vocals", FakeSeparatorProvider(profile.audio_vocals, call_log)
    )
    reg_fail.register_instance(
        "audio_dereverb",
        FakeSeparatorProvider(
            profile.audio_dereverb,
            call_log,
            fail_on="dereverb",
            fail_message=spoiler_exc,
        ),
    )

    log_path = job_dir / "pipeline.log"
    logger = BlindLogger(job_id="job_s02", blind_mode=True, log_path=log_path)

    with StateStore(job_dir / "state.db") as state:
        with pytest.raises(RuntimeError):
            run_s02_audio_stems(cfg, job_dir, probe, reg_fail, state, logger)

        assert call_log == ["crowd", "vocals", "dereverb"]
        assert state.is_done(PipelineStage.AUDIO_STEMS.value, chunk_id="pass1_crowd") is True
        assert state.is_done(PipelineStage.AUDIO_STEMS.value, chunk_id="pass2_vocals") is True
        assert state.is_done(PipelineStage.AUDIO_STEMS.value, chunk_id="pass3_dereverb") is False
        assert state.is_done(PipelineStage.AUDIO_STEMS.value) is False

    captured = capsys.readouterr()
    assert spoiler_exc not in captured.out
    assert spoiler_exc not in captured.err
    assert spoiler_exc not in log_path.read_text(encoding="utf-8")

    # Run 2 (Resume): Pass 1 and Pass 2 MUST be skipped; only Pass 3 + 16kHz run.
    call_log.clear()
    reg_ok = ProviderRegistry(profile)
    reg_ok.register_instance("audio_crowd", FakeSeparatorProvider(profile.audio_crowd, call_log))
    reg_ok.register_instance("audio_vocals", FakeSeparatorProvider(profile.audio_vocals, call_log))
    reg_ok.register_instance(
        "audio_dereverb", FakeSeparatorProvider(profile.audio_dereverb, call_log)
    )

    with StateStore(job_dir / "state.db") as resumed_state:
        result = run_s02_audio_stems(cfg, job_dir, probe, reg_ok, resumed_state, logger)

        assert isinstance(result, AudioStemsResult)
        assert call_log == ["dereverb"]
        assert len(ffmpeg_calls) == 1
        assert result.crowd_removed_wav == "s02_audio_stems/01_no_crowd.wav"
        assert result.vocals_clean_wav == "s02_audio_stems/03_vocals_clean.wav"
        assert result.me_stem_wav == "s02_audio_stems/02_me_stem.wav"
        assert result.asr_16k_mono_wav == "s02_audio_stems/04_asr_16k_mono.wav"
        assert resumed_state.is_done(PipelineStage.AUDIO_STEMS.value) is True


def test_s02_audio_stems_bypass_when_cleanup_disabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "work" / "job_bypass"
    probe = _setup_probe(job_dir)
    ffmpeg_calls = _mock_ffmpeg(monkeypatch)
    cfg = PipelineJobConfig(
        job_id="job_bypass",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        enable_audio_cleanup=False,
    )
    registry = ProviderRegistry(ModelsProfileConfig())
    logger = BlindLogger(job_id="job_bypass", blind_mode=True)

    with StateStore(job_dir / "state.db") as state:
        result = run_s02_audio_stems(cfg, job_dir, probe, registry, state, logger)
        assert result.crowd_wav is None
        assert result.reverb_wav is None
        assert (job_dir / result.asr_16k_mono_wav).exists()
        assert len(ffmpeg_calls) == 1
        assert state.is_done(PipelineStage.AUDIO_STEMS.value) is True


def test_s02_calls_unload_after_each_pass_including_on_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    unload_log: list[str] = []

    class TrackingSeparator(FakeSeparatorProvider):
        def __init__(self, stage_name: str, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.stage_name = stage_name

        def unload(self) -> None:
            unload_log.append(self.stage_name)

    job_dir = tmp_path / "work" / "job_unload"
    probe = _setup_probe(job_dir)
    _mock_ffmpeg(monkeypatch)
    cfg = PipelineJobConfig(
        job_id="job_unload",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        enable_audio_cleanup=True,
    )
    profile = ModelsProfileConfig()
    call_log: list[PassKind] = []
    reg = ProviderRegistry(profile)
    reg.register_instance(
        "audio_crowd", TrackingSeparator("crowd", profile.audio_crowd, call_log)
    )
    reg.register_instance(
        "audio_vocals",
        TrackingSeparator("vocals", profile.audio_vocals, call_log, fail_on="vocals"),
    )
    reg.register_instance(
        "audio_dereverb", TrackingSeparator("dereverb", profile.audio_dereverb, call_log)
    )
    logger = BlindLogger(job_id="job_unload", blind_mode=True)

    with StateStore(job_dir / "state.db") as state, pytest.raises(RuntimeError):
        run_s02_audio_stems(cfg, job_dir, probe, reg, state, logger)

    assert unload_log == ["crowd", "vocals"]
