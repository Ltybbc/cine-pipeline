"""Unit tests for Stage 02 (3-pass RoFormer separation + crash resumability)."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.providers import (
    AudioSeparatorProvider,
    BaseAudioSeparatorProvider,
    PassKind,
    ProviderRegistry,
)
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


def test_s02_audio_stems_classifies_real_audio_separator_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import sys
    import types

    class FakeSeparator:
        def __init__(self, *, output_dir: str, **_kwargs: Any) -> None:
            self.output_dir = Path(output_dir)
            self.model_filename = ""

        def load_model(self, *, model_filename: str) -> None:
            self.model_filename = model_filename

        def separate(self, input_audio: str) -> list[str]:
            stem_base = Path(input_audio).stem
            if "crowd" in self.model_filename:
                specs = [
                    (
                        f"{stem_base}_(crowd)_mel_band_roformer_crowd_aufr33_viperx_sdr_8.wav",
                        b"CROWD_STEM",
                    ),
                    (
                        f"{stem_base}_(other)_mel_band_roformer_crowd_aufr33_viperx_sdr_8.wav",
                        b"NO_CROWD_STEM",
                    ),
                ]
            elif "317" in self.model_filename:
                specs = [
                    (
                        f"{stem_base}_(Instrumental)_model_bs_roformer_ep_317_sdr_12.wav",
                        b"ME_STEM",
                    ),
                    (
                        f"{stem_base}_(Vocals)_model_bs_roformer_ep_317_sdr_12.wav",
                        b"VOCALS_RAW_STEM",
                    ),
                ]
            else:
                specs = [
                    (
                        f"{stem_base}_(reverb)_deverb_bs_roformer_8_384dim_10depth.wav",
                        b"REVERB_WET_STEM",
                    ),
                    (
                        f"{stem_base}_(noreverb)_deverb_bs_roformer_8_384dim_10depth.wav",
                        b"VOCALS_CLEAN_STEM",
                    ),
                ]
            outputs: list[str] = []
            for filename, payload in specs:
                out_path = self.output_dir / filename
                out_path.write_bytes(payload)
                outputs.append(filename)
            return outputs

    fake_pkg = types.ModuleType("audio_separator")
    fake_sep_mod = types.ModuleType("audio_separator.separator")
    fake_sep_mod.Separator = FakeSeparator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", fake_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sep_mod)

    job_dir = tmp_path / "work" / "job_real_names"
    probe = _setup_probe(job_dir)
    _mock_ffmpeg(monkeypatch)
    cfg = PipelineJobConfig(
        job_id="job_real_names",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        enable_audio_cleanup=True,
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile, models_dir=tmp_path / "models")
    reg.register_instance(
        "audio_crowd",
        AudioSeparatorProvider(profile.audio_crowd, models_dir=tmp_path / "models"),
    )
    reg.register_instance(
        "audio_vocals",
        AudioSeparatorProvider(profile.audio_vocals, models_dir=tmp_path / "models"),
    )
    reg.register_instance(
        "audio_dereverb",
        AudioSeparatorProvider(profile.audio_dereverb, models_dir=tmp_path / "models"),
    )
    logger = BlindLogger(job_id="job_real_names", blind_mode=True)

    with StateStore(job_dir / "state.db") as state:
        result = run_s02_audio_stems(cfg, job_dir, probe, reg, state, logger)

    assert (job_dir / result.crowd_removed_wav).read_bytes() == b"NO_CROWD_STEM"
    assert result.crowd_wav is not None
    assert (job_dir / result.crowd_wav).read_bytes() == b"CROWD_STEM"
    assert (job_dir / result.vocals_raw_wav).read_bytes() == b"VOCALS_RAW_STEM"
    assert (job_dir / result.me_stem_wav).read_bytes() == b"ME_STEM"
    assert (job_dir / result.vocals_clean_wav).read_bytes() == b"VOCALS_CLEAN_STEM"
    assert result.reverb_wav is not None
    assert (job_dir / result.reverb_wav).read_bytes() == b"REVERB_WET_STEM"


def _write_pcm16_stereo_wav(
    path: Path,
    left: npt.NDArray[np.float32],
    right: npt.NDArray[np.float32],
    sample_rate: int = 44100,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stereo = np.column_stack((left, right))
    pcm16 = np.clip(np.rint(stereo * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def _read_pcm16_stereo_wav(
    path: Path,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        nchannels = wf.getnchannels()
    samples = (np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0).reshape(
        -1, nchannels
    )
    return (samples[:, 0], samples[:, 1])


def test_s02_pass3_prepares_dual_mono_input_in_tmp_pass3(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "work" / "job_dual_mono"
    probe = _setup_probe(job_dir)
    _mock_ffmpeg(monkeypatch)
    t = np.arange(4410, dtype=np.float32) / 44100.0
    tone = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    orig_l = (0.6 * tone).astype(np.float32)
    orig_r = (-0.2 * tone).astype(np.float32)
    _write_pcm16_stereo_wav(job_dir / probe.extracted_audio_wav, orig_l, orig_r)

    received_pass3_inputs: list[Path] = []

    class DualMonoCheckingSeparator(BaseAudioSeparatorProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def separate(
            self,
            input_audio: Path,
            output_dir: Path,
            *,
            pass_kind: PassKind,
        ) -> tuple[Path, Path]:
            output_dir.mkdir(parents=True, exist_ok=True)
            if pass_kind == "crowd":
                p = output_dir / "s_(no_crowd)_m.wav"
                s = output_dir / "s_(crowd)_m.wav"
                _write_pcm16_stereo_wav(p, orig_l, orig_r)
                _write_pcm16_stereo_wav(s, np.zeros_like(orig_l), np.zeros_like(orig_r))
                return (p, s)
            if pass_kind == "vocals":
                p = output_dir / "s_(Vocals)_m.wav"
                s = output_dir / "s_(Instrumental)_m.wav"
                _write_pcm16_stereo_wav(p, orig_l, orig_r)
                _write_pcm16_stereo_wav(s, np.zeros_like(orig_l), np.zeros_like(orig_r))
                return (p, s)

            received_pass3_inputs.append(input_audio)
            dm_l, dm_r = _read_pcm16_stereo_wav(input_audio)
            p = output_dir / "s_(noreverb)_m.wav"
            s = output_dir / "s_(reverb)_m.wav"
            _write_pcm16_stereo_wav(
                p,
                (dm_l * 0.9).astype(np.float32),
                (dm_r * 0.9).astype(np.float32),
            )
            _write_pcm16_stereo_wav(
                s,
                (dm_l * 0.1).astype(np.float32),
                (dm_r * 0.1).astype(np.float32),
            )
            return (p, s)

    cfg = PipelineJobConfig(
        job_id="job_dual_mono",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        enable_audio_cleanup=True,
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("audio_crowd", DualMonoCheckingSeparator(profile.audio_crowd))
    reg.register_instance("audio_vocals", DualMonoCheckingSeparator(profile.audio_vocals))
    reg.register_instance("audio_dereverb", DualMonoCheckingSeparator(profile.audio_dereverb))
    log_path = job_dir / "pipeline.log"
    logger = BlindLogger(job_id="job_dual_mono", blind_mode=True, log_path=log_path)

    with StateStore(job_dir / "state.db") as state:
        result = run_s02_audio_stems(cfg, job_dir, probe, reg, state, logger)

    assert len(received_pass3_inputs) == 1
    dm_path = received_pass3_inputs[0]
    assert dm_path.parent == job_dir / "s02_audio_stems" / "_tmp_pass3"
    assert dm_path.name == "02_vocals_raw_dual_mono.wav"

    dm_l, dm_r = _read_pcm16_stereo_wav(dm_path)
    assert np.array_equal(dm_l, dm_r)
    expected_mono = (orig_l + orig_r) / 2.0
    assert np.allclose(dm_l, expected_mono, atol=2e-4)

    assert logger.health.warning_count == 0
    assert "dereverb_rms_collapse_fallback" not in log_path.read_text(encoding="utf-8")
    assert (job_dir / result.vocals_clean_wav).read_bytes() != (
        job_dir / result.vocals_raw_wav
    ).read_bytes()


def test_s02_pass3_rms_collapse_triggers_fallback_and_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "work" / "job_rms_collapse"
    probe = _setup_probe(job_dir)
    _mock_ffmpeg(monkeypatch)
    t = np.arange(4410, dtype=np.float32) / 44100.0
    tone = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    orig_l = (0.4 * tone).astype(np.float32)
    orig_r = (0.3 * tone).astype(np.float32)
    _write_pcm16_stereo_wav(job_dir / probe.extracted_audio_wav, orig_l, orig_r)

    class CollapsingDereverbSeparator(BaseAudioSeparatorProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def separate(
            self,
            input_audio: Path,
            output_dir: Path,
            *,
            pass_kind: PassKind,
        ) -> tuple[Path, Path]:
            assert input_audio.exists()
            output_dir.mkdir(parents=True, exist_ok=True)
            if pass_kind == "crowd":
                p = output_dir / "s_(no_crowd)_m.wav"
                s = output_dir / "s_(crowd)_m.wav"
                _write_pcm16_stereo_wav(p, orig_l, orig_r)
                _write_pcm16_stereo_wav(s, np.zeros_like(orig_l), np.zeros_like(orig_r))
                return (p, s)
            if pass_kind == "vocals":
                p = output_dir / "s_(Vocals)_m.wav"
                s = output_dir / "s_(Instrumental)_m.wav"
                _write_pcm16_stereo_wav(p, orig_l, orig_r)
                _write_pcm16_stereo_wav(s, np.zeros_like(orig_l), np.zeros_like(orig_r))
                return (p, s)

            p = output_dir / "s_(noreverb)_m.wav"
            s = output_dir / "s_(reverb)_m.wav"
            collapsed = (0.001 * tone).astype(np.float32)
            _write_pcm16_stereo_wav(p, collapsed, collapsed)
            _write_pcm16_stereo_wav(s, orig_l, orig_r)
            return (p, s)

    cfg = PipelineJobConfig(
        job_id="job_rms_collapse",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        enable_audio_cleanup=True,
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("audio_crowd", CollapsingDereverbSeparator(profile.audio_crowd))
    reg.register_instance("audio_vocals", CollapsingDereverbSeparator(profile.audio_vocals))
    reg.register_instance("audio_dereverb", CollapsingDereverbSeparator(profile.audio_dereverb))
    log_path = job_dir / "pipeline.log"
    logger = BlindLogger(job_id="job_rms_collapse", blind_mode=True, log_path=log_path)

    with StateStore(job_dir / "state.db") as state:
        result = run_s02_audio_stems(cfg, job_dir, probe, reg, state, logger)

    assert (job_dir / result.vocals_clean_wav).read_bytes() == (
        job_dir / result.vocals_raw_wav
    ).read_bytes()
    assert logger.health.warning_count == 1
    assert "dereverb_rms_collapse_fallback" in log_path.read_text(encoding="utf-8")


def test_s02_pass3_silent_input_does_not_trigger_rms_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "work" / "job_silent_pass3"
    probe = _setup_probe(job_dir)
    _mock_ffmpeg(monkeypatch)
    silence = np.zeros(4410, dtype=np.float32)
    _write_pcm16_stereo_wav(job_dir / probe.extracted_audio_wav, silence, silence)

    class SilentSeparator(BaseAudioSeparatorProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def separate(
            self,
            input_audio: Path,
            output_dir: Path,
            *,
            pass_kind: PassKind,
        ) -> tuple[Path, Path]:
            assert input_audio.exists()
            output_dir.mkdir(parents=True, exist_ok=True)
            if pass_kind == "crowd":
                p = output_dir / "s_(no_crowd)_m.wav"
                s = output_dir / "s_(crowd)_m.wav"
            elif pass_kind == "vocals":
                p = output_dir / "s_(Vocals)_m.wav"
                s = output_dir / "s_(Instrumental)_m.wav"
            else:
                p = output_dir / "s_(noreverb)_m.wav"
                s = output_dir / "s_(reverb)_m.wav"
            _write_pcm16_stereo_wav(p, silence, silence)
            _write_pcm16_stereo_wav(s, silence, silence)
            return (p, s)

    cfg = PipelineJobConfig(
        job_id="job_silent_pass3",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        enable_audio_cleanup=True,
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("audio_crowd", SilentSeparator(profile.audio_crowd))
    reg.register_instance("audio_vocals", SilentSeparator(profile.audio_vocals))
    reg.register_instance("audio_dereverb", SilentSeparator(profile.audio_dereverb))
    log_path = job_dir / "pipeline.log"
    logger = BlindLogger(job_id="job_silent_pass3", blind_mode=True, log_path=log_path)

    with StateStore(job_dir / "state.db") as state:
        run_s02_audio_stems(cfg, job_dir, probe, reg, state, logger)

    assert logger.health.warning_count == 0
    assert "dereverb_rms_collapse_fallback" not in log_path.read_text(encoding="utf-8")


def test_audio_separator_roformer_batch_size_scaling_and_cuda_autocast(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import sys
    import types

    from cine_pipeline.providers.audio_separator import resolve_roformer_batch_size

    assert resolve_roformer_batch_size(None, None) == 1
    assert resolve_roformer_batch_size(None, 8.0) == 1
    assert resolve_roformer_batch_size(None, 16.0) == 1
    assert resolve_roformer_batch_size(None, 24.0) == 2
    assert resolve_roformer_batch_size(None, 40.0) == 4
    assert resolve_roformer_batch_size(None, 56.0) == 4
    assert resolve_roformer_batch_size(None, 80.0) == 8
    assert resolve_roformer_batch_size(6, 8.0) == 6

    captured_kwargs: list[dict[str, Any]] = []

    class FakeSeparator:
        def __init__(self, **kwargs: Any) -> None:
            captured_kwargs.append(kwargs)
            self.output_dir = Path(kwargs["output_dir"])

        def load_model(self, **_kwargs: Any) -> None:
            pass

        def separate(self, _input_audio: str) -> list[str]:
            p1 = self.output_dir / "x_(noreverb)_m.wav"
            p2 = self.output_dir / "x_(reverb)_m.wav"
            p1.write_bytes(b"1")
            p2.write_bytes(b"2")
            return [p1.name, p2.name]

    fake_pkg = types.ModuleType("audio_separator")
    fake_sep_mod = types.ModuleType("audio_separator.separator")
    fake_sep_mod.Separator = FakeSeparator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", fake_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sep_mod)

    in_wav = tmp_path / "in.wav"
    in_wav.write_bytes(b"RIFF")

    monkeypatch.setattr("cine_pipeline.providers.audio_separator._is_cuda_available", lambda: True)
    for vram_gb, expected_bs in ((8.0, 1), (40.0, 4), (80.0, 8)):
        monkeypatch.setattr(
            "cine_pipeline.providers.audio_separator.detect_cuda_vram_gb",
            lambda _v=vram_gb: _v,
        )
        cfg = StageProviderConfig(
            provider_id="audio_separator",
            model_name="dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt",
            device="auto",
        )
        prov = AudioSeparatorProvider(cfg, models_dir=tmp_path / "models")
        prov.separate(in_wav, tmp_path / f"out_{int(vram_gb)}", pass_kind="dereverb")
        assert captured_kwargs[-1]["use_autocast"] is True
        assert captured_kwargs[-1]["mdxc_params"]["batch_size"] == expected_bs


def test_s02_fast_audio_mode_and_cache_invalidation_on_mode_switch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "work" / "job_s02_fast_switch"
    probe = _setup_probe(job_dir)
    _mock_ffmpeg(monkeypatch)
    profile = ModelsProfileConfig()
    call_log: list[PassKind] = []
    reg = ProviderRegistry(profile)
    reg.register_instance("audio_crowd", FakeSeparatorProvider(profile.audio_crowd, call_log))
    reg.register_instance("audio_vocals", FakeSeparatorProvider(profile.audio_vocals, call_log))
    reg.register_instance(
        "audio_dereverb", FakeSeparatorProvider(profile.audio_dereverb, call_log)
    )
    logger = BlindLogger(job_id="job_s02_fast_switch", blind_mode=True)

    fast_cfg = PipelineJobConfig(
        job_id="job_s02_fast_switch",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        audio_cleanup_mode="fast",
    )
    with StateStore(job_dir / "state.db") as state:
        res_fast = run_s02_audio_stems(fast_cfg, job_dir, probe, reg, state, logger)
        assert call_log == ["vocals"]
        assert res_fast.audio_cleanup_mode == "fast"
        assert res_fast.crowd_wav is None
        assert res_fast.reverb_wav is None
        assert state.is_done(PipelineStage.AUDIO_STEMS.value) is True

    # Switching from fast -> full on the same job_dir MUST invalidate S02 cache & run all 3 passes
    call_log.clear()
    full_cfg = fast_cfg.model_copy(update={"audio_cleanup_mode": "full"})
    with StateStore(job_dir / "state.db") as state:
        res_full = run_s02_audio_stems(full_cfg, job_dir, probe, reg, state, logger)
        assert call_log == ["crowd", "vocals", "dereverb"]
        assert res_full.audio_cleanup_mode == "full"
        assert res_full.crowd_wav == "s02_audio_stems/01_crowd.wav"
        assert res_full.reverb_wav == "s02_audio_stems/03_reverb.wav"

    # Switching from full -> fast MUST also invalidate and not reuse full stems
    call_log.clear()
    with StateStore(job_dir / "state.db") as state:
        res_fast_again = run_s02_audio_stems(fast_cfg, job_dir, probe, reg, state, logger)
        assert call_log == ["vocals"]
        assert res_fast_again.audio_cleanup_mode == "fast"
        assert not (job_dir / "s02_audio_stems" / "01_crowd.wav").exists()
