"""Unit tests for Stage S06 (audio ducking, video cleanup modes, MKV mux, CLI routing)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cine_pipeline import cli
from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.config import AppSettings
from cine_pipeline.schemas import (
    AudioStemsResult,
    AudioStreamInfo,
    MediaProbeResult,
    PipelineJobConfig,
    PipelineStage,
    SubtitleSource,
    TranscriptRawResult,
    TranscriptSegment,
)
from cine_pipeline.stages.s06_mix_video import run_s06_mix_video
from cine_pipeline.state import StateStore


def _make_probe(audio_count: int = 1) -> MediaProbeResult:
    streams = [
        AudioStreamInfo(index=1, codec_name="aac", language="eng", is_default=True)
    ] if audio_count else []
    return MediaProbeResult(
        duration_sec=12.0,
        extracted_audio_wav="s01_extract/source_audio.wav",
        audio_streams=streams,
    )


def _make_stems() -> AudioStemsResult:
    return AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
        asr_16k_mono_wav="s02_audio_stems/04_asr_16k_mono.wav",
    )


def test_s06_mode2_ducking_copy_video_and_explicit_mkv_mux(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_dir = tmp_path / "work" / "job_m2"
    job_dir.mkdir(parents=True, exist_ok=True)
    input_video = tmp_path / "movie.mkv"
    input_video.write_bytes(b"video")

    (job_dir / "s02_audio_stems").mkdir(parents=True)
    (job_dir / "s02_audio_stems" / "02_me_stem.wav").write_bytes(b"me")
    (job_dir / "ru_dub_track.wav").write_bytes(b"dub")
    (job_dir / "ru_subtitles.ass").write_text("[Script Info]\n", encoding="utf-8")
    (job_dir / "ru_subtitles.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nHi\n",
        encoding="utf-8",
    )

    cmds: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        cmds.append((cmd, kwargs))
        if "-encoders" in cmd:
            return SimpleNamespace(stdout=" libx264 \n", stderr="")
        if cmd[-1] != "-":
            Path(cmd[-1]).write_bytes(b"out")
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.shutil.which", lambda _n: "ffmpeg")
    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.subprocess.run", fake_run)

    cfg = PipelineJobConfig(
        job_id="job_m2",
        input_video=str(input_video),
        work_dir=str(tmp_path / "work"),
        enable_tts_dub=True,
        enable_video_cleanup=False,
        enable_video_stabilize=False,
    )
    logger = BlindLogger(job_id="job_m2", blind_mode=True)

    with StateStore(job_dir / "state.db") as state:
        res = run_s06_mix_video(cfg, job_dir, _make_probe(), _make_stems(), state, logger)
        assert state.is_done(PipelineStage.MIX_VIDEO.value, "audio_duck") is True
        assert state.is_done(PipelineStage.MIX_VIDEO.value, "mkv_mux") is True
        assert state.is_done(PipelineStage.MIX_VIDEO.value) is True

        # Second run skips completely
        prev_count = len(cmds)
        res_skip = run_s06_mix_video(cfg, job_dir, _make_probe(), _make_stems(), state, logger)
        assert len(cmds) == prev_count
        assert res_skip.output_final_mkv == "output_final.mkv"

    assert res.has_ru_dub is True
    assert res.video_cleaned is False
    assert res.ru_dub_mixed_wav == "ru_dub_mixed.wav"
    assert res.video_cleaned_mkv is None

    assert len(cmds) == 2
    duck_cmd, duck_kw = cmds[0]
    mux_cmd, mux_kw = cmds[1]

    assert duck_kw.get("check") is True
    assert duck_kw.get("shell", False) is False
    duck_str = " ".join(duck_cmd)
    assert "aformat=sample_rates=44100:channel_layouts=stereo" in duck_str
    assert "acrossover=split=120:order=8th[me_low][me_high]" in duck_str
    assert "highpass=f=42,acompressor=threshold=0.08:ratio=5:attack=15" in duck_str
    assert ":release=180:knee=4" in duck_str
    assert "volume=-2dB[me_low_comp]" in duck_str
    assert "apad" in duck_str
    assert (
        "sidechaincompress=threshold=0.06:ratio=3.5:attack=10:release=120:knee=4:level_sc=1.2"
        in duck_str
    )
    assert (
        "alimiter=limit=0.95:attack=5:release=50:level=disabled,aresample=48000[aout]" in duck_str
    )
    assert "loudnorm" not in duck_str
    assert "-ar" in duck_cmd and duck_cmd[duck_cmd.index("-ar") + 1] == "48000"

    assert mux_kw.get("check") is True
    assert mux_kw.get("shell", False) is False
    assert "-c:v" in mux_cmd and mux_cmd[mux_cmd.index("-c:v") + 1] == "copy"
    assert "-c:a:0" in mux_cmd and mux_cmd[mux_cmd.index("-c:a:0") + 1] == "aac"
    assert "-c:a:1" in mux_cmd and mux_cmd[mux_cmd.index("-c:a:1") + 1] == "copy"
    assert "language=rus" in mux_cmd
    assert "language=eng" in mux_cmd
    assert "title=Russian Dub" in mux_cmd
    assert "title=Original Audio" in mux_cmd
    assert "-map" in mux_cmd


def test_s06_mode1_subtitles_only_no_dub_and_1pass_denoise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_dir = tmp_path / "work" / "job_m1"
    job_dir.mkdir(parents=True, exist_ok=True)
    input_video = tmp_path / "movie.mkv"
    input_video.write_bytes(b"video")
    (job_dir / "ru_subtitles.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nHi\n",
        encoding="utf-8",
    )

    cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        cmds.append(cmd)
        if "-encoders" in cmd:
            return SimpleNamespace(stdout=" h264_nvenc \n", stderr="")
        if cmd[-1] != "-":
            Path(cmd[-1]).write_bytes(b"out")
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.shutil.which", lambda _n: "ffmpeg")
    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.subprocess.run", fake_run)

    cfg = PipelineJobConfig(
        job_id="job_m1",
        input_video=str(input_video),
        work_dir=str(tmp_path / "work"),
        enable_tts_dub=False,
        enable_video_cleanup=True,
        enable_video_stabilize=False,
    )
    logger = BlindLogger(job_id="job_m1", blind_mode=True)

    with StateStore(job_dir / "state.db") as state:
        res = run_s06_mix_video(cfg, job_dir, _make_probe(), None, state, logger)

    assert res.has_ru_dub is False
    assert res.ru_dub_mixed_wav is None
    assert res.video_cleaned is True
    assert res.used_nvenc is True
    assert res.video_cleaned_mkv == "video_cleaned.mkv"
    assert res.has_srt_subtitles is True
    assert res.has_ass_subtitles is False

    # cmds: [encoders probe, 1-pass hqdn3d, mkv_mux]
    assert len(cmds) == 3
    clean_cmd = cmds[1]
    assert "hqdn3d=1.5:1.5:6:6" in clean_cmd
    assert "h264_nvenc" in clean_cmd
    mux_cmd = cmds[2]
    assert "title=Russian Dub" not in mux_cmd
    assert "language=eng" in mux_cmd
    assert "language=rus" in mux_cmd


def test_s06_2pass_vidstab_windows_safe_cwd_and_checkpoint_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_dir = tmp_path / "work" / "job_vs"
    job_dir.mkdir(parents=True, exist_ok=True)
    input_video = tmp_path / "movie.mkv"
    input_video.write_bytes(b"video")

    calls: list[tuple[list[str], str | None]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        calls.append((cmd, kwargs.get("cwd")))
        if "-encoders" in cmd:
            return SimpleNamespace(stdout=" libx264 \n", stderr="")
        if cmd[-1] != "-":
            Path(cmd[-1]).write_bytes(b"out")
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.shutil.which", lambda _n: "ffmpeg")
    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.subprocess.run", fake_run)

    cfg = PipelineJobConfig(
        job_id="job_vs",
        input_video=str(input_video),
        work_dir=str(tmp_path / "work"),
        enable_tts_dub=False,
        enable_video_cleanup=True,
        enable_video_stabilize=True,
    )
    logger = BlindLogger(job_id="job_vs", blind_mode=True)

    with StateStore(job_dir / "state.db") as state:
        # Pre-complete video_clean? No, first run runs 2-pass + mux
        res = run_s06_mix_video(cfg, job_dir, _make_probe(), None, state, logger)

    assert res.video_cleaned is True
    assert res.used_nvenc is False
    # calls: [encoders probe, vidstabdetect, vidstabtransform+hqdn3d, mkv_mux]
    assert len(calls) == 4
    pass1_cmd, pass1_cwd = calls[1]
    pass2_cmd, pass2_cwd = calls[2]
    expected_cwd = str(job_dir / PipelineStage.MIX_VIDEO.value)
    assert pass1_cwd == expected_cwd
    assert pass2_cwd == expected_cwd
    assert "result=transforms.trf" in " ".join(pass1_cmd)
    assert "vidstabtransform=input=transforms.trf" in " ".join(pass2_cmd)
    assert "hqdn3d=1.5:1.5:6:6" in " ".join(pass2_cmd)
    assert "libx264" in pass2_cmd


def test_cli_execute_pipeline_stages_routes_s05_and_s06(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    input_video = tmp_path / "movie.mkv"
    input_video.write_bytes(b"vid")

    probe = _make_probe()
    stems = _make_stems()
    transcript = TranscriptRawResult(
        segments=[TranscriptSegment(id=0, start=0.0, end=2.0, text="Hello")]
    )

    monkeypatch.setattr(cli, "run_s01_extract", lambda *_a, **_kw: probe)
    monkeypatch.setattr(cli, "run_s02_audio_stems", lambda *_a, **_kw: stems)
    monkeypatch.setattr(cli, "run_s03_asr_diarize", lambda *_a, **_kw: transcript)

    def fake_s04(_cfg: PipelineJobConfig, job_dir: Path, *_a: Any, **_kw: Any) -> None:
        calls.append("s04")
        (job_dir / "translated_lines.json").write_text("[]", encoding="utf-8")

    monkeypatch.setattr(cli, "run_s04_llm_translate", fake_s04)
    monkeypatch.setattr(cli, "run_s04b_subtitles", lambda *_a, **_kw: calls.append("s04b"))
    monkeypatch.setattr(cli, "run_s05_tts_dub", lambda *_a, **_kw: calls.append("s05"))
    monkeypatch.setattr(cli, "run_s06_mix_video", lambda *_a, **_kw: calls.append("s06"))

    settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
    job_dir = tmp_path / "work" / "j_s06"
    job_dir.mkdir(parents=True, exist_ok=True)
    logger = BlindLogger(job_id="j_s06", blind_mode=True)

    with StateStore(job_dir / "state.db") as state:
        cfg = PipelineJobConfig(
            job_id="j_s06",
            input_video=str(input_video),
            work_dir=str(tmp_path / "work"),
            subtitle_source=SubtitleSource.ASR_ONLY,
            enable_tts_dub=True,
            enable_mux_mkv=True,
        )
        cli._execute_pipeline_stages(cfg, job_dir, settings, state, logger)

    assert calls == ["s04", "s04b", "s05", "s06"]


def test_s06_video_clean_falls_back_to_libx264_when_nvenc_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess as sp

    job_dir = tmp_path / "work" / "job_nvenc_fb"
    job_dir.mkdir(parents=True, exist_ok=True)
    input_video = tmp_path / "movie.mkv"
    input_video.write_bytes(b"video")

    cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        cmds.append(cmd)
        if "-encoders" in cmd:
            return SimpleNamespace(stdout=" h264_nvenc libx264 \n", stderr="")
        if "h264_nvenc" in cmd:
            raise sp.CalledProcessError(returncode=1, cmd=cmd)
        Path(cmd[-1]).write_bytes(b"out")
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.shutil.which", lambda _n: "ffmpeg")
    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.subprocess.run", fake_run)

    cfg = PipelineJobConfig(
        job_id="job_nvenc_fb",
        input_video=str(input_video),
        work_dir=str(tmp_path / "work"),
        enable_tts_dub=False,
        enable_video_cleanup=True,
        enable_video_stabilize=False,
    )
    logger = BlindLogger(job_id="job_nvenc_fb", blind_mode=True)

    with StateStore(job_dir / "state.db") as state:
        res = run_s06_mix_video(cfg, job_dir, _make_probe(), None, state, logger)

    assert res.video_cleaned is True
    assert res.used_nvenc is False
    assert any("h264_nvenc" in c for c in cmds)
    assert any("libx264" in c for c in cmds)


def test_s06_cleaned_original_audio_mode2_and_mode1_dispositions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        if "-encoders" in cmd:
            return SimpleNamespace(stdout=" libx264 \n", stderr="")
        if cmd[-1] != "-":
            Path(cmd[-1]).write_bytes(b"out")
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.shutil.which", lambda _n: "ffmpeg")

    # 1) Mode 2 with both 03_vocals_clean.wav and 02_me_stem.wav
    job_m2 = tmp_path / "work" / "job_clean_m2"
    (job_m2 / "s02_audio_stems").mkdir(parents=True)
    (job_m2 / "s02_audio_stems" / "03_vocals_clean.wav").write_bytes(b"vclean")
    (job_m2 / "s02_audio_stems" / "02_me_stem.wav").write_bytes(b"me")
    (job_m2 / "ru_dub_track.wav").write_bytes(b"dub")
    input_video = tmp_path / "movie.mkv"
    input_video.write_bytes(b"video")

    cmds_m2: list[list[str]] = []

    def record_m2(cmd: list[str], **kw: Any) -> SimpleNamespace:
        cmds_m2.append(cmd)
        return fake_run(cmd, **kw)

    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.subprocess.run", record_m2)
    cfg_m2 = PipelineJobConfig(
        job_id="job_clean_m2",
        input_video=str(input_video),
        work_dir=str(tmp_path / "work"),
        enable_tts_dub=True,
        enable_audio_cleanup=True,
        enable_video_cleanup=False,
    )
    with StateStore(job_m2 / "state.db") as state:
        res_m2 = run_s06_mix_video(
            cfg_m2,
            job_m2,
            _make_probe(),
            _make_stems(),
            state,
            BlindLogger(job_id="job_clean_m2", blind_mode=True),
        )
        assert state.is_done(PipelineStage.MIX_VIDEO.value, "original_clean") is True

    assert res_m2.has_cleaned_original_audio is True
    assert res_m2.original_cleaned_wav == "original_cleaned.wav"
    assert (job_m2 / "original_cleaned.wav").exists()

    mix_cmd = next(c for c in cmds_m2 if "[vclean][meback]amix=inputs=2" in " ".join(c))
    assert "aformat=sample_rates=44100:channel_layouts=stereo" in " ".join(mix_cmd)
    mux_m2 = cmds_m2[-1]
    assert mux_m2[mux_m2.index("-c:a:0") + 1] == "aac"
    assert mux_m2[mux_m2.index("-disposition:a:0") + 1] == "default"
    assert "title=Russian Dub" in mux_m2
    assert mux_m2[mux_m2.index("-c:a:1") + 1] == "aac"
    assert mux_m2[mux_m2.index("-disposition:a:1") + 1] == "0"
    assert "title=Original Audio (Cleaned)" in mux_m2
    assert mux_m2[mux_m2.index("-c:a:2") + 1] == "copy"
    assert mux_m2[mux_m2.index("-disposition:a:2") + 1] == "0"
    assert "title=Original Audio" in mux_m2

    # 2) Mode 1 with fallback to 01_no_crowd.wav when vocals_clean is absent
    job_m1 = tmp_path / "work" / "job_clean_m1"
    (job_m1 / "s02_audio_stems").mkdir(parents=True)
    (job_m1 / "s02_audio_stems" / "01_no_crowd.wav").write_bytes(b"nocrowd")
    cmds_m1: list[list[str]] = []

    def record_m1(cmd: list[str], **kw: Any) -> SimpleNamespace:
        cmds_m1.append(cmd)
        return fake_run(cmd, **kw)

    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.subprocess.run", record_m1)
    cfg_m1 = PipelineJobConfig(
        job_id="job_clean_m1",
        input_video=str(input_video),
        work_dir=str(tmp_path / "work"),
        enable_tts_dub=False,
        enable_audio_cleanup=True,
        enable_video_cleanup=False,
    )
    with StateStore(job_m1 / "state.db") as state:
        res_m1 = run_s06_mix_video(
            cfg_m1,
            job_m1,
            _make_probe(),
            None,
            state,
            BlindLogger(job_id="job_clean_m1", blind_mode=True),
        )

    assert res_m1.has_cleaned_original_audio is True
    assert res_m1.original_cleaned_wav == "s02_audio_stems/01_no_crowd.wav"
    mux_m1 = cmds_m1[-1]
    assert mux_m1[mux_m1.index("-c:a:0") + 1] == "aac"
    assert mux_m1[mux_m1.index("-disposition:a:0") + 1] == "default"
    assert "title=Original Audio (Cleaned)" in mux_m1
    assert mux_m1[mux_m1.index("-c:a:1") + 1] == "copy"
    assert mux_m1[mux_m1.index("-disposition:a:1") + 1] == "0"
    assert "title=Original Audio" in mux_m1


def test_s06_ducking_mixes_original_vocals_when_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_dir = tmp_path / "work" / "job_vox"
    (job_dir / "s02_audio_stems").mkdir(parents=True)
    (job_dir / "s02_audio_stems" / "02_me_stem.wav").write_bytes(b"me")
    (job_dir / "s02_audio_stems" / "03_vocals_clean.wav").write_bytes(b"vox_clean")
    (job_dir / "s02_audio_stems" / "02_vocals_raw.wav").write_bytes(b"vox_raw")
    (job_dir / "ru_dub_track.wav").write_bytes(b"dub")
    input_video = tmp_path / "movie.mkv"
    input_video.write_bytes(b"video")

    cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        cmds.append(cmd)
        if "-encoders" in cmd:
            return SimpleNamespace(stdout=" libx264 \n", stderr="")
        if cmd[-1] != "-":
            Path(cmd[-1]).write_bytes(b"out")
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.shutil.which", lambda _n: "ffmpeg")
    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.subprocess.run", fake_run)

    cfg = PipelineJobConfig(
        job_id="job_vox",
        input_video=str(input_video),
        work_dir=str(tmp_path / "work"),
        enable_tts_dub=True,
        mix_orig_vocals=True,
        enable_audio_cleanup=False,
        enable_video_cleanup=False,
    )
    with StateStore(job_dir / "state.db") as state:
        res = run_s06_mix_video(
            cfg,
            job_dir,
            _make_probe(),
            _make_stems(),
            state,
            BlindLogger(job_id="job_vox", blind_mode=True),
        )

    assert res.has_ru_dub is True
    duck_cmd = cmds[0]
    duck_str = " ".join(duck_cmd)
    assert str(job_dir / "s02_audio_stems" / "03_vocals_clean.wav") in duck_cmd
    assert "acrossover=split=120:order=8th[me_low][me_high]" in duck_str
    assert "highpass=f=90,agate=threshold=0.09:range=0.0:attack=10:release=150:knee=2" in duck_str
    assert "volume=-9dB[orig_vox]" in duck_str
    assert "amix=inputs=3" in duck_str
    assert (
        "alimiter=limit=0.95:attack=5:release=50:level=disabled,aresample=48000[aout]" in duck_str
    )
    assert "loudnorm" not in duck_str


def test_s06_real_ffmpeg_preserves_reactions_in_gaps_and_attenuates_subbass(
    tmp_path: Path,
) -> None:
    import shutil
    import wave

    import numpy as np

    from cine_pipeline.stages.s06_mix_video import _run_audio_duck

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg not installed in PATH")

    sr_in = 44100
    dur = 4.0
    n = int(sr_in * dur)
    t = np.arange(n, dtype=np.float32) / float(sr_in)

    def _write_wav(path: Path, samples: np.ndarray) -> None:
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr_in)
            wf.writeframes(pcm.tobytes())

    me_wav = tmp_path / "02_me_stem.wav"
    ru_wav = tmp_path / "ru_dub_track.wav"
    vox_wav = tmp_path / "03_vocals_clean.wav"
    out_wav = tmp_path / "ru_dub_mixed.wav"

    # M&E: 30 Hz sub-bass only in [3.2, 4.0] so [1.3, 3.1] isolates original-vocals gating
    me_samples = np.zeros(n, dtype=np.float32)
    me_samples[int(3.2 * sr_in) :] = 0.5 * np.sin(
        2.0 * np.pi * 30.0 * t[int(3.2 * sr_in) :]
    )
    _write_wav(me_wav, me_samples)
    # RU dub: active only in [0.0, 1.0], silent in [1.0, 4.0]
    ru_samples = np.zeros(n, dtype=np.float32)
    ru_samples[:sr_in] = 0.5 * np.sin(2.0 * np.pi * 440.0 * t[:sr_in])
    _write_wav(ru_wav, ru_samples)
    # Original vocals:
    # - [1.3, 2.0]: loud 1000 Hz reaction (0.65 amp > agate threshold 0.09) -> preserved
    # - [2.4, 3.1]: quiet chatter (0.03 amp < agate threshold 0.09) -> gated to ~0 by range=0.0
    vox_samples = np.zeros(n, dtype=np.float32)
    vox_samples[int(1.3 * sr_in) : int(2.0 * sr_in)] = 0.65 * np.sin(
        2.0 * np.pi * 1000.0 * t[int(1.3 * sr_in) : int(2.0 * sr_in)]
    )
    vox_samples[int(2.4 * sr_in) : int(3.1 * sr_in)] = 0.03 * np.sin(
        2.0 * np.pi * 600.0 * t[int(2.4 * sr_in) : int(3.1 * sr_in)]
    )
    _write_wav(vox_wav, vox_samples)

    _run_audio_duck(ffmpeg_bin, me_wav, ru_wav, out_wav, orig_vocals_wav=vox_wav)

    with wave.open(str(out_wav), "rb") as wf:
        out_sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    assert out_sr == 48000
    mixed = (
        np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(-1, nch) / 32768.0
    )
    mono = mixed.mean(axis=1)

    # Loud reaction [1.5s, 1.9s] preserved clearly (after -9dB + static normalization)
    loud_gap_rms = float(np.sqrt(np.mean(mono[int(1.5 * out_sr) : int(1.9 * out_sr)] ** 2)))
    assert loud_gap_rms > 0.05

    # Quiet chatter [2.6s, 2.9s] is gated to near-zero by agate range=0.0
    quiet_gap_rms = float(np.sqrt(np.mean(mono[int(2.6 * out_sr) : int(2.9 * out_sr)] ** 2)))
    assert quiet_gap_rms < 0.005

    # Sub-bass region [3.4s, 3.8s] should be strongly attenuated (< 0.15 RMS)
    bass_rms = float(np.sqrt(np.mean(mono[int(3.4 * out_sr) : int(3.8 * out_sr)] ** 2)))
    assert bass_rms < 0.15


def test_s06_mvedges_crop_consensus_and_order_before_vidstab_hqdn3d(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cine_pipeline.schemas import VideoStreamInfo
    from cine_pipeline.stages.s06_mix_video import compute_mvedges_crop_consensus

    # Statistical mode (1600, 900, 160, 90) + 3% margin (48, 27) -> x=112, y=63, w=1696, h=954
    crop_expr = compute_mvedges_crop_consensus(
        [
            (1600, 900, 160, 90),
            (1600, 900, 160, 90),
            (1600, 900, 160, 90),
            (1440, 810, 240, 135),
        ],
        frame_width=1920,
        frame_height=1080,
        margin_pct=0.03,
    )
    assert crop_expr == "crop=1696:954:112:63"

    job_dir = tmp_path / "work" / "job_crop"
    job_dir.mkdir(parents=True, exist_ok=True)
    input_video = tmp_path / "cam.mkv"
    input_video.write_bytes(b"video")

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        calls.append(cmd)
        if "-encoders" in cmd:
            return SimpleNamespace(stdout=" libx264 \n", stderr="")
        if "cropdetect=mode=mvedges:round=16" in cmd:
            return SimpleNamespace(
                stdout="",
                stderr=(
                    "[Parsed_cropdetect_0] x1:160 x2:1759 y1:90 y2:989 "
                    "w:1600 h:900 x:160 y:90 crop=1600:900:160:90\n"
                ),
            )
        if cmd[-1] != "-":
            Path(cmd[-1]).write_bytes(b"out")
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.shutil.which", lambda _n: "ffmpeg")
    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.subprocess.run", fake_run)

    probe = MediaProbeResult(
        duration_sec=120.0,
        extracted_audio_wav="s01_extract/source_audio.wav",
        video=VideoStreamInfo(index=0, codec_name="h264", width=1920, height=1080, fps=24.0),
    )
    cfg = PipelineJobConfig(
        job_id="job_crop",
        input_video=str(input_video),
        work_dir=str(tmp_path / "work"),
        enable_tts_dub=False,
        enable_video_cleanup=True,
        enable_video_stabilize=True,
        enable_auto_crop_screen=True,
    )
    with StateStore(job_dir / "state.db") as state:
        res = run_s06_mix_video(
            cfg,
            job_dir,
            probe,
            None,
            state,
            BlindLogger(job_id="job_crop", blind_mode=True),
        )

    assert res.video_cleaned is True
    crop_probes = [c for c in calls if "cropdetect=mode=mvedges:round=16" in c]
    assert len(crop_probes) == 10
    # First probe must skip initial 10% (12.0s)
    assert crop_probes[0][crop_probes[0].index("-ss") + 1] == "12.000"

    detect_cmd = next(c for c in calls if "vidstabdetect=" in " ".join(c))
    detect_vf = detect_cmd[detect_cmd.index("-vf") + 1]
    assert detect_vf.startswith("crop=1696:954:112:63,vidstabdetect=")

    encode_cmd = next(c for c in calls if "vidstabtransform=" in " ".join(c))
    encode_vf = encode_cmd[encode_cmd.index("-vf") + 1]
    assert encode_vf.startswith("crop=1696:954:112:63,vidstabtransform=")
    assert encode_vf.endswith(",hqdn3d=1.5:1.5:6:6")


def test_s06_real_ffmpeg_fast_release_preserves_sfx_after_dialogue(tmp_path: Path) -> None:
    import shutil
    import wave

    import numpy as np

    from cine_pipeline.stages.s06_mix_video import _run_audio_duck

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg not installed in PATH")

    sr_in = 44100
    dur = 3.0
    n = int(sr_in * dur)
    t = np.arange(n, dtype=np.float32) / float(sr_in)

    def _write_wav(path: Path, samples: np.ndarray) -> None:
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr_in)
            wf.writeframes(pcm.tobytes())

    me_wav = tmp_path / "02_me_stem.wav"
    ru_wav = tmp_path / "ru_dub_track.wav"
    out_wav = tmp_path / "ru_dub_mixed.wav"

    # M&E: steady 800 Hz SFX at 0.35 amp in [0.5, 2.5]
    me_samples = np.zeros(n, dtype=np.float32)
    me_samples[int(0.5 * sr_in) : int(2.5 * sr_in)] = 0.35 * np.sin(
        2.0 * np.pi * 800.0 * t[int(0.5 * sr_in) : int(2.5 * sr_in)]
    )
    _write_wav(me_wav, me_samples)

    # RU dub: active only in [0.5, 1.2], silent after 1.2s
    ru_samples = np.zeros(n, dtype=np.float32)
    ru_samples[int(0.5 * sr_in) : int(1.2 * sr_in)] = 0.6 * np.sin(
        2.0 * np.pi * 300.0 * t[int(0.5 * sr_in) : int(1.2 * sr_in)]
    )
    _write_wav(ru_wav, ru_samples)

    _run_audio_duck(ffmpeg_bin, me_wav, ru_wav, out_wav)

    with wave.open(str(out_wav), "rb") as wf:
        out_sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    mixed = np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(-1, nch) / 32768.0
    mono = mixed.mean(axis=1)

    # Just 150ms after speech ends ([1.35, 1.55]) vs later ([2.0, 2.2]):
    # M&E should already recover >= 75%
    early_after_rms = float(np.sqrt(np.mean(mono[int(1.35 * out_sr) : int(1.55 * out_sr)] ** 2)))
    recovered_rms = float(np.sqrt(np.mean(mono[int(2.0 * out_sr) : int(2.2 * out_sr)] ** 2)))
    assert recovered_rms > 0.1
    assert early_after_rms >= 0.75 * recovered_rms


def test_s06_extended_dialogue_duck_windows_and_mask_silence_english_tail(tmp_path: Path) -> None:
    import json
    import wave

    import numpy as np

    from cine_pipeline.schemas import TranslatedLine
    from cine_pipeline.stages.s06_mix_video import (
        apply_dialogue_duck_mask_wav,
        build_dialogue_duck_windows,
    )

    job_dir = tmp_path / "work" / "job_duck_ext"
    job_dir.mkdir(parents=True, exist_ok=True)
    # Orig [1.0, 5.0], RU dub [1.0, 2.5] -> English tail [2.5, 5.15] must be ducked!
    lines = [TranslatedLine(segment_id=0, start=1.0, end=5.0, speaker="S0", text_ru="Коротко.")]
    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump() for ln in lines], ensure_ascii=False), encoding="utf-8"
    )
    seg_dir = job_dir / "s05_tts_dub" / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    (seg_dir / "seg_000000.meta.json").write_text(
        json.dumps({"placed_start": 1.0, "final_dur_sec": 1.5}), encoding="utf-8"
    )

    windows = build_dialogue_duck_windows(job_dir)
    assert len(windows) == 1
    assert windows[0][0] == pytest.approx(1.0)
    assert windows[0][1] == pytest.approx(5.15)

    sr = 16000
    t = np.arange(int(7.0 * sr), dtype=np.float32) / float(sr)
    tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    src_wav = job_dir / "orig_vox.wav"
    dst_wav = job_dir / "orig_vox_masked.wav"
    with wave.open(str(src_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(tone.tobytes())

    apply_dialogue_duck_mask_wav(src_wav, dst_wav, windows)
    with wave.open(str(dst_wav), "rb") as wf:
        raw_out = wf.readframes(wf.getnframes())
    out = np.frombuffer(raw_out, dtype="<i2").astype(np.float32) / 32768.0

    # Inside English tail [3.0, 4.8] -> muted
    tail_rms = float(np.sqrt(np.mean(out[int(3.0 * sr) : int(4.8 * sr)] ** 2)))
    # Outside dialogue [5.5, 6.5] -> reaction preserved
    outside_rms = float(np.sqrt(np.mean(out[int(5.5 * sr) : int(6.5 * sr)] ** 2)))
    assert tail_rms < 1e-4
    assert outside_rms > 0.30


def test_s06_real_ffmpeg_masked_vocals_preserves_quiet_reactions_outside_dialogue_windows(
    tmp_path: Path,
) -> None:
    import shutil
    import wave

    import numpy as np

    from cine_pipeline.stages.s06_mix_video import (
        _run_audio_duck,
        apply_dialogue_duck_mask_wav,
    )

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg not installed in PATH")

    sr_in = 44100
    dur = 4.0
    n = int(sr_in * dur)
    t = np.arange(n, dtype=np.float32) / float(sr_in)

    def _write_wav(path: Path, samples: np.ndarray) -> None:
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr_in)
            wf.writeframes(pcm.tobytes())

    me_wav = tmp_path / "02_me_stem.wav"
    ru_wav = tmp_path / "ru_dub_track.wav"
    vox_wav = tmp_path / "03_vocals_clean.wav"
    masked_wav = tmp_path / "orig_vocals_ducked.wav"
    out_wav = tmp_path / "ru_dub_mixed.wav"

    _write_wav(me_wav, np.zeros(n, dtype=np.float32))
    ru_samples = np.zeros(n, dtype=np.float32)
    ru_samples[: int(1.0 * sr_in)] = 0.5 * np.sin(2.0 * np.pi * 440.0 * t[: int(1.0 * sr_in)])
    _write_wav(ru_wav, ru_samples)

    # Original vocals: dialogue [0.1, 0.9] + quiet growl/sigh (0.05 amp < 0.09 agate) in [1.5, 2.5]
    vox_samples = np.zeros(n, dtype=np.float32)
    vox_samples[int(0.1 * sr_in) : int(0.9 * sr_in)] = 0.40 * np.sin(
        2.0 * np.pi * 500.0 * t[int(0.1 * sr_in) : int(0.9 * sr_in)]
    )
    vox_samples[int(1.5 * sr_in) : int(2.5 * sr_in)] = 0.05 * np.sin(
        2.0 * np.pi * 300.0 * t[int(1.5 * sr_in) : int(2.5 * sr_in)]
    )
    _write_wav(vox_wav, vox_samples)

    apply_dialogue_duck_mask_wav(vox_wav, masked_wav, [(0.0, 1.15)])
    _run_audio_duck(
        ffmpeg_bin,
        me_wav,
        ru_wav,
        out_wav,
        orig_vocals_wav=masked_wav,
        orig_vocals_masked=True,
    )

    with wave.open(str(out_wav), "rb") as wf:
        out_sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    mixed = np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(-1, nch) / 32768.0
    mono = mixed.mean(axis=1)

    # Reaction at [1.7, 2.3] (0.05 amp, previously killed by agate+volume) is clearly preserved!
    reaction_rms = float(np.sqrt(np.mean(mono[int(1.7 * out_sr) : int(2.3 * out_sr)] ** 2)))
    assert reaction_rms > 0.015


def test_s06_default_mix_orig_vocals_false_skips_orig_vocals_and_avoids_loudnorm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_dir = tmp_path / "work" / "job_no_orig_vox"
    (job_dir / "s02_audio_stems").mkdir(parents=True)
    (job_dir / "s02_audio_stems" / "02_me_stem.wav").write_bytes(b"me")
    (job_dir / "s02_audio_stems" / "03_vocals_clean.wav").write_bytes(b"vox_clean")
    (job_dir / "ru_dub_track.wav").write_bytes(b"dub")
    input_video = tmp_path / "movie.mkv"
    input_video.write_bytes(b"video")

    cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        cmds.append(cmd)
        if "-encoders" in cmd:
            return SimpleNamespace(stdout=" libx264 \n", stderr="")
        if cmd[-1] != "-":
            Path(cmd[-1]).write_bytes(b"out")
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.shutil.which", lambda _n: "ffmpeg")
    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.subprocess.run", fake_run)

    cfg = PipelineJobConfig(
        job_id="job_no_orig_vox",
        input_video=str(input_video),
        work_dir=str(tmp_path / "work"),
        enable_tts_dub=True,
        enable_audio_cleanup=False,
        enable_video_cleanup=False,
    )
    assert cfg.mix_orig_vocals is False

    with StateStore(job_dir / "state.db") as state:
        res = run_s06_mix_video(
            cfg,
            job_dir,
            _make_probe(),
            _make_stems(),
            state,
            BlindLogger(job_id="job_no_orig_vox", blind_mode=True),
        )

    assert res.has_ru_dub is True
    duck_cmd = cmds[0]
    duck_str = " ".join(duck_cmd)
    assert str(job_dir / "s02_audio_stems" / "03_vocals_clean.wav") not in duck_cmd
    assert "amix=inputs=2" in duck_str
    assert "amix=inputs=3" not in duck_str
    assert (
        "alimiter=limit=0.95:attack=5:release=50:level=disabled,aresample=48000[aout]" in duck_str
    )
    assert "loudnorm" not in duck_str


def test_s06_real_ffmpeg_static_premix_normalization_no_silence_pumping(
    tmp_path: Path,
) -> None:
    import shutil
    import wave

    import numpy as np

    from cine_pipeline.stages.s06_mix_video import _run_audio_duck

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg not installed in PATH")

    sr_in = 44100
    dur = 3.0
    n = int(sr_in * dur)
    t = np.arange(n, dtype=np.float32) / float(sr_in)

    def _write_wav(path: Path, samples: np.ndarray) -> None:
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr_in)
            wf.writeframes(pcm.tobytes())

    me_wav = tmp_path / "02_me_stem.wav"
    ru_wav = tmp_path / "ru_dub_track.wav"
    out_wav = tmp_path / "ru_dub_mixed.wav"

    # Quiet background noise floor in [1.5, 2.5] pause (~0.002 amp)
    rng = np.random.default_rng(42)
    me_samples = (0.0015 * rng.standard_normal(n)).astype(np.float32)
    _write_wav(me_wav, me_samples)

    # Quiet Russian speech in [0.2, 1.0] (0.05 amp -> boosted statically before mix)
    ru_samples = np.zeros(n, dtype=np.float32)
    ru_samples[int(0.2 * sr_in) : int(1.0 * sr_in)] = 0.05 * np.sin(
        2.0 * np.pi * 350.0 * t[int(0.2 * sr_in) : int(1.0 * sr_in)]
    )
    _write_wav(ru_wav, ru_samples)

    _run_audio_duck(ffmpeg_bin, me_wav, ru_wav, out_wav)

    with wave.open(str(out_wav), "rb") as wf:
        out_sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    mixed = np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(-1, nch) / 32768.0
    mono = mixed.mean(axis=1)

    speech_rms = float(np.sqrt(np.mean(mono[int(0.3 * out_sr) : int(0.9 * out_sr)] ** 2)))
    pause_rms = float(np.sqrt(np.mean(mono[int(1.6 * out_sr) : int(2.4 * out_sr)] ** 2)))
    assert speech_rms > 0.08
    assert pause_rms < 0.005


def test_s06_duck_mask_and_static_norm_support_float32_wav_and_clean_filter_graph(
    tmp_path: Path,
) -> None:
    import numpy as np
    import soundfile as sf

    from cine_pipeline.stages.s06_mix_video import (
        CLEAN_ORIGINAL_FILTER_GRAPH,
        apply_dialogue_duck_mask_wav,
        compute_static_normalize_gain_db,
    )

    assert (
        "alimiter=limit=0.95:attack=5:release=50:level=disabled[aout]"
        in CLEAN_ORIGINAL_FILTER_GRAPH
    )
    assert "loudnorm" not in CLEAN_ORIGINAL_FILTER_GRAPH

    sr = 24000
    t = np.arange(int(2.0 * sr), dtype=np.float32) / float(sr)
    # 32-bit IEEE float WAV with speech in [0.1, 0.9] and reaction in [1.3, 1.8]
    samples = np.zeros_like(t)
    s_slice = slice(int(0.1 * sr), int(0.9 * sr))
    r_slice = slice(int(1.3 * sr), int(1.8 * sr))
    samples[s_slice] = 0.05 * np.sin(2.0 * np.pi * 440.0 * t[s_slice])
    samples[r_slice] = 0.05 * np.sin(2.0 * np.pi * 300.0 * t[r_slice])

    float_wav = tmp_path / "vox_float32.wav"
    sf.write(str(float_wav), samples, sr, subtype="FLOAT")

    gain_db = compute_static_normalize_gain_db(float_wav, target_dbfs=-14.0)
    assert gain_db > 5.0

    masked_wav = tmp_path / "vox_masked.wav"
    out_path = apply_dialogue_duck_mask_wav(float_wav, masked_wav, [(0.05, 0.95)])
    assert out_path == masked_wav
    assert masked_wav.is_file()

    masked_data, out_sr = sf.read(str(masked_wav), dtype="float32")
    assert out_sr == sr
    dialogue_rms = float(np.sqrt(np.mean(masked_data[int(0.2 * sr) : int(0.8 * sr)] ** 2)))
    reaction_rms = float(np.sqrt(np.mean(masked_data[int(1.4 * sr) : int(1.7 * sr)] ** 2)))
    assert dialogue_rms < 1e-3
    assert reaction_rms > 0.02


def test_u15_2d_screen_auto_crop_and_false_crop_guard() -> None:
    import numpy as np

    from cine_pipeline.stages.s06_mix_video import compute_2d_screen_crop_from_frames

    h, w = 360, 640
    # 1. Static bezel/wall + moving inner movie box [x=120..520, y=60..300]
    rng = np.random.default_rng(42)
    frames = []
    for idx in range(8):
        frame = np.full((h, w), 25, dtype=np.float32)  # static dark wall/bezel
        # Static monitor stand/lamp bar at top
        frame[0:30, :] = 180.0
        # Animated inner movie region (120..520, 60..300)
        frame[60:300, 120:520] = (
            100.0 + 70.0 * np.sin((idx + 1) * 0.8) + rng.normal(0.0, 15.0, size=(240, 400))
        ).clip(0, 255)
        frames.append(frame.astype(np.uint8))

    box = compute_2d_screen_crop_from_frames(frames, frame_width=w, frame_height=h)
    assert box is not None
    cx, cy, cw, ch = box
    assert cx % 2 == 0 and cy % 2 == 0 and cw % 2 == 0 and ch % 2 == 0
    assert 96 <= cx <= 136
    assert 44 <= cy <= 76
    assert 380 <= cw <= 424
    assert 220 <= ch <= 264

    # 2. Fullscreen animated frames -> false-crop guard returns None
    full_frames = [
        rng.uniform(20.0, 220.0, size=(h, w)).astype(np.uint8)
        for _ in range(8)
    ]
    assert compute_2d_screen_crop_from_frames(full_frames, frame_width=w, frame_height=h) is None


def test_v10_2d_screen_crop_glare_jitter_side_window_and_skip_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import numpy as np

    from cine_pipeline.blind_log import BlindLogger
    from cine_pipeline.schemas import MediaProbeResult, PipelineJobConfig, VideoStreamInfo
    from cine_pipeline.stages.s06_mix_video import (
        analyze_2d_screen_crop_from_frames,
        run_s06_mix_video,
    )
    from cine_pipeline.state import StateStore

    h, w = 360, 640
    rng = np.random.default_rng(7)
    frames = []
    # Simulate handheld recording:
    # - top wall glare correlated with scene brightness (y=0..48)
    # - static side window/monitor on the right (x=520..640)
    # - dark monitor bezel & bottom taskbar
    # - ±1px camera micro-jitter
    # - active movie inside [x=96..500, y=54..306]
    for idx in range(10):
        jx = (idx % 3) - 1
        jy = ((idx + 1) % 3) - 1
        scene_luma = 95.0 + 75.0 * np.sin((idx + 1) * 0.9)
        frame = np.full((h, w), 22.0, dtype=np.float32)
        # Wall glare at top (modulated by scene_luma)
        frame[0:46, :] = np.clip(45.0 + 0.35 * scene_luma, 0, 255)
        # Static side window on the right
        frame[40:320, 520:640] = 175.0
        # Bottom player bar
        frame[312:360, 90:510] = 55.0
        # Active movie area with micro-jitter
        y1, y2 = 54 + jy, 306 + jy
        x1, x2 = 96 + jx, 500 + jx
        frame[y1:y2, x1:x2] = np.clip(
            scene_luma + rng.normal(0.0, 18.0, size=(y2 - y1, x2 - x1)), 0, 255
        )
        frames.append(frame.astype(np.uint8))

    box, diag = analyze_2d_screen_crop_from_frames(frames, frame_width=w, frame_height=h)
    assert box is not None
    assert diag["reason"] == "ok"
    cx, cy, cw, ch = box
    assert cx % 2 == 0 and cy % 2 == 0 and cw % 2 == 0 and ch % 2 == 0
    # Crop simultaneously on X (removing right side window & left border) and Y (glare + bar)
    assert 70 <= cx <= 125
    assert 35 <= cy <= 75
    assert 370 <= cw <= 435
    assert 220 <= ch <= 275

    # Verify auto_crop_skipped logs reason + numeric metrics in pipeline.log even in blind_mode=True
    job_dir = tmp_path / "job_crop_skip"
    job_dir.mkdir(parents=True, exist_ok=True)
    video_path = tmp_path / "fullscreen.mp4"
    video_path.write_bytes(b"mp4")
    log_path = job_dir / "pipeline.log"

    monkeypatch.setattr("cine_pipeline.stages.s06_mix_video.shutil.which", lambda name: "ffmpeg")
    monkeypatch.setattr(
        "cine_pipeline.stages.s06_mix_video.detect_screen_crop_2d_with_diagnostics",
        lambda *_a, **_kw: (
            None,
            None,
            {
                "reason": "low_motion_contrast",
                "candidate_box": {"x": 20, "y": 10, "w": 600, "h": 340},
                "contrast_ratio": 1.18,
                "removed_area_pct": 11.46,
                "active_w_ratio": 0.9375,
                "active_h_ratio": 0.9444,
            },
        ),
    )
    monkeypatch.setattr(
        "cine_pipeline.stages.s06_mix_video._run_mkv_mux",
        lambda *_a, **kw: kw["output_mkv"].write_bytes(b"mkv"),
    )

    cfg = PipelineJobConfig(
        job_id="job_crop_skip",
        input_video=str(video_path),
        work_dir=str(tmp_path),
        enable_tts_dub=False,
        enable_audio_cleanup=False,
        enable_video_cleanup=False,
        enable_auto_crop_screen=True,
        blind_mode=True,
    )
    probe = MediaProbeResult(
        duration_sec=10.0,
        extracted_audio_wav="s01_extract/source_audio.wav",
        video=VideoStreamInfo(index=0, codec_name="h264", width=w, height=h, fps=24.0),
    )
    with StateStore(job_dir / "state.db") as state:
        res = run_s06_mix_video(
            cfg,
            job_dir,
            probe,
            None,
            state,
            BlindLogger(job_id="job_crop_skip", blind_mode=True, log_path=log_path),
        )
    assert res.auto_crop_applied is False
    records = [
        json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line
    ]
    skip_events = [r for r in records if r.get("event") == "auto_crop_skipped"]
    assert len(skip_events) == 1
    m = skip_events[0]["metrics"]
    assert m["reason"] == "low_motion_contrast"
    assert m["candidate_box"] == {"x": 20, "y": 10, "w": 600, "h": 340}
    assert m["contrast_ratio"] == pytest.approx(1.18)
    assert m["removed_area_pct"] == pytest.approx(11.46)
    assert m["active_w_ratio"] == pytest.approx(0.9375)
    assert m["active_h_ratio"] == pytest.approx(0.9444)


def test_2d_screen_crop_rejects_square_and_narrow_boxes_and_keeps_full_width_in_dark_dialogue() -> (
    None
):
    import numpy as np

    from cine_pipeline.stages.s06_mix_video import analyze_2d_screen_crop_from_frames

    fw, fh = 1280, 720
    aw, ah = 320, 180
    rng = np.random.default_rng(123)

    # 1. Square moving patch in the center (464x440 at x=536, y=156 on 1280x720) -> rejected
    sx1, sx2 = int(round(536 * aw / fw)), int(round((536 + 464) * aw / fw))
    sy1, sy2 = int(round(156 * ah / fh)), int(round((156 + 440) * ah / fh))
    sq_frames = []
    for idx in range(8):
        frame = np.full((ah, aw), 15.0, dtype=np.float32)
        frame[sy1:sy2, sx1:sx2] = (
            110.0 + 70.0 * np.sin((idx + 1) * 0.9) + rng.normal(0.0, 15.0, (sy2 - sy1, sx2 - sx1))
        ).clip(0, 255)
        sq_frames.append(frame.astype(np.uint8))

    sq_box, sq_diag = analyze_2d_screen_crop_from_frames(sq_frames, frame_width=fw, frame_height=fh)
    assert sq_box is None
    assert sq_diag["reason"] == "invalid_aspect_ratio"

    # 2. Widescreen but too narrow (< 55% width: 560x300, aspect 1.87 >= 1.33) -> crop_too_small
    nx1, nx2 = int(round(360 * aw / fw)), int(round((360 + 560) * aw / fw))
    ny1, ny2 = int(round(210 * ah / fh)), int(round((210 + 300) * ah / fh))
    narrow_frames = []
    for idx in range(8):
        frame = np.full((ah, aw), 15.0, dtype=np.float32)
        frame[ny1:ny2, nx1:nx2] = (
            110.0
            + 70.0 * np.sin((idx + 1) * 0.85)
            + rng.normal(0.0, 14.0, (ny2 - ny1, nx2 - nx1))
        ).clip(0, 255)
        narrow_frames.append(frame.astype(np.uint8))

    narrow_box, narrow_diag = analyze_2d_screen_crop_from_frames(
        narrow_frames, frame_width=fw, frame_height=fh
    )
    assert narrow_box is None
    assert narrow_diag["reason"] == "crop_too_small"

    # 3. Dark dialogue scene on 1280x720:
    #    - Outer static dark bezel/wall (luma 12) outside [x=80..1200, y=40..680]
    #    - Screen [x=80..1200, y=40..680] has dark low-activity edges (luma 42 + subtle noise)
    #    - Central dialogue zone [x=440..840, y=150..570] has strong motion peak
    #    Detector must preserve full screen width instead of collapsing to the central dialogue box.
    sc_x1, sc_x2 = int(round(80 * aw / fw)), int(round(1200 * aw / fw))
    sc_y1, sc_y2 = int(round(40 * ah / fh)), int(round(680 * ah / fh))
    dg_x1, dg_x2 = int(round(440 * aw / fw)), int(round(840 * aw / fw))
    dg_y1, dg_y2 = int(round(150 * ah / fh)), int(round(570 * ah / fh))
    dark_frames = []
    for idx in range(10):
        frame = np.full((ah, aw), 12.0, dtype=np.float32)
        frame[sc_y1:sc_y2, sc_x1:sc_x2] = (
            42.0 + rng.normal(0.0, 4.0, (sc_y2 - sc_y1, sc_x2 - sc_x1))
        ).clip(0, 255)
        frame[dg_y1:dg_y2, dg_x1:dg_x2] = (
            105.0
            + 75.0 * np.sin((idx + 1) * 0.95)
            + rng.normal(0.0, 16.0, (dg_y2 - dg_y1, dg_x2 - dg_x1))
        ).clip(0, 255)
        dark_frames.append(frame.astype(np.uint8))

    dark_box, dark_diag = analyze_2d_screen_crop_from_frames(
        dark_frames, frame_width=fw, frame_height=fh
    )
    assert dark_box is not None
    assert dark_diag["reason"] == "ok"
    cx, cy, cw, ch = dark_box
    assert cx <= 110
    assert cy <= 65
    assert cw >= 1040
    assert ch >= 580
    assert float(cw) / float(ch) >= 1.33
