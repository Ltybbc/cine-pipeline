"""Unit tests for CLI doctor and make-fixture commands."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from cine_pipeline import cli

runner = CliRunner()


def test_doctor_warns_without_failing_when_hf_token_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "qwen3:8b")
    monkeypatch.setattr(cli.shutil, "which", lambda name: f"/usr/bin/{name}")

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        exe = cmd[0]
        if "nvidia-smi" in exe:
            return subprocess.CompletedProcess(cmd, 0, stdout="NVIDIA RTX 4090\n", stderr="")
        if "-version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="ffmpeg version 7.0\n", stderr="")
        if "-filters" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="vidstabdetect vidstabtransform\n", stderr=""
            )
        if "-encoders" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="h264_nvenc\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    class FakeResp:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {"models": [{"name": "qwen3:8b"}]}

    class FakeClient:
        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def get(self, *_args: Any, **_kwargs: Any) -> FakeResp:
            return FakeResp()

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    monkeypatch.setattr(cli, "make_http_client", lambda *_args, **_kwargs: FakeClient())
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == 0
    assert "WARN" in result.stdout
    assert "HF_TOKEN not set" in result.stdout


def test_doctor_reports_unreachable_ollama_as_warn(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(cli.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            cmd,
            0,
            stdout="ffmpeg version 7.0\nvidstabdetect vidstabtransform\nh264_nvenc\nRTX\n",
            stderr="",
        ),
    )

    def raise_connect(*_args: Any, **_kwargs: Any) -> Any:
        raise httpx.ConnectError("connection refused")

    class FakeFailClient:
        def __enter__(self) -> FakeFailClient:
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def get(self, *_args: Any, **_kwargs: Any) -> Any:
            return raise_connect()

    monkeypatch.setattr(cli, "make_http_client", lambda *_args, **_kwargs: FakeFailClient())
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == 0
    assert "Ollama unreachable" in result.stdout


def test_make_fixture_invokes_ffmpeg_without_shell(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured_calls: list[tuple[list[str], dict[str, Any]]] = []

    monkeypatch.setattr(cli.shutil, "which", lambda name: "ffmpeg" if name == "ffmpeg" else None)

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    out_file = tmp_path / "fixtures" / "noisy.mp4"

    result = runner.invoke(cli.app, ["make-fixture", "--output", str(out_file), "--duration", "90"])
    assert result.exit_code == 0
    assert len(captured_calls) == 1
    cmd, kwargs = captured_calls[0]
    assert isinstance(cmd, list)
    assert kwargs.get("check") is True
    assert kwargs.get("shell", False) is False
    assert "duration=90" in " ".join(cmd)
    assert str(out_file) in cmd


def test_execute_pipeline_stages_routes_s03_vs_s03b(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from cine_pipeline.blind_log import BlindLogger
    from cine_pipeline.config import AppSettings
    from cine_pipeline.schemas import (
        AudioStemsResult,
        MediaProbeResult,
        PipelineJobConfig,
        SubtitleSource,
    )
    from cine_pipeline.state import StateStore

    calls: list[str] = []
    probe_with_sub = MediaProbeResult(
        duration_sec=10.0,
        extracted_audio_wav="s01_extract/source_audio.wav",
        extracted_subtitle_path="s01_extract/embedded_sub.srt",
    )
    probe_no_sub = MediaProbeResult(
        duration_sec=10.0,
        extracted_audio_wav="s01_extract/source_audio.wav",
        extracted_subtitle_path=None,
    )
    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
        asr_16k_mono_wav="s02_audio_stems/04_asr_16k_mono.wav",
    )

    monkeypatch.setattr(cli, "run_s02_audio_stems", lambda *_a, **_kw: stems)
    monkeypatch.setattr(cli, "run_s03_asr_diarize", lambda *_a, **_kw: calls.append("s03"))
    monkeypatch.setattr(cli, "run_s03b_sub_sync", lambda *_a, **_kw: calls.append("s03b"))

    settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
    job_dir = tmp_path / "work" / "j1"
    logger = BlindLogger(job_id="j1", blind_mode=True)

    with StateStore(job_dir / "state.db") as state:
        # 1. AUTO + embedded sub -> S03b
        monkeypatch.setattr(cli, "run_s01_extract", lambda *_a, **_kw: probe_with_sub)
        cfg1 = PipelineJobConfig(
            job_id="j1",
            input_video="m.mkv",
            work_dir=str(tmp_path / "work"),
            subtitle_source=SubtitleSource.AUTO,
        )
        cli._execute_pipeline_stages(cfg1, job_dir, settings, state, logger)

        # 2. AUTO + no sub -> S03
        monkeypatch.setattr(cli, "run_s01_extract", lambda *_a, **_kw: probe_no_sub)
        cli._execute_pipeline_stages(cfg1, job_dir, settings, state, logger)

        # 3. ASR_ONLY even with embedded sub -> S03
        monkeypatch.setattr(cli, "run_s01_extract", lambda *_a, **_kw: probe_with_sub)
        cfg3 = cfg1.model_copy(update={"subtitle_source": SubtitleSource.ASR_ONLY})
        cli._execute_pipeline_stages(cfg3, job_dir, settings, state, logger)

    assert calls == ["s03b", "s03", "s03"]


def test_derive_ollama_tags_url_and_cli_env_llm_priority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from cine_pipeline.config import derive_ollama_tags_url
    from cine_pipeline.schemas import ModelsProfileConfig, PipelineJobConfig

    assert derive_ollama_tags_url("http://127.0.0.1:11434/v1") == "http://127.0.0.1:11434/api/tags"
    assert (
        derive_ollama_tags_url("http://host.docker.internal:11434/v1/chat/completions/")
        == "http://host.docker.internal:11434/api/tags"
    )
    with pytest.raises(ValueError):
        derive_ollama_tags_url("ftp://127.0.0.1:11434/v1")

    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://host.docker.internal:11434/v1")
    monkeypatch.setenv("CINE_IN_DOCKER", "1")
    stale_cfg = PipelineJobConfig(
        job_id="cli_env_override",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        models=ModelsProfileConfig.with_local_llm(
            api_base_url="http://127.0.0.1:11434/v1",
            model_name="qwen3:8b",
        ),
    )
    cfg_file = tmp_path / "job_in.json"
    cfg_file.write_text(stale_cfg.model_dump_json(indent=2), encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        cli.app,
        ["run", "movie.mkv", "--config", str(cfg_file), "--dry-run"],
    )
    assert res.exit_code == 0, res.output
    persisted = PipelineJobConfig.model_validate_json(
        (tmp_path / "work" / "cli_env_override" / "job_config.json").read_text(encoding="utf-8")
    )
    assert persisted.models.llm.api_base_url == "http://host.docker.internal:11434/v1"

    # Custom non-default URL (e.g. LM Studio :1234) is preserved
    custom_cfg = stale_cfg.model_copy(
        update={
            "job_id": "cli_env_custom",
            "models": ModelsProfileConfig.with_local_llm(
                api_base_url="http://127.0.0.1:1234/v1",
                model_name="qwen3:8b",
            ),
        }
    )
    cfg_custom = tmp_path / "job_custom.json"
    cfg_custom.write_text(custom_cfg.model_dump_json(indent=2), encoding="utf-8")
    res_custom = runner.invoke(
        cli.app,
        ["run", "movie.mkv", "--config", str(cfg_custom), "--dry-run"],
    )
    assert res_custom.exit_code == 0, res_custom.output
    persisted_custom = PipelineJobConfig.model_validate_json(
        (tmp_path / "work" / "cli_env_custom" / "job_config.json").read_text(encoding="utf-8")
    )
    assert persisted_custom.models.llm.api_base_url == "http://127.0.0.1:1234/v1"


def test_cli_run_quality_presets_and_flag_precedence(
    tmp_path: Path,
) -> None:
    from typer.testing import CliRunner

    from cine_pipeline.schemas import DubVoiceMode, PipelineJobConfig, QualityPreset

    work_dir = tmp_path / "work"
    runner = CliRunner()

    # 1. --preset cinema sets deep_cast_anchoring, video cleanup & stabilize, voice_bank
    res_cin = runner.invoke(
        cli.app,
        [
            "run",
            "movie.mkv",
            "--work-dir",
            str(work_dir),
            "--job-id",
            "cli_cinema",
            "--preset",
            "cinema",
            "--no-video-stabilize",
            "--dry-run",
        ],
    )
    assert res_cin.exit_code == 0, res_cin.output
    cfg_cin = PipelineJobConfig.model_validate_json(
        (work_dir / "cli_cinema" / "job_config.json").read_text(encoding="utf-8")
    )
    assert cfg_cin.quality_preset == QualityPreset.CINEMA
    assert cfg_cin.deep_cast_anchoring is True
    assert cfg_cin.enable_video_cleanup is True
    assert cfg_cin.enable_video_stabilize is False  # explicit CLI flag wins
    assert cfg_cin.dub_voice_mode == DubVoiceMode.VOICE_BANK

    # 2. --preset fast uses fast audio mode, retries=0, and preserves explicit --dub-mode voice_bank
    res_fast = runner.invoke(
        cli.app,
        [
            "run",
            "movie.mkv",
            "--work-dir",
            str(work_dir),
            "--job-id",
            "cli_fast",
            "--preset",
            "fast",
            "--dub-mode",
            "voice_bank",
            "--dry-run",
        ],
    )
    assert res_fast.exit_code == 0, res_fast.output
    cfg_fast = PipelineJobConfig.model_validate_json(
        (work_dir / "cli_fast" / "job_config.json").read_text(encoding="utf-8")
    )
    assert cfg_fast.quality_preset == QualityPreset.FAST
    assert cfg_fast.audio_cleanup_mode == "fast"
    assert cfg_fast.max_llm_length_retries == 0
    assert cfg_fast.dub_voice_mode == DubVoiceMode.VOICE_BANK
