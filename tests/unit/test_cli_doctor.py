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

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    monkeypatch.setattr(cli.httpx, "get", lambda *_args, **_kwargs: FakeResp())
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

    monkeypatch.setattr(cli.httpx, "get", raise_connect)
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
