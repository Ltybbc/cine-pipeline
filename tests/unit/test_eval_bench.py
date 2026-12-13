"""Unit tests for the deterministic CPU quality eval bench and CLI `eval`."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from cine_pipeline.cli import app
from cine_pipeline.eval_bench import EvalReport, run_eval_benchmark


def test_run_eval_benchmark_passes_and_writes_numeric_report(tmp_path: Path) -> None:
    report_path = tmp_path / "eval_report.json"
    report = run_eval_benchmark(output_path=report_path)

    assert report.passed is True
    assert report.asr_hallucination.passed is True
    assert report.asr_hallucination.f1 == 1.0
    assert report.sub_sync.passed is True
    assert report.sub_sync.offset_err_sec <= 0.15
    assert report.sub_sync.fallback_triggered is True
    assert report.atempo_clamp.passed is True
    assert report.atempo_clamp.violations == 0
    assert 0.9 <= report.atempo_clamp.min_observed <= report.atempo_clamp.max_observed <= 1.25
    assert report.voice_matcher.passed is True
    assert report.voice_matcher.accuracy == 1.0

    assert report_path.exists()
    loaded = EvalReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    assert loaded.passed is True


def test_cli_eval_command_generates_report(tmp_path: Path) -> None:
    report_path = tmp_path / "cli_eval_report.json"
    runner = CliRunner()
    res = runner.invoke(app, ["eval", "--output", str(report_path)])
    assert res.exit_code == 0, res.output
    assert report_path.exists()
    assert "PASS" in res.output
