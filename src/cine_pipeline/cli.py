"""Typer CLI for cine-pipeline: doctor, make-fixture, run, resume, ui."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer
import uvicorn
from fastapi import FastAPI
from rich.console import Console
from rich.table import Table

from cine_pipeline import __version__
from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.config import AppSettings, apply_env_llm_priority, get_settings
from cine_pipeline.eval_bench import run_eval_benchmark
from cine_pipeline.http_client import make_http_client
from cine_pipeline.io_utils import atomic_write_text
from cine_pipeline.prefetch import run_prefetch
from cine_pipeline.providers.base import patch_torchaudio_soundfile_fallback
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.schemas import (
    DubVoiceMode,
    PipelineJobConfig,
    PipelineStage,
    QualityPreset,
    SubtitleSource,
    TranscriptRawResult,
    VoiceEntryType,
)
from cine_pipeline.secrets_store import SecretsStore
from cine_pipeline.stages import (
    run_s01_extract,
    run_s02_audio_stems,
    run_s03_asr_diarize,
    run_s03b_sub_sync,
    run_s04_llm_translate,
    run_s04b_subtitles,
    run_s04c_voice_match,
    run_s05_tts_dub,
    run_s06_mix_video,
)
from cine_pipeline.state import StateStore
from cine_pipeline.voice_bank import VoiceBankStore, extract_voice_bank_entry

app = typer.Typer(
    name="cine-pipeline",
    help="Local-first automated media dubbing, subtitle, and cleanup pipeline.",
    no_args_is_help=True,
)
voice_bank_app = typer.Typer(
    name="voice-bank",
    help="Manage local voice bank entries, reference extraction, and ZIP packs.",
    no_args_is_help=True,
)
app.add_typer(voice_bank_app, name="voice-bank")
console = Console()


@app.callback()
def _cli_startup() -> None:
    """Apply runtime compatibility patches on CLI startup."""
    patch_torchaudio_soundfile_fallback()


def check_ffmpeg() -> tuple[str, str]:
    """Check ffmpeg availability, vidstab filters, and NVENC encoders."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        return ("FAIL", "ffmpeg not found in PATH")

    try:
        ver_proc = subprocess.run(
            [ffmpeg_bin, "-version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=5,
        )
        filters_proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=5,
        )
        encoders_proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return ("FAIL", f"ffmpeg probe failed: {type(exc).__name__}")

    first_line = ver_proc.stdout.splitlines()[0] if ver_proc.stdout else "ffmpeg"
    filters_out = filters_proc.stdout
    encoders_out = encoders_proc.stdout

    has_vidstab = "vidstabdetect" in filters_out and "vidstabtransform" in filters_out
    has_nvenc = "h264_nvenc" in encoders_out or "hevc_nvenc" in encoders_out

    details = [
        first_line,
        f"vidstab={'yes' if has_vidstab else 'no'}",
        f"nvenc={'yes' if has_nvenc else 'no'}",
    ]
    if not has_vidstab or not has_nvenc:
        return ("WARN", "; ".join(details))
    return ("OK", "; ".join(details))


def check_cuda() -> tuple[str, str]:
    """Check CUDA GPU availability via nvidia-smi (and torch if installed)."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
                timeout=5,
            )
            gpus = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            if gpus:
                return ("OK", f"CUDA GPU: {', '.join(gpus)}")
        except (OSError, subprocess.SubprocessError):
            pass

    try:
        import importlib

        torch = importlib.import_module("torch")
        if bool(torch.cuda.is_available()):
            return ("OK", "CUDA available via torch")
    except Exception:
        pass

    return ("WARN", "CUDA GPU not detected (CPU mode available for tests/dev)")


def check_ollama(tags_url: str, expected_model: str) -> tuple[str, str]:
    """Probe local Ollama `/api/tags` endpoint and verify *expected_model* is present."""
    try:
        with make_http_client(tags_url, timeout=2.5) as client:
            resp = client.get(tags_url)
    except httpx.HTTPError as exc:
        return ("WARN", f"Ollama unreachable at {tags_url}: {type(exc).__name__}")

    if resp.status_code != 200:
        return ("WARN", f"Ollama returned HTTP {resp.status_code} at {tags_url}")

    try:
        payload = resp.json()
    except ValueError:
        return ("WARN", f"Ollama returned invalid JSON at {tags_url}")

    models_raw = payload.get("models", []) if isinstance(payload, dict) else []
    names: list[str] = []
    for item in models_raw:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            names.append(item["name"])

    if expected_model in names or any(name.startswith(f"{expected_model}:") for name in names):
        return ("OK", f"Ollama online ({len(names)} models; '{expected_model}' ready)")
    return (
        "WARN",
        f"Ollama online at {tags_url}, but model '{expected_model}' not found",
    )


def check_hf_token(settings: AppSettings, secrets: SecretsStore) -> tuple[str, str]:
    """Check optional HF_TOKEN presence; missing token is strictly a WARN."""
    token = secrets.get("HF_TOKEN")
    if token is None and settings.hf_token is not None:
        raw = settings.hf_token.get_secret_value().strip()
        token = raw if raw else None

    if token:
        return ("OK", "HF_TOKEN configured (masked)")
    return (
        "WARN",
        "HF_TOKEN not set (optional; needed only for gated pyannote diarization model)",
    )


@app.command()
def doctor(
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Treat warnings (CUDA/Ollama/HF_TOKEN) as fatal."),
    ] = False,
) -> None:
    """Verify local runtime environment (ffmpeg, CUDA, Ollama, optional HF_TOKEN)."""
    settings = get_settings()
    secrets = SecretsStore(
        settings.work_dir / ".secrets.json",
        env_fallbacks=settings.secret_fallbacks(),
    )

    checks: list[tuple[str, str, str]] = [
        ("ffmpeg", *check_ffmpeg()),
        ("cuda", *check_cuda()),
        ("ollama", *check_ollama(settings.ollama_tags_url, settings.local_llm_model)),
        ("hf_token", *check_hf_token(settings, secrets)),
    ]

    table = Table(title=f"cine-pipeline doctor (v{__version__})")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Details")

    has_fail = False
    has_warn = False
    for name, status, detail in checks:
        if status == "FAIL":
            has_fail = True
            style = "red"
        elif status == "WARN":
            has_warn = True
            style = "yellow"
        else:
            style = "green"
        table.add_row(name, f"[{style}]{status}[/{style}]", detail)

    console.print(table)
    if has_fail or (strict and has_warn):
        raise typer.Exit(code=1)


@app.command("make-fixture")
def make_fixture(
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output MP4 path."),
    ] = None,
    duration: Annotated[
        int,
        typer.Option("--duration", "-d", min=1, max=600, help="Duration in seconds."),
    ] = 90,
) -> None:
    """Generate a synthetic noisy 90s test video fixture using FFmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        console.print("[red]ffmpeg not found in PATH[/red]")
        raise typer.Exit(code=1)

    target = output if output is not None else Path("work/fixtures/noisy_90s.mp4")
    target.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=1280x720:rate=24:duration={duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:duration={duration}",
        "-f",
        "lavfi",
        "-i",
        f"anoisesrc=color=pink:amplitude=0.15:sample_rate=48000:duration={duration}",
        "-filter_complex",
        "[1:a]volume=0.4[v1];[2:a]volume=0.3[v2];[v1][v2]amix=inputs=2:duration=shortest[aout]",
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(target),
    ]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.SubprocessError as exc:
        console.print(f"[red]Failed to generate fixture: {type(exc).__name__}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]Fixture created:[/green] {target.as_posix()} ({duration}s)")


def _execute_pipeline_stages(
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    settings: AppSettings,
    state: StateStore,
    logger: BlindLogger,
) -> None:
    """Execute implemented pipeline stages (S01 -> S02 -> S03/S03b -> S04 -> S05 -> S06)."""
    patch_torchaudio_soundfile_fallback()
    secrets = SecretsStore(
        Path(job_cfg.work_dir) / ".secrets.json",
        env_fallbacks=settings.secret_fallbacks(),
    )
    registry = ProviderRegistry(
        job_cfg.models,
        models_dir=settings.models_dir,
        secrets=secrets,
    )
    try:
        probe = run_s01_extract(job_cfg, job_dir, state, logger)
        stems = run_s02_audio_stems(job_cfg, job_dir, probe, registry, state, logger)

        has_external_sub = bool(job_cfg.external_subtitle_path)
        has_embedded_sub = job_cfg.enable_subtitles_extract and (
            probe.extracted_subtitle_path is not None
        )

        use_sub_sync = False
        if job_cfg.enable_sub_sync:
            if job_cfg.subtitle_source == SubtitleSource.EXTERNAL_FILE:
                use_sub_sync = True
            elif job_cfg.subtitle_source == SubtitleSource.INTERNAL_EMBEDDED:
                use_sub_sync = job_cfg.enable_subtitles_extract
            elif job_cfg.subtitle_source == SubtitleSource.AUTO:
                use_sub_sync = has_external_sub or has_embedded_sub

        transcript: TranscriptRawResult | None = None
        if use_sub_sync:
            transcript = run_s03b_sub_sync(job_cfg, job_dir, probe, registry, state, logger)
        elif job_cfg.enable_asr_diarize:
            transcript = run_s03_asr_diarize(job_cfg, job_dir, stems, registry, state, logger)

        if transcript is None:
            raw_path = job_dir / "transcript_raw.json"
            if raw_path.exists():
                transcript = TranscriptRawResult.model_validate_json(
                    raw_path.read_text(encoding="utf-8")
                )

        if job_cfg.enable_translation and transcript is not None:
            run_s04_llm_translate(job_cfg, job_dir, transcript, registry, state, logger)

        if (
            (job_cfg.export_srt or job_cfg.export_ass)
            and (job_dir / "translated_lines.json").exists()
        ):
            run_s04b_subtitles(job_cfg, job_dir, None, state, logger)

        if (
            job_cfg.enable_tts_dub
            and job_cfg.dub_voice_mode == DubVoiceMode.VOICE_BANK
            and transcript is not None
        ):
            run_s04c_voice_match(job_cfg, job_dir, transcript, registry, state, logger)

        if job_cfg.enable_tts_dub and (job_dir / "translated_lines.json").exists():
            run_s05_tts_dub(job_cfg, job_dir, stems, registry, state, logger)

        if job_cfg.enable_mux_mkv and Path(job_cfg.input_video).exists():
            run_s06_mix_video(job_cfg, job_dir, probe, stems, state, logger)
    except Exception as exc:
        if registry.is_cuda_oom(exc):
            registry.handle_cuda_oom()
        raise
    finally:
        registry.unload_all()


@app.command()
def run(
    ctx: typer.Context,
    input_video: Annotated[Path, typer.Argument(help="Path to input video file.")],
    work_dir: Annotated[Path | None, typer.Option("--work-dir")] = None,
    job_id: Annotated[str, typer.Option("--job-id")] = "default",
    config_path: Annotated[Path | None, typer.Option("--config")] = None,
    preset: Annotated[
        QualityPreset | None,
        typer.Option("--preset", help="Quality preset: fast, balanced, or cinema."),
    ] = None,
    blind: Annotated[bool, typer.Option("--blind/--no-blind")] = True,
    dub_mode: Annotated[DubVoiceMode, typer.Option("--dub-mode")] = DubVoiceMode.SOURCE_CLONE,
    subtitle_source: Annotated[
        SubtitleSource, typer.Option("--subtitle-source")
    ] = SubtitleSource.AUTO,
    source_lang: Annotated[str, typer.Option("--source-lang")] = "en",
    target_lang: Annotated[str, typer.Option("--target-lang")] = "ru",
    deep_cast_anchoring: Annotated[
        bool, typer.Option("--deep-cast-anchoring/--no-deep-cast-anchoring")
    ] = False,
    mix_orig_vocals: Annotated[
        bool, typer.Option("--mix-orig-vocals/--no-mix-orig-vocals")
    ] = False,
    audio_cleanup: Annotated[
        bool, typer.Option("--audio-cleanup/--no-audio-cleanup")
    ] = True,
    video_cleanup: Annotated[
        bool, typer.Option("--video-cleanup/--no-video-cleanup")
    ] = True,
    video_stabilize: Annotated[
        bool, typer.Option("--video-stabilize/--no-video-stabilize")
    ] = False,
    auto_crop: Annotated[
        bool, typer.Option("--auto-crop/--no-auto-crop")
    ] = False,
    max_llm_retries: Annotated[
        int, typer.Option("--max-llm-retries", min=0, max=1)
    ] = 1,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Initialize workspace and config without running stages."),
    ] = False,
) -> None:
    """Initialize and run the local-first pipeline job."""
    settings = get_settings()
    resolved_work = work_dir if work_dir is not None else settings.work_dir

    if preset == QualityPreset.CUSTOM:
        console.print("[red]Invalid --preset 'custom'. Choose fast, balanced, or cinema.[/red]")
        raise typer.Exit(code=1)

    if config_path is not None:
        job_cfg = PipelineJobConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
        effective_models = apply_env_llm_priority(job_cfg.models, settings)
        if effective_models != job_cfg.models:
            job_cfg = job_cfg.model_copy(update={"models": effective_models})
    elif preset is not None:
        job_kwargs: dict[str, Any] = {
            "job_id": job_id,
            "input_video": str(input_video),
            "work_dir": str(resolved_work),
            "voice_bank_dir": str(settings.voice_bank_dir),
            "quality_preset": preset,
            "subtitle_source": subtitle_source,
            "source_language": source_lang,
            "target_language": target_lang,
            "blind_mode": blind,
            "models": settings.default_models_profile(),
        }
        cli_overrides: list[tuple[str, str, Any]] = [
            ("dub_mode", "dub_voice_mode", dub_mode),
            ("deep_cast_anchoring", "deep_cast_anchoring", deep_cast_anchoring),
            ("mix_orig_vocals", "mix_orig_vocals", mix_orig_vocals),
            ("audio_cleanup", "enable_audio_cleanup", audio_cleanup),
            ("video_cleanup", "enable_video_cleanup", video_cleanup),
            ("video_stabilize", "enable_video_stabilize", video_stabilize),
            ("auto_crop", "enable_auto_crop_screen", auto_crop),
            ("max_llm_retries", "max_llm_length_retries", max_llm_retries),
        ]
        for param_name, cfg_field, val in cli_overrides:
            param_src = ctx.get_parameter_source(param_name)
            if param_src is not None and param_src.name == "COMMANDLINE":
                job_kwargs[cfg_field] = val
        job_cfg = PipelineJobConfig.model_validate(job_kwargs)
    else:
        job_cfg = PipelineJobConfig(
            job_id=job_id,
            input_video=str(input_video),
            work_dir=str(resolved_work),
            voice_bank_dir=str(settings.voice_bank_dir),
            dub_voice_mode=dub_mode,
            subtitle_source=subtitle_source,
            source_language=source_lang,
            target_language=target_lang,
            deep_cast_anchoring=deep_cast_anchoring,
            mix_orig_vocals=mix_orig_vocals,
            enable_audio_cleanup=audio_cleanup,
            enable_video_cleanup=video_cleanup,
            enable_video_stabilize=video_stabilize,
            enable_auto_crop_screen=auto_crop,
            max_llm_length_retries=max_llm_retries,
            blind_mode=blind,
            models=settings.default_models_profile(),
        )

    if not dry_run and not Path(job_cfg.input_video).exists():
        console.print("[red]Input media file does not exist.[/red]")
        raise typer.Exit(code=1)

    job_dir = Path(job_cfg.work_dir) / job_cfg.job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "job_config.json").write_text(
        job_cfg.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )

    logger = BlindLogger(
        job_id=job_cfg.job_id,
        blind_mode=job_cfg.blind_mode,
        log_path=job_dir / "pipeline.log",
    )
    with StateStore(job_dir / "state.db") as store:
        logger.restore_from_state(store)
        progress = store.get_progress([stage.value for stage in PipelineStage])
        logger.log_event(
            "job_initialized",
            metrics={
                "pending_stages": len(progress["pending_stages"]),
                "cloud_keys_required": job_cfg.models.requires_any_cloud_api_key(),
            },
        )
        try:
            if not dry_run:
                _execute_pipeline_stages(job_cfg, job_dir, settings, store, logger)
        except Exception as exc:
            console.print(f"[red]Pipeline failed:[/red] {type(exc).__name__}")
            raise typer.Exit(code=1) from exc
        finally:
            logger.write_health_report(job_dir / "health_report.json")


@app.command()
def resume(
    job_dir: Annotated[Path, typer.Argument(help="Path to existing job directory.")],
    execute: Annotated[
        bool,
        typer.Option("--execute", help="Resume and execute remaining pipeline stages."),
    ] = False,
) -> None:
    """Inspect or resume an existing pipeline job from `state.db`."""
    db_path = job_dir / "state.db"
    if not db_path.exists():
        console.print(f"[red]State database not found:[/red] {db_path.as_posix()}")
        raise typer.Exit(code=1)

    if execute:
        cfg_path = job_dir / "job_config.json"
        if not cfg_path.exists():
            console.print(f"[red]Job config not found:[/red] {cfg_path.as_posix()}")
            raise typer.Exit(code=1)
        settings = get_settings()
        job_cfg = PipelineJobConfig.model_validate_json(cfg_path.read_text(encoding="utf-8"))
        effective_models = apply_env_llm_priority(job_cfg.models, settings)
        if effective_models != job_cfg.models:
            job_cfg = job_cfg.model_copy(update={"models": effective_models})
            atomic_write_text(cfg_path, job_cfg.model_dump_json(indent=2) + "\n")
        logger = BlindLogger(
            job_id=job_cfg.job_id,
            blind_mode=job_cfg.blind_mode,
            log_path=job_dir / "pipeline.log",
        )
        with StateStore(db_path) as store:
            logger.restore_from_state(store)
            try:
                _execute_pipeline_stages(job_cfg, job_dir, settings, store, logger)
            except Exception as exc:
                console.print(f"[red]Pipeline resume failed:[/red] {type(exc).__name__}")
                raise typer.Exit(code=1) from exc
            finally:
                logger.write_health_report(job_dir / "health_report.json")

    with StateStore(db_path) as store:
        progress = store.get_progress([stage.value for stage in PipelineStage])

    console.print(
        f"Job progress: {progress['percent']}% "
        f"({len(progress['completed_stages'])}/{len(PipelineStage)} stages done, "
        f"artifacts={progress['artifacts_count']})"
    )


@app.command()
def prefetch(
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print model download plan without downloading."),
    ] = False,
    stage: Annotated[
        list[str] | None,
        typer.Option(
            "--stage",
            help="Stage key or group (audio, asr, diarize, embeddings, tts, llm).",
        ),
    ] = None,
    models_dir: Annotated[
        Path | None,
        typer.Option("--models-dir", help="Target directory for local model weights."),
    ] = None,
) -> None:
    """Prefetch local model weights for offline / RunPod execution."""
    settings = get_settings()
    resolved_models = models_dir if models_dir is not None else settings.models_dir
    secrets = SecretsStore(
        settings.work_dir / ".secrets.json",
        env_fallbacks=settings.secret_fallbacks(),
    )
    profile = settings.default_models_profile()

    try:
        results = run_prefetch(
            profile,
            models_dir=resolved_models,
            secrets=secrets,
            settings=settings,
            stages=stage,
            dry_run=dry_run,
        )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    title = "cine-pipeline prefetch (DRY RUN)" if dry_run else "cine-pipeline prefetch"
    table = Table(title=title)
    table.add_column("Stage", style="bold")
    table.add_column("Provider")
    table.add_column("Model")
    table.add_column("Target")
    table.add_column("Status")
    table.add_column("Details")

    has_fail = False
    for res in results:
        if res.status == "failed":
            has_fail = True
            style = "red"
        elif res.status == "warn":
            style = "yellow"
        elif res.status == "planned":
            style = "cyan"
        else:
            style = "green"
        table.add_row(
            res.stage_key,
            res.provider_id,
            res.model_name,
            res.target,
            f"[{style}]{res.status.upper()}[/{style}]",
            res.detail,
        )

    console.print(table)
    if has_fail:
        raise typer.Exit(code=1)


@app.command("eval")
def eval_cmd(
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Destination path for numeric eval_report.json."),
    ] = None,
) -> None:
    """Run deterministic CPU quality benchmarks and write `eval_report.json`."""
    settings = get_settings()
    report_path = output if output is not None else settings.work_dir / "eval_report.json"
    report = run_eval_benchmark(output_path=report_path)

    table = Table(title="cine-pipeline eval (CPU Quality Bench)")
    table.add_column("Suite", style="bold")
    table.add_column("Status")
    table.add_column("Key Metrics")

    vm = report.voice_matcher
    rumor_ok = vm.rumor_inclusion_passed and vm.rumor_exclusion_passed
    suites: list[tuple[str, bool, str]] = [
        (
            "ASR Hallucinations",
            report.asr_hallucination.passed,
            f"P={report.asr_hallucination.precision}, R={report.asr_hallucination.recall}, "
            f"F1={report.asr_hallucination.f1}",
        ),
        (
            "Subtitle Sync",
            report.sub_sync.passed,
            f"offset_err={report.sub_sync.offset_err_sec}s, "
            f"fallback={report.sub_sync.fallback_triggered}",
        ),
        (
            "Atempo Clamp [0.9, 1.25]",
            report.atempo_clamp.passed,
            f"cases={report.atempo_clamp.cases_tested}, "
            f"range=[{report.atempo_clamp.min_observed}, {report.atempo_clamp.max_observed}], "
            f"violations={report.atempo_clamp.violations}",
        ),
        (
            "VoiceMatcher 1-to-1",
            vm.passed,
            f"accuracy={vm.accuracy}, face_thresh={vm.face_threshold_passed}, rumor_ok={rumor_ok}",
        ),
    ]
    for name, ok, detail in suites:
        status_str = "[green]PASS[/green]" if ok else "[red]FAIL[/red]"
        table.add_row(name, status_str, detail)

    console.print(table)
    console.print(f"Report saved: {report_path.as_posix()}")
    if not report.passed:
        raise typer.Exit(code=1)


def create_ui_app(settings: AppSettings | None = None) -> FastAPI:
    """Create the FastAPI application serving `/api/v1/` and the 4-tab Russian WebUI."""
    from cine_pipeline.api.app import create_app

    return create_app(settings=settings)


@app.command()
def ui(
    host: Annotated[str | None, typer.Option("--host")] = None,
    port: Annotated[int | None, typer.Option("--port")] = None,
) -> None:
    """Launch the cine-pipeline FastAPI server."""
    settings = get_settings()
    bind_host = host if host is not None else settings.ui_host
    bind_port = port if port is not None else settings.ui_port
    uvicorn.run(create_ui_app(settings=settings), host=bind_host, port=bind_port)


@voice_bank_app.command("list")
def voice_bank_list(
    bank_dir: Annotated[Path | None, typer.Option("--bank-dir")] = None,
    entry_type: Annotated[VoiceEntryType | None, typer.Option("--type")] = None,
    blind: Annotated[bool | None, typer.Option("--blind/--no-blind")] = None,
) -> None:
    """List voice bank entries (redacting names and ref text when blind mode is active)."""
    settings = get_settings()
    resolved_dir = bank_dir if bank_dir is not None else settings.voice_bank_dir
    is_blind = settings.blind_mode if blind is None else blind
    store = VoiceBankStore(resolved_dir)
    entries = store.list_entries(entry_type=entry_type)

    table = Table(title=f"Voice Bank ({len(entries)} entries)")
    table.add_column("ID", style="bold")
    table.add_column("Type")
    table.add_column("Gender")
    table.add_column("Age")
    table.add_column("Rumor")
    table.add_column("Voiceprint")
    table.add_column("FaceEmb")
    if not is_blind:
        table.add_column("Display Name")

    for entry in entries:
        row = [
            entry.id,
            entry.entry_type.value,
            entry.gender,
            entry.age_group,
            "yes" if entry.is_rumor else "no",
            "yes" if entry.en_voiceprint_npy else "no",
            "yes" if entry.face_embedding_npy else "no",
        ]
        if not is_blind:
            row.append(entry.display_name)
        table.add_row(*row)
    console.print(table)


@voice_bank_app.command("export")
def voice_bank_export(
    output_zip: Annotated[Path, typer.Argument(help="Destination ZIP archive path.")],
    bank_dir: Annotated[Path | None, typer.Option("--bank-dir")] = None,
) -> None:
    """Export `manifest.json`, `cast/`, and `archetypes/` as a clean POSIX ZIP archive."""
    settings = get_settings()
    resolved_dir = bank_dir if bank_dir is not None else settings.voice_bank_dir
    store = VoiceBankStore(resolved_dir)
    out = store.export_zip(output_zip)
    console.print(f"[green]Voice bank exported:[/green] {out.as_posix()}")


@voice_bank_app.command("import")
def voice_bank_import(
    zip_path: Annotated[Path, typer.Argument(help="Path to voice bank ZIP archive.")],
    bank_dir: Annotated[Path | None, typer.Option("--bank-dir")] = None,
    merge: Annotated[bool, typer.Option("--merge/--replace")] = True,
) -> None:
    """Validate and import a voice bank ZIP archive safely."""
    settings = get_settings()
    resolved_dir = bank_dir if bank_dir is not None else settings.voice_bank_dir
    store = VoiceBankStore(resolved_dir)
    try:
        manifest = store.import_zip(zip_path, merge=merge)
    except (OSError, ValueError) as exc:
        console.print(f"[red]Import failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]Voice bank imported:[/green] {len(manifest.entries)} entries")


@voice_bank_app.command("extract")
def voice_bank_extract(
    entry_id: Annotated[str, typer.Option("--id", help="Unique voice entry ID.")],
    display_name: Annotated[str, typer.Option("--name", help="Display name for entry.")],
    ru_source: Annotated[Path, typer.Option("--ru-source", help="Russian reference audio/video.")],
    ru_text: Annotated[str, typer.Option("--ru-text", help="Exact Russian transcript of clip.")],
    entry_type: Annotated[VoiceEntryType, typer.Option("--entry-type")] = VoiceEntryType.CAST,
    gender: Annotated[str, typer.Option("--gender")] = "unknown",
    age_group: Annotated[str, typer.Option("--age-group")] = "adult",
    is_rumor: Annotated[bool, typer.Option("--rumor/--no-rumor")] = False,
    start_sec: Annotated[float | None, typer.Option("--start")] = None,
    end_sec: Annotated[float | None, typer.Option("--end")] = None,
    en_source: Annotated[Path | None, typer.Option("--en-source")] = None,
    en_start_sec: Annotated[float | None, typer.Option("--en-start")] = None,
    en_end_sec: Annotated[float | None, typer.Option("--en-end")] = None,
    face_images: Annotated[list[Path] | None, typer.Option("--face-image")] = None,
    bank_dir: Annotated[Path | None, typer.Option("--bank-dir")] = None,
) -> None:
    """Extract reference `ru_ref.wav` and optional `.npy` embeddings into the voice bank."""
    settings = get_settings()
    resolved_dir = bank_dir if bank_dir is not None else settings.voice_bank_dir
    store = VoiceBankStore(resolved_dir)
    secrets = SecretsStore(
        settings.work_dir / ".secrets.json",
        env_fallbacks=settings.secret_fallbacks(),
    )
    registry = ProviderRegistry(
        settings.default_models_profile(),
        models_dir=settings.models_dir,
        secrets=secrets,
    )

    vp_provider = registry.get_voiceprint() if en_source is not None else None
    face_provider = registry.get_face_recognition() if face_images else None
    try:
        entry = extract_voice_bank_entry(
            store=store,
            entry_id=entry_id,
            display_name=display_name,
            ru_source_path=ru_source,
            ru_ref_text=ru_text,
            entry_type=entry_type,
            gender=gender,
            age_group=age_group,
            is_rumor=is_rumor,
            start_sec=start_sec,
            end_sec=end_sec,
            en_source_path=en_source,
            en_start_sec=en_start_sec,
            en_end_sec=en_end_sec,
            voiceprint_provider=vp_provider,
            face_images=face_images,
            face_provider=face_provider,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        console.print(f"[red]Extract failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        if vp_provider is not None:
            vp_provider.unload()
        if face_provider is not None:
            face_provider.unload()

    console.print(
        f"[green]Extracted voice bank entry:[/green] {entry.id} ({entry.entry_type.value})"
    )
