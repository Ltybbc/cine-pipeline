"""Local model weights prefetch catalog and runner for cine-pipeline."""

from __future__ import annotations

import importlib
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel

from cine_pipeline.config import AppSettings
from cine_pipeline.http_client import make_http_client
from cine_pipeline.providers.audio_separator import resolve_audio_separator_model_filename
from cine_pipeline.providers.tts import resolve_f5_hf_subpaths
from cine_pipeline.schemas import ModelsProfileConfig, StageProviderConfig
from cine_pipeline.secrets_store import SecretsStore

PrefetchStatus = Literal["planned", "ok", "warn", "skipped", "failed"]

STAGE_ORDER: tuple[str, ...] = (
    "audio_crowd",
    "audio_vocals",
    "audio_dereverb",
    "asr_primary",
    "asr_arbiter",
    "diarization",
    "gender_classifier",
    "voiceprint",
    "face_recognition",
    "accentizer",
    "tts",
    "llm",
)

STAGE_GROUPS: dict[str, tuple[str, ...]] = {
    "audio": ("audio_crowd", "audio_vocals", "audio_dereverb"),
    "asr": ("asr_primary", "asr_arbiter"),
    "diarize": ("diarization",),
    "gender": ("gender_classifier",),
    "embeddings": ("voiceprint", "face_recognition"),
    "tts": ("accentizer", "tts"),
    "llm": ("llm",),
}

_STAGE_TO_GROUP: dict[str, str] = {
    stage: group for group, members in STAGE_GROUPS.items() for stage in members
}


class PrefetchItem(BaseModel):
    """Single model weight or runtime artifact in the prefetch plan."""

    stage_key: str
    group: str
    provider_id: str
    model_name: str
    target: str
    gated: bool = False
    hint: str = ""


class PrefetchStepResult(BaseModel):
    """Execution or dry-run outcome for a single prefetch item."""

    stage_key: str
    provider_id: str
    model_name: str
    target: str
    status: PrefetchStatus
    detail: str


def _sanitize_detail(text: str, secret_value: str | None) -> str:
    if secret_value and secret_value in text:
        return text.replace(secret_value, "[REDACTED]")
    return text


def resolve_selected_stages(stages: Sequence[str] | None) -> list[str]:
    """Expand stage keys and group aliases into an ordered, deduplicated stage list."""
    if not stages:
        return list(STAGE_ORDER)

    selected: set[str] = set()
    for raw in stages:
        token = raw.strip().lower()
        if not token:
            continue
        if token in STAGE_ORDER:
            selected.add(token)
        elif token in STAGE_GROUPS:
            selected.update(STAGE_GROUPS[token])
        else:
            valid = ", ".join((*STAGE_ORDER, *sorted(STAGE_GROUPS)))
            raise ValueError(f"Unknown prefetch stage or group '{raw}'. Valid options: {valid}")

    return [key for key in STAGE_ORDER if key in selected]


def _target_for_stage(stage_key: str, cfg: StageProviderConfig, models_dir: Path) -> str:
    if stage_key in ("audio_crowd", "audio_vocals", "audio_dereverb"):
        return (models_dir / "audio_separator").as_posix()
    if stage_key == "asr_primary":
        return (models_dir / "faster_whisper").as_posix()
    if stage_key == "gender_classifier":
        return (models_dir / "gender_onnx").as_posix()
    if stage_key == "face_recognition":
        return (models_dir / "insightface").as_posix()
    if stage_key == "accentizer":
        return (models_dir / "ruaccent").as_posix()
    if stage_key == "tts":
        return (models_dir / "f5_tts").as_posix()
    if stage_key == "llm":
        return cfg.api_base_url or "http://127.0.0.1:11434/v1"
    if stage_key == "diarization" and cfg.provider_id == "diarizen":
        return (models_dir / "diarizen").as_posix()
    hf_home = os.environ.get("HF_HOME", "").strip()
    cache_root = (Path(hf_home) if hf_home else Path.home() / ".cache" / "huggingface").as_posix()
    return f"{cache_root} ({cfg.model_name})"


def build_prefetch_plan(
    profile: ModelsProfileConfig,
    models_dir: Path,
    stages: Sequence[str] | None = None,
) -> list[PrefetchItem]:
    """Build an ordered list of `PrefetchItem` entries from *profile*."""
    selected = resolve_selected_stages(stages)
    all_cfgs = profile.all_stages()
    items: list[PrefetchItem] = []

    for key in selected:
        cfg = all_cfgs[key]
        gated = cfg.provider_id == "pyannote"
        hint = ""
        if key == "llm":
            hint = f"ollama pull {cfg.model_name}"
        elif gated:
            hint = "Optional HF_TOKEN required for gated HuggingFace weights"

        items.append(
            PrefetchItem(
                stage_key=key,
                group=_STAGE_TO_GROUP[key],
                provider_id=cfg.provider_id,
                model_name=cfg.model_name,
                target=_target_for_stage(key, cfg, models_dir),
                gated=gated,
                hint=hint,
            )
        )
    return items


def _ollama_tags_url(cfg: StageProviderConfig, settings: AppSettings | None) -> str:
    if cfg.api_base_url:
        base = cfg.api_base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return f"{base}/api/tags"
    if settings is not None:
        return settings.ollama_tags_url
    return "http://127.0.0.1:11434/api/tags"


def _probe_ollama(tags_url: str, expected_model: str) -> tuple[bool, str]:
    try:
        with make_http_client(tags_url, timeout=2.5) as client:
            resp = client.get(tags_url)
    except httpx.HTTPError as exc:
        return (
            False,
            f"Ollama unreachable at {tags_url} ({type(exc).__name__}); "
            f"run: ollama pull {expected_model}",
        )

    if resp.status_code != 200:
        return (
            False,
            f"Ollama HTTP {resp.status_code} at {tags_url}; run: ollama pull {expected_model}",
        )

    try:
        payload = resp.json()
    except ValueError:
        return (False, f"Invalid JSON from Ollama at {tags_url}; run: ollama pull {expected_model}")

    models_raw = payload.get("models", []) if isinstance(payload, dict) else []
    names = [
        item["name"]
        for item in models_raw
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    ]
    if expected_model in names or any(name.startswith(f"{expected_model}:") for name in names):
        return (True, f"Ollama model '{expected_model}' ready")
    return (
        False,
        f"Ollama online, model '{expected_model}' missing; run: ollama pull {expected_model}",
    )


def _prefetch_audio_separator(cfg: StageProviderConfig, models_dir: Path) -> str:
    mod = importlib.import_module("audio_separator.separator")
    separator_cls: Any = mod.Separator
    target_dir = models_dir / "audio_separator"
    target_dir.mkdir(parents=True, exist_ok=True)
    model_filename = resolve_audio_separator_model_filename(cfg.model_name, target_dir)
    separator = separator_cls(
        log_level=logging.WARNING,
        model_file_dir=str(target_dir),
    )
    download_fn = getattr(separator, "download_model_files", None)
    if callable(download_fn):
        download_fn(model_filename)
    else:
        separator.load_model(model_filename=model_filename)
    return f"Downloaded {model_filename} to {target_dir.as_posix()}"


def _prefetch_faster_whisper(cfg: StageProviderConfig, models_dir: Path) -> str:
    fw_mod = importlib.import_module("faster_whisper")
    target_dir = models_dir / "faster_whisper"
    target_dir.mkdir(parents=True, exist_ok=True)
    download_fn = getattr(fw_mod, "download_model", None)
    if callable(download_fn):
        download_fn(cfg.model_name, cache_dir=str(target_dir))
    else:
        fw_mod.WhisperModel(
            cfg.model_name,
            device="cpu",
            compute_type="int8",
            download_root=str(target_dir),
        )
    return f"Downloaded {cfg.model_name} to {target_dir.as_posix()}"


def _prefetch_onnx_asr(cfg: StageProviderConfig) -> str:
    onnx_mod = importlib.import_module("onnx_asr")
    onnx_mod.load_model(cfg.model_name)
    return f"Cached {cfg.model_name}"


def _prefetch_diarizen(
    cfg: StageProviderConfig,
    models_dir: Path,
    hf_token: str | None,
) -> str:
    hub_mod = importlib.import_module("huggingface_hub")
    target_dir = models_dir / "diarizen"
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_fn = getattr(hub_mod, "snapshot_download", None)
    if callable(snapshot_fn):
        snapshot_fn(
            repo_id=cfg.model_name,
            local_dir=str(target_dir),
            token=hf_token,
        )
    else:
        hub_mod.hf_hub_download(
            repo_id=cfg.model_name,
            filename="config.yaml",
            local_dir=str(target_dir),
            token=hf_token,
        )
    dl_fn = getattr(hub_mod, "hf_hub_download", None)
    if callable(dl_fn):
        wespeaker_dir = target_dir / "wespeaker"
        wespeaker_dir.mkdir(parents=True, exist_ok=True)
        dl_fn(
            repo_id="pyannote/wespeaker-voxceleb-resnet34-LM",
            filename="pytorch_model.bin",
            local_dir=str(wespeaker_dir),
            token=hf_token,
        )
    return f"Cached {cfg.model_name} to {target_dir.as_posix()}"


def _prefetch_pyannote(stage_key: str, cfg: StageProviderConfig, hf_token: str) -> str:
    pyannote_mod = importlib.import_module("pyannote.audio")
    if stage_key == "diarization":
        pyannote_mod.Pipeline.from_pretrained(cfg.model_name, token=hf_token)
    else:
        pyannote_mod.Model.from_pretrained(cfg.model_name, token=hf_token)
    return f"Cached gated model {cfg.model_name}"


def _prefetch_gender_onnx(
    cfg: StageProviderConfig,
    models_dir: Path,
    hf_token: str | None,
) -> str:
    hub_mod = importlib.import_module("huggingface_hub")
    target_dir = models_dir / "gender_onnx"
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_fn = getattr(hub_mod, "snapshot_download", None)
    if callable(snapshot_fn):
        snapshot_fn(
            repo_id=cfg.model_name,
            local_dir=str(target_dir),
            allow_patterns=[
                "config.json",
                "preprocessor_config.json",
                "onnx/model.onnx",
            ],
            token=hf_token,
        )
    else:
        for fname in ("onnx/model.onnx", "config.json"):
            try:
                hub_mod.hf_hub_download(
                    repo_id=cfg.model_name,
                    filename=fname,
                    local_dir=str(target_dir),
                    token=hf_token,
                )
            except Exception:
                if fname == "onnx/model.onnx":
                    hub_mod.hf_hub_download(
                        repo_id=cfg.model_name,
                        filename="model.onnx",
                        local_dir=str(target_dir),
                        token=hf_token,
                    )
    return f"Cached {cfg.model_name} to {target_dir.as_posix()}"


def _prefetch_insightface(cfg: StageProviderConfig, models_dir: Path) -> str:
    app_mod = importlib.import_module("insightface.app")
    root_dir = models_dir / "insightface"
    root_dir.mkdir(parents=True, exist_ok=True)
    face_app = app_mod.FaceAnalysis(
        name=cfg.model_name,
        root=str(root_dir),
        providers=["CPUExecutionProvider"],
    )
    face_app.prepare(ctx_id=-1, det_thresh=0.5, det_size=(640, 640))
    return f"Downloaded {cfg.model_name} to {root_dir.as_posix()}"


def _prefetch_ruaccent(cfg: StageProviderConfig, models_dir: Path) -> str:
    ruaccent_mod = importlib.import_module("ruaccent")
    target_dir = models_dir / "ruaccent"
    target_dir.mkdir(parents=True, exist_ok=True)
    instance = ruaccent_mod.RUAccent()
    instance.load(
        omograph_model_size=cfg.model_name or "turbo3.1",
        use_dictionary=True,
        device="CPU",
        workdir=str(target_dir),
    )
    return f"Cached RUAccent ({cfg.model_name}) to {target_dir.as_posix()}"


def _prefetch_f5_tts(cfg: StageProviderConfig, models_dir: Path, hf_token: str | None) -> str:
    hub_mod = importlib.import_module("huggingface_hub")
    cache_dir = models_dir / "f5_tts"
    cache_dir.mkdir(parents=True, exist_ok=True)
    _arch, ckpt_subpath, vocab_subpath = resolve_f5_hf_subpaths(cfg.model_name, cfg.extra_params)
    hub_mod.hf_hub_download(
        repo_id=cfg.model_name,
        filename=ckpt_subpath,
        cache_dir=str(cache_dir),
        token=hf_token,
    )
    hub_mod.hf_hub_download(
        repo_id=cfg.model_name,
        filename=vocab_subpath,
        cache_dir=str(cache_dir),
        token=hf_token,
    )
    return f"Cached {cfg.model_name} ({ckpt_subpath}, {vocab_subpath}) to {cache_dir.as_posix()}"


def run_prefetch(
    profile: ModelsProfileConfig,
    *,
    models_dir: Path,
    secrets: SecretsStore,
    settings: AppSettings | None = None,
    stages: Sequence[str] | None = None,
    dry_run: bool = False,
) -> list[PrefetchStepResult]:
    """Execute (or dry-run) local model prefetch for *profile*."""
    plan = build_prefetch_plan(profile, models_dir, stages=stages)
    all_cfgs = profile.all_stages()
    hf_token = secrets.get("HF_TOKEN")
    if hf_token is None and settings is not None and settings.hf_token is not None:
        hf_token = settings.hf_token.get_secret_value()
    results: list[PrefetchStepResult] = []

    for item in plan:
        cfg = all_cfgs[item.stage_key]
        if dry_run:
            if item.gated and not hf_token:
                detail = (
                    "PLAN: gated pyannote model; HF_TOKEN unset "
                    "(will emit WARN and skip unless HF_TOKEN is set)"
                )
            elif item.gated:
                detail = "PLAN: gated pyannote model (HF_TOKEN configured, masked)"
            elif item.stage_key == "llm":
                detail = f"PLAN: verify Ollama & run `ollama pull {item.model_name}`"
            else:
                detail = f"PLAN: download {item.model_name} -> {item.target}"
            results.append(
                PrefetchStepResult(
                    stage_key=item.stage_key,
                    provider_id=item.provider_id,
                    model_name=item.model_name,
                    target=item.target,
                    status="planned",
                    detail=detail,
                )
            )
            continue

        if item.stage_key == "llm":
            tags_url = _ollama_tags_url(cfg, settings)
            ok, msg = _probe_ollama(tags_url, item.model_name)
            results.append(
                PrefetchStepResult(
                    stage_key=item.stage_key,
                    provider_id=item.provider_id,
                    model_name=item.model_name,
                    target=tags_url,
                    status="ok" if ok else "warn",
                    detail=msg,
                )
            )
            continue

        if item.gated and not hf_token:
            results.append(
                PrefetchStepResult(
                    stage_key=item.stage_key,
                    provider_id=item.provider_id,
                    model_name=item.model_name,
                    target=item.target,
                    status="warn",
                    detail=(
                        "HF_TOKEN not set; skipping gated pyannote model "
                        "(continuing remaining downloads)"
                    ),
                )
            )
            continue

        try:
            if item.stage_key in ("audio_crowd", "audio_vocals", "audio_dereverb"):
                msg = _prefetch_audio_separator(cfg, models_dir)
            elif item.stage_key == "asr_primary":
                msg = _prefetch_faster_whisper(cfg, models_dir)
            elif item.stage_key == "asr_arbiter":
                msg = _prefetch_onnx_asr(cfg)
            elif item.stage_key == "diarization" and cfg.provider_id == "diarizen":
                msg = _prefetch_diarizen(cfg, models_dir, hf_token)
            elif item.stage_key in ("diarization", "voiceprint"):
                assert hf_token is not None
                msg = _prefetch_pyannote(item.stage_key, cfg, hf_token)
            elif item.stage_key == "gender_classifier":
                msg = _prefetch_gender_onnx(cfg, models_dir, hf_token)
            elif item.stage_key == "face_recognition":
                msg = _prefetch_insightface(cfg, models_dir)
            elif item.stage_key == "accentizer":
                msg = _prefetch_ruaccent(cfg, models_dir)
            elif item.stage_key == "tts":
                msg = _prefetch_f5_tts(cfg, models_dir, hf_token)
            else:
                msg = f"No prefetch handler for {item.stage_key}"
            results.append(
                PrefetchStepResult(
                    stage_key=item.stage_key,
                    provider_id=item.provider_id,
                    model_name=item.model_name,
                    target=item.target,
                    status="ok",
                    detail=_sanitize_detail(msg, hf_token),
                )
            )
        except ImportError as exc:
            results.append(
                PrefetchStepResult(
                    stage_key=item.stage_key,
                    provider_id=item.provider_id,
                    model_name=item.model_name,
                    target=item.target,
                    status="failed",
                    detail=f"Missing ML dependency ({exc.name}); run `uv sync --extra ml`",
                )
            )
        except Exception as exc:
            clean_err = _sanitize_detail(str(exc), hf_token)
            results.append(
                PrefetchStepResult(
                    stage_key=item.stage_key,
                    provider_id=item.provider_id,
                    model_name=item.model_name,
                    target=item.target,
                    status="failed",
                    detail=f"{type(exc).__name__}: {clean_err}",
                )
            )

    return results
