"""Model profile, presets, local weights scanner, secrets, and doctor endpoints."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from cine_pipeline import cli
from cine_pipeline.config import AppSettings
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.schemas import (
    ModelsProfileConfig,
    ProviderMode,
    StageProviderConfig,
    validate_relative_posix_path,
)
from cine_pipeline.secrets_store import SecretsStore, is_secret_file
from cine_pipeline.state import StateStore

_SECRET_KEY_RE = re.compile(r"^[A-Za-z0-9_]{1,64}$")

router = APIRouter(tags=["models"])


class SecretUpdateRequest(BaseModel):
    """Secret value payload for `PUT /api/v1/secrets/{key}`."""

    value: str = Field(min_length=1)


class HealthcheckRequest(BaseModel):
    """Optional stage filter for `POST /api/v1/models/healthcheck`."""

    stages: list[str] | None = None


def models_profile_path(settings: AppSettings) -> Path:
    """Return path to persisted `work/models_profile.json`."""
    return settings.work_dir / "models_profile.json"


def load_saved_models_profile(settings: AppSettings) -> ModelsProfileConfig:
    """Load saved `work/models_profile.json` if present, else return local defaults."""
    path = models_profile_path(settings)
    if path.exists():
        return ModelsProfileConfig.model_validate_json(path.read_text(encoding="utf-8"))
    return settings.default_models_profile()


def save_models_profile(settings: AppSettings, profile: ModelsProfileConfig) -> ModelsProfileConfig:
    """Atomically persist *profile* to `work/models_profile.json`."""
    path = models_profile_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".models_profile.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(profile.model_dump_json(indent=2) + "\n")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return profile


def build_model_presets(settings: AppSettings) -> dict[str, dict[str, Any]]:
    """Return built-in 100% local model presets."""
    default_profile = settings.default_models_profile()
    server_24gb_llm = StageProviderConfig(
        mode=ProviderMode.LOCAL_CUSTOM,
        provider_id="openai_compat",
        api_base_url=settings.local_llm_base_url,
        model_name="qwen3:14b",
        extra_params={"think": False},
    )
    server_24gb_profile = ModelsProfileConfig(
        audio_crowd=default_profile.audio_crowd.model_copy(update={"device": "cuda"}),
        audio_vocals=default_profile.audio_vocals.model_copy(update={"device": "cuda"}),
        audio_dereverb=default_profile.audio_dereverb.model_copy(update={"device": "cuda"}),
        asr_primary=default_profile.asr_primary.model_copy(update={"device": "cuda"}),
        asr_arbiter=default_profile.asr_arbiter.model_copy(update={"device": "cuda"}),
        diarization=default_profile.diarization.model_copy(update={"device": "cuda"}),
        llm=server_24gb_llm,
        face_recognition=default_profile.face_recognition.model_copy(update={"device": "cuda"}),
        voiceprint=default_profile.voiceprint.model_copy(update={"device": "cuda"}),
        accentizer=default_profile.accentizer,
        tts=default_profile.tts.model_copy(update={"device": "cuda"}),
        video_upscale=default_profile.video_upscale,
    )
    misha_legacy_profile = default_profile.model_copy(
        update={
            "tts": default_profile.tts.model_copy(
                update={"model_name": "Misha24-10/F5-TTS_RUSSIAN"}
            )
        }
    )
    return {
        "local_default": {
            "label": "Локальный (по умолчанию)",
            "profile": default_profile.model_dump(mode="json"),
        },
        "local_server_24gb": {
            "label": "Локальный сервер 24 ГБ",
            "profile": server_24gb_profile.model_dump(mode="json"),
        },
        "local_f5_misha_legacy": {
            "label": "Локальный (F5-TTS Misha24-10)",
            "profile": misha_legacy_profile.model_dump(mode="json"),
        },
    }


def get_effective_registry(app_state: Any) -> ProviderRegistry:
    """Return a `ProviderRegistry` synchronized with saved `work/models_profile.json`."""
    settings: AppSettings = app_state.settings
    secrets: SecretsStore = app_state.secrets
    saved_profile = load_saved_models_profile(settings)
    injected_registry: ProviderRegistry | None = getattr(app_state, "custom_registry", None)
    if injected_registry is not None:
        injected_registry.profile = saved_profile
        return injected_registry

    registry = ProviderRegistry(
        saved_profile,
        models_dir=settings.models_dir,
        secrets=secrets,
    )
    app_state.registry = registry
    return registry


@router.get("/models/profile")
def get_models_profile(request: Request) -> dict[str, Any]:
    """Return active/saved `ModelsProfileConfig` and built-in presets."""
    settings: AppSettings = request.app.state.settings
    profile = load_saved_models_profile(settings)
    return {
        "profile": profile.model_dump(mode="json"),
        "presets": build_model_presets(settings),
        "requires_cloud_keys": profile.requires_any_cloud_api_key(),
    }


@router.put("/models/profile")
def put_models_profile(profile: ModelsProfileConfig, request: Request) -> dict[str, Any]:
    """Validate and persist `ModelsProfileConfig` to `work/models_profile.json`."""
    settings: AppSettings = request.app.state.settings
    saved = save_models_profile(settings, profile)
    get_effective_registry(request.app.state)
    return {
        "profile": saved.model_dump(mode="json"),
        "requires_cloud_keys": saved.requires_any_cloud_api_key(),
    }


_EXCLUDED_MODEL_DIRS: frozenset[str] = frozenset({"cache", "ollama"})


@router.get("/models/local-files")
def list_local_model_files(request: Request) -> dict[str, Any]:
    """Scan `models/` recursively (excluding `cache/` and `ollama/`) for relative POSIX paths."""
    settings: AppSettings = request.app.state.settings
    models_root = settings.models_dir
    files: list[dict[str, Any]] = []
    if models_root.exists() and models_root.is_dir():
        resolved_root = models_root.resolve()
        for dirpath, dirnames, filenames in os.walk(resolved_root):
            dirnames[:] = [
                d
                for d in sorted(dirnames)
                if not d.startswith(".") and d not in _EXCLUDED_MODEL_DIRS
            ]
            current_dir = Path(dirpath)
            for fname in sorted(filenames):
                item = current_dir / fname
                if item.is_symlink() or not item.is_file():
                    continue
                if item.name.startswith(".") or item.name.endswith(".tmp") or is_secret_file(item):
                    continue
                resolved_item = item.resolve()
                if not resolved_item.is_relative_to(resolved_root):
                    continue
                rel_posix = resolved_item.relative_to(resolved_root).as_posix()
                validate_relative_posix_path(rel_posix)
                files.append(
                    {
                        "path": rel_posix,
                        "size_bytes": resolved_item.stat().st_size,
                        "ext": resolved_item.suffix.lower(),
                    }
                )
    return {
        "models_dir": models_root.as_posix(),
        "files": files,
    }


@router.post("/models/healthcheck")
def run_models_healthcheck(
    request: Request,
    payload: HealthcheckRequest | None = None,
) -> dict[str, Any]:
    """Run `ProviderRegistry.healthcheck_all()` using the latest saved profile."""
    registry = get_effective_registry(request.app.state)
    stages = payload.stages if payload is not None else None
    raw_results = registry.healthcheck_all(stage_keys=stages)
    results = {
        key: {"ok": bool(ok), "detail": detail} for key, (ok, detail) in raw_results.items()
    }
    return {
        "all_ok": all(item["ok"] for item in results.values()),
        "results": results,
    }


@router.get("/secrets")
def list_secrets_masked(request: Request) -> dict[str, Any]:
    """Return masked secret statuses (`env`, `file`, `unset`) without raw values."""
    secrets: SecretsStore = request.app.state.secrets
    return {"secrets": secrets.list_masked()}


@router.put("/secrets/{key}")
def put_secret(key: str, payload: SecretUpdateRequest, request: Request) -> dict[str, Any]:
    """Persist an optional secret in `work/.secrets.json` and return only masked status."""
    clean_key = key.strip()
    if not _SECRET_KEY_RE.match(clean_key):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid secret key name",
        )
    secrets: SecretsStore = request.app.state.secrets
    try:
        secrets.set(clean_key, payload.value)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {
        "key": clean_key,
        "secret": secrets.list_masked([clean_key])[clean_key],
    }


@router.delete("/secrets/{key}")
def delete_secret(key: str, request: Request) -> dict[str, Any]:
    """Delete an optional secret from `work/.secrets.json`."""
    clean_key = key.strip()
    if not _SECRET_KEY_RE.match(clean_key):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid secret key name",
        )
    secrets: SecretsStore = request.app.state.secrets
    deleted = secrets.delete(clean_key)
    return {
        "key": clean_key,
        "deleted": deleted,
        "secret": secrets.list_masked([clean_key])[clean_key],
    }


@router.get("/system/doctor")
def system_doctor(request: Request) -> dict[str, Any]:
    """Return structured JSON diagnostics for FFmpeg/vidstab/NVENC, CUDA, Ollama, HF_TOKEN."""
    settings: AppSettings = request.app.state.settings
    secrets: SecretsStore = request.app.state.secrets
    profile = load_saved_models_profile(settings)

    ffmpeg_status, ffmpeg_detail = cli.check_ffmpeg()
    cuda_status, cuda_detail = cli.check_cuda()

    llm_cfg = profile.llm
    tags_url = settings.ollama_tags_url
    if llm_cfg.api_base_url:
        base = llm_cfg.api_base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        tags_url = f"{base}/api/tags"
    ollama_status, ollama_detail = cli.check_ollama(tags_url, llm_cfg.model_name)
    hf_status, hf_detail = cli.check_hf_token(settings, secrets)

    # Check SQLite WAL availability and existing job DBs
    wal_mode = "wal"
    jobs_count = 0
    if settings.work_dir.exists():
        for child in settings.work_dir.iterdir():
            if child.is_dir() and (child / "state.db").exists():
                jobs_count += 1
                with StateStore(child / "state.db") as store:
                    wal_mode = store.journal_mode()

    checks: dict[str, dict[str, Any]] = {
        "ffmpeg": {
            "status": ffmpeg_status,
            "detail": ffmpeg_detail,
            "vidstab": "vidstab=yes" in ffmpeg_detail,
            "nvenc": "nvenc=yes" in ffmpeg_detail,
        },
        "cuda": {"status": cuda_status, "detail": cuda_detail},
        "ollama": {"status": ollama_status, "detail": ollama_detail, "model": llm_cfg.model_name},
        "hf_token": {"status": hf_status, "detail": hf_detail},
        "sqlite_wal": {
            "status": "OK" if wal_mode == "wal" else "WARN",
            "journal_mode": wal_mode,
            "jobs_with_state": jobs_count,
        },
    }
    statuses = [str(item["status"]) for item in checks.values()]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses:
        overall = "WARN"
    else:
        overall = "OK"

    return {
        "overall_status": overall,
        "checks": checks,
    }
