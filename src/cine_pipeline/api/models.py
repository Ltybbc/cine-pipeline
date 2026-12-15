"""Model profile, presets, local weights scanner, secrets, and doctor endpoints."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from cine_pipeline import cli
from cine_pipeline.config import (
    AppSettings,
    apply_env_llm_priority,
    derive_ollama_tags_url,
)
from cine_pipeline.http_client import is_local_service_url
from cine_pipeline.io_utils import atomic_write_text
from cine_pipeline.providers.presets import (
    ENDPOINT_PRESETS,
    STAGE_PRESETS,
    build_environment_profiles,
    detect_environment_profile,
    fetch_ollama_models,
)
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
    """Load saved `work/models_profile.json` if present, applying env LLM URL priority."""
    path = models_profile_path(settings)
    if path.exists():
        profile = ModelsProfileConfig.model_validate_json(path.read_text(encoding="utf-8"))
        return apply_env_llm_priority(profile, settings)
    return settings.default_models_profile()


def save_models_profile(
    settings: AppSettings,
    profile: ModelsProfileConfig,
    *,
    mark_explicit_env: bool = False,
) -> ModelsProfileConfig:
    """Atomically persist *profile* to `work/models_profile.json`."""
    to_save = (
        profile.model_copy(update={"llm_url_env_scope": settings.env_llm_scope()})
        if mark_explicit_env
        else profile
    )
    path = models_profile_path(settings)
    atomic_write_text(path, to_save.model_dump_json(indent=2) + "\n")
    return to_save


def build_model_presets(settings: AppSettings) -> dict[str, dict[str, Any]]:
    """Return built-in 8/40/80 GB hardware presets plus optional Cloud Gemini 4 hybrid."""
    base = settings.default_models_profile()

    local_8gb_profile = ModelsProfileConfig(
        vram_policy="strict_unload",
        audio_crowd=base.audio_crowd.model_copy(update={"roformer_batch_size": 1}),
        audio_vocals=base.audio_vocals.model_copy(update={"roformer_batch_size": 1}),
        audio_dereverb=base.audio_dereverb.model_copy(update={"roformer_batch_size": 1}),
        asr_primary=base.asr_primary.model_copy(
            update={"model_name": "large-v3-turbo", "batch_size": 1}
        ),
        asr_arbiter=base.asr_arbiter,
        diarization=base.diarization,
        gender_classifier=base.gender_classifier,
        llm=StageProviderConfig(
            mode=ProviderMode.LOCAL_CUSTOM,
            provider_id="openai_compat",
            api_base_url=settings.local_llm_base_url,
            model_name="qwen3:8b",
            extra_params={"think": False},
        ),
        face_recognition=base.face_recognition,
        voiceprint=base.voiceprint,
        accentizer=base.accentizer,
        tts=base.tts.model_copy(update={"model_name": "Andreevai/f5-tts-russian-emotional"}),
        video_upscale=base.video_upscale,
    )

    server_40gb_profile = ModelsProfileConfig(
        vram_policy="balanced_40gb",
        audio_crowd=base.audio_crowd.model_copy(
            update={"device": "cuda", "roformer_batch_size": 4}
        ),
        audio_vocals=base.audio_vocals.model_copy(
            update={"device": "cuda", "roformer_batch_size": 4}
        ),
        audio_dereverb=base.audio_dereverb.model_copy(
            update={"device": "cuda", "roformer_batch_size": 4}
        ),
        asr_primary=base.asr_primary.model_copy(
            update={"device": "cuda", "model_name": "large-v3", "batch_size": 16}
        ),
        asr_arbiter=base.asr_arbiter.model_copy(update={"device": "cuda"}),
        diarization=base.diarization.model_copy(update={"device": "cuda"}),
        gender_classifier=base.gender_classifier.model_copy(update={"device": "cuda"}),
        llm=StageProviderConfig(
            mode=ProviderMode.LOCAL_CUSTOM,
            provider_id="openai_compat",
            api_base_url=settings.local_llm_base_url,
            model_name="gemma3:27b",
            extra_params={"think": False},
        ),
        face_recognition=base.face_recognition.model_copy(update={"device": "cuda"}),
        voiceprint=base.voiceprint.model_copy(update={"device": "cuda"}),
        accentizer=base.accentizer,
        tts=base.tts.model_copy(
            update={"device": "cuda", "model_name": "Andreevai/f5-tts-russian-emotional"}
        ),
        video_upscale=base.video_upscale,
    )

    server_80gb_profile = ModelsProfileConfig(
        vram_policy="resident_80gb",
        audio_crowd=base.audio_crowd.model_copy(
            update={"device": "cuda", "roformer_batch_size": 8}
        ),
        audio_vocals=base.audio_vocals.model_copy(
            update={"device": "cuda", "roformer_batch_size": 8}
        ),
        audio_dereverb=base.audio_dereverb.model_copy(
            update={"device": "cuda", "roformer_batch_size": 8}
        ),
        asr_primary=base.asr_primary.model_copy(
            update={"device": "cuda", "model_name": "large-v3", "batch_size": 32}
        ),
        asr_arbiter=base.asr_arbiter.model_copy(update={"device": "cuda"}),
        diarization=base.diarization.model_copy(update={"device": "cuda"}),
        gender_classifier=base.gender_classifier.model_copy(update={"device": "cuda"}),
        llm=StageProviderConfig(
            mode=ProviderMode.LOCAL_CUSTOM,
            provider_id="openai_compat",
            api_base_url=settings.local_llm_base_url,
            model_name="gemma3:27b",
            extra_params={"think": False},
        ),
        face_recognition=base.face_recognition.model_copy(update={"device": "cuda"}),
        voiceprint=base.voiceprint.model_copy(update={"device": "cuda"}),
        accentizer=base.accentizer,
        tts=base.tts.model_copy(
            update={"device": "cuda", "model_name": "Andreevai/f5-tts-russian-emotional"}
        ),
        video_upscale=base.video_upscale,
    )

    hybrid_gemini4_profile = local_8gb_profile.model_copy(
        update={
            "llm": StageProviderConfig(
                mode=ProviderMode.EXTERNAL_API,
                provider_id="gemini",
                model_name="gemini-4-hydrogen",
                secret_name="GEMINI_API_KEY",
                api_base_url=None,
                extra_params={},
            )
        }
    )

    return {
        "local_8gb": {
            "label": "Локальный ПК (8 ГБ)",
            "hint": (
                "8 ГБ VRAM: vram_policy=strict_unload, RoFormer batch=1, "
                "Whisper large-v3-turbo (batch=1), Ollama qwen3:8b, F5-TTS emotional."
            ),
            "profile": local_8gb_profile.model_dump(mode="json"),
        },
        "server_40gb": {
            "label": "Сервер 40 ГБ",
            "hint": (
                "40 ГБ VRAM: vram_policy=balanced_40gb, RoFormer batch=4, "
                "Whisper large-v3 (batch=16), LLM gemma3:27b (или gemma4:26b Q4–Q8)."
            ),
            "profile": server_40gb_profile.model_dump(mode="json"),
        },
        "server_80gb": {
            "label": "Сервер 80 ГБ",
            "hint": (
                "80 ГБ VRAM: vram_policy=resident_80gb, RoFormer batch=8, "
                "Whisper large-v3 (batch=32), LLM gemma3:27b "
                "(или gemma3:27b-it-q8_0 / qwen3:32b в FP8/BF16, 128K–256K)."
            ),
            "profile": server_80gb_profile.model_dump(mode="json"),
        },
        "hybrid_gemini4": {
            "label": "Гибрид (Cloud Gemini 4)",
            "hint": (
                "Локальный звук/ASR/TTS (8 ГБ) + облачный LLM gemini-4-hydrogen "
                "(доступен также gemini-4-neon; внимание: gemini-2.5-flash "
                "перенаправляется на Flash-Lite)."
            ),
            "profile": hybrid_gemini4_profile.model_dump(mode="json"),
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


@router.get("/models/presets")
def get_models_presets(request: Request) -> dict[str, Any]:
    """Return hardware presets, environment profiles, endpoint presets, and stage models."""
    settings: AppSettings = request.app.state.settings
    return {
        "hardware_presets": build_model_presets(settings),
        "environment_profiles": build_environment_profiles(settings),
        "detected_environment": detect_environment_profile(settings),
        "effective_local_llm_base_url": settings.local_llm_base_url,
        "endpoints": ENDPOINT_PRESETS,
        "stages": STAGE_PRESETS,
    }


@router.get("/models/ollama-tags")
def get_ollama_tags(request: Request, base_url: str | None = None) -> dict[str, Any]:
    """Query `{base_url}/api/tags` on active Ollama and return discovered models."""
    settings: AppSettings = request.app.state.settings
    target_url = (base_url or "").strip()
    if not target_url:
        profile = load_saved_models_profile(settings)
        if profile.llm.provider_id == "openai_compat" and profile.llm.api_base_url:
            target_url = profile.llm.api_base_url.strip()
        else:
            target_url = settings.local_llm_base_url
    try:
        return fetch_ollama_models(target_url)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.put("/models/profile")
def put_models_profile(profile: ModelsProfileConfig, request: Request) -> dict[str, Any]:
    """Validate and persist `ModelsProfileConfig` to `work/models_profile.json`."""
    settings: AppSettings = request.app.state.settings
    saved = save_models_profile(settings, profile, mark_explicit_env=True)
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
    is_local_ollama = llm_cfg.provider_id == "openai_compat" and (
        llm_cfg.mode == ProviderMode.LOCAL_CUSTOM
        or (llm_cfg.api_base_url is not None and is_local_service_url(llm_cfg.api_base_url))
    )
    if is_local_ollama:
        tags_url = (
            derive_ollama_tags_url(llm_cfg.api_base_url)
            if llm_cfg.api_base_url
            else settings.ollama_tags_url
        )
        ollama_status, ollama_detail = cli.check_ollama(tags_url, llm_cfg.model_name)
    else:
        if llm_cfg.provider_id == "gemini":
            registry = ProviderRegistry(profile, models_dir=settings.models_dir, secrets=secrets)
            ok, detail = registry.get_llm().healthcheck()
            ollama_status = "OK" if ok else "WARN"
            ollama_detail = detail
        elif llm_cfg.provider_id == "openai_compat":
            key_name = llm_cfg.secret_name or "OPENAI_API_KEY"
            has_url = bool(llm_cfg.api_base_url and llm_cfg.api_base_url.strip())
            has_key = bool(secrets.get(key_name))
            if not has_url:
                ollama_status, ollama_detail = ("WARN", "api_base_url is not configured for LLM")
            elif llm_cfg.mode == ProviderMode.EXTERNAL_API and not has_key:
                ollama_status, ollama_detail = (
                    "WARN",
                    f"Missing secret '{key_name}' for external LLM API",
                )
            else:
                ollama_status, ollama_detail = (
                    "OK",
                    f"External OpenAI-compat LLM configured ({llm_cfg.model_name})",
                )
        else:
            ollama_status, ollama_detail = (
                "OK",
                f"LLM provider '{llm_cfg.provider_id}' configured ({llm_cfg.model_name})",
            )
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
        "ollama": {
            "status": ollama_status,
            "detail": ollama_detail,
            "model": llm_cfg.model_name,
            "provider": llm_cfg.provider_id,
        },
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
