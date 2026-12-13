"""FastAPI application factory for cine-pipeline REST API `/api/v1/` and WebUI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.staticfiles import StaticFiles

from cine_pipeline import __version__
from cine_pipeline.api import auth, jobs, models, uploads, voice_bank
from cine_pipeline.api.auth import AuthManager, require_auth
from cine_pipeline.api.jobs import JobManager, JobRunner
from cine_pipeline.api.models import load_saved_models_profile
from cine_pipeline.config import AppSettings, get_settings
from cine_pipeline.providers.base import patch_torchaudio_soundfile_fallback
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.secrets_store import SecretsStore
from cine_pipeline.voice_bank import VoiceBankStore

STATIC_DIR = Path(__file__).resolve().parent.parent / "web" / "static"


def create_app(
    settings: AppSettings | None = None,
    registry: ProviderRegistry | None = None,
    job_runner: JobRunner | None = None,
) -> FastAPI:
    """Create and configure the cine-pipeline FastAPI application."""
    patch_torchaudio_soundfile_fallback()
    resolved_settings = settings or get_settings()
    secrets = SecretsStore(
        resolved_settings.work_dir / ".secrets.json",
        env_fallbacks=resolved_settings.secret_fallbacks(),
    )
    auth_manager = AuthManager(resolved_settings, secrets)
    voice_store = VoiceBankStore(resolved_settings.voice_bank_dir)
    job_manager = JobManager(resolved_settings, secrets=secrets, job_runner=job_runner)
    saved_profile = load_saved_models_profile(resolved_settings)
    effective_registry = registry or ProviderRegistry(
        saved_profile,
        models_dir=resolved_settings.models_dir,
        secrets=secrets,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            job_manager.shutdown()

    app = FastAPI(
        title="cine-pipeline",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.secrets = secrets
    app.state.auth_manager = auth_manager
    app.state.voice_bank_store = voice_store
    app.state.job_manager = job_manager
    app.state.custom_registry = registry
    app.state.registry = effective_registry

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    app.include_router(auth.router, prefix="/api/v1")

    protected_deps = [Depends(require_auth)]
    app.include_router(uploads.router, prefix="/api/v1", dependencies=protected_deps)
    app.include_router(jobs.router, prefix="/api/v1", dependencies=protected_deps)
    app.include_router(voice_bank.router, prefix="/api/v1", dependencies=protected_deps)
    app.include_router(models.router, prefix="/api/v1", dependencies=protected_deps)

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="webui")
    return app
