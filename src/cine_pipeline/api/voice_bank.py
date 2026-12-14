"""Voice bank CRUD, reference extraction, audio preview, and ZIP import/export API."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from cine_pipeline.api.models import get_effective_registry
from cine_pipeline.api.uploads import validate_safe_id
from cine_pipeline.config import AppSettings, validate_path_within_root
from cine_pipeline.providers.base import ProviderError
from cine_pipeline.schemas import VoiceBankEntry, VoiceEntryType
from cine_pipeline.voice_bank import (
    ALLOWED_FACE_IMAGE_SUFFIXES,
    VoiceBankStore,
    enrich_voice_bank_entry,
    extract_voice_bank_entry,
)

MAX_FACE_UPLOAD_COUNT = 5

router = APIRouter(prefix="/voice-bank", tags=["voice-bank"])


class VoiceExtractRequest(BaseModel):
    """JSON payload for extracting a voice bank entry from an existing server file."""

    entry_id: str = Field(min_length=1, max_length=64)
    display_name: str = Field(min_length=1, max_length=128)
    ru_source_path: str = Field(min_length=1)
    ru_ref_text: str = Field(min_length=1)
    entry_type: VoiceEntryType = VoiceEntryType.CAST
    gender: str = "unknown"
    age_group: str = "adult"
    is_rumor: bool = False
    aliases: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    start_sec: float | None = Field(default=None, ge=0.0)
    end_sec: float | None = Field(default=None, ge=0.0)
    en_source_path: str | None = None
    en_start_sec: float | None = Field(default=None, ge=0.0)
    en_end_sec: float | None = Field(default=None, ge=0.0)
    face_images: list[str] = Field(default_factory=list)


class VoiceEnrichRequest(BaseModel):
    """JSON payload for adding/updating EN voiceprint or face embeddings on an existing entry."""

    en_source_path: str | None = None
    en_start_sec: float | None = Field(default=None, ge=0.0)
    en_end_sec: float | None = Field(default=None, ge=0.0)
    face_images: list[str] = Field(default_factory=list)


def _get_store(request: Request) -> VoiceBankStore:
    store = getattr(request.app.state, "voice_bank_store", None)
    if not isinstance(store, VoiceBankStore):
        raise RuntimeError("VoiceBankStore is not initialized on app.state")
    return store


def _validate_source_path(raw_path: str, settings: AppSettings) -> Path:
    cleaned = raw_path.strip()
    if not cleaned or "\x00" in cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Source path must not be empty",
        )
    posix_parts = PurePosixPath(cleaned.replace("\\", "/")).parts
    if ".." in posix_parts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Path traversal ('..') is not permitted",
        )

    allowed_roots = [settings.work_dir, settings.voice_bank_dir]
    candidate = Path(cleaned)
    for root in allowed_roots:
        try:
            resolved = validate_path_within_root(candidate, root)
            return resolved
        except ValueError:
            continue

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Source path must reside inside work_dir or voice_bank_dir",
    )


def _cleanup_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink(missing_ok=True)


@router.get("")
def list_voice_bank(
    request: Request,
    entry_type: Annotated[VoiceEntryType | None, Query()] = None,
) -> dict[str, Any]:
    """List voice bank entries grouped into `cast` and `archetypes`."""
    store = _get_store(request)
    manifest = store.load_manifest()
    entries = (
        [e for e in manifest.entries if e.entry_type == entry_type]
        if entry_type is not None
        else list(manifest.entries)
    )
    return {
        "version": manifest.version,
        "updated_at": manifest.updated_at.isoformat(),
        "entries": [e.model_dump(mode="json") for e in entries],
        "cast": [
            e.model_dump(mode="json")
            for e in entries
            if e.entry_type == VoiceEntryType.CAST
        ],
        "archetypes": [
            e.model_dump(mode="json")
            for e in entries
            if e.entry_type == VoiceEntryType.ARCHETYPE
        ],
    }


@router.post("/entries", status_code=status.HTTP_201_CREATED)
def upsert_voice_bank_entry(entry: VoiceBankEntry, request: Request) -> VoiceBankEntry:
    """Create or update a `VoiceBankEntry` in `manifest.json`."""
    store = _get_store(request)
    try:
        return store.upsert_entry(entry)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.delete("/entries/{entry_id}")
def delete_voice_bank_entry(
    entry_id: str,
    request: Request,
    delete_files: bool = False,
) -> dict[str, Any]:
    """Delete a voice bank entry by ID."""
    validate_safe_id(entry_id, field_name="entry_id")
    store = _get_store(request)
    deleted = store.delete_entry(entry_id, delete_files=delete_files)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice bank entry '{entry_id}' not found",
        )
    return {"deleted": True, "id": entry_id}


def _parse_optional_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return float(text)


async def _save_upload_to_dir(
    upload_obj: Any,
    target_dir: Path,
    fallback_name: str,
    *,
    allowed_suffixes: frozenset[str] | None = None,
) -> Path:
    raw_name = str(getattr(upload_obj, "filename", "") or fallback_name)
    safe_name = Path(raw_name).name or fallback_name
    suffix = Path(safe_name).suffix.lower()
    if allowed_suffixes is not None and suffix not in allowed_suffixes:
        raise ValueError(f"Unsupported upload file format: '{suffix or 'unknown'}'")

    dest = target_dir / safe_name
    if dest.exists():
        stem = Path(safe_name).stem or "file"
        idx = 1
        while (target_dir / f"{stem}_{idx}{suffix}").exists():
            idx += 1
        dest = target_dir / f"{stem}_{idx}{suffix}"

    with dest.open("wb") as dst:
        while True:
            chunk = await upload_obj.read(262_144)
            if not chunk:
                break
            dst.write(chunk)
    return dest


def _unload_embedding_providers(
    registry: Any,
    vp_provider: Any,
    face_provider: Any,
) -> None:
    for stage_key, prov in (("voiceprint", vp_provider), ("face_recognition", face_provider)):
        if prov is None:
            continue
        try:
            unloaded = registry.maybe_unload(stage_key, prov, force=True)
            if not unloaded and hasattr(prov, "unload"):
                prov.unload()
        except Exception:
            if hasattr(prov, "unload"):
                prov.unload()


@router.post("/extract")
async def extract_voice_entry(request: Request) -> VoiceBankEntry:
    """Extract reference `ru_ref.wav` and optional `.npy` embeddings into the voice bank."""
    settings: AppSettings = request.app.state.settings
    store = _get_store(request)
    registry = get_effective_registry(request.app.state)
    content_type = request.headers.get("content-type", "")

    temp_dir: Path | None = None
    vp_provider = None
    face_provider = None

    def _ensure_temp_dir() -> Path:
        nonlocal temp_dir
        if temp_dir is None:
            temp_dir = Path(tempfile.mkdtemp(prefix="cine_extract_"))
        return temp_dir

    try:
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            raw_entry_id = str(form.get("entry_id") or "").strip()
            entry_id = validate_safe_id(raw_entry_id, field_name="entry_id")
            display_name = str(form.get("display_name") or "").strip() or entry_id
            ru_ref_text = str(form.get("ru_ref_text") or "").strip()
            if not ru_ref_text:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="ru_ref_text is required",
                )
            entry_type = VoiceEntryType(str(form.get("entry_type") or VoiceEntryType.CAST.value))
            gender = str(form.get("gender") or "unknown").strip()
            age_group = str(form.get("age_group") or "adult").strip()
            is_rumor = str(form.get("is_rumor") or "false").lower() in ("true", "1", "yes", "on")
            start_sec = _parse_optional_float(form.get("start_sec"))
            end_sec = _parse_optional_float(form.get("end_sec"))
            en_start_sec = _parse_optional_float(form.get("en_start_sec"))
            en_end_sec = _parse_optional_float(form.get("en_end_sec"))

            upload_obj = form.get("ru_source_file")
            ru_source_path_str = str(form.get("ru_source_path") or "").strip()
            if upload_obj is not None and hasattr(upload_obj, "read"):
                ru_source_path = await _save_upload_to_dir(
                    upload_obj, _ensure_temp_dir(), "ru_source.wav"
                )
            elif ru_source_path_str:
                ru_source_path = _validate_source_path(ru_source_path_str, settings)
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Either ru_source_file or ru_source_path is required",
                )

            en_upload_obj = form.get("en_source_file")
            en_source_path_str = str(form.get("en_source_path") or "").strip()
            if en_upload_obj is not None and hasattr(en_upload_obj, "read"):
                en_source_path: Path | None = await _save_upload_to_dir(
                    en_upload_obj, _ensure_temp_dir(), "en_source.wav"
                )
            elif en_source_path_str:
                en_source_path = _validate_source_path(en_source_path_str, settings)
            else:
                en_source_path = None

            face_images: list[Path] = []
            face_uploads = [
                item
                for item in [*form.getlist("face_files"), form.get("face_file")]
                if item is not None and hasattr(item, "read")
            ]
            if len(face_uploads) > MAX_FACE_UPLOAD_COUNT:
                raise ValueError(f"At most {MAX_FACE_UPLOAD_COUNT} face images are allowed")
            for idx, f_obj in enumerate(face_uploads):
                saved_img = await _save_upload_to_dir(
                    f_obj,
                    _ensure_temp_dir(),
                    f"face_{idx:02d}.jpg",
                    allowed_suffixes=ALLOWED_FACE_IMAGE_SUFFIXES,
                )
                face_images.append(saved_img)

            for raw_fp in form.getlist("face_images"):
                fp_str = str(raw_fp or "").strip()
                if fp_str:
                    face_images.append(_validate_source_path(fp_str, settings))
            if len(face_images) > MAX_FACE_UPLOAD_COUNT:
                raise ValueError(f"At most {MAX_FACE_UPLOAD_COUNT} face images are allowed")

            aliases_raw = str(form.get("aliases") or "").strip()
            aliases = (
                [a.strip() for a in aliases_raw.split(",") if a.strip()] if aliases_raw else []
            )
            tags_raw = str(form.get("tags") or "").strip()
            tags = [t.strip() for t in tags_raw.split(",") if t.strip()] if tags_raw else []
        else:
            raw_json = await request.json()
            req = VoiceExtractRequest.model_validate(raw_json)
            entry_id = validate_safe_id(req.entry_id, field_name="entry_id")
            display_name = req.display_name
            ru_ref_text = req.ru_ref_text
            entry_type = req.entry_type
            gender = req.gender
            age_group = req.age_group
            is_rumor = req.is_rumor
            start_sec = req.start_sec
            end_sec = req.end_sec
            en_start_sec = req.en_start_sec
            en_end_sec = req.en_end_sec
            aliases = req.aliases
            tags = req.tags
            ru_source_path = _validate_source_path(req.ru_source_path, settings)
            en_source_path = (
                _validate_source_path(req.en_source_path, settings)
                if req.en_source_path is not None
                else None
            )
            if len(req.face_images) > MAX_FACE_UPLOAD_COUNT:
                raise ValueError(f"At most {MAX_FACE_UPLOAD_COUNT} face images are allowed")
            face_images = [_validate_source_path(p, settings) for p in req.face_images]

        if en_source_path is not None:
            vp_provider = registry.get_voiceprint()
        if face_images:
            face_provider = registry.get_face_recognition()

        return extract_voice_bank_entry(
            store=store,
            entry_id=entry_id,
            display_name=display_name,
            ru_source_path=ru_source_path,
            ru_ref_text=ru_ref_text,
            entry_type=entry_type,
            gender=gender,
            age_group=age_group,
            is_rumor=is_rumor,
            aliases=aliases,
            tags=tags,
            start_sec=start_sec,
            end_sec=end_sec,
            en_source_path=en_source_path,
            en_start_sec=en_start_sec,
            en_end_sec=en_end_sec,
            voiceprint_provider=vp_provider,
            face_images=face_images or None,
            face_provider=face_provider,
        )
    except FileNotFoundError as exc:
        detail = "Source media not found" if settings.blind_mode else str(exc)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail) from exc
    except ValueError as exc:
        detail = (
            f"Invalid voice extraction input ({type(exc).__name__})"
            if settings.blind_mode
            else str(exc)
        )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail) from exc
    except (subprocess.CalledProcessError, RuntimeError, ProviderError) as exc:
        detail = f"Voice extraction failed ({type(exc).__name__})"
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=detail,
        ) from exc
    finally:
        _unload_embedding_providers(registry, vp_provider, face_provider)
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


@router.post("/entries/{entry_id}/embeddings")
async def enrich_voice_bank_embeddings(entry_id: str, request: Request) -> VoiceBankEntry:
    """Add or update EN voiceprint and/or ArcFace face embedding on an existing entry."""
    clean_id = validate_safe_id(entry_id, field_name="entry_id")
    settings: AppSettings = request.app.state.settings
    store = _get_store(request)
    if store.get_entry(clean_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice bank entry '{clean_id}' not found",
        )

    registry = get_effective_registry(request.app.state)
    content_type = request.headers.get("content-type", "")
    temp_dir: Path | None = None
    vp_provider = None
    face_provider = None

    def _ensure_temp_dir() -> Path:
        nonlocal temp_dir
        if temp_dir is None:
            temp_dir = Path(tempfile.mkdtemp(prefix="cine_enrich_"))
        return temp_dir

    try:
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            en_start_sec = _parse_optional_float(form.get("en_start_sec"))
            en_end_sec = _parse_optional_float(form.get("en_end_sec"))

            en_upload_obj = form.get("en_source_file")
            en_source_path_str = str(form.get("en_source_path") or "").strip()
            if en_upload_obj is not None and hasattr(en_upload_obj, "read"):
                en_source_path: Path | None = await _save_upload_to_dir(
                    en_upload_obj, _ensure_temp_dir(), "en_source.wav"
                )
            elif en_source_path_str:
                en_source_path = _validate_source_path(en_source_path_str, settings)
            else:
                en_source_path = None

            face_images: list[Path] = []
            face_uploads = [
                item
                for item in [*form.getlist("face_files"), form.get("face_file")]
                if item is not None and hasattr(item, "read")
            ]
            if len(face_uploads) > MAX_FACE_UPLOAD_COUNT:
                raise ValueError(f"At most {MAX_FACE_UPLOAD_COUNT} face images are allowed")
            for idx, f_obj in enumerate(face_uploads):
                saved_img = await _save_upload_to_dir(
                    f_obj,
                    _ensure_temp_dir(),
                    f"face_{idx:02d}.jpg",
                    allowed_suffixes=ALLOWED_FACE_IMAGE_SUFFIXES,
                )
                face_images.append(saved_img)

            for raw_fp in form.getlist("face_images"):
                fp_str = str(raw_fp or "").strip()
                if fp_str:
                    face_images.append(_validate_source_path(fp_str, settings))
            if len(face_images) > MAX_FACE_UPLOAD_COUNT:
                raise ValueError(f"At most {MAX_FACE_UPLOAD_COUNT} face images are allowed")
        else:
            raw_json = await request.json()
            req = VoiceEnrichRequest.model_validate(raw_json)
            en_start_sec = req.en_start_sec
            en_end_sec = req.en_end_sec
            en_source_path = (
                _validate_source_path(req.en_source_path, settings)
                if req.en_source_path is not None
                else None
            )
            if len(req.face_images) > MAX_FACE_UPLOAD_COUNT:
                raise ValueError(f"At most {MAX_FACE_UPLOAD_COUNT} face images are allowed")
            face_images = [_validate_source_path(p, settings) for p in req.face_images]

        if en_source_path is None and not face_images:
            raise ValueError(
                "Provide at least face_files/face_images or en_source_file/en_source_path"
            )

        if en_source_path is not None:
            vp_provider = registry.get_voiceprint()
        if face_images:
            face_provider = registry.get_face_recognition()

        return enrich_voice_bank_entry(
            store=store,
            entry_id=clean_id,
            en_source_path=en_source_path,
            en_start_sec=en_start_sec,
            en_end_sec=en_end_sec,
            voiceprint_provider=vp_provider,
            face_images=face_images or None,
            face_provider=face_provider,
        )
    except FileNotFoundError as exc:
        detail = "Source media or entry not found" if settings.blind_mode else str(exc)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail) from exc
    except ValueError as exc:
        detail = (
            f"Invalid embedding enrichment input ({type(exc).__name__})"
            if settings.blind_mode
            else str(exc)
        )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail) from exc
    except (subprocess.CalledProcessError, RuntimeError, ProviderError) as exc:
        detail = f"Embedding extraction failed ({type(exc).__name__})"
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=detail,
        ) from exc
    finally:
        _unload_embedding_providers(registry, vp_provider, face_provider)
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


@router.get("/audio/{entry_id}")
def get_voice_bank_audio(entry_id: str, request: Request) -> FileResponse:
    """Stream `ru_ref.wav` for browser `<audio>` preview."""
    validate_safe_id(entry_id, field_name="entry_id")
    store = _get_store(request)
    entry = store.get_entry(entry_id)
    if entry is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice bank entry '{entry_id}' not found",
        )
    try:
        audio_path = store.resolve_asset_path(entry.ru_ref_wav)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not audio_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Reference audio file missing for '{entry_id}'",
        )
    return FileResponse(
        path=audio_path,
        media_type="audio/wav",
        filename=f"{entry.id}_ru_ref.wav",
        content_disposition_type="inline",
    )


@router.get("/export")
def export_voice_bank_zip(request: Request) -> FileResponse:
    """Export the voice bank as `voice_pack.zip` strictly excluding secrets."""
    store = _get_store(request)
    fd, tmp_name = tempfile.mkstemp(prefix="voice_pack_", suffix=".zip")
    os.close(fd)
    tmp_zip = Path(tmp_name)
    try:
        store.export_zip(tmp_zip)
    except Exception:
        tmp_zip.unlink(missing_ok=True)
        raise

    return FileResponse(
        path=tmp_zip,
        media_type="application/zip",
        filename="voice_pack.zip",
        background=BackgroundTask(_cleanup_path, tmp_zip),
    )


@router.post("/import")
async def import_voice_bank_zip(
    request: Request,
    file: Annotated[UploadFile, ...],
    merge: Annotated[bool, Query()] = True,
) -> dict[str, Any]:
    """Import a `voice_pack.zip` archive with Zip-Slip and secret-file validation."""
    store = _get_store(request)
    fd, tmp_name = tempfile.mkstemp(prefix="voice_import_", suffix=".zip")
    tmp_zip = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst:
            while True:
                chunk = await file.read(262_144)
                if not chunk:
                    break
                dst.write(chunk)
        manifest = store.import_zip(tmp_zip, merge=merge)
    except (ValueError, zipfile.BadZipFile) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    finally:
        tmp_zip.unlink(missing_ok=True)

    return {
        "imported_entries": len(manifest.entries),
        "merge": merge,
        "manifest": manifest.model_dump(mode="json"),
    }
