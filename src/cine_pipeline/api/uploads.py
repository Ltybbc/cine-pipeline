"""Resumable chunked file upload endpoints for multi-gigabyte media over tunnels."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from cine_pipeline.config import AppSettings, validate_path_within_root
from cine_pipeline.secrets_store import is_secret_file

DEFAULT_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB
MAX_CHUNK_SIZE = 64 * 1024 * 1024  # 64 MB
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_FILENAME_CHAR_RE = re.compile(r"[^A-Za-z0-9._-]")

router = APIRouter(prefix="/uploads", tags=["uploads"])


class UploadInitRequest(BaseModel):
    """Initialization payload for a chunked upload session."""

    filename: str = Field(min_length=1, max_length=255)
    total_size: int = Field(gt=0)
    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, gt=0, le=MAX_CHUNK_SIZE)


def validate_safe_id(raw_id: str, *, field_name: str = "id") -> str:
    """Validate that *raw_id* matches `^[A-Za-z0-9_-]{1,64}$`."""
    if not SAFE_ID_RE.match(raw_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {field_name}: must match ^[A-Za-z0-9_-]{{1,64}}$",
        )
    return raw_id


def _sanitize_upload_filename(raw_name: str) -> str:
    cleaned = raw_name.strip()
    if not cleaned or "\x00" in cleaned:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename")
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename must not contain path separators or '..'",
        )
    safe = _SAFE_FILENAME_CHAR_RE.sub("_", cleaned)
    if safe.startswith(".") or is_secret_file(safe):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Disallowed filename")
    return safe


def _uploads_root(settings: AppSettings) -> Path:
    root = settings.work_dir / "uploads"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _session_dir(settings: AppSettings, upload_id: str) -> Path:
    validate_safe_id(upload_id, field_name="upload_id")
    sessions_root = _uploads_root(settings) / ".sessions"
    sessions_root.mkdir(parents=True, exist_ok=True)
    return validate_path_within_root(upload_id, sessions_root)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".meta.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _load_session_meta(settings: AppSettings, upload_id: str) -> tuple[Path, dict[str, Any]]:
    sess_dir = _session_dir(settings, upload_id)
    meta_path = sess_dir / "meta.json"
    if not meta_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Upload session '{upload_id}' not found",
        )
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Corrupt upload session metadata",
        )
    return sess_dir, raw


def _chunk_file_path(sess_dir: Path, index: int) -> Path:
    return validate_path_within_root(f"chunk_{index:06d}.part", sess_dir)


def _received_chunk_indices(sess_dir: Path, total_chunks: int) -> list[int]:
    received: list[int] = []
    for idx in range(total_chunks):
        if _chunk_file_path(sess_dir, idx).is_file():
            received.append(idx)
    return received


@router.post("/init", status_code=status.HTTP_201_CREATED)
def init_upload(payload: UploadInitRequest, request: Request) -> dict[str, Any]:
    """Initialize a chunked upload session and return `upload_id`."""
    settings: AppSettings = request.app.state.settings
    safe_name = _sanitize_upload_filename(payload.filename)
    upload_id = uuid.uuid4().hex[:16]
    total_chunks = math.ceil(payload.total_size / payload.chunk_size)

    sess_dir = _session_dir(settings, upload_id)
    sess_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "upload_id": upload_id,
        "filename": safe_name,
        "total_size": payload.total_size,
        "chunk_size": payload.chunk_size,
        "total_chunks": total_chunks,
    }
    _atomic_write_json(sess_dir / "meta.json", meta)
    return meta


@router.put("/{upload_id}/chunk/{index}")
async def upload_chunk(upload_id: str, index: int, request: Request) -> dict[str, Any]:
    """Stream a single chunk directly to disk without buffering the whole file in RAM."""
    settings: AppSettings = request.app.state.settings
    sess_dir, meta = _load_session_meta(settings, upload_id)
    total_chunks = int(meta["total_chunks"])
    max_chunk_size = int(meta["chunk_size"])

    if index < 0 or index >= total_chunks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Chunk index {index} out of range [0, {total_chunks - 1}]",
        )

    target_path = _chunk_file_path(sess_dir, index)
    fd, tmp_name = tempfile.mkstemp(dir=str(sess_dir), prefix=f".chunk_{index:06d}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    bytes_written = 0

    try:
        content_type = request.headers.get("content-type", "")
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            file_obj = form.get("file") or form.get("chunk")
            if file_obj is None or not hasattr(file_obj, "read"):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Expected multipart form field 'file' or 'chunk'",
                )
            with os.fdopen(fd, "wb") as handle:
                while True:
                    block = await file_obj.read(262_144)
                    if not block:
                        break
                    bytes_written += len(block)
                    if bytes_written > max_chunk_size:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail="Chunk exceeds declared chunk_size",
                        )
                    handle.write(block)
        else:
            with os.fdopen(fd, "wb") as handle:
                async for block in request.stream():
                    if not block:
                        continue
                    bytes_written += len(block)
                    if bytes_written > max_chunk_size:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail="Chunk exceeds declared chunk_size",
                        )
                    handle.write(block)

        if bytes_written == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Chunk body must not be empty",
            )
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {
        "upload_id": upload_id,
        "index": index,
        "bytes_written": bytes_written,
        "received_chunks": _received_chunk_indices(sess_dir, total_chunks),
        "total_chunks": total_chunks,
    }


@router.get("/{upload_id}/status")
def upload_status(upload_id: str, request: Request) -> dict[str, Any]:
    """Return chunk reception status for resumable uploads."""
    settings: AppSettings = request.app.state.settings
    sess_dir, meta = _load_session_meta(settings, upload_id)
    total_chunks = int(meta["total_chunks"])
    return {
        "upload_id": upload_id,
        "filename": meta["filename"],
        "total_size": int(meta["total_size"]),
        "chunk_size": int(meta["chunk_size"]),
        "total_chunks": total_chunks,
        "received_chunks": _received_chunk_indices(sess_dir, total_chunks),
    }


@router.post("/{upload_id}/complete")
def complete_upload(upload_id: str, request: Request) -> dict[str, Any]:
    """Verify chunk completeness and stream-assemble the final file inside `work/uploads/`."""
    settings: AppSettings = request.app.state.settings
    sess_dir, meta = _load_session_meta(settings, upload_id)
    total_chunks = int(meta["total_chunks"])
    expected_size = int(meta["total_size"])
    safe_name = str(meta["filename"])

    missing = [idx for idx in range(total_chunks) if not _chunk_file_path(sess_dir, idx).is_file()]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Missing upload chunks: {missing[:10]}",
        )

    uploads_root = _uploads_root(settings)
    final_path = validate_path_within_root(f"{upload_id}_{safe_name}", uploads_root)

    fd, tmp_name = tempfile.mkstemp(dir=str(uploads_root), prefix=f".{upload_id}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst:
            for idx in range(total_chunks):
                chunk_path = _chunk_file_path(sess_dir, idx)
                with chunk_path.open("rb") as src:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
        actual_size = tmp_path.stat().st_size
        if actual_size != expected_size:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Assembled size {actual_size} does not match expected {expected_size}",
            )
        os.replace(tmp_path, final_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    shutil.rmtree(sess_dir, ignore_errors=True)
    return {
        "upload_id": upload_id,
        "filename": safe_name,
        "path": final_path.as_posix(),
        "relative_path": f"uploads/{final_path.name}",
        "size_bytes": actual_size,
    }
