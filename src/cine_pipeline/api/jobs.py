"""Background job manager, Zero-Spoiler SSE stream, and artifact download routes."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
import wave
from collections.abc import AsyncIterator, Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from fastapi import APIRouter, Body, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator

from cine_pipeline import cli
from cine_pipeline.api.models import load_saved_models_profile, models_profile_path
from cine_pipeline.api.uploads import validate_safe_id
from cine_pipeline.blind_log import BlindLogger, sanitize_log_record
from cine_pipeline.config import AppSettings, apply_env_llm_priority, validate_path_within_root
from cine_pipeline.providers.asr import _release_gpu_memory
from cine_pipeline.schemas import (
    DubVoiceMode,
    HealthReport,
    PipelineJobConfig,
    PipelineStage,
    SpeakerVoiceAssignment,
    SubtitleSource,
    TranscriptRawResult,
    TranscriptSegment,
    VoiceBankEntry,
    VoiceEntryType,
    VoiceMatchResult,
)
from cine_pipeline.secrets_store import SecretsStore, is_secret_file
from cine_pipeline.stages.s04_llm_translate import load_translated_lines
from cine_pipeline.state import StateStore
from cine_pipeline.voice_bank.store import VoiceBankStore

JobRunner = Callable[
    [PipelineJobConfig, Path, AppSettings, StateStore, BlindLogger],
    None,
]

ALLOWED_ARTIFACTS: frozenset[str] = frozenset(
    {
        "output_final.mkv",
        "ru_subtitles.srt",
        "ru_subtitles.ass",
        "health_report.json",
    }
)
_NON_JOB_DIRS: frozenset[str] = frozenset({"uploads", "fixtures"})
_EXPECTED_STAGE_IDS: list[str] = [stage.value for stage in PipelineStage]
_SEGMENT_LIST_ADAPTER = TypeAdapter(list[TranscriptSegment])
_MAX_AUDIO_CLIP_SEC = 30.0

router = APIRouter(prefix="/jobs", tags=["jobs"])


class ReviewLineUpdate(BaseModel):
    """Single edited line payload for `POST /api/v1/jobs/{job_id}/review`."""

    id: int = Field(ge=0)
    ru_text: str | None = None
    voice_override: str | None = None
    voice_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _accept_segment_id_alias(cls, value: Any) -> Any:
        if isinstance(value, dict) and "id" not in value and "segment_id" in value:
            copied = dict(value)
            copied["id"] = copied["segment_id"]
            return copied
        return value


class ReviewSaveRequest(BaseModel):
    """Batch human-in-the-loop edits for translated lines and speaker/line voices."""

    lines: list[ReviewLineUpdate] = Field(default_factory=list)
    speaker_overrides: dict[str, str | None] = Field(default_factory=dict)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _get_voice_bank_store(request: Request, settings: AppSettings) -> VoiceBankStore:
    store = getattr(request.app.state, "voice_bank_store", None)
    if isinstance(store, VoiceBankStore):
        return store
    return VoiceBankStore(settings.voice_bank_dir)


def _load_en_texts_by_segment_id(job_dir: Path) -> dict[int, str]:
    repaired_path = job_dir / PipelineStage.LLM_TRANSLATE.value / "transcript_repaired.json"
    if repaired_path.is_file():
        try:
            segs = _SEGMENT_LIST_ADAPTER.validate_json(repaired_path.read_text(encoding="utf-8"))
            return {seg.id: seg.text for seg in segs}
        except Exception:
            pass
    raw_path = job_dir / "transcript_raw.json"
    if raw_path.is_file():
        try:
            raw = TranscriptRawResult.model_validate_json(raw_path.read_text(encoding="utf-8"))
            return {seg.id: seg.text for seg in raw.segments}
        except Exception:
            pass
    return {}


def _resolve_review_audio_path(job_dir: Path, state: StateStore | None = None) -> Path | None:
    candidates: list[Path] = []
    if state is not None:
        for st_name, art_name in (
            (PipelineStage.AUDIO_STEMS.value, "vocals_raw"),
            (PipelineStage.AUDIO_STEMS.value, "vocals_clean"),
            (PipelineStage.EXTRACT.value, "source_audio"),
            (PipelineStage.AUDIO_STEMS.value, "asr_16k_mono"),
        ):
            rel = state.get_artifact(st_name, art_name)
            if rel:
                with contextlib.suppress(ValueError):
                    candidates.append(validate_path_within_root(rel, job_dir))

    candidates.extend(
        (
            job_dir / PipelineStage.AUDIO_STEMS.value / "02_vocals_raw.wav",
            job_dir / PipelineStage.AUDIO_STEMS.value / "03_vocals_clean.wav",
            job_dir / PipelineStage.EXTRACT.value / "source_audio.wav",
            job_dir / PipelineStage.AUDIO_STEMS.value / "04_asr_16k_mono.wav",
        )
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _encode_pcm16_mono_wav(samples_mono: Any, sample_rate: int) -> bytes:
    clean = np.nan_to_num(samples_mono, nan=0.0, posinf=1.0, neginf=-1.0)
    pcm = (np.clip(clean, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _extract_wav_clip_bytes(audio_path: Path, start_sec: float, end_sec: float) -> bytes:
    """Slice `[start_sec, end_sec]` from *audio_path* into mono PCM16 WAV bytes."""
    try:
        sf: Any = importlib.import_module("soundfile")
    except ImportError:
        sf = None

    if sf is not None:
        try:
            with sf.SoundFile(str(audio_path), "r") as sf_obj:
                sr = int(sf_obj.samplerate)
                total_frames = int(len(sf_obj))
                if sr <= 0 or total_frames <= 0:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Source audio is empty",
                    )
                start_frame = max(0, int(round(start_sec * sr)))
                end_frame = min(total_frames, int(round(end_sec * sr)))
                if start_frame >= total_frames or end_frame <= start_frame:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Requested audio clip range is out of bounds",
                    )
                sf_obj.seek(start_frame)
                data = sf_obj.read(end_frame - start_frame, dtype="float32", always_2d=True)
                mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
                return _encode_pcm16_mono_wav(mono, sr)
        except HTTPException:
            raise
        except Exception:
            pass

    try:
        with wave.open(str(audio_path), "rb") as wf:
            sr = wf.getframerate()
            nframes = wf.getnframes()
            sampwidth = wf.getsampwidth()
            nchannels = wf.getnchannels()
            if sr <= 0 or nframes <= 0 or nchannels <= 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Source audio is empty",
                )
            start_frame = max(0, int(round(start_sec * sr)))
            end_frame = min(nframes, int(round(end_sec * sr)))
            if start_frame >= nframes or end_frame <= start_frame:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Requested audio clip range is out of bounds",
                )
            wf.setpos(start_frame)
            raw = wf.readframes(end_frame - start_frame)
            if sampwidth == 1:
                arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            elif sampwidth == 2:
                arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            elif sampwidth == 3:
                raw_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
                b0 = raw_bytes[:, 0].astype(np.int32)
                b1 = raw_bytes[:, 1].astype(np.int32) << 8
                b2 = raw_bytes[:, 2].astype(np.int32) << 16
                signed = ((b0 | b1 | b2) ^ 0x800000) - 0x800000
                arr = signed.astype(np.float32) / 8388608.0
            elif sampwidth == 4:
                arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
            else:
                raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
            if nchannels > 1:
                arr = arr.reshape(-1, nchannels).mean(axis=1)
            return _encode_pcm16_mono_wav(arr, sr)
    except HTTPException:
        raise
    except Exception:
        pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to slice audio clip",
        )
    dur_sec = max(0.05, end_sec - start_sec)
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{start_sec:.3f}",
                "-t",
                f"{dur_sec:.3f}",
                "-i",
                str(audio_path),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to slice audio clip",
        ) from exc
    if not proc.stdout:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Requested audio clip range produced empty output",
        )
    return proc.stdout


def _validate_media_input_path(raw_path: str, *, field_name: str, work_dir: Path) -> str:
    cleaned = raw_path.strip()
    if not cleaned or "\x00" in cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{field_name} must not be empty",
        )
    posix_parts = PurePosixPath(cleaned.replace("\\", "/")).parts
    if ".." in posix_parts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Path traversal ('..') is not permitted in {field_name}",
        )
    try:
        resolved = validate_path_within_root(cleaned, work_dir)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{field_name} must reside inside work_dir",
        ) from exc

    if is_secret_file(resolved) or any(is_secret_file(part) for part in resolved.parts):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Secret files are not permitted in {field_name}",
        )
    return str(resolved)


def _active_stages_for_job(
    cfg: PipelineJobConfig,
    stage_statuses: Mapping[str, str] | None = None,
) -> list[str]:
    active: list[str] = [
        PipelineStage.EXTRACT.value,
        PipelineStage.AUDIO_STEMS.value,
    ]
    statuses = stage_statuses or {}
    if cfg.enable_sub_sync:
        if cfg.subtitle_source == SubtitleSource.EXTERNAL_FILE:
            active.append(PipelineStage.SUB_SYNC.value)
        elif cfg.subtitle_source == SubtitleSource.INTERNAL_EMBEDDED:
            if cfg.enable_subtitles_extract:
                active.append(PipelineStage.SUB_SYNC.value)
            elif cfg.enable_asr_diarize:
                active.append(PipelineStage.ASR_DIARIZE.value)
        elif cfg.subtitle_source == SubtitleSource.ASR_ONLY:
            if cfg.enable_asr_diarize:
                active.append(PipelineStage.ASR_DIARIZE.value)
        else:
            # AUTO: choose S03b if external sub is set or S03b already started/finished
            if bool(cfg.external_subtitle_path) or PipelineStage.SUB_SYNC.value in statuses:
                active.append(PipelineStage.SUB_SYNC.value)
            elif cfg.enable_asr_diarize:
                active.append(PipelineStage.ASR_DIARIZE.value)
    elif cfg.enable_asr_diarize:
        active.append(PipelineStage.ASR_DIARIZE.value)

    if cfg.enable_translation:
        active.append(PipelineStage.LLM_TRANSLATE.value)
    if cfg.export_srt or cfg.export_ass:
        active.append(PipelineStage.SUBTITLES.value)
    if cfg.enable_tts_dub and cfg.dub_voice_mode == DubVoiceMode.VOICE_BANK:
        active.append(PipelineStage.VOICE_MATCH.value)
    if cfg.enable_tts_dub:
        active.append(PipelineStage.TTS_DUB.value)
    if cfg.enable_mux_mkv:
        active.append(PipelineStage.MIX_VIDEO.value)
    return active


def _resolve_job_dir(settings: AppSettings, job_id: str) -> Path:
    validate_safe_id(job_id, field_name="job_id")
    if job_id in _NON_JOB_DIRS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Reserved job_id '{job_id}'",
        )
    return validate_path_within_root(job_id, settings.work_dir)


def _read_job_config(job_dir: Path) -> PipelineJobConfig:
    cfg_path = job_dir / "job_config.json"
    if not cfg_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found",
        )
    return PipelineJobConfig.model_validate_json(cfg_path.read_text(encoding="utf-8"))


def _available_artifacts(job_dir: Path) -> list[str]:
    return sorted(name for name in ALLOWED_ARTIFACTS if (job_dir / name).is_file())


def _safe_relative_work_path(raw_path: str | None, work_dir: Path) -> str | None:
    """Return a relative POSIX path inside `work_dir` (or basename fallback) without host leaks."""
    if not raw_path or not raw_path.strip():
        return None
    cleaned = raw_path.strip()
    work_root = work_dir.resolve()
    candidate = Path(cleaned)
    if not candidate.is_absolute():
        candidate = work_root / candidate
    try:
        resolved = candidate.resolve()
        if resolved.is_relative_to(work_root):
            return resolved.relative_to(work_root).as_posix()
    except OSError:
        pass
    return Path(cleaned.replace("\\", "/")).name or None


def _read_sanitized_log_tail(
    log_path: Path,
    *,
    blind_mode: bool,
    limit: int = 100,
) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    lines = log_path.read_text(encoding="utf-8").splitlines()
    events: list[dict[str, Any]] = []
    for raw_line in lines[-limit:]:
        if not raw_line.strip():
            continue
        try:
            parsed = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            events.append(sanitize_log_record(parsed, blind_mode=blind_mode))
    return events


class JobManager:
    """Executes pipeline jobs in a thread pool and broadcasts async-safe SSE events."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        secrets: SecretsStore,
        job_runner: JobRunner | None = None,
        max_workers: int = 2,
    ) -> None:
        self._settings = settings
        self._secrets = secrets
        self._job_runner: JobRunner = job_runner or cli._execute_pipeline_stages
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="cine-job")
        self._lock = threading.Lock()
        self._active_futures: dict[str, Future[None]] = {}
        self._active_loggers: dict[str, BlindLogger] = {}
        self._runtime_statuses: dict[str, str] = {}
        self._runtime_errors: dict[str, str | None] = {}
        self._subscribers: dict[
            str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any] | None]]]
        ] = {}

    def is_running(self, job_id: str) -> bool:
        with self._lock:
            fut = self._active_futures.get(job_id)
            return fut is not None and not fut.done()

    def get_live_health(self, job_id: str) -> HealthReport | None:
        """Return a snapshot of the live in-memory `HealthReport` while *job_id* runs."""
        with self._lock:
            active_logger = self._active_loggers.get(job_id)
            if active_logger is None:
                return None
            return HealthReport.model_validate(active_logger.health.model_dump())

    def clear_runtime_state(self, job_id: str) -> None:
        """Clear cached terminal status/error for *job_id* after a stage reset."""
        with self._lock:
            self._runtime_statuses.pop(job_id, None)
            self._runtime_errors.pop(job_id, None)

    def subscribe(
        self, job_id: str
    ) -> tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any] | None]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        with self._lock:
            self._subscribers.setdefault(job_id, []).append((loop, queue))
        return (loop, queue)

    def unsubscribe(
        self,
        job_id: str,
        sub: tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any] | None]],
    ) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id)
            if not subs:
                return
            with contextlib.suppress(ValueError):
                subs.remove(sub)
            if not subs:
                self._subscribers.pop(job_id, None)

    def _publish(self, job_id: str, event: dict[str, Any] | None) -> None:
        with self._lock:
            subs = list(self._subscribers.get(job_id, ()))
        for loop, queue in subs:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(queue.put_nowait, event)

    def submit(self, job_cfg: PipelineJobConfig, job_dir: Path) -> None:
        """Queue *job_cfg* for background execution unless already active."""
        with self._lock:
            existing = self._active_futures.get(job_cfg.job_id)
            if existing is not None and not existing.done():
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Job '{job_cfg.job_id}' is already running",
                )
            self._runtime_statuses[job_cfg.job_id] = "queued"
            self._runtime_errors[job_cfg.job_id] = None
            future = self._executor.submit(self._run_worker, job_cfg, job_dir)
            self._active_futures[job_cfg.job_id] = future

    def _run_worker(self, job_cfg: PipelineJobConfig, job_dir: Path) -> None:
        job_id = job_cfg.job_id
        with self._lock:
            self._runtime_statuses[job_id] = "running"

        def _on_log_event(record: dict[str, Any]) -> None:
            if record.get("event") in (
                "stage_start",
                "stage_end",
                "stage_skipped",
                "error",
                "job_done",
            ):
                with contextlib.suppress(OSError):
                    logger.write_health_report(job_dir / "health_report.json")
            self._publish(job_id, sanitize_log_record(record, blind_mode=job_cfg.blind_mode))

        logger = BlindLogger(
            job_id=job_id,
            blind_mode=job_cfg.blind_mode,
            log_path=job_dir / "pipeline.log",
            on_event=_on_log_event,
        )
        with self._lock:
            self._active_loggers[job_id] = logger
        final_status = "done"
        error_type: str | None = None

        with StateStore(job_dir / "state.db") as state:
            logger.restore_from_state(state)
            logger.log_event("job_start", metrics={"blind_mode": job_cfg.blind_mode})
            try:
                self._job_runner(job_cfg, job_dir, self._settings, state, logger)
            except Exception as exc:
                final_status = "failed"
                error_type = type(exc).__name__
                for st_name, st_val in list(logger.health.stage_statuses.items()):
                    if st_val == "running":
                        logger.health.stage_statuses[st_name] = "failed"
                        state.mark_failed(st_name, error_code=error_type)
                logger.log_error(exc, error_code="job_failed")
            else:
                logger.log_event("job_done", metrics={"status": "done"})
            finally:
                _release_gpu_memory()
                logger.write_health_report(job_dir / "health_report.json")
                with self._lock:
                    self._active_loggers.pop(job_id, None)
                    self._runtime_statuses[job_id] = final_status
                    self._runtime_errors[job_id] = error_type
                end_event: dict[str, Any] = {
                    "event": "job_end",
                    "job_id": job_id,
                    "status": final_status,
                }
                if error_type is not None:
                    end_event["error_type"] = error_type
                self._publish(job_id, sanitize_log_record(end_event, blind_mode=job_cfg.blind_mode))
                self._publish(job_id, None)

    def get_job_status(self, job_id: str, job_dir: Path) -> dict[str, Any]:
        """Build a Zero-Spoiler status snapshot for *job_id*."""
        cfg = _read_job_config(job_dir)
        with StateStore(job_dir / "state.db") as state:
            raw_progress = state.get_progress()
            active_stages = _active_stages_for_job(cfg, raw_progress.get("stage_statuses"))
            progress = state.get_progress(active_stages)
            progress["active_stages"] = active_stages

        with self._lock:
            runtime_status = self._runtime_statuses.get(job_id)
            error_type = self._runtime_errors.get(job_id)

        stage_statuses: dict[str, str] = progress["stage_statuses"]
        if runtime_status in ("queued", "running") and self.is_running(job_id):
            overall_status = runtime_status
        elif "failed" in stage_statuses.values() or runtime_status == "failed":
            overall_status = "failed"
        elif (stage_statuses and len(progress["pending_stages"]) == 0) or runtime_status == "done":
            overall_status = "done"
        elif progress["completed_stages"]:
            overall_status = "partial"
        else:
            overall_status = "pending"

        safe_input_video = _safe_relative_work_path(cfg.input_video, self._settings.work_dir)
        safe_ext_sub = _safe_relative_work_path(
            cfg.external_subtitle_path, self._settings.work_dir
        )

        payload: dict[str, Any] = {
            "job_id": cfg.job_id,
            "status": overall_status,
            "blind_mode": cfg.blind_mode,
            "dub_voice_mode": cfg.dub_voice_mode.value,
            "subtitle_source": cfg.subtitle_source.value,
            "input_video": safe_input_video,
            "progress": progress,
            "artifacts": _available_artifacts(job_dir),
            "config": {
                "input_video": safe_input_video,
                "external_subtitle_path": safe_ext_sub,
                "enable_audio_cleanup": cfg.enable_audio_cleanup,
                "enable_subtitles_extract": cfg.enable_subtitles_extract,
                "enable_asr_diarize": cfg.enable_asr_diarize,
                "enable_sub_sync": cfg.enable_sub_sync,
                "enable_translation": cfg.enable_translation,
                "enable_tts_dub": cfg.enable_tts_dub,
                "mix_orig_vocals": cfg.mix_orig_vocals,
                "enable_video_cleanup": cfg.enable_video_cleanup,
                "enable_video_stabilize": cfg.enable_video_stabilize,
                "enable_auto_crop_screen": cfg.enable_auto_crop_screen,
                "enable_mux_mkv": cfg.enable_mux_mkv,
                "export_ass": cfg.export_ass,
                "export_srt": cfg.export_srt,
                "diarization_min_speakers": cfg.diarization_min_speakers,
                "diarization_max_speakers": cfg.diarization_max_speakers,
            },
        }
        if error_type is not None:
            payload["error_type"] = error_type
        return payload

    def shutdown(self) -> None:
        """Close subscribers and shut down the worker thread pool."""
        with self._lock:
            job_ids = list(self._subscribers.keys())
        for job_id in job_ids:
            self._publish(job_id, None)
        self._executor.shutdown(wait=True, cancel_futures=True)


def _get_job_manager(request: Request) -> JobManager:
    manager = getattr(request.app.state, "job_manager", None)
    if not isinstance(manager, JobManager):
        raise RuntimeError("JobManager is not initialized on app.state")
    return manager


@router.post("", status_code=status.HTTP_201_CREATED)
def create_job(
    request: Request,
    payload: dict[str, Any] = Body(...),  # noqa: B008
    start: bool = True,
) -> dict[str, Any]:
    """Create and optionally start a new pipeline job."""
    settings: AppSettings = request.app.state.settings
    job_manager = _get_job_manager(request)

    raw_payload = dict(payload)
    raw_job_id = str(raw_payload.get("job_id") or f"job_{uuid.uuid4().hex[:8]}").strip()
    validate_safe_id(raw_job_id, field_name="job_id")
    if raw_job_id in _NON_JOB_DIRS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Reserved job_id '{raw_job_id}'",
        )
    raw_payload["job_id"] = raw_job_id
    raw_payload["work_dir"] = str(settings.work_dir)
    raw_payload["voice_bank_dir"] = str(settings.voice_bank_dir)

    raw_input = raw_payload.get("input_video")
    if not isinstance(raw_input, str):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="input_video is required",
        )
    raw_payload["input_video"] = _validate_media_input_path(
        raw_input, field_name="input_video", work_dir=settings.work_dir
    )

    raw_ext_sub = raw_payload.get("external_subtitle_path")
    if isinstance(raw_ext_sub, str) and raw_ext_sub.strip():
        raw_payload["external_subtitle_path"] = _validate_media_input_path(
            raw_ext_sub, field_name="external_subtitle_path", work_dir=settings.work_dir
        )

    # Inherit saved work/models_profile.json unless caller explicitly provided models
    if "models" not in raw_payload or raw_payload["models"] is None:
        raw_payload["models"] = load_saved_models_profile(settings).model_dump(mode="json")

    try:
        job_cfg = PipelineJobConfig.model_validate(raw_payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(),
        ) from exc

    job_dir = _resolve_job_dir(settings, job_cfg.job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "job_config.json").write_text(
        job_cfg.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    with StateStore(job_dir / "state.db"):
        pass

    if start:
        job_manager.submit(job_cfg, job_dir)

    return job_manager.get_job_status(job_cfg.job_id, job_dir)


@router.get("")
def list_jobs(request: Request) -> dict[str, Any]:
    """List all initialized jobs inside `work_dir`."""
    settings: AppSettings = request.app.state.settings
    job_manager = _get_job_manager(request)
    jobs: list[dict[str, Any]] = []
    if settings.work_dir.exists():
        for child in sorted(settings.work_dir.iterdir(), key=lambda p: p.name):
            if not child.is_dir() or child.name.startswith(".") or child.name in _NON_JOB_DIRS:
                continue
            if not (child / "job_config.json").exists():
                continue
            jobs.append(job_manager.get_job_status(child.name, child))
    return {"jobs": jobs}


@router.get("/{job_id}")
def get_job(job_id: str, request: Request) -> dict[str, Any]:
    """Return Zero-Spoiler job status and progress for *job_id*."""
    settings: AppSettings = request.app.state.settings
    job_manager = _get_job_manager(request)
    job_dir = _resolve_job_dir(settings, job_id)
    return job_manager.get_job_status(job_id, job_dir)


def _sync_job_models_from_profile(
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    settings: AppSettings,
) -> PipelineJobConfig:
    """Sync *job_cfg.models* with `work/models_profile.json` and env LLM URL priority on resume."""
    if models_profile_path(settings).exists():
        latest_models = load_saved_models_profile(settings)
    else:
        latest_models = apply_env_llm_priority(job_cfg.models, settings)
    old_dump = job_cfg.models.model_dump(mode="json")
    new_dump = latest_models.model_dump(mode="json")
    if old_dump == new_dump:
        return job_cfg

    changed_stages = [
        key for key in latest_models.all_stages() if old_dump.get(key) != new_dump.get(key)
    ]
    vram_changed = old_dump.get("vram_policy") != new_dump.get("vram_policy")
    updated_cfg = job_cfg.model_copy(update={"models": latest_models})

    cfg_path = job_dir / "job_config.json"
    fd, tmp_name = tempfile.mkstemp(dir=str(job_dir), prefix=".job_config.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(updated_cfg.model_dump_json(indent=2) + "\n")
        os.replace(tmp_path, cfg_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    sync_metrics: dict[str, Any] = {
        "changed_stages": len(changed_stages),
        "vram_policy_changed": vram_changed,
        "llm_changed": "llm" in changed_stages,
    }
    if not updated_cfg.blind_mode:
        sync_metrics["llm_provider_id"] = latest_models.llm.provider_id
        sync_metrics["llm_model_name"] = latest_models.llm.model_name

    logger = BlindLogger(
        job_id=updated_cfg.job_id,
        blind_mode=updated_cfg.blind_mode,
        log_path=job_dir / "pipeline.log",
    )
    logger.log_event("models_profile_synced", metrics=sync_metrics)
    return updated_cfg


@router.post("/{job_id}/resume")
def resume_job(job_id: str, request: Request) -> dict[str, Any]:
    """Resume remaining stages/chunks for an existing job."""
    settings: AppSettings = request.app.state.settings
    job_manager = _get_job_manager(request)
    job_dir = _resolve_job_dir(settings, job_id)
    job_cfg = _sync_job_models_from_profile(_read_job_config(job_dir), job_dir, settings)
    job_manager.submit(job_cfg, job_dir)
    return job_manager.get_job_status(job_id, job_dir)


@router.post("/{job_id}/reset/{stage}")
def reset_job_stage(job_id: str, stage: str, request: Request) -> dict[str, Any]:
    """Reset a single stage checkpoint in `state.db` when the job is idle."""
    settings: AppSettings = request.app.state.settings
    job_manager = _get_job_manager(request)
    job_dir = _resolve_job_dir(settings, job_id)
    cfg = _read_job_config(job_dir)

    if stage not in _EXPECTED_STAGE_IDS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown pipeline stage '{stage}'",
        )
    if job_manager.is_running(job_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot reset stage while job '{job_id}' is running",
        )
    with StateStore(job_dir / "state.db") as state:
        state.reset_stage(stage, cascade=True)
        restored_logger = BlindLogger(job_id=cfg.job_id, blind_mode=cfg.blind_mode)
        restored_logger.restore_from_state(state)
        restored_logger.write_health_report(job_dir / "health_report.json")
    job_manager.clear_runtime_state(job_id)

    return job_manager.get_job_status(job_id, job_dir)


@router.get("/{job_id}/review")
def get_job_review(job_id: str, request: Request) -> dict[str, Any]:
    """Return translated lines, EN reference text, voice assignments, and voice bank options."""
    settings: AppSettings = request.app.state.settings
    job_dir = _resolve_job_dir(settings, job_id)
    cfg = _read_job_config(job_dir)

    lines_path = job_dir / "translated_lines.json"
    if not lines_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Translated lines are not ready yet (complete S04 first)",
        )

    lines = sorted(
        load_translated_lines(lines_path),
        key=lambda ln: (ln.start, ln.end, ln.segment_id),
    )
    en_texts = _load_en_texts_by_segment_id(job_dir)

    voice_map: VoiceMatchResult | None = None
    map_path = job_dir / "speaker_voice_map.json"
    if map_path.is_file():
        voice_map = VoiceMatchResult.model_validate_json(map_path.read_text(encoding="utf-8"))

    assignments_by_speaker: dict[str, SpeakerVoiceAssignment] = (
        {a.speaker_id: a for a in voice_map.assignments} if voice_map is not None else {}
    )
    map_line_overrides: dict[str, str] = (
        dict(voice_map.line_voice_overrides) if voice_map is not None else {}
    )

    store = _get_voice_bank_store(request, settings)
    manifest = store.load_manifest()
    entries_by_id: dict[str, VoiceBankEntry] = {e.id: e for e in manifest.entries}
    ordered_entries = sorted(
        manifest.entries,
        key=lambda e: (
            0 if e.entry_type == VoiceEntryType.CAST else 1,
            e.display_name.lower(),
            e.id,
        ),
    )
    available_voices = [
        {
            "id": e.id,
            "display_name": e.display_name,
            "entry_type": e.entry_type.value,
            "gender": e.gender,
            "age_group": e.age_group,
            "is_rumor": e.is_rumor,
        }
        for e in ordered_entries
    ]

    with StateStore(job_dir / "state.db") as state:
        has_audio = _resolve_review_audio_path(job_dir, state) is not None

    review_lines: list[dict[str, Any]] = []
    for line in lines:
        assign = assignments_by_speaker.get(line.speaker)
        speaker_voice_id = assign.voice_entry_id if assign is not None else None
        effective_override = line.voice_override or map_line_overrides.get(str(line.segment_id))
        effective_voice_id = effective_override or speaker_voice_id
        entry_meta = entries_by_id.get(effective_voice_id) if effective_voice_id else None
        entry_type = entry_meta.entry_type.value if entry_meta is not None else None

        review_lines.append(
            {
                "id": line.segment_id,
                "segment_id": line.segment_id,
                "start": line.start,
                "end": line.end,
                "speaker_id": line.speaker,
                "en_text": en_texts.get(line.segment_id, ""),
                "ru_text": line.text_ru,
                "voice_id": effective_voice_id,
                "speaker_voice_id": speaker_voice_id,
                "voice_override": effective_override,
                "cast_id": (
                    effective_voice_id if entry_type == VoiceEntryType.CAST.value else None
                ),
                "archetype": (
                    effective_voice_id if entry_type == VoiceEntryType.ARCHETYPE.value else None
                ),
                "entry_type": entry_type,
                "match_method": (
                    "manual_override"
                    if effective_override
                    else (assign.match_method if assign is not None else cfg.dub_voice_mode.value)
                ),
            }
        )

    speaker_assignments = [
        {
            "speaker_id": spk_id,
            "voice_entry_id": assign.voice_entry_id,
            "is_fallback_archetype": assign.is_fallback_archetype,
            "match_method": assign.match_method,
        }
        for spk_id, assign in sorted(assignments_by_speaker.items())
    ]

    return {
        "job_id": job_id,
        "dub_voice_mode": cfg.dub_voice_mode.value,
        "has_audio": has_audio,
        "lines": review_lines,
        "speaker_assignments": speaker_assignments,
        "available_voices": available_voices,
    }


@router.get("/{job_id}/audio_clip")
def get_job_audio_clip(
    job_id: str,
    request: Request,
    start: float = Query(..., ge=0.0),
    end: float = Query(..., gt=0.0),
) -> Response:
    """Return a short mono PCM16 WAV clip `[start, end]` from the job's source/vocals audio."""
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid time range: require 0 <= start < end",
        )
    if (end - start) > _MAX_AUDIO_CLIP_SEC:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Audio clip duration must not exceed {_MAX_AUDIO_CLIP_SEC:.0f}s",
        )

    settings: AppSettings = request.app.state.settings
    job_dir = _resolve_job_dir(settings, job_id)
    _read_job_config(job_dir)

    with StateStore(job_dir / "state.db") as state:
        audio_path = _resolve_review_audio_path(job_dir, state)
    if audio_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No source audio available for this job",
        )

    wav_bytes = _extract_wav_clip_bytes(audio_path, start, end)
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


def _recompute_voice_map_counts(
    voice_map: VoiceMatchResult,
    entries_by_id: dict[str, VoiceBankEntry],
) -> VoiceMatchResult:
    matched_cast = 0
    fallback_arch = 0
    matched_rumor = 0
    for assign in voice_map.assignments:
        if not assign.voice_entry_id:
            continue
        entry = entries_by_id.get(assign.voice_entry_id)
        is_arch = (
            entry.entry_type == VoiceEntryType.ARCHETYPE
            if entry is not None
            else assign.is_fallback_archetype
        )
        if is_arch:
            fallback_arch += 1
        else:
            matched_cast += 1
            if assign.is_rumor:
                matched_rumor += 1
    return voice_map.model_copy(
        update={
            "total_speakers": len(voice_map.assignments),
            "matched_cast_count": matched_cast,
            "fallback_archetype_count": fallback_arch,
            "matched_rumor_count": matched_rumor,
        }
    )


@router.post("/{job_id}/review")
def save_job_review(
    job_id: str,
    payload: ReviewSaveRequest,
    request: Request,
) -> dict[str, Any]:
    """Atomically save line text/voice edits, update voice map, and reset S04b/S05/S06."""
    settings: AppSettings = request.app.state.settings
    job_manager = _get_job_manager(request)
    job_dir = _resolve_job_dir(settings, job_id)
    cfg = _read_job_config(job_dir)

    if job_manager.is_running(job_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot save review edits while job '{job_id}' is running",
        )

    lines_path = job_dir / "translated_lines.json"
    if not lines_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Translated lines are not ready yet (complete S04 first)",
        )

    existing_lines = load_translated_lines(lines_path)
    lines_by_id = {ln.segment_id: ln for ln in existing_lines}

    store = _get_voice_bank_store(request, settings)
    manifest = store.load_manifest()
    entries_by_id: dict[str, VoiceBankEntry] = {e.id: e for e in manifest.entries}

    map_path = job_dir / "speaker_voice_map.json"
    voice_map: VoiceMatchResult | None = None
    if map_path.is_file():
        voice_map = VoiceMatchResult.model_validate_json(map_path.read_text(encoding="utf-8"))

    # Validate all requested updates before writing anything.
    for spk_id, spk_voice in payload.speaker_overrides.items():
        if not spk_id.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Speaker ID in speaker_overrides must not be empty",
            )
        if spk_voice is not None:
            clean_v = spk_voice.strip()
            if clean_v and clean_v not in entries_by_id:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unknown voice_bank entry '{clean_v}'",
                )

    for upd in payload.lines:
        if upd.id not in lines_by_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown line segment_id '{upd.id}'",
            )
        if upd.ru_text is not None and not upd.ru_text.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"ru_text must not be empty for segment {upd.id}",
            )
        has_voice_field = (
            "voice_override" in upd.model_fields_set or "voice_id" in upd.model_fields_set
        )
        if has_voice_field:
            raw_v = upd.voice_override if "voice_override" in upd.model_fields_set else upd.voice_id
            if raw_v is not None:
                clean_v = raw_v.strip()
                if clean_v and clean_v not in entries_by_id:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Unknown voice_bank entry '{clean_v}'",
                    )

    if voice_map is None and (
        payload.speaker_overrides
        or any(
            (
                ("voice_override" in u.model_fields_set and u.voice_override)
                or ("voice_id" in u.model_fields_set and u.voice_id)
            )
            for u in payload.lines
        )
    ):
        voice_map = VoiceMatchResult()

    assignments_by_speaker: dict[str, SpeakerVoiceAssignment] = (
        {a.speaker_id: a for a in voice_map.assignments} if voice_map is not None else {}
    )
    assignment_order: list[str] = (
        [a.speaker_id for a in voice_map.assignments] if voice_map is not None else []
    )

    def _set_speaker_assignment(speaker_id: str, entry_id: str | None) -> None:
        if entry_id is None:
            if speaker_id in assignments_by_speaker:
                assignments_by_speaker[speaker_id] = assignments_by_speaker[speaker_id].model_copy(
                    update={
                        "voice_entry_id": None,
                        "is_fallback_archetype": False,
                        "is_rumor": False,
                        "match_method": "manual_override",
                        "pitch_semitones": 0.0,
                    }
                )
            return
        entry = entries_by_id[entry_id]
        is_arch = entry.entry_type == VoiceEntryType.ARCHETYPE
        if speaker_id in assignments_by_speaker:
            assignments_by_speaker[speaker_id] = assignments_by_speaker[speaker_id].model_copy(
                update={
                    "voice_entry_id": entry_id,
                    "is_fallback_archetype": is_arch,
                    "is_rumor": entry.is_rumor,
                    "match_method": "manual_override",
                    "pitch_semitones": 0.0,
                }
            )
        else:
            assignments_by_speaker[speaker_id] = SpeakerVoiceAssignment(
                speaker_id=speaker_id,
                voice_entry_id=entry_id,
                is_fallback_archetype=is_arch,
                is_rumor=entry.is_rumor,
                match_method="manual_override",
                pitch_semitones=0.0,
            )
            assignment_order.append(speaker_id)

    for spk_id, spk_voice in payload.speaker_overrides.items():
        spk_entry_id: str | None = (
            spk_voice.strip() if isinstance(spk_voice, str) and spk_voice.strip() else None
        )
        _set_speaker_assignment(spk_id, spk_entry_id)
        for seg_id, ln in list(lines_by_id.items()):
            if ln.speaker == spk_id:
                lines_by_id[seg_id] = ln.model_copy(update={"voice_override": None})

    edited_text_count = 0
    for upd in payload.lines:
        cur = lines_by_id[upd.id]
        updates: dict[str, Any] = {}
        if upd.ru_text is not None:
            clean_text = upd.ru_text.strip()
            if clean_text != cur.text_ru:
                updates["text_ru"] = clean_text
                updates["accented_text_ru"] = None
                edited_text_count += 1

        has_voice_field = (
            "voice_override" in upd.model_fields_set or "voice_id" in upd.model_fields_set
        )
        if has_voice_field:
            raw_v = upd.voice_override if "voice_override" in upd.model_fields_set else upd.voice_id
            chosen = raw_v.strip() if isinstance(raw_v, str) and raw_v.strip() else None
            assign = assignments_by_speaker.get(cur.speaker)
            speaker_default = assign.voice_entry_id if assign is not None else None
            if chosen is None or chosen == speaker_default:
                updates["voice_override"] = None
            else:
                updates["voice_override"] = chosen

        if updates:
            lines_by_id[upd.id] = cur.model_copy(update=updates)

    updated_lines = [lines_by_id[ln.segment_id] for ln in existing_lines]

    # Consolidate uniform per-line overrides into speaker assignment when all lines match.
    if voice_map is not None:
        lines_by_speaker: dict[str, list[int]] = {}
        for idx, ln in enumerate(updated_lines):
            lines_by_speaker.setdefault(ln.speaker, []).append(idx)

        for spk_id, indices in lines_by_speaker.items():
            assign = assignments_by_speaker.get(spk_id)
            speaker_default = assign.voice_entry_id if assign is not None else None
            effective_voices = {
                updated_lines[i].voice_override or speaker_default for i in indices
            }
            if len(effective_voices) == 1:
                only_voice = next(iter(effective_voices))
                if only_voice is not None and only_voice != speaker_default:
                    _set_speaker_assignment(spk_id, only_voice)
                    for i in indices:
                        updated_lines[i] = updated_lines[i].model_copy(
                            update={"voice_override": None}
                        )

        line_overrides_map = {
            str(ln.segment_id): ln.voice_override
            for ln in updated_lines
            if ln.voice_override
        }
        voice_map = voice_map.model_copy(
            update={
                "assignments": [assignments_by_speaker[sid] for sid in assignment_order],
                "line_voice_overrides": line_overrides_map,
            }
        )
        voice_map = _recompute_voice_map_counts(voice_map, entries_by_id)

    _atomic_write_text(
        lines_path,
        json.dumps(
            [ln.model_dump(mode="json") for ln in updated_lines],
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )

    if voice_map is not None:
        serialized_map = voice_map.model_dump_json(indent=2) + "\n"
        _atomic_write_text(map_path, serialized_map)
        s04c_dir = job_dir / PipelineStage.VOICE_MATCH.value
        s04c_summary = s04c_dir / "summary.json"
        if s04c_summary.exists() or s04c_dir.is_dir():
            _atomic_write_text(s04c_summary, serialized_map)

    with StateStore(job_dir / "state.db") as state:
        reset_sub = state.reset_stage(PipelineStage.SUBTITLES.value, cascade=True)
        reset_tts = state.reset_stage(PipelineStage.TTS_DUB.value, cascade=True)
        stages_reset = sorted(set(reset_sub) | set(reset_tts))
        restored_logger = BlindLogger(job_id=cfg.job_id, blind_mode=cfg.blind_mode)
        restored_logger.restore_from_state(state)
        restored_logger.write_health_report(job_dir / "health_report.json")
    job_manager.clear_runtime_state(job_id)

    override_count = sum(1 for ln in updated_lines if ln.voice_override)
    audit_logger = BlindLogger(
        job_id=cfg.job_id,
        blind_mode=cfg.blind_mode,
        log_path=job_dir / "pipeline.log",
    )
    audit_logger.log_event(
        "review_saved",
        metrics={
            "edited_lines": edited_text_count,
            "voice_overrides": override_count,
            "stages_reset": len(stages_reset),
        },
    )

    status_payload = job_manager.get_job_status(job_id, job_dir)
    status_payload["review_saved"] = True
    status_payload["edited_lines"] = edited_text_count
    status_payload["voice_overrides_count"] = override_count
    status_payload["stages_reset"] = stages_reset
    return status_payload


@router.get("/{job_id}/health")
def get_job_health(job_id: str, request: Request) -> HealthReport:
    """Return validated numeric `HealthReport` for *job_id*."""
    settings: AppSettings = request.app.state.settings
    job_manager = _get_job_manager(request)
    job_dir = _resolve_job_dir(settings, job_id)
    cfg = _read_job_config(job_dir)

    live_health = job_manager.get_live_health(job_id)
    if live_health is not None:
        return live_health

    report_path = job_dir / "health_report.json"
    if report_path.exists():
        return HealthReport.model_validate_json(report_path.read_text(encoding="utf-8"))

    with StateStore(job_dir / "state.db") as state:
        restored_logger = BlindLogger(job_id=cfg.job_id, blind_mode=cfg.blind_mode)
        return restored_logger.restore_from_state(state)


@router.get("/{job_id}/artifacts/{name:path}")
def download_job_artifact(job_id: str, name: str, request: Request) -> FileResponse:
    """Download a whitelisted output artifact with strict path-traversal protection."""
    settings: AppSettings = request.app.state.settings
    job_dir = _resolve_job_dir(settings, job_id)
    _read_job_config(job_dir)

    if not name or "\x00" in name or "\\" in name or "/" in name or ".." in name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid artifact name",
        )
    try:
        target_path = validate_path_within_root(name, job_dir)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    if name not in ALLOWED_ARTIFACTS:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Artifact '{name}' is not downloadable",
        )
    if not target_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Artifact '{name}' not found",
        )
    return FileResponse(path=target_path, filename=name)


@router.get("/{job_id}/events")
async def stream_job_events(
    job_id: str,
    request: Request,
    keepalive_sec: float = 15.0,
    once: bool = False,
) -> StreamingResponse:
    """Stream Zero-Spoiler job progress events via SSE (`text/event-stream`)."""
    settings: AppSettings = request.app.state.settings
    job_manager = _get_job_manager(request)
    job_dir = _resolve_job_dir(settings, job_id)
    cfg = _read_job_config(job_dir)

    async def event_generator() -> AsyncIterator[str]:
        sub = job_manager.subscribe(job_id)
        _loop, sub_queue = sub
        try:
            snapshot = job_manager.get_job_status(job_id, job_dir)
            yield f"event: snapshot\ndata: {json.dumps(snapshot, ensure_ascii=False)}\n\n"

            for rec in _read_sanitized_log_tail(
                job_dir / "pipeline.log", blind_mode=cfg.blind_mode
            ):
                ev_name = str(rec.get("event", "telemetry"))
                yield f"event: {ev_name}\ndata: {json.dumps(rec, ensure_ascii=False)}\n\n"

            current_status = snapshot["status"]
            is_terminal = current_status in ("done", "failed")
            if once or (not job_manager.is_running(job_id) and is_terminal):
                end_payload = {
                    "event": "job_end",
                    "job_id": job_id,
                    "status": current_status,
                }
                if "error_type" in snapshot:
                    end_payload["error_type"] = snapshot["error_type"]
                yield f"event: job_end\ndata: {json.dumps(end_payload, ensure_ascii=False)}\n\n"
                return

            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(sub_queue.get(), timeout=keepalive_sec)
                except TimeoutError:
                    yield ": ping\n\n"
                    continue

                if event is None:
                    break

                clean_event = sanitize_log_record(event, blind_mode=cfg.blind_mode)
                ev_name = str(clean_event.get("event", "telemetry"))
                yield f"event: {ev_name}\ndata: {json.dumps(clean_event, ensure_ascii=False)}\n\n"
                if ev_name == "job_end":
                    break
        finally:
            job_manager.unsubscribe(job_id, sub)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
