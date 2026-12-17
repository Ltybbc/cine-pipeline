"""Zero-Spoiler telemetry logger and `health_report.json` generator."""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from cine_pipeline.schemas import HealthReport

if TYPE_CHECKING:
    from cine_pipeline.state import StateStore

_SAFE_CODE_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,64}$")
_SAFE_STRING_KEYS: frozenset[str] = frozenset(
    {"stage", "status", "event", "error_type", "error_code", "reason"}
)


def _sanitize_numeric_box(value: Any) -> dict[str, int] | None:
    if not isinstance(value, Mapping):
        return None
    if not set(value.keys()).issubset({"x", "y", "w", "h"}):
        return None
    out: dict[str, int] = {}
    for k, v in value.items():
        if isinstance(v, bool) or not isinstance(v, int):
            return None
        out[str(k)] = int(v)
    return out
_ALLOWED_GENDER_KEYS: frozenset[str] = frozenset(
    {"male", "female", "child", "nonbinary", "unknown"}
)
_NUMERIC_HEALTH_FIELDS: frozenset[str] = frozenset(
    {
        "total_segments",
        "suspect_segments",
        "repaired_segments",
        "dropped_hallucinations",
        "translated_lines",
        "llm_retries",
        "overflow_lines",
        "tts_segments_synthesized",
        "atempo_clamped_count",
        "speakers_detected",
        "voice_bank_matched",
        "voice_bank_archetypes_assigned",
        "voice_bank_anchored_count",
        "voice_bank_reassignments",
        "voice_bank_line_overrides_count",
        "untranslated_critical_count",
        "error_count",
        "warning_count",
    }
)
_FLOAT_HEALTH_FIELDS: frozenset[str] = frozenset(
    {"speech_coverage_pct", "mean_atempo", "voice_bank_early_exit_minute"}
)
_BOOL_HEALTH_FIELDS: frozenset[str] = frozenset(
    {"speaker_collapse_warning", "high_suspect_rate_warning"}
)


def _sanitize_gender_distribution(raw: Mapping[str, Any]) -> dict[str, int]:
    cleaned: dict[str, int] = {}
    for key, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        norm_key = str(key).strip().lower()
        safe_key = norm_key if norm_key in _ALLOWED_GENDER_KEYS else "unknown"
        cleaned[safe_key] = cleaned.get(safe_key, 0) + max(0, int(value))
    return cleaned


def _safe_identifier(value: str, *, blind_mode: bool, fallback: str = "redacted") -> str:
    if not blind_mode:
        return value
    if _SAFE_CODE_RE.match(value):
        return value
    return fallback


def sanitize_log_record(
    record: Mapping[str, Any],
    *,
    blind_mode: bool = True,
) -> dict[str, Any]:
    """Return a copy of *record* with all non-numeric spoiler fields stripped in blind mode."""
    if not blind_mode:
        return dict(record)

    sanitized: dict[str, Any] = {}
    if isinstance(record.get("ts"), str):
        sanitized["ts"] = record["ts"]
    if isinstance(record.get("job_id"), str):
        sanitized["job_id"] = _safe_identifier(record["job_id"], blind_mode=True, fallback="job")
    if isinstance(record.get("event"), str):
        sanitized["event"] = _safe_identifier(record["event"], blind_mode=True, fallback="event")
    if isinstance(record.get("stage"), str):
        sanitized["stage"] = _safe_identifier(record["stage"], blind_mode=True, fallback="stage")
    if isinstance(record.get("status"), str):
        sanitized["status"] = _safe_identifier(record["status"], blind_mode=True, fallback="status")
    if isinstance(record.get("error_type"), str):
        sanitized["error_type"] = _safe_identifier(
            record["error_type"], blind_mode=True, fallback="Error"
        )

    raw_metrics = record.get("metrics")
    if isinstance(raw_metrics, Mapping):
        clean_metrics: dict[str, Any] = {}
        for key, value in raw_metrics.items():
            safe_key = _safe_identifier(str(key), blind_mode=True, fallback="metric")
            if safe_key == "candidate_box":
                if value is None:
                    clean_metrics[safe_key] = None
                else:
                    box = _sanitize_numeric_box(value)
                    clean_metrics[safe_key] = box if box is not None else "[REDACTED]"
            elif isinstance(value, bool | int | float) or (
                isinstance(value, str)
                and safe_key in _SAFE_STRING_KEYS
                and _SAFE_CODE_RE.match(value)
            ):
                clean_metrics[safe_key] = value
            else:
                clean_metrics[safe_key] = "[REDACTED]"
        if clean_metrics:
            sanitized["metrics"] = clean_metrics

    return sanitized


class BlindLogger:
    """Structured telemetry logger that suppresses all spoilers when `blind_mode=True`."""

    def __init__(
        self,
        *,
        job_id: str = "default",
        blind_mode: bool = True,
        log_path: Path | None = None,
        stream: TextIO | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.job_id = job_id
        self.blind_mode = blind_mode
        self.log_path = log_path
        self._stream = stream
        self._on_event = on_event
        self.health = HealthReport(job_id=job_id, blind_mode=blind_mode)

    def _sanitize_metrics(self, metrics: Mapping[str, Any]) -> dict[str, Any]:
        sanitized: dict[str, Any] = {}
        for key, value in metrics.items():
            safe_key = _safe_identifier(str(key), blind_mode=self.blind_mode, fallback="metric")
            if safe_key == "candidate_box":
                if value is None:
                    sanitized[safe_key] = None
                else:
                    box = _sanitize_numeric_box(value)
                    if box is not None:
                        sanitized[safe_key] = box
                    else:
                        sanitized[safe_key] = "[REDACTED]" if self.blind_mode else str(value)
            elif isinstance(value, bool | int | float):
                sanitized[safe_key] = value
            elif isinstance(value, str):
                if not self.blind_mode or (
                    safe_key in _SAFE_STRING_KEYS and _SAFE_CODE_RE.match(value)
                ):
                    sanitized[safe_key] = value
                else:
                    sanitized[safe_key] = "[REDACTED]"
            else:
                sanitized[safe_key] = "[REDACTED]" if self.blind_mode else str(value)
        return sanitized

    def _emit(self, record: dict[str, Any]) -> dict[str, Any]:
        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        target_stream = self._stream if self._stream is not None else sys.stdout
        target_stream.write(line + "\n")
        target_stream.flush()
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        if self._on_event is not None:
            with contextlib.suppress(Exception):
                self._on_event(dict(record))
        return record

    def log_event(
        self,
        event: str,
        *,
        stage: str | None = None,
        metrics: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Emit a structured telemetry event, redacting non-numeric data in blind mode."""
        record: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "job_id": _safe_identifier(self.job_id, blind_mode=self.blind_mode, fallback="job"),
            "event": _safe_identifier(event, blind_mode=self.blind_mode, fallback="event"),
        }
        if stage is not None:
            record["stage"] = _safe_identifier(stage, blind_mode=self.blind_mode, fallback="stage")
        if metrics:
            record["metrics"] = self._sanitize_metrics(metrics)
        return self._emit(record)

    def log_stage_start(self, stage: str) -> None:
        """Record stage start telemetry."""
        safe_stage = _safe_identifier(stage, blind_mode=self.blind_mode, fallback="stage")
        self.health.stage_statuses[safe_stage] = "running"
        self.log_event("stage_start", stage=safe_stage)

    def log_stage_end(
        self,
        stage: str,
        *,
        duration_sec: float,
        status: str = "done",
        metrics: Mapping[str, Any] | None = None,
    ) -> None:
        """Record stage completion telemetry and update HealthReport duration/status."""
        safe_stage = _safe_identifier(stage, blind_mode=self.blind_mode, fallback="stage")
        safe_status = _safe_identifier(status, blind_mode=self.blind_mode, fallback="done")
        rounded = round(max(0.0, duration_sec), 4)
        self.health.stage_durations_sec[safe_stage] = rounded
        self.health.stage_statuses[safe_stage] = safe_status
        payload: dict[str, Any] = {"duration_sec": rounded, "status": safe_status}
        if metrics:
            payload.update(metrics)
        self.log_event("stage_end", stage=safe_stage, metrics=payload)

    def log_chunk_progress(
        self,
        stage: str,
        chunk_index: int,
        total_chunks: int,
        *,
        duration_sec: float | None = None,
    ) -> None:
        """Emit numeric chunk progress telemetry."""
        payload: dict[str, Any] = {
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
        }
        if duration_sec is not None:
            payload["duration_sec"] = round(max(0.0, duration_sec), 4)
        self.log_event("chunk_progress", stage=stage, metrics=payload)

    def log_text(self, message: str, *, stage: str | None = None) -> None:
        """Log free-form text only when `blind_mode=False`; otherwise emit redaction marker."""
        if self.blind_mode:
            self.log_event(
                "text_suppressed",
                stage=stage,
                metrics={"status": "redacted", "char_len": len(message)},
            )
            return
        self._emit(
            {
                "ts": datetime.now(UTC).isoformat(),
                "job_id": self.job_id,
                "event": "text",
                "stage": stage,
                "message": message,
            }
        )

    def log_warning(
        self,
        code: str,
        *,
        stage: str | None = None,
        detail: str | None = None,
    ) -> None:
        """Increment warning count and emit telemetry without leaking *detail* in blind mode."""
        self.health.warning_count += 1
        metrics: dict[str, Any] = {"warning_count": self.health.warning_count}
        if not self.blind_mode and detail is not None:
            metrics["detail"] = detail
        safe_code = _safe_identifier(code, blind_mode=self.blind_mode, fallback="warning")
        self.log_event(safe_code, stage=stage, metrics=metrics)

    def log_error(
        self,
        exc: BaseException,
        *,
        stage: str | None = None,
        error_code: str = "stage_error",
    ) -> None:
        """Increment error count and emit only exception type (never `str(exc)` in blind mode)."""
        self.health.error_count += 1
        metrics: dict[str, Any] = {
            "error_type": type(exc).__name__,
            "error_code": _safe_identifier(error_code, blind_mode=self.blind_mode),
            "error_count": self.health.error_count,
        }
        if not self.blind_mode:
            metrics["detail"] = str(exc)
        self.log_event("error", stage=stage, metrics=metrics)

    def update_health(self, **health_fields: Any) -> None:
        """Update numeric, boolean, and Zero-Spoiler diagnostic fields on `HealthReport`."""
        for key, value in health_fields.items():
            if key in _NUMERIC_HEALTH_FIELDS:
                setattr(self.health, key, max(0, int(value)))
            elif key in _FLOAT_HEALTH_FIELDS:
                fval = float(value)
                if key == "speech_coverage_pct":
                    fval = min(100.0, max(0.0, fval))
                elif key == "mean_atempo":
                    fval = max(0.1, fval)
                setattr(self.health, key, round(fval, 4))
            elif key in _BOOL_HEALTH_FIELDS:
                setattr(self.health, key, bool(value))
            elif key == "gender_distribution" and isinstance(value, Mapping):
                setattr(self.health, key, _sanitize_gender_distribution(value))
            elif key == "auto_crop_box":
                if value is None:
                    setattr(self.health, key, None)
                elif isinstance(value, Mapping):
                    clean_box: dict[str, int] = {}
                    for bk in ("x", "y", "w", "h"):
                        bv = value.get(bk)
                        if isinstance(bv, int | float) and not isinstance(bv, bool):
                            clean_box[bk] = max(0, int(bv))
                    setattr(self.health, key, clean_box if len(clean_box) == 4 else None)
            else:
                raise ValueError(f"Unsupported HealthReport numeric field: {key}")

    def restore_from_state(self, state: StateStore) -> HealthReport:
        """Restore cumulative `HealthReport` counters and durations from `state.db`."""
        self.health = HealthReport(job_id=self.job_id, blind_mode=self.blind_mode)
        for rec in state.get_stage_records():
            stage_name = _safe_identifier(
                str(rec["stage"]),
                blind_mode=self.blind_mode,
                fallback="stage",
            )
            stage_status = _safe_identifier(
                str(rec["status"]),
                blind_mode=self.blind_mode,
                fallback="status",
            )
            self.health.stage_statuses[stage_name] = stage_status
            if rec.get("duration_sec") is not None:
                self.health.stage_durations_sec[stage_name] = round(
                    max(0.0, float(rec["duration_sec"])), 4
                )
            if rec.get("status") != "done":
                continue
            metrics = rec.get("metrics")
            if not isinstance(metrics, Mapping):
                continue
            updatable: dict[str, Any] = {}
            for m_key, m_val in metrics.items():
                if (
                    m_key in _NUMERIC_HEALTH_FIELDS
                    or m_key in _FLOAT_HEALTH_FIELDS
                    or m_key in _BOOL_HEALTH_FIELDS
                    or m_key in ("gender_distribution", "auto_crop_box")
                ):
                    updatable[m_key] = m_val
            if updatable:
                self.update_health(**updatable)
        return self.health

    def write_health_report(self, output_path: Path) -> HealthReport:
        """Atomically write the validated numeric `health_report.json` to *output_path*."""
        self.health.updated_at = datetime.now(UTC)
        validated = HealthReport.model_validate(self.health.model_dump())
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = validated.model_dump_json(indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=str(output_path.parent),
            prefix=".health_report.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_path, output_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return validated
