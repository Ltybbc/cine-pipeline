"""SQLite WAL state tracker for pipeline stages, chunks, and artifacts."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


STAGE_DOWNSTREAM_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "s01_extract": (
        "s02_audio_stems",
        "s03_asr_diarize",
        "s03b_sub_sync",
        "s04_llm_translate",
        "s04_repair",
        "s04_glossary",
        "s04_translate",
        "s04b_subtitles",
        "s04c_voice_match",
        "s05_tts_dub",
        "s06_mix_video",
    ),
    "s02_audio_stems": (
        "s03_asr_diarize",
        "s03b_sub_sync",
        "s04_llm_translate",
        "s04_repair",
        "s04_glossary",
        "s04_translate",
        "s04b_subtitles",
        "s04c_voice_match",
        "s05_tts_dub",
        "s06_mix_video",
    ),
    "s03_asr_diarize": (
        "s04_llm_translate",
        "s04_repair",
        "s04_glossary",
        "s04_translate",
        "s04b_subtitles",
        "s04c_voice_match",
        "s05_tts_dub",
        "s06_mix_video",
    ),
    "s03b_sub_sync": (
        "s03_asr_diarize",
        "s04_llm_translate",
        "s04_repair",
        "s04_glossary",
        "s04_translate",
        "s04b_subtitles",
        "s04c_voice_match",
        "s05_tts_dub",
        "s06_mix_video",
    ),
    "s04_llm_translate": (
        "s04_repair",
        "s04_glossary",
        "s04_translate",
        "s04b_subtitles",
        "s04c_voice_match",
        "s05_tts_dub",
        "s06_mix_video",
    ),
    "s04b_subtitles": ("s06_mix_video",),
    "s04c_voice_match": ("s05_tts_dub", "s06_mix_video"),
    "s05_tts_dub": ("s06_mix_video",),
    "s06_mix_video": (),
}


class StateStore:
    """Crash-resumable SQLite WAL checkpoint store for stages, chunks, and artifacts."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stages (
                    stage TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    duration_sec REAL,
                    meta_json TEXT,
                    metrics_json TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            stage_cols = {
                str(row["name"])
                for row in self._conn.execute("PRAGMA table_info(stages)").fetchall()
            }
            if "metrics_json" not in stage_cols:
                self._conn.execute("ALTER TABLE stages ADD COLUMN metrics_json TEXT")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    stage TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    meta_json TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (stage, chunk_id)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS artifacts (
                    stage TEXT NOT NULL,
                    name TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    checksum TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (stage, name)
                )
                """
            )

    def journal_mode(self) -> str:
        """Return the active SQLite journal mode in lowercase."""
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        if row is None:
            return ""
        return str(row[0]).lower()

    def is_done(self, stage: str, chunk_id: str | None = None) -> bool:
        """Return True if *stage* (or *chunk_id* within *stage*) is marked done."""
        if chunk_id is None:
            row = self._conn.execute(
                "SELECT status FROM stages WHERE stage = ?",
                (stage,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT status FROM chunks WHERE stage = ? AND chunk_id = ?",
                (stage, chunk_id),
            ).fetchone()
        return row is not None and str(row["status"]) == "done"

    def mark_done(
        self,
        stage: str,
        chunk_id: str | None = None,
        *,
        duration_sec: float | None = None,
        meta: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        """Mark *stage* (or *chunk_id* within *stage*) as completed."""
        now = _utc_now_iso()
        meta_json = json.dumps(meta, sort_keys=True) if meta is not None else None
        metrics_json = json.dumps(metrics, sort_keys=True) if metrics is not None else None
        with self._conn:
            if chunk_id is None:
                self._conn.execute(
                    """
                    INSERT INTO stages (
                        stage, status, duration_sec, meta_json, metrics_json, updated_at
                    )
                    VALUES (?, 'done', ?, ?, ?, ?)
                    ON CONFLICT(stage) DO UPDATE SET
                        status = 'done',
                        duration_sec = excluded.duration_sec,
                        meta_json = excluded.meta_json,
                        metrics_json = excluded.metrics_json,
                        updated_at = excluded.updated_at
                    """,
                    (stage, duration_sec, meta_json, metrics_json, now),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO chunks (stage, chunk_id, status, meta_json, updated_at)
                    VALUES (?, ?, 'done', ?, ?)
                    ON CONFLICT(stage, chunk_id) DO UPDATE SET
                        status = 'done',
                        meta_json = excluded.meta_json,
                        updated_at = excluded.updated_at
                    """,
                    (stage, chunk_id, meta_json, now),
                )

    def mark_failed(
        self,
        stage: str,
        chunk_id: str | None = None,
        *,
        error_code: str = "error",
    ) -> None:
        """Mark *stage* (or *chunk_id*) as failed with a non-spoiler error code."""
        now = _utc_now_iso()
        meta_json = json.dumps({"error_code": error_code}, sort_keys=True)
        with self._conn:
            if chunk_id is None:
                self._conn.execute(
                    """
                    INSERT INTO stages (stage, status, duration_sec, meta_json, updated_at)
                    VALUES (?, 'failed', NULL, ?, ?)
                    ON CONFLICT(stage) DO UPDATE SET
                        status = 'failed',
                        meta_json = excluded.meta_json,
                        updated_at = excluded.updated_at
                    """,
                    (stage, meta_json, now),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO chunks (stage, chunk_id, status, meta_json, updated_at)
                    VALUES (?, ?, 'failed', ?, ?)
                    ON CONFLICT(stage, chunk_id) DO UPDATE SET
                        status = 'failed',
                        meta_json = excluded.meta_json,
                        updated_at = excluded.updated_at
                    """,
                    (stage, chunk_id, meta_json, now),
                )

    def save_artifact(
        self,
        stage: str,
        name: str,
        path: str | Path,
        *,
        checksum: str | None = None,
    ) -> None:
        """Register or update an artifact path (normalized to POSIX) for *stage*."""
        now = _utc_now_iso()
        posix_path = str(path).replace("\\", "/")
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO artifacts (stage, name, rel_path, checksum, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(stage, name) DO UPDATE SET
                    rel_path = excluded.rel_path,
                    checksum = excluded.checksum,
                    updated_at = excluded.updated_at
                """,
                (stage, name, posix_path, checksum, now),
            )

    def get_artifact(self, stage: str, name: str) -> str | None:
        """Return the stored POSIX path for *(stage, name)*, or None if missing."""
        row = self._conn.execute(
            "SELECT rel_path FROM artifacts WHERE stage = ? AND name = ?",
            (stage, name),
        ).fetchone()
        return str(row["rel_path"]) if row is not None else None

    def list_artifacts(self, stage: str | None = None) -> dict[str, str]:
        """Return `{name: rel_path}` (or `{stage:name: rel_path}` when stage is None)."""
        if stage is not None:
            rows = self._conn.execute(
                "SELECT name, rel_path FROM artifacts WHERE stage = ? ORDER BY name",
                (stage,),
            ).fetchall()
            return {str(row["name"]): str(row["rel_path"]) for row in rows}
        rows = self._conn.execute(
            "SELECT stage, name, rel_path FROM artifacts ORDER BY stage, name"
        ).fetchall()
        return {f"{row['stage']}:{row['name']}": str(row["rel_path"]) for row in rows}

    def get_stage_records(self) -> list[dict[str, Any]]:
        """Return all stage rows with parsed `metrics_json` for cumulative telemetry restore."""
        rows = self._conn.execute(
            """
            SELECT stage, status, duration_sec, metrics_json, updated_at
            FROM stages
            ORDER BY stage
            """
        ).fetchall()
        records: list[dict[str, Any]] = []
        for row in rows:
            parsed_metrics: dict[str, Any] = {}
            raw_metrics = row["metrics_json"]
            if isinstance(raw_metrics, str) and raw_metrics.strip():
                try:
                    loaded = json.loads(raw_metrics)
                    if isinstance(loaded, dict):
                        parsed_metrics = loaded
                except json.JSONDecodeError:
                    parsed_metrics = {}
            records.append(
                {
                    "stage": str(row["stage"]),
                    "status": str(row["status"]),
                    "duration_sec": (
                        float(row["duration_sec"]) if row["duration_sec"] is not None else None
                    ),
                    "metrics": parsed_metrics,
                    "updated_at": str(row["updated_at"]),
                }
            )
        return records

    def reset_stage(self, stage: str, *, cascade: bool = True) -> list[str]:
        """Delete stage status, metrics, chunk checkpoints, and artifacts for *stage*."""
        targets = [stage]
        if cascade:
            for dep in STAGE_DOWNSTREAM_DEPENDENCIES.get(stage, ()):
                if dep not in targets:
                    targets.append(dep)

        with self._conn:
            for target in targets:
                self._conn.execute("DELETE FROM chunks WHERE stage = ?", (target,))
                self._conn.execute("DELETE FROM artifacts WHERE stage = ?", (target,))
                self._conn.execute("DELETE FROM stages WHERE stage = ?", (target,))
        return targets

    def get_progress(self, expected_stages: Sequence[str] | None = None) -> dict[str, Any]:
        """Return numeric progress summary across stages, chunks, and artifacts."""
        stage_rows = self._conn.execute(
            "SELECT stage, status FROM stages ORDER BY stage"
        ).fetchall()
        stage_statuses = {str(row["stage"]): str(row["status"]) for row in stage_rows}
        completed_stages = [s for s, st in stage_statuses.items() if st == "done"]

        if expected_stages is not None:
            expected = list(expected_stages)
            pending_stages = [s for s in expected if stage_statuses.get(s) != "done"]
            total_count = len(expected)
            done_count = sum(1 for s in expected if stage_statuses.get(s) == "done")
            percent = round((done_count / total_count) * 100.0, 2) if total_count > 0 else 0.0
        else:
            pending_stages = [s for s, st in stage_statuses.items() if st != "done"]
            total_count = len(stage_statuses)
            percent = (
                round((len(completed_stages) / total_count) * 100.0, 2) if total_count > 0 else 0.0
            )

        chunk_rows = self._conn.execute(
            """
            SELECT stage,
                   SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done_cnt,
                   COUNT(*) AS total_cnt
            FROM chunks
            GROUP BY stage
            ORDER BY stage
            """
        ).fetchall()
        chunks_summary = {
            str(row["stage"]): {
                "done": int(row["done_cnt"] or 0),
                "total": int(row["total_cnt"] or 0),
            }
            for row in chunk_rows
        }

        art_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM artifacts").fetchone()
        artifacts_count = int(art_row["cnt"]) if art_row is not None else 0

        return {
            "completed_stages": completed_stages,
            "pending_stages": pending_stages,
            "stage_statuses": stage_statuses,
            "chunks": chunks_summary,
            "artifacts_count": artifacts_count,
            "percent": percent,
        }

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
