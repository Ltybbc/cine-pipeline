"""Unit tests for SQLite WAL StateStore crash resumability."""

from __future__ import annotations

from pathlib import Path

from cine_pipeline.state import StateStore


def test_state_store_wal_and_crash_resumability(tmp_path: Path) -> None:
    db_path = tmp_path / "job_1" / "state.db"

    with StateStore(db_path) as store:
        assert store.journal_mode() == "wal"
        store.mark_done("s01_extract", duration_sec=1.25)
        store.mark_done("s04_llm_translate", chunk_id="0")
        store.mark_done("s04_llm_translate", chunk_id="1")
        store.save_artifact("s01_extract", "source_audio", r"work\job_1\audio\raw.wav")

    # Simulate restart/resume after a crash by opening a brand-new StateStore instance.
    with StateStore(db_path) as resumed:
        assert resumed.is_done("s01_extract") is True
        assert resumed.is_done("s02_audio_stems") is False
        assert resumed.is_done("s04_llm_translate", chunk_id="0") is True
        assert resumed.is_done("s04_llm_translate", chunk_id="1") is True
        assert resumed.is_done("s04_llm_translate", chunk_id="2") is False
        assert resumed.get_artifact("s01_extract", "source_audio") == "work/job_1/audio/raw.wav"

        progress = resumed.get_progress(["s01_extract", "s02_audio_stems", "s04_llm_translate"])
        assert progress["completed_stages"] == ["s01_extract"]
        assert progress["chunks"]["s04_llm_translate"] == {"done": 2, "total": 2}
        assert progress["artifacts_count"] == 1


def test_state_store_reset_stage_is_scoped(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    with StateStore(db_path) as store:
        store.mark_done("s01_extract", duration_sec=0.5)
        store.save_artifact("s01_extract", "probe", "s01/probe.json")
        store.mark_done("s04_llm_translate", chunk_id="0")
        store.save_artifact("s04_llm_translate", "chunk_0", "s04/chunk_0.json")

        store.reset_stage("s04_llm_translate")

        assert store.is_done("s01_extract") is True
        assert store.get_artifact("s01_extract", "probe") == "s01/probe.json"
        assert store.is_done("s04_llm_translate", chunk_id="0") is False
        assert store.get_artifact("s04_llm_translate", "chunk_0") is None


def test_state_store_migrates_legacy_db_and_cascades_reset_metrics(tmp_path: Path) -> None:
    import sqlite3

    db_path = tmp_path / "legacy_state.db"
    # Create legacy state.db WITHOUT metrics_json column
    conn = sqlite3.connect(str(db_path))
    with conn:
        conn.execute(
            """
            CREATE TABLE stages (
                stage TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                duration_sec REAL,
                meta_json TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO stages (stage, status, duration_sec, meta_json, updated_at) "
            "VALUES ('s01_extract', 'done', 1.5, NULL, '2026-01-01T00:00:00+00:00')"
        )
    conn.close()

    with StateStore(db_path) as store:
        cols = {
            str(r["name"])
            for r in store._conn.execute("PRAGMA table_info(stages)").fetchall()
        }
        assert "metrics_json" in cols
        store.mark_done(
            "s03_asr_diarize",
            duration_sec=2.5,
            metrics={"total_segments": 15, "speakers_detected": 3},
        )
        store.mark_done(
            "s04_llm_translate",
            duration_sec=4.0,
            metrics={"translated_lines": 15, "gender_distribution": {"male": 2, "female": 1}},
        )
        store.mark_done("s05_tts_dub", duration_sec=3.0, metrics={"tts_segments_synthesized": 15})

        reset_list = store.reset_stage("s04_llm_translate", cascade=True)
        assert "s04_llm_translate" in reset_list
        assert "s05_tts_dub" in reset_list
        assert "s06_mix_video" in reset_list

        records = {r["stage"]: r for r in store.get_stage_records()}
        assert "s01_extract" in records
        assert records["s03_asr_diarize"]["metrics"]["total_segments"] == 15
        assert "s04_llm_translate" not in records
        assert "s05_tts_dub" not in records
