"""Unit tests for Stage 04b (SRT/ASS subtitle export) and CLI S04/S04b wiring."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from cine_pipeline import cli
from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.config import AppSettings
from cine_pipeline.schemas import (
    AudioStemsResult,
    MediaProbeResult,
    PipelineJobConfig,
    PipelineStage,
    SubtitleSource,
    TranscriptRawResult,
    TranscriptSegment,
    TranslatedLine,
)
from cine_pipeline.stages.s04b_subtitles import (
    enforce_min_subtitle_duration,
    run_s04b_subtitles,
    wrap_subtitle_text,
)
from cine_pipeline.state import StateStore


def test_wrap_subtitle_text_balances_long_lines() -> None:
    text = "Это достаточно длинная русская реплика для аккуратного переноса на две строки"
    wrapped = wrap_subtitle_text(text, max_line_chars=42, max_lines=2)
    assert len(wrapped) == 2
    assert all(len(line) <= 42 for line in wrapped)
    assert " ".join(wrapped) == text


def test_s04b_exports_utf8_srt_and_ass_with_fallback_and_resume(tmp_path: Path) -> None:
    job_dir = tmp_path / "work" / "job_sub"
    cfg = PipelineJobConfig(
        job_id="job_sub",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        export_srt=True,
        export_ass=True,
    )
    lines = [
        TranslatedLine(
            segment_id=0,
            start=62.5,
            end=65.25,
            speaker="SPEAKER_00",
            text_ru="Привет, мир! Это первая строка субтитров на русском языке для проверки.",
        ),
        TranslatedLine(
            segment_id=1,
            start=66.0,
            end=68.5,
            speaker="SPEAKER_01",
            text_ru="Короткая реплика.",
        ),
    ]
    logger = BlindLogger(job_id="job_sub", blind_mode=True, log_path=job_dir / "pipeline.log")

    with StateStore(job_dir / "state.db") as state:
        res = run_s04b_subtitles(cfg, job_dir, lines, state, logger)
        assert state.is_done(PipelineStage.SUBTITLES.value) is True
        assert (
            state.get_artifact(PipelineStage.SUBTITLES.value, "ru_subtitles_srt")
            == "ru_subtitles.srt"
        )
        assert (
            state.get_artifact(PipelineStage.SUBTITLES.value, "ru_subtitles_ass")
            == "ru_subtitles.ass"
        )

        # Resume skip
        res2 = run_s04b_subtitles(cfg, job_dir, lines, state, logger)
        assert res2 == res

    srt_content = (job_dir / "ru_subtitles.srt").read_text(encoding="utf-8")
    assert "00:01:02,500 --> 00:01:05,250" in srt_content
    assert "00:01:06,000 --> 00:01:08,500" in srt_content
    assert "Короткая реплика." in srt_content

    ass_content = (job_dir / "ru_subtitles.ass").read_text(encoding="utf-8")
    assert "[V4+ Styles]" in ass_content
    assert "DejaVu Sans" in ass_content
    assert "Dialogue: 0,0:01:02.50,0:01:05.25,Default,SPEAKER_00,0,0,0,," in ass_content
    assert r"\N" in ass_content


def test_s04b_uses_pysubs2_when_available(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    saved_formats: list[tuple[str, str]] = []

    class FakeColor:
        def __init__(self, r: int, g: int, b: int, a: int = 0) -> None:
            self.rgba = (r, g, b, a)

    class FakeAlignment:
        BOTTOM_CENTER = 2

    class FakeStyle:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeEvent:
        def __init__(self, **kwargs: Any) -> None:
            self.start = kwargs.get("start", 0)
            self.end = kwargs.get("end", 0)
            self.text = kwargs.get("text", "")

    class FakeSSAFile:
        def __init__(self) -> None:
            self.info: dict[str, str] = {}
            self.styles: dict[str, Any] = {}
            self.events: list[FakeEvent] = []

        def append(self, ev: FakeEvent) -> None:
            self.events.append(ev)

        def sort(self) -> None:
            self.events.sort(key=lambda e: e.start)

        def save(self, path: str, encoding: str = "utf-8", format_: str = "srt") -> None:
            saved_formats.append((format_, encoding))
            Path(path).write_text(f"mock-{format_}", encoding=encoding)

    fake_pysubs2 = types.ModuleType("pysubs2")
    fake_pysubs2.SSAFile = FakeSSAFile  # type: ignore[attr-defined]
    fake_pysubs2.SSAStyle = FakeStyle  # type: ignore[attr-defined]
    fake_pysubs2.SSAEvent = FakeEvent  # type: ignore[attr-defined]
    fake_pysubs2.Color = FakeColor  # type: ignore[attr-defined]
    fake_pysubs2.Alignment = FakeAlignment  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pysubs2", fake_pysubs2)

    job_dir = tmp_path / "work" / "job_pysubs2"
    cfg = PipelineJobConfig(
        job_id="job_pysubs2",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
    )
    lines = [TranslatedLine(segment_id=0, start=1.0, end=2.0, speaker="SPEAKER_00", text_ru="Тест")]
    logger = BlindLogger(job_id="job_pysubs2", blind_mode=True)

    with StateStore(job_dir / "state.db") as state:
        res = run_s04b_subtitles(cfg, job_dir, lines, state, logger)

    assert res.used_pysubs2 is True
    assert saved_formats == [("srt", "utf-8"), ("ass", "utf-8")]
    assert (job_dir / "ru_subtitles.srt").read_text(encoding="utf-8") == "mock-srt"
    assert (job_dir / "ru_subtitles.ass").read_text(encoding="utf-8") == "mock-ass"


def test_cli_execute_pipeline_stages_runs_s04_and_s04b(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[str] = []
    probe = MediaProbeResult(
        duration_sec=10.0,
        extracted_audio_wav="s01_extract/source_audio.wav",
    )
    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav="s02_audio_stems/03_vocals_clean.wav",
        asr_16k_mono_wav="s02_audio_stems/04_asr_16k_mono.wav",
    )
    transcript = TranscriptRawResult(
        segments=[TranscriptSegment(id=0, start=0.5, end=2.5, text="Hello world")]
    )

    monkeypatch.setattr(cli, "run_s01_extract", lambda *_a, **_kw: probe)
    monkeypatch.setattr(cli, "run_s02_audio_stems", lambda *_a, **_kw: stems)
    monkeypatch.setattr(cli, "run_s03_asr_diarize", lambda *_a, **_kw: transcript)

    def fake_s04(
        _cfg: PipelineJobConfig,
        job_dir: Path,
        *_a: Any,
        **_kw: Any,
    ) -> None:
        calls.append("s04")
        (job_dir / "translated_lines.json").write_text("[]", encoding="utf-8")

    monkeypatch.setattr(cli, "run_s04_llm_translate", fake_s04)
    monkeypatch.setattr(cli, "run_s04b_subtitles", lambda *_a, **_kw: calls.append("s04b"))

    settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
    job_dir = tmp_path / "work" / "j_s04"
    job_dir.mkdir(parents=True, exist_ok=True)
    logger = BlindLogger(job_id="j_s04", blind_mode=True)

    with StateStore(job_dir / "state.db") as state:
        cfg = PipelineJobConfig(
            job_id="j_s04",
            input_video="m.mkv",
            work_dir=str(tmp_path / "work"),
            subtitle_source=SubtitleSource.ASR_ONLY,
            enable_translation=True,
            export_srt=True,
            export_ass=True,
        )
        cli._execute_pipeline_stages(cfg, job_dir, settings, state, logger)

    assert calls == ["s04", "s04b"]


def test_enforce_min_subtitle_duration_and_s04b_export(tmp_path: Path) -> None:
    lines = [
        # Short cue (0.4s) with plenty of room before next (at 3.0s) -> extends to 1.2s
        TranslatedLine(segment_id=0, start=0.5, end=0.9, speaker="SPEAKER_00", text_ru="Да."),
        # Short cue (0.3s) with close neighbor at 3.8s -> extends to 3.8 - 0.05 = 3.75s
        TranslatedLine(segment_id=1, start=3.0, end=3.3, speaker="SPEAKER_01", text_ru="Нет."),
        # Long cue (2.0s) -> unchanged
        TranslatedLine(segment_id=2, start=3.8, end=5.8, speaker="SPEAKER_00", text_ru="Ладно."),
        # Very tight cue where next_start - 0.05 < end -> never shortened
        TranslatedLine(segment_id=3, start=6.0, end=6.4, speaker="SPEAKER_01", text_ru="Ой!"),
        TranslatedLine(segment_id=4, start=6.42, end=8.0, speaker="SPEAKER_00", text_ru="Что?"),
        # Last short cue -> extends to start + 1.2
        TranslatedLine(segment_id=5, start=9.0, end=9.4, speaker="SPEAKER_00", text_ru="Всё."),
    ]
    adjusted = enforce_min_subtitle_duration(lines)
    assert adjusted[0].end == pytest.approx(1.7)
    assert adjusted[1].end == pytest.approx(3.75)
    assert adjusted[2].end == pytest.approx(5.8)
    assert adjusted[3].end == pytest.approx(6.4)
    assert adjusted[4].end == pytest.approx(8.0)
    assert adjusted[5].end == pytest.approx(10.2)

    job_dir = tmp_path / "work" / "job_min_sub"
    cfg = PipelineJobConfig(
        job_id="job_min_sub",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        export_srt=True,
        export_ass=True,
    )
    logger = BlindLogger(job_id="job_min_sub", blind_mode=True)
    with StateStore(job_dir / "state.db") as state:
        run_s04b_subtitles(cfg, job_dir, lines[:3], state, logger)

    srt_text = (job_dir / "ru_subtitles.srt").read_text(encoding="utf-8")
    assert "00:00:00,500 --> 00:00:01,700" in srt_text
    assert "00:00:03,000 --> 00:00:03,750" in srt_text


def test_s04b_splits_long_monologue_into_two_line_cues(tmp_path: Path) -> None:
    from cine_pipeline.stages.s04b_subtitles import split_long_subtitle_cues

    long_text = (
        "Это очень длинная фраза из монолога, которая в оригинале занимала почти минуту "
        "и раньше превращалась в огромную стену текста из восьми строк на экране, "
        "мешая смотреть фильм и читать перевод."
    )
    line = TranslatedLine(
        segment_id=0, start=46.0, end=60.0, speaker="SPEAKER_00", text_ru=long_text
    )
    split_cues = split_long_subtitle_cues([line])
    assert len(split_cues) >= 2
    for idx, cue in enumerate(split_cues):
        assert len(wrap_subtitle_text(cue.text_ru, max_line_chars=42, max_lines=2)) <= 2
        assert cue.start < cue.end
        if idx > 0:
            assert cue.start >= split_cues[idx - 1].end - 1e-4

    job_dir = tmp_path / "work" / "job_2line_sub"
    cfg = PipelineJobConfig(
        job_id="job_2line_sub",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        export_srt=True,
        export_ass=True,
    )
    with StateStore(job_dir / "state.db") as state:
        res = run_s04b_subtitles(cfg, job_dir, [line], state, BlindLogger(job_id="job_2line_sub"))
    assert res.lines_exported >= 2
    ass_text = (job_dir / "ru_subtitles.ass").read_text(encoding="utf-8")
    for dlg in [ln for ln in ass_text.splitlines() if ln.startswith("Dialogue:")]:
        assert dlg.count(r"\N") <= 1


def test_s04b_resync_subtitles_with_s05_placed_timings(tmp_path: Path) -> None:
    import json

    from cine_pipeline.stages.s04b_subtitles import resync_subtitles_to_dub_timeline

    job_dir = tmp_path / "work" / "job_sync_dub"
    cfg = PipelineJobConfig(
        job_id="job_sync_dub",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        export_srt=True,
        export_ass=True,
    )
    lines = [
        TranslatedLine(segment_id=0, start=1.0, end=2.0, speaker="S0", text_ru="Первая фраза."),
        TranslatedLine(segment_id=1, start=2.1, end=3.2, speaker="S1", text_ru="Вторая фраза."),
    ]
    (job_dir / "translated_lines.json").parent.mkdir(parents=True, exist_ok=True)
    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump() for ln in lines], ensure_ascii=False),
        encoding="utf-8",
    )

    logger = BlindLogger(job_id="job_sync_dub", blind_mode=True)
    with StateStore(job_dir / "state.db") as state:
        run_s04b_subtitles(cfg, job_dir, None, state, logger)

        # Simulate S05 shifting seg 0 to 0.85..2.50 and seg 1 to 2.55..4.10
        seg_dir = job_dir / "s05_tts_dub" / "segments"
        seg_dir.mkdir(parents=True, exist_ok=True)
        (seg_dir / "seg_000000.meta.json").write_text(
            json.dumps({"segment_id": 0, "placed_start": 0.85, "final_dur_sec": 1.65}),
            encoding="utf-8",
        )
        (seg_dir / "seg_000001.meta.json").write_text(
            json.dumps({"segment_id": 1, "placed_start": 2.55, "final_dur_sec": 1.55}),
            encoding="utf-8",
        )

        resynced = resync_subtitles_to_dub_timeline(cfg, job_dir, state=state, logger=logger)
        assert resynced is not None
        assert resynced.lines_exported == 2

    srt_text = (job_dir / "ru_subtitles.srt").read_text(encoding="utf-8")
    assert "00:00:00,850 --> 00:00:02,500" in srt_text
    assert "00:00:02,550 --> 00:00:04,100" in srt_text
    ass_text = (job_dir / "ru_subtitles.ass").read_text(encoding="utf-8")
    assert "0:00:00.85,0:00:02.50" in ass_text
    assert "0:00:02.55,0:00:04.10" in ass_text
