"""Unit tests for Stage 04: 3-pass LLM translation, resumability, retries, and Zero-Spoiler."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.providers import (
    BaseLLMProvider,
    LLMResponseFormatError,
    ProviderError,
    ProviderRegistry,
)
from cine_pipeline.schemas import (
    ASRRepairBlockResponse,
    ChunkTranslationResponse,
    FilmGlossary,
    GlossaryBlockUpdateResponse,
    GlossaryEntry,
    LengthCompressionResponse,
    MissingLinesBackfillResponse,
    ModelsProfileConfig,
    PipelineJobConfig,
    PipelineStage,
    RepairedSegmentPatch,
    SegmentStatus,
    SpeakerProfile,
    StageProviderConfig,
    TranscriptRawResult,
    TranscriptSegment,
)
from cine_pipeline.stages.s04_llm_translate import (
    OVERFLOW_RATIO_THRESHOLD,
    build_translation_chunks,
    load_translated_lines,
    merge_glossary,
    partition_into_time_blocks,
    run_s04_llm_translate,
)
from cine_pipeline.state import StateStore

TModel = TypeVar("TModel", bound=BaseModel)


def test_partition_blocks_and_sliding_windows_no_loss_no_duplication() -> None:
    segments = [
        TranscriptSegment(id=0, start=10.0, end=12.0, text="Line 0"),
        TranscriptSegment(id=1, start=170.0, end=175.0, text="Line 1"),
        TranscriptSegment(id=2, start=190.0, end=195.0, text="Line 2"),
        TranscriptSegment(id=3, start=380.0, end=385.0, text="Line 3"),
        TranscriptSegment(id=4, start=650.0, end=655.0, text="Line 4"),
    ]
    blocks = partition_into_time_blocks(segments, block_duration_sec=600.0)
    assert len(blocks) == 2
    assert [s.id for s in blocks[0].segments] == [0, 1, 2, 3]
    assert [s.id for s in blocks[1].segments] == [4]

    chunks = build_translation_chunks(segments, chunk_duration_sec=180.0, context_window_sec=180.0)
    assert len(chunks) == 4
    # Chunk 1 targets [180..360) -> id=2; prev [0..180) -> ids 0,1; next [360..540) -> id 3
    assert [s.id for s in chunks[1].target_segments] == [2]
    assert chunks[1].prev_context_ids == [0, 1]
    assert [s.id for s in chunks[1].next_context_segments] == [3]

    all_targets = [s.id for ch in chunks for s in ch.target_segments]
    assert all_targets == [0, 1, 2, 3, 4]


def test_merge_glossary_preserves_existing_terms_and_speakers() -> None:
    g0 = FilmGlossary(
        film_title="Alpha",
        entries=[GlossaryEntry(source_term="Warp Drive", target_term="Варп-двигатель")],
        speakers=[SpeakerProfile(speaker_id="SPEAKER_00", gender="male", formality="ты")],
        blocks_processed=1,
    )
    upd = GlossaryBlockUpdateResponse(
        entries=[
            GlossaryEntry(
                source_term="warp drive",
                target_term="Другой перевод",
                aliases=["Hyperdrive"],
            ),
            GlossaryEntry(source_term="Reactor", target_term="Реактор"),
        ],
        speakers=[
            SpeakerProfile(speaker_id="SPEAKER_00", gender="female", tone="calm"),
            SpeakerProfile(speaker_id="SPEAKER_01", character_name="Elena", formality="вы"),
        ],
    )
    merged = merge_glossary(g0, upd)
    assert merged.blocks_processed == 2
    assert len(merged.entries) == 2
    # Existing target_term must NOT be overwritten
    assert merged.entries[0].target_term == "Варп-двигатель"
    assert merged.entries[0].aliases == ["Hyperdrive"]
    assert merged.entries[1].target_term == "Реактор"
    assert merged.speakers[0].gender == "male"
    assert merged.speakers[0].tone == "calm"
    assert merged.speakers[1].formality == "вы"


class _ScriptedFakeLLM(BaseLLMProvider):
    def __init__(self, cfg: StageProviderConfig, *, crash_on_chunk: int | None = None) -> None:
        super().__init__(cfg)
        self.crash_on_chunk = crash_on_chunk
        self.repair_calls: list[dict[str, Any]] = []
        self.glossary_calls: list[dict[str, Any]] = []
        self.translate_calls: list[dict[str, Any]] = []
        self.backfill_calls: list[dict[str, Any]] = []
        self.compress_calls: list[dict[str, Any]] = []
        self.unloaded = False

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "ok")

    def unload(self) -> None:
        self.unloaded = True

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        payload = json.loads(user_prompt)

        if response_model is ASRRepairBlockResponse:
            self.repair_calls.append(payload)
            repairs = [
                RepairedSegmentPatch(
                    segment_id=seg["segment_id"],
                    repaired_text_en="Fixed line from arbiter",
                )
                for seg in payload["suspect_segments"]
            ]
            return response_model.model_validate(
                {"block_index": payload["block_index"], "repairs": repairs}
            )

        if response_model is GlossaryBlockUpdateResponse:
            self.glossary_calls.append(payload)
            idx = payload["block_index"]
            if idx == 0:
                return response_model.model_validate(
                    {
                        "film_title": "Test Film",
                        "entries": [
                            {"source_term": "Beacon", "target_term": "Маяк", "category": "term"}
                        ],
                        "speakers": [
                            {"speaker_id": "SPEAKER_00", "gender": "male", "formality": "вы"}
                        ],
                    }
                )
            return response_model.model_validate(
                {
                    "entries": [
                        {"source_term": "Sector", "target_term": "Сектор", "category": "term"}
                    ],
                    "speakers": [
                        {"speaker_id": "SPEAKER_01", "gender": "female", "formality": "ты"}
                    ],
                }
            )

        if response_model is ChunkTranslationResponse:
            self.translate_calls.append(payload)
            chunk_idx = payload["chunk_index"]
            if self.crash_on_chunk is not None and chunk_idx == self.crash_on_chunk:
                raise RuntimeError("Simulated LLM outage on chunk")

            lines_out: list[dict[str, Any]] = []
            # Inject an extra read-only context ID to verify strict filtering
            for ctx in payload.get("prev_context_readonly", []):
                lines_out.append(
                    {
                        "segment_id": ctx["segment_id"],
                        "start": 0.0,
                        "end": 1.0,
                        "speaker": ctx["speaker"],
                        "text_ru": "ДОЛЖНО БЫТЬ ПРОИГНОРИРОВАНО",
                    }
                )

            for idx_in_chunk, tgt in enumerate(payload["target_lines"]):
                seg_id = tgt["segment_id"]
                # Skip the last line on chunk 0 to exercise resilient backfill/fallback
                if chunk_idx == 0 and idx_in_chunk == len(payload["target_lines"]) - 1:
                    continue
                if seg_id == 0:
                    # >20% overflow for 3.0s slot (45 chars max -> give 80 chars)
                    text_ru = (
                        "Очень длинная реплика которая точно не помещается "
                        "в короткий слот речи фильма"
                    )
                else:
                    text_ru = f"Перевод {seg_id}"
                lines_out.append(
                    {
                        "segment_id": seg_id,
                        "start": tgt["start"],
                        "end": tgt["end"],
                        "speaker": tgt["speaker"],
                        "text_ru": text_ru,
                    }
                )
            return response_model.model_validate({"chunk_index": chunk_idx, "lines": lines_out})

        if response_model is MissingLinesBackfillResponse:
            self.backfill_calls.append(payload)
            # Return empty to also exercise final fallback to source text_en
            return response_model.model_validate({"lines": []})

        if response_model is LengthCompressionResponse:
            self.compress_calls.append(payload)
            # Still deliberately >20% over-length to verify max 1 retry (no 2nd retry!)
            return response_model.model_validate(
                {
                    "lines": [
                        {
                            "segment_id": ln["segment_id"],
                            "text_ru": "Всё ещё слишком длинная фраза для двух секунд аудио слота",
                        }
                        for ln in payload["lines"]
                    ]
                }
            )

        raise AssertionError(f"Unexpected response_model: {response_model}")


def test_s04_three_passes_resumability_retries_and_resilient_mapping(tmp_path: Path) -> None:
    job_dir = tmp_path / "work" / "job_s04"
    cfg = PipelineJobConfig(
        job_id="job_s04",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(id=0, start=10.0, end=13.0, speaker="SPEAKER_00", text="First line"),
            TranscriptSegment(
                id=1,
                start=20.0,
                end=22.0,
                speaker="SPEAKER_00",
                text="Garbled suspect",
                arbiter_text_en="Fixed line from arbiter",
                status=SegmentStatus.SUSPECT,
            ),
            TranscriptSegment(
                id=2,
                start=30.0,
                end=33.0,
                speaker="SPEAKER_00",
                text="Phantom hallucination",
                status=SegmentStatus.DROPPED_HALLUCINATION,
            ),
            TranscriptSegment(
                id=3, start=200.0, end=203.0, speaker="SPEAKER_00", text="Second chunk line"
            ),
            TranscriptSegment(
                id=4, start=620.0, end=624.0, speaker="SPEAKER_01", text="Second block line"
            ),
        ]
    )

    profile = ModelsProfileConfig()
    logger = BlindLogger(job_id="job_s04", blind_mode=True, log_path=job_dir / "pipeline.log")

    # 1. Crash on chunk 2 (bucket 620s)
    fake_llm_fail = _ScriptedFakeLLM(profile.llm, crash_on_chunk=2)
    reg_fail = ProviderRegistry(profile)
    reg_fail.register_instance("llm", fake_llm_fail)

    with StateStore(job_dir / "state.db") as state:
        with pytest.raises(ProviderError):
            run_s04_llm_translate(cfg, job_dir, transcript, reg_fail, state, logger)

        assert fake_llm_fail.unloaded is True
        assert state.is_done("s04_repair", chunk_id="block_0000") is True
        assert state.is_done("s04_glossary", chunk_id="block_0000") is True
        assert state.is_done("s04_glossary", chunk_id="block_0001") is True
        assert state.is_done("s04_translate", chunk_id="chunk_0000") is True
        assert state.is_done("s04_translate", chunk_id="chunk_0001") is True
        assert state.is_done("s04_translate", chunk_id="chunk_0002") is False

    # Pass 1 should only have processed block 0 (block 1 had no SUSPECT)
    assert len(fake_llm_fail.repair_calls) == 1
    # Pass 2 should have processed both 10-min blocks
    assert len(fake_llm_fail.glossary_calls) == 2
    # Length retry happened once on chunk 0
    assert len(fake_llm_fail.compress_calls) == 1

    # 2. Resume: Pass 1, Pass 2, and chunks 0 & 1 must be skipped
    fake_llm_ok = _ScriptedFakeLLM(profile.llm, crash_on_chunk=None)
    reg_ok = ProviderRegistry(profile)
    reg_ok.register_instance("llm", fake_llm_ok)

    with StateStore(job_dir / "state.db") as resumed_state:
        result = run_s04_llm_translate(cfg, job_dir, transcript, reg_ok, resumed_state, logger)
        assert resumed_state.is_done(PipelineStage.LLM_TRANSLATE.value) is True

    assert len(fake_llm_ok.repair_calls) == 0
    assert len(fake_llm_ok.glossary_calls) == 0
    assert [c["chunk_index"] for c in fake_llm_ok.translate_calls] == [2]
    assert fake_llm_ok.unloaded is True

    # Verify glossary preserved terms from both blocks
    glossary = FilmGlossary.model_validate_json((job_dir / "glossary.json").read_text("utf-8"))
    assert {e.source_term for e in glossary.entries} == {"Beacon", "Sector"}
    assert len(glossary.speakers) == 2

    # Verify translated_lines.json has all 4 active segments (id=2 dropped)
    lines = load_translated_lines(job_dir / "translated_lines.json")
    assert [ln.segment_id for ln in lines] == [0, 1, 3, 4]
    # Segment 0 had >20% overflow -> 1 retry (no 2nd retry even when still over-length)
    assert lines[0].retry_count == 1
    # Segment 1 was skipped by fake LLM -> isolated 1-line safe transliteration fallback (no raw EN)
    assert lines[1].text_ru == "Фиксед лине фром арбитер"
    assert lines[1].retry_count == 0
    assert result.repaired_count == 1
    assert result.glossary_terms_count == 2
    assert result.chunks_translated == 3
    assert result.length_retries == 1
    assert result.overflow_after_retry == 1
    assert result.missing_fallbacks_count == 1


def test_s04_zero_spoiler_audit_including_json_parse_error(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    secret_en = "SECRET_LINE_EN"
    secret_term = "SECRET_TERM_GLOSSARY"
    secret_ru = "SECRET_LINE_RU"

    class _SpoilerCrashLLM(BaseLLMProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[TModel],
        ) -> TModel:
            if response_model is GlossaryBlockUpdateResponse:
                return response_model.model_validate(
                    {
                        "entries": [
                            {"source_term": secret_term, "target_term": secret_ru},
                        ]
                    }
                )
            if response_model is ChunkTranslationResponse:
                raise LLMResponseFormatError("invalid json after retry")
            raise AssertionError(f"Unexpected model: {response_model}")

    job_dir = tmp_path / "work" / "job_blind"
    cfg = PipelineJobConfig(
        job_id="job_blind",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(id=0, start=1.0, end=4.0, speaker="SPEAKER_00", text=secret_en),
        ]
    )

    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("llm", _SpoilerCrashLLM(profile.llm))

    log_path = job_dir / "pipeline.log"
    health_path = job_dir / "health_report.json"
    logger = BlindLogger(job_id="job_blind", blind_mode=True, log_path=log_path)

    with StateStore(job_dir / "state.db") as state:
        with pytest.raises(ProviderError) as exc_info:
            run_s04_llm_translate(cfg, job_dir, transcript, reg, state, logger)
        logger.write_health_report(health_path)

    captured = capsys.readouterr()
    log_text = log_path.read_text(encoding="utf-8")
    health_text = health_path.read_text(encoding="utf-8")
    exc_text = str(exc_info.value)

    for marker in (secret_en, secret_term, secret_ru):
        assert marker not in captured.out
        assert marker not in captured.err
        assert marker not in log_text
        assert marker not in health_text
        assert marker not in exc_text


@pytest.mark.parametrize(
    "compress_exc",
    [
        LLMResponseFormatError("invalid json after retry"),
        ValueError("malformed json"),
    ],
)
def test_s04_length_compress_format_error_falls_back_to_valid_translation(
    tmp_path: Path,
    compress_exc: Exception,
) -> None:
    overflow_ru = (
        "Очень длинная русская реплика которая гарантированно превышает лимит длины "
        "для двухсекундного слота"
    )
    normal_ru_1 = "Обычная фраза."
    normal_ru_2 = "Второй чанк."

    class _CompressFormatFailLLM(BaseLLMProvider):
        def __init__(self, cfg: StageProviderConfig) -> None:
            super().__init__(cfg)
            self.compress_attempts = 0

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[TModel],
        ) -> TModel:
            payload = json.loads(user_prompt)

            if response_model is GlossaryBlockUpdateResponse:
                return response_model.model_validate({"entries": [], "speakers": []})

            if response_model is ChunkTranslationResponse:
                chunk_idx = payload["chunk_index"]
                lines_out: list[dict[str, Any]] = []
                for tgt in payload["target_lines"]:
                    seg_id = tgt["segment_id"]
                    if seg_id == 0:
                        text_ru = overflow_ru
                    elif seg_id == 1:
                        text_ru = normal_ru_1
                    else:
                        text_ru = normal_ru_2
                    lines_out.append(
                        {
                            "segment_id": seg_id,
                            "start": tgt["start"],
                            "end": tgt["end"],
                            "speaker": tgt["speaker"],
                            "text_ru": text_ru,
                        }
                    )
                return response_model.model_validate({"chunk_index": chunk_idx, "lines": lines_out})

            if response_model is LengthCompressionResponse:
                self.compress_attempts += 1
                raise compress_exc

            raise AssertionError(f"Unexpected response_model: {response_model}")

    job_dir = tmp_path / "work" / "job_compress_fallback"
    cfg = PipelineJobConfig(
        job_id="job_compress_fallback",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(
                id=0, start=1.0, end=3.0, speaker="SPEAKER_00", text="First overflow line"
            ),
            TranscriptSegment(
                id=1, start=10.0, end=14.0, speaker="SPEAKER_00", text="First normal line"
            ),
            TranscriptSegment(
                id=2, start=200.0, end=204.0, speaker="SPEAKER_01", text="Second chunk line"
            ),
        ]
    )

    profile = ModelsProfileConfig()
    fake_llm = _CompressFormatFailLLM(profile.llm)
    reg = ProviderRegistry(profile)
    reg.register_instance("llm", fake_llm)

    log_path = job_dir / "pipeline.log"
    logger = BlindLogger(job_id="job_compress_fallback", blind_mode=True, log_path=log_path)

    with StateStore(job_dir / "state.db") as state:
        result = run_s04_llm_translate(cfg, job_dir, transcript, reg, state, logger)
        assert state.is_done(PipelineStage.LLM_TRANSLATE.value) is True
        assert state.is_done("s04_translate", chunk_id="chunk_0000") is True
        assert state.is_done("s04_translate", chunk_id="chunk_0001") is True

    assert fake_llm.compress_attempts == 1
    lines = load_translated_lines(job_dir / "translated_lines.json")
    assert [ln.segment_id for ln in lines] == [0, 1, 2]
    assert lines[0].text_ru == overflow_ru
    assert lines[0].retry_count == 1
    assert (lines[0].duration_ratio or 0.0) > OVERFLOW_RATIO_THRESHOLD
    assert lines[1].text_ru == normal_ru_1
    assert lines[1].retry_count == 0
    assert lines[2].text_ru == normal_ru_2
    assert lines[2].retry_count == 0

    assert result.chunks_translated == 2
    assert result.length_retries == 1
    assert result.overflow_after_retry == 1
    assert result.missing_fallbacks_count == 0

    assert logger.health.overflow_lines == 1
    assert logger.health.llm_retries == 1
    assert logger.health.warning_count >= 1
    assert logger.health.error_count == 0

    log_text = log_path.read_text(encoding="utf-8")
    assert "length_compress_format_fallback" in log_text
    for spoiler in ("First overflow line", overflow_ru, normal_ru_1, normal_ru_2):
        assert spoiler not in log_text


def test_s04_syllable_budget_and_cinema_dubbing_prompts(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from cine_pipeline.schemas import VoiceBankEntry, VoiceEntryType
    from cine_pipeline.stages.s04_llm_translate import (
        compute_effective_window_sec,
        compute_target_syllables,
        count_ru_syllables,
    )
    from cine_pipeline.voice_bank import VoiceBankStore

    assert count_ru_syllables("Привет, как дела?") == 5
    # Musical pause 10s after 2s phrase must be capped so target_syllables stays tight
    eff_win = compute_effective_window_sec(0.0, 2.0, next_start=12.0)
    assert eff_win <= 2.2
    assert compute_target_syllables(eff_win) == max(2, round(eff_win * 5.2))

    bank_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(bank_dir)
    wav = store.resolve_asset_path("cast/elena/ru_ref.wav")
    wav.parent.mkdir(parents=True, exist_ok=True)
    wav.write_bytes(b"RIFF")
    store.upsert_entry(
        VoiceBankEntry(
            id="elena",
            display_name="CANARY_ELENA_CAST",
            entry_type=VoiceEntryType.CAST,
            gender="female",
            ru_ref_wav="cast/elena/ru_ref.wav",
            ru_ref_text="тест",
        )
    )

    captured_repair: list[tuple[str, dict[str, Any]]] = []
    captured_translate: list[tuple[str, dict[str, Any]]] = []

    class _PromptCheckLLM(BaseLLMProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[TModel],
        ) -> TModel:
            payload = json.loads(user_prompt)
            if response_model is ASRRepairBlockResponse:
                captured_repair.append((system_prompt, payload))
                return response_model.model_validate(
                    {
                        "block_index": 0,
                        "repairs": [
                            {"segment_id": 0, "repaired_text_en": "Elena is here."}
                        ],
                    }
                )
            if response_model is GlossaryBlockUpdateResponse:
                return response_model.model_validate({"entries": [], "speakers": []})
            if response_model is ChunkTranslationResponse:
                captured_translate.append((system_prompt, payload))
                tgt = payload["target_lines"][0]
                return response_model.model_validate(
                    {
                        "chunk_index": 0,
                        "lines": [
                            {
                                "segment_id": tgt["segment_id"],
                                "start": tgt["start"],
                                "end": tgt["end"],
                                "speaker": tgt["speaker"],
                                "text_ru": "Елена здесь.",
                            }
                        ],
                    }
                )
            raise AssertionError(f"Unexpected schema: {response_model}")

    job_dir = tmp_path / "work" / "job_s04_syl"
    cfg = PipelineJobConfig(
        job_id="job_s04_syl",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        voice_bank_dir=str(bank_dir),
        blind_mode=True,
    )
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=2.0,
                speaker="SPEAKER_00_F",
                text="Alina is here.",
                status=SegmentStatus.SUSPECT,
                detected_gender="female",
                gender_confidence=0.92,
            )
        ],
        speaker_genders={"SPEAKER_00_F": "female"},
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("llm", _PromptCheckLLM(profile.llm))

    log_path = job_dir / "pipeline.log"
    logger = BlindLogger(job_id="job_s04_syl", blind_mode=True, log_path=log_path)
    with StateStore(job_dir / "state.db") as state:
        run_s04_llm_translate(cfg, job_dir, transcript, reg, state, logger)

    assert "CANARY_ELENA_CAST" in captured_repair[0][1]["cast_names"]
    sys_tr, user_tr = captured_translate[0]
    assert "редактор русского кинодубляжа" in sys_tr
    assert "budget:" in user_tr["target_lines"][0]["budget_hint"]
    assert "female" in user_tr["target_lines"][0]["budget_hint"]
    assert logger.health.gender_distribution == {"female": 1}

    captured = capsys.readouterr()
    assert "CANARY_ELENA_CAST" not in captured.out
    assert "CANARY_ELENA_CAST" not in log_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("blind_mode", [True, False])
def test_s04_glossary_error_respects_blind_mode_without_leaking_text(
    tmp_path: Path,
    blind_mode: bool,
) -> None:
    secret_text = "SECRET_DIALOGUE_LINE"

    class _GlossaryFailLLM(BaseLLMProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[TModel],
        ) -> TModel:
            del system_prompt, user_prompt
            if response_model is GlossaryBlockUpdateResponse:
                raise ProviderError(
                    "Upstream LLM request failed after format retry "
                    "(reason=schema_validation_error fields=[entries.0.notes:string_type] "
                    "content_len=0 reasoning_len=120)"
                )
            raise AssertionError(f"Unexpected schema: {response_model}")

    job_dir = tmp_path / "work" / f"job_s04_err_{blind_mode}"
    cfg = PipelineJobConfig(
        job_id=f"job_s04_err_{blind_mode}",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=blind_mode,
    )
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(id=0, start=0.0, end=2.0, speaker="SPEAKER_00", text=secret_text)
        ]
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("llm", _GlossaryFailLLM(profile.llm))

    logger = BlindLogger(
        job_id=cfg.job_id,
        blind_mode=blind_mode,
        log_path=job_dir / "pipeline.log",
    )
    with StateStore(job_dir / "state.db") as state:
        if blind_mode:
            with pytest.raises(ProviderError) as exc_info:
                run_s04_llm_translate(cfg, job_dir, transcript, reg, state, logger)
            assert "glossary_extract_failed" in str(exc_info.value)
        else:
            with pytest.raises(ProviderError) as exc_info:
                run_s04_llm_translate(cfg, job_dir, transcript, reg, state, logger)
            assert "schema_validation_error" in str(exc_info.value)
            assert "entries.0.notes:string_type" in str(exc_info.value)
        assert secret_text not in str(exc_info.value)
        assert state.get_progress()["stage_statuses"]["s04_llm_translate"] == "failed"
        assert logger.health.stage_statuses["s04_llm_translate"] == "failed"
        assert not (job_dir / "translated_lines.json").exists()


def test_s04_adaptive_split_on_chunk_format_error_preserves_order(
    tmp_path: Path,
) -> None:
    secret_line = "SECRET_SPLIT_TEXT"

    class _SplitOnLargeChunkLLM(BaseLLMProvider):
        def __init__(self, cfg: StageProviderConfig) -> None:
            super().__init__(cfg)
            self.chunk_target_counts: list[int] = []

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[TModel],
        ) -> TModel:
            del system_prompt
            payload = json.loads(user_prompt)
            if response_model is GlossaryBlockUpdateResponse:
                return response_model.model_validate({"entries": [], "speakers": []})
            if response_model is ChunkTranslationResponse:
                targets = payload["target_lines"]
                self.chunk_target_counts.append(len(targets))
                if len(targets) > 2:
                    raise LLMResponseFormatError("simulated truncation on >2 lines")
                return response_model.model_validate(
                    {
                        "chunk_index": payload["chunk_index"],
                        "lines": [
                            {"segment_id": t["segment_id"], "text_ru": f"Фраза {t['segment_id']}"}
                            for t in targets
                        ],
                    }
                )
            raise AssertionError(f"Unexpected schema: {response_model}")

    job_dir = tmp_path / "work" / "job_split"
    cfg = PipelineJobConfig(
        job_id="job_split",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(
                id=idx,
                start=float(idx * 5 + 1),
                end=float(idx * 5 + 3),
                speaker="SPEAKER_00",
                text=f"{secret_line}_{idx}",
            )
            for idx in range(4)
        ]
    )
    profile = ModelsProfileConfig()
    fake_llm = _SplitOnLargeChunkLLM(profile.llm)
    reg = ProviderRegistry(profile)
    reg.register_instance("llm", fake_llm)

    log_path = job_dir / "pipeline.log"
    logger = BlindLogger(job_id="job_split", blind_mode=True, log_path=log_path)
    with StateStore(job_dir / "state.db") as state:
        result = run_s04_llm_translate(cfg, job_dir, transcript, reg, state, logger)
        assert state.is_done("s04_translate", chunk_id="chunk_0000") is True

    assert fake_llm.chunk_target_counts == [4, 2, 2]
    lines = load_translated_lines(job_dir / "translated_lines.json")
    assert [ln.segment_id for ln in lines] == [0, 1, 2, 3]
    assert [ln.text_ru for ln in lines] == ["Фраза 0", "Фраза 1", "Фраза 2", "Фраза 3"]
    assert result.missing_fallbacks_count == 0
    assert logger.health.error_count == 0
    assert logger.health.warning_count >= 1
    log_text = log_path.read_text(encoding="utf-8")
    assert "chunk_translate_split_retry" in log_text
    assert secret_line not in log_text


def test_s04_single_segment_format_error_does_not_recurse(tmp_path: Path) -> None:
    class _AlwaysFailChunkLLM(BaseLLMProvider):
        def __init__(self, cfg: StageProviderConfig) -> None:
            super().__init__(cfg)
            self.chunk_calls = 0

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[TModel],
        ) -> TModel:
            del system_prompt, user_prompt
            if response_model is GlossaryBlockUpdateResponse:
                return response_model.model_validate({"entries": [], "speakers": []})
            if response_model is ChunkTranslationResponse:
                self.chunk_calls += 1
                raise LLMResponseFormatError("single segment invalid json")
            raise AssertionError(f"Unexpected schema: {response_model}")

    job_dir = tmp_path / "work" / "job_single_fail"
    cfg = PipelineJobConfig(
        job_id="job_single_fail",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(id=0, start=1.0, end=3.0, speaker="SPEAKER_00", text="Solo line")
        ]
    )
    profile = ModelsProfileConfig()
    fake_llm = _AlwaysFailChunkLLM(profile.llm)
    reg = ProviderRegistry(profile)
    reg.register_instance("llm", fake_llm)
    logger = BlindLogger(
        job_id="job_single_fail",
        blind_mode=True,
        log_path=job_dir / "pipeline.log",
    )

    with StateStore(job_dir / "state.db") as state, pytest.raises(ProviderError) as exc_info:
        run_s04_llm_translate(cfg, job_dir, transcript, reg, state, logger)

    assert "chunk_translate_failed" in str(exc_info.value)
    assert fake_llm.chunk_calls == 1


@pytest.mark.parametrize(
    ("raw_chunk_payload", "expected_missing_ids", "expected_unbackfilled_count"),
    [
        (
            {
                "chunk_index": 0,
                "lines": [
                    {"segment_id": 0, "text_ru": "Первая строка."},
                    {"text_ru": "Без идентификатора"},
                    {"segment_id": 1, "text_ru": None},
                    "stray_string_item",
                ],
            },
            [1, 2],
            1,
        ),
        (
            {"chunk_index": 0, "lines": []},
            [0, 1, 2],
            2,
        ),
    ],
)
def test_s04_soft_normalized_empty_or_malformed_lines_triggers_backfill_and_metrics(
    tmp_path: Path,
    raw_chunk_payload: dict[str, Any],
    expected_missing_ids: list[int],
    expected_unbackfilled_count: int,
) -> None:
    backfill_seen_ids: list[int] = []

    class _MalformedAndBackfillLLM(BaseLLMProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[TModel],
        ) -> TModel:
            del system_prompt
            payload = json.loads(user_prompt)
            if response_model is GlossaryBlockUpdateResponse:
                return response_model.model_validate({"entries": [], "speakers": []})
            if response_model is ChunkTranslationResponse:
                return response_model.model_validate(raw_chunk_payload)
            if response_model is MissingLinesBackfillResponse:
                backfill_seen_ids.extend(
                    int(item["segment_id"]) for item in payload["missing_lines"]
                )
                # Backfill only segment 1, leave the rest missing to verify fallback metrics
                patches = [
                    {"segment_id": item["segment_id"], "text_ru": "Допереведено."}
                    for item in payload["missing_lines"]
                    if item["segment_id"] == 1
                ]
                return response_model.model_validate({"lines": patches})
            raise AssertionError(f"Unexpected schema: {response_model}")

    job_dir = tmp_path / "work" / "job_malformed_backfill"
    cfg = PipelineJobConfig(
        job_id="job_malformed_backfill",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(id=0, start=1.0, end=4.0, speaker="SPEAKER_00", text="Source 0"),
            TranscriptSegment(id=1, start=5.0, end=8.0, speaker="SPEAKER_00", text="Source 1"),
            TranscriptSegment(id=2, start=9.0, end=12.0, speaker="SPEAKER_00", text="Source 2"),
        ]
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("llm", _MalformedAndBackfillLLM(profile.llm))
    logger = BlindLogger(
        job_id="job_malformed_backfill",
        blind_mode=True,
        log_path=job_dir / "pipeline.log",
    )

    with StateStore(job_dir / "state.db") as state:
        result = run_s04_llm_translate(cfg, job_dir, transcript, reg, state, logger)

    assert set(backfill_seen_ids) == set(expected_missing_ids)
    lines = load_translated_lines(job_dir / "translated_lines.json")
    assert [ln.segment_id for ln in lines] == [0, 1, 2]
    assert lines[1].text_ru == "Допереведено."
    assert lines[2].text_ru == "Саурке 2"
    assert result.missing_fallbacks_count == expected_unbackfilled_count
    assert logger.health.warning_count >= expected_unbackfilled_count
    assert logger.health.untranslated_critical_count >= expected_unbackfilled_count
    ckpt = ChunkTranslationResponse.model_validate_json(
        (job_dir / "s04_llm_translate" / "translate_chunk_0000.json").read_text("utf-8")
    )
    assert ckpt.warnings_count == expected_unbackfilled_count


def test_s04_short_line_and_tight_junction_budget_hints() -> None:
    from cine_pipeline.stages.s04_llm_translate import (
        TranslationChunkWindow,
        _build_translate_user_prompt,
    )

    seg_short = TranscriptSegment(
        id=0, start=1.0, end=1.5, speaker="SPEAKER_00", text="Oh!", detected_gender="female"
    )
    seg_tight = TranscriptSegment(
        id=1, start=3.0, end=4.2, speaker="SPEAKER_00", text="Watch out!", detected_gender="female"
    )
    seg_next = TranscriptSegment(
        id=2, start=4.35, end=6.0, speaker="SPEAKER_01", text="Got it.", detected_gender="male"
    )
    chunk = TranslationChunkWindow(
        index=0,
        bucket_index=0,
        window_start=0.0,
        window_end=180.0,
        target_segments=[seg_short, seg_tight, seg_next],
        prev_context_ids=[],
        next_context_segments=[],
    )
    prompt = json.loads(
        _build_translate_user_prompt(
            chunk,
            {},
            {0: seg_short, 1: seg_tight, 2: seg_next},
            FilmGlossary(),
            next_start_by_id={0: 3.0, 1: 4.35, 2: None},
        )
    )
    hints = {item["segment_id"]: item["budget_hint"] for item in prompt["target_lines"]}
    assert "короткая реплика/реакция" in hints[0]
    assert "плотный стык" in hints[1]


def test_s04_adaptive_split_on_provider_timeout_preserves_order(tmp_path: Path) -> None:
    from cine_pipeline.providers import ProviderNotAvailableError

    secret_line = "SECRET_TIMEOUT_SPLIT"

    class _TimeoutOnLargeChunkLLM(BaseLLMProvider):
        def __init__(self, cfg: StageProviderConfig) -> None:
            super().__init__(cfg)
            self.chunk_target_counts: list[int] = []

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[TModel],
        ) -> TModel:
            del system_prompt
            payload = json.loads(user_prompt)
            if response_model is GlossaryBlockUpdateResponse:
                return response_model.model_validate({"entries": [], "speakers": []})
            if response_model is ChunkTranslationResponse:
                targets = payload["target_lines"]
                self.chunk_target_counts.append(len(targets))
                if len(targets) > 2:
                    raise ProviderError("Ollama request timed out")
                return response_model.model_validate(
                    {
                        "chunk_index": payload["chunk_index"],
                        "lines": [
                            {"segment_id": t["segment_id"], "text_ru": f"Ок {t['segment_id']}"}
                            for t in targets
                        ],
                    }
                )
            raise AssertionError(f"Unexpected schema: {response_model}")

    job_dir = tmp_path / "work" / "job_split_timeout"
    cfg = PipelineJobConfig(
        job_id="job_split_timeout",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(
                id=idx,
                start=float(idx * 4 + 1),
                end=float(idx * 4 + 3),
                speaker="SPEAKER_00",
                text=f"{secret_line}_{idx}",
            )
            for idx in range(4)
        ]
    )
    profile = ModelsProfileConfig()
    fake_llm = _TimeoutOnLargeChunkLLM(profile.llm)
    reg = ProviderRegistry(profile)
    reg.register_instance("llm", fake_llm)

    log_path = job_dir / "pipeline.log"
    logger = BlindLogger(job_id="job_split_timeout", blind_mode=True, log_path=log_path)
    with StateStore(job_dir / "state.db") as state:
        run_s04_llm_translate(cfg, job_dir, transcript, reg, state, logger)
        assert state.is_done("s04_translate", chunk_id="chunk_0000") is True

    assert fake_llm.chunk_target_counts == [4, 2, 2]
    lines = load_translated_lines(job_dir / "translated_lines.json")
    assert [ln.segment_id for ln in lines] == [0, 1, 2, 3]
    assert [ln.text_ru for ln in lines] == ["Ок 0", "Ок 1", "Ок 2", "Ок 3"]
    log_text = log_path.read_text(encoding="utf-8")
    assert "chunk_translate_split_retry" in log_text
    assert secret_line not in log_text

    # ProviderNotAvailableError must NOT recurse even with >1 segments
    class _UnavailableLLM(BaseLLMProvider):
        def __init__(self, cfg: StageProviderConfig) -> None:
            super().__init__(cfg)
            self.chunk_calls = 0

        def healthcheck(self) -> tuple[bool, str]:
            return (False, "down")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[TModel],
        ) -> TModel:
            del system_prompt, user_prompt
            if response_model is GlossaryBlockUpdateResponse:
                return response_model.model_validate({"entries": [], "speakers": []})
            if response_model is ChunkTranslationResponse:
                self.chunk_calls += 1
                raise ProviderNotAvailableError("Ollama service down")
            raise AssertionError(f"Unexpected schema: {response_model}")

    job_dir_unavail = tmp_path / "work" / "job_unavail"
    cfg_unavail = cfg.model_copy(update={"job_id": "job_unavail"})
    fake_unavail = _UnavailableLLM(profile.llm)
    reg_unavail = ProviderRegistry(profile)
    reg_unavail.register_instance("llm", fake_unavail)
    logger_unavail = BlindLogger(job_id="job_unavail", blind_mode=True)
    with (
        StateStore(job_dir_unavail / "state.db") as state_u,
        pytest.raises(ProviderError, match="chunk_translate_failed"),
    ):
        run_s04_llm_translate(
            cfg_unavail,
            job_dir_unavail,
            transcript,
            reg_unavail,
            state_u,
            logger_unavail,
        )
    assert fake_unavail.chunk_calls == 1


def test_s04_glossary_format_error_falls_back_and_continues_translation(tmp_path: Path) -> None:
    class _GlossaryFormatFallbackLLM(BaseLLMProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[TModel],
        ) -> TModel:
            del system_prompt, user_prompt
            if response_model is GlossaryBlockUpdateResponse:
                raise LLMResponseFormatError("Invalid glossary JSON")
            if response_model is ChunkTranslationResponse:
                return response_model.model_validate(
                    {"chunk_index": 0, "lines": [{"segment_id": 0, "text_ru": "Привет."}]}
                )
            raise AssertionError(f"Unexpected schema: {response_model}")

    job_dir = tmp_path / "work" / "job_gloss_fb"
    cfg = PipelineJobConfig(
        job_id="job_gloss_fb",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    transcript = TranscriptRawResult(
        segments=[TranscriptSegment(id=0, start=0.0, end=2.0, speaker="SPEAKER_00", text="Hello.")]
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("llm", _GlossaryFormatFallbackLLM(profile.llm))
    logger = BlindLogger(job_id="job_gloss_fb", blind_mode=True, log_path=job_dir / "pipeline.log")

    with StateStore(job_dir / "state.db") as state:
        res = run_s04_llm_translate(cfg, job_dir, transcript, reg, state, logger)

    assert res.translated_lines_count == 1
    assert res.glossary_terms_count == 0
    assert (job_dir / "translated_lines.json").is_file()
    assert "glossary_extract_failed_fallback" in (job_dir / "pipeline.log").read_text("utf-8")


def test_s04_transient_provider_error_auto_retries_repair_glossary_and_leaf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("cine_pipeline.stages.s04_llm_translate.time.sleep", lambda _s: None)

    class _TransientFlakyLLM(BaseLLMProvider):
        def __init__(self, cfg: StageProviderConfig) -> None:
            super().__init__(cfg)
            self.calls_by_model: dict[str, int] = {}

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[TModel],
        ) -> TModel:
            del system_prompt
            name = response_model.__name__
            cnt = self.calls_by_model.get(name, 0) + 1
            self.calls_by_model[name] = cnt
            # Fail once on repair, once on glossary, once on leaf translate, then succeed!
            if cnt == 1:
                raise ProviderError("Transient timeout")
            payload = json.loads(user_prompt)
            if response_model is ASRRepairBlockResponse:
                return response_model.model_validate(
                    {"repairs": [{"segment_id": 0, "repaired_text_en": "Fixed line."}]}
                )
            if response_model is GlossaryBlockUpdateResponse:
                return response_model.model_validate({"entries": [], "speakers": []})
            if response_model is ChunkTranslationResponse:
                return response_model.model_validate(
                    {
                        "chunk_index": payload["chunk_index"],
                        "lines": [{"segment_id": 0, "text_ru": "Готово."}],
                    }
                )
            raise AssertionError(f"Unexpected schema: {response_model}")

    job_dir = tmp_path / "work" / "job_s04_retry"
    cfg = PipelineJobConfig(
        job_id="job_s04_retry",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=2.0,
                speaker="SPEAKER_00",
                text="Fixd line.",
                status=SegmentStatus.SUSPECT,
            )
        ]
    )
    profile = ModelsProfileConfig()
    flaky_llm = _TransientFlakyLLM(profile.llm)
    reg = ProviderRegistry(profile)
    reg.register_instance("llm", flaky_llm)
    logger = BlindLogger(job_id="job_s04_retry", blind_mode=True, log_path=job_dir / "pipeline.log")

    with StateStore(job_dir / "state.db") as state:
        res = run_s04_llm_translate(cfg, job_dir, transcript, reg, state, logger)

    assert res.repaired_count == 1
    assert res.translated_lines_count == 1
    assert flaky_llm.calls_by_model == {
        "ASRRepairBlockResponse": 2,
        "GlossaryBlockUpdateResponse": 2,
        "ChunkTranslationResponse": 2,
    }
    assert "llm_transient_retry" in (job_dir / "pipeline.log").read_text("utf-8")


def test_u10_repair_full_scene_context_and_compress_never_lengthens(tmp_path: Path) -> None:
    from cine_pipeline.schemas import LengthCompressionResponse
    from cine_pipeline.stages.s04_llm_translate import (
        _REPAIR_SYSTEM_PROMPT,
        TimeBlock,
        _build_repair_user_prompt,
    )

    assert "phonetic" in _REPAIR_SYSTEM_PROMPT.lower()
    segs = [
        TranscriptSegment(
            id=i,
            start=float(i * 2),
            end=float(i * 2 + 1.5),
            speaker="S0",
            text=f"Line {i}",
            status=SegmentStatus.SUSPECT if i == 5 else SegmentStatus.OK,
        )
        for i in range(12)
    ]
    block = TimeBlock(index=0, bucket_index=0, start_sec=0.0, end_sec=600.0, segments=segs)
    prompt_data = json.loads(_build_repair_user_prompt(block, segs))
    assert len(prompt_data["neighbor_context_readonly"]) == 11

    class _BadCompressLLM(BaseLLMProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[TModel],
        ) -> TModel:
            del system_prompt
            payload = json.loads(user_prompt)
            if response_model is GlossaryBlockUpdateResponse:
                return response_model.model_validate({"entries": [], "speakers": []})
            if response_model is ChunkTranslationResponse:
                return response_model.model_validate(
                    {
                        "chunk_index": payload["chunk_index"],
                        "lines": [
                            {"segment_id": 0, "text_ru": "Очень длинная перегруженная фраза"}
                        ],
                    }
                )
            if response_model is LengthCompressionResponse:
                return response_model.model_validate(
                    {
                        "lines": [
                            {
                                "segment_id": 0,
                                "text_ru": "Ещё более длинная и совершенно несокращённая фраза",
                            }
                        ]
                    }
                )
            raise AssertionError(f"Unexpected schema: {response_model}")

    job_dir = tmp_path / "work" / "job_u10_comp"
    cfg = PipelineJobConfig(
        job_id="job_u10_comp",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    transcript = TranscriptRawResult(
        segments=[TranscriptSegment(id=0, start=0.0, end=1.0, speaker="S0", text="Go.")]
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("llm", _BadCompressLLM(profile.llm))
    with StateStore(job_dir / "state.db") as state:
        run_s04_llm_translate(
            cfg, job_dir, transcript, reg, state, BlindLogger(job_id="job_u10_comp")
        )
    lines = load_translated_lines(job_dir / "translated_lines.json")
    assert lines[0].text_ru == "Очень длинная перегруженная фраза"
    assert lines[0].retry_count == 1


def test_u12_glossary_filters_phantom_speakers_and_health_gender_distribution(
    tmp_path: Path,
) -> None:
    from cine_pipeline.blind_log import BlindLogger
    from cine_pipeline.providers.llm import BaseLLMProvider
    from cine_pipeline.providers.registry import ProviderRegistry
    from cine_pipeline.schemas import (
        ChunkTranslationResponse,
        FilmGlossary,
        GlossaryBlockUpdateResponse,
        ModelsProfileConfig,
        PipelineJobConfig,
        SpeakerProfile,
        TranscriptRawResult,
        TranscriptSegment,
    )
    from cine_pipeline.stages.s04_llm_translate import merge_glossary, run_s04_llm_translate
    from cine_pipeline.state import StateStore

    merged = merge_glossary(
        FilmGlossary(speakers=[SpeakerProfile(speaker_id="CHAR_01", gender="male")]),
        GlossaryBlockUpdateResponse(
            speakers=[
                SpeakerProfile(speaker_id="CHAR_01", character_name="Hero", gender="male"),
                SpeakerProfile(speaker_id="SPEAKER_99", character_name="Phantom", gender="male"),
            ]
        ),
        allowed_speaker_ids={"CHAR_01"},
    )
    assert [s.speaker_id for s in merged.speakers] == ["CHAR_01"]

    class _PhantomSpeakerLLM(BaseLLMProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[Any],
            *,
            temperature: float | None = None,
        ) -> Any:
            del system_prompt, temperature
            payload = json.loads(user_prompt)
            if response_model is GlossaryBlockUpdateResponse:
                return response_model.model_validate(
                    {
                        "entries": [],
                        "speakers": [
                            {"speaker_id": "CHAR_01", "gender": "male"},
                            {"speaker_id": "CHAR_02", "gender": "female"},
                            {"speaker_id": "SPEAKER_10", "gender": "male"},
                            {"speaker_id": "SPEAKER_11", "gender": "male"},
                        ],
                    }
                )
            if response_model is ChunkTranslationResponse:
                return response_model.model_validate(
                    {
                        "chunk_index": payload["chunk_index"],
                        "lines": [
                            {"segment_id": 0, "text_ru": "Привет."},
                            {"segment_id": 1, "text_ru": "Да."},
                        ],
                    }
                )
            raise AssertionError(f"Unexpected schema: {response_model}")

    job_dir = tmp_path / "work" / "job_u12_glossary"
    cfg = PipelineJobConfig(
        job_id="job_u12_glossary",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        blind_mode=True,
    )
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(id=0, start=0.0, end=1.5, speaker="CHAR_01", text="Hello."),
            TranscriptSegment(id=1, start=2.0, end=3.5, speaker="CHAR_02", text="Yes."),
        ],
        speaker_genders={"CHAR_01": "male", "CHAR_02": "female", "SPEAKER_99": "male"},
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("llm", _PhantomSpeakerLLM(profile.llm))
    logger = BlindLogger(job_id="job_u12_glossary", log_path=job_dir / "pipeline.log")
    with StateStore(job_dir / "state.db") as state:
        run_s04_llm_translate(cfg, job_dir, transcript, reg, state, logger)

    glossary_saved = FilmGlossary.model_validate_json(
        (job_dir / "glossary.json").read_text(encoding="utf-8")
    )
    assert [s.speaker_id for s in glossary_saved.speakers] == ["CHAR_01", "CHAR_02"]
    assert logger.health.gender_distribution == {"male": 1, "female": 1}


def test_u14_translate_and_compress_prompts_enforce_dubbing_and_forbid_ellipses() -> None:
    from cine_pipeline.stages.s04_llm_translate import (
        _COMPRESS_SYSTEM_PROMPT,
        _TRANSLATE_SYSTEM_PROMPT,
    )

    assert "разговорн" in _TRANSLATE_SYSTEM_PROMPT.lower()
    assert "хронометраж" in _TRANSLATE_SYSTEM_PROMPT.lower()
    assert "многоточия" in _TRANSLATE_SYSTEM_PROMPT.lower()
    assert "двойные знаки препинания" in _TRANSLATE_SYSTEM_PROMPT.lower()
    assert "многоточия" in _COMPRESS_SYSTEM_PROMPT.lower()
    assert "хронометраж" in _COMPRESS_SYSTEM_PROMPT.lower()



def test_u15_target_language_validator_and_number_verbalization() -> None:
    from cine_pipeline.text_norm import (
        transliterate_latin_to_ru_fallback,
        validate_target_language_line,
        verbalize_numbers_and_abbreviations,
    )

    assert validate_target_language_line("Привет, мир!", target_language="ru")[0] is True
    assert validate_target_language_line("117!", target_language="ru")[0] is True
    assert validate_target_language_line("Hello world", target_language="ru")[0] is False
    assert validate_target_language_line("Приветworld", target_language="ru")[0] is False
    assert validate_target_language_line("База Intel 3.6", target_language="ru")[0] is False
    assert validate_target_language_line("Н从 честной битве", target_language="ru") == (
        False,
        "unexpected_cjk_chars",
    )
    assert validate_target_language_line("Fair 从 fight", target_language="en") == (
        False,
        "unexpected_cjk_chars",
    )
    assert validate_target_language_line("公平战斗", target_language="zh")[0] is True

    assert (
        verbalize_numbers_and_abbreviations("Сектор 117", target_language="ru")
        == "Сектор сто семнадцать"
    )
    assert (
        verbalize_numbers_and_abbreviations("В 1991 году", target_language="ru")
        == "В одна тысяча девятьсот девяносто первом году"
    )
    assert (
        verbalize_numbers_and_abbreviations("Версия 3.6", target_language="ru")
        == "Версия три целых шесть десятых"
    )
    assert (
        verbalize_numbers_and_abbreviations("Высота 36", target_language="ru")
        == "Высота тридцать шесть"
    )
    assert transliterate_latin_to_ru_fallback("Intel") == "Интел"


def test_u15_batched_per_item_and_plain_text_missing_segment_rescue(
    tmp_path: Path,
) -> None:
    from cine_pipeline.blind_log import BlindLogger
    from cine_pipeline.providers import ProviderRegistry
    from cine_pipeline.providers.base import ProviderError
    from cine_pipeline.providers.llm import BaseLLMProvider
    from cine_pipeline.schemas import (
        ChunkTranslationResponse,
        MissingLinesBackfillResponse,
        ModelsProfileConfig,
        PipelineJobConfig,
        TranscriptRawResult,
        TranscriptSegment,
        TranslatedLine,
    )
    from cine_pipeline.stages.s04_llm_translate import (
        load_translated_lines,
        run_s04_llm_translate,
    )
    from cine_pipeline.state import StateStore

    plain_text_calls: list[str] = []

    class _RescuedLLM(BaseLLMProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[Any],
            temperature: float = 0.2,
        ) -> Any:
            del temperature
            name = getattr(response_model, "__name__", "")
            if name == "GlossaryBlockUpdateResponse":
                return response_model(entries=[], speakers=[])
            if response_model is MissingLinesBackfillResponse:
                # Batch backfill recovers 1 and 2, fails on 3 so plain-text rescue runs
                if '"3"' in user_prompt and '"1"' not in user_prompt:
                    raise ProviderError("json_parse_failed")
                lines = []
                for sid in (1, 2):
                    if f'"segment_id": {sid}' in user_prompt or f'"id": {sid}' in user_prompt:
                        lines.append(
                            TranslatedLine(segment_id=sid, speaker="S0", text_ru=f"Строка {sid}.")
                        )
                return ChunkTranslationResponse(lines=lines)
            # Initial chunk returns only id 0, dropping 1, 2, 3
            return ChunkTranslationResponse(
                lines=[TranslatedLine(segment_id=0, speaker="S0", text_ru="Строка ноль.")]
            )

        def complete_text(
            self,
            system_prompt: str,
            user_prompt: str,
            temperature: float = 0.2,
        ) -> str:
            del system_prompt, temperature
            plain_text_calls.append(user_prompt)
            return "Третья строка спасена."

    job_dir = tmp_path / "work" / "job_rescue"
    job_dir.mkdir(parents=True, exist_ok=True)
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(
                id=i,
                start=float(i * 2),
                end=float(i * 2 + 1.5),
                speaker="S0",
                text=f"Line {i}",
            )
            for i in range(4)
        ]
    )
    cfg = PipelineJobConfig(
        job_id="job_rescue",
        input_video="in.mp4",
        work_dir=str(tmp_path / "work"),
        source_language="en",
        target_language="ru",
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("llm", _RescuedLLM(profile.llm))
    logger = BlindLogger(job_id="job_rescue", log_path=job_dir / "pipeline.log")
    with StateStore(job_dir / "state.db") as state:
        run_s04_llm_translate(cfg, job_dir, transcript, reg, state, logger)

    lines = load_translated_lines(job_dir / "translated_lines.json")
    assert [ln.text_ru for ln in lines] == [
        "Строка ноль.",
        "Строка 1.",
        "Строка 2.",
        "Третья строка спасена.",
    ]
    assert len(plain_text_calls) >= 1


def test_u15_glossary_filtering_and_mandatory_prompt() -> None:
    from cine_pipeline.schemas import FilmGlossary, GlossaryEntry, TranscriptSegment
    from cine_pipeline.stages.s04_llm_translate import (
        TranslationChunkWindow,
        _build_translate_user_prompt,
        filter_glossary_entries,
    )

    raw_entries = [
        GlossaryEntry(source_term="hello", target_term="привет", category="other"),
        GlossaryEntry(source_term="go", target_term="идти", category="other"),
        GlossaryEntry(source_term="Valkyrie", target_term="Валькирия", category="person"),
        GlossaryEntry(source_term="Asgard", target_term="Асгард", category="location"),
    ]
    filtered = filter_glossary_entries(raw_entries)
    assert [e.source_term for e in filtered] == ["Valkyrie", "Asgard"]

    seg0 = TranscriptSegment(
        id=0, start=0.0, end=2.0, speaker="S0", text="Valkyrie in Asgard."
    )
    chunk = TranslationChunkWindow(
        index=0,
        bucket_index=0,
        window_start=0.0,
        window_end=10.0,
        target_segments=[seg0],
        prev_context_ids=[],
        next_context_segments=[],
    )
    prompt = _build_translate_user_prompt(
        chunk,
        {},
        {0: seg0},
        FilmGlossary(entries=filtered),
        source_language="en",
        target_language="ru",
    )
    assert "mandatory_glossary" in prompt
    assert "Валькирия" in prompt


def test_v10_strict_glossary_filter_and_full_long_line_prompt() -> None:
    from cine_pipeline.schemas import GlossaryEntry
    from cine_pipeline.stages.s04_llm_translate import (
        _get_translate_system_prompt,
        filter_glossary_entries,
    )

    raw_entries = [
        GlossaryEntry(source_term="Stark", target_term="Stark", category="person"),
        GlossaryEntry(source_term="Avengers", target_term="Avengers", category="organization"),
        GlossaryEntry(
            source_term="What are you doing?", target_term="Что ты делаешь?", category="idiom"
        ),
        GlossaryEntry(source_term="I don't know", target_term="Я не знаю", category="idiom"),
        GlossaryEntry(
            source_term="this is way too long phrase here",
            target_term="слишком длинная фраза здесь",
            category="term",
        ),
        GlossaryEntry(source_term="S.H.I.E.L.D.", target_term="Щ.И.Т.", category="organization"),
        GlossaryEntry(source_term="Dr. Banner", target_term="Доктор Бэннер", category="person"),
        GlossaryEntry(
            source_term="Quantum Realm", target_term="Квантовый мир", category="location"
        ),
    ]
    filtered = filter_glossary_entries(raw_entries, source_language="en", target_language="ru")
    assert [e.source_term for e in filtered] == ["S.H.I.E.L.D.", "Dr. Banner", "Quantum Realm"]

    ru_prompt = _get_translate_system_prompt("en", "ru")
    assert "НЕ обрезай" in ru_prompt
    en_prompt = _get_translate_system_prompt("ru", "en")
    assert "do NOT drop or truncate" in en_prompt
