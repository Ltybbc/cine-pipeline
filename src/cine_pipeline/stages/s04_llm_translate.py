"""Stage 04: Local-first 3-pass LLM translation (ASR repair, glossary, ±3 min chunks)."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn, TypeVar

from pydantic import BaseModel, TypeAdapter, ValidationError

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.providers.base import ProviderError, ProviderNotAvailableError
from cine_pipeline.providers.llm import BaseLLMProvider, LLMResponseFormatError
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.schemas import (
    ASRRepairBlockResponse,
    ChunkTranslationResponse,
    FilmGlossary,
    GlossaryBlockUpdateResponse,
    GlossaryEntry,
    LengthCompressionResponse,
    MissingLinesBackfillResponse,
    PipelineJobConfig,
    PipelineStage,
    SegmentStatus,
    SpeakerProfile,
    TranscriptRawResult,
    TranscriptSegment,
    TranslatedLine,
    TranslationStageResult,
    VoiceEntryType,
)
from cine_pipeline.state import StateStore
from cine_pipeline.voice_bank.store import VoiceBankStore

BLOCK_DURATION_SEC = 600.0
CHUNK_DURATION_SEC = 180.0
CONTEXT_WINDOW_SEC = 180.0
RU_CHARS_PER_SEC = 15.0
SYLLABLES_PER_SEC = 5.2
PAUSE_GUARD_SEC = 0.08
MAX_PAUSE_BORROW_SEC = 0.15
OVERFLOW_RATIO_THRESHOLD = 1.20
MIN_SLOT_DURATION_SEC = 0.25
SHORT_LINE_MAX_SEC = 0.85
TIGHT_GAP_THRESHOLD_SEC = 0.25
LLM_TRANSIENT_RETRY_ATTEMPTS = 3
LLM_TRANSIENT_RETRY_BACKOFF_SEC: tuple[float, ...] = (1.0, 2.5)
_RU_VOWELS = frozenset("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
_TModel = TypeVar("_TModel", bound=BaseModel)

_REPAIRED_SEGMENTS_ADAPTER = TypeAdapter(list[TranscriptSegment])
_TRANSLATED_LINES_ADAPTER = TypeAdapter(list[TranslatedLine])

_REPAIR_SYSTEM_PROMPT = (
    "You are an expert English ASR post-editor for film & trailer dialogue. "
    "Fix only the flagged SUSPECT segments using their primary ASR text (text_en), secondary "
    "arbiter ASR text (arbiter_text_en), the full surrounding read-only scene context "
    "(neighbor_context_readonly), and any provided cast_names. "
    "When trailer music, bass, or reverb causes phonetic mishearings (e.g. garbled or "
    "nonsensical words that sound like real English phrases), reconstruct the most plausible "
    "phonetically close English line that fits the meaning and tone of the whole scene — "
    "never leave literal nonsense if a clear phonetic correction exists. "
    "Compare text_en and arbiter_text_en carefully and merge or select the more coherent phrasing. "
    "If a SUSPECT segment is pure noise/hallucination with no real speech, set "
    "drop_as_hallucination=true. Return only repairs for the listed suspect segment_id values."
)

_GLOSSARY_SYSTEM_PROMPT = (
    "You are a senior film localization terminologist translating English dialogue to Russian. "
    "Extract consistent terms, character names, idioms, and speaker profiles from this block. "
    "Return a JSON object with keys: film_title (string or null), entries (list of objects with "
    "source_term, target_term, category, notes, aliases), speakers (list of objects with "
    "speaker_id, character_name, gender, age_group, formality: 'ты'/'вы'/'mixed'/'unknown', tone), "
    "and style_notes (string). Use [] for empty lists and \"\" for empty strings (never null for "
    "lists or non-nullable strings). Omit internal voice-matching fields. "
    "Preserve established glossary translations and only add or refine entries."
)

_TRANSLATE_SYSTEM_PROMPT = (
    "Ты — опытный редактор русского кинодубляжа (художественный перевод для укладки под губы). "
    "Воспринимай prev_context_readonly, target_lines и next_context_readonly как единую сцену: "
    "переводи ТОЛЬКО target_lines с опорой на смысл соседних реплик на живую, "
    "лаконичную, естественную разговорную русскую речь. "
    "Подбирай точные русские аналоги английских идиом, сленга, ругательств и шуток — "
    "категорически избегай дословных калек (вроде «платить за отвлечься»), книжных оборотов, "
    "канцеляризмов, длинных вводных слов и корявых инфинитивов без связки. "
    "Строго соблюдай согласование падежей и грамматического рода говорящего по полю "
    "detected_gender (male -> мужской род глаголов/прилагательных, female -> женский род) "
    "и обращение ('ты'/'вы') из профиля спикера. "
    "Жёстко контролируй длину под хронометраж реплики (start/end) и слоговой бюджет из "
    "budget_hint ([gender | budget: N слогов]): "
    "переводи максимально сжато, чтобы число русских слогов НЕ превышало target_syllables "
    "(максимум +15% в крайнем случае, без раздувания, "
    "чтобы актёр проговорил фразу в нормальном темпе). "
    "НЕ используй лишние многоточия («...», «…») и двойные знаки препинания («?!», «!!», «??»): "
    "ставь обычную точку, запятую, один «?» или один «!», "
    "чтобы синтезатор речи не делал искусственных пауз. "
    "Короткие реплики/реакции/смех (<= 0.85с) переводи 1–2 короткими словами, "
    "а на коротких слотах (<= 1.2с) и плотных стыках выбрасывай все лишние слова. "
    "НЕ переводи и НЕ возвращай реплики из prev_context_readonly или next_context_readonly. "
    'Верни ТОЛЬКО компактный JSON вида {"chunk_index": <int>, '
    '"lines": [{"segment_id": <int>, "text_ru": "<перевод>"}], "new_glossary_entries": []}. '
    "Включи каждый segment_id из target_lines. Для пустых списков используй [] (никогда null). "
    "НЕ включай лишние поля start, end, speaker, duration_ratio, retry_count, "
    "accented_text_ru и warnings_count."
)

_BACKFILL_SYSTEM_PROMPT = (
    "Ты — редактор русского кинодубляжа. Переведи ТОЛЬКО перечисленные пропущенные реплики "
    "на живую разговорную русскую речь без дословных калек, с учётом глоссария, пола говорящего "
    "(detected_gender) и хронометража (target_syllables). "
    "НЕ используй лишние многоточия («...», «…») и двойные знаки препинания («?!», «!!», «??»)."
)

_COMPRESS_SYSTEM_PROMPT = (
    "Ты — редактор русского кинодубляжа. Ощутимо сократи каждую перегруженную русскую реплику "
    "так, чтобы число слогов строго уложилось в хронометраж (target_syllables и max_chars). "
    "Переписывай живой разговорной речью: убирай кальки, канцеляризмы, "
    "лишние местоимения и вводные слова, "
    "сохраняя главный смысл, грамматический род (detected_gender) и обращение ('ты'/'вы'). "
    "НЕ используй лишние многоточия («...», «…») и двойные знаки препинания («?!», «!!», «??»). "
    "Для коротких реакций и плотных стыков оставляй максимум 1–2 коротких слова."
)


@dataclass(frozen=True)
class TimeBlock:
    """Contiguous ~10-minute block of active transcript segments."""

    index: int
    bucket_index: int
    start_sec: float
    end_sec: float
    segments: list[TranscriptSegment]


@dataclass(frozen=True)
class TranslationChunkWindow:
    """3-minute translation target chunk with -3/+3 minute read-only context."""

    index: int
    bucket_index: int
    window_start: float
    window_end: float
    target_segments: list[TranscriptSegment]
    prev_context_ids: list[int]
    next_context_segments: list[TranscriptSegment]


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


def _raise_stage_error(
    exc: Exception,
    *,
    blind_mode: bool,
    stage: str,
    error_code: str,
    state: StateStore,
    logger: BlindLogger,
    chunk_id: str | None = None,
    parent_stage: str | None = None,
    elapsed_sec: float | None = None,
    translated_path: Path | None = None,
) -> NoReturn:
    state.mark_failed(stage, chunk_id=chunk_id, error_code=type(exc).__name__)
    if parent_stage is not None and (parent_stage != stage or chunk_id is not None):
        state.mark_failed(parent_stage, error_code=type(exc).__name__)
        logger.log_stage_end(
            parent_stage,
            duration_sec=max(0.0, elapsed_sec) if elapsed_sec is not None else 0.0,
            status="failed",
        )
    elif chunk_id is None:
        logger.health.stage_statuses[stage] = "failed"
    if translated_path is not None and translated_path.exists():
        try:
            raw_tl = translated_path.read_text(encoding="utf-8").strip()
            if raw_tl in ("", "[]"):
                translated_path.unlink(missing_ok=True)
        except OSError:
            pass
    logger.log_error(exc, stage=stage, error_code=error_code)
    if blind_mode:
        raise ProviderError(f"S04 failure ({error_code}): {type(exc).__name__}") from None
    raise exc


def partition_into_time_blocks(
    segments: Sequence[TranscriptSegment],
    block_duration_sec: float = BLOCK_DURATION_SEC,
) -> list[TimeBlock]:
    """Group sorted segments into non-overlapping *block_duration_sec* (~10 min) blocks."""
    if block_duration_sec <= 0.0:
        raise ValueError("block_duration_sec must be > 0")
    if not segments:
        return []

    ordered = sorted(segments, key=lambda s: (s.start, s.end, s.id))
    buckets: dict[int, list[TranscriptSegment]] = {}
    for seg in ordered:
        bucket_idx = int(max(0.0, seg.start) // block_duration_sec)
        buckets.setdefault(bucket_idx, []).append(seg)

    blocks: list[TimeBlock] = []
    for idx, bucket_idx in enumerate(sorted(buckets)):
        segs = buckets[bucket_idx]
        blocks.append(
            TimeBlock(
                index=idx,
                bucket_index=bucket_idx,
                start_sec=bucket_idx * block_duration_sec,
                end_sec=(bucket_idx + 1) * block_duration_sec,
                segments=segs,
            )
        )
    return blocks


def build_translation_chunks(
    segments: Sequence[TranscriptSegment],
    chunk_duration_sec: float = CHUNK_DURATION_SEC,
    context_window_sec: float = CONTEXT_WINDOW_SEC,
) -> list[TranslationChunkWindow]:
    """Partition segments into 3-min target chunks with -3/+3 min read-only context windows."""
    if chunk_duration_sec <= 0.0:
        raise ValueError("chunk_duration_sec must be > 0")
    if context_window_sec < 0.0:
        raise ValueError("context_window_sec must be >= 0")
    if not segments:
        return []

    ordered = sorted(segments, key=lambda s: (s.start, s.end, s.id))
    buckets: dict[int, list[TranscriptSegment]] = {}
    for seg in ordered:
        bucket_idx = int(max(0.0, seg.start) // chunk_duration_sec)
        buckets.setdefault(bucket_idx, []).append(seg)

    windows: list[TranslationChunkWindow] = []
    for idx, bucket_idx in enumerate(sorted(buckets)):
        target_segs = buckets[bucket_idx]
        win_start = bucket_idx * chunk_duration_sec
        win_end = (bucket_idx + 1) * chunk_duration_sec
        target_ids = {s.id for s in target_segs}

        prev_start = max(0.0, win_start - context_window_sec)
        prev_ids = [
            s.id
            for s in ordered
            if s.id not in target_ids and s.start < win_start and s.end >= prev_start
        ]

        next_end = win_end + context_window_sec
        next_segs = [
            s
            for s in ordered
            if s.id not in target_ids and win_end <= s.start < next_end
        ]

        windows.append(
            TranslationChunkWindow(
                index=idx,
                bucket_index=bucket_idx,
                window_start=win_start,
                window_end=win_end,
                target_segments=target_segs,
                prev_context_ids=prev_ids,
                next_context_segments=next_segs,
            )
        )
    return windows


def merge_glossary(
    current: FilmGlossary,
    update: GlossaryBlockUpdateResponse,
    *,
    increment_blocks: bool = True,
    allowed_speaker_ids: set[str] | frozenset[str] | None = None,
) -> FilmGlossary:
    """Deterministically merge new glossary terms and speaker profiles without losing old ones."""
    entries_by_key: dict[str, GlossaryEntry] = {}
    ordered_keys: list[str] = []

    for entry in current.entries:
        key = entry.source_term.strip().lower()
        if not key:
            continue
        entries_by_key[key] = entry.model_copy(deep=True)
        ordered_keys.append(key)

    for entry in update.entries:
        src = entry.source_term.strip()
        tgt = entry.target_term.strip()
        key = src.lower()
        if not key or not tgt:
            continue
        if key not in entries_by_key:
            clean_aliases = [a.strip() for a in entry.aliases if a.strip()]
            entries_by_key[key] = GlossaryEntry(
                source_term=src,
                target_term=tgt,
                category=entry.category.strip() or "term",
                notes=entry.notes.strip(),
                aliases=clean_aliases,
            )
            ordered_keys.append(key)
        else:
            existing = entries_by_key[key]
            merged_aliases = list(existing.aliases)
            seen_aliases = {a.lower() for a in merged_aliases}
            for alias in entry.aliases:
                clean_a = alias.strip()
                if clean_a and clean_a.lower() not in seen_aliases:
                    merged_aliases.append(clean_a)
                    seen_aliases.add(clean_a.lower())
            notes = existing.notes or entry.notes.strip()
            category = (
                existing.category
                if existing.category and existing.category != "term"
                else (entry.category.strip() or existing.category)
            )
            entries_by_key[key] = existing.model_copy(
                update={
                    "aliases": merged_aliases,
                    "notes": notes,
                    "category": category,
                }
            )

    speakers_by_id: dict[str, SpeakerProfile] = {}
    ordered_speakers: list[str] = []
    for spk in current.speakers:
        spk_id = spk.speaker_id.strip()
        if not spk_id:
            continue
        if allowed_speaker_ids is not None and spk_id not in allowed_speaker_ids:
            continue
        speakers_by_id[spk_id] = spk.model_copy(deep=True)
        ordered_speakers.append(spk_id)

    for spk in update.speakers:
        spk_id = spk.speaker_id.strip()
        if not spk_id:
            continue
        if allowed_speaker_ids is not None and spk_id not in allowed_speaker_ids:
            continue
        if spk_id not in speakers_by_id:
            speakers_by_id[spk_id] = spk.model_copy(update={"speaker_id": spk_id})
            ordered_speakers.append(spk_id)
        else:
            existing_spk = speakers_by_id[spk_id]
            updates: dict[str, Any] = {}
            if existing_spk.character_name is None and spk.character_name:
                updates["character_name"] = spk.character_name.strip()
            if existing_spk.detected_gender is None and spk.detected_gender:
                updates["detected_gender"] = spk.detected_gender.strip()
            if existing_spk.gender == "unknown" and spk.gender and spk.gender != "unknown":
                updates["gender"] = spk.gender.strip()
            if (
                existing_spk.age_group == "adult"
                and spk.age_group
                and spk.age_group != "adult"
            ):
                updates["age_group"] = spk.age_group.strip()
            if (
                existing_spk.formality == "unknown"
                and spk.formality
                and spk.formality != "unknown"
            ):
                updates["formality"] = spk.formality.strip()
            if not existing_spk.tone and spk.tone:
                updates["tone"] = spk.tone.strip()
            if updates:
                speakers_by_id[spk_id] = existing_spk.model_copy(update=updates)

    film_title = current.film_title
    if not film_title and update.film_title and update.film_title.strip():
        film_title = update.film_title.strip()

    style_notes = current.style_notes
    new_note = update.style_notes.strip()
    if new_note and new_note not in style_notes:
        style_notes = f"{style_notes}; {new_note}".strip("; ").strip() if style_notes else new_note

    return FilmGlossary(
        film_title=film_title,
        entries=[entries_by_key[k] for k in ordered_keys],
        speakers=[speakers_by_id[s] for s in ordered_speakers],
        style_notes=style_notes,
        blocks_processed=current.blocks_processed + (1 if increment_blocks else 0),
    )


def slice_glossary_for_window(
    glossary: FilmGlossary,
    window_segments: Sequence[TranscriptSegment],
) -> FilmGlossary:
    """Return a compact glossary subset relevant to *window_segments*."""
    window_speakers = {seg.speaker for seg in window_segments}
    relevant_speakers = [
        spk for spk in glossary.speakers if spk.speaker_id in window_speakers
    ]

    if len(glossary.entries) <= 40:
        relevant_entries = list(glossary.entries)
    else:
        haystack = " ".join(seg.text for seg in window_segments).lower()
        relevant_entries = [
            entry
            for entry in glossary.entries
            if entry.source_term.lower() in haystack
            or any(alias.lower() in haystack for alias in entry.aliases)
        ]

    return FilmGlossary(
        film_title=glossary.film_title,
        entries=relevant_entries,
        speakers=relevant_speakers,
        style_notes=glossary.style_notes,
        blocks_processed=glossary.blocks_processed,
    )


def count_ru_syllables(text: str) -> int:
    """Count Russian syllables by counting Russian vowels (`аеёиоуыэюя`)."""
    return sum(1 for ch in text if ch in _RU_VOWELS)


def compute_effective_window_sec(
    start: float,
    end: float,
    *,
    next_start: float | None = None,
    max_pause_borrow_sec: float = MAX_PAUSE_BORROW_SEC,
) -> float:
    """Compute effective dubbing window with capped trailing pause contribution."""
    slot = max(end - start, MIN_SLOT_DURATION_SEC)
    if next_start is not None:
        pause_after = max(0.0, next_start - end - PAUSE_GUARD_SEC)
        slot += min(pause_after, max_pause_borrow_sec)
    return round(slot, 4)


def compute_target_syllables(effective_window_sec: float) -> int:
    """Compute target Russian syllable budget (`max(2, round(window * 5.2))`)."""
    return max(2, round(max(effective_window_sec, MIN_SLOT_DURATION_SEC) * SYLLABLES_PER_SEC))


def _format_budget_hint(
    gender: str,
    target_syllables: int,
    slot_dur: float,
    gap_after: float | None,
) -> str:
    hint = f"[{gender} | budget: {target_syllables} слогов]"
    if slot_dur <= SHORT_LINE_MAX_SEC:
        hint += " | короткая реплика/реакция: 1-2 слова, не удлиняй"
    elif slot_dur <= 1.2:
        hint += " | короткий слот: лаконично, без лишних слов"
    elif gap_after is not None and gap_after < TIGHT_GAP_THRESHOLD_SEC:
        hint += " | плотный стык: без лишних слов"
    return hint


def compute_duration_ratio(
    text_ru: str,
    start: float,
    end: float,
    *,
    effective_window_sec: float | None = None,
    chars_per_sec: float = RU_CHARS_PER_SEC,
) -> float:
    """Estimate Russian spoken duration ratio using syllable budget (fallback chars/sec)."""
    win_sec = (
        effective_window_sec
        if effective_window_sec is not None
        else max(end - start, MIN_SLOT_DURATION_SEC)
    )
    target_syllables = compute_target_syllables(win_sec)
    ru_syllables = count_ru_syllables(text_ru)
    if ru_syllables > 0:
        return round(ru_syllables / float(target_syllables), 4)
    est_dur = max(len(text_ru.strip()), 1) / chars_per_sec
    return round(est_dur / max(win_sec, MIN_SLOT_DURATION_SEC), 4)


def _load_cast_names_for_repair(voice_bank_dir: Path) -> list[str]:
    if not voice_bank_dir.exists():
        return []
    try:
        manifest = VoiceBankStore(voice_bank_dir).load_manifest()
    except Exception:
        return []
    names: list[str] = []
    seen: set[str] = set()
    for entry in manifest.entries:
        if entry.entry_type != VoiceEntryType.CAST:
            continue
        for raw in (entry.display_name, *entry.aliases):
            clean = raw.strip()
            if not clean:
                continue
            key = clean.lower()
            if key not in seen:
                seen.add(key)
                names.append(clean)
    return names


def _resolve_segment_gender(
    seg: TranscriptSegment,
    glossary: FilmGlossary,
) -> str:
    for spk in glossary.speakers:
        if spk.speaker_id == seg.speaker:
            if spk.detected_gender and spk.detected_gender != "unknown":
                return spk.detected_gender
            if spk.gender and spk.gender != "unknown":
                return spk.gender
    if seg.detected_gender and seg.detected_gender != "unknown":
        return seg.detected_gender
    if seg.speaker.endswith("_M"):
        return "male"
    if seg.speaker.endswith("_F"):
        return "female"
    return "unknown"


def _compact_glossary_payload(glossary: FilmGlossary) -> dict[str, Any]:
    return {
        "film_title": glossary.film_title,
        "style_notes": glossary.style_notes,
        "entries": [
            {
                "source_term": e.source_term,
                "target_term": e.target_term,
                "category": e.category,
                "aliases": e.aliases,
            }
            for e in glossary.entries
        ],
        "speakers": [
            {
                "speaker_id": s.speaker_id,
                "character_name": s.character_name,
                "gender": s.gender,
                "detected_gender": s.detected_gender,
                "formality": s.formality,
                "tone": s.tone,
            }
            for s in glossary.speakers
        ],
    }


def _build_repair_user_prompt(
    block: TimeBlock,
    all_segments: Sequence[TranscriptSegment],
    cast_names: Sequence[str] = (),
) -> str:
    id_to_pos = {seg.id: pos for pos, seg in enumerate(all_segments)}
    suspects = [s for s in block.segments if s.status == SegmentStatus.SUSPECT]
    suspect_ids = {s.id for s in suspects}

    neighbor_ids: set[int] = set()
    if len(all_segments) <= 40:
        neighbor_ids = {s.id for s in all_segments if s.id not in suspect_ids}
    else:
        for seg in suspects:
            pos = id_to_pos[seg.id]
            for offset in range(-4, 5):
                if offset == 0:
                    continue
                npos = pos + offset
                if 0 <= npos < len(all_segments):
                    nid = all_segments[npos].id
                    if nid not in suspect_ids:
                        neighbor_ids.add(nid)

    payload: dict[str, Any] = {
        "block_index": block.index,
        "suspect_segments": [
            {
                "segment_id": s.id,
                "start": round(s.start, 3),
                "end": round(s.end, 3),
                "speaker": s.speaker,
                "text_en": s.text,
                "arbiter_text_en": s.arbiter_text_en,
            }
            for s in suspects
        ],
        "neighbor_context_readonly": [
            {
                "segment_id": s.id,
                "start": round(s.start, 3),
                "end": round(s.end, 3),
                "speaker": s.speaker,
                "text_en": s.text,
            }
            for s in all_segments
            if s.id in neighbor_ids
        ],
    }
    if cast_names:
        payload["cast_names"] = list(cast_names)
    return json.dumps(payload, ensure_ascii=False)


def _build_glossary_user_prompt(block: TimeBlock, glossary: FilmGlossary) -> str:
    payload = {
        "block_index": block.index,
        "current_glossary": _compact_glossary_payload(glossary),
        "block_lines": [
            {
                "segment_id": s.id,
                "start": round(s.start, 3),
                "end": round(s.end, 3),
                "speaker": s.speaker,
                "text_en": s.text,
            }
            for s in block.segments
        ],
    }
    return json.dumps(payload, ensure_ascii=False)


def _build_translate_user_prompt(
    chunk: TranslationChunkWindow,
    translated_by_id: dict[int, TranslatedLine],
    all_by_id: dict[int, TranscriptSegment],
    glossary_slice: FilmGlossary,
    next_start_by_id: dict[int, float | None] | None = None,
    *,
    max_context_lines: int | None = None,
) -> str:
    prev_context = [
        {
            "segment_id": seg_id,
            "speaker": translated_by_id[seg_id].speaker,
            "text_en": all_by_id[seg_id].text,
            "text_ru": translated_by_id[seg_id].text_ru,
        }
        for seg_id in chunk.prev_context_ids
        if seg_id in translated_by_id and seg_id in all_by_id
    ]
    if max_context_lines is not None and max_context_lines >= 0:
        prev_context = prev_context[-max_context_lines:] if max_context_lines > 0 else []
    target_lines: list[dict[str, Any]] = []
    for s in chunk.target_segments:
        next_st = next_start_by_id.get(s.id) if next_start_by_id is not None else None
        eff_win = compute_effective_window_sec(s.start, s.end, next_start=next_st)
        target_syl = compute_target_syllables(eff_win)
        gender = _resolve_segment_gender(s, glossary_slice)
        slot_dur = max(0.0, s.end - s.start)
        gap_after = (next_st - s.end) if next_st is not None else None
        target_lines.append(
            {
                "segment_id": s.id,
                "start": round(s.start, 3),
                "end": round(s.end, 3),
                "speaker": s.speaker,
                "detected_gender": gender,
                "target_syllables": target_syl,
                "budget_hint": _format_budget_hint(gender, target_syl, slot_dur, gap_after),
                "text_en": s.text,
                "max_chars": max(1, int(round(eff_win * RU_CHARS_PER_SEC))),
            }
        )
    next_context = [
        {
            "segment_id": s.id,
            "speaker": s.speaker,
            "text_en": s.text,
        }
        for s in chunk.next_context_segments
    ]
    if max_context_lines is not None and max_context_lines >= 0:
        next_context = next_context[:max_context_lines] if max_context_lines > 0 else []
    payload = {
        "chunk_index": chunk.index,
        "glossary": _compact_glossary_payload(glossary_slice),
        "prev_context_readonly": prev_context,
        "target_lines": target_lines,
        "next_context_readonly": next_context,
    }
    return json.dumps(payload, ensure_ascii=False)


def _build_backfill_user_prompt(
    missing_segments: Sequence[TranscriptSegment],
    glossary_slice: FilmGlossary,
    next_start_by_id: dict[int, float | None] | None = None,
) -> str:
    missing_lines: list[dict[str, Any]] = []
    for s in missing_segments:
        next_st = next_start_by_id.get(s.id) if next_start_by_id is not None else None
        eff_win = compute_effective_window_sec(s.start, s.end, next_start=next_st)
        target_syl = compute_target_syllables(eff_win)
        gender = _resolve_segment_gender(s, glossary_slice)
        slot_dur = max(0.0, s.end - s.start)
        gap_after = (next_st - s.end) if next_st is not None else None
        missing_lines.append(
            {
                "segment_id": s.id,
                "start": round(s.start, 3),
                "end": round(s.end, 3),
                "speaker": s.speaker,
                "detected_gender": gender,
                "target_syllables": target_syl,
                "budget_hint": _format_budget_hint(gender, target_syl, slot_dur, gap_after),
                "text_ru": "",
                "text_en": s.text,
            }
        )
    payload = {
        "glossary": _compact_glossary_payload(glossary_slice),
        "missing_lines": missing_lines,
    }
    return json.dumps(payload, ensure_ascii=False)


def _build_compress_user_prompt(
    overflow_lines: Sequence[TranslatedLine],
    *,
    effective_windows: dict[int, float] | None = None,
    genders_by_id: dict[int, str] | None = None,
    next_start_by_id: dict[int, float | None] | None = None,
) -> str:
    lines_payload: list[dict[str, Any]] = []
    for ln in overflow_lines:
        eff_win = (
            effective_windows.get(ln.segment_id)
            if effective_windows is not None
            else None
        )
        if eff_win is None:
            eff_win = max(ln.end - ln.start, MIN_SLOT_DURATION_SEC)
        target_syl = compute_target_syllables(eff_win)
        gender = genders_by_id.get(ln.segment_id, "unknown") if genders_by_id else "unknown"
        slot_dur = max(0.0, ln.end - ln.start)
        next_st = next_start_by_id.get(ln.segment_id) if next_start_by_id is not None else None
        gap_after = (next_st - ln.end) if next_st is not None else None
        lines_payload.append(
            {
                "segment_id": ln.segment_id,
                "speaker": ln.speaker,
                "detected_gender": gender,
                "text_ru": ln.text_ru,
                "current_syllables": count_ru_syllables(ln.text_ru),
                "target_syllables": target_syl,
                "budget_hint": _format_budget_hint(gender, target_syl, slot_dur, gap_after),
                "max_chars": max(1, int(round(eff_win * RU_CHARS_PER_SEC * 1.15))),
            }
        )
    payload = {"lines": lines_payload}
    return json.dumps(payload, ensure_ascii=False)


def _complete_json_with_retry(
    llm: BaseLLMProvider,
    system_prompt: str,
    user_prompt: str,
    response_model: type[_TModel],
    *,
    logger: BlindLogger,
    stage: str,
    chunk_id: str,
    max_attempts: int = LLM_TRANSIENT_RETRY_ATTEMPTS,
    backoff_sec: Sequence[float] = LLM_TRANSIENT_RETRY_BACKOFF_SEC,
) -> _TModel:
    """Retry `llm.complete_json` on transient `ProviderError` with Zero-Spoiler backoff logs."""
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        try:
            return llm.complete_json(system_prompt, user_prompt, response_model)
        except (ProviderNotAvailableError, LLMResponseFormatError):
            raise
        except ProviderError as exc:
            if attempt + 1 >= attempts:
                raise
            logger.log_warning(
                "llm_transient_retry",
                stage=stage,
                detail=f"{chunk_id}: attempt={attempt + 1}/{attempts} ({type(exc).__name__})",
            )
            if backoff_sec:
                delay = float(backoff_sec[min(attempt, len(backoff_sec) - 1)])
                if delay > 0.0:
                    time.sleep(delay)
    raise AssertionError("unreachable")


def _translate_chunk_with_adaptive_split(
    llm: BaseLLMProvider,
    chunk: TranslationChunkWindow,
    translated_by_id: dict[int, TranslatedLine],
    post_by_id: dict[int, TranscriptSegment],
    glossary_slice: FilmGlossary,
    *,
    next_start_by_id: dict[int, float | None],
    logger: BlindLogger,
    translate_stage: str,
    chunk_id: str,
    max_context_lines: int | None = None,
) -> ChunkTranslationResponse:
    """Translate *chunk*, recursively halving on format/transient `ProviderError`."""
    user_prompt = _build_translate_user_prompt(
        chunk,
        translated_by_id,
        post_by_id,
        glossary_slice,
        next_start_by_id=next_start_by_id,
        max_context_lines=max_context_lines,
    )
    split_err_type = ""
    try:
        if len(chunk.target_segments) <= 1:
            return _complete_json_with_retry(
                llm,
                _TRANSLATE_SYSTEM_PROMPT,
                user_prompt,
                ChunkTranslationResponse,
                logger=logger,
                stage=translate_stage,
                chunk_id=chunk_id,
            )
        return llm.complete_json(
            _TRANSLATE_SYSTEM_PROMPT,
            user_prompt,
            ChunkTranslationResponse,
        )
    except ProviderNotAvailableError:
        raise
    except ProviderError as exc:
        if len(chunk.target_segments) <= 1:
            raise
        split_err_type = type(exc).__name__

    logger.log_warning(
        "chunk_translate_split_retry",
        stage=translate_stage,
        detail=f"{chunk_id}: split {len(chunk.target_segments)} ({split_err_type})",
    )
    mid = len(chunk.target_segments) // 2
    left_segs = list(chunk.target_segments[:mid])
    right_segs = list(chunk.target_segments[mid:])

    left_chunk = TranslationChunkWindow(
        index=chunk.index,
        bucket_index=chunk.bucket_index,
        window_start=chunk.window_start,
        window_end=chunk.window_end,
        target_segments=left_segs,
        prev_context_ids=list(chunk.prev_context_ids),
        next_context_segments=list(right_segs[:6]) + list(chunk.next_context_segments[:6]),
    )
    left_resp = _translate_chunk_with_adaptive_split(
        llm,
        left_chunk,
        translated_by_id,
        post_by_id,
        glossary_slice,
        next_start_by_id=next_start_by_id,
        logger=logger,
        translate_stage=translate_stage,
        chunk_id=chunk_id,
        max_context_lines=6,
    )

    local_translated = dict(translated_by_id)
    left_by_id = {s.id: s for s in left_segs}
    for line in left_resp.lines:
        seg = left_by_id.get(line.segment_id)
        if seg is not None and line.text_ru.strip() and line.segment_id not in local_translated:
            local_translated[line.segment_id] = TranslatedLine(
                segment_id=seg.id,
                start=seg.start,
                end=seg.end,
                speaker=seg.speaker,
                text_ru=line.text_ru.strip(),
            )

    right_chunk = TranslationChunkWindow(
        index=chunk.index,
        bucket_index=chunk.bucket_index,
        window_start=chunk.window_start,
        window_end=chunk.window_end,
        target_segments=right_segs,
        prev_context_ids=list(chunk.prev_context_ids[-6:]) + [s.id for s in left_segs[-6:]],
        next_context_segments=list(chunk.next_context_segments),
    )
    right_resp = _translate_chunk_with_adaptive_split(
        llm,
        right_chunk,
        local_translated,
        post_by_id,
        glossary_slice,
        next_start_by_id=next_start_by_id,
        logger=logger,
        translate_stage=translate_stage,
        chunk_id=chunk_id,
        max_context_lines=6,
    )

    return ChunkTranslationResponse(
        chunk_index=chunk.index,
        lines=list(left_resp.lines) + list(right_resp.lines),
        new_glossary_entries=(
            list(left_resp.new_glossary_entries) + list(right_resp.new_glossary_entries)
        ),
        warnings_count=left_resp.warnings_count + right_resp.warnings_count,
    )


def run_s04_llm_translate(
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    transcript: TranscriptRawResult,
    registry: ProviderRegistry,
    state: StateStore,
    logger: BlindLogger,
) -> TranslationStageResult:
    """Run S04 3-pass local LLM translation (ASR repair, glossary, ±3 min chunks)."""
    stage = PipelineStage.LLM_TRANSLATE.value
    repair_stage = "s04_repair"
    glossary_stage = "s04_glossary"
    translate_stage = "s04_translate"

    glossary_rel = "glossary.json"
    translated_rel = "translated_lines.json"
    repaired_rel = f"{stage}/transcript_repaired.json"

    glossary_path = job_dir / glossary_rel
    translated_path = job_dir / translated_rel
    stage_dir = job_dir / stage
    repaired_path = job_dir / repaired_rel
    summary_path = stage_dir / "summary.json"

    if (
        state.is_done(stage)
        and glossary_path.exists()
        and translated_path.exists()
        and summary_path.exists()
    ):
        logger.log_event("stage_skipped", stage=stage)
        return TranslationStageResult.model_validate_json(summary_path.read_text(encoding="utf-8"))

    logger.log_stage_start(stage)
    t0 = time.monotonic()
    stage_dir.mkdir(parents=True, exist_ok=True)

    active_segments = sorted(
        [
            seg.model_copy()
            for seg in transcript.segments
            if seg.status != SegmentStatus.DROPPED_HALLUCINATION and seg.text.strip()
        ],
        key=lambda s: (s.start, s.end, s.id),
    )

    if not active_segments:
        empty_glossary = FilmGlossary()
        _atomic_write_text(repaired_path, "[]\n")
        _atomic_write_text(glossary_path, empty_glossary.model_dump_json(indent=2) + "\n")
        _atomic_write_text(translated_path, "[]\n")
        state.save_artifact(stage, "glossary_json", glossary_rel)
        state.save_artifact(stage, "translated_lines_json", translated_rel)
        state.save_artifact(stage, "repaired_transcript_json", repaired_rel)
        result = TranslationStageResult(
            glossary_path=glossary_rel,
            translated_lines_path=translated_rel,
            repaired_transcript_path=repaired_rel,
        )
        _atomic_write_text(summary_path, result.model_dump_json(indent=2) + "\n")
        elapsed = time.monotonic() - t0
        state.mark_done(stage, duration_sec=elapsed)
        logger.log_stage_end(
            stage,
            duration_sec=elapsed,
            status="done",
            metrics={
                "repaired_count": 0,
                "glossary_terms_count": 0,
                "chunks_translated": 0,
                "length_retries": 0,
                "overflow_after_retry": 0,
            },
        )
        return result

    try:
        llm = registry.get_llm()
    except Exception as exc:
        _raise_stage_error(
            exc,
            blind_mode=job_cfg.blind_mode,
            stage=stage,
            error_code="llm_provider_init_failed",
            state=state,
            logger=logger,
            parent_stage=stage,
            elapsed_sec=time.monotonic() - t0,
            translated_path=translated_path,
        )

    repaired_count = 0
    length_retries = 0
    overflow_after_retry = 0
    missing_fallbacks_count = 0

    try:
        # ------------------------------------------------------------------
        # Pass 1: ASR Repair (10-minute blocks, SUSPECT segments only)
        # ------------------------------------------------------------------
        repair_blocks = partition_into_time_blocks(active_segments, BLOCK_DURATION_SEC)
        seg_by_id: dict[int, TranscriptSegment] = {s.id: s for s in active_segments}
        cast_names = _load_cast_names_for_repair(Path(job_cfg.voice_bank_dir))

        for block in repair_blocks:
            block_id = f"block_{block.index:04d}"
            repair_ckpt = stage_dir / f"repair_{block_id}.json"
            suspect_segs = [s for s in block.segments if s.status == SegmentStatus.SUSPECT]

            if not suspect_segs:
                if not state.is_done(repair_stage, chunk_id=block_id):
                    state.mark_done(repair_stage, chunk_id=block_id, meta={"suspects": 0})
                continue

            if state.is_done(repair_stage, chunk_id=block_id) and repair_ckpt.exists():
                repair_resp = ASRRepairBlockResponse.model_validate_json(
                    repair_ckpt.read_text(encoding="utf-8")
                )
            else:
                try:
                    user_prompt = _build_repair_user_prompt(
                        block, active_segments, cast_names=cast_names
                    )
                    repair_resp = _complete_json_with_retry(
                        llm,
                        _REPAIR_SYSTEM_PROMPT,
                        user_prompt,
                        ASRRepairBlockResponse,
                        logger=logger,
                        stage=repair_stage,
                        chunk_id=block_id,
                    )
                    _atomic_write_text(repair_ckpt, repair_resp.model_dump_json(indent=2) + "\n")
                    state.mark_done(
                        repair_stage,
                        chunk_id=block_id,
                        meta={"suspects": len(suspect_segs)},
                    )
                    logger.log_chunk_progress(repair_stage, block.index + 1, len(repair_blocks))
                except Exception as exc:
                    _raise_stage_error(
                        exc,
                        blind_mode=job_cfg.blind_mode,
                        stage=repair_stage,
                        error_code="asr_repair_failed",
                        state=state,
                        logger=logger,
                        chunk_id=block_id,
                        parent_stage=stage,
                        elapsed_sec=time.monotonic() - t0,
                        translated_path=translated_path,
                    )

            suspect_ids = {s.id for s in suspect_segs}
            for patch in repair_resp.repairs:
                if patch.segment_id not in suspect_ids:
                    continue
                target_seg = seg_by_id[patch.segment_id]
                cleaned_text = patch.repaired_text_en.strip()
                if patch.drop_as_hallucination or not cleaned_text:
                    seg_by_id[patch.segment_id] = target_seg.model_copy(
                        update={"status": SegmentStatus.DROPPED_HALLUCINATION}
                    )
                else:
                    seg_by_id[patch.segment_id] = target_seg.model_copy(
                        update={"text": cleaned_text, "status": SegmentStatus.REPAIRED}
                    )
                    repaired_count += 1

        post_repair_segments = sorted(
            [
                seg
                for seg in seg_by_id.values()
                if seg.status != SegmentStatus.DROPPED_HALLUCINATION and seg.text.strip()
            ],
            key=lambda s: (s.start, s.end, s.id),
        )
        _atomic_write_text(
            repaired_path,
            json.dumps(
                [s.model_dump(mode="json") for s in post_repair_segments],
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        state.save_artifact(stage, "repaired_transcript_json", repaired_rel)

        # ------------------------------------------------------------------
        # Pass 2: Incremental Glossary (10-minute blocks)
        # ------------------------------------------------------------------
        active_speaker_ids = {
            s.speaker.strip()
            for s in post_repair_segments
            if s.status != SegmentStatus.DROPPED_HALLUCINATION and s.speaker.strip()
        }
        seeded_speakers: list[SpeakerProfile] = []
        for spk_id, det_g in sorted(transcript.speaker_genders.items()):
            if active_speaker_ids and spk_id not in active_speaker_ids:
                continue
            if det_g in ("male", "female"):
                seeded_speakers.append(
                    SpeakerProfile(speaker_id=spk_id, gender=det_g, detected_gender=det_g)
                )
        glossary = FilmGlossary(speakers=seeded_speakers)
        glossary_blocks = partition_into_time_blocks(post_repair_segments, BLOCK_DURATION_SEC)
        for block in glossary_blocks:
            block_id = f"block_{block.index:04d}"
            glossary_ckpt = stage_dir / f"glossary_{block_id}.json"

            if state.is_done(glossary_stage, chunk_id=block_id) and glossary_ckpt.exists():
                glossary = FilmGlossary.model_validate_json(
                    glossary_ckpt.read_text(encoding="utf-8")
                )
                if active_speaker_ids:
                    glossary = glossary.model_copy(
                        update={
                            "speakers": [
                                s
                                for s in glossary.speakers
                                if s.speaker_id in active_speaker_ids
                            ]
                        }
                    )
            else:
                try:
                    user_prompt = _build_glossary_user_prompt(block, glossary)
                    update = _complete_json_with_retry(
                        llm,
                        _GLOSSARY_SYSTEM_PROMPT,
                        user_prompt,
                        GlossaryBlockUpdateResponse,
                        logger=logger,
                        stage=glossary_stage,
                        chunk_id=block_id,
                    )
                    glossary = merge_glossary(
                        glossary,
                        update,
                        allowed_speaker_ids=active_speaker_ids or None,
                    )
                    _atomic_write_text(glossary_ckpt, glossary.model_dump_json(indent=2) + "\n")
                    _atomic_write_text(glossary_path, glossary.model_dump_json(indent=2) + "\n")
                    state.mark_done(
                        glossary_stage,
                        chunk_id=block_id,
                        meta={"terms": len(glossary.entries), "speakers": len(glossary.speakers)},
                    )
                    logger.log_chunk_progress(glossary_stage, block.index + 1, len(glossary_blocks))
                except (
                    LLMResponseFormatError,
                    ValidationError,
                    ValueError,
                    json.JSONDecodeError,
                ) as exc:
                    logger.log_warning(
                        "glossary_extract_failed_fallback",
                        stage=glossary_stage,
                        detail=f"{block_id}: {type(exc).__name__}",
                    )
                    _atomic_write_text(glossary_ckpt, glossary.model_dump_json(indent=2) + "\n")
                    _atomic_write_text(glossary_path, glossary.model_dump_json(indent=2) + "\n")
                    state.mark_done(
                        glossary_stage,
                        chunk_id=block_id,
                        meta={
                            "terms": len(glossary.entries),
                            "speakers": len(glossary.speakers),
                            "fallback": True,
                        },
                    )
                    logger.log_chunk_progress(glossary_stage, block.index + 1, len(glossary_blocks))
                except Exception as exc:
                    _raise_stage_error(
                        exc,
                        blind_mode=job_cfg.blind_mode,
                        stage=glossary_stage,
                        error_code="glossary_extract_failed",
                        state=state,
                        logger=logger,
                        chunk_id=block_id,
                        parent_stage=stage,
                        elapsed_sec=time.monotonic() - t0,
                        translated_path=translated_path,
                    )

        _atomic_write_text(glossary_path, glossary.model_dump_json(indent=2) + "\n")
        state.save_artifact(stage, "glossary_json", glossary_rel)

        # ------------------------------------------------------------------
        # Pass 3: Contextual Translation (3-min chunks, -3/+3 min window)
        # ------------------------------------------------------------------
        post_by_id = {s.id: s for s in post_repair_segments}
        next_start_by_id: dict[int, float | None] = {
            seg.id: (
                post_repair_segments[pos + 1].start
                if pos + 1 < len(post_repair_segments)
                else None
            )
            for pos, seg in enumerate(post_repair_segments)
        }
        eff_window_by_id: dict[int, float] = {
            seg.id: compute_effective_window_sec(
                seg.start, seg.end, next_start=next_start_by_id[seg.id]
            )
            for seg in post_repair_segments
        }
        chunks = build_translation_chunks(
            post_repair_segments,
            chunk_duration_sec=CHUNK_DURATION_SEC,
            context_window_sec=CONTEXT_WINDOW_SEC,
        )
        translated_by_id: dict[int, TranslatedLine] = {}

        for chunk in chunks:
            chunk_id = f"chunk_{chunk.index:04d}"
            chunk_ckpt = stage_dir / f"translate_{chunk_id}.json"
            target_ids = {s.id for s in chunk.target_segments}

            if state.is_done(translate_stage, chunk_id=chunk_id) and chunk_ckpt.exists():
                saved_resp = ChunkTranslationResponse.model_validate_json(
                    chunk_ckpt.read_text(encoding="utf-8")
                )
                for line in saved_resp.lines:
                    if line.segment_id in target_ids:
                        translated_by_id[line.segment_id] = line
                        if line.retry_count > 0:
                            length_retries += 1
                        if (line.duration_ratio or 0.0) > OVERFLOW_RATIO_THRESHOLD:
                            overflow_after_retry += 1
                missing_fallbacks_count += saved_resp.warnings_count
                if saved_resp.new_glossary_entries:
                    glossary = merge_glossary(
                        glossary,
                        GlossaryBlockUpdateResponse(entries=saved_resp.new_glossary_entries),
                        increment_blocks=False,
                        allowed_speaker_ids=active_speaker_ids or None,
                    )
                continue

            window_segs = [
                post_by_id[sid] for sid in chunk.prev_context_ids if sid in post_by_id
            ] + list(chunk.target_segments) + list(chunk.next_context_segments)
            glossary_slice = slice_glossary_for_window(glossary, window_segs)

            try:
                resp = _translate_chunk_with_adaptive_split(
                    llm,
                    chunk,
                    translated_by_id,
                    post_by_id,
                    glossary_slice,
                    next_start_by_id=next_start_by_id,
                    logger=logger,
                    translate_stage=translate_stage,
                    chunk_id=chunk_id,
                )
            except Exception as exc:
                if registry.is_cuda_oom(exc):
                    registry.handle_cuda_oom()
                _raise_stage_error(
                    exc,
                    blind_mode=job_cfg.blind_mode,
                    stage=translate_stage,
                    error_code="chunk_translate_failed",
                    state=state,
                    logger=logger,
                    chunk_id=chunk_id,
                    parent_stage=stage,
                    elapsed_sec=time.monotonic() - t0,
                    translated_path=translated_path,
                )

            # Resilient segment_id mapping: ignore context IDs, backfill missing target IDs
            mapped_ru: dict[int, str] = {}
            for item in resp.lines:
                if item.segment_id not in target_ids:
                    continue
                if item.segment_id in mapped_ru:
                    continue
                text_ru = item.text_ru.strip()
                if text_ru:
                    mapped_ru[item.segment_id] = text_ru

            missing_segs = [s for s in chunk.target_segments if s.id not in mapped_ru]
            chunk_missing_fallbacks = 0
            if missing_segs:
                try:
                    backfill_prompt = _build_backfill_user_prompt(
                        missing_segs,
                        glossary_slice,
                        next_start_by_id=next_start_by_id,
                    )
                    backfill_resp = _complete_json_with_retry(
                        llm,
                        _BACKFILL_SYSTEM_PROMPT,
                        backfill_prompt,
                        MissingLinesBackfillResponse,
                        logger=logger,
                        stage=translate_stage,
                        chunk_id=f"{chunk_id}_backfill",
                    )
                    missing_id_set = {s.id for s in missing_segs}
                    for patch_line in backfill_resp.lines:
                        if (
                            patch_line.segment_id in missing_id_set
                            and patch_line.segment_id not in mapped_ru
                            and patch_line.text_ru.strip()
                        ):
                            mapped_ru[patch_line.segment_id] = patch_line.text_ru.strip()
                except ProviderError:
                    pass

            chunk_lines: list[TranslatedLine] = []
            for seg in chunk.target_segments:
                text_ru = mapped_ru.get(seg.id, "")
                if not text_ru:
                    text_ru = seg.text.strip()
                    chunk_missing_fallbacks += 1
                    missing_fallbacks_count += 1
                    logger.log_warning("missing_segment_fallback", stage=stage)
                ratio = compute_duration_ratio(
                    text_ru,
                    seg.start,
                    seg.end,
                    effective_window_sec=eff_window_by_id[seg.id],
                )
                chunk_lines.append(
                    TranslatedLine(
                        segment_id=seg.id,
                        start=seg.start,
                        end=seg.end,
                        speaker=seg.speaker,
                        text_ru=text_ru,
                        duration_ratio=ratio,
                        retry_count=0,
                    )
                )

            # Length control: strictly max 1 targeted retry for >20% syllable overflow lines
            overflow_lines = [
                ln for ln in chunk_lines if (ln.duration_ratio or 0.0) > OVERFLOW_RATIO_THRESHOLD
            ]
            chunk_retries = 0
            if overflow_lines and job_cfg.max_llm_length_retries >= 1:
                compress_resp: LengthCompressionResponse | None = None
                try:
                    genders_by_id = {
                        ln.segment_id: _resolve_segment_gender(
                            post_by_id[ln.segment_id], glossary_slice
                        )
                        for ln in overflow_lines
                        if ln.segment_id in post_by_id
                    }
                    compress_prompt = _build_compress_user_prompt(
                        overflow_lines,
                        effective_windows=eff_window_by_id,
                        genders_by_id=genders_by_id,
                        next_start_by_id=next_start_by_id,
                    )
                    compress_resp = _complete_json_with_retry(
                        llm,
                        _COMPRESS_SYSTEM_PROMPT,
                        compress_prompt,
                        LengthCompressionResponse,
                        logger=logger,
                        stage=translate_stage,
                        chunk_id=f"{chunk_id}_compress",
                    )
                except (LLMResponseFormatError, ValidationError, ValueError) as exc:
                    logger.log_warning(
                        "length_compress_format_fallback",
                        stage=translate_stage,
                        detail=f"{chunk_id}: {type(exc).__name__}",
                    )
                except Exception as exc:
                    if registry.is_cuda_oom(exc):
                        registry.handle_cuda_oom()
                    _raise_stage_error(
                        exc,
                        blind_mode=job_cfg.blind_mode,
                        stage=translate_stage,
                        error_code="length_compress_failed",
                        state=state,
                        logger=logger,
                        chunk_id=chunk_id,
                        parent_stage=stage,
                        elapsed_sec=time.monotonic() - t0,
                        translated_path=translated_path,
                    )

                overflow_ids = {ln.segment_id for ln in overflow_lines}
                compressed_map: dict[int, str] = {}
                if compress_resp is not None:
                    for patch_line in compress_resp.lines:
                        if (
                            patch_line.segment_id in overflow_ids
                            and patch_line.segment_id not in compressed_map
                            and patch_line.text_ru.strip()
                        ):
                            compressed_map[patch_line.segment_id] = patch_line.text_ru.strip()

                updated_lines: list[TranslatedLine] = []
                for ln in chunk_lines:
                    if ln.segment_id in overflow_ids:
                        cand_text = compressed_map.get(ln.segment_id, ln.text_ru)
                        cand_ratio = compute_duration_ratio(
                            cand_text,
                            ln.start,
                            ln.end,
                            effective_window_sec=eff_window_by_id.get(ln.segment_id),
                        )
                        orig_ratio = (
                            ln.duration_ratio if ln.duration_ratio is not None else float("inf")
                        )
                        if cand_ratio <= orig_ratio:
                            new_text = cand_text
                            new_ratio = cand_ratio
                        else:
                            new_text = ln.text_ru
                            new_ratio = orig_ratio
                        updated_lines.append(
                            ln.model_copy(
                                update={
                                    "text_ru": new_text,
                                    "duration_ratio": new_ratio,
                                    "retry_count": 1,
                                }
                            )
                        )
                    else:
                        updated_lines.append(ln)
                chunk_lines = updated_lines
                chunk_retries = 1
                length_retries += 1

            chunk_overflow_after = sum(
                1 for ln in chunk_lines if (ln.duration_ratio or 0.0) > OVERFLOW_RATIO_THRESHOLD
            )
            overflow_after_retry += chunk_overflow_after

            if resp.new_glossary_entries:
                glossary = merge_glossary(
                    glossary,
                    GlossaryBlockUpdateResponse(entries=resp.new_glossary_entries),
                    increment_blocks=False,
                    allowed_speaker_ids=active_speaker_ids or None,
                )

            final_chunk_resp = ChunkTranslationResponse(
                chunk_index=chunk.index,
                lines=chunk_lines,
                new_glossary_entries=resp.new_glossary_entries,
                warnings_count=resp.warnings_count + chunk_missing_fallbacks,
            )
            _atomic_write_text(chunk_ckpt, final_chunk_resp.model_dump_json(indent=2) + "\n")
            state.mark_done(
                translate_stage,
                chunk_id=chunk_id,
                meta={
                    "lines": len(chunk_lines),
                    "retries": chunk_retries,
                    "overflow": chunk_overflow_after,
                    "missing_fallbacks": chunk_missing_fallbacks,
                },
            )
            logger.log_chunk_progress(translate_stage, chunk.index + 1, len(chunks))

            for ln in chunk_lines:
                translated_by_id[ln.segment_id] = ln

        all_lines = [translated_by_id[s.id] for s in post_repair_segments]
    finally:
        registry.maybe_unload("llm", llm)

    if active_speaker_ids:
        glossary = glossary.model_copy(
            update={
                "speakers": [
                    s for s in glossary.speakers if s.speaker_id in active_speaker_ids
                ]
            }
        )
    _atomic_write_text(glossary_path, glossary.model_dump_json(indent=2) + "\n")
    _atomic_write_text(
        translated_path,
        json.dumps(
            [ln.model_dump(mode="json") for ln in all_lines],
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )
    state.save_artifact(stage, "glossary_json", glossary_rel)
    state.save_artifact(stage, "translated_lines_json", translated_rel)

    _allowed_genders = {"male", "female", "child", "nonbinary", "unknown"}
    gender_distribution: dict[str, int] = {}
    for spk in glossary.speakers:
        if active_speaker_ids and spk.speaker_id not in active_speaker_ids:
            continue
        raw_g = spk.detected_gender if spk.detected_gender in ("male", "female") else spk.gender
        norm_g = raw_g.strip().lower()
        bucket = norm_g if norm_g in _allowed_genders else "unknown"
        gender_distribution[bucket] = gender_distribution.get(bucket, 0) + 1

    health_metrics: dict[str, Any] = {
        "repaired_segments": repaired_count,
        "translated_lines": len(all_lines),
        "llm_retries": length_retries,
        "overflow_lines": overflow_after_retry,
        "gender_distribution": gender_distribution,
    }
    logger.update_health(**health_metrics)

    result = TranslationStageResult(
        glossary_path=glossary_rel,
        translated_lines_path=translated_rel,
        repaired_transcript_path=repaired_rel,
        repaired_count=repaired_count,
        glossary_terms_count=len(glossary.entries),
        speakers_count=len(glossary.speakers),
        chunks_translated=len(chunks),
        translated_lines_count=len(all_lines),
        length_retries=length_retries,
        overflow_after_retry=overflow_after_retry,
        missing_fallbacks_count=missing_fallbacks_count,
    )
    _atomic_write_text(summary_path, result.model_dump_json(indent=2) + "\n")

    elapsed = time.monotonic() - t0
    state.mark_done(stage, duration_sec=elapsed, metrics=health_metrics)
    logger.log_stage_end(
        stage,
        duration_sec=elapsed,
        status="done",
        metrics={
            "repaired_count": repaired_count,
            "glossary_terms_count": len(glossary.entries),
            "chunks_translated": len(chunks),
            "length_retries": length_retries,
            "overflow_after_retry": overflow_after_retry,
            "missing_fallbacks_count": missing_fallbacks_count,
        },
    )
    return result


def load_translated_lines(path: Path) -> list[TranslatedLine]:
    """Load and validate `translated_lines.json`."""
    return _TRANSLATED_LINES_ADAPTER.validate_json(path.read_text(encoding="utf-8"))
