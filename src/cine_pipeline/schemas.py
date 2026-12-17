"""Unified Pydantic v2 contracts and enums for cine-pipeline."""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")

SUPPORTED_SOURCE_LANGUAGES: tuple[str, ...] = (
    "auto",
    "en",
    "ru",
    "de",
    "fr",
    "es",
    "it",
    "pt",
    "pl",
    "uk",
    "ja",
    "ko",
    "zh",
    "tr",
    "ar",
)
SUPPORTED_TARGET_LANGUAGES: tuple[str, ...] = (
    "ru",
    "en",
    "de",
    "fr",
    "es",
    "it",
    "pt",
    "pl",
    "uk",
)


def _normalize_language_code(value: Any, *, allowed: tuple[str, ...], default: str) -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise ValueError("Language code must be a string")
    clean = value.strip().lower().replace("_", "-")
    if not clean:
        return default
    if clean in allowed:
        return clean
    base = clean.split("-", 1)[0]
    if base in allowed:
        return base
    raise ValueError(f"Unsupported language '{value}'. Allowed: {', '.join(allowed)}")


def validate_relative_posix_path(value: str) -> str:
    """Validate that *value* is a clean relative POSIX path without traversal."""
    if not value or not value.strip():
        raise ValueError("Path must be a non-empty relative POSIX path")
    if value != value.strip():
        raise ValueError("Path must not have leading or trailing whitespace")
    if "\\" in value:
        raise ValueError("Path must use forward slashes ('/'), not backslashes")
    if value.startswith("/") or _DRIVE_PREFIX_RE.match(value):
        raise ValueError("Path must be relative, not absolute")

    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("Path must not contain empty segments, '.', or '..' traversal")

    cleaned = PurePosixPath(value).as_posix()
    if cleaned in ("", "."):
        raise ValueError("Path must not resolve to '.' or empty")
    return cleaned


class SegmentStatus(StrEnum):
    """Processing status of an ASR or subtitle segment."""

    OK = "ok"
    SUSPECT = "suspect"
    DROPPED_HALLUCINATION = "dropped_hallucination"
    REPAIRED = "repaired"


class SubtitleSource(StrEnum):
    """Source selection strategy for input subtitles."""

    AUTO = "auto"
    INTERNAL_EMBEDDED = "internal_embedded"
    EMBEDDED = "internal_embedded"
    EXTERNAL_FILE = "external_file"
    ASR_ONLY = "asr_only"


class DubVoiceMode(StrEnum):
    """Russian TTS voice selection mode."""

    SOURCE_CLONE = "source_clone"
    VOICE_BANK = "voice_bank"


class QualityPreset(StrEnum):
    """High-level speed vs. quality preset for job execution."""

    FAST = "fast"
    BALANCED = "balanced"
    CINEMA = "cinema"
    CUSTOM = "custom"


AudioCleanupMode = Literal["full", "fast"]
AudioStemsCleanupMode = Literal["full", "fast", "bypass"]


class ProviderMode(StrEnum):
    """Execution mode for a pipeline stage model provider."""

    BUILTIN = "builtin"
    LOCAL_CUSTOM = "local_custom"
    EXTERNAL_API = "external_api"


class PipelineStage(StrEnum):
    """Canonical identifiers for pipeline stages."""

    EXTRACT = "s01_extract"
    AUDIO_STEMS = "s02_audio_stems"
    ASR_DIARIZE = "s03_asr_diarize"
    SUB_SYNC = "s03b_sub_sync"
    LLM_TRANSLATE = "s04_llm_translate"
    SUBTITLES = "s04b_subtitles"
    VOICE_MATCH = "s04c_voice_match"
    TTS_DUB = "s05_tts_dub"
    MIX_VIDEO = "s06_mix_video"


class WordTimestamp(BaseModel):
    """Word-level alignment timestamp."""

    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    word: str
    probability: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_time_range(self) -> WordTimestamp:
        if self.end < self.start:
            raise ValueError("WordTimestamp end must be >= start")
        return self


class TranscriptSegment(BaseModel):
    """Single diarized ASR or subtitle segment."""

    id: int = Field(ge=0)
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    speaker: str = "SPEAKER_00"
    text: str
    status: SegmentStatus = SegmentStatus.OK
    avg_logprob: float | None = None
    compression_ratio: float | None = None
    no_speech_prob: float | None = None
    words: list[WordTimestamp] = Field(default_factory=list)
    arbiter_text: str | None = None
    arbiter_text_en: str | None = None
    source: str = "asr"
    detected_gender: str | None = None
    gender_confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_time_range(self) -> TranscriptSegment:
        if self.end < self.start:
            raise ValueError("TranscriptSegment end must be >= start")
        if self.arbiter_text_en is not None and self.arbiter_text is None:
            self.arbiter_text = self.arbiter_text_en
        elif self.arbiter_text is not None and self.arbiter_text_en is None:
            self.arbiter_text_en = self.arbiter_text
        return self


class GlossaryEntry(BaseModel):
    """Single terminology or character-name entry in the film glossary."""

    source_term: str
    target_term: str
    category: str = "term"
    notes: str = ""
    aliases: list[str] = Field(default_factory=list)

    @field_validator("category", mode="before")
    @classmethod
    def _coerce_null_category(cls, value: Any) -> Any:
        return "term" if value is None else value

    @field_validator("notes", mode="before")
    @classmethod
    def _coerce_null_notes(cls, value: Any) -> Any:
        return "" if value is None else value

    @field_validator("aliases", mode="before")
    @classmethod
    def _coerce_null_aliases(cls, value: Any) -> Any:
        return [] if value is None else value


class SpeakerProfile(BaseModel):
    """Diarized speaker metadata and optional voice-bank binding."""

    speaker_id: str
    character_name: str | None = None
    gender: str = "unknown"
    detected_gender: str | None = None
    age_group: str = "adult"
    formality: str = "unknown"
    tone: str = ""
    voice_bank_id: str | None = None
    match_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    match_signals: dict[str, float] = Field(default_factory=dict)

    @field_validator("gender", "formality", mode="before")
    @classmethod
    def _coerce_null_unknown_str(cls, value: Any) -> Any:
        return "unknown" if value is None else value

    @field_validator("age_group", mode="before")
    @classmethod
    def _coerce_null_age_group(cls, value: Any) -> Any:
        return "adult" if value is None else value

    @field_validator("tone", mode="before")
    @classmethod
    def _coerce_null_tone(cls, value: Any) -> Any:
        return "" if value is None else value

    @field_validator("match_signals", mode="before")
    @classmethod
    def _coerce_null_match_signals(cls, value: Any) -> Any:
        return {} if value is None else value


class FilmGlossary(BaseModel):
    """Incrementally built glossary and speaker table for a film."""

    film_title: str | None = None
    entries: list[GlossaryEntry] = Field(default_factory=list)
    speakers: list[SpeakerProfile] = Field(default_factory=list)
    style_notes: str = ""
    blocks_processed: int = Field(default=0, ge=0)


def _safe_nonneg_float(value: Any) -> float:
    """Coerce an arbitrary LLM timestamp value to a finite non-negative float."""
    if value is None or isinstance(value, bool):
        return 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(parsed) or parsed < 0.0:
        return 0.0
    return parsed


class TranslatedLine(BaseModel):
    """Translated Russian dialogue line bound to a source segment."""

    segment_id: int = Field(ge=0)
    start: float = Field(default=0.0, ge=0.0)
    end: float = Field(default=0.0, ge=0.0)
    speaker: str = ""
    text_ru: str = ""
    duration_ratio: float | None = Field(default=None, gt=0.0)
    retry_count: int = Field(default=0, ge=0, le=1)
    accented_text_ru: str | None = None
    voice_override: str | None = None

    @field_validator("voice_override", mode="before")
    @classmethod
    def _validate_voice_override(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("voice_override must be a string or null")
        clean = value.strip()
        if not clean:
            return None
        if "/" in clean or "\\" in clean or ".." in clean or "\x00" in clean:
            raise ValueError("voice_override must not contain path separators, '..', or null bytes")
        return clean

    @field_validator("start", "end", mode="before")
    @classmethod
    def _coerce_null_time(cls, value: Any) -> Any:
        return 0.0 if value is None else value

    @field_validator("speaker", "text_ru", mode="before")
    @classmethod
    def _coerce_null_str(cls, value: Any) -> Any:
        return "" if value is None else value

    @field_validator("duration_ratio", mode="before")
    @classmethod
    def _coerce_nonpositive_duration_ratio(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, bool):
            try:
                if float(value) <= 0.0:
                    return None
            except (TypeError, ValueError):
                pass
        return value

    @field_validator("retry_count", mode="before")
    @classmethod
    def _coerce_retry_count(cls, value: Any) -> Any:
        if value is None:
            return 0
        if isinstance(value, int) and not isinstance(value, bool):
            return min(1, max(0, value))
        return value

    @model_validator(mode="after")
    def _validate_time_range(self) -> TranslatedLine:
        if "end" not in self.model_fields_set and self.end < self.start:
            self.end = self.start
        elif self.end < self.start:
            raise ValueError("TranslatedLine end must be >= start")
        return self


class ChunkTranslationResponse(BaseModel):
    """Structured LLM output for a single 3-minute translation chunk."""

    chunk_index: int = Field(default=0, ge=0)
    lines: list[TranslatedLine] = Field(default_factory=list)
    new_glossary_entries: list[GlossaryEntry] = Field(default_factory=list)
    warnings_count: int = Field(default=0, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _normalize_llm_payload(cls, value: Any) -> Any:
        if isinstance(value, list):
            value = {"lines": value}
        if not isinstance(value, dict):
            return value
        expected_keys = {
            "chunk_index",
            "lines",
            "new_glossary_entries",
            "warnings_count",
            "target_lines",
            "translations",
        }
        if value and not any(k in value for k in expected_keys):
            raise ValueError("ChunkTranslationResponse payload missing expected keys")

        data = dict(value)
        if data.get("chunk_index") is None:
            data["chunk_index"] = 0
        if data.get("warnings_count") is None:
            data["warnings_count"] = 0

        raw_lines = data.get("lines")
        if raw_lines is None or (isinstance(raw_lines, list) and not raw_lines):
            for alt_list_key in ("target_lines", "translations"):
                alt_list = data.get(alt_list_key)
                if isinstance(alt_list, list) and alt_list:
                    raw_lines = alt_list
                    break
            else:
                if raw_lines is None:
                    raw_lines = []

        if isinstance(raw_lines, list):
            normalized_lines: list[Any] = []
            for item in raw_lines:
                if isinstance(item, TranslatedLine):
                    normalized_lines.append(item)
                    continue
                if not isinstance(item, dict):
                    continue
                entry = dict(item)
                if entry.get("segment_id") is None and "id" in entry:
                    entry["segment_id"] = entry["id"]
                raw_seg_id = entry.get("segment_id")
                if isinstance(raw_seg_id, bool) or raw_seg_id is None:
                    continue
                if isinstance(raw_seg_id, float) and not raw_seg_id.is_integer():
                    continue
                try:
                    seg_id_int = int(raw_seg_id)
                except (TypeError, ValueError):
                    continue
                if seg_id_int < 0:
                    continue
                entry["segment_id"] = seg_id_int

                if entry.get("text_ru") is None:
                    for alt_text_key in ("text", "translation"):
                        if entry.get(alt_text_key) is not None:
                            entry["text_ru"] = entry[alt_text_key]
                            break
                    else:
                        entry["text_ru"] = ""

                start_val = _safe_nonneg_float(entry.get("start"))
                end_val = _safe_nonneg_float(entry.get("end"))
                entry["start"] = start_val
                entry["end"] = max(start_val, end_val)
                normalized_lines.append(entry)
            data["lines"] = normalized_lines

        raw_entries = data.get("new_glossary_entries")
        if raw_entries is None:
            data["new_glossary_entries"] = []
        elif isinstance(raw_entries, list):
            clean_entries: list[Any] = []
            for g_item in raw_entries:
                if isinstance(g_item, GlossaryEntry):
                    clean_entries.append(g_item)
                elif isinstance(g_item, dict):
                    src = g_item.get("source_term")
                    tgt = g_item.get("target_term")
                    if (
                        isinstance(src, str)
                        and src.strip()
                        and isinstance(tgt, str)
                        and tgt.strip()
                    ):
                        clean_entries.append(g_item)
            data["new_glossary_entries"] = clean_entries

        return data


class HealthReport(BaseModel):
    """Zero-Spoiler numeric telemetry summary for a pipeline run."""

    job_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    blind_mode: bool = True
    total_segments: int = Field(default=0, ge=0)
    suspect_segments: int = Field(default=0, ge=0)
    repaired_segments: int = Field(default=0, ge=0)
    dropped_hallucinations: int = Field(default=0, ge=0)
    translated_lines: int = Field(default=0, ge=0)
    llm_retries: int = Field(default=0, ge=0)
    overflow_lines: int = Field(default=0, ge=0)
    tts_segments_synthesized: int = Field(default=0, ge=0)
    atempo_clamped_count: int = Field(default=0, ge=0)
    speakers_detected: int = Field(default=0, ge=0)
    voice_bank_matched: int = Field(default=0, ge=0)
    voice_bank_archetypes_assigned: int = Field(default=0, ge=0)
    voice_bank_anchored_count: int = Field(default=0, ge=0)
    voice_bank_reassignments: int = Field(default=0, ge=0)
    voice_bank_line_overrides_count: int = Field(default=0, ge=0)
    voice_bank_early_exit_minute: float | None = Field(default=None, ge=0.0)
    auto_crop_box: dict[str, int] | None = None
    untranslated_critical_count: int = Field(default=0, ge=0)
    stage_durations_sec: dict[str, float] = Field(default_factory=dict)
    stage_statuses: dict[str, str] = Field(default_factory=dict)
    error_count: int = Field(default=0, ge=0)
    warning_count: int = Field(default=0, ge=0)
    speaker_collapse_warning: bool = False
    high_suspect_rate_warning: bool = False
    speech_coverage_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    mean_atempo: float = Field(default=1.0, gt=0.0)
    gender_distribution: dict[str, int] = Field(default_factory=dict)


class StageProviderConfig(BaseModel):
    """Model provider configuration for a single pipeline stage."""

    mode: ProviderMode = ProviderMode.BUILTIN
    provider_id: str
    model_name: str
    local_weights_path: str | None = None
    local_vocab_path: str | None = None
    api_base_url: str | None = None
    secret_name: str | None = None
    device: str = "auto"
    roformer_batch_size: int | None = Field(default=None, ge=1)
    batch_size: int | None = Field(default=None, ge=1)
    extra_params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("local_weights_path", "local_vocab_path")
    @classmethod
    def _validate_optional_posix_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_relative_posix_path(value)

    def requires_cloud_api_key(self) -> bool:
        """Return True when this stage requires an external API key or secret."""
        return self.mode == ProviderMode.EXTERNAL_API or self.secret_name is not None


def _default_audio_crowd() -> StageProviderConfig:
    return StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="audio_separator",
        model_name="mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt",
    )


def _default_audio_vocals() -> StageProviderConfig:
    return StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="audio_separator",
        model_name="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    )


def _default_audio_dereverb() -> StageProviderConfig:
    return StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="audio_separator",
        model_name="dereverb_mel_band_roformer_mono_anvuew.ckpt",
    )


def _default_asr_primary() -> StageProviderConfig:
    return StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="faster_whisper",
        model_name="large-v3-turbo",
    )


def _default_asr_arbiter() -> StageProviderConfig:
    return StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="onnx_asr",
        model_name="nemo-parakeet-tdt-0.6b-v3",
    )


def _default_diarization() -> StageProviderConfig:
    return StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="diarizen",
        model_name="BUT-FIT/diarizen-wavlm-large-s80-md-v2",
    )


def _default_gender_classifier() -> StageProviderConfig:
    return StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="onnx_gender",
        model_name="prithivMLmods/Common-Voice-Gender-Detection-ONNX",
    )


def _default_llm() -> StageProviderConfig:
    return StageProviderConfig(
        mode=ProviderMode.LOCAL_CUSTOM,
        provider_id="openai_compat",
        api_base_url="http://127.0.0.1:11434/v1",
        model_name="qwen3:8b",
        extra_params={"think": False},
    )


def _default_face_recognition() -> StageProviderConfig:
    return StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="insightface",
        model_name="buffalo_l",
    )


def _default_voiceprint() -> StageProviderConfig:
    return StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="pyannote",
        model_name="pyannote/wespeaker-voxceleb-resnet34-LM",
    )


def _default_accentizer() -> StageProviderConfig:
    return StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="ruaccent",
        model_name="turbo3.1",
    )


def _default_tts() -> StageProviderConfig:
    return StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="f5_tts",
        model_name="Andreevai/f5-tts-russian-emotional",
    )


def _default_video_upscale() -> StageProviderConfig:
    return StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="ffmpeg_clean",
        model_name="vidstab_hqdn3d",
    )


VramPolicy = Literal["strict_unload", "balanced_40gb", "resident_80gb"]


class ModelsProfileConfig(BaseModel):
    """Complete model provider profile; defaults are 100% local with zero cloud API keys."""

    vram_policy: VramPolicy = "strict_unload"
    llm_url_env_scope: str | None = None
    audio_crowd: StageProviderConfig = Field(default_factory=_default_audio_crowd)
    audio_vocals: StageProviderConfig = Field(default_factory=_default_audio_vocals)
    audio_dereverb: StageProviderConfig = Field(default_factory=_default_audio_dereverb)
    asr_primary: StageProviderConfig = Field(default_factory=_default_asr_primary)
    asr_arbiter: StageProviderConfig = Field(default_factory=_default_asr_arbiter)
    diarization: StageProviderConfig = Field(default_factory=_default_diarization)
    gender_classifier: StageProviderConfig = Field(default_factory=_default_gender_classifier)
    llm: StageProviderConfig = Field(default_factory=_default_llm)
    face_recognition: StageProviderConfig = Field(default_factory=_default_face_recognition)
    voiceprint: StageProviderConfig = Field(default_factory=_default_voiceprint)
    accentizer: StageProviderConfig = Field(default_factory=_default_accentizer)
    tts: StageProviderConfig = Field(default_factory=_default_tts)
    video_upscale: StageProviderConfig = Field(default_factory=_default_video_upscale)

    def all_stages(self) -> dict[str, StageProviderConfig]:
        """Return a mapping of stage provider keys to their configurations."""
        return {
            "audio_crowd": self.audio_crowd,
            "audio_vocals": self.audio_vocals,
            "audio_dereverb": self.audio_dereverb,
            "asr_primary": self.asr_primary,
            "asr_arbiter": self.asr_arbiter,
            "diarization": self.diarization,
            "gender_classifier": self.gender_classifier,
            "llm": self.llm,
            "face_recognition": self.face_recognition,
            "voiceprint": self.voiceprint,
            "accentizer": self.accentizer,
            "tts": self.tts,
            "video_upscale": self.video_upscale,
        }

    def requires_any_cloud_api_key(self) -> bool:
        """Return True if any configured stage requires a cloud API key."""
        return any(cfg.requires_cloud_api_key() for cfg in self.all_stages().values())

    @classmethod
    def with_local_llm(cls, api_base_url: str, model_name: str) -> ModelsProfileConfig:
        """Return default local profile with Ollama/OpenAI-compat URL and model overridden."""
        llm_cfg = StageProviderConfig(
            mode=ProviderMode.LOCAL_CUSTOM,
            provider_id="openai_compat",
            api_base_url=api_base_url,
            model_name=model_name,
            extra_params={"think": False},
        )
        return cls(llm=llm_cfg)


class VoiceEntryType(StrEnum):
    """Category of voice bank entry (`cast` actor or fallback `archetype`)."""

    CAST = "cast"
    ARCHETYPE = "archetype"


class VoiceBankEntry(BaseModel):
    """Voice bank actor/archetype entry with strictly relative POSIX asset paths."""

    id: str
    display_name: str
    entry_type: VoiceEntryType = VoiceEntryType.CAST
    is_rumor: bool = False
    gender: str = "unknown"
    age_group: str = "adult"
    aliases: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    ru_ref_wav: str
    ru_ref_text: str
    en_voiceprint_npy: str | None = None
    face_ref_images: list[str] = Field(default_factory=list)
    face_embedding_npy: str | None = None

    @field_validator("id")
    @classmethod
    def _validate_entry_id(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("VoiceBankEntry id must not be empty")
        if "/" in clean or "\\" in clean or ".." in clean:
            raise ValueError("VoiceBankEntry id must not contain path separators or '..'")
        return clean

    @field_validator("ru_ref_wav")
    @classmethod
    def _validate_required_posix_path(cls, value: str) -> str:
        return validate_relative_posix_path(value)

    @field_validator("en_voiceprint_npy", "face_embedding_npy")
    @classmethod
    def _validate_optional_posix_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_relative_posix_path(value)

    @field_validator("face_ref_images")
    @classmethod
    def _validate_posix_path_list(cls, values: list[str]) -> list[str]:
        return [validate_relative_posix_path(item) for item in values]

    @model_validator(mode="after")
    def _infer_entry_type_from_path(self) -> VoiceBankEntry:
        if "entry_type" not in self.model_fields_set and self.ru_ref_wav.startswith("archetypes/"):
            self.entry_type = VoiceEntryType.ARCHETYPE
        return self


class VoiceBankManifest(BaseModel):
    """Manifest contract for `assets/voice_bank/manifest.json`."""

    version: int = Field(default=1, ge=1)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    entries: list[VoiceBankEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> VoiceBankManifest:
        seen: set[str] = set()
        for entry in self.entries:
            if entry.id in seen:
                raise ValueError(f"Duplicate VoiceBankEntry id in manifest: '{entry.id}'")
            seen.add(entry.id)
        return self


class SpeakerMatchSignal(BaseModel):
    """Triple-signal scores for matching a diarized speaker to a voice bank entry."""

    voice_score: float = 0.0
    face_score: float = 0.0
    face_match_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    face_frames_checked: int = Field(default=0, ge=0)
    context_score: float = 0.0
    combined_score: float = 0.0
    anchor_top1_score: float | None = None
    anchor_top2_score: float | None = None


class SpeakerVoiceAssignment(BaseModel):
    """Final 1-to-1 voice assignment for a single diarized speaker."""

    speaker_id: str
    voice_entry_id: str | None = None
    is_fallback_archetype: bool = False
    is_rumor: bool = False
    match_method: str = "unmatched"
    effective_gender: str | None = None
    pitch_semitones: float = Field(default=0.0, ge=-6.0, le=6.0)
    signals: SpeakerMatchSignal = Field(default_factory=SpeakerMatchSignal)


class VoiceMatchResult(BaseModel):
    """Output contract and numeric telemetry for S04c triple-signal voice matching."""

    speaker_voice_map_path: str = "speaker_voice_map.json"
    assignments: list[SpeakerVoiceAssignment] = Field(default_factory=list)
    line_voice_overrides: dict[str, str] = Field(default_factory=dict)
    total_speakers: int = Field(default=0, ge=0)
    matched_cast_count: int = Field(default=0, ge=0)
    matched_by_voice_count: int = Field(default=0, ge=0)
    matched_by_face_count: int = Field(default=0, ge=0)
    matched_rumor_count: int = Field(default=0, ge=0)
    fallback_archetype_count: int = Field(default=0, ge=0)
    mean_match_score: float = Field(default=0.0, ge=0.0)
    deep_cast_anchoring_enabled: bool = False
    anchored_cast_count: int = Field(default=0, ge=0)
    reassignments_count: int = Field(default=0, ge=0)
    early_exit_minute: float | None = Field(default=None, ge=0.0)
    frames_scanned_total: int = Field(default=0, ge=0)

    @field_validator("line_voice_overrides", mode="before")
    @classmethod
    def _validate_line_voice_overrides(cls, value: Any) -> dict[str, str]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("line_voice_overrides must be a mapping")
        cleaned: dict[str, str] = {}
        for raw_key, raw_val in value.items():
            key = str(raw_key).strip()
            if not key or not key.isdigit():
                raise ValueError("line_voice_overrides keys must be non-negative integer strings")
            if not isinstance(raw_val, str) or not raw_val.strip():
                raise ValueError("line_voice_overrides values must be non-empty strings")
            val = raw_val.strip()
            if "/" in val or "\\" in val or ".." in val or "\x00" in val:
                raise ValueError(
                    "line_voice_overrides values must not contain path separators, '..', or null"
                )
            cleaned[key] = val
        return cleaned

    @field_validator("speaker_voice_map_path")
    @classmethod
    def _validate_map_path(cls, value: str) -> str:
        return validate_relative_posix_path(value)


JOB_QUALITY_PRESETS: dict[QualityPreset, dict[str, Any]] = {
    QualityPreset.FAST: {
        "enable_audio_cleanup": True,
        "audio_cleanup_mode": "fast",
        "deep_cast_anchoring": False,
        "enable_video_cleanup": False,
        "enable_video_stabilize": False,
        "enable_auto_crop_screen": False,
        "mix_orig_vocals": False,
        "max_llm_length_retries": 0,
    },
    QualityPreset.BALANCED: {
        "enable_audio_cleanup": True,
        "audio_cleanup_mode": "full",
        "dub_voice_mode": DubVoiceMode.VOICE_BANK,
        "deep_cast_anchoring": False,
        "enable_video_cleanup": False,
        "enable_video_stabilize": False,
        "enable_auto_crop_screen": False,
        "mix_orig_vocals": False,
        "max_llm_length_retries": 1,
    },
    QualityPreset.CINEMA: {
        "enable_audio_cleanup": True,
        "audio_cleanup_mode": "full",
        "dub_voice_mode": DubVoiceMode.VOICE_BANK,
        "deep_cast_anchoring": True,
        "enable_video_cleanup": True,
        "enable_video_stabilize": True,
        "enable_auto_crop_screen": False,
        "mix_orig_vocals": False,
        "max_llm_length_retries": 1,
    },
}


class PipelineJobConfig(BaseModel):
    """Top-level configuration for a single media processing job."""

    job_id: str
    input_video: str
    work_dir: str = "work"
    output_dir: str | None = None

    quality_preset: QualityPreset | None = None
    enable_audio_cleanup: bool = True
    audio_cleanup_mode: AudioCleanupMode = "full"
    enable_subtitles_extract: bool = True
    enable_asr_diarize: bool = True
    enable_sub_sync: bool = True
    fallback_to_asr_on_bad_sync: bool = True
    enable_translation: bool = True
    enable_tts_dub: bool = True
    mix_orig_vocals: bool = False
    enable_video_cleanup: bool = True
    enable_video_stabilize: bool = False
    enable_auto_crop_screen: bool = False
    enable_mux_mkv: bool = True

    subtitle_source: SubtitleSource = SubtitleSource.AUTO
    external_subtitle_path: str | None = None
    export_ass: bool = True
    export_srt: bool = True

    dub_voice_mode: DubVoiceMode = DubVoiceMode.SOURCE_CLONE
    voice_bank_dir: str = "assets/voice_bank"
    allow_rumor_voices: bool = True
    source_language: str = "en"
    target_language: str = "ru"
    selected_voice_bank_ids: list[str] = Field(default_factory=list)
    deep_cast_anchoring: bool = False
    local_anchor_voice_threshold: float = Field(default=0.55, ge=0.40, le=0.95)
    multi_cluster_voice_threshold: float = Field(default=0.62, ge=0.45, le=0.99)
    diarization_min_speakers: int | None = Field(default=None, ge=1)
    diarization_max_speakers: int | None = Field(default=None, ge=1)
    atempo_min: float = Field(default=0.9, ge=0.9, le=1.25)
    atempo_max: float = Field(default=1.25, ge=0.9, le=1.25)
    max_llm_length_retries: int = Field(default=1, ge=0, le=1)

    blind_mode: bool = True
    models: ModelsProfileConfig = Field(default_factory=ModelsProfileConfig)

    @model_validator(mode="before")
    @classmethod
    def _apply_quality_preset_defaults(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        raw_preset = value.get("quality_preset")
        if raw_preset is None:
            return value
        try:
            preset = (
                raw_preset
                if isinstance(raw_preset, QualityPreset)
                else QualityPreset(str(raw_preset).strip().lower())
            )
        except ValueError:
            return value
        preset_defaults = JOB_QUALITY_PRESETS.get(preset)
        if not preset_defaults:
            return value
        data = dict(value)
        for field_name, preset_val in preset_defaults.items():
            if field_name not in data or data[field_name] is None:
                data[field_name] = preset_val
        return data

    @field_validator("source_language", mode="before")
    @classmethod
    def _validate_source_language(cls, value: Any) -> str:
        return _normalize_language_code(
            value, allowed=SUPPORTED_SOURCE_LANGUAGES, default="en"
        )

    @field_validator("target_language", mode="before")
    @classmethod
    def _validate_target_language(cls, value: Any) -> str:
        return _normalize_language_code(
            value, allowed=SUPPORTED_TARGET_LANGUAGES, default="ru"
        )

    @field_validator("selected_voice_bank_ids", mode="before")
    @classmethod
    def _validate_selected_voice_bank_ids(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, (list, tuple, set)):
            raise ValueError("selected_voice_bank_ids must be a list of strings")
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw_item in value:
            if not isinstance(raw_item, str):
                raise ValueError("Each selected_voice_bank_ids item must be a string")
            item = raw_item.strip()
            if not item:
                continue
            if "/" in item or "\\" in item or ".." in item or "\x00" in item:
                raise ValueError(
                    "selected_voice_bank_ids items must not contain path separators, '..', or null"
                )
            if item not in seen:
                seen.add(item)
                cleaned.append(item)
        return cleaned

    @model_validator(mode="after")
    def _validate_atempo_bounds(self) -> PipelineJobConfig:
        if self.atempo_min > self.atempo_max:
            raise ValueError("atempo_min must be <= atempo_max")
        if (
            self.diarization_min_speakers is not None
            and self.diarization_max_speakers is not None
            and self.diarization_min_speakers > self.diarization_max_speakers
        ):
            raise ValueError("diarization_min_speakers must be <= diarization_max_speakers")
        return self


class AudioStreamInfo(BaseModel):
    """Metadata for a single audio stream probed via ffprobe."""

    index: int = Field(ge=0)
    codec_name: str
    sample_rate: int | None = None
    channels: int | None = None
    language: str | None = None
    title: str | None = None
    is_default: bool = False


class SubtitleStreamInfo(BaseModel):
    """Metadata for a single subtitle stream probed via ffprobe."""

    index: int = Field(ge=0)
    codec_name: str
    language: str | None = None
    title: str | None = None
    is_default: bool = False
    is_text_based: bool = True


class VideoStreamInfo(BaseModel):
    """Metadata for the primary video stream probed via ffprobe."""

    index: int = Field(ge=0)
    codec_name: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0.0)
    pix_fmt: str | None = None


class MediaProbeResult(BaseModel):
    """Result of S01 media probing and audio/subtitle extraction."""

    duration_sec: float = Field(ge=0.0)
    format_name: str = ""
    video: VideoStreamInfo | None = None
    audio_streams: list[AudioStreamInfo] = Field(default_factory=list)
    subtitle_streams: list[SubtitleStreamInfo] = Field(default_factory=list)
    selected_audio_stream_index: int | None = None
    selected_subtitle_stream_index: int | None = None
    extracted_audio_wav: str
    extracted_subtitle_path: str | None = None

    @field_validator("extracted_audio_wav")
    @classmethod
    def _validate_audio_path(cls, value: str) -> str:
        return validate_relative_posix_path(value)

    @field_validator("extracted_subtitle_path")
    @classmethod
    def _validate_sub_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_relative_posix_path(value)


class AudioStemsResult(BaseModel):
    """Result of S02 3-pass RoFormer stem separation and 16 kHz ASR prep."""

    source_audio: str
    crowd_removed_wav: str
    crowd_wav: str | None = None
    vocals_raw_wav: str
    me_stem_wav: str
    vocals_clean_wav: str
    reverb_wav: str | None = None
    asr_16k_mono_wav: str
    audio_cleanup_mode: AudioStemsCleanupMode = "full"

    @field_validator(
        "source_audio",
        "crowd_removed_wav",
        "vocals_raw_wav",
        "me_stem_wav",
        "vocals_clean_wav",
        "asr_16k_mono_wav",
    )
    @classmethod
    def _validate_required_paths(cls, value: str) -> str:
        return validate_relative_posix_path(value)

    @field_validator("crowd_wav", "reverb_wav")
    @classmethod
    def _validate_optional_paths(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_relative_posix_path(value)


class SpeakerTurn(BaseModel):
    """Single speaker diarization turn interval in seconds."""

    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    speaker: str

    @model_validator(mode="after")
    def _validate_time_range(self) -> SpeakerTurn:
        if self.end < self.start:
            raise ValueError("SpeakerTurn end must be >= start")
        return self


class TranscriptRawResult(BaseModel):
    """Output contract for S03/S03b raw diarized transcript (`transcript_raw.json`)."""

    source: str = "asr"
    language: str = "en"
    segments: list[TranscriptSegment] = Field(default_factory=list)
    speaker_turns: list[SpeakerTurn] = Field(default_factory=list)
    total_segments_raw: int = Field(default=0, ge=0)
    suspect_count: int = Field(default=0, ge=0)
    dropped_hallucinations: int = Field(default=0, ge=0)
    mean_avg_logprob: float | None = None
    unique_speakers: int = Field(default=0, ge=0)
    speaker_genders: dict[str, str] = Field(default_factory=dict)
    sync_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    offset_sec: float | None = None
    fallback_to_asr: bool = False


class SubSyncResult(BaseModel):
    """Output contract for S03b subtitle alignment and 5-point verification."""

    source_subtitle_path: str
    aligned_subtitle_path: str | None = None
    sync_confidence: float = Field(ge=0.0, le=1.0)
    offset_sec: float = 0.0
    points_checked: int = Field(default=0, ge=0)
    used_ffsubsync: bool = False
    fallback_to_asr: bool = False
    transcript_raw_path: str

    @field_validator("transcript_raw_path")
    @classmethod
    def _validate_transcript_raw_path(cls, value: str) -> str:
        return validate_relative_posix_path(value)


class RepairedSegmentPatch(BaseModel):
    """Single repaired or dropped ASR segment returned by Pass 1."""

    segment_id: int = Field(ge=0)
    repaired_text_en: str = ""
    drop_as_hallucination: bool = False


class ASRRepairBlockResponse(BaseModel):
    """Structured LLM output for Pass 1 ASR repair on a ~10-minute block."""

    block_index: int = Field(default=0, ge=0)
    repairs: list[RepairedSegmentPatch] = Field(default_factory=list)


class GlossaryBlockUpdateResponse(BaseModel):
    """Structured LLM output for Pass 2 incremental glossary extraction."""

    film_title: str | None = None
    entries: list[GlossaryEntry] = Field(default_factory=list)
    speakers: list[SpeakerProfile] = Field(default_factory=list)
    style_notes: str = ""

    @model_validator(mode="before")
    @classmethod
    def _normalize_glossary_payload(cls, value: Any) -> Any:
        if isinstance(value, list):
            value = {"entries": value}
        if not isinstance(value, dict):
            return value
        data = dict(value)
        raw_entries = data.get("entries")
        if raw_entries is None or (isinstance(raw_entries, list) and not raw_entries):
            for alt_key in ("terms", "glossary"):
                alt_val = data.get(alt_key)
                if isinstance(alt_val, list) and alt_val:
                    raw_entries = alt_val
                    break
        if raw_entries is None:
            data["entries"] = []
        elif isinstance(raw_entries, list):
            clean_entries: list[Any] = []
            for item in raw_entries:
                if isinstance(item, GlossaryEntry):
                    clean_entries.append(item)
                elif isinstance(item, dict):
                    entry = dict(item)
                    if entry.get("source_term") is None and isinstance(entry.get("source"), str):
                        entry["source_term"] = entry["source"]
                    if entry.get("target_term") is None and isinstance(entry.get("target"), str):
                        entry["target_term"] = entry["target"]
                    src = entry.get("source_term")
                    tgt = entry.get("target_term")
                    if (
                        isinstance(src, str)
                        and src.strip()
                        and isinstance(tgt, str)
                        and tgt.strip()
                    ):
                        clean_entries.append(entry)
            data["entries"] = clean_entries

        raw_speakers = data.get("speakers")
        if raw_speakers is None:
            data["speakers"] = []
        elif isinstance(raw_speakers, list):
            clean_speakers: list[Any] = []
            for item in raw_speakers:
                if isinstance(item, SpeakerProfile):
                    clean_speakers.append(item)
                elif isinstance(item, dict):
                    spk_id = item.get("speaker_id")
                    if isinstance(spk_id, str) and spk_id.strip():
                        clean_speakers.append(item)
            data["speakers"] = clean_speakers
        return data

    @field_validator("entries", "speakers", mode="before")
    @classmethod
    def _coerce_null_lists(cls, value: Any) -> Any:
        return [] if value is None else value

    @field_validator("style_notes", mode="before")
    @classmethod
    def _coerce_null_style_notes(cls, value: Any) -> Any:
        return "" if value is None else value


class TranslatedLinePatch(BaseModel):
    """Compact segment translation update used for backfill and length compression."""

    segment_id: int = Field(ge=0)
    text_ru: str


class MissingLinesBackfillResponse(BaseModel):
    """Structured LLM output when backfilling missing segment translations."""

    lines: list[TranslatedLinePatch] = Field(default_factory=list)

    @field_validator("lines", mode="before")
    @classmethod
    def _coerce_null_lines(cls, value: Any) -> Any:
        return [] if value is None else value


class LengthCompressionResponse(BaseModel):
    """Structured LLM output for targeted compression of over-length lines."""

    lines: list[TranslatedLinePatch] = Field(default_factory=list)

    @field_validator("lines", mode="before")
    @classmethod
    def _coerce_null_lines(cls, value: Any) -> Any:
        return [] if value is None else value


class TranslationStageResult(BaseModel):
    """Output contract and numeric telemetry for S04 3-pass translation."""

    glossary_path: str
    translated_lines_path: str
    repaired_transcript_path: str
    repaired_count: int = Field(default=0, ge=0)
    glossary_terms_count: int = Field(default=0, ge=0)
    speakers_count: int = Field(default=0, ge=0)
    chunks_translated: int = Field(default=0, ge=0)
    translated_lines_count: int = Field(default=0, ge=0)
    length_retries: int = Field(default=0, ge=0)
    overflow_after_retry: int = Field(default=0, ge=0)
    missing_fallbacks_count: int = Field(default=0, ge=0)

    @field_validator("glossary_path", "translated_lines_path", "repaired_transcript_path")
    @classmethod
    def _validate_s04_paths(cls, value: str) -> str:
        return validate_relative_posix_path(value)


class SubtitlesExportResult(BaseModel):
    """Output contract for S04b Russian subtitle export."""

    srt_path: str | None = None
    ass_path: str | None = None
    lines_exported: int = Field(default=0, ge=0)
    used_pysubs2: bool = False

    @field_validator("srt_path", "ass_path")
    @classmethod
    def _validate_optional_sub_paths(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_relative_posix_path(value)


class TTSDubResult(BaseModel):
    """Output contract and numeric telemetry for S05 Russian TTS dub & timeline."""

    ru_dub_track_wav: str = "ru_dub_track.wav"
    synthesized_lines: int = Field(default=0, ge=0)
    atempo_adjusted_count: int = Field(default=0, ge=0)
    clamped_atempo_count: int = Field(default=0, ge=0)
    fallback_source_clone_speakers: int = Field(default=0, ge=0)
    dub_duration_sec: float = Field(default=0.0, ge=0.0)
    voice_mode: DubVoiceMode = DubVoiceMode.SOURCE_CLONE

    @field_validator("ru_dub_track_wav")
    @classmethod
    def _validate_dub_track_path(cls, value: str) -> str:
        return validate_relative_posix_path(value)


class MixVideoResult(BaseModel):
    """Output contract and track flags for S06 M&E ducking, video cleanup, and MKV mux."""

    ru_dub_mixed_wav: str | None = None
    original_cleaned_wav: str | None = None
    video_cleaned_mkv: str | None = None
    output_final_mkv: str = "output_final.mkv"
    has_ru_dub: bool = False
    has_cleaned_original_audio: bool = False
    has_original_audio: bool = True
    has_ass_subtitles: bool = False
    has_srt_subtitles: bool = False
    video_cleaned: bool = False
    used_nvenc: bool = False
    auto_crop_applied: bool = False
    auto_crop_box: dict[str, int] | None = None

    @field_validator("ru_dub_mixed_wav", "original_cleaned_wav", "video_cleaned_mkv")
    @classmethod
    def _validate_optional_mix_paths(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_relative_posix_path(value)

    @field_validator("output_final_mkv")
    @classmethod
    def _validate_output_mkv_path(cls, value: str) -> str:
        return validate_relative_posix_path(value)
