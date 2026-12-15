"""Stage 04c: Triple-signal speaker-to-voice-bank matching (`speaker_voice_map.json`)."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import NoReturn

from pydantic import TypeAdapter

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.providers.asd import BaseActiveSpeakerProvider
from cine_pipeline.providers.base import ProviderError
from cine_pipeline.providers.embeddings import BaseFaceProvider, BaseVoiceprintProvider
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.schemas import (
    FilmGlossary,
    PipelineJobConfig,
    PipelineStage,
    SegmentStatus,
    TranscriptRawResult,
    TranscriptSegment,
    VoiceEntryType,
    VoiceMatchResult,
)
from cine_pipeline.stages.dynamic_cast import load_dynamic_cast_embeddings
from cine_pipeline.state import StateStore
from cine_pipeline.voice_bank.matcher import match_speakers_to_voice_bank
from cine_pipeline.voice_bank.store import VoiceBankStore

_SEGMENT_LIST_ADAPTER = TypeAdapter(list[TranscriptSegment])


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
) -> NoReturn:
    state.mark_failed(stage, error_code=type(exc).__name__)
    logger.log_error(exc, stage=stage, error_code=error_code)
    if blind_mode:
        raise ProviderError(f"S04c failure ({error_code}): {type(exc).__name__}") from None
    raise exc


def _resolve_speaker_audio_path(job_dir: Path, state: StateStore | None = None) -> Path | None:
    candidates: list[Path] = []
    if state is not None:
        for art_name in ("asr_16k_mono", "vocals_clean"):
            art_rel = state.get_artifact(PipelineStage.AUDIO_STEMS.value, art_name)
            if art_rel is not None:
                candidates.append(job_dir / art_rel)
    candidates.extend(
        (
            job_dir / "s02_audio_stems" / "04_asr_16k_mono.wav",
            job_dir / "s02_audio_stems" / "03_vocals_clean.wav",
            job_dir / "s02_audio_stems" / "asr_16k_mono.wav",
            job_dir / "s02_audio_stems" / "vocals_clean.wav",
            job_dir / "s01_extract" / "source_audio.wav",
        )
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _load_segments_for_matching(
    job_dir: Path,
    transcript: TranscriptRawResult | None,
) -> list[TranscriptSegment]:
    repaired_path = job_dir / PipelineStage.LLM_TRANSLATE.value / "transcript_repaired.json"
    if transcript is not None:
        return list(transcript.segments)
    if repaired_path.exists():
        return _SEGMENT_LIST_ADAPTER.validate_json(repaired_path.read_text(encoding="utf-8"))
    raw_path = job_dir / "transcript_raw.json"
    if raw_path.exists():
        raw_res = TranscriptRawResult.model_validate_json(raw_path.read_text(encoding="utf-8"))
        return list(raw_res.segments)
    raise FileNotFoundError("No transcript segments available for S04c voice matching")


def run_s04c_voice_match(
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    transcript: TranscriptRawResult | None,
    registry: ProviderRegistry,
    state: StateStore,
    logger: BlindLogger,
) -> VoiceMatchResult:
    """Run S04c triple-signal matching (voice + face + glossary context) for VOICE_BANK."""
    stage = PipelineStage.VOICE_MATCH.value
    map_rel = "speaker_voice_map.json"
    map_path = job_dir / map_rel
    summary_path = job_dir / stage / "summary.json"

    if state.is_done(stage) and map_path.exists() and summary_path.exists():
        logger.log_event("stage_skipped", stage=stage)
        return VoiceMatchResult.model_validate_json(summary_path.read_text(encoding="utf-8"))

    logger.log_stage_start(stage)
    t0 = time.monotonic()

    try:
        segments = _load_segments_for_matching(job_dir, transcript)
    except Exception as exc:
        _raise_stage_error(
            exc,
            blind_mode=job_cfg.blind_mode,
            stage=stage,
            error_code="transcript_missing",
            state=state,
            logger=logger,
        )

    glossary_path = job_dir / "glossary.json"
    glossary: FilmGlossary | None = None
    if glossary_path.exists():
        try:
            glossary = FilmGlossary.model_validate_json(glossary_path.read_text(encoding="utf-8"))
        except Exception as exc:
            _raise_stage_error(
                exc,
                blind_mode=job_cfg.blind_mode,
                stage=stage,
                error_code="glossary_invalid",
                state=state,
                logger=logger,
            )

    audio_path = _resolve_speaker_audio_path(job_dir, state)
    input_video = Path(job_cfg.input_video) if job_cfg.input_video.strip() else None

    voiceprint_provider: BaseVoiceprintProvider | None = None
    face_provider: BaseFaceProvider | None = None
    active_speaker_provider: BaseActiveSpeakerProvider | None = None

    try:
        store = VoiceBankStore(Path(job_cfg.voice_bank_dir))
        manifest = store.load_manifest()
        cast_candidates = [
            entry
            for entry in manifest.entries
            if entry.entry_type == VoiceEntryType.CAST
            and (job_cfg.allow_rumor_voices or not entry.is_rumor)
        ]

        pre_faces, pre_voices = load_dynamic_cast_embeddings(job_dir)
        active_speakers = {
            s.speaker
            for s in segments
            if s.status != SegmentStatus.DROPPED_HALLUCINATION and s.text.strip()
        }
        needs_live_voiceprint = any(spk not in pre_voices for spk in active_speakers)

        has_voice_cast = any(e.en_voiceprint_npy is not None for e in cast_candidates)
        has_face_cast = any(e.face_embedding_npy is not None for e in cast_candidates)
        if (
            needs_live_voiceprint
            and audio_path is not None
            and audio_path.exists()
            and (has_voice_cast or has_face_cast)
        ):
            if has_voice_cast:
                voiceprint_provider = registry.get_voiceprint()
            else:
                try:
                    voiceprint_provider = registry.get_voiceprint()
                except Exception:
                    voiceprint_provider = None

        if (
            input_video is not None
            and input_video.exists()
            and any(e.face_embedding_npy is not None for e in cast_candidates)
        ):
            face_provider = registry.get_face_recognition()
            try:
                active_speaker_provider = registry.get_active_speaker()
            except Exception:
                active_speaker_provider = None

        result = match_speakers_to_voice_bank(
            segments=segments,
            store=store,
            glossary=glossary,
            audio_path=audio_path,
            input_video=input_video,
            voiceprint_provider=voiceprint_provider,
            face_provider=face_provider,
            active_speaker_provider=active_speaker_provider,
            allow_rumor_voices=job_cfg.allow_rumor_voices,
            num_keyframes=16,
            precomputed_voiceprints=pre_voices or None,
            precomputed_face_embeddings=pre_faces or None,
        )
    except Exception as exc:
        if registry.is_cuda_oom(exc):
            registry.handle_cuda_oom()
        _raise_stage_error(
            exc,
            blind_mode=job_cfg.blind_mode,
            stage=stage,
            error_code="voice_match_failed",
            state=state,
            logger=logger,
        )
    finally:
        if active_speaker_provider is not None:
            registry.maybe_unload("active_speaker", active_speaker_provider)
        if voiceprint_provider is not None:
            registry.maybe_unload("voiceprint", voiceprint_provider)
        if face_provider is not None:
            registry.maybe_unload("face_recognition", face_provider)

    serialized = result.model_dump_json(indent=2) + "\n"
    _atomic_write_text(map_path, serialized)
    _atomic_write_text(summary_path, serialized)
    state.save_artifact(stage, "speaker_voice_map_json", map_rel)

    logger.update_health(
        voice_bank_matched=result.matched_cast_count,
        voice_bank_archetypes_assigned=result.fallback_archetype_count,
    )

    elapsed = time.monotonic() - t0
    pitch_shifted_speakers = sum(
        1 for a in result.assignments if abs(a.pitch_semitones) > 1e-4
    )
    state.mark_done(
        stage,
        duration_sec=elapsed,
        metrics={
            "voice_bank_matched": result.matched_cast_count,
            "voice_bank_archetypes_assigned": result.fallback_archetype_count,
            "pitch_shifted_speakers": pitch_shifted_speakers,
        },
    )
    logger.log_stage_end(
        stage,
        duration_sec=elapsed,
        status="done",
        metrics={
            "total_speakers": result.total_speakers,
            "matched_cast_count": result.matched_cast_count,
            "matched_by_voice_count": result.matched_by_voice_count,
            "matched_by_face_count": result.matched_by_face_count,
            "matched_rumor_count": result.matched_rumor_count,
            "fallback_archetype_count": result.fallback_archetype_count,
            "pitch_shifted_speakers": pitch_shifted_speakers,
            "mean_match_score": result.mean_match_score,
        },
    )
    return result
