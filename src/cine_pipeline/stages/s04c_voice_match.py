"""Stage 04c: Triple-signal speaker-to-voice-bank matching (`speaker_voice_map.json`)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, NoReturn

from pydantic import TypeAdapter

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.io_utils import atomic_write_text as _atomic_write_text
from cine_pipeline.providers.asd import BaseActiveSpeakerProvider
from cine_pipeline.providers.base import ProviderError
from cine_pipeline.providers.embeddings import BaseFaceProvider, BaseVoiceprintProvider
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.schemas import (
    FilmGlossary,
    PipelineJobConfig,
    PipelineStage,
    SegmentStatus,
    SpeakerTurn,
    TranscriptRawResult,
    TranscriptSegment,
    TranslatedLine,
    VoiceEntryType,
    VoiceMatchResult,
)
from cine_pipeline.stages.dynamic_cast import load_dynamic_cast_embeddings
from cine_pipeline.state import StateStore
from cine_pipeline.voice_bank.matcher import match_speakers_to_voice_bank
from cine_pipeline.voice_bank.store import VoiceBankStore

_SEGMENT_LIST_ADAPTER = TypeAdapter(list[TranscriptSegment])
_TRANSLATED_LINES_ADAPTER = TypeAdapter(list[TranslatedLine])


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
        for art_name in ("vocals_clean", "asr_16k_mono", "vocals_raw"):
            art_rel = state.get_artifact(PipelineStage.AUDIO_STEMS.value, art_name)
            if art_rel is not None:
                candidates.append(job_dir / art_rel)
    candidates.extend(
        (
            job_dir / "s02_audio_stems" / "03_vocals_clean.wav",
            job_dir / "s02_audio_stems" / "04_asr_16k_mono.wav",
            job_dir / "s02_audio_stems" / "vocals_clean.wav",
            job_dir / "s02_audio_stems" / "asr_16k_mono.wav",
            job_dir / "s02_audio_stems" / "02_vocals_raw.wav",
            job_dir / "s01_extract" / "source_audio.wav",
        )
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _load_speaker_turns(
    job_dir: Path,
    transcript: TranscriptRawResult | None,
) -> list[SpeakerTurn]:
    if transcript is not None and transcript.speaker_turns:
        return list(transcript.speaker_turns)
    raw_path = job_dir / "transcript_raw.json"
    if raw_path.exists():
        try:
            raw_res = TranscriptRawResult.model_validate_json(raw_path.read_text(encoding="utf-8"))
            return list(raw_res.speaker_turns)
        except Exception:
            return []
    return []


def _load_media_duration_sec(job_dir: Path) -> float | None:
    probe_path = job_dir / PipelineStage.EXTRACT.value / "probe.json"
    if not probe_path.exists():
        return None
    try:
        data = json.loads(probe_path.read_text(encoding="utf-8"))
        dur = float(data.get("duration_sec") or 0.0)
        return dur if dur > 0.0 else None
    except Exception:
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
    speaker_turns = _load_speaker_turns(job_dir, transcript)
    media_duration_sec = _load_media_duration_sec(job_dir)

    prev_map: VoiceMatchResult | None = None
    if map_path.exists():
        try:
            prev_map = VoiceMatchResult.model_validate_json(map_path.read_text(encoding="utf-8"))
        except Exception:
            prev_map = None

    voiceprint_provider: BaseVoiceprintProvider | None = None
    face_provider: BaseFaceProvider | None = None
    active_speaker_provider: BaseActiveSpeakerProvider | None = None

    try:
        store = VoiceBankStore(Path(job_cfg.voice_bank_dir))
        manifest = store.load_manifest()
        selected_ids = list(job_cfg.selected_voice_bank_ids)
        selected_set = (
            {item.strip() for item in selected_ids if item.strip()} if selected_ids else None
        )
        cast_candidates = [
            entry
            for entry in manifest.entries
            if entry.entry_type == VoiceEntryType.CAST
            and (job_cfg.allow_rumor_voices or not entry.is_rumor)
            and (selected_set is None or entry.id in selected_set)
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
        has_archetypes = any(e.entry_type == VoiceEntryType.ARCHETYPE for e in manifest.entries)
        should_enable_voiceprint = (
            audio_path is not None
            and audio_path.exists()
            and (
                (needs_live_voiceprint and (has_voice_cast or has_face_cast))
                or (job_cfg.deep_cast_anchoring and has_face_cast)
            )
        )

        if input_video is not None and input_video.exists() and has_face_cast:
            face_provider = registry.get_face_recognition()
            try:
                active_speaker_provider = registry.get_active_speaker()
            except Exception:
                active_speaker_provider = None
        elif input_video is not None and input_video.exists() and has_archetypes:
            try:
                face_provider = registry.get_face_recognition()
            except Exception:
                face_provider = None
            if face_provider is not None:
                try:
                    active_speaker_provider = registry.get_active_speaker()
                except Exception:
                    active_speaker_provider = None

        def _unload_visual_models() -> None:
            nonlocal active_speaker_provider, face_provider
            if active_speaker_provider is not None:
                registry.maybe_unload("active_speaker", active_speaker_provider)
                active_speaker_provider = None
            if face_provider is not None:
                registry.maybe_unload("face_recognition", face_provider)
                face_provider = None

        def _lazy_get_voiceprint() -> BaseVoiceprintProvider | None:
            nonlocal voiceprint_provider
            if not should_enable_voiceprint:
                return None
            if voiceprint_provider is not None:
                return voiceprint_provider
            if has_voice_cast or has_face_cast or job_cfg.deep_cast_anchoring:
                try:
                    voiceprint_provider = registry.get_voiceprint()
                except Exception:
                    voiceprint_provider = None
            return voiceprint_provider

        result = match_speakers_to_voice_bank(
            segments=segments,
            store=store,
            glossary=glossary,
            audio_path=audio_path,
            input_video=input_video,
            voiceprint_provider=None,
            face_provider=face_provider,
            active_speaker_provider=active_speaker_provider,
            allow_rumor_voices=job_cfg.allow_rumor_voices,
            selected_voice_bank_ids=selected_ids or None,
            deep_cast_anchoring=job_cfg.deep_cast_anchoring,
            local_anchor_voice_threshold=job_cfg.local_anchor_voice_threshold,
            multi_cluster_voice_threshold=job_cfg.multi_cluster_voice_threshold,
            speaker_turns=speaker_turns or None,
            media_duration_sec=media_duration_sec,
            on_visual_phase_complete=_unload_visual_models,
            voiceprint_provider_factory=_lazy_get_voiceprint,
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
        if face_provider is not None:
            registry.maybe_unload("face_recognition", face_provider)
        if voiceprint_provider is not None:
            registry.maybe_unload("voiceprint", voiceprint_provider)

    # Ensure line-level metadata & S05 segment cache stay strictly consistent with final assignments
    new_voice_by_spk = {a.speaker_id: a.voice_entry_id for a in result.assignments}
    new_gender_by_spk = {
        a.speaker_id: a.effective_gender
        for a in result.assignments
        if a.effective_gender in ("male", "female")
    }
    old_voice_by_spk = (
        {a.speaker_id: a.voice_entry_id for a in prev_map.assignments}
        if prev_map is not None
        else {}
    )
    old_gender_by_spk = (
        {
            a.speaker_id: a.effective_gender
            for a in prev_map.assignments
            if a.effective_gender in ("male", "female")
        }
        if prev_map is not None
        else {}
    )
    changed_speakers = {
        spk
        for spk, new_vid in new_voice_by_spk.items()
        if spk in old_voice_by_spk and old_voice_by_spk[spk] != new_vid
    }
    gender_changed_speakers = {
        spk
        for spk, new_g in new_gender_by_spk.items()
        if spk in old_gender_by_spk and old_gender_by_spk[spk] != new_g
    }

    if glossary is not None and glossary_path.exists() and new_gender_by_spk:
        glossary_updated = False
        updated_speakers = []
        seen_spk_ids: set[str] = set()
        for spk_prof in glossary.speakers:
            seen_spk_ids.add(spk_prof.speaker_id)
            eff_g = new_gender_by_spk.get(spk_prof.speaker_id)
            if eff_g in ("male", "female") and (
                spk_prof.gender != eff_g or spk_prof.detected_gender != eff_g
            ):
                if spk_prof.gender in ("male", "female") and spk_prof.gender != eff_g:
                    gender_changed_speakers.add(spk_prof.speaker_id)
                updated_speakers.append(
                    spk_prof.model_copy(update={"gender": eff_g, "detected_gender": eff_g})
                )
                glossary_updated = True
            else:
                updated_speakers.append(spk_prof)
        if glossary_updated:
            glossary = glossary.model_copy(update={"speakers": updated_speakers})
            _atomic_write_text(glossary_path, glossary.model_dump_json(indent=2) + "\n")

    old_overrides = dict(prev_map.line_voice_overrides) if prev_map is not None else {}
    preserved_overrides: dict[str, str] = {}
    if old_overrides:
        preserved_overrides = dict(old_overrides)
        for seg in segments:
            if seg.speaker in changed_speakers:
                preserved_overrides.pop(str(seg.id), None)

    final_overrides: dict[str, str] = {**preserved_overrides, **result.line_voice_overrides}
    seg_speaker_by_id = {str(seg.id): seg.speaker for seg in segments}
    for sid_str in list(final_overrides.keys()):
        spk_id = seg_speaker_by_id.get(sid_str)
        if spk_id is not None and final_overrides[sid_str] == new_voice_by_spk.get(spk_id):
            final_overrides.pop(sid_str, None)

    if final_overrides != result.line_voice_overrides:
        result = result.model_copy(update={"line_voice_overrides": final_overrides})

    changed_override_seg_ids = {
        int(k)
        for k in (old_overrides.keys() | final_overrides.keys())
        if old_overrides.get(k) != final_overrides.get(k)
    }

    lines_path = job_dir / "translated_lines.json"
    if (changed_speakers or final_overrides or changed_override_seg_ids) and lines_path.is_file():
        try:
            t_lines = _TRANSLATED_LINES_ADAPTER.validate_json(
                lines_path.read_text(encoding="utf-8")
            )
            lines_changed = False
            updated_lines: list[TranslatedLine] = []
            for ln in t_lines:
                sid_str = str(ln.segment_id)
                if sid_str in final_overrides:
                    new_ov: str | None = final_overrides[sid_str]
                    if new_ov == new_voice_by_spk.get(ln.speaker):
                        new_ov = None
                elif ln.speaker in changed_speakers or ln.segment_id in changed_override_seg_ids:
                    new_ov = None
                else:
                    new_ov = ln.voice_override

                if ln.voice_override != new_ov:
                    updated_lines.append(ln.model_copy(update={"voice_override": new_ov}))
                    lines_changed = True
                else:
                    updated_lines.append(ln)
            if lines_changed:
                _atomic_write_text(
                    lines_path,
                    json.dumps(
                        [ln.model_dump(mode="json") for ln in updated_lines],
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                )
        except Exception:
            pass

    invalidated_speakers = changed_speakers | gender_changed_speakers
    if invalidated_speakers or result.reassignments_count > 0 or changed_override_seg_ids:
        s05_stage = PipelineStage.TTS_DUB.value
        s05_seg_dir = job_dir / s05_stage / "segments"
        affected_seg_ids = {
            seg.id
            for seg in segments
            if seg.speaker in invalidated_speakers or result.reassignments_count > 0
        }
        affected_seg_ids.update(changed_override_seg_ids)
        if s05_seg_dir.is_dir() and affected_seg_ids:
            for seg_id in affected_seg_ids:
                chunk_id = f"seg_{seg_id:06d}"
                for suffix in (".wav", "_raw.wav", ".meta.json"):
                    (s05_seg_dir / f"{chunk_id}{suffix}").unlink(missing_ok=True)
            state.reset_stage(s05_stage, cascade=True)

    serialized = result.model_dump_json(indent=2) + "\n"
    _atomic_write_text(map_path, serialized)
    _atomic_write_text(summary_path, serialized)
    state.save_artifact(stage, "speaker_voice_map_json", map_rel)

    if result.anchored_cast_count > 0:
        for spk_idx, assignment in enumerate(result.assignments):
            if (
                (assignment.is_fallback_archetype or assignment.voice_entry_id is None)
                and assignment.signals.anchor_top1_score is not None
            ):
                top1 = float(assignment.signals.anchor_top1_score)
                top2 = float(assignment.signals.anchor_top2_score or 0.0)
                logger.log_event(
                    "local_anchor_unmatched_top2",
                    stage=stage,
                    metrics={
                        "speaker_idx": spk_idx,
                        "top1_sim": top1,
                        "top2_sim": top2,
                        "margin": round(top1 - top2, 4),
                        "anchored_cast_count": result.anchored_cast_count,
                        "free_threshold": job_cfg.local_anchor_voice_threshold,
                        "multi_threshold": job_cfg.multi_cluster_voice_threshold,
                    },
                )

    gender_dist: dict[str, int] = {}
    for assignment in result.assignments:
        eff_g = assignment.effective_gender or "unknown"
        gender_dist[eff_g] = gender_dist.get(eff_g, 0) + 1

    line_overrides_count = len(result.line_voice_overrides)
    logger.update_health(
        voice_bank_matched=result.matched_cast_count,
        voice_bank_archetypes_assigned=result.fallback_archetype_count,
        voice_bank_anchored_count=result.anchored_cast_count,
        voice_bank_reassignments=result.reassignments_count,
        voice_bank_line_overrides_count=line_overrides_count,
        gender_distribution=gender_dist,
        **(
            {"voice_bank_early_exit_minute": result.early_exit_minute}
            if result.early_exit_minute is not None
            else {}
        ),
    )

    elapsed = time.monotonic() - t0
    pitch_shifted_speakers = sum(
        1 for a in result.assignments if abs(a.pitch_semitones) > 1e-4
    )
    state_metrics: dict[str, int | float] = {
        "voice_bank_matched": result.matched_cast_count,
        "voice_bank_archetypes_assigned": result.fallback_archetype_count,
        "voice_bank_anchored_count": result.anchored_cast_count,
        "voice_bank_reassignments": result.reassignments_count,
        "voice_bank_line_overrides_count": line_overrides_count,
        "pitch_shifted_speakers": pitch_shifted_speakers,
    }
    if result.early_exit_minute is not None:
        state_metrics["voice_bank_early_exit_minute"] = result.early_exit_minute
    state.mark_done(
        stage,
        duration_sec=elapsed,
        metrics=state_metrics,
    )
    end_metrics: dict[str, Any] = {
        "total_speakers": result.total_speakers,
        "matched_cast_count": result.matched_cast_count,
        "matched_by_voice_count": result.matched_by_voice_count,
        "matched_by_face_count": result.matched_by_face_count,
        "matched_rumor_count": result.matched_rumor_count,
        "fallback_archetype_count": result.fallback_archetype_count,
        "pitch_shifted_speakers": pitch_shifted_speakers,
        "anchored_cast_count": result.anchored_cast_count,
        "reassignments_count": result.reassignments_count,
        "voice_bank_line_overrides_count": line_overrides_count,
        "frames_scanned_total": result.frames_scanned_total,
        "mean_match_score": result.mean_match_score,
    }
    if result.early_exit_minute is not None:
        end_metrics["early_exit_minute"] = result.early_exit_minute
    logger.log_stage_end(
        stage,
        duration_sec=elapsed,
        status="done",
        metrics=end_metrics,
    )
    return result
