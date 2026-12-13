"""Stage 05: Russian TTS dubbing (SOURCE_CLONE & VOICE_BANK), atempo & numpy timeline."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

import numpy as np
import numpy.typing as npt
from pydantic import TypeAdapter

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.providers.base import ProviderError
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.providers.tts import BaseAccentizerProvider, BaseTTSProvider
from cine_pipeline.schemas import (
    AudioStemsResult,
    DubVoiceMode,
    PipelineJobConfig,
    PipelineStage,
    TranscriptRawResult,
    TranscriptSegment,
    TranslatedLine,
    TTSDubResult,
    VoiceMatchResult,
)
from cine_pipeline.stages.s04_llm_translate import load_translated_lines
from cine_pipeline.state import StateStore
from cine_pipeline.voice_bank.store import VoiceBankStore

TIMELINE_SAMPLE_RATE = 44100
DEFAULT_FADE_IN_MS = 8.0
DEFAULT_FADE_OUT_MS = 40.0
DEFAULT_FADE_MS = DEFAULT_FADE_IN_MS
PAUSE_GUARD_SEC = 0.08
MIN_REF_CLIP_SEC = 6.0
MAX_REF_CLIP_SEC = 12.0
TARGET_REF_CLIP_SEC = 9.0
HARD_ATEMPO_MIN = 0.9
HARD_ATEMPO_MAX = 1.25

_SEGMENT_LIST_ADAPTER = TypeAdapter(list[TranscriptSegment])
_SAFE_SPEAKER_RE = re.compile(r"[^A-Za-z0-9_-]+")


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
) -> NoReturn:
    state.mark_failed(stage, chunk_id=chunk_id, error_code=type(exc).__name__)
    logger.log_error(exc, stage=stage, error_code=error_code)
    if blind_mode:
        raise ProviderError(f"S05 failure ({error_code}): {type(exc).__name__}") from None
    raise exc


def _read_wav_mono_float32(wav_path: Path) -> tuple[npt.NDArray[np.float32], int]:
    """Read a PCM WAV file as mono `float32` in `[-1.0, 1.0]`."""
    with wave.open(str(wav_path), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        if framerate <= 0:
            raise ValueError(f"Invalid WAV sample rate: {framerate}")
        raw = wf.readframes(nframes)

    if nframes == 0 or not raw:
        return np.zeros(0, dtype=np.float32), framerate

    if sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((raw_bytes.shape[0], 4), dtype=np.uint8)
        padded[:, 1:] = raw_bytes
        signed = padded.view("<i4").reshape(-1) >> 8
        samples = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

    if nchannels > 1:
        samples = samples.reshape(-1, nchannels).mean(axis=1)

    cleaned = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0).astype(
        np.float32, copy=False
    )
    return cleaned, framerate


def _write_wav_pcm16_mono(
    output_path: Path,
    samples: npt.NDArray[np.float32],
    sample_rate: int = TIMELINE_SAMPLE_RATE,
) -> None:
    """Atomically write mono `float32` samples as 16-bit PCM WAV."""
    clean = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(clean, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(output_path.parent),
        prefix=f".{output_path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _resample_linear(
    samples: npt.NDArray[np.float32],
    src_rate: int,
    dst_rate: int,
) -> npt.NDArray[np.float32]:
    if src_rate == dst_rate or samples.size == 0:
        return samples
    dst_len = max(1, int(round(samples.size * float(dst_rate) / float(src_rate))))
    src_idx = np.linspace(0.0, float(samples.size - 1), num=dst_len, dtype=np.float64)
    base_idx = np.arange(samples.size, dtype=np.float64)
    return np.interp(src_idx, base_idx, samples.astype(np.float64)).astype(np.float32)


def _measure_wav_duration_sec(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        if framerate <= 0:
            return 0.0
        return float(nframes) / float(framerate)


def compute_clamped_atempo(
    actual_dur: float,
    slot_dur: float,
    next_gap_sec: float,
    min_tempo: float = HARD_ATEMPO_MIN,
    max_tempo: float = HARD_ATEMPO_MAX,
) -> tuple[float, bool]:
    """Compute FFmpeg `atempo` factor clamped strictly inside `[0.9, 1.25]`.

    Returns `(tempo, was_clamped)`. Uses `next_gap_sec` silence before the next line
    so speech is not sped up unnecessarily when it naturally fits in the pause.
    """
    eff_min = max(HARD_ATEMPO_MIN, min(float(min_tempo), float(max_tempo)))
    eff_max = min(HARD_ATEMPO_MAX, max(float(min_tempo), float(max_tempo)))

    if (
        not math.isfinite(actual_dur)
        or not math.isfinite(slot_dur)
        or actual_dur <= 0.0
        or slot_dur <= 0.0
    ):
        return (1.0, False)

    if math.isinf(next_gap_sec) and next_gap_sec > 0.0:
        available_dur = math.inf
    else:
        safe_gap = max(0.0, float(next_gap_sec)) if math.isfinite(next_gap_sec) else 0.0
        available_dur = slot_dur + safe_gap

    if actual_dur > available_dur:
        raw_tempo = actual_dur / available_dur
        if raw_tempo > eff_max:
            return (round(eff_max, 4), True)
        if raw_tempo > 1.02:
            return (round(raw_tempo, 4), False)
        return (1.0, False)

    if actual_dur < slot_dur:
        raw_tempo = actual_dur / slot_dur
        if raw_tempo < 0.98:
            if raw_tempo < eff_min:
                return (round(eff_min, 4), True)
            return (round(raw_tempo, 4), False)

    return (1.0, False)


def _apply_atempo_ffmpeg(
    input_wav: Path,
    output_wav: Path,
    tempo: float,
    *,
    ffmpeg_bin: str | None = None,
) -> None:
    ffmpeg = ffmpeg_bin if ffmpeg_bin is not None else shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found in PATH")
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(input_wav),
            "-filter:a",
            f"atempo={tempo:.4f}",
            "-ar",
            str(TIMELINE_SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )


def _apply_fade_edges(
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    fade_in_ms: float = DEFAULT_FADE_IN_MS,
    fade_out_ms: float | None = None,
) -> npt.NDArray[np.float32]:
    eff_fade_out_ms = fade_in_ms if fade_out_ms is None else fade_out_ms
    if samples.size < 4 or (fade_in_ms <= 0.0 and eff_fade_out_ms <= 0.0):
        return samples
    out = samples.copy()
    if fade_in_ms > 0.0:
        fade_in_samples = min(
            samples.size // 2,
            max(1, int(round((fade_in_ms / 1000.0) * sample_rate))),
        )
        in_ramp = np.linspace(0.0, 1.0, num=fade_in_samples, dtype=np.float32)
        out[:fade_in_samples] *= in_ramp
    if eff_fade_out_ms > 0.0:
        fade_out_samples = min(
            samples.size // 2,
            max(1, int(round((eff_fade_out_ms / 1000.0) * sample_rate))),
        )
        out_ramp = np.linspace(1.0, 0.0, num=fade_out_samples, dtype=np.float32)
        out[-fade_out_samples:] *= out_ramp
    return out


def _soft_peak_limit(
    samples: npt.NDArray[np.float32],
    *,
    threshold: float = 0.85,
    ceiling: float = 0.995,
) -> npt.NDArray[np.float32]:
    clean = np.nan_to_num(samples, nan=0.0, posinf=ceiling, neginf=-ceiling).astype(
        np.float32, copy=False
    )
    if clean.size == 0:
        return clean
    abs_vals = np.abs(clean)
    over = abs_vals > threshold
    if not np.any(over):
        return clean

    headroom = max(1e-4, ceiling - threshold)
    limited = clean.copy()
    excess = (abs_vals[over] - threshold) / headroom
    limited[over] = np.sign(clean[over]) * (threshold + headroom * np.tanh(excess))
    return np.clip(limited, -ceiling, ceiling).astype(np.float32, copy=False)


def assemble_dub_timeline(
    placements: Sequence[tuple[float, Path]],
    output_wav: Path,
    *,
    sample_rate: int = TIMELINE_SAMPLE_RATE,
    fade_ms: float | None = None,
    fade_in_ms: float = DEFAULT_FADE_IN_MS,
    fade_out_ms: float = DEFAULT_FADE_OUT_MS,
    min_duration_sec: float = 0.0,
) -> float:
    """Place synthesized WAV clips onto a 44.1 kHz mono `float32` timeline without clipping."""
    loaded: list[tuple[int, npt.NDArray[np.float32]]] = []
    max_samples = max(1, int(round(max(0.0, min_duration_sec) * sample_rate)))
    eff_in_ms = fade_ms if fade_ms is not None else fade_in_ms
    eff_out_ms = fade_ms if fade_ms is not None else fade_out_ms

    for start_sec, wav_path in placements:
        samples, src_rate = _read_wav_mono_float32(wav_path)
        if samples.size == 0:
            continue
        resampled = _resample_linear(samples, src_rate, sample_rate)
        faded = _apply_fade_edges(
            resampled,
            sample_rate,
            fade_in_ms=eff_in_ms,
            fade_out_ms=eff_out_ms,
        )
        start_idx = max(0, int(round(max(0.0, start_sec) * sample_rate)))
        max_samples = max(max_samples, start_idx + faded.size)
        loaded.append((start_idx, faded))

    timeline = np.zeros(max_samples, dtype=np.float32)
    for start_idx, clip in loaded:
        end_idx = start_idx + clip.size
        timeline[start_idx:end_idx] += clip

    limited = _soft_peak_limit(timeline)
    _write_wav_pcm16_mono(output_wav, limited, sample_rate=sample_rate)
    return round(float(limited.size) / float(sample_rate), 4)


def _resolve_clean_vocals_path(
    job_dir: Path,
    stems: AudioStemsResult | None,
    state: StateStore,
) -> Path:
    candidates: list[Path] = []
    if stems is not None:
        candidates.append(job_dir / stems.vocals_clean_wav)
    art_vocals = state.get_artifact(PipelineStage.AUDIO_STEMS.value, "vocals_clean")
    if art_vocals is not None:
        candidates.append(job_dir / art_vocals)
    candidates.extend(
        [
            job_dir / "s02_audio_stems" / "03_vocals_clean.wav",
            job_dir / "s02_audio_stems" / "vocals_clean.wav",
        ]
    )
    if stems is not None:
        candidates.append(job_dir / stems.asr_16k_mono_wav)
    art_asr = state.get_artifact(PipelineStage.AUDIO_STEMS.value, "asr_16k_mono")
    if art_asr is not None:
        candidates.append(job_dir / art_asr)
    candidates.extend(
        [
            job_dir / "s02_audio_stems" / "04_asr_16k_mono.wav",
            job_dir / "s02_audio_stems" / "asr_16k_mono.wav",
            job_dir / "s01_extract" / "source_audio.wav",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No clean vocals or source audio WAV available for S05 reference")


def _load_source_segments(job_dir: Path) -> list[TranscriptSegment]:
    repaired_path = job_dir / PipelineStage.LLM_TRANSLATE.value / "transcript_repaired.json"
    if repaired_path.exists():
        return _SEGMENT_LIST_ADAPTER.validate_json(repaired_path.read_text(encoding="utf-8"))
    raw_path = job_dir / "transcript_raw.json"
    if raw_path.exists():
        raw_res = TranscriptRawResult.model_validate_json(raw_path.read_text(encoding="utf-8"))
        return list(raw_res.segments)
    return []


def extract_speaker_source_reference(
    speaker_id: str,
    segments: Sequence[TranscriptSegment],
    source_wav: Path,
    refs_dir: Path,
) -> tuple[Path, str]:
    """Extract a clean 6-12s reference clip and English `ref_text` for *speaker_id*."""
    safe_id = _SAFE_SPEAKER_RE.sub("_", speaker_id).strip("_") or "speaker"
    ref_wav = refs_dir / f"{safe_id}.wav"

    spk_segs = sorted(
        [s for s in segments if s.speaker == speaker_id and s.text.strip()],
        key=lambda s: (s.start, s.end, s.id),
    )
    if not spk_segs:
        spk_segs = sorted(
            [s for s in segments if s.text.strip()],
            key=lambda s: (s.start, s.end, s.id),
        )

    samples, sample_rate = _read_wav_mono_float32(source_wav)
    total_audio_dur = float(samples.size) / float(sample_rate) if sample_rate > 0 else 0.0

    chosen: list[TranscriptSegment] = []
    acc_dur = 0.0
    for seg in spk_segs:
        seg_dur = max(0.0, seg.end - seg.start)
        if seg_dur < 0.3:
            continue
        if acc_dur >= MIN_REF_CLIP_SEC and acc_dur + seg_dur > MAX_REF_CLIP_SEC:
            break
        chosen.append(seg)
        acc_dur += seg_dur
        if acc_dur >= TARGET_REF_CLIP_SEC:
            break

    if not chosen and spk_segs:
        chosen = [spk_segs[0]]

    slices: list[npt.NDArray[np.float32]] = []
    texts: list[str] = []
    max_samples = int(round(MAX_REF_CLIP_SEC * sample_rate))
    collected_samples = 0

    for seg in chosen:
        start_idx = max(0, int(round(seg.start * sample_rate)))
        end_idx = min(samples.size, int(round(seg.end * sample_rate)))
        if end_idx <= start_idx:
            continue
        remaining = max_samples - collected_samples
        if remaining <= 0:
            break
        chunk = samples[start_idx:end_idx][:remaining]
        if chunk.size > 0:
            slices.append(chunk)
            collected_samples += chunk.size
            texts.append(seg.text.strip())

    if not slices:
        fallback_dur = min(TARGET_REF_CLIP_SEC, total_audio_dur)
        take = min(samples.size, int(round(fallback_dur * sample_rate)))
        if take > 0:
            slices.append(samples[:take])
        else:
            slices.append(np.zeros(int(sample_rate * 0.5), dtype=np.float32))

    combined = np.concatenate(slices).astype(np.float32, copy=False)
    _write_wav_pcm16_mono(ref_wav, combined, sample_rate=sample_rate)
    ref_text = " ".join(t for t in texts if t).strip() or "Hello."
    return (ref_wav, ref_text)


def _resolve_speaker_references(
    lines: Sequence[TranslatedLine],
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    stems: AudioStemsResult | None,
    state: StateStore,
    logger: BlindLogger,
) -> tuple[dict[str, tuple[Path, str]], int]:
    """Resolve `(ref_wav_path, ref_text)` per speaker with VOICE_BANK -> SOURCE_CLONE fallback."""
    stage = PipelineStage.TTS_DUB.value
    speakers = sorted({line.speaker for line in lines})
    refs_dir = job_dir / stage / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    segments: list[TranscriptSegment] | None = None
    source_wav: Path | None = None

    def _ensure_source_clone_inputs() -> tuple[list[TranscriptSegment], Path]:
        nonlocal segments, source_wav
        if segments is None:
            segments = _load_source_segments(job_dir)
        if source_wav is None:
            source_wav = _resolve_clean_vocals_path(job_dir, stems, state)
        return segments, source_wav

    voice_map_by_speaker: dict[str, str | None] = {}
    store: VoiceBankStore | None = None
    if job_cfg.dub_voice_mode == DubVoiceMode.VOICE_BANK:
        map_path = job_dir / "speaker_voice_map.json"
        if map_path.exists():
            match_res = VoiceMatchResult.model_validate_json(map_path.read_text(encoding="utf-8"))
            voice_map_by_speaker = {a.speaker_id: a.voice_entry_id for a in match_res.assignments}
        store = VoiceBankStore(Path(job_cfg.voice_bank_dir))

    resolved: dict[str, tuple[Path, str]] = {}
    fallback_count = 0

    for speaker_id in speakers:
        if job_cfg.dub_voice_mode == DubVoiceMode.VOICE_BANK and store is not None:
            entry_id = voice_map_by_speaker.get(speaker_id)
            if entry_id is not None:
                entry = store.get_entry(entry_id)
                if entry is not None:
                    ref_wav = store.resolve_asset_path(entry.ru_ref_wav)
                    if ref_wav.exists():
                        resolved[speaker_id] = (ref_wav, entry.ru_ref_text)
                        continue
            fallback_count += 1
            logger.log_warning("voice_bank_speaker_fallback", stage=stage)

        segs, src_wav = _ensure_source_clone_inputs()
        resolved[speaker_id] = extract_speaker_source_reference(speaker_id, segs, src_wav, refs_dir)

    return (resolved, fallback_count)


def run_s05_tts_dub(
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    stems: AudioStemsResult | None,
    registry: ProviderRegistry,
    state: StateStore,
    logger: BlindLogger,
) -> TTSDubResult:
    """Run S05 Russian TTS dubbing with per-line checkpoints and numpy timeline assembly."""
    stage = PipelineStage.TTS_DUB.value
    dub_rel = "ru_dub_track.wav"
    dub_path = job_dir / dub_rel
    stage_dir = job_dir / stage
    summary_path = stage_dir / "summary.json"

    if state.is_done(stage) and dub_path.exists() and summary_path.exists():
        logger.log_event("stage_skipped", stage=stage)
        return TTSDubResult.model_validate_json(summary_path.read_text(encoding="utf-8"))

    logger.log_stage_start(stage)
    t0 = time.monotonic()

    lines_file = job_dir / "translated_lines.json"
    if not lines_file.exists():
        exc = FileNotFoundError("translated_lines.json from S04 is missing")
        _raise_stage_error(
            exc,
            blind_mode=job_cfg.blind_mode,
            stage=stage,
            error_code="translated_lines_missing",
            state=state,
            logger=logger,
        )

    try:
        lines = sorted(
            load_translated_lines(lines_file),
            key=lambda ln: (ln.start, ln.end, ln.segment_id),
        )
    except Exception as exc:
        _raise_stage_error(
            exc,
            blind_mode=job_cfg.blind_mode,
            stage=stage,
            error_code="translated_lines_invalid",
            state=state,
            logger=logger,
        )

    if not lines:
        silent = np.zeros(int(round(0.1 * TIMELINE_SAMPLE_RATE)), dtype=np.float32)
        _write_wav_pcm16_mono(dub_path, silent, sample_rate=TIMELINE_SAMPLE_RATE)
        result = TTSDubResult(
            ru_dub_track_wav=dub_rel,
            synthesized_lines=0,
            atempo_adjusted_count=0,
            clamped_atempo_count=0,
            fallback_source_clone_speakers=0,
            dub_duration_sec=0.1,
            voice_mode=job_cfg.dub_voice_mode,
        )
        _atomic_write_text(summary_path, result.model_dump_json(indent=2) + "\n")
        state.save_artifact(stage, "ru_dub_track_wav", dub_rel)
        elapsed = time.monotonic() - t0
        state.mark_done(stage, duration_sec=elapsed)
        logger.log_stage_end(
            stage,
            duration_sec=elapsed,
            status="done",
            metrics={"synthesized_lines": 0, "dub_duration_sec": 0.1},
        )
        return result

    try:
        speaker_refs, fallback_speakers = _resolve_speaker_references(
            lines,
            job_cfg,
            job_dir,
            stems,
            state,
            logger,
        )
    except Exception as exc:
        _raise_stage_error(
            exc,
            blind_mode=job_cfg.blind_mode,
            stage=stage,
            error_code="reference_resolution_failed",
            state=state,
            logger=logger,
        )

    accentizer: BaseAccentizerProvider | None = None
    tts_provider: BaseTTSProvider | None = None
    segments_dir = stage_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    placements: list[tuple[float, Path]] = []
    atempo_adjusted_count = 0
    clamped_atempo_count = 0
    synthesized_lines = 0

    try:
        try:
            accentizer = registry.get_accentizer()
        except Exception:
            accentizer = None
            logger.log_warning("accentizer_unavailable_fallback", stage=stage)

        tts_provider = registry.get_tts()
        total_lines = len(lines)

        for idx, line in enumerate(lines):
            chunk_id = f"seg_{line.segment_id:06d}"
            raw_wav = segments_dir / f"{chunk_id}_raw.wav"
            final_wav = segments_dir / f"{chunk_id}.wav"
            meta_path = segments_dir / f"{chunk_id}.meta.json"

            if state.is_done(stage, chunk_id) and final_wav.exists():
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if bool(meta.get("atempo_adjusted", False)):
                        atempo_adjusted_count += 1
                    if bool(meta.get("was_clamped", False)):
                        clamped_atempo_count += 1
                placements.append((line.start, final_wav))
                synthesized_lines += 1
                continue

            try:
                text_for_tts = line.text_ru.strip()
                if text_for_tts and accentizer is not None:
                    try:
                        text_for_tts = accentizer.accentize(text_for_tts)
                    except Exception:
                        logger.log_warning("accentize_line_fallback", stage=stage)

                ref_wav, ref_text = speaker_refs[line.speaker]
                tts_provider.synthesize(
                    text_for_tts or line.text_ru,
                    ref_wav,
                    ref_text,
                    raw_wav,
                    speed=1.0,
                )

                actual_dur = _measure_wav_duration_sec(raw_wav)
                slot_dur = max(0.05, line.end - line.start)
                if idx + 1 < total_lines:
                    next_gap_sec = max(
                        0.0, (lines[idx + 1].start - PAUSE_GUARD_SEC) - line.end
                    )
                else:
                    next_gap_sec = math.inf
                tempo, was_clamped = compute_clamped_atempo(
                    actual_dur,
                    slot_dur,
                    next_gap_sec,
                    min_tempo=job_cfg.atempo_min,
                    max_tempo=job_cfg.atempo_max,
                )

                atempo_adjusted = abs(tempo - 1.0) > 1e-4
                if atempo_adjusted:
                    _apply_atempo_ffmpeg(raw_wav, final_wav, tempo)
                    atempo_adjusted_count += 1
                else:
                    shutil.copy2(raw_wav, final_wav)

                if was_clamped:
                    clamped_atempo_count += 1

                _atomic_write_text(
                    meta_path,
                    json.dumps(
                        {
                            "segment_id": line.segment_id,
                            "tempo": tempo,
                            "atempo_adjusted": atempo_adjusted,
                            "was_clamped": was_clamped,
                            "actual_dur_sec": round(actual_dur, 4),
                        },
                        sort_keys=True,
                    )
                    + "\n",
                )
                state.mark_done(
                    stage,
                    chunk_id=chunk_id,
                    meta={"tempo": tempo, "was_clamped": was_clamped},
                )
                placements.append((line.start, final_wav))
                synthesized_lines += 1
                logger.log_chunk_progress(stage, idx + 1, total_lines)
            except Exception as exc:
                _raise_stage_error(
                    exc,
                    blind_mode=job_cfg.blind_mode,
                    stage=stage,
                    error_code="tts_segment_failed",
                    state=state,
                    logger=logger,
                    chunk_id=chunk_id,
                )

        dub_duration_sec = assemble_dub_timeline(placements, dub_path)
    except ProviderError:
        raise
    except Exception as exc:
        _raise_stage_error(
            exc,
            blind_mode=job_cfg.blind_mode,
            stage=stage,
            error_code="timeline_assembly_failed",
            state=state,
            logger=logger,
        )
    finally:
        if accentizer is not None:
            accentizer.unload()
        if tts_provider is not None:
            tts_provider.unload()

    logger.update_health(
        tts_segments_synthesized=synthesized_lines,
        atempo_clamped_count=clamped_atempo_count,
    )

    result = TTSDubResult(
        ru_dub_track_wav=dub_rel,
        synthesized_lines=synthesized_lines,
        atempo_adjusted_count=atempo_adjusted_count,
        clamped_atempo_count=clamped_atempo_count,
        fallback_source_clone_speakers=fallback_speakers,
        dub_duration_sec=dub_duration_sec,
        voice_mode=job_cfg.dub_voice_mode,
    )
    _atomic_write_text(summary_path, result.model_dump_json(indent=2) + "\n")
    state.save_artifact(stage, "ru_dub_track_wav", dub_rel)

    elapsed = time.monotonic() - t0
    state.mark_done(stage, duration_sec=elapsed)
    logger.log_stage_end(
        stage,
        duration_sec=elapsed,
        status="done",
        metrics={
            "synthesized_lines": synthesized_lines,
            "atempo_adjusted_count": atempo_adjusted_count,
            "clamped_atempo_count": clamped_atempo_count,
            "fallback_source_clone_speakers": fallback_speakers,
            "dub_duration_sec": dub_duration_sec,
        },
    )
    return result
