"""Stage 02: 3-pass RoFormer audio stem separation and 16 kHz mono ASR preparation."""

from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.io_utils import atomic_write_text as _atomic_write_text
from cine_pipeline.providers.audio_separator import BaseAudioSeparatorProvider
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.schemas import (
    AudioStemsCleanupMode,
    AudioStemsResult,
    MediaProbeResult,
    PipelineJobConfig,
    PipelineStage,
)
from cine_pipeline.state import StateStore

_DEREVERB_MIN_INPUT_RMS = 1e-4
_DEREVERB_RMS_COLLAPSE_RATIO = 0.05


def _read_wav_float32(
    path: Path,
) -> tuple[npt.NDArray[np.float32], int, str | None] | None:
    try:
        sf: Any = importlib.import_module("soundfile")
    except ImportError:
        sf = None

    if sf is not None:
        try:
            info = sf.info(str(path))
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            return (np.asarray(data, dtype=np.float32), int(sr), str(info.subtype))
        except (OSError, RuntimeError, ValueError):
            return None

    try:
        with wave.open(str(path), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
    except (wave.Error, OSError, EOFError, ValueError):
        return None

    if nchannels <= 0 or nframes == 0:
        return (np.zeros((0, max(1, nchannels)), dtype=np.float32), int(sr), None)

    if sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        b0 = raw_bytes[:, 0].astype(np.int32)
        b1 = raw_bytes[:, 1].astype(np.int32) << 8
        b2 = raw_bytes[:, 2].astype(np.int32) << 16
        val = b0 | b1 | b2
        signed = (val ^ 0x800000) - 0x800000
        samples = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        return None

    return (samples.reshape(-1, nchannels), int(sr), f"PCM_{sampwidth * 8}")


def _write_wav_float32(
    path: Path,
    data: npt.NDArray[np.float32],
    sample_rate: int,
    subtype: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        sf: Any = importlib.import_module("soundfile")
    except ImportError:
        sf = None

    if sf is not None:
        sf.write(str(path), data, sample_rate, subtype=subtype or "PCM_16")
        return

    pcm16 = np.clip(np.rint(data * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(int(data.shape[1]))
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def _prepare_dual_mono_wav(input_wav: Path, output_wav: Path) -> Path:
    loaded = _read_wav_float32(input_wav)
    if loaded is None:
        return input_wav
    data, sr, subtype = loaded
    mono = np.mean(data, axis=1, dtype=np.float64).astype(np.float32)
    dual = np.column_stack((mono, mono)).astype(np.float32, copy=False)
    _write_wav_float32(output_wav, dual, sr, subtype=subtype)
    return output_wav


def _compute_wav_rms(path: Path) -> float | None:
    loaded = _read_wav_float32(path)
    if loaded is None:
        return None
    data, _, _ = loaded
    if data.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))


def _convert_to_asr_16k_mono(input_wav: Path, output_wav: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg not found in PATH")
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(input_wav),
            "-ac",
            "1",
            "-ar",
            "16000",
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


def _copy_to_canonical(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)


def _read_cached_cleanup_mode(stems_file: Path, mode_marker: Path) -> str | None:
    if mode_marker.is_file():
        marker_val = mode_marker.read_text(encoding="utf-8").strip()
        if marker_val:
            return marker_val
    if stems_file.is_file():
        try:
            data = json.loads(stems_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if isinstance(data, dict):
            explicit = data.get("audio_cleanup_mode")
            if isinstance(explicit, str) and explicit.strip():
                return explicit.strip()
            if data.get("crowd_wav") is None and data.get("reverb_wav") is None:
                return "bypass"
            return "full"
    return None


def run_s02_audio_stems(
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    probe: MediaProbeResult,
    registry: ProviderRegistry,
    state: StateStore,
    logger: BlindLogger,
) -> AudioStemsResult:
    """Run S02 3-pass RoFormer stem separation (or fast/bypass) and 16 kHz ASR WAV export."""
    stage = PipelineStage.AUDIO_STEMS.value
    effective_mode: AudioStemsCleanupMode = (
        "bypass" if not job_cfg.enable_audio_cleanup else job_cfg.audio_cleanup_mode
    )

    stage_dir = job_dir / stage
    mode_marker = stage_dir / ".audio_cleanup_mode"
    no_crowd_rel = f"{stage}/01_no_crowd.wav"
    crowd_rel = f"{stage}/01_crowd.wav"
    vocals_raw_rel = f"{stage}/02_vocals_raw.wav"
    me_stem_rel = f"{stage}/02_me_stem.wav"
    vocals_clean_rel = f"{stage}/03_vocals_clean.wav"
    reverb_rel = f"{stage}/03_reverb.wav"
    asr_16k_rel = f"{stage}/04_asr_16k_mono.wav"
    stems_rel = f"{stage}/stems.json"

    no_crowd_wav = job_dir / no_crowd_rel
    crowd_wav = job_dir / crowd_rel
    vocals_raw_wav = job_dir / vocals_raw_rel
    me_stem_wav = job_dir / me_stem_rel
    vocals_clean_wav = job_dir / vocals_clean_rel
    reverb_wav = job_dir / reverb_rel
    asr_16k_wav = job_dir / asr_16k_rel
    stems_json_path = job_dir / stems_rel

    def _invalidate_s02_cache() -> None:
        state.reset_stage(stage, cascade=True)
        for path in (
            no_crowd_wav,
            crowd_wav,
            vocals_raw_wav,
            me_stem_wav,
            vocals_clean_wav,
            reverb_wav,
            asr_16k_wav,
            stems_json_path,
            mode_marker,
        ):
            path.unlink(missing_ok=True)
        logger.log_event(
            "stage_cache_invalidated",
            stage=stage,
            metrics={"reason": "audio_cleanup_mode_changed"},
        )

    if state.is_done(stage):
        saved_stems_rel = state.get_artifact(stage, "stems_json")
        if saved_stems_rel is not None:
            stems_file = job_dir / saved_stems_rel
            if stems_file.exists():
                cached_mode = _read_cached_cleanup_mode(stems_file, mode_marker)
                if cached_mode is None or cached_mode == effective_mode:
                    logger.log_event("stage_skipped", stage=stage)
                    return AudioStemsResult.model_validate_json(
                        stems_file.read_text(encoding="utf-8")
                    )
                _invalidate_s02_cache()
    elif mode_marker.is_file():
        prev_mode = mode_marker.read_text(encoding="utf-8").strip()
        if prev_mode and prev_mode != effective_mode:
            _invalidate_s02_cache()

    source_rel = probe.extracted_audio_wav
    source_wav = job_dir / source_rel
    if not source_wav.exists():
        exc = FileNotFoundError("Extracted source audio WAV is missing")
        state.mark_failed(stage, error_code=type(exc).__name__)
        logger.log_error(exc, stage=stage, error_code="source_audio_missing")
        raise exc

    logger.log_stage_start(stage)
    t0 = time.monotonic()

    stage_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(mode_marker, f"{effective_mode}\n")

    passes_run = 0
    passes_skipped = 0
    has_crowd_stem = False
    has_reverb_stem = False
    dereverb_rms_fallback = False

    if effective_mode == "bypass":
        try:
            _copy_to_canonical(source_wav, no_crowd_wav)
            _copy_to_canonical(source_wav, vocals_raw_wav)
            _copy_to_canonical(source_wav, me_stem_wav)
            _copy_to_canonical(source_wav, vocals_clean_wav)
            _convert_to_asr_16k_mono(vocals_clean_wav, asr_16k_wav)
            passes_run = 1
        except Exception as exc:
            state.mark_failed(stage, error_code=type(exc).__name__)
            logger.log_error(exc, stage=stage)
            raise
    else:
        # Pass 1: Crowd removal (skipped in fast mode)
        if effective_mode == "fast":
            _copy_to_canonical(source_wav, no_crowd_wav)
            crowd_wav.unlink(missing_ok=True)
            has_crowd_stem = False
            passes_skipped += 1
        elif state.is_done(stage, "pass1_crowd") and no_crowd_wav.exists():
            passes_skipped += 1
            has_crowd_stem = crowd_wav.exists()
        else:
            sep1: BaseAudioSeparatorProvider | None = None
            try:
                sep1 = registry.get_audio_separator("audio_crowd")
                p1_primary, p1_secondary = sep1.separate(
                    source_wav, stage_dir / "_tmp_pass1", pass_kind="crowd"
                )
                _copy_to_canonical(p1_primary, no_crowd_wav)
                _copy_to_canonical(p1_secondary, crowd_wav)
                has_crowd_stem = True
                state.save_artifact(stage, "no_crowd", no_crowd_rel)
                state.save_artifact(stage, "crowd", crowd_rel)
                state.mark_done(stage, chunk_id="pass1_crowd")
                passes_run += 1
                logger.log_chunk_progress(stage, 1, 4)
            except Exception as exc:
                if registry.is_cuda_oom(exc):
                    registry.handle_cuda_oom()
                state.mark_failed(stage, chunk_id="pass1_crowd", error_code=type(exc).__name__)
                logger.log_error(exc, stage=stage, error_code="pass1_crowd_failed")
                raise
            finally:
                if sep1 is not None:
                    registry.maybe_unload("audio_crowd", sep1)

        # Pass 2: Vocals vs M&E
        if (
            state.is_done(stage, "pass2_vocals")
            and vocals_raw_wav.exists()
            and me_stem_wav.exists()
        ):
            passes_skipped += 1
        else:
            sep2: BaseAudioSeparatorProvider | None = None
            try:
                sep2 = registry.get_audio_separator("audio_vocals")
                p2_vocals, p2_me = sep2.separate(
                    no_crowd_wav, stage_dir / "_tmp_pass2", pass_kind="vocals"
                )
                _copy_to_canonical(p2_vocals, vocals_raw_wav)
                _copy_to_canonical(p2_me, me_stem_wav)
                state.save_artifact(stage, "vocals_raw", vocals_raw_rel)
                state.save_artifact(stage, "me_stem", me_stem_rel)
                state.mark_done(stage, chunk_id="pass2_vocals")
                passes_run += 1
                logger.log_chunk_progress(stage, 2, 4)
            except Exception as exc:
                if registry.is_cuda_oom(exc):
                    registry.handle_cuda_oom()
                state.mark_failed(stage, chunk_id="pass2_vocals", error_code=type(exc).__name__)
                logger.log_error(exc, stage=stage, error_code="pass2_vocals_failed")
                raise
            finally:
                if sep2 is not None:
                    registry.maybe_unload("audio_vocals", sep2)

        # Pass 3: DeReverb (skipped in fast mode)
        if effective_mode == "fast":
            _copy_to_canonical(vocals_raw_wav, vocals_clean_wav)
            reverb_wav.unlink(missing_ok=True)
            has_reverb_stem = False
            passes_skipped += 1
        elif state.is_done(stage, "pass3_dereverb") and vocals_clean_wav.exists():
            passes_skipped += 1
            has_reverb_stem = reverb_wav.exists()
        else:
            sep3: BaseAudioSeparatorProvider | None = None
            try:
                sep3 = registry.get_audio_separator("audio_dereverb")
                pass3_dir = stage_dir / "_tmp_pass3"
                pass3_dir.mkdir(parents=True, exist_ok=True)
                pass3_input = _prepare_dual_mono_wav(
                    vocals_raw_wav,
                    pass3_dir / "02_vocals_raw_dual_mono.wav",
                )
                p3_dry, p3_wet = sep3.separate(
                    pass3_input, pass3_dir, pass_kind="dereverb"
                )
                _copy_to_canonical(p3_dry, vocals_clean_wav)
                _copy_to_canonical(p3_wet, reverb_wav)
                raw_rms = _compute_wav_rms(vocals_raw_wav)
                clean_rms = _compute_wav_rms(vocals_clean_wav)
                if (
                    raw_rms is not None
                    and clean_rms is not None
                    and raw_rms > _DEREVERB_MIN_INPUT_RMS
                    and clean_rms < _DEREVERB_RMS_COLLAPSE_RATIO * raw_rms
                ):
                    _copy_to_canonical(vocals_raw_wav, vocals_clean_wav)
                    dereverb_rms_fallback = True
                    logger.log_warning(
                        "dereverb_rms_collapse_fallback",
                        stage=stage,
                        detail=f"clean_rms={clean_rms:.6f} raw_rms={raw_rms:.6f}",
                    )
                has_reverb_stem = True
                state.save_artifact(stage, "vocals_clean", vocals_clean_rel)
                state.save_artifact(stage, "reverb", reverb_rel)
                state.mark_done(stage, chunk_id="pass3_dereverb")
                passes_run += 1
                logger.log_chunk_progress(stage, 3, 4)
            except Exception as exc:
                if registry.is_cuda_oom(exc):
                    registry.handle_cuda_oom()
                state.mark_failed(stage, chunk_id="pass3_dereverb", error_code=type(exc).__name__)
                logger.log_error(exc, stage=stage, error_code="pass3_dereverb_failed")
                raise
            finally:
                if sep3 is not None:
                    registry.maybe_unload("audio_dereverb", sep3)

        # Pass 4: 16 kHz mono WAV for ASR
        if state.is_done(stage, "asr_16k_mono") and asr_16k_wav.exists():
            passes_skipped += 1
        else:
            try:
                _convert_to_asr_16k_mono(vocals_clean_wav, asr_16k_wav)
                state.save_artifact(stage, "asr_16k_mono", asr_16k_rel)
                state.mark_done(stage, chunk_id="asr_16k_mono")
                passes_run += 1
                logger.log_chunk_progress(stage, 4, 4)
            except Exception as exc:
                state.mark_failed(stage, chunk_id="asr_16k_mono", error_code=type(exc).__name__)
                logger.log_error(exc, stage=stage, error_code="asr_16k_failed")
                raise

    result = AudioStemsResult(
        source_audio=source_rel,
        crowd_removed_wav=no_crowd_rel,
        crowd_wav=crowd_rel if has_crowd_stem else None,
        vocals_raw_wav=vocals_raw_rel,
        me_stem_wav=me_stem_rel,
        vocals_clean_wav=vocals_clean_rel,
        reverb_wav=reverb_rel if has_reverb_stem else None,
        asr_16k_mono_wav=asr_16k_rel,
        audio_cleanup_mode=effective_mode,
    )

    _atomic_write_text(stems_json_path, result.model_dump_json(indent=2) + "\n")

    state.save_artifact(stage, "stems_json", stems_rel)
    state.save_artifact(stage, "vocals_clean", vocals_clean_rel)
    state.save_artifact(stage, "me_stem", me_stem_rel)
    state.save_artifact(stage, "asr_16k_mono", asr_16k_rel)

    elapsed = time.monotonic() - t0
    s02_metrics: dict[str, int | bool] = {
        "passes_run": passes_run,
        "passes_skipped": passes_skipped,
        "audio_cleanup_enabled": job_cfg.enable_audio_cleanup,
        "audio_cleanup_fast": effective_mode == "fast",
        "dereverb_rms_fallback": dereverb_rms_fallback,
    }
    state.mark_done(stage, duration_sec=elapsed, metrics=s02_metrics)
    logger.log_stage_end(
        stage,
        duration_sec=elapsed,
        status="done",
        metrics=s02_metrics,
    )
    return result
