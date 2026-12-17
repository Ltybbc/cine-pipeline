"""Stage 06: M&E sidechain ducking, optional video cleanup, and final MKV mux."""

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
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import numpy.typing as npt

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.io_utils import atomic_write_text as _atomic_write_text
from cine_pipeline.providers.base import (
    ProviderError,
    read_wav_audio_float32,
    read_wav_mono_float32,
)
from cine_pipeline.schemas import (
    AudioStemsResult,
    MediaProbeResult,
    MixVideoResult,
    PipelineJobConfig,
    PipelineStage,
)
from cine_pipeline.stages.s04_llm_translate import load_translated_lines
from cine_pipeline.stages.s04b_subtitles import resync_subtitles_to_dub_timeline
from cine_pipeline.state import StateStore

ORIG_DUCK_TAIL_PAD_SEC = 0.15
ORIG_DUCK_FADE_SEC = 0.025
ME_TARGET_RMS_DBFS = -16.0
VOICE_TARGET_RMS_DBFS = -14.0
ME_MIN_ACTIVE_DBFS = -38.0
VOICE_MIN_ACTIVE_DBFS = -42.0

DUCK_FILTER_GRAPH = (
    "[0:a]aformat=sample_rates=44100:channel_layouts=stereo,"
    "acrossover=split=120:order=8th[me_low][me_high];"
    "[me_low]highpass=f=42,acompressor=threshold=0.08:ratio=5:attack=15:release=180:knee=4,"
    "volume=-2dB[me_low_comp];"
    "[me_low_comp][me_high]amix=inputs=2:normalize=0[bg];"
    "[1:a]aformat=sample_rates=44100:channel_layouts=stereo,asplit=2[voice][sc_raw];"
    "[sc_raw]apad[sc];"
    "[bg][sc]sidechaincompress=threshold=0.06:ratio=3.5:attack=10:release=120:knee=4:level_sc=1.2[ducked];"
    "[ducked][voice]amix=inputs=2:duration=longest:dropout_transition=2:normalize=0,"
    "alimiter=limit=0.95:attack=5:release=50:level=disabled,aresample=48000[aout]"
)

DUCK_WITH_VOCALS_FILTER_GRAPH = (
    "[0:a]aformat=sample_rates=44100:channel_layouts=stereo,"
    "acrossover=split=120:order=8th[me_low][me_high];"
    "[me_low]highpass=f=42,acompressor=threshold=0.08:ratio=5:attack=15:release=180:knee=4,"
    "volume=-2dB[me_low_comp];"
    "[me_low_comp][me_high]amix=inputs=2:normalize=0[bg];"
    "[1:a]aformat=sample_rates=44100:channel_layouts=stereo,asplit=2[voice][sc_raw];"
    "[sc_raw]apad,asplit=2[sc_me][sc_vox];"
    "[2:a]aformat=sample_rates=44100:channel_layouts=stereo,"
    "highpass=f=90,agate=threshold=0.09:range=0.0:attack=10:release=150:knee=2,"
    "volume=-9dB[orig_vox];"
    "[bg][sc_me]sidechaincompress=threshold=0.06:ratio=3.5:attack=10:release=120:knee=4:level_sc=1.2[ducked_me];"
    "[orig_vox][sc_vox]sidechaincompress=threshold=0.01:ratio=12:attack=10:release=110:level_sc=3:knee=2[ducked_vox];"
    "[ducked_me][ducked_vox][voice]amix=inputs=3:duration=longest:dropout_transition=2:normalize=0,"
    "alimiter=limit=0.95:attack=5:release=50:level=disabled,aresample=48000[aout]"
)

DUCK_WITH_MASKED_VOCALS_FILTER_GRAPH = (
    "[0:a]aformat=sample_rates=44100:channel_layouts=stereo,"
    "acrossover=split=120:order=8th[me_low][me_high];"
    "[me_low]highpass=f=42,acompressor=threshold=0.08:ratio=5:attack=15:release=180:knee=4,"
    "volume=-2dB[me_low_comp];"
    "[me_low_comp][me_high]amix=inputs=2:normalize=0[bg];"
    "[1:a]aformat=sample_rates=44100:channel_layouts=stereo,asplit=2[voice][sc_raw];"
    "[sc_raw]apad,asplit=2[sc_me][sc_vox];"
    "[2:a]aformat=sample_rates=44100:channel_layouts=stereo,"
    "highpass=f=80[orig_vox];"
    "[bg][sc_me]sidechaincompress=threshold=0.06:ratio=3.5:attack=10:release=120:knee=4:level_sc=1.2[ducked_me];"
    "[orig_vox][sc_vox]sidechaincompress=threshold=0.01:ratio=12:attack=10:release=110:level_sc=3:knee=2[ducked_vox];"
    "[ducked_me][ducked_vox][voice]amix=inputs=3:duration=longest:dropout_transition=2:normalize=0,"
    "alimiter=limit=0.95:attack=5:release=50:level=disabled,aresample=48000[aout]"
)

_CROP_RE = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")
_ISO_639_1_TO_2: dict[str, str] = {
    "ru": "rus",
    "en": "eng",
    "de": "deu",
    "fr": "fra",
    "es": "spa",
    "it": "ita",
    "pt": "por",
    "pl": "pol",
    "uk": "ukr",
    "ja": "jpn",
    "ko": "kor",
    "zh": "zho",
    "tr": "tur",
    "ar": "ara",
}


def _iso639_1_to_2(lang: str | None, *, default: str) -> str:
    clean = (lang or "").strip().lower().split("-", 1)[0]
    if not clean or clean == "auto":
        return default
    return _ISO_639_1_TO_2.get(clean, default)

CLEAN_ORIGINAL_FILTER_GRAPH = (
    "[0:a]aformat=sample_rates=44100:channel_layouts=stereo[vclean];"
    "[1:a]aformat=sample_rates=44100:channel_layouts=stereo[meback];"
    "[vclean][meback]amix=inputs=2:duration=longest:dropout_transition=2:normalize=0,"
    "alimiter=limit=0.95:attack=5:release=50:level=disabled[aout]"
)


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
        raise ProviderError(f"S06 failure ({error_code}): {type(exc).__name__}") from None
    raise exc


def _run_ffmpeg(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )


def _has_nvenc_encoder(ffmpeg_bin: str) -> bool:
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=5,
        )
        return "h264_nvenc" in proc.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def _resolve_me_background_wav(
    job_dir: Path,
    probe: MediaProbeResult | None,
    stems: AudioStemsResult | None,
    state: StateStore,
) -> Path:
    candidates: list[Path] = []
    if stems is not None:
        candidates.append(job_dir / stems.me_stem_wav)
    art_me = state.get_artifact(PipelineStage.AUDIO_STEMS.value, "me_stem")
    if art_me is not None:
        candidates.append(job_dir / art_me)
    candidates.extend(
        [
            job_dir / "s02_audio_stems" / "02_me_stem.wav",
            job_dir / "s02_audio_stems" / "me_track.wav",
            job_dir / "me_track.wav",
        ]
    )
    if probe is not None:
        candidates.append(job_dir / probe.extracted_audio_wav)
    if stems is not None:
        candidates.append(job_dir / stems.source_audio)
    candidates.append(job_dir / "s01_extract" / "source_audio.wav")

    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No M&E stem or source audio WAV available for S06 audio ducking")


def _first_existing_path(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _resolve_original_vocals_wav(
    job_dir: Path,
    stems: AudioStemsResult | None,
    state: StateStore,
    *,
    exclude_path: Path | None = None,
) -> Path | None:
    """Resolve `03_vocals_clean.wav` (fallback `02_vocals_raw.wav`) for non-speech reactions."""
    candidates: list[Path] = []
    if stems is not None:
        candidates.append(job_dir / stems.vocals_clean_wav)
    art_clean = state.get_artifact(PipelineStage.AUDIO_STEMS.value, "vocals_clean")
    if art_clean is not None:
        candidates.append(job_dir / art_clean)
    candidates.append(job_dir / "s02_audio_stems" / "03_vocals_clean.wav")

    if stems is not None:
        candidates.append(job_dir / stems.vocals_raw_wav)
    art_raw = state.get_artifact(PipelineStage.AUDIO_STEMS.value, "vocals_raw")
    if art_raw is not None:
        candidates.append(job_dir / art_raw)
    candidates.append(job_dir / "s02_audio_stems" / "02_vocals_raw.wav")

    excluded = exclude_path.resolve() if exclude_path is not None else None
    for candidate in candidates:
        if not candidate.exists():
            continue
        if excluded is not None and candidate.resolve() == excluded:
            continue
        return candidate
    return None


def _resolve_cleaned_original_stems(
    job_dir: Path,
    stems: AudioStemsResult | None,
    state: StateStore,
) -> tuple[Path | None, Path | None, Path | None]:
    vocals_candidates: list[Path] = []
    me_candidates: list[Path] = []
    no_crowd_candidates: list[Path] = []

    if stems is not None:
        vocals_candidates.append(job_dir / stems.vocals_clean_wav)
        me_candidates.append(job_dir / stems.me_stem_wav)
        no_crowd_candidates.append(job_dir / stems.crowd_removed_wav)

    for art_key, target_list in (
        ("vocals_clean", vocals_candidates),
        ("me_stem", me_candidates),
        ("no_crowd", no_crowd_candidates),
    ):
        art_rel = state.get_artifact(PipelineStage.AUDIO_STEMS.value, art_key)
        if art_rel is not None:
            target_list.append(job_dir / art_rel)

    vocals_candidates.append(job_dir / "s02_audio_stems" / "03_vocals_clean.wav")
    me_candidates.append(job_dir / "s02_audio_stems" / "02_me_stem.wav")
    no_crowd_candidates.append(job_dir / "s02_audio_stems" / "01_no_crowd.wav")

    return (
        _first_existing_path(vocals_candidates),
        _first_existing_path(me_candidates),
        _first_existing_path(no_crowd_candidates),
    )


def _run_clean_original_mix(
    ffmpeg_bin: str,
    vocals_clean_wav: Path,
    me_wav: Path,
    output_cleaned_wav: Path,
) -> None:
    output_cleaned_wav.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(vocals_clean_wav),
            "-i",
            str(me_wav),
            "-filter_complex",
            CLEAN_ORIGINAL_FILTER_GRAPH,
            "-map",
            "[aout]",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(output_cleaned_wav),
        ]
    )


def build_dialogue_duck_windows(
    job_dir: Path,
    *,
    tail_pad_sec: float = ORIG_DUCK_TAIL_PAD_SEC,
) -> list[tuple[float, float]]:
    """Build merged `[min(orig_start, dub_start), max(orig_end, dub_end) + 0.15s]` windows."""
    lines_path = job_dir / "translated_lines.json"
    if not lines_path.is_file():
        return []
    try:
        lines = load_translated_lines(lines_path)
    except Exception:
        return []
    if not lines:
        return []

    seg_dir = job_dir / PipelineStage.TTS_DUB.value / "segments"
    raw_windows: list[tuple[float, float]] = []
    for ln in lines:
        dub_start = ln.start
        dub_end = ln.end
        meta_path = seg_dir / f"seg_{ln.segment_id:06d}.meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta.get("placed_start"), int | float):
                    dub_start = float(meta["placed_start"])
                if isinstance(meta.get("final_dur_sec"), int | float):
                    dub_end = dub_start + max(0.0, float(meta["final_dur_sec"]))
            except Exception:
                pass
        w_start = max(0.0, min(float(ln.start), dub_start))
        w_end = max(w_start, max(float(ln.end), dub_end) + max(0.0, tail_pad_sec))
        if w_end > w_start:
            raw_windows.append((w_start, w_end))

    if not raw_windows:
        return []
    raw_windows.sort()
    merged: list[tuple[float, float]] = [raw_windows[0]]
    for st, en in raw_windows[1:]:
        prev_st, prev_en = merged[-1]
        if st <= prev_en + 0.05:
            merged[-1] = (prev_st, max(prev_en, en))
        else:
            merged.append((st, en))
    return [(round(s, 4), round(e, 4)) for s, e in merged]


def apply_dialogue_duck_mask_wav(
    src_wav: Path,
    dst_wav: Path,
    windows: Sequence[tuple[float, float]],
    *,
    fade_sec: float = ORIG_DUCK_FADE_SEC,
    duck_gain: float = 0.0,
) -> Path:
    """Attenuate original vocals across full dialogue *windows* with smooth cosine ramps."""
    if not windows or not src_wav.is_file():
        return src_wav
    try:
        arr_norm, sr = read_wav_audio_float32(src_wav)
    except Exception:
        return src_wav

    if sr <= 0 or arr_norm.shape[0] == 0 or arr_norm.shape[1] < 1:
        return src_wav
    nch = int(arr_norm.shape[1])

    gain = np.ones(arr_norm.shape[0], dtype=np.float32)
    fade_samples = max(0, int(round(max(0.0, fade_sec) * sr)))
    eff_gain = min(1.0, max(0.0, float(duck_gain)))

    for w_start, w_end in windows:
        s_idx = max(0, min(arr_norm.shape[0], int(round(w_start * sr))))
        e_idx = max(s_idx, min(arr_norm.shape[0], int(round(w_end * sr))))
        if e_idx <= s_idx:
            continue
        gain[s_idx:e_idx] = np.minimum(gain[s_idx:e_idx], eff_gain)
        if fade_samples > 0:
            if s_idx > 0:
                r_start = max(0, s_idx - fade_samples)
                r_len = s_idx - r_start
                if r_len > 0:
                    ramp_down = (
                        eff_gain
                        + (1.0 - eff_gain)
                        * 0.5
                        * (1.0 + np.cos(np.linspace(0.0, np.pi, num=r_len, dtype=np.float32)))
                    ).astype(np.float32)
                    gain[r_start:s_idx] = np.minimum(gain[r_start:s_idx], ramp_down)
            if e_idx < arr_norm.shape[0]:
                r_end = min(arr_norm.shape[0], e_idx + fade_samples)
                r_len = r_end - e_idx
                if r_len > 0:
                    ramp_up = (
                        eff_gain
                        + (1.0 - eff_gain)
                        * 0.5
                        * (1.0 - np.cos(np.linspace(0.0, np.pi, num=r_len, dtype=np.float32)))
                    ).astype(np.float32)
                    gain[e_idx:r_end] = np.minimum(gain[e_idx:r_end], ramp_up)

    masked = np.clip(np.rint(arr_norm * gain[:, None] * 32767.0), -32768, 32767).astype("<i2")
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dst_wav.parent), prefix=f".{dst_wav.name}.", suffix=".tmp"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with wave.open(str(tmp_path), "wb") as out_wf:
            out_wf.setnchannels(nch)
            out_wf.setsampwidth(2)
            out_wf.setframerate(sr)
            out_wf.writeframes(masked.tobytes())
        os.replace(tmp_path, dst_wav)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dst_wav


def compute_static_normalize_gain_db(
    wav_path: Path,
    *,
    target_dbfs: float,
    min_active_dbfs: float = -40.0,
    max_boost_db: float = 9.0,
    max_cut_db: float = -12.0,
    peak_ceiling_dbfs: float = -1.5,
) -> float:
    """Compute static pre-mix gain (dB) from active speech/M&E RMS without pumping silence."""
    if not wav_path.is_file():
        return 0.0

    try:
        samples, sample_rate = read_wav_mono_float32(wav_path)
    except Exception:
        return 0.0

    if sample_rate <= 0 or samples.size == 0:
        return 0.0

    frame_samples = max(1, int(round(0.02 * float(sample_rate))))
    num_frames = samples.size // frame_samples
    if num_frames >= 1:
        frames = samples[: num_frames * frame_samples].reshape(num_frames, frame_samples)
        frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        p90 = float(np.percentile(frame_rms, 90))
        active = frame_rms[frame_rms >= max(1e-4, p90 * 0.15)]
        active_rms = float(np.mean(active)) if active.size > 0 else float(np.mean(frame_rms))
    else:
        active_rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))

    if active_rms <= 1e-6:
        return 0.0
    active_rms_dbfs = 20.0 * math.log10(active_rms)
    if active_rms_dbfs < min_active_dbfs:
        return 0.0

    desired = float(target_dbfs) - active_rms_dbfs
    gain_db = max(float(max_cut_db), min(float(max_boost_db), desired))

    peak = float(np.max(np.abs(samples)))
    if peak > 1e-6:
        peak_dbfs = 20.0 * math.log10(peak)
        gain_db = min(gain_db, float(peak_ceiling_dbfs) - peak_dbfs)

    if abs(gain_db) < 0.05:
        return 0.0
    return round(gain_db, 2)


def build_duck_filter_graph(
    *,
    include_orig_vocals: bool = False,
    orig_vocals_masked: bool = False,
    me_gain_db: float = 0.0,
    voice_gain_db: float = 0.0,
) -> str:
    """Select base ducking graph and inject static pre-mix `volume` normalization."""
    if include_orig_vocals:
        graph = (
            DUCK_WITH_MASKED_VOCALS_FILTER_GRAPH
            if orig_vocals_masked
            else DUCK_WITH_VOCALS_FILTER_GRAPH
        )
    else:
        graph = DUCK_FILTER_GRAPH

    if abs(me_gain_db) >= 0.05:
        graph = graph.replace(
            "[0:a]aformat=sample_rates=44100:channel_layouts=stereo,acrossover=",
            f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,volume={me_gain_db:+.2f}dB,acrossover=",
            1,
        )
    if abs(voice_gain_db) >= 0.05:
        graph = graph.replace(
            "[1:a]aformat=sample_rates=44100:channel_layouts=stereo,asplit=2[voice][sc_raw]",
            f"[1:a]aformat=sample_rates=44100:channel_layouts=stereo,volume={voice_gain_db:+.2f}dB,asplit=2[voice][sc_raw]",
            1,
        )
    return graph


def _run_audio_duck(
    ffmpeg_bin: str,
    me_wav: Path,
    ru_dub_wav: Path,
    output_mixed_wav: Path,
    *,
    orig_vocals_wav: Path | None = None,
    orig_vocals_masked: bool = False,
) -> None:
    output_mixed_wav.parent.mkdir(parents=True, exist_ok=True)
    me_gain_db = compute_static_normalize_gain_db(
        me_wav,
        target_dbfs=ME_TARGET_RMS_DBFS,
        min_active_dbfs=ME_MIN_ACTIVE_DBFS,
        max_boost_db=4.0,
    )
    voice_gain_db = compute_static_normalize_gain_db(
        ru_dub_wav,
        target_dbfs=VOICE_TARGET_RMS_DBFS,
        min_active_dbfs=VOICE_MIN_ACTIVE_DBFS,
        max_boost_db=12.0,
    )
    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(me_wav),
        "-i",
        str(ru_dub_wav),
    ]
    if orig_vocals_wav is not None:
        cmd.extend(["-i", str(orig_vocals_wav)])
    filter_graph = build_duck_filter_graph(
        include_orig_vocals=orig_vocals_wav is not None,
        orig_vocals_masked=orig_vocals_masked,
        me_gain_db=me_gain_db,
        voice_gain_db=voice_gain_db,
    )

    cmd.extend(
        [
            "-filter_complex",
            filter_graph,
            "-map",
            "[aout]",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(output_mixed_wav),
        ]
    )
    _run_ffmpeg(cmd)


def _software_x264_encode_args() -> list[str]:
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]


def _video_encode_args(ffmpeg_bin: str) -> tuple[list[str], bool]:
    if _has_nvenc_encoder(ffmpeg_bin):
        return (
            ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "19", "-pix_fmt", "yuv420p"],
            True,
        )
    return (_software_x264_encode_args(), False)


def _run_video_encode(
    ffmpeg_bin: str,
    src_abs: Path,
    dst_abs: Path,
    vf: str,
    *,
    encode_args: list[str],
    used_nvenc: bool,
    cwd: Path | None = None,
) -> bool:
    try:
        _run_ffmpeg(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(src_abs),
                "-vf",
                vf,
                "-an",
                "-sn",
                *encode_args,
                str(dst_abs),
            ],
            cwd=cwd,
        )
        return used_nvenc
    except subprocess.CalledProcessError:
        if not used_nvenc:
            raise
        _run_ffmpeg(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(src_abs),
                "-vf",
                vf,
                "-an",
                "-sn",
                *_software_x264_encode_args(),
                str(dst_abs),
            ],
            cwd=cwd,
        )
        return False


def compute_mvedges_crop_consensus(
    crops: Sequence[tuple[int, int, int, int]],
    *,
    frame_width: int | None = None,
    frame_height: int | None = None,
    margin_pct: float = 0.03,
) -> str | None:
    """Return `crop=w:h:x:y` from statistical mode of *crops* plus a protective outward margin."""
    valid = [
        (int(w), int(h), int(x), int(y))
        for w, h, x, y in crops
        if w > 0 and h > 0 and x >= 0 and y >= 0
    ]
    if not valid:
        return None

    counts = Counter(valid)
    mode_crop, _ = max(
        counts.items(),
        key=lambda item: (item[1], item[0][0] * item[0][1]),
    )
    w, h, x, y = mode_crop

    mx = int(round(w * max(0.0, margin_pct)))
    my = int(round(h * max(0.0, margin_pct)))
    new_x = max(0, x - mx)
    new_y = max(0, y - my)
    new_w = w + (x - new_x) + mx
    new_h = h + (y - new_y) + my

    if frame_width is not None and frame_width > 0:
        new_x = min(new_x, max(0, frame_width - 2))
        new_w = min(new_w, frame_width - new_x)
    if frame_height is not None and frame_height > 0:
        new_y = min(new_y, max(0, frame_height - 2))
        new_h = min(new_h, frame_height - new_y)

    # Ensure even dimensions for yuv420p H.264 encoding
    new_w = max(2, new_w - (new_w % 2))
    new_h = max(2, new_h - (new_h % 2))

    if (
        frame_width is not None
        and frame_height is not None
        and new_x == 0
        and new_y == 0
        and new_w >= frame_width
        and new_h >= frame_height
    ):
        return None

    return f"crop={new_w}:{new_h}:{new_x}:{new_y}"


def detect_screen_crop_mvedges(
    ffmpeg_bin: str,
    input_video: Path,
    duration_sec: float,
    *,
    frame_width: int | None = None,
    frame_height: int | None = None,
    num_samples: int = 10,
    sample_duration_sec: float = 2.5,
    skip_start_fraction: float = 0.10,
    margin_pct: float = 0.03,
) -> str | None:
    """Sample *num_samples* 2-3s probes (skipping first 10%) with `cropdetect=mode=mvedges`."""
    if duration_sec <= 0.0:
        timestamps = [0.0]
    else:
        start_floor = duration_sec * max(0.0, min(0.5, skip_start_fraction))
        end_ceil = max(start_floor, duration_sec - sample_duration_sec)
        count = max(1, num_samples)
        if count == 1 or end_ceil <= start_floor:
            timestamps = [start_floor]
        else:
            step = (end_ceil - start_floor) / float(count - 1)
            timestamps = [start_floor + i * step for i in range(count)]

    detected: list[tuple[int, int, int, int]] = []
    for ts in timestamps:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-ss",
                f"{ts:.3f}",
                "-t",
                f"{sample_duration_sec:.2f}",
                "-i",
                str(input_video),
                "-vf",
                "cropdetect=mode=mvedges:round=16",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        stderr_out = getattr(proc, "stderr", "") or ""
        for m in _CROP_RE.finditer(stderr_out):
            detected.append((int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))))

    return compute_mvedges_crop_consensus(
        detected,
        frame_width=frame_width,
        frame_height=frame_height,
        margin_pct=margin_pct,
    )


def _box_blur_5x5(gray: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Fast pure-numpy 5x5 separable box blur to suppress handheld micro-jitter."""
    if gray.shape[0] < 5 or gray.shape[1] < 5:
        return gray
    padded_x = np.pad(gray, ((0, 0), (2, 2)), mode="edge")
    blur_x = (
        padded_x[:, :-4]
        + padded_x[:, 1:-3]
        + padded_x[:, 2:-2]
        + padded_x[:, 3:-1]
        + padded_x[:, 4:]
    ) * 0.2
    padded_y = np.pad(blur_x, ((2, 2), (0, 0)), mode="edge")
    blur_xy = (
        padded_y[:-4, :]
        + padded_y[1:-3, :]
        + padded_y[2:-2, :]
        + padded_y[3:-1, :]
        + padded_y[4:, :]
    ) * 0.2
    return blur_xy.astype(np.float32, copy=False)


def _largest_contiguous_true_span(mask: npt.NDArray[np.bool_]) -> tuple[int, int] | None:
    """Return `(start_idx, end_idx_inclusive)` of the longest True run in 1D *mask*."""
    best: tuple[int, int] | None = None
    best_len = 0
    cur_start: int | None = None
    for idx, val in enumerate(mask):
        if bool(val):
            if cur_start is None:
                cur_start = idx
        elif cur_start is not None:
            run_len = idx - cur_start
            if run_len > best_len:
                best_len = run_len
                best = (cur_start, idx - 1)
            cur_start = None
    if cur_start is not None:
        run_len = len(mask) - cur_start
        if run_len > best_len:
            best = (cur_start, len(mask) - 1)
    return best


def _otsu_threshold_1d(values: npt.NDArray[np.float32], bins: int = 64) -> float:
    """Compute 1D Otsu threshold maximizing between-class variance."""
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if vmax - vmin <= 1e-6:
        return vmin
    hist, bin_edges = np.histogram(arr, bins=max(8, int(bins)), range=(vmin, vmax))
    hist_f = hist.astype(np.float64)
    total = float(np.sum(hist_f))
    if total <= 0.0:
        return (vmin + vmax) * 0.5
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(hist_f)
    w2 = total - w1
    m1 = np.cumsum(hist_f * centers)
    total_mean = float(m1[-1])
    best_var = -1.0
    best_thr = (vmin + vmax) * 0.5
    for idx in range(len(centers) - 1):
        if w1[idx] <= 0.0 or w2[idx] <= 0.0:
            continue
        mean1 = float(m1[idx]) / float(w1[idx])
        mean2 = (total_mean - float(m1[idx])) / float(w2[idx])
        between_var = float(w1[idx]) * float(w2[idx]) * ((mean1 - mean2) ** 2)
        if between_var > best_var:
            best_var = between_var
            best_thr = float(centers[idx])
    return best_thr


def _axis_active_span(prof: npt.NDArray[np.float32]) -> tuple[int, int] | None:
    """Find largest contiguous active span separating static background from screen activity."""
    if prof.size == 0:
        return None
    p5 = float(np.percentile(prof, 5))
    p10 = float(np.percentile(prof, 10))
    p90 = float(np.percentile(prof, 90))
    if p5 >= 3.0 and p10 >= 3.5:
        lo_active = min(2.5, p5 * 0.85)
        return _largest_contiguous_true_span(prof >= lo_active)
    if p90 - p5 < 1.5:
        lo_uniform = min(max(1.5, p5 * 0.8), p90)
        return _largest_contiguous_true_span(prof >= lo_uniform)
    low_thr = max(1.5, p5 + min(2.0, max(0.8, 0.04 * max(0.0, p90 - p5))))
    return _largest_contiguous_true_span(prof >= low_thr)


def _expand_span_by_median_frame(
    median_frame: npt.NDArray[np.float32],
    ax1: int,
    ax2: int,
    ay1: int,
    ay2: int,
    *,
    axis: str,
) -> tuple[int, int]:
    """Expand active span across dark/low-motion scene edges without crossing dark bezel."""
    if axis == "x":
        b_prof = np.median(median_frame[ay1 : ay2 + 1, :], axis=0).astype(np.float32)
        s1, s2 = ax1, ax2
    else:
        b_prof = np.median(median_frame[:, ax1 : ax2 + 1], axis=1).astype(np.float32)
        s1, s2 = ay1, ay2

    size = int(b_prof.size)
    edge_w = max(2, int(round(size * 0.02)))
    if (s2 - s1 + 1) < 4 or size <= 2 * edge_w:
        return (s1, s2)

    inner_luma = float(np.percentile(b_prof[s1 : s2 + 1], 35))
    new_s1, new_s2 = s1, s2

    if s1 > edge_w:
        outer_start = float(np.median(b_prof[:edge_w]))
        if inner_luma > outer_start + 8.0:
            luma_thr = outer_start + min(12.0, max(6.0, 0.22 * (inner_luma - outer_start)))
            cur = s1 - 1
            while cur >= 0 and float(b_prof[cur]) >= luma_thr:
                new_s1 = cur
                cur -= 1

    if s2 < size - 1 - edge_w:
        outer_end = float(np.median(b_prof[size - edge_w :]))
        if inner_luma > outer_end + 8.0:
            luma_thr = outer_end + min(12.0, max(6.0, 0.22 * (inner_luma - outer_end)))
            cur = s2 + 1
            while cur < size and float(b_prof[cur]) >= luma_thr:
                new_s2 = cur
                cur += 1

    return (new_s1, new_s2)


def _refine_edge_by_gradient(
    grad: npt.NDArray[np.float32],
    pos: int,
    lo: int,
    hi: int,
    *,
    is_start: bool,
    limit: int,
) -> int:
    if hi <= lo:
        return pos
    band = grad[lo : hi + 1]
    if band.size == 0:
        return pos
    med = float(np.median(band))
    peak_idx = int(np.argmax(band))
    peak_val = float(band[peak_idx])
    if peak_val < 1.8 * max(med, 0.5):
        return pos
    cand = lo + peak_idx + (1 if is_start else 0)
    if is_start and cand < limit - 4:
        return cand
    if not is_start and cand > limit + 4:
        return cand
    return pos


def _tighten_glare_axis_by_brightness(
    motion_map: npt.NDArray[np.float32],
    median_frame: npt.NDArray[np.float32],
    ax1: int,
    ax2: int,
    ay1: int,
    ay2: int,
    *,
    axis: str,
    min_span_ratio: float = 0.30,
) -> tuple[int, int]:
    """Tighten an untrimmed glare-affected axis using combined motion + screen brightness."""
    ah, aw = motion_map.shape
    if axis == "x":
        sub_m = motion_map[ay1 : ay2 + 1, :]
        sub_b = median_frame[ay1 : ay2 + 1, :]
        prof_m = np.percentile(sub_m, 65, axis=0).astype(np.float32)
        prof_b = np.percentile(sub_b, 65, axis=0).astype(np.float32)
        size = aw
    else:
        sub_m = motion_map[:, ax1 : ax2 + 1]
        sub_b = median_frame[:, ax1 : ax2 + 1]
        prof_m = np.percentile(sub_m, 65, axis=1).astype(np.float32)
        prof_b = np.percentile(sub_b, 65, axis=1).astype(np.float32)
        size = ah

    m_max = max(float(np.percentile(prof_m, 95)), 1.0)
    b_min = float(np.percentile(prof_b, 5))
    b_max = max(float(np.percentile(prof_b, 95)), b_min + 1.0)
    norm_m = np.clip(prof_m / m_max, 0.0, 1.0)
    norm_b = np.clip((prof_b - b_min) / (b_max - b_min), 0.0, 1.0)
    combined = (0.65 * norm_m + 0.35 * norm_b).astype(np.float32)
    thr = min(0.72, max(0.35, _otsu_threshold_1d(combined)))
    span = _largest_contiguous_true_span(combined >= thr)
    if span is None:
        return (ax1, ax2) if axis == "x" else (ay1, ay2)
    s1, s2 = span
    if (s2 - s1 + 1) < max(4, int(round(size * float(min_span_ratio)))) or (s2 - s1 + 1) >= int(
        round(size * 0.96)
    ):
        return (ax1, ax2) if axis == "x" else (ay1, ay2)

    inside_m = float(np.mean(prof_m[s1 : s2 + 1]))
    outer_parts = []
    if s1 > 0:
        outer_parts.append(prof_m[:s1])
    if s2 < size - 1:
        outer_parts.append(prof_m[s2 + 1 :])
    if not outer_parts:
        return (ax1, ax2) if axis == "x" else (ay1, ay2)
    outer_m = float(np.mean(np.concatenate(outer_parts)))
    if inside_m / max(outer_m, 0.30) >= 1.45:
        return (s1, s2)
    return (ax1, ax2) if axis == "x" else (ay1, ay2)


def analyze_2d_screen_crop_from_frames(
    frames: Sequence[npt.NDArray[np.uint8]],
    *,
    frame_width: int,
    frame_height: int,
    min_removed_area_ratio: float = 0.04,
    min_side_trim_ratio: float = 0.02,
    min_crop_dim_ratio: float = 0.30,
    min_crop_width_ratio: float = 0.55,
    min_crop_height_ratio: float = 0.45,
    min_horizontal_aspect_ratio: float = 1.33,
    min_motion_contrast: float = 1.6,
) -> tuple[tuple[int, int, int, int] | None, dict[str, Any]]:
    """Detect `(x, y, w, h)` of the active screen plus diagnostics for skip telemetry."""
    diag: dict[str, Any] = {
        "reason": "unknown",
        "candidate_box": None,
        "contrast_ratio": 0.0,
        "removed_area_pct": 0.0,
        "active_w_ratio": 1.0,
        "active_h_ratio": 1.0,
    }
    if len(frames) < 4 or frame_width < 16 or frame_height < 16:
        diag["reason"] = "insufficient_frames"
        return (None, diag)

    ah, aw = frames[0].shape[:2]
    if ah < 8 or aw < 8:
        diag["reason"] = "invalid_frame_shape"
        return (None, diag)

    smoothed = np.stack(
        [_box_blur_5x5(f.astype(np.float32)) for f in frames if f.shape[:2] == (ah, aw)],
        axis=0,
    )
    if smoothed.shape[0] < 4:
        diag["reason"] = "invalid_frame_shape"
        return (None, diag)

    diffs = np.clip(np.abs(smoothed[1:] - smoothed[:-1]), 0.0, 90.0)
    temp_iqr = np.clip(
        np.percentile(smoothed, 85, axis=0) - np.percentile(smoothed, 15, axis=0),
        0.0,
        120.0,
    )
    motion_map = (0.6 * np.percentile(diffs, 70, axis=0) + 0.4 * temp_iqr).astype(np.float32)
    median_frame = np.median(smoothed, axis=0).astype(np.float32)
    p85_frame = np.percentile(smoothed, 85, axis=0).astype(np.float32)

    col_prof = np.percentile(motion_map, 75, axis=0).astype(np.float32)
    row_prof = np.percentile(motion_map, 75, axis=1).astype(np.float32)
    col_peak = float(np.max(col_prof))
    row_peak = float(np.max(row_prof))
    if col_peak < 2.0 or row_peak < 2.0:
        diag["reason"] = "low_peak_motion"
        return (None, diag)

    x_span = _axis_active_span(col_prof)
    y_span = _axis_active_span(row_prof)
    if x_span is None or y_span is None:
        diag["reason"] = "no_active_span"
        return (None, diag)

    ax1, ax2 = x_span
    ay1, ay2 = y_span

    refined_x = _axis_active_span(
        np.percentile(motion_map[ay1 : ay2 + 1, :], 75, axis=0).astype(np.float32)
    )
    if refined_x is not None:
        ax1, ax2 = refined_x
    refined_y = _axis_active_span(
        np.percentile(motion_map[:, ax1 : ax2 + 1], 75, axis=1).astype(np.float32)
    )
    if refined_y is not None:
        ay1, ay2 = refined_y

    is_horizontal = frame_width > frame_height
    eff_min_w_ratio = (
        max(float(min_crop_dim_ratio), float(min_crop_width_ratio))
        if is_horizontal
        else float(min_crop_dim_ratio)
    )
    eff_min_h_ratio = (
        max(float(min_crop_dim_ratio), float(min_crop_height_ratio))
        if is_horizontal
        else float(min_crop_dim_ratio)
    )

    x_trimmed = (ax2 - ax1 + 1) < int(round(aw * 0.96))
    y_trimmed = (ay2 - ay1 + 1) < int(round(ah * 0.96))
    if x_trimmed and not y_trimmed:
        ay1, ay2 = _tighten_glare_axis_by_brightness(
            motion_map,
            median_frame,
            ax1,
            ax2,
            ay1,
            ay2,
            axis="y",
            min_span_ratio=eff_min_h_ratio,
        )
    elif y_trimmed and not x_trimmed:
        ax1, ax2 = _tighten_glare_axis_by_brightness(
            motion_map,
            median_frame,
            ax1,
            ax2,
            ay1,
            ay2,
            axis="x",
            min_span_ratio=eff_min_w_ratio,
        )

    ax1, ax2 = _expand_span_by_median_frame(
        median_frame, ax1, ax2, ay1, ay2, axis="x"
    )
    ay1, ay2 = _expand_span_by_median_frame(
        median_frame, ax1, ax2, ay1, ay2, axis="y"
    )

    # Refine edges against bezel gradients in median/p85 composite within ±7% band
    bezel_ref = (0.5 * median_frame + 0.5 * p85_frame).astype(np.float32)
    band_x = max(2, int(round(aw * 0.07)))
    band_y = max(2, int(round(ah * 0.07)))
    grad_x = np.abs(np.diff(bezel_ref[ay1 : ay2 + 1, :], axis=1)).mean(axis=0).astype(np.float32)
    grad_y = np.abs(np.diff(bezel_ref[:, ax1 : ax2 + 1], axis=0)).mean(axis=1).astype(np.float32)

    if ax1 > 0:
        ax1 = _refine_edge_by_gradient(
            grad_x, ax1, max(0, ax1 - band_x), min(aw - 2, ax1 + band_x), is_start=True, limit=ax2
        )
    if ax2 < aw - 1:
        ax2 = _refine_edge_by_gradient(
            grad_x,
            ax2,
            max(ax1 + 4, ax2 - band_x),
            min(aw - 2, ax2 + band_x),
            is_start=False,
            limit=ax1,
        )
    if ay1 > 0:
        ay1 = _refine_edge_by_gradient(
            grad_y, ay1, max(0, ay1 - band_y), min(ah - 2, ay1 + band_y), is_start=True, limit=ay2
        )
    if ay2 < ah - 1:
        ay2 = _refine_edge_by_gradient(
            grad_y,
            ay2,
            max(ay1 + 4, ay2 - band_y),
            min(ah - 2, ay2 + band_y),
            is_start=False,
            limit=ay1,
        )

    if (ax2 - ax1 + 1) < 4 or (ay2 - ay1 + 1) < 4:
        diag["reason"] = "crop_too_small"
        return (None, diag)

    scale_x = float(frame_width) / float(aw)
    scale_y = float(frame_height) / float(ah)
    x = int(round(ax1 * scale_x))
    y = int(round(ay1 * scale_y))
    x2 = int(round((ax2 + 1) * scale_x))
    y2 = int(round((ay2 + 1) * scale_y))
    w = max(16, x2 - x)
    h = max(16, y2 - y)

    x = max(0, min(x, frame_width - 16))
    y = max(0, min(y, frame_height - 16))
    w = min(w, frame_width - x)
    h = min(h, frame_height - y)

    # Even codec alignment for h264_nvenc / libx264 (yuv420p)
    x = x - (x % 2)
    y = y - (y % 2)
    w = max(16, w - (w % 2))
    h = max(16, h - (h % 2))
    if x + w > frame_width:
        w = max(16, (frame_width - x) - ((frame_width - x) % 2))
    if y + h > frame_height:
        h = max(16, (frame_height - y) - ((frame_height - y) % 2))

    kept_area_ratio = float(w * h) / float(frame_width * frame_height)
    active_w_ratio = round(float(w) / float(frame_width), 4)
    active_h_ratio = round(float(h) / float(frame_height), 4)
    removed_area_pct = round((1.0 - kept_area_ratio) * 100.0, 2)
    crop_aspect = round(float(w) / float(h), 4)

    inside_mask = np.zeros((ah, aw), dtype=bool)
    inside_mask[ay1 : ay2 + 1, ax1 : ax2 + 1] = True
    inside_mean = float(np.mean(motion_map[inside_mask]))
    inside_med = float(np.median(motion_map[inside_mask]))
    outside_pixels = motion_map[~inside_mask]
    contrast_ratio = 0.0
    if outside_pixels.size > 0:
        out_mean = float(np.mean(outside_pixels))
        out_med = float(np.median(outside_pixels))
        mean_contrast = inside_mean / max(out_mean, 0.30)
        med_contrast = inside_med / max(out_med, 0.30)
        contrast_ratio = round(max(mean_contrast, med_contrast), 3)

    diag.update(
        {
            "candidate_box": {"x": x, "y": y, "w": w, "h": h},
            "contrast_ratio": contrast_ratio,
            "removed_area_pct": removed_area_pct,
            "active_w_ratio": active_w_ratio,
            "active_h_ratio": active_h_ratio,
            "crop_aspect": crop_aspect,
        }
    )

    if x == 0 and y == 0 and w >= frame_width and h >= frame_height:
        diag["reason"] = "full_frame_active"
        return (None, diag)
    if (1.0 - kept_area_ratio) < float(min_removed_area_ratio):
        diag["reason"] = "removed_area_too_small"
        return (None, diag)
    if is_horizontal and (float(w) / float(h)) < float(min_horizontal_aspect_ratio):
        diag["reason"] = "invalid_aspect_ratio"
        return (None, diag)
    if (
        float(w) < float(frame_width) * eff_min_w_ratio
        or float(h) < float(frame_height) * eff_min_h_ratio
    ):
        diag["reason"] = "crop_too_small"
        return (None, diag)

    horiz_trim = 1.0 - (float(w) / float(frame_width))
    vert_trim = 1.0 - (float(h) / float(frame_height))
    if max(horiz_trim, vert_trim) < float(min_side_trim_ratio):
        diag["reason"] = "side_trim_too_small"
        return (None, diag)

    if outside_pixels.size > 0 and contrast_ratio < float(min_motion_contrast):
        diag["reason"] = "low_motion_contrast"
        return (None, diag)

    diag["reason"] = "ok"
    return ((x, y, w, h), diag)


def compute_2d_screen_crop_from_frames(
    frames: Sequence[npt.NDArray[np.uint8]],
    *,
    frame_width: int,
    frame_height: int,
    min_removed_area_ratio: float = 0.04,
    min_side_trim_ratio: float = 0.02,
    min_crop_dim_ratio: float = 0.30,
    min_crop_width_ratio: float = 0.55,
    min_crop_height_ratio: float = 0.45,
    min_horizontal_aspect_ratio: float = 1.33,
    min_motion_contrast: float = 1.6,
) -> tuple[int, int, int, int] | None:
    """Detect `(x, y, w, h)` of the active playback screen from grayscale video frames."""
    box, _diag = analyze_2d_screen_crop_from_frames(
        frames,
        frame_width=frame_width,
        frame_height=frame_height,
        min_removed_area_ratio=min_removed_area_ratio,
        min_side_trim_ratio=min_side_trim_ratio,
        min_crop_dim_ratio=min_crop_dim_ratio,
        min_crop_width_ratio=min_crop_width_ratio,
        min_crop_height_ratio=min_crop_height_ratio,
        min_horizontal_aspect_ratio=min_horizontal_aspect_ratio,
        min_motion_contrast=min_motion_contrast,
    )
    return box


def _probe_video_dimensions(ffmpeg_bin: str, input_video: Path) -> tuple[int, int] | None:
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is not None:
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height",
                    "-of",
                    "json",
                    str(input_video),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
                timeout=10,
            )
            data = json.loads(proc.stdout or "{}")
            streams = data.get("streams") or []
            if streams and isinstance(streams[0], dict):
                w = int(streams[0].get("width") or 0)
                h = int(streams[0].get("height") or 0)
                if w > 0 and h > 0:
                    return (w, h)
        except Exception:
            pass
    del ffmpeg_bin
    return None


def detect_screen_crop_2d_with_diagnostics(
    ffmpeg_bin: str,
    input_video: Path,
    duration_sec: float,
    *,
    frame_width: int | None = None,
    frame_height: int | None = None,
    num_samples: int = 24,
    analysis_max_width: int = 320,
) -> tuple[str | None, dict[str, int] | None, dict[str, Any]]:
    """Detect 2D `(x, y, w, h)` screen crop plus skip diagnostics."""
    diag: dict[str, Any] = {
        "reason": "frame_decode_insufficient",
        "candidate_box": None,
        "contrast_ratio": 0.0,
        "removed_area_pct": 0.0,
        "active_w_ratio": 1.0,
        "active_h_ratio": 1.0,
    }
    fw, fh = frame_width, frame_height
    if fw is None or fh is None or fw <= 0 or fh <= 0:
        probed = _probe_video_dimensions(ffmpeg_bin, input_video)
        if probed is not None:
            fw, fh = probed

    frames: list[npt.NDArray[np.uint8]] = []
    if fw is not None and fh is not None and fw >= 16 and fh >= 16:
        aw = min(int(analysis_max_width), fw)
        aw = max(16, aw - (aw % 2))
        ah = max(16, int(round(fh * (float(aw) / float(fw)))))
        ah = max(16, ah - (ah % 2))

        eff_dur = max(0.0, float(duration_sec))
        start_t = eff_dur * 0.05 if eff_dur > 2.0 else 0.0
        end_t = eff_dur * 0.95 if eff_dur > 2.0 else max(0.5, eff_dur)
        count = max(4, int(num_samples))
        if eff_dur > 0.5:
            fps_sample = float(count) / max(0.5, end_t - start_t)
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{start_t:.3f}",
                "-t",
                f"{max(0.5, end_t - start_t):.3f}",
                "-i",
                str(input_video),
                "-vf",
                f"fps={fps_sample:.4f},scale={aw}:{ah}",
                "-frames:v",
                str(count),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "pipe:1",
            ]
        else:
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(input_video),
                "-vf",
                f"scale={aw}:{ah}",
                "-frames:v",
                str(count),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "pipe:1",
            ]
        try:
            proc = subprocess.run(cmd, capture_output=True, check=False, timeout=45)
            raw_bytes = getattr(proc, "stdout", b"") or b""
            if isinstance(raw_bytes, (bytes, bytearray)) and len(raw_bytes) >= aw * ah * 4:
                frame_bytes = aw * ah
                n_frames = len(raw_bytes) // frame_bytes
                for f_idx in range(n_frames):
                    chunk = raw_bytes[f_idx * frame_bytes : (f_idx + 1) * frame_bytes]
                    arr = np.frombuffer(chunk, dtype=np.uint8).reshape((ah, aw))
                    frames.append(arr)
        except Exception:
            frames = []

        if len(frames) >= 4:
            box, frame_diag = analyze_2d_screen_crop_from_frames(
                frames, frame_width=fw, frame_height=fh
            )
            if box is None:
                return (None, None, frame_diag)
            bx, by, bw, bh = box
            return (
                f"crop={bw}:{bh}:{bx}:{by}",
                {"x": bx, "y": by, "w": bw, "h": bh},
                frame_diag,
            )

    # Fallback when raw frame decoding is unavailable (e.g. legacy mock tests)
    mvedges_expr = detect_screen_crop_mvedges(
        ffmpeg_bin,
        input_video,
        duration_sec,
        frame_width=fw,
        frame_height=fh,
    )
    if mvedges_expr:
        m = _CROP_RE.search(mvedges_expr)
        if m:
            bw, bh, bx, by = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            box_dict = {"x": bx, "y": by, "w": bw, "h": bh}
            diag["reason"] = "ok_mvedges"
            diag["candidate_box"] = box_dict
            return (mvedges_expr, box_dict, diag)
    return (None, None, diag)


def detect_screen_crop_2d(
    ffmpeg_bin: str,
    input_video: Path,
    duration_sec: float,
    *,
    frame_width: int | None = None,
    frame_height: int | None = None,
    num_samples: int = 24,
    analysis_max_width: int = 320,
) -> tuple[str | None, dict[str, int] | None]:
    """Detect 2D `(x, y, w, h)` screen crop via multi-frame motion/edge analysis."""
    expr, box, _diag = detect_screen_crop_2d_with_diagnostics(
        ffmpeg_bin,
        input_video,
        duration_sec,
        frame_width=frame_width,
        frame_height=frame_height,
        num_samples=num_samples,
        analysis_max_width=analysis_max_width,
    )
    return (expr, box)


def _run_video_clean(
    ffmpeg_bin: str,
    input_video: Path,
    output_video: Path,
    stage_dir: Path,
    *,
    enable_denoise: bool,
    enable_stabilize: bool,
    crop_filter: str | None = None,
) -> bool:
    """Run optional `crop` -> `vidstab` / `hqdn3d`, returning `used_nvenc`."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    output_video.parent.mkdir(parents=True, exist_ok=True)
    src_abs = input_video.resolve()
    dst_abs = output_video.resolve()
    encode_args, used_nvenc = _video_encode_args(ffmpeg_bin)

    if enable_stabilize:
        detect_filters: list[str] = []
        if crop_filter:
            detect_filters.append(crop_filter)
        detect_filters.append("vidstabdetect=shakiness=5:accuracy=15:result=transforms.trf")

        # Windows-safe: run inside stage_dir with relative `transforms.trf` so FFmpeg
        # never chokes on Windows drive-letter colons in filter arguments.
        _run_ffmpeg(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(src_abs),
                "-vf",
                ",".join(detect_filters),
                "-f",
                "null",
                "-",
            ],
            cwd=stage_dir,
        )
        transform_filters: list[str] = []
        if crop_filter:
            transform_filters.append(crop_filter)
        transform_filters.append("vidstabtransform=input=transforms.trf:smoothing=10:zoom=1")
        if enable_denoise:
            transform_filters.append("hqdn3d=1.5:1.5:6:6")
        return _run_video_encode(
            ffmpeg_bin,
            src_abs,
            dst_abs,
            ",".join(transform_filters),
            encode_args=encode_args,
            used_nvenc=used_nvenc,
            cwd=stage_dir,
        )

    filters_1pass: list[str] = []
    if crop_filter:
        filters_1pass.append(crop_filter)
    if enable_denoise:
        filters_1pass.append("hqdn3d=1.5:1.5:6:6")
    vf = ",".join(filters_1pass) if filters_1pass else "hqdn3d=1.5:1.5:6:6"
    return _run_video_encode(
        ffmpeg_bin,
        src_abs,
        dst_abs,
        vf,
        encode_args=encode_args,
        used_nvenc=used_nvenc,
    )


def _run_mkv_mux(
    ffmpeg_bin: str,
    *,
    video_source: Path,
    original_audio_source: Path,
    has_original_audio: bool,
    cleaned_original_source: Path | None = None,
    ru_dub_mixed_wav: Path | None,
    ass_path: Path | None,
    srt_path: Path | None,
    output_mkv: Path,
    source_language: str = "en",
    target_language: str = "ru",
) -> None:
    tgt_iso2 = _iso639_1_to_2(target_language, default="rus")
    src_iso2 = _iso639_1_to_2(source_language, default="eng")
    cmd: list[str] = [ffmpeg_bin, "-y", "-i", str(video_source)]
    maps: list[str] = ["-map", "0:v:0"]
    codec_meta: list[str] = ["-c:v", "copy"]

    next_input_idx = 1
    audio_out_idx = 0

    if ru_dub_mixed_wav is not None:
        ru_input_idx = next_input_idx
        next_input_idx += 1
        cmd.extend(["-i", str(ru_dub_mixed_wav)])
        maps.extend(["-map", f"{ru_input_idx}:a:0"])
        dub_title = "Russian Dub" if tgt_iso2 == "rus" else f"Dub ({tgt_iso2})"
        codec_meta.extend(
            [
                f"-c:a:{audio_out_idx}",
                "aac",
                f"-b:a:{audio_out_idx}",
                "192k",
                f"-metadata:s:a:{audio_out_idx}",
                f"language={tgt_iso2}",
                f"-metadata:s:a:{audio_out_idx}",
                f"title={dub_title}",
                f"-disposition:a:{audio_out_idx}",
                "default",
            ]
        )
        audio_out_idx += 1

    if cleaned_original_source is not None:
        cleaned_input_idx = next_input_idx
        next_input_idx += 1
        cmd.extend(["-i", str(cleaned_original_source)])
        maps.extend(["-map", f"{cleaned_input_idx}:a:0"])
        cleaned_disp = "0" if ru_dub_mixed_wav is not None else "default"
        codec_meta.extend(
            [
                f"-c:a:{audio_out_idx}",
                "aac",
                f"-b:a:{audio_out_idx}",
                "192k",
                f"-metadata:s:a:{audio_out_idx}",
                f"language={src_iso2}",
                f"-metadata:s:a:{audio_out_idx}",
                "title=Original Audio (Cleaned)",
                f"-disposition:a:{audio_out_idx}",
                cleaned_disp,
            ]
        )
        audio_out_idx += 1

    if has_original_audio:
        if original_audio_source.resolve() == video_source.resolve():
            orig_input_idx = 0
        else:
            orig_input_idx = next_input_idx
            next_input_idx += 1
            cmd.extend(["-i", str(original_audio_source)])
        maps.extend(["-map", f"{orig_input_idx}:a:0"])
        has_other_audio = ru_dub_mixed_wav is not None or cleaned_original_source is not None
        orig_disp = "0" if has_other_audio else "default"
        codec_meta.extend(
            [
                f"-c:a:{audio_out_idx}",
                "copy",
                f"-metadata:s:a:{audio_out_idx}",
                f"language={src_iso2}",
                f"-metadata:s:a:{audio_out_idx}",
                "title=Original Audio",
                f"-disposition:a:{audio_out_idx}",
                orig_disp,
            ]
        )
        audio_out_idx += 1

    sub_out_idx = 0
    sub_base_title = "Russian Subtitles" if tgt_iso2 == "rus" else f"Subtitles ({tgt_iso2})"
    for sub_file, sub_title in (
        (ass_path, sub_base_title),
        (srt_path, f"{sub_base_title} (SRT)"),
    ):
        if sub_file is None:
            continue
        sub_input_idx = next_input_idx
        next_input_idx += 1
        cmd.extend(["-i", str(sub_file)])
        maps.extend(["-map", f"{sub_input_idx}:s:0"])
        sub_disp = "default" if sub_out_idx == 0 else "0"
        codec_meta.extend(
            [
                f"-c:s:{sub_out_idx}",
                "copy",
                f"-metadata:s:s:{sub_out_idx}",
                f"language={tgt_iso2}",
                f"-metadata:s:s:{sub_out_idx}",
                f"title={sub_title}",
                f"-disposition:s:{sub_out_idx}",
                sub_disp,
            ]
        )
        sub_out_idx += 1

    output_mkv.parent.mkdir(parents=True, exist_ok=True)
    cmd.extend(maps)
    cmd.extend(codec_meta)
    cmd.append(str(output_mkv))
    _run_ffmpeg(cmd)


def run_s06_mix_video(
    job_cfg: PipelineJobConfig,
    job_dir: Path,
    probe: MediaProbeResult | None,
    stems: AudioStemsResult | None,
    state: StateStore,
    logger: BlindLogger,
) -> MixVideoResult:
    """Run S06 M&E sidechain ducking, optional video cleanup, and final MKV mux."""
    stage = PipelineStage.MIX_VIDEO.value
    stage_dir = job_dir / stage
    summary_path = stage_dir / "summary.json"
    output_mkv_rel = "output_final.mkv"
    output_mkv_path = job_dir / output_mkv_rel

    if state.is_done(stage) and output_mkv_path.exists() and summary_path.exists():
        logger.log_event("stage_skipped", stage=stage)
        return MixVideoResult.model_validate_json(summary_path.read_text(encoding="utf-8"))

    input_video = Path(job_cfg.input_video)
    if not input_video.exists():
        missing_video_exc = FileNotFoundError("Input video file does not exist for S06")
        _raise_stage_error(
            missing_video_exc,
            blind_mode=job_cfg.blind_mode,
            stage=stage,
            error_code="input_video_missing",
            state=state,
            logger=logger,
        )

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        missing_ffmpeg_exc = RuntimeError("ffmpeg not found in PATH")
        _raise_stage_error(
            missing_ffmpeg_exc,
            blind_mode=job_cfg.blind_mode,
            stage=stage,
            error_code="ffmpeg_missing",
            state=state,
            logger=logger,
        )

    logger.log_stage_start(stage)
    t0 = time.monotonic()

    # Substep 1: Audio ducking (Mode 2 when ru_dub_track.wav is present)
    ru_dub_path = job_dir / "ru_dub_track.wav"
    has_ru_dub = bool(job_cfg.enable_tts_dub and ru_dub_path.exists())
    ru_mixed_rel = "ru_dub_mixed.wav" if has_ru_dub else None
    ru_mixed_path = (job_dir / ru_mixed_rel) if ru_mixed_rel is not None else None

    if has_ru_dub and ru_mixed_path is not None and ru_mixed_rel is not None:
        if state.is_done(stage, "audio_duck") and ru_mixed_path.exists():
            logger.log_chunk_progress(stage, 1, 3)
        else:
            try:
                me_wav = _resolve_me_background_wav(job_dir, probe, stems, state)
                if not job_cfg.mix_orig_vocals and me_wav.name == "source_audio.wav":
                    logger.log_warning("me_stem_missing_source_audio_fallback", stage=stage)
                orig_vocals_wav: Path | None = None
                orig_vocals_masked = False
                if job_cfg.mix_orig_vocals:
                    orig_vocals_wav = _resolve_original_vocals_wav(
                        job_dir,
                        stems,
                        state,
                        exclude_path=me_wav,
                    )
                    if orig_vocals_wav is not None:
                        duck_windows = build_dialogue_duck_windows(job_dir)
                        if duck_windows:
                            masked_target = stage_dir / "orig_vocals_ducked.wav"
                            orig_vocals_wav = apply_dialogue_duck_mask_wav(
                                orig_vocals_wav,
                                masked_target,
                                duck_windows,
                            )
                            orig_vocals_masked = orig_vocals_wav == masked_target
                _run_audio_duck(
                    ffmpeg_bin,
                    me_wav,
                    ru_dub_path,
                    ru_mixed_path,
                    orig_vocals_wav=orig_vocals_wav,
                    orig_vocals_masked=orig_vocals_masked,
                )
                state.save_artifact(stage, "ru_dub_mixed_wav", ru_mixed_rel)
                state.mark_done(
                    stage,
                    chunk_id="audio_duck",
                    meta={"mix_orig_vocals": job_cfg.mix_orig_vocals},
                )
                logger.log_chunk_progress(stage, 1, 3)
            except Exception as exc:
                _raise_stage_error(
                    exc,
                    blind_mode=job_cfg.blind_mode,
                    stage=stage,
                    error_code="audio_duck_failed",
                    state=state,
                    logger=logger,
                    chunk_id="audio_duck",
                )

    # Substep 1b: Optional cleaned original audio (vocals_clean + me_stem or no_crowd)
    cleaned_original_source: Path | None = None
    original_cleaned_rel: str | None = None
    if job_cfg.enable_audio_cleanup:
        vocals_clean_wav, me_clean_wav, no_crowd_wav = _resolve_cleaned_original_stems(
            job_dir, stems, state
        )
        if vocals_clean_wav is not None and me_clean_wav is not None:
            original_cleaned_rel = "original_cleaned.wav"
            original_cleaned_path = job_dir / original_cleaned_rel
            if state.is_done(stage, "original_clean") and original_cleaned_path.exists():
                cleaned_original_source = original_cleaned_path
            else:
                try:
                    _run_clean_original_mix(
                        ffmpeg_bin,
                        vocals_clean_wav,
                        me_clean_wav,
                        original_cleaned_path,
                    )
                    state.save_artifact(stage, "original_cleaned_wav", original_cleaned_rel)
                    state.mark_done(stage, chunk_id="original_clean")
                    cleaned_original_source = original_cleaned_path
                except Exception as exc:
                    _raise_stage_error(
                        exc,
                        blind_mode=job_cfg.blind_mode,
                        stage=stage,
                        error_code="original_clean_failed",
                        state=state,
                        logger=logger,
                        chunk_id="original_clean",
                    )
        elif no_crowd_wav is not None:
            cleaned_original_source = no_crowd_wav
            try:
                original_cleaned_rel = (
                    no_crowd_wav.resolve().relative_to(job_dir.resolve()).as_posix()
                )
            except ValueError:
                original_cleaned_rel = None

    has_cleaned_original_audio = cleaned_original_source is not None

    # Substep 2: Optional auto-crop / video cleanup / stabilization
    crop_filter: str | None = None
    auto_crop_box: dict[str, int] | None = None
    if job_cfg.enable_auto_crop_screen and not (
        state.is_done(stage, "video_clean") and (job_dir / "video_cleaned.mkv").exists()
    ):
        try:
            dur_sec = probe.duration_sec if probe is not None else 0.0
            fw = probe.video.width if (probe is not None and probe.video is not None) else None
            fh = probe.video.height if (probe is not None and probe.video is not None) else None
            crop_filter, auto_crop_box, crop_diag = detect_screen_crop_2d_with_diagnostics(
                ffmpeg_bin,
                input_video,
                dur_sec,
                frame_width=fw,
                frame_height=fh,
            )
            if auto_crop_box is not None:
                crop_log_metrics = dict(auto_crop_box)
                if fw is not None and fh is not None:
                    crop_log_metrics["orig_w"] = fw
                    crop_log_metrics["orig_h"] = fh
                logger.log_event("auto_crop_detected", stage=stage, metrics=crop_log_metrics)
            else:
                logger.log_event(
                    "auto_crop_skipped",
                    stage=stage,
                    metrics={
                        "reason": crop_diag.get("reason", "unknown"),
                        "candidate_box": crop_diag.get("candidate_box"),
                        "contrast_ratio": float(crop_diag.get("contrast_ratio", 0.0)),
                        "removed_area_pct": float(crop_diag.get("removed_area_pct", 0.0)),
                        "active_w_ratio": float(crop_diag.get("active_w_ratio", 1.0)),
                        "active_h_ratio": float(crop_diag.get("active_h_ratio", 1.0)),
                    },
                )
        except Exception as exc:
            _raise_stage_error(
                exc,
                blind_mode=job_cfg.blind_mode,
                stage=stage,
                error_code="auto_crop_failed",
                state=state,
                logger=logger,
                chunk_id="video_clean",
            )

    should_clean_video = bool(
        job_cfg.enable_video_cleanup
        or job_cfg.enable_video_stabilize
        or crop_filter is not None
        or (
            job_cfg.enable_auto_crop_screen
            and state.is_done(stage, "video_clean")
            and (job_dir / "video_cleaned.mkv").exists()
        )
    )
    video_cleaned_rel = "video_cleaned.mkv" if should_clean_video else None
    video_cleaned_path = (job_dir / video_cleaned_rel) if video_cleaned_rel is not None else None
    video_clean_meta = stage_dir / "video_clean.meta.json"
    used_nvenc = False

    if should_clean_video and video_cleaned_path is not None and video_cleaned_rel is not None:
        if state.is_done(stage, "video_clean") and video_cleaned_path.exists():
            if video_clean_meta.exists():
                meta = json.loads(video_clean_meta.read_text(encoding="utf-8"))
                used_nvenc = bool(meta.get("used_nvenc", False))
                if isinstance(meta.get("auto_crop_box"), dict):
                    auto_crop_box = meta["auto_crop_box"]
            logger.log_chunk_progress(stage, 2, 3)
        else:
            try:
                used_nvenc = _run_video_clean(
                    ffmpeg_bin,
                    input_video,
                    video_cleaned_path,
                    stage_dir,
                    enable_denoise=job_cfg.enable_video_cleanup,
                    enable_stabilize=job_cfg.enable_video_stabilize,
                    crop_filter=crop_filter,
                )
                _atomic_write_text(
                    video_clean_meta,
                    json.dumps(
                        {
                            "used_nvenc": used_nvenc,
                            "crop_applied": crop_filter is not None,
                            "auto_crop_box": auto_crop_box,
                        },
                        sort_keys=True,
                    )
                    + "\n",
                )
                state.save_artifact(stage, "video_cleaned_mkv", video_cleaned_rel)
                state.mark_done(
                    stage,
                    chunk_id="video_clean",
                    meta={"used_nvenc": used_nvenc, "crop_applied": crop_filter is not None},
                )
                logger.log_chunk_progress(stage, 2, 3)
            except Exception as exc:
                _raise_stage_error(
                    exc,
                    blind_mode=job_cfg.blind_mode,
                    stage=stage,
                    error_code="video_clean_failed",
                    state=state,
                    logger=logger,
                    chunk_id="video_clean",
                )

    # Substep 3: Final MKV mux (Mode 1 or Mode 2)
    ass_path = job_dir / "ru_subtitles.ass"
    srt_path = job_dir / "ru_subtitles.srt"
    has_ass = ass_path.exists()
    has_srt = srt_path.exists()
    if (
        has_ru_dub
        and (has_ass or has_srt)
        and not (state.is_done(stage, "mkv_mux") and output_mkv_path.exists())
    ):
        resync_subtitles_to_dub_timeline(job_cfg, job_dir, state=state, logger=logger)
        has_ass = ass_path.exists()
        has_srt = srt_path.exists()
    has_original_audio = probe is None or bool(probe.audio_streams)
    video_source = (
        video_cleaned_path
        if (should_clean_video and video_cleaned_path is not None)
        else input_video
    )

    if state.is_done(stage, "mkv_mux") and output_mkv_path.exists():
        logger.log_chunk_progress(stage, 3, 3)
    else:
        try:
            _run_mkv_mux(
                ffmpeg_bin,
                video_source=video_source,
                original_audio_source=input_video,
                has_original_audio=has_original_audio,
                cleaned_original_source=cleaned_original_source,
                ru_dub_mixed_wav=ru_mixed_path if has_ru_dub else None,
                ass_path=ass_path if has_ass else None,
                srt_path=srt_path if has_srt else None,
                output_mkv=output_mkv_path,
                source_language=job_cfg.source_language,
                target_language=job_cfg.target_language,
            )
            state.save_artifact(stage, "output_final_mkv", output_mkv_rel)
            state.mark_done(stage, chunk_id="mkv_mux")
            logger.log_chunk_progress(stage, 3, 3)
        except Exception as exc:
            _raise_stage_error(
                exc,
                blind_mode=job_cfg.blind_mode,
                stage=stage,
                error_code="mkv_mux_failed",
                state=state,
                logger=logger,
                chunk_id="mkv_mux",
            )

    result = MixVideoResult(
        ru_dub_mixed_wav=ru_mixed_rel,
        original_cleaned_wav=original_cleaned_rel,
        video_cleaned_mkv=video_cleaned_rel,
        output_final_mkv=output_mkv_rel,
        has_ru_dub=has_ru_dub,
        has_cleaned_original_audio=has_cleaned_original_audio,
        has_original_audio=has_original_audio,
        has_ass_subtitles=has_ass,
        has_srt_subtitles=has_srt,
        video_cleaned=should_clean_video,
        used_nvenc=used_nvenc,
        auto_crop_applied=auto_crop_box is not None,
        auto_crop_box=auto_crop_box,
    )
    _atomic_write_text(summary_path, result.model_dump_json(indent=2) + "\n")

    if auto_crop_box is not None:
        logger.update_health(auto_crop_box=auto_crop_box)

    elapsed = time.monotonic() - t0
    s06_metrics: dict[str, Any] = {
        "has_ru_dub": has_ru_dub,
        "has_cleaned_original_audio": has_cleaned_original_audio,
        "has_original_audio": has_original_audio,
        "has_ass_subtitles": has_ass,
        "has_srt_subtitles": has_srt,
        "video_cleaned": should_clean_video,
        "used_nvenc": used_nvenc,
        "auto_crop_applied": auto_crop_box is not None,
    }
    if auto_crop_box is not None:
        s06_metrics["auto_crop_box"] = auto_crop_box
    state.mark_done(stage, duration_sec=elapsed, metrics=s06_metrics)
    logger.log_stage_end(
        stage,
        duration_sec=elapsed,
        status="done",
        metrics=s06_metrics,
    )
    return result
