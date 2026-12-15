"""Russian accentizer and TTS providers for Stage S05."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import inspect
import io
import os
import re
import tempfile
import wave
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np

from cine_pipeline.http_client import is_loopback_url, make_http_client
from cine_pipeline.providers.asr import _is_cuda_available, _release_gpu_memory
from cine_pipeline.providers.base import (
    BaseProvider,
    ProviderError,
    ProviderNotAvailableError,
    force_soundfile_torchaudio_load,
    patch_torchaudio_soundfile_fallback,
)
from cine_pipeline.schemas import ProviderMode

DEFAULT_F5_REPO_ID = "Andreevai/f5-tts-russian-emotional"
LEGACY_F5_REPO_ID = "Misha24-10/F5-TTS_RUSSIAN"
DEFAULT_F5_CKPT_SUBPATH = "model.safetensors"
DEFAULT_F5_VOCAB_SUBPATH = "vocab.txt"
MAX_F5_REF_DURATION_SEC = 10.5
F5_REF_SILENCE_TAIL_SEC = 0.6

F5_TTS_KNOWN_REPOS: dict[str, tuple[str, str, str]] = {
    DEFAULT_F5_REPO_ID: ("F5TTS_v1_Base", "model.safetensors", "vocab.txt"),
    LEGACY_F5_REPO_ID: (
        "F5TTS_v1_Base",
        "F5TTS_v1_Base_v2/model_last_inference.safetensors",
        "F5TTS_v1_Base/vocab.txt",
    ),
}


def resolve_f5_hf_subpaths(
    model_name: str,
    extra_params: Mapping[str, Any] | None = None,
) -> tuple[str, str, str]:
    """Return `(model_arch, ckpt_subpath, vocab_subpath)` for an F5-TTS HuggingFace repo."""
    params = extra_params or {}
    clean_repo = (model_name or DEFAULT_F5_REPO_ID).strip()
    default_arch, default_ckpt, default_vocab = F5_TTS_KNOWN_REPOS.get(
        clean_repo,
        ("F5TTS_v1_Base", DEFAULT_F5_CKPT_SUBPATH, DEFAULT_F5_VOCAB_SUBPATH),
    )
    model_arch = str(params.get("model_arch", default_arch))
    ckpt_subpath = str(params.get("ckpt_subpath", default_ckpt)).lstrip("/")
    vocab_subpath = str(params.get("vocab_subpath", default_vocab)).lstrip("/")
    return (model_arch, ckpt_subpath, vocab_subpath)


def prepare_f5_reference_wav(
    ref_wav_path: Path,
    dst_wav_path: Path,
    *,
    max_duration_sec: float = MAX_F5_REF_DURATION_SEC,
    silence_tail_sec: float = F5_REF_SILENCE_TAIL_SEC,
    fade_out_ms: float = 20.0,
    target_rms: float = 0.10,
    min_normalize_rms: float = 0.06,
    noise_floor_rms: float = 1e-4,
    peak_ceiling: float = 0.90,
) -> tuple[Path, bool]:
    """Trim *ref_wav_path* to `<= max_duration_sec`, normalize quiet speech, and append silence.

    Returns `(prepared_wav_path, was_trimmed)`. If *ref_wav_path* cannot be decoded as PCM/WAV
    (e.g. minimal mock stub in unit tests), returns `(ref_wav_path, False)`.
    """
    samples: np.ndarray | None = None
    sample_rate = 0
    try:
        sf_mod = importlib.import_module("soundfile")
        data, sr = sf_mod.read(str(ref_wav_path), dtype="float32", always_2d=True)
        arr = np.asarray(data, dtype=np.float32)
        samples = arr.mean(axis=1) if arr.shape[1] > 1 else arr[:, 0]
        sample_rate = int(sr)
    except Exception:
        samples = None

    if samples is None:
        try:
            with wave.open(str(ref_wav_path), "rb") as wf:
                nchannels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                sample_rate = int(wf.getframerate())
                nframes = wf.getnframes()
                raw = wf.readframes(nframes)
            if sample_rate <= 0 or nchannels <= 0:
                return (ref_wav_path, False)
            if nframes == 0 or not raw:
                samples = np.zeros(0, dtype=np.float32)
            elif sampwidth == 1:
                samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            elif sampwidth == 2:
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 4:
                samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                return (ref_wav_path, False)
            if nchannels > 1 and samples.size > 0:
                samples = samples.reshape(-1, nchannels).mean(axis=1)
        except Exception:
            return (ref_wav_path, False)

    if sample_rate <= 0:
        return (ref_wav_path, False)

    max_frames = max(1, int(round(max_duration_sec * float(sample_rate))))
    was_trimmed = int(samples.size) > max_frames
    if was_trimmed:
        samples = samples[:max_frames]

    if samples.size > 0:
        frame_samples = max(1, int(round(0.02 * float(sample_rate))))
        num_frames = samples.size // frame_samples
        if num_frames >= 2:
            frames = samples[: num_frames * frame_samples].reshape(num_frames, frame_samples)
            frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
            p90 = float(np.percentile(frame_rms, 90))
            active_rms = frame_rms[frame_rms >= max(noise_floor_rms, p90 * 0.15)]
            speech_rms = (
                float(np.mean(active_rms))
                if active_rms.size > 0
                else float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
            )
        else:
            speech_rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        peak = float(np.max(np.abs(samples)))
        if noise_floor_rms < speech_rms < min_normalize_rms and peak > 0.0:
            gain = min(target_rms / speech_rms, peak_ceiling / peak)
            samples = np.clip(samples * gain, -peak_ceiling, peak_ceiling).astype(
                np.float32, copy=False
            )

    if samples.size > 0 and fade_out_ms > 0.0:
        fade_samples = min(
            samples.size // 4,
            max(1, int(round((float(fade_out_ms) / 1000.0) * float(sample_rate)))),
        )
        if fade_samples > 1:
            ramp = (
                0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, num=fade_samples, dtype=np.float32)))
            ).astype(np.float32)
            samples = samples.copy()
            samples[-fade_samples:] *= ramp

    tail_frames = max(0, int(round(silence_tail_sec * float(sample_rate))))
    if tail_frames > 0:
        silence = np.zeros(tail_frames, dtype=np.float32)
        samples = np.concatenate((samples, silence)).astype(np.float32, copy=False)

    _write_pcm16_wav(dst_wav_path, samples, sample_rate)
    return (dst_wav_path, was_trimmed)


def check_reference_tail_integrity(
    ref_wav_path: Path,
    *,
    max_duration_sec: float = MAX_F5_REF_DURATION_SEC,
    max_tail_ratio: float = 0.35,
    tail_window_ms: float = 50.0,
) -> list[str]:
    """Validate that a voice-bank reference WAV fits duration limits and ends cleanly."""
    if not ref_wav_path.is_file():
        return ["missing_wav"]
    try:
        with wave.open(str(ref_wav_path), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = int(wf.getframerate())
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
    except Exception:
        return ["unreadable_wav"]

    if sample_rate <= 0 or nchannels <= 0 or nframes <= 0:
        return ["empty_wav"]

    if sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return ["unsupported_sampwidth"]

    if nchannels > 1 and samples.size > 0:
        samples = samples.reshape(-1, nchannels).mean(axis=1)

    issues: list[str] = []
    dur_sec = float(samples.size) / float(sample_rate)
    if dur_sec <= 0.5:
        issues.append("too_short")
    if dur_sec > max_duration_sec:
        issues.append("exceeds_max_duration")

    frame_samples = max(1, int(round(0.02 * float(sample_rate))))
    num_frames = samples.size // frame_samples
    if num_frames >= 2:
        frames = samples[: num_frames * frame_samples].reshape(num_frames, frame_samples)
        frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        p90 = float(np.percentile(frame_rms, 90))
        active = frame_rms[frame_rms >= max(1e-4, p90 * 0.15)]
        speech_rms = float(np.mean(active)) if active.size > 0 else float(np.mean(frame_rms))
    else:
        speech_rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))

    if speech_rms <= 1e-4:
        issues.append("silent_reference")
        return issues

    tail_samples = min(
        samples.size, max(1, int(round((float(tail_window_ms) / 1000.0) * float(sample_rate))))
    )
    tail_rms = float(np.sqrt(np.mean(np.square(samples[-tail_samples:], dtype=np.float64))))
    if (tail_rms / speech_rms) >= max_tail_ratio:
        issues.append("abrupt_tail_cut")

    return issues


def _measure_effective_speech_duration_sec(
    wav_path: Path,
    *,
    silence_dbfs: float = -42.0,
) -> float | None:
    """Measure non-silent speech span in *wav_path* matching F5-TTS `remove_silence_edges`."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = int(wf.getframerate())
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
    except Exception:
        return None

    if sample_rate <= 0 or nchannels <= 0 or nframes <= 0 or not raw:
        return None

    if sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return None

    if nchannels > 1 and samples.size > 0:
        samples = samples.reshape(-1, nchannels).mean(axis=1)

    frame_samples = max(1, int(round(0.01 * float(sample_rate))))
    num_frames = samples.size // frame_samples
    if num_frames <= 0:
        return float(samples.size) / float(sample_rate)

    frames = samples[: num_frames * frame_samples].reshape(num_frames, frame_samples)
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    thr = 10.0 ** (float(silence_dbfs) / 20.0)
    active_idx = np.flatnonzero(frame_rms >= thr)
    if active_idx.size == 0:
        return float(samples.size) / float(sample_rate)

    active_sec = float(int(active_idx[-1]) - int(active_idx[0]) + 1) * 0.01
    return round(active_sec + 0.05, 3)


MIN_F5_REF_SEC_PER_CHAR = 0.068
MAX_F5_REF_SEC_PER_CHAR = 0.115


def normalize_tts_text(text_ru: str) -> str:
    """Normalize punctuation/whitespace for Russian TTS (remove ellipses & double punctuation)."""
    cleaned = re.sub(r"\s+", " ", text_ru).strip()
    if not cleaned:
        return ""

    # Strip leading ellipses and replace trailing/internal ellipses that cause long pauses.
    cleaned = re.sub(r"^(?:\.{2,}|…)\s*", "", cleaned)
    cleaned = re.sub(r"(?:\.{2,}|…)+$", ".", cleaned)
    cleaned = re.sub(r"\s*(?:\.{2,}|…)\s*", ", ", cleaned)

    # Collapse mixed or repeated punctuation marks.
    cleaned = re.sub(
        r"[?!]{2,}",
        lambda m: "?" if "?" in m.group(0) else "!",
        cleaned,
    )
    cleaned = re.sub(r"!{2,}", "!", cleaned)
    cleaned = re.sub(r"\?{2,}", "?", cleaned)
    cleaned = re.sub(r",{2,}", ",", cleaned)
    cleaned = re.sub(r";{2,}", ",", cleaned)
    cleaned = re.sub(r":{2,}", ":", cleaned)
    cleaned = re.sub(r"[-—–]{2,}", "—", cleaned)

    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[,;:\-—]+\s*([.?!])", r"\1", cleaned)
    cleaned = re.sub(r",\s*,+", ",", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    plain = re.sub(r"\+", "", cleaned).strip()
    words = plain.split()
    if len(plain) < 15 or len(words) <= 2:
        cleaned = re.sub(r"[,\s;:\-—]+$", "", cleaned).strip()
        cleaned = re.sub(r"([.?!])\1+", r"\1", cleaned)
        if cleaned and cleaned[-1] not in ".?!":
            cleaned = f"{cleaned}."
    return cleaned


def normalize_short_tts_text(text_ru: str) -> str:
    """Normalize punctuation/whitespace for Russian TTS phrases (backwards-compatible alias)."""
    return normalize_tts_text(text_ru)


def estimate_f5_fix_duration(
    ref_effective_sec: float,
    ref_text: str,
    gen_text: str,
    *,
    speed: float = 1.0,
) -> float:
    """Estimate safe total F5-TTS `fix_duration` (ref + gen) for accented Russian lines."""
    ref_clean = re.sub(r"\+", "", ref_text).strip()
    if not ref_clean.endswith("."):
        ref_clean = f"{ref_clean}."
    gen_clean = re.sub(r"\+", "", gen_text).strip()
    if not gen_clean:
        return round(max(0.75, float(ref_effective_sec) + 0.75), 3)

    ref_sec_per_char = float(ref_effective_sec) / float(max(1, len(ref_clean)))
    safe_sec_per_char = min(
        MAX_F5_REF_SEC_PER_CHAR, max(ref_sec_per_char, MIN_F5_REF_SEC_PER_CHAR)
    )
    eff_speed = max(0.5, float(speed))
    gen_chars = len(gen_clean)
    gen_words = len(gen_clean.split())
    base_gen_sec = (float(gen_chars) * safe_sec_per_char) / eff_speed

    body = gen_clean[:-1] if len(gen_clean) > 1 else ""
    strong_breaks = sum(1 for ch in body if ch in ".?!—;:")
    commas = body.count(",")
    punct_pad = min(1.2, strong_breaks * 0.22) + min(0.5, commas * 0.10)

    if gen_chars < 15 or gen_words <= 2:
        gen_sec = max(0.75, base_gen_sec * 1.12 + 0.28 + min(0.25, punct_pad))
    else:
        scale = 1.32 if gen_chars < 20 else 1.20
        gen_sec = max(1.15, base_gen_sec * scale + 0.55 + punct_pad)
    return round(float(ref_effective_sec) + gen_sec, 3)


def detect_tts_truncation_or_silence(wav_path: Path) -> str | None:
    """Return `'silent'`, `'truncated_tail'`, or `None` for a synthesized TTS WAV."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = int(wf.getframerate())
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
    except Exception:
        return None

    if sample_rate <= 0 or nchannels <= 0 or nframes <= 0 or not raw:
        return None

    if sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return None

    if nchannels > 1 and samples.size > 0:
        samples = samples.reshape(-1, nchannels).mean(axis=1)

    dur_sec = float(samples.size) / float(sample_rate)
    if dur_sec < 0.25:
        return None

    peak = float(np.max(np.abs(samples)))
    frame_samples = max(1, int(round(0.02 * float(sample_rate))))
    num_frames = samples.size // frame_samples
    if num_frames >= 2:
        frames = samples[: num_frames * frame_samples].reshape(num_frames, frame_samples)
        frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        p90 = float(np.percentile(frame_rms, 90))
        active = frame_rms[frame_rms >= max(1e-4, p90 * 0.15)]
        speech_rms = float(np.mean(active)) if active.size > 0 else float(np.mean(frame_rms))
    else:
        speech_rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))

    if speech_rms < 0.0015:
        return "silent"

    tail_samples = min(samples.size, max(1, int(round(0.03 * float(sample_rate)))))
    tail_rms = float(np.sqrt(np.mean(np.square(samples[-tail_samples:], dtype=np.float64))))
    if peak > 0.02 and speech_rms > 0.005 and (tail_rms / speech_rms) >= 0.30:
        return "truncated_tail"

    return None


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _write_pcm16_wav(path: Path, wav_data: Any, sample_rate: int) -> None:
    arr = np.asarray(wav_data, dtype=np.float32).reshape(-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(max(8000, int(sample_rate)))
            wf.writeframes(pcm.tobytes())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class BaseAccentizerProvider(BaseProvider, ABC):
    """Abstract interface for Russian stress-mark (accent) placement."""

    @abstractmethod
    def accentize(self, text_ru: str) -> str:
        """Insert stress marks into *text_ru* for TTS pronunciation."""

    def unload(self) -> None:
        """Release cached accentizer model and GPU memory if loaded."""
        _release_gpu_memory()


class RUAccentProvider(BaseAccentizerProvider):
    """Local `ruaccent.RUAccent` provider (default `turbo3.1`)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        patch_torchaudio_soundfile_fallback()

    def unload(self) -> None:
        """Drop cached `RUAccent` instance and release memory."""
        self._model = None
        super().unload()

    def _resolve_workdir(self) -> Path:
        weights_path = self.resolve_weights_path()
        if weights_path is None:
            return (self.models_dir / "ruaccent").resolve()
        if weights_path.is_dir() or not weights_path.suffix:
            return weights_path
        return weights_path.parent

    def _resolve_device(self) -> tuple[str, bool]:
        configured = self.config.device.strip().lower()
        if configured == "cpu":
            return ("CPU", False)
        if configured == "cuda":
            return ("CUDA", False)

        ort_has_cuda = False
        try:
            ort_mod = importlib.import_module("onnxruntime")
            get_providers = getattr(ort_mod, "get_available_providers", None)
            if callable(get_providers):
                ort_has_cuda = "CUDAExecutionProvider" in list(get_providers())
        except Exception:
            ort_has_cuda = False

        if ort_has_cuda or _is_cuda_available():
            return ("CUDA", True)
        return ("CPU", False)

    def healthcheck(self) -> tuple[bool, str]:
        """Verify `ruaccent` package and optional local model directory."""
        if importlib.util.find_spec("ruaccent") is None:
            return (False, "ruaccent package not installed (install extra [ml])")

        try:
            weights_path = self.resolve_weights_path()
        except ValueError as exc:
            return (False, str(exc))

        if weights_path is not None and not weights_path.exists():
            return (False, f"Configured RUAccent weights path missing: {weights_path.as_posix()}")

        device, _ = self._resolve_device()
        model_size = self.config.model_name or "turbo3.1"
        return (True, f"ruaccent ready ({model_size}, {device})")

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        patch_torchaudio_soundfile_fallback()

        try:
            ruaccent_mod = importlib.import_module("ruaccent")
            ruaccent_cls: Any = ruaccent_mod.RUAccent
        except ImportError as exc:
            raise ProviderNotAvailableError(
                "ruaccent is not installed; install with `uv sync --extra ml`"
            ) from exc

        weights_path = self.resolve_weights_path()
        if weights_path is not None and not weights_path.exists():
            raise ProviderNotAvailableError(
                f"Local RUAccent model path not found: {weights_path.as_posix()}"
            )

        workdir_path = self._resolve_workdir()
        workdir_path.mkdir(parents=True, exist_ok=True)
        workdir = str(workdir_path)
        model_size = self.config.model_name or "turbo3.1"
        use_dictionary = bool(self.config.extra_params.get("use_dictionary", True))
        custom_dict = dict(self.config.extra_params.get("custom_dict", {}))
        custom_homographs = dict(self.config.extra_params.get("custom_homographs", {}))
        repo = str(self.config.extra_params.get("repo", "ruaccent/accentuator"))
        tiny_mode = bool(self.config.extra_params.get("tiny_mode", False))

        device, allow_cpu_fallback = self._resolve_device()
        instance = ruaccent_cls()
        try:
            instance.load(
                omograph_model_size=model_size,
                use_dictionary=use_dictionary,
                custom_dict=custom_dict,
                custom_homographs=custom_homographs,
                device=device,
                repo=repo,
                workdir=workdir,
                tiny_mode=tiny_mode,
            )
        except Exception:
            if not allow_cpu_fallback or device == "CPU":
                raise
            instance = ruaccent_cls()
            instance.load(
                omograph_model_size=model_size,
                use_dictionary=use_dictionary,
                custom_dict=custom_dict,
                custom_homographs=custom_homographs,
                device="CPU",
                repo=repo,
                workdir=workdir,
                tiny_mode=tiny_mode,
            )

        self._model = instance
        return self._model

    def accentize(self, text_ru: str) -> str:
        """Place Russian stress marks (`+`) on *text_ru*, skipping empty strings."""
        if not text_ru or not text_ru.strip():
            return text_ru
        model = self._load_model()
        return str(model.process_all(text_ru))


class BaseTTSProvider(BaseProvider, ABC):
    """Abstract interface for zero-shot / reference-conditioned Russian TTS."""

    @abstractmethod
    def synthesize(
        self,
        text_ru: str,
        ref_wav_path: Path,
        ref_text: str,
        output_wav_path: Path,
        *,
        speed: float = 1.0,
    ) -> Path:
        """Synthesize *text_ru* using *ref_wav_path* / *ref_text* into *output_wav_path*."""

    def unload(self) -> None:
        """Release cached TTS model references and clear GPU VRAM."""
        _release_gpu_memory()


class F5TTSRussianProvider(BaseTTSProvider):
    """Local `f5_tts` provider (default `Andreevai/f5-tts-russian-emotional`)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        patch_torchaudio_soundfile_fallback()

    def unload(self) -> None:
        """Drop cached `F5TTS` model and clear CUDA cache (`gc.collect` + `empty_cache`)."""
        self._model = None
        super().unload()

    def _resolve_device(self) -> tuple[str, bool]:
        configured = self.config.device.strip().lower()
        if configured == "cpu":
            return ("cpu", False)
        if configured == "cuda":
            return ("cuda", False)
        if _is_cuda_available():
            return ("cuda", True)
        return ("cpu", False)

    def _resolve_hf_token(self) -> str | None:
        if self.secrets is not None:
            token = self.secrets.get("HF_TOKEN")
            if token:
                return token
        raw = os.environ.get("HF_TOKEN")
        return raw.strip() if raw and raw.strip() else None

    def _download_hf_file(self, repo_id: str, filename: str) -> str:
        try:
            hub_mod = importlib.import_module("huggingface_hub")
        except ImportError as exc:
            raise ProviderNotAvailableError(
                "huggingface-hub is not installed; install with `uv sync --extra ml`"
            ) from exc
        cache_dir = (self.models_dir / "f5_tts").resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_path = hub_mod.hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=str(cache_dir),
            token=self._resolve_hf_token(),
        )
        return str(local_path)

    def _resolve_model_params(self) -> tuple[str, str, str]:
        weights_path = self.resolve_weights_path()
        vocab_path = self.resolve_vocab_path()
        model_name = (self.config.model_name or DEFAULT_F5_REPO_ID).strip()

        if "/" in model_name:
            model_arch, ckpt_subpath, vocab_subpath = resolve_f5_hf_subpaths(
                model_name, self.config.extra_params
            )
            if weights_path is not None:
                ckpt_file = str(weights_path)
            else:
                ckpt_file = self._download_hf_file(model_name, ckpt_subpath)

            if vocab_path is not None:
                vocab_file = str(vocab_path)
            elif weights_path is None:
                vocab_file = self._download_hf_file(model_name, vocab_subpath)
            else:
                vocab_file = ""
        else:
            model_arch = model_name
            ckpt_file = str(weights_path) if weights_path is not None else ""
            vocab_file = str(vocab_path) if vocab_path is not None else ""

        return (model_arch, ckpt_file, vocab_file)

    def healthcheck(self) -> tuple[bool, str]:
        """Verify `f5_tts` package and optional local checkpoint/vocab paths."""
        if importlib.util.find_spec("f5_tts") is None:
            return (False, "f5-tts package not installed (install extra [ml])")

        try:
            weights_path = self.resolve_weights_path()
            vocab_path = self.resolve_vocab_path()
        except ValueError as exc:
            return (False, str(exc))

        if weights_path is not None and not weights_path.exists():
            return (False, f"Configured F5-TTS weights missing: {weights_path.as_posix()}")
        if vocab_path is not None and not vocab_path.exists():
            return (False, f"Configured F5-TTS vocab missing: {vocab_path.as_posix()}")

        device, _ = self._resolve_device()
        return (True, f"f5_tts ready ({self.config.model_name}, {device})")

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        patch_torchaudio_soundfile_fallback()

        try:
            api_mod = importlib.import_module("f5_tts.api")
            f5_cls: Any = api_mod.F5TTS
        except ImportError as exc:
            raise ProviderNotAvailableError(
                "f5-tts is not installed; install with `uv sync --extra ml`"
            ) from exc

        weights_path = self.resolve_weights_path()
        vocab_path = self.resolve_vocab_path()
        if weights_path is not None and not weights_path.exists():
            raise ProviderNotAvailableError(
                f"Local F5-TTS weights not found: {weights_path.as_posix()}"
            )
        if vocab_path is not None and not vocab_path.exists():
            raise ProviderNotAvailableError(
                f"Local F5-TTS vocab not found: {vocab_path.as_posix()}"
            )

        model_arch, ckpt_file, vocab_file = self._resolve_model_params()
        device, allow_cpu_fallback = self._resolve_device()

        try:
            model = f5_cls(
                model=model_arch,
                ckpt_file=ckpt_file,
                vocab_file=vocab_file,
                device=device,
            )
        except Exception:
            if not allow_cpu_fallback or device == "cpu":
                raise
            model = f5_cls(
                model=model_arch,
                ckpt_file=ckpt_file,
                vocab_file=vocab_file,
                device="cpu",
            )

        self._model = model
        return self._model

    def synthesize(
        self,
        text_ru: str,
        ref_wav_path: Path,
        ref_text: str,
        output_wav_path: Path,
        *,
        speed: float = 1.0,
        seed: int | None = None,
        nfe_step: int | None = None,
        cfg_strength: float | None = None,
    ) -> Path:
        """Synthesize *text_ru* using *ref_wav_path* & *ref_text* via F5-TTS."""
        if not ref_wav_path.exists():
            raise FileNotFoundError(
                f"Reference WAV missing for TTS synthesis: {ref_wav_path.as_posix()}"
            )

        patch_torchaudio_soundfile_fallback()
        model = self._load_model()
        output_wav_path.parent.mkdir(parents=True, exist_ok=True)

        eff_nfe_step = (
            int(nfe_step)
            if nfe_step is not None
            else int(self.config.extra_params.get("nfe_step", 32))
        )
        eff_cfg_strength = (
            float(cfg_strength)
            if cfg_strength is not None
            else float(self.config.extra_params.get("cfg_strength", 2.0))
        )
        remove_silence = bool(self.config.extra_params.get("remove_silence", False))
        eff_text_ru = text_ru

        with tempfile.TemporaryDirectory(prefix="f5_ref_") as tmp_dir:
            tmp_ref_path = Path(tmp_dir) / "ref_prepared.wav"
            prepared_ref, was_trimmed = prepare_f5_reference_wav(ref_wav_path, tmp_ref_path)
            effective_ref_text = "" if was_trimmed else ref_text

            ref_eff_sec = (
                _measure_effective_speech_duration_sec(prepared_ref)
                if effective_ref_text.strip()
                else None
            )
            fix_duration = (
                estimate_f5_fix_duration(
                    ref_eff_sec,
                    effective_ref_text,
                    eff_text_ru,
                    speed=float(speed),
                )
                if ref_eff_sec is not None
                else None
            )

            supports_fix_duration = False
            supports_seed = False
            try:
                sig = inspect.signature(model.infer)
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                supports_fix_duration = "fix_duration" in sig.parameters or accepts_var_kw
                supports_seed = "seed" in sig.parameters or accepts_var_kw
            except (TypeError, ValueError):
                supports_fix_duration = False
                supports_seed = False

            def _run_f5_infer(eff_speed: float, eff_fix_dur: float | None) -> Any:
                infer_kwargs: dict[str, Any] = {
                    "ref_file": str(prepared_ref),
                    "ref_text": effective_ref_text,
                    "gen_text": eff_text_ru,
                    "file_wave": str(output_wav_path),
                    "speed": float(eff_speed),
                    "remove_silence": remove_silence,
                    "nfe_step": eff_nfe_step,
                    "cfg_strength": eff_cfg_strength,
                    "show_info": lambda _msg: None,
                    "progress": None,
                }
                if eff_fix_dur is not None and supports_fix_duration:
                    infer_kwargs["fix_duration"] = eff_fix_dur
                if seed is not None and supports_seed:
                    infer_kwargs["seed"] = int(seed)

                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    res = model.infer(**infer_kwargs)
                if not output_wav_path.exists() and isinstance(res, tuple) and len(res) >= 2:
                    wav_arr, sr_out = res[0], int(res[1])
                    _write_pcm16_wav(output_wav_path, wav_arr, sr_out)
                return res

            with force_soundfile_torchaudio_load():
                _run_f5_infer(float(speed), fix_duration)

                if (
                    output_wav_path.exists()
                    and fix_duration is not None
                    and ref_eff_sec is not None
                ):
                    issue = detect_tts_truncation_or_silence(output_wav_path)
                    if issue is not None:
                        gen_budget = max(0.5, fix_duration - ref_eff_sec)
                        retry_fix_dur = round(fix_duration + max(0.80, 0.35 * gen_budget), 3)
                        retry_speed = min(float(speed), 0.95) if issue == "silent" else float(speed)
                        _run_f5_infer(retry_speed, retry_fix_dur)

        if not output_wav_path.exists():
            raise ProviderError("F5-TTS infer() completed without producing output WAV")
        return output_wav_path


class OpenAICompatTTSProvider(BaseTTSProvider):
    """Optional OpenAI-compatible `/v1/audio/speech` TTS adapter (local or external)."""

    def _base_url(self) -> str:
        base = (self.config.api_base_url or "").strip().rstrip("/")
        if not base:
            raise ProviderError("api_base_url is required for OpenAICompatTTSProvider")
        return base

    def _speech_url(self) -> str:
        base = self._base_url()
        if base.endswith("/audio/speech"):
            return base
        if base.endswith("/v1"):
            return f"{base}/audio/speech"
        return f"{base}/v1/audio/speech"

    def _models_url(self) -> str:
        base = self._base_url()
        parsed = urlparse(base)
        if parsed.scheme and parsed.netloc:
            if base.endswith("/v1"):
                return f"{base}/models"
            return f"{parsed.scheme}://{parsed.netloc}/v1/models"
        return f"{base}/v1/models"

    def _resolve_secret_key_name(self) -> str:
        return self.config.secret_name or "OPENAI_API_KEY"

    def _resolve_api_key(self) -> str | None:
        if self.config.secret_name is None and self.config.mode != ProviderMode.EXTERNAL_API:
            return None
        key_name = self._resolve_secret_key_name()
        if self.secrets is not None:
            return self.secrets.get(key_name)
        raw = os.environ.get(key_name)
        return raw.strip() if raw and raw.strip() else None

    def _requires_api_key(self) -> bool:
        if self.config.mode == ProviderMode.EXTERNAL_API:
            return True
        if self.config.secret_name is not None:
            base = (self.config.api_base_url or "").strip()
            return not (base and is_loopback_url(base))
        return False

    def unload(self) -> None:
        """Remote/HTTP TTS server holds no in-process model state."""
        return None

    def healthcheck(self) -> tuple[bool, str]:
        """Verify base URL, optional API secret, and endpoint reachability."""
        raw_base = (self.config.api_base_url or "").strip()
        if not raw_base:
            return (False, "api_base_url is not configured for openai_compat TTS")

        api_key = self._resolve_api_key()
        if self._requires_api_key() and not api_key:
            return (
                False,
                f"Missing secret '{self._resolve_secret_key_name()}' for external TTS API",
            )

        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        probe_url = self._models_url()
        try:
            with make_http_client(probe_url, timeout=5.0, headers=headers) as client:
                resp = client.get(probe_url)
        except httpx.HTTPError as exc:
            return (False, f"TTS endpoint unreachable: {type(exc).__name__}")

        if resp.status_code >= 400:
            return (False, f"TTS endpoint returned HTTP {resp.status_code}")
        return (True, f"openai_compat TTS ready ({self.config.model_name})")

    def synthesize(
        self,
        text_ru: str,
        ref_wav_path: Path,
        ref_text: str,
        output_wav_path: Path,
        *,
        speed: float = 1.0,
    ) -> Path:
        """Synthesize *text_ru* via HTTP POST `/v1/audio/speech` and write WAV bytes."""
        del ref_wav_path, ref_text
        speech_url = self._speech_url()
        api_key = self._resolve_api_key()
        if self._requires_api_key() and not api_key:
            raise ProviderError(
                f"Missing secret '{self._resolve_secret_key_name()}' for external TTS API"
            )

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        raw_timeout = self.config.extra_params.get("timeout_sec", 120.0)
        timeout = httpx.Timeout(connect=10.0, read=float(raw_timeout), write=30.0, pool=10.0)
        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "input": text_ru,
            "voice": str(self.config.extra_params.get("voice", "alloy")),
            "response_format": "wav",
            "speed": float(speed),
        }

        try:
            with make_http_client(speech_url, timeout=timeout, headers=headers) as client:
                resp = client.post(speech_url, json=payload)
        except httpx.HTTPError as exc:
            raise ProviderError(f"TTS HTTP request failed: {type(exc).__name__}") from exc

        if resp.status_code != 200:
            raise ProviderError(f"TTS endpoint returned HTTP {resp.status_code}")
        if not resp.content:
            raise ProviderError("TTS endpoint returned empty audio payload")

        _atomic_write_bytes(output_wav_path, resp.content)
        return output_wav_path
