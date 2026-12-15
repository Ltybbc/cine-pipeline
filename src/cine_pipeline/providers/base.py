"""Base classes and exceptions for pluggable model providers."""

from __future__ import annotations

import contextlib
import functools
import importlib
import os
import wave
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cine_pipeline.config import validate_path_within_root
from cine_pipeline.schemas import StageProviderConfig
from cine_pipeline.secrets_store import SecretsStore


class ProviderError(RuntimeError):
    """Raised when a model provider fails or is misconfigured."""


class ProviderNotAvailableError(ProviderError):
    """Raised when an optional ML backend or local weight file is unavailable."""


class BaseProvider(ABC):
    """Abstract base class for all pipeline model providers."""

    def __init__(
        self,
        config: StageProviderConfig,
        *,
        models_dir: Path = Path("models"),
        secrets: SecretsStore | None = None,
    ) -> None:
        self.config = config
        self.models_dir = models_dir
        self.secrets = secrets

    def resolve_weights_path(self) -> Path | None:
        """Resolve `local_weights_path` safely inside `models_dir`, if configured."""
        if self.config.local_weights_path is None:
            return None
        return validate_path_within_root(self.config.local_weights_path, self.models_dir)

    def resolve_vocab_path(self) -> Path | None:
        """Resolve `local_vocab_path` safely inside `models_dir`, if configured."""
        if self.config.local_vocab_path is None:
            return None
        return validate_path_within_root(self.config.local_vocab_path, self.models_dir)

    @abstractmethod
    def healthcheck(self) -> tuple[bool, str]:
        """Return `(ok, detail)` indicating whether this provider is ready to run."""


def load_audio_for_pyannote(path: Path) -> dict[str, Any]:
    """Load audio via `soundfile` into `{"waveform": (channels, time), "sample_rate": int}`."""
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found for pyannote: {path.as_posix()}")

    try:
        sf: Any = importlib.import_module("soundfile")
    except ImportError as exc:
        raise ProviderNotAvailableError(
            "soundfile is not installed; install with `uv sync --extra ml`"
        ) from exc

    try:
        torch_mod: Any = importlib.import_module("torch")
    except ImportError as exc:
        raise ProviderNotAvailableError(
            "torch is not installed; install with `uv sync --extra ml`"
        ) from exc

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    waveform = torch_mod.from_numpy(data.T.copy())
    return {"waveform": waveform, "sample_rate": int(sr)}


_TORCHAUDIO_SOUNDFILE_PATCH_ATTR = "_cine_pipeline_soundfile_patched"


def _is_torchcodec_error(exc: BaseException) -> bool:
    if isinstance(exc, (ImportError, OSError)):
        return True
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "torchcodec",
            "libnvrtc",
            "load_with_torchcodec",
            "save_with_torchcodec",
            "cannot open shared object",
        )
    )


def load_audio_tensor_soundfile(
    uri: Any,
    *,
    frame_offset: int = 0,
    num_frames: int = -1,
    channels_first: bool = True,
) -> tuple[Any, int]:
    """Load audio via `soundfile` and return `(torch.Tensor, sample_rate)` without torchcodec."""
    if frame_offset < 0:
        raise ValueError(f"frame_offset must be >= 0, got {frame_offset}")
    if num_frames < -1:
        raise ValueError(f"num_frames must be >= -1, got {num_frames}")

    sf: Any = importlib.import_module("soundfile")
    torch_mod: Any = importlib.import_module("torch")

    if isinstance(uri, (str, os.PathLike)):
        read_target: Any = str(uri)
    else:
        read_target = uri
        if hasattr(uri, "seek"):
            with contextlib.suppress(Exception):
                uri.seek(0)

    read_kwargs: dict[str, Any] = {"dtype": "float32", "always_2d": True}
    if frame_offset:
        read_kwargs["start"] = frame_offset
    if num_frames != -1:
        read_kwargs["frames"] = num_frames

    data, sr = sf.read(read_target, **read_kwargs)
    arr = data.T.copy() if channels_first else data.copy()
    return (torch_mod.from_numpy(arr), int(sr))


def _wrap_torchaudio_load(orig_load: Any) -> Any:
    prefer_soundfile = False

    @functools.wraps(orig_load)
    def _patched_load(uri: Any, *args: Any, **kwargs: Any) -> tuple[Any, int]:
        nonlocal prefer_soundfile
        orig_exc: BaseException | None = None
        if not prefer_soundfile:
            try:
                loaded: tuple[Any, int] = orig_load(uri, *args, **kwargs)
                return loaded
            except (RuntimeError, ImportError, OSError) as exc:
                orig_exc = exc
                if _is_torchcodec_error(exc):
                    prefer_soundfile = True

        frame_offset = int(kwargs.get("frame_offset", args[0] if len(args) >= 1 else 0))
        num_frames = int(kwargs.get("num_frames", args[1] if len(args) >= 2 else -1))
        channels_first = bool(kwargs.get("channels_first", args[3] if len(args) >= 4 else True))
        try:
            return load_audio_tensor_soundfile(
                uri,
                frame_offset=frame_offset,
                num_frames=num_frames,
                channels_first=channels_first,
            )
        except ImportError as exc:
            if orig_exc is not None:
                raise orig_exc from exc
            raise

    setattr(_patched_load, _TORCHAUDIO_SOUNDFILE_PATCH_ATTR, True)
    return _patched_load


def _wrap_torchaudio_save(orig_save: Any) -> Any:
    prefer_soundfile = False

    @functools.wraps(orig_save)
    def _patched_save(uri: Any, src: Any, sample_rate: int, *args: Any, **kwargs: Any) -> None:
        nonlocal prefer_soundfile
        orig_exc: BaseException | None = None
        if not prefer_soundfile:
            try:
                orig_save(uri, src, sample_rate, *args, **kwargs)
                return
            except (RuntimeError, ImportError, OSError) as exc:
                orig_exc = exc
                if _is_torchcodec_error(exc):
                    prefer_soundfile = True

        try:
            sf: Any = importlib.import_module("soundfile")
        except ImportError as exc:
            if orig_exc is not None:
                raise orig_exc from exc
            raise

        channels_first = bool(kwargs.get("channels_first", args[0] if len(args) >= 1 else True))
        audio_format = kwargs.get("format", args[1] if len(args) >= 2 else None)

        arr = src.detach().cpu().numpy() if hasattr(src, "detach") else np.asarray(src)
        if arr.ndim == 2 and channels_first:
            arr = arr.T
        if arr.dtype not in (np.float32, np.float64, np.int16, np.int32):
            arr = arr.astype(np.float32)

        write_target: Any = str(uri) if isinstance(uri, (str, os.PathLike)) else uri
        write_kwargs: dict[str, Any] = {}
        if audio_format is not None:
            write_kwargs["format"] = audio_format

        sf.write(write_target, arr, int(sample_rate), **write_kwargs)

    setattr(_patched_save, _TORCHAUDIO_SOUNDFILE_PATCH_ATTR, True)
    return _patched_save


def patch_torchaudio_soundfile_fallback() -> bool:
    """Idempotently wrap `torchaudio.load` and `torchaudio.save` with a `soundfile` fallback."""
    try:
        torchaudio_mod: Any = importlib.import_module("torchaudio")
    except (ImportError, OSError):
        return False

    for attr_name in ("load", "load_with_torchcodec"):
        orig_load = getattr(torchaudio_mod, attr_name, None)
        if callable(orig_load) and not getattr(orig_load, _TORCHAUDIO_SOUNDFILE_PATCH_ATTR, False):
            setattr(torchaudio_mod, attr_name, _wrap_torchaudio_load(orig_load))

    for attr_name in ("save", "save_with_torchcodec"):
        orig_save = getattr(torchaudio_mod, attr_name, None)
        if callable(orig_save) and not getattr(orig_save, _TORCHAUDIO_SOUNDFILE_PATCH_ATTR, False):
            setattr(torchaudio_mod, attr_name, _wrap_torchaudio_save(orig_save))

    return True


@contextlib.contextmanager
def force_soundfile_torchaudio_load() -> Iterator[None]:
    """Bypass `torchaudio.load` / `torchcodec` completely using `soundfile` -> tensor."""
    try:
        torchaudio_mod: Any = importlib.import_module("torchaudio")
    except (ImportError, OSError):
        yield
        return

    def _direct_soundfile_load(uri: Any, *args: Any, **kwargs: Any) -> tuple[Any, int]:
        frame_offset = int(kwargs.get("frame_offset", args[0] if len(args) >= 1 else 0))
        num_frames = int(kwargs.get("num_frames", args[1] if len(args) >= 2 else -1))
        channels_first = bool(kwargs.get("channels_first", args[3] if len(args) >= 4 else True))
        return load_audio_tensor_soundfile(
            uri,
            frame_offset=frame_offset,
            num_frames=num_frames,
            channels_first=channels_first,
        )

    setattr(_direct_soundfile_load, _TORCHAUDIO_SOUNDFILE_PATCH_ATTR, True)
    saved: dict[str, Any] = {}
    for attr_name in ("load", "load_with_torchcodec"):
        if hasattr(torchaudio_mod, attr_name):
            saved[attr_name] = getattr(torchaudio_mod, attr_name)
            setattr(torchaudio_mod, attr_name, _direct_soundfile_load)
    try:
        yield
    finally:
        for attr_name, orig_fn in saved.items():
            setattr(torchaudio_mod, attr_name, orig_fn)


def read_wav_audio_float32(wav_path: Path) -> tuple[npt.NDArray[np.float32], int]:
    """Read a WAV as 2D `(frames, ch)` `float32` via `soundfile` (with `wave` fallback)."""
    with contextlib.suppress(Exception):
        sf_mod: Any = importlib.import_module("soundfile")
        data, sr = sf_mod.read(str(wav_path), dtype="float32", always_2d=True)
        sr_int = int(sr)
        if sr_int <= 0:
            raise ValueError(f"Invalid WAV sample rate: {sr_int}")
        arr = np.asarray(data, dtype=np.float32)
        cleaned = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(
            np.float32, copy=False
        )
        return cleaned, sr_int

    with wave.open(str(wav_path), "rb") as wf:
        nchannels = int(wf.getnchannels())
        sampwidth = int(wf.getsampwidth())
        framerate = int(wf.getframerate())
        nframes = int(wf.getnframes())
        if framerate <= 0 or nchannels <= 0:
            raise ValueError(f"Invalid WAV stream metadata: rate={framerate}, ch={nchannels}")
        raw = wf.readframes(nframes)

    if nframes == 0 or not raw:
        return np.zeros((0, nchannels), dtype=np.float32), framerate

    if sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((raw_bytes.shape[0], 4), dtype=np.uint8)
        padded[:, 1:] = raw_bytes
        signed = padded.view("<i4").reshape(-1) >> 8
        samples = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

    arr = samples.reshape(-1, nchannels)
    cleaned = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(
        np.float32, copy=False
    )
    return cleaned, framerate


def read_wav_mono_float32(wav_path: Path) -> tuple[npt.NDArray[np.float32], int]:
    """Read a WAV file as 1D mono `float32` via `soundfile` (with `wave` fallback)."""
    audio_2d, sr = read_wav_audio_float32(wav_path)
    if audio_2d.shape[0] == 0:
        return np.zeros(0, dtype=np.float32), sr
    mono = audio_2d.mean(axis=1) if audio_2d.shape[1] > 1 else audio_2d[:, 0]
    return np.asarray(mono, dtype=np.float32), sr


def measure_wav_duration_sec(wav_path: Path) -> float:
    """Measure WAV duration in seconds via `soundfile.info` with `wave.open` fallback."""
    with contextlib.suppress(Exception):
        sf_mod: Any = importlib.import_module("soundfile")
        info = sf_mod.info(str(wav_path))
        sr = int(getattr(info, "samplerate", 0) or 0)
        frames = int(getattr(info, "frames", 0) or 0)
        if sr > 0:
            return float(frames) / float(sr)

    with wave.open(str(wav_path), "rb") as wf:
        framerate = int(wf.getframerate())
        nframes = int(wf.getnframes())
        if framerate <= 0:
            return 0.0
        return float(nframes) / float(framerate)
