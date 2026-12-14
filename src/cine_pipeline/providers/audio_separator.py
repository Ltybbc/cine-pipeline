"""Audio-separator (RoFormer) provider and dynamic stem filename classifier."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from cine_pipeline.providers.asr import _is_cuda_available, _release_gpu_memory
from cine_pipeline.providers.base import BaseProvider, ProviderError, ProviderNotAvailableError

PassKind = Literal["crowd", "vocals", "dereverb"]

DEREVERB_MODEL_ALIASES: dict[str, str] = {
    "dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt": (
        "dereverb_mel_band_roformer_mono_anvuew.ckpt"
    ),
}

_SUPPORTED_EXTRA_KWARGS: frozenset[str] = frozenset(
    {
        "mdxc_params",
        "use_autocast",
        "use_native_fp16",
        "normalization_threshold",
    }
)


def resolve_audio_separator_model_filename(model_name: str, model_file_dir: Path) -> str:
    """Resolve model filename, mapping known long checkpoint aliases to catalog names."""
    clean = model_name.strip()
    if (model_file_dir / clean).exists():
        return clean
    return DEREVERB_MODEL_ALIASES.get(clean, clean)


def detect_cuda_vram_gb() -> float | None:
    """Return total CUDA VRAM in GiB for device 0, or None when CUDA is unavailable."""
    try:
        torch_mod = importlib.import_module("torch")
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is None or not bool(cuda.is_available()):
            return None
        get_props = getattr(cuda, "get_device_properties", None)
        if callable(get_props):
            props = get_props(0)
            total_bytes = getattr(props, "total_memory", None)
            if isinstance(total_bytes, int | float) and total_bytes > 0:
                return float(total_bytes) / float(1024**3)
        mem_info = getattr(cuda, "mem_get_info", None)
        if callable(mem_info):
            _free_b, total_b = mem_info(0)
            if isinstance(total_b, int | float) and total_b > 0:
                return float(total_b) / float(1024**3)
    except Exception:
        return None
    return None


def resolve_roformer_batch_size(configured: int | None, vram_gb: float | None) -> int:
    """Select RoFormer `batch_size` from explicit override or GPU VRAM (8/40/80 GB profiles)."""
    if configured is not None:
        return max(1, int(configured))
    if vram_gb is None or vram_gb <= 16.0:
        return 1
    if vram_gb >= 72.0:
        return 8
    if vram_gb >= 32.0:
        return 4
    return 2

_BOUNDED_PAREN_TOKEN_RE = re.compile(r"_\(([^()]+)\)(?:_|$)")
_ANY_PAREN_TOKEN_RE = re.compile(r"\(([^()]+)\)")
_TOKEN_SEP_RE = re.compile(r"[\s\-_]+")

_CROWD_PRIMARY_TOKENS: frozenset[str] = frozenset(
    {"no_crowd", "nocrowd", "other", "instrumental", "inverted"}
)
_CROWD_SECONDARY_TOKENS: frozenset[str] = frozenset({"crowd"})

_VOCALS_SECONDARY_TOKENS: frozenset[str] = frozenset(
    {
        "no_vocals",
        "novocals",
        "no_vocal",
        "novocal",
        "instrumental",
        "other",
        "accompaniment",
        "inverted",
    }
)
_VOCALS_PRIMARY_TOKENS: frozenset[str] = frozenset({"vocals", "vocal"})

_DEREVERB_PRIMARY_TOKENS: frozenset[str] = frozenset(
    {"noreverb", "no_reverb", "dry", "clean", "no_echo", "noecho"}
)
_DEREVERB_SECONDARY_TOKENS: frozenset[str] = frozenset(
    {"reverb", "wet", "echo", "no_dry", "nodry"}
)


def _normalize_stem_token(raw: str) -> str:
    return _TOKEN_SEP_RE.sub("_", raw.strip().lower()).strip("_")


def _extract_stem_tokens(path: Path) -> list[str]:
    stem = path.stem
    matches = _BOUNDED_PAREN_TOKEN_RE.findall(stem)
    if not matches:
        matches = _ANY_PAREN_TOKEN_RE.findall(stem)
    tokens = [_normalize_stem_token(tok) for tok in matches]
    return [tok for tok in reversed(tokens) if tok]


def _classify_stem_role(
    path: Path,
    pass_kind: PassKind,
) -> Literal["primary", "secondary"] | None:
    for tok in _extract_stem_tokens(path):
        if pass_kind == "crowd":
            if tok in _CROWD_PRIMARY_TOKENS:
                return "primary"
            if tok in _CROWD_SECONDARY_TOKENS:
                return "secondary"
        elif pass_kind == "vocals":
            if tok in _VOCALS_SECONDARY_TOKENS:
                return "secondary"
            if tok in _VOCALS_PRIMARY_TOKENS:
                return "primary"
        elif pass_kind == "dereverb":
            if tok in _DEREVERB_PRIMARY_TOKENS:
                return "primary"
            if tok in _DEREVERB_SECONDARY_TOKENS:
                return "secondary"
    return None


def classify_separated_stems(
    output_files: Sequence[Path],
    pass_kind: PassKind,
) -> tuple[Path, Path]:
    """Dynamically classify `(primary, secondary)` stem paths from `audio-separator` filenames.

    Returns:
        - `crowd`: `(no_crowd, crowd)`
        - `vocals`: `(vocals, me_instrumental)`
        - `dereverb`: `(dry_vocals, reverb)`
    """
    if pass_kind not in ("crowd", "vocals", "dereverb"):
        raise ProviderError(f"Unsupported audio separation pass_kind: {pass_kind}")

    if len(output_files) < 2:
        raise ProviderError(
            f"Expected at least 2 separated stems for pass '{pass_kind}', got {len(output_files)}"
        )

    files = list(output_files)
    primary_idx: list[int] = []
    secondary_idx: list[int] = []
    for idx, file_path in enumerate(files):
        role = _classify_stem_role(file_path, pass_kind)
        if role == "primary":
            primary_idx.append(idx)
        elif role == "secondary":
            secondary_idx.append(idx)

    if len(primary_idx) == 1 and len(secondary_idx) == 1 and primary_idx[0] != secondary_idx[0]:
        return (files[primary_idx[0]], files[secondary_idx[0]])

    if len(files) == 2:
        if len(primary_idx) == 1 and not secondary_idx:
            other = 1 - primary_idx[0]
            return (files[primary_idx[0]], files[other])
        if len(secondary_idx) == 1 and not primary_idx:
            other = 1 - secondary_idx[0]
            return (files[other], files[secondary_idx[0]])

    raise ProviderError(f"Could not unambiguously classify stems for pass '{pass_kind}'")


class BaseAudioSeparatorProvider(BaseProvider, ABC):
    """Abstract interface for stem-separation providers."""

    @abstractmethod
    def separate(
        self,
        input_audio: Path,
        output_dir: Path,
        *,
        pass_kind: PassKind,
    ) -> tuple[Path, Path]:
        """Separate *input_audio* into `(primary_stem, secondary_stem)` under *output_dir*."""

    def unload(self) -> None:
        """Release cached separator model references and clear GPU VRAM."""
        _release_gpu_memory()


class AudioSeparatorProvider(BaseAudioSeparatorProvider):
    """Local `audio-separator` RoFormer provider."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._separator: Any = None

    def unload(self) -> None:
        """Drop cached `Separator` instance and release GPU memory."""
        self._separator = None
        super().unload()

    def healthcheck(self) -> tuple[bool, str]:
        """Verify `audio_separator` is importable and any custom weights file exists."""
        if importlib.util.find_spec("audio_separator") is None:
            return (False, "audio-separator package not installed (install extra [ml])")

        try:
            weights_path = self.resolve_weights_path()
        except ValueError as exc:
            return (False, str(exc))

        if weights_path is not None and not weights_path.exists():
            return (False, f"Configured weights missing: {weights_path.as_posix()}")

        return (True, f"audio-separator ready ({self.config.model_name})")

    def separate(
        self,
        input_audio: Path,
        output_dir: Path,
        *,
        pass_kind: PassKind,
    ) -> tuple[Path, Path]:
        """Run `audio_separator.separator.Separator` and classify returned stems."""
        try:
            mod = importlib.import_module("audio_separator.separator")
            separator_cls: Any = mod.Separator
        except ImportError as exc:
            raise ProviderNotAvailableError(
                "audio-separator is not installed; install with `uv sync --extra ml`"
            ) from exc

        output_dir.mkdir(parents=True, exist_ok=True)
        weights_path = self.resolve_weights_path()
        if weights_path is not None:
            if not weights_path.exists():
                raise ProviderNotAvailableError(
                    f"Local weights file not found: {weights_path.as_posix()}"
                )
            model_file_dir = weights_path.parent
            model_filename = weights_path.name
        else:
            model_file_dir = self.models_dir / "audio_separator"
            model_file_dir.mkdir(parents=True, exist_ok=True)
            model_filename = resolve_audio_separator_model_filename(
                self.config.model_name, model_file_dir
            )

        cuda_active = (self.config.device.strip().lower() != "cpu") and _is_cuda_available()
        sep_kwargs: dict[str, Any] = {
            "log_level": logging.WARNING,
            "model_file_dir": str(model_file_dir),
            "output_dir": str(output_dir),
            "output_format": "WAV",
            "sample_rate": 44100,
            "use_soundfile": True,
        }
        for key in _SUPPORTED_EXTRA_KWARGS:
            if key in self.config.extra_params:
                sep_kwargs[key] = self.config.extra_params[key]

        if (
            cuda_active
            and "use_autocast" not in self.config.extra_params
            and not bool(sep_kwargs.get("use_native_fp16", False))
        ):
            sep_kwargs["use_autocast"] = True

        configured_bs = self.config.roformer_batch_size
        if configured_bs is None and isinstance(
            self.config.extra_params.get("roformer_batch_size"), int
        ):
            configured_bs = int(self.config.extra_params["roformer_batch_size"])
        vram_gb = detect_cuda_vram_gb() if cuda_active else None
        resolved_batch_size = resolve_roformer_batch_size(configured_bs, vram_gb)

        raw_mdxc = sep_kwargs.get("mdxc_params")
        mdxc_params: dict[str, Any] = dict(raw_mdxc) if isinstance(raw_mdxc, dict) else {}
        if mdxc_params.get("batch_size") is None:
            mdxc_params["batch_size"] = resolved_batch_size
        sep_kwargs["mdxc_params"] = mdxc_params

        separator = separator_cls(**sep_kwargs)
        self._separator = separator
        try:
            separator.load_model(model_filename=model_filename)
            raw_outputs = separator.separate(str(input_audio))
        finally:
            separator = None
            self.unload()

        resolved: list[Path] = []
        for item in raw_outputs:
            candidate = Path(str(item))
            if not candidate.is_absolute() and not candidate.exists():
                candidate = output_dir / candidate
            resolved.append(candidate)

        return classify_separated_stems(resolved, pass_kind)
