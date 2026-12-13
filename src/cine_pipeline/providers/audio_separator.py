"""Audio-separator (RoFormer) provider and dynamic stem filename classifier."""

from __future__ import annotations

import importlib
import importlib.util
import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from cine_pipeline.providers.asr import _release_gpu_memory
from cine_pipeline.providers.base import BaseProvider, ProviderError, ProviderNotAvailableError

PassKind = Literal["crowd", "vocals", "dereverb"]

_SUPPORTED_EXTRA_KWARGS: frozenset[str] = frozenset(
    {
        "mdxc_params",
        "use_autocast",
        "use_native_fp16",
        "normalization_threshold",
    }
)


def _is_no_crowd(name: str) -> bool:
    return any(tok in name for tok in ("no_crowd", "no crowd", "instrumental", "other", "inverted"))


def _is_crowd(name: str) -> bool:
    return "crowd" in name and not _is_no_crowd(name)


def _is_no_vocals(name: str) -> bool:
    return any(
        tok in name
        for tok in ("no_vocals", "no vocals", "instrumental", "other", "accompaniment", "inverted")
    )


def _is_vocals(name: str) -> bool:
    return "vocals" in name and not _is_no_vocals(name)


def _is_dry_dereverb(name: str) -> bool:
    return any(tok in name for tok in ("noreverb", "no_reverb", "no reverb", "dry", "clean"))


def _is_wet_reverb(name: str) -> bool:
    return any(tok in name for tok in ("reverb", "wet", "echo")) and not _is_dry_dereverb(name)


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
    if len(output_files) < 2:
        raise ProviderError(
            f"Expected at least 2 separated stems for pass '{pass_kind}', got {len(output_files)}"
        )

    files = list(output_files)
    names = [p.name.lower() for p in files]

    if pass_kind == "crowd":
        primary_idx = [i for i, n in enumerate(names) if _is_no_crowd(n)]
        secondary_idx = [i for i, n in enumerate(names) if _is_crowd(n)]
    elif pass_kind == "vocals":
        primary_idx = [i for i, n in enumerate(names) if _is_vocals(n)]
        secondary_idx = [i for i, n in enumerate(names) if _is_no_vocals(n)]
    elif pass_kind == "dereverb":
        primary_idx = [i for i, n in enumerate(names) if _is_dry_dereverb(n)]
        secondary_idx = [i for i, n in enumerate(names) if _is_wet_reverb(n)]
    else:
        raise ProviderError(f"Unsupported audio separation pass_kind: {pass_kind}")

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
            model_filename = self.config.model_name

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
