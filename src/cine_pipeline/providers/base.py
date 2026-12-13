"""Base classes and exceptions for pluggable model providers."""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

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
