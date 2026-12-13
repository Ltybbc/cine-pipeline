"""Base classes and exceptions for pluggable model providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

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
