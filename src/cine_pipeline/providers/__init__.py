"""Pluggable model provider abstractions and ProviderRegistry."""

from cine_pipeline.providers.audio_separator import (
    AudioSeparatorProvider,
    BaseAudioSeparatorProvider,
    PassKind,
    classify_separated_stems,
)
from cine_pipeline.providers.base import (
    BaseProvider,
    ProviderError,
    ProviderNotAvailableError,
)
from cine_pipeline.providers.registry import ProviderRegistry

__all__ = [
    "AudioSeparatorProvider",
    "BaseAudioSeparatorProvider",
    "BaseProvider",
    "PassKind",
    "ProviderError",
    "ProviderNotAvailableError",
    "ProviderRegistry",
    "classify_separated_stems",
]
