"""Pluggable model provider abstractions and ProviderRegistry."""

from cine_pipeline.providers.asr import (
    BaseASRArbiterProvider,
    BaseASRProvider,
    BaseDiarizationProvider,
    FasterWhisperProvider,
    OnnxParakeetArbiterProvider,
    OpenAICompatASRProvider,
    PyannoteDiarizationProvider,
)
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
from cine_pipeline.providers.llm import (
    BaseLLMProvider,
    GeminiLLMProvider,
    LLMResponseFormatError,
    OpenAICompatLLMProvider,
    strip_thinking_and_fences,
)
from cine_pipeline.providers.registry import ProviderRegistry

__all__ = [
    "AudioSeparatorProvider",
    "BaseASRArbiterProvider",
    "BaseASRProvider",
    "BaseAudioSeparatorProvider",
    "BaseDiarizationProvider",
    "BaseLLMProvider",
    "BaseProvider",
    "FasterWhisperProvider",
    "GeminiLLMProvider",
    "LLMResponseFormatError",
    "OnnxParakeetArbiterProvider",
    "OpenAICompatASRProvider",
    "OpenAICompatLLMProvider",
    "PassKind",
    "ProviderError",
    "ProviderNotAvailableError",
    "ProviderRegistry",
    "PyannoteDiarizationProvider",
    "classify_separated_stems",
    "strip_thinking_and_fences",
]
