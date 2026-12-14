"""Pluggable model provider abstractions and ProviderRegistry."""

from cine_pipeline.providers.asr import (
    BaseASRArbiterProvider,
    BaseASRProvider,
    BaseDiarizationProvider,
    BaseGenderClassifierProvider,
    FasterWhisperProvider,
    OnnxGenderClassifierProvider,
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
    load_audio_for_pyannote,
    patch_torchaudio_soundfile_fallback,
)
from cine_pipeline.providers.embeddings import (
    BaseFaceProvider,
    BaseVoiceprintProvider,
    InsightFaceProvider,
    PyannoteVoiceprintProvider,
    l2_normalize,
)
from cine_pipeline.providers.llm import (
    BaseLLMProvider,
    GeminiLLMProvider,
    LLMResponseFormatError,
    OpenAICompatLLMProvider,
    strip_thinking_and_fences,
)
from cine_pipeline.providers.registry import FFmpegVideoCleanProvider, ProviderRegistry
from cine_pipeline.providers.tts import (
    BaseAccentizerProvider,
    BaseTTSProvider,
    F5TTSRussianProvider,
    OpenAICompatTTSProvider,
    RUAccentProvider,
)

__all__ = [
    "AudioSeparatorProvider",
    "BaseASRArbiterProvider",
    "BaseASRProvider",
    "BaseAccentizerProvider",
    "BaseAudioSeparatorProvider",
    "BaseDiarizationProvider",
    "BaseFaceProvider",
    "BaseGenderClassifierProvider",
    "BaseLLMProvider",
    "BaseProvider",
    "BaseTTSProvider",
    "BaseVoiceprintProvider",
    "F5TTSRussianProvider",
    "FFmpegVideoCleanProvider",
    "FasterWhisperProvider",
    "GeminiLLMProvider",
    "InsightFaceProvider",
    "LLMResponseFormatError",
    "OnnxGenderClassifierProvider",
    "OnnxParakeetArbiterProvider",
    "OpenAICompatASRProvider",
    "OpenAICompatLLMProvider",
    "OpenAICompatTTSProvider",
    "PassKind",
    "ProviderError",
    "ProviderNotAvailableError",
    "ProviderRegistry",
    "PyannoteDiarizationProvider",
    "PyannoteVoiceprintProvider",
    "RUAccentProvider",
    "classify_separated_stems",
    "l2_normalize",
    "load_audio_for_pyannote",
    "patch_torchaudio_soundfile_fallback",
    "strip_thinking_and_fences",
]

patch_torchaudio_soundfile_fallback()
