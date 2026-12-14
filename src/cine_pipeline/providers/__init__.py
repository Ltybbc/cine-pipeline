"""Pluggable model provider abstractions and ProviderRegistry."""

from cine_pipeline.providers.asd import (
    ActiveSpeakerObservation,
    BaseActiveSpeakerProvider,
    LRASDActiveSpeakerProvider,
)
from cine_pipeline.providers.asr import (
    BaseASRArbiterProvider,
    BaseASRProvider,
    BaseDiarizationProvider,
    BaseGenderClassifierProvider,
    DiariZenDiarizationProvider,
    FasterWhisperProvider,
    OnnxGenderClassifierProvider,
    OnnxParakeetArbiterProvider,
    OpenAICompatASRProvider,
    PyannoteDiarizationProvider,
    estimate_vocal_f0_gender,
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
    FaceObservation,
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
    "ActiveSpeakerObservation",
    "AudioSeparatorProvider",
    "BaseASRArbiterProvider",
    "BaseASRProvider",
    "BaseAccentizerProvider",
    "BaseActiveSpeakerProvider",
    "BaseAudioSeparatorProvider",
    "BaseDiarizationProvider",
    "BaseFaceProvider",
    "BaseGenderClassifierProvider",
    "BaseLLMProvider",
    "BaseProvider",
    "BaseTTSProvider",
    "BaseVoiceprintProvider",
    "DiariZenDiarizationProvider",
    "F5TTSRussianProvider",
    "FFmpegVideoCleanProvider",
    "FaceObservation",
    "FasterWhisperProvider",
    "GeminiLLMProvider",
    "InsightFaceProvider",
    "LLMResponseFormatError",
    "LRASDActiveSpeakerProvider",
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
    "estimate_vocal_f0_gender",
    "l2_normalize",
    "load_audio_for_pyannote",
    "patch_torchaudio_soundfile_fallback",
    "strip_thinking_and_fences",
]

patch_torchaudio_soundfile_fallback()
