"""Centralized ProviderRegistry resolving stage configurations to providers."""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from cine_pipeline.providers.asd import (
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
    _release_gpu_memory,
)
from cine_pipeline.providers.audio_separator import (
    AudioSeparatorProvider,
    BaseAudioSeparatorProvider,
)
from cine_pipeline.providers.base import BaseProvider, ProviderError
from cine_pipeline.providers.embeddings import (
    BaseFaceProvider,
    BaseVoiceprintProvider,
    InsightFaceProvider,
    PyannoteVoiceprintProvider,
)
from cine_pipeline.providers.llm import (
    BaseLLMProvider,
    GeminiLLMProvider,
    OpenAICompatLLMProvider,
)
from cine_pipeline.providers.tts import (
    BaseAccentizerProvider,
    BaseTTSProvider,
    F5TTSRussianProvider,
    OpenAICompatTTSProvider,
    RUAccentProvider,
)
from cine_pipeline.schemas import ModelsProfileConfig, ProviderMode, StageProviderConfig
from cine_pipeline.secrets_store import SecretsStore

ProviderFactory = Callable[[StageProviderConfig, Path, SecretsStore | None], BaseProvider]
AudioStageKey = Literal["audio_crowd", "audio_vocals", "audio_dereverb"]
HEAVY_VRAM_STAGES: frozenset[str] = frozenset(
    {"audio_crowd", "audio_vocals", "audio_dereverb", "llm", "tts"}
)


def _build_audio_separator(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.BUILTIN, ProviderMode.LOCAL_CUSTOM):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for audio_separator; expected builtin/local_custom"
        )
    return AudioSeparatorProvider(config, models_dir=models_dir, secrets=secrets)


def _build_faster_whisper(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.BUILTIN, ProviderMode.LOCAL_CUSTOM):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for faster_whisper; expected builtin/local_custom"
        )
    return FasterWhisperProvider(config, models_dir=models_dir, secrets=secrets)


def _build_openai_compat_asr(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.LOCAL_CUSTOM, ProviderMode.EXTERNAL_API):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for openai_compat ASR; "
            "expected local_custom/external_api"
        )
    return OpenAICompatASRProvider(config, models_dir=models_dir, secrets=secrets)


def _build_onnx_parakeet(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.BUILTIN, ProviderMode.LOCAL_CUSTOM):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for onnx_asr; expected builtin/local_custom"
        )
    return OnnxParakeetArbiterProvider(config, models_dir=models_dir, secrets=secrets)


def _build_pyannote_diarization(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.BUILTIN, ProviderMode.LOCAL_CUSTOM):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for pyannote; expected builtin/local_custom"
        )
    return PyannoteDiarizationProvider(config, models_dir=models_dir, secrets=secrets)


def _build_diarizen_diarization(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.BUILTIN, ProviderMode.LOCAL_CUSTOM):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for diarizen; expected builtin/local_custom"
        )
    return DiariZenDiarizationProvider(config, models_dir=models_dir, secrets=secrets)


def _build_lr_asd(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.BUILTIN, ProviderMode.LOCAL_CUSTOM):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for lr_asd; expected builtin/local_custom"
        )
    return LRASDActiveSpeakerProvider(config, models_dir=models_dir, secrets=secrets)


def _build_onnx_gender(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.BUILTIN, ProviderMode.LOCAL_CUSTOM):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for onnx_gender; expected builtin/local_custom"
        )
    return OnnxGenderClassifierProvider(config, models_dir=models_dir, secrets=secrets)


def _build_openai_compat_llm(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.LOCAL_CUSTOM, ProviderMode.EXTERNAL_API):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for openai_compat LLM; "
            "expected local_custom/external_api"
        )
    return OpenAICompatLLMProvider(config, models_dir=models_dir, secrets=secrets)


def _build_gemini_llm(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode != ProviderMode.EXTERNAL_API:
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for gemini LLM; expected external_api"
        )
    return GeminiLLMProvider(config, models_dir=models_dir, secrets=secrets)


def _build_insightface(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.BUILTIN, ProviderMode.LOCAL_CUSTOM):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for insightface; expected builtin/local_custom"
        )
    return InsightFaceProvider(config, models_dir=models_dir, secrets=secrets)


def _build_pyannote_voiceprint(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.BUILTIN, ProviderMode.LOCAL_CUSTOM):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for pyannote voiceprint; "
            "expected builtin/local_custom"
        )
    return PyannoteVoiceprintProvider(config, models_dir=models_dir, secrets=secrets)


def _build_ruaccent(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.BUILTIN, ProviderMode.LOCAL_CUSTOM):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for ruaccent; expected builtin/local_custom"
        )
    return RUAccentProvider(config, models_dir=models_dir, secrets=secrets)


def _build_f5_tts(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.BUILTIN, ProviderMode.LOCAL_CUSTOM):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for f5_tts; expected builtin/local_custom"
        )
    return F5TTSRussianProvider(config, models_dir=models_dir, secrets=secrets)


def _build_openai_compat_tts(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.LOCAL_CUSTOM, ProviderMode.EXTERNAL_API):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for openai_compat TTS; "
            "expected local_custom/external_api"
        )
    return OpenAICompatTTSProvider(config, models_dir=models_dir, secrets=secrets)


class FFmpegVideoCleanProvider(BaseProvider):
    """Healthcheck-capable provider for local FFmpeg video cleanup (`hqdn3d` / `vidstab`)."""

    def healthcheck(self) -> tuple[bool, str]:
        """Verify `ffmpeg` binary and `hqdn3d` / `vidstabdetect` / `vidstabtransform` filters."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            return (False, "ffmpeg not found in PATH")

        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-filters"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return (False, f"ffmpeg filter probe failed: {type(exc).__name__}")

        filters_out = proc.stdout
        missing = [
            flt
            for flt in ("hqdn3d", "vidstabdetect", "vidstabtransform")
            if flt not in filters_out
        ]
        if missing:
            return (False, f"ffmpeg missing required video filters: {', '.join(missing)}")

        return (True, f"ffmpeg_clean ready ({self.config.model_name})")


def _build_ffmpeg_video_clean(
    config: StageProviderConfig,
    models_dir: Path,
    secrets: SecretsStore | None,
) -> BaseProvider:
    if config.mode not in (ProviderMode.BUILTIN, ProviderMode.LOCAL_CUSTOM):
        raise ProviderError(
            f"Unsupported mode '{config.mode}' for ffmpeg_clean; expected builtin/local_custom"
        )
    return FFmpegVideoCleanProvider(config, models_dir=models_dir, secrets=secrets)


class ProviderRegistry:
    """Resolves, caches, and health-checks stage model providers."""

    def __init__(
        self,
        profile: ModelsProfileConfig,
        *,
        models_dir: Path = Path("models"),
        secrets: SecretsStore | None = None,
    ) -> None:
        self.profile = profile
        self.models_dir = models_dir
        self.secrets = secrets
        self._factories: dict[tuple[str, str], ProviderFactory] = {
            ("audio_crowd", "audio_separator"): _build_audio_separator,
            ("audio_vocals", "audio_separator"): _build_audio_separator,
            ("audio_dereverb", "audio_separator"): _build_audio_separator,
            ("asr_primary", "faster_whisper"): _build_faster_whisper,
            ("asr_primary", "openai_compat"): _build_openai_compat_asr,
            ("asr_arbiter", "onnx_asr"): _build_onnx_parakeet,
            ("diarization", "pyannote"): _build_pyannote_diarization,
            ("diarization", "diarizen"): _build_diarizen_diarization,
            ("active_speaker", "lr_asd"): _build_lr_asd,
            ("gender_classifier", "onnx_gender"): _build_onnx_gender,
            ("llm", "openai_compat"): _build_openai_compat_llm,
            ("llm", "gemini"): _build_gemini_llm,
            ("face_recognition", "insightface"): _build_insightface,
            ("voiceprint", "pyannote"): _build_pyannote_voiceprint,
            ("accentizer", "ruaccent"): _build_ruaccent,
            ("tts", "f5_tts"): _build_f5_tts,
            ("tts", "openai_compat"): _build_openai_compat_tts,
            ("video_upscale", "ffmpeg_clean"): _build_ffmpeg_video_clean,
        }
        self._stage_overrides: dict[str, ProviderFactory] = {}
        self._instances: dict[str, BaseProvider] = {}

    def register(self, stage_key: str, factory: ProviderFactory) -> None:
        """Register a custom provider factory for *stage_key* and clear any cached instance."""
        self._stage_overrides[stage_key] = factory
        self._instances.pop(stage_key, None)

    def register_instance(self, stage_key: str, provider: BaseProvider) -> None:
        """Directly bind a pre-built provider instance for *stage_key* (useful in tests)."""
        self._instances[stage_key] = provider

    def get_stage_config(self, stage_key: str) -> StageProviderConfig:
        """Return `StageProviderConfig` for *stage_key*, raising `ProviderError` if unknown."""
        stages = self.profile.all_stages()
        if stage_key not in stages:
            raise ProviderError(f"Unknown stage provider key: '{stage_key}'")
        return stages[stage_key]

    def get(self, stage_key: str) -> BaseProvider:
        """Resolve and cache the provider instance for *stage_key*."""
        if stage_key in self._instances:
            return self._instances[stage_key]

        cfg = self.get_stage_config(stage_key)
        factory = self._stage_overrides.get(stage_key)
        if factory is None:
            factory = self._factories.get((stage_key, cfg.provider_id))
        if factory is None:
            raise ProviderError(
                f"No provider registered for stage '{stage_key}' (provider_id='{cfg.provider_id}')"
            )

        instance = factory(cfg, self.models_dir, self.secrets)
        self._instances[stage_key] = instance
        return instance

    def get_audio_separator(self, stage_key: AudioStageKey) -> BaseAudioSeparatorProvider:
        """Resolve *stage_key* and verify it implements `BaseAudioSeparatorProvider`."""
        provider = self.get(stage_key)
        if not isinstance(provider, BaseAudioSeparatorProvider):
            raise ProviderError(
                f"Provider for '{stage_key}' does not implement BaseAudioSeparatorProvider"
            )
        return provider

    def get_asr_primary(self) -> BaseASRProvider:
        """Resolve `asr_primary` and verify it implements `BaseASRProvider`."""
        provider = self.get("asr_primary")
        if not isinstance(provider, BaseASRProvider):
            raise ProviderError("Provider for 'asr_primary' does not implement BaseASRProvider")
        return provider

    def get_asr_arbiter(self) -> BaseASRArbiterProvider:
        """Resolve `asr_arbiter` and verify it implements `BaseASRArbiterProvider`."""
        provider = self.get("asr_arbiter")
        if not isinstance(provider, BaseASRArbiterProvider):
            raise ProviderError(
                "Provider for 'asr_arbiter' does not implement BaseASRArbiterProvider"
            )
        return provider

    def get_diarization(self) -> BaseDiarizationProvider:
        """Resolve `diarization` and verify it implements `BaseDiarizationProvider`."""
        provider = self.get("diarization")
        if not isinstance(provider, BaseDiarizationProvider):
            raise ProviderError(
                "Provider for 'diarization' does not implement BaseDiarizationProvider"
            )
        return provider

    def get_active_speaker(self) -> BaseActiveSpeakerProvider | None:
        """Resolve optional `active_speaker` provider (LR-ASD + InsightFace fallback)."""
        cached = self._instances.get("active_speaker")
        if isinstance(cached, BaseActiveSpeakerProvider):
            return cached
        factory = self._stage_overrides.get("active_speaker")
        if factory is not None:
            default_cfg = StageProviderConfig(provider_id="lr_asd", model_name="lr-asd-ava")
            inst = factory(default_cfg, self.models_dir, self.secrets)
            if isinstance(inst, BaseActiveSpeakerProvider):
                self._instances["active_speaker"] = inst
                return inst
            return None
        face_cached = self._instances.get("face_recognition")
        if (
            not isinstance(face_cached, BaseFaceProvider)
            and "face_recognition" in self._stage_overrides
        ):
            face_cached = self.get_face_recognition()
        face_inst = face_cached if isinstance(face_cached, BaseFaceProvider) else None
        asd_cfg = StageProviderConfig(
            provider_id="lr_asd",
            model_name="lr-asd-ava",
            device=self.profile.face_recognition.device,
        )
        provider = LRASDActiveSpeakerProvider(
            asd_cfg,
            models_dir=self.models_dir,
            secrets=self.secrets,
            face_provider=face_inst,
        )
        self._instances["active_speaker"] = provider
        return provider

    def get_gender_classifier(self) -> BaseGenderClassifierProvider:
        """Resolve `gender_classifier` and verify it implements `BaseGenderClassifierProvider`."""
        provider = self.get("gender_classifier")
        if not isinstance(provider, BaseGenderClassifierProvider):
            raise ProviderError(
                "Provider for 'gender_classifier' does not implement BaseGenderClassifierProvider"
            )
        return provider

    def get_llm(self) -> BaseLLMProvider:
        """Resolve `llm` and verify it implements `BaseLLMProvider`."""
        provider = self.get("llm")
        if not isinstance(provider, BaseLLMProvider):
            raise ProviderError("Provider for 'llm' does not implement BaseLLMProvider")
        return provider

    def get_face_recognition(self) -> BaseFaceProvider:
        """Resolve `face_recognition` and verify it implements `BaseFaceProvider`."""
        provider = self.get("face_recognition")
        if not isinstance(provider, BaseFaceProvider):
            raise ProviderError(
                "Provider for 'face_recognition' does not implement BaseFaceProvider"
            )
        return provider

    def get_voiceprint(self) -> BaseVoiceprintProvider:
        """Resolve `voiceprint` and verify it implements `BaseVoiceprintProvider`."""
        provider = self.get("voiceprint")
        if not isinstance(provider, BaseVoiceprintProvider):
            raise ProviderError(
                "Provider for 'voiceprint' does not implement BaseVoiceprintProvider"
            )
        return provider

    def get_accentizer(self) -> BaseAccentizerProvider:
        """Resolve `accentizer` and verify it implements `BaseAccentizerProvider`."""
        provider = self.get("accentizer")
        if not isinstance(provider, BaseAccentizerProvider):
            raise ProviderError(
                "Provider for 'accentizer' does not implement BaseAccentizerProvider"
            )
        return provider

    def get_tts(self) -> BaseTTSProvider:
        """Resolve `tts` and verify it implements `BaseTTSProvider`."""
        provider = self.get("tts")
        if not isinstance(provider, BaseTTSProvider):
            raise ProviderError("Provider for 'tts' does not implement BaseTTSProvider")
        return provider

    @staticmethod
    def is_cuda_oom(exc: BaseException) -> bool:
        """Return True when *exc* represents a PyTorch/CUDA OutOfMemoryError."""
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            cuda_mod = getattr(torch_mod, "cuda", None)
            oom_cls = getattr(cuda_mod, "OutOfMemoryError", None) if cuda_mod else None
            if isinstance(oom_cls, type) and isinstance(exc, oom_cls):
                return True
        msg = str(exc).lower()
        return "out of memory" in msg and ("cuda" in msg or "cuda" in type(exc).__name__.lower())

    def should_unload(self, stage_key: str) -> bool:
        """Return True when *stage_key* should be unloaded under `profile.vram_policy`."""
        policy = self.profile.vram_policy
        if policy == "resident_80gb":
            return False
        if policy == "balanced_40gb":
            return stage_key in HEAVY_VRAM_STAGES
        return True

    def maybe_unload(
        self,
        stage_key: str,
        provider: BaseProvider | None = None,
        *,
        force: bool = False,
    ) -> bool:
        """Unload *provider* if required by `vram_policy` (or *force*=True)."""
        if not force and not self.should_unload(stage_key):
            return False
        target = provider if provider is not None else self._instances.get(stage_key)
        if target is None:
            return False
        unload_fn = getattr(target, "unload", None)
        if callable(unload_fn):
            unload_fn()
        return True

    def unload_all(self) -> None:
        """Unload every cached provider instance and release GPU memory."""
        for instance in list(self._instances.values()):
            unload_fn = getattr(instance, "unload", None)
            if callable(unload_fn):
                unload_fn()
        _release_gpu_memory()

    def handle_cuda_oom(self) -> None:
        """Emergency GPU memory cleanup when a CUDA OOM occurs."""
        self.unload_all()

    def healthcheck_all(
        self,
        stage_keys: Sequence[str] | None = None,
    ) -> dict[str, tuple[bool, str]]:
        """Run `healthcheck()` across specified (or all) registered stages."""
        keys = list(stage_keys) if stage_keys is not None else list(self.profile.all_stages())
        results: dict[str, tuple[bool, str]] = {}
        for key in keys:
            try:
                provider = self.get(key)
                results[key] = provider.healthcheck()
            except ProviderError as exc:
                results[key] = (False, str(exc))
        return results
