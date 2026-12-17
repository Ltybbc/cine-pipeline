"""ASR and speaker diarization providers for Stage S03 and S03b."""

from __future__ import annotations

import contextlib
import functools
import gc
import importlib
import importlib.util
import inspect
import io
import json
import os
import re
import sys
import wave
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import numpy.typing as npt

from cine_pipeline.http_client import make_http_client, openai_endpoint_url
from cine_pipeline.providers.base import (
    BaseProvider,
    ProviderError,
    ProviderNotAvailableError,
    load_audio_for_pyannote,
    patch_torchaudio_soundfile_fallback,
)
from cine_pipeline.schemas import (
    ProviderMode,
    SpeakerTurn,
    TranscriptSegment,
    WordTimestamp,
)


def _release_gpu_memory() -> None:
    """Run garbage collection and clear PyTorch CUDA cache if `torch` is already loaded."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is not None and bool(cuda.is_available()):
        cuda.empty_cache()


def _is_cuda_available() -> bool:
    """Detect CUDA availability via torch or ctranslate2 without failing on CPU-only hosts."""
    try:
        torch_mod = importlib.import_module("torch")
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and bool(cuda.is_available()):
            return True
    except Exception:
        pass

    try:
        ct2 = importlib.import_module("ctranslate2")
        get_count = getattr(ct2, "get_cuda_device_count", None)
        if callable(get_count) and int(get_count()) > 0:
            return True
    except Exception:
        pass

    return False


class BaseASRProvider(BaseProvider, ABC):
    """Abstract interface for primary ASR transcription providers."""

    @abstractmethod
    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = "en",
        hotwords: str | None = None,
    ) -> list[TranscriptSegment]:
        """Transcribe *audio_path* into timestamped `TranscriptSegment` items."""

    def unload(self) -> None:
        """Release cached model references and free GPU memory if loaded."""
        _release_gpu_memory()


PARAKEET_V3_SUPPORTED_LANGUAGES: frozenset[str] = frozenset(
    {
        "en",
        "bg",
        "hr",
        "cs",
        "da",
        "nl",
        "et",
        "fi",
        "fr",
        "de",
        "el",
        "hu",
        "it",
        "lv",
        "lt",
        "mt",
        "pl",
        "pt",
        "ro",
        "sk",
        "sl",
        "es",
        "sv",
        "ru",
        "uk",
    }
)


class BaseASRArbiterProvider(BaseProvider, ABC):
    """Abstract interface for secondary ASR arbitration / verification providers."""

    @abstractmethod
    def recognize(self, audio_path: Path, *, language: str | None = None) -> str:
        """Recognize speech in a short *audio_path* clip and return plain text."""

    def unload(self) -> None:
        """Release cached model references and free GPU memory if loaded."""
        _release_gpu_memory()


DEFAULT_PYANNOTE_CLUSTERING_THRESHOLD = 0.58
DEFAULT_PYANNOTE_CLUSTERING_FA = 0.10
DEFAULT_PYANNOTE_CLUSTERING_FB = 0.75
DEFAULT_DIARIZEN_MODEL_NAME = "BUT-FIT/diarizen-wavlm-large-s80-md-v2"
DEFAULT_DIARIZEN_CLUSTERING_THRESHOLD = 0.65
DEFAULT_DIARIZEN_CLUSTERING_FA = 0.07
DEFAULT_DIARIZEN_CLUSTERING_FB = 0.85
_SPEAKER_NUM_RE = re.compile(r"^speaker[_-]?(\d+)$", re.IGNORECASE)


class BaseDiarizationProvider(BaseProvider, ABC):
    """Abstract interface for speaker diarization providers."""

    @abstractmethod
    def diarize(
        self,
        audio_path: Path,
        *,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        clustering_threshold: float | None = None,
    ) -> list[SpeakerTurn]:
        """Diarize *audio_path* into sorted `SpeakerTurn` intervals."""

    def unload(self) -> None:
        """Release cached pipeline references and free GPU memory if loaded."""
        _release_gpu_memory()


class BaseGenderClassifierProvider(BaseProvider, ABC):
    """Abstract interface for voice-based speaker gender classification."""

    @abstractmethod
    def classify_gender(self, audio_path: Path) -> tuple[str, float]:
        """Classify *audio_path* and return `(gender, confidence)` in `male`/`female`/`unknown`."""

    def unload(self) -> None:
        """Release cached ONNX/model session and free memory if loaded."""
        _release_gpu_memory()


_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0600-\u06FF\u0590-\u05FF]"
)
_ASCII_LATIN_RE = re.compile(r"[A-Za-z]")


def filter_hotwords_for_language(hotwords: str | None, language: str | None = "en") -> str | None:
    """Filter comma-separated *hotwords* to match *language* script (ASCII Latin for `en`)."""
    if not hotwords or not hotwords.strip():
        return None
    norm_lang = (language or "").strip().lower()
    if not norm_lang or not norm_lang.startswith("en"):
        return hotwords.strip()

    kept: list[str] = []
    seen: set[str] = set()
    for raw_term in hotwords.split(","):
        term = raw_term.strip()
        if not term:
            continue
        if _NON_LATIN_SCRIPT_RE.search(term):
            continue
        if not _ASCII_LATIN_RE.search(term):
            continue
        key = term.lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append(term)
    return ", ".join(kept) if kept else None


class FasterWhisperProvider(BaseASRProvider):
    """Local `faster-whisper` primary ASR provider with strict anti-hallucination defaults."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._batched_model: Any = None

    def unload(self) -> None:
        """Drop cached `WhisperModel` / `BatchedInferencePipeline` and release GPU memory."""
        self._batched_model = None
        self._model = None
        super().unload()

    def _resolve_batch_size(self) -> int:
        raw_batch = self.config.batch_size
        if raw_batch is None:
            raw_batch = self.config.extra_params.get("batch_size")
        if raw_batch is None:
            return 1
        return max(1, int(raw_batch))

    def _resolve_device_and_compute(self) -> tuple[str, str]:
        configured_device = self.config.device.strip().lower()
        if configured_device == "auto":
            use_cuda = _is_cuda_available()
            device = "cuda" if use_cuda else "cpu"
        elif configured_device == "cuda":
            device = "cuda"
        else:
            device = "cpu"

        default_compute = "float16" if device == "cuda" else "int8"
        raw_compute = self.config.extra_params.get("compute_type")
        compute_type = (
            raw_compute.strip()
            if isinstance(raw_compute, str) and raw_compute.strip()
            else default_compute
        )
        return device, compute_type

    def healthcheck(self) -> tuple[bool, str]:
        """Verify `faster_whisper` is importable and any local CTranslate2 path exists."""
        if importlib.util.find_spec("faster_whisper") is None:
            return (False, "faster-whisper package not installed (install extra [ml])")

        try:
            weights_path = self.resolve_weights_path()
        except ValueError as exc:
            return (False, str(exc))

        if weights_path is not None and not weights_path.exists():
            return (False, f"Configured local CTranslate2 path missing: {weights_path.as_posix()}")

        device, compute_type = self._resolve_device_and_compute()
        return (True, f"faster-whisper ready ({self.config.model_name}, {device}/{compute_type})")

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            fw_mod = importlib.import_module("faster_whisper")
            whisper_cls: Any = fw_mod.WhisperModel
        except ImportError as exc:
            raise ProviderNotAvailableError(
                "faster-whisper is not installed; install with `uv sync --extra ml`"
            ) from exc

        device, compute_type = self._resolve_device_and_compute()
        weights_path = self.resolve_weights_path()
        if weights_path is not None:
            if not weights_path.exists():
                raise ProviderNotAvailableError(
                    f"Local CTranslate2 model path not found: {weights_path.as_posix()}"
                )
            self._model = whisper_cls(
                str(weights_path),
                device=device,
                compute_type=compute_type,
            )
        else:
            download_root = self.models_dir / "faster_whisper"
            download_root.mkdir(parents=True, exist_ok=True)
            model_name = self.config.model_name or "large-v3-turbo"
            self._model = whisper_cls(
                model_name,
                device=device,
                compute_type=compute_type,
                download_root=str(download_root),
            )
        return self._model

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = "en",
        hotwords: str | None = None,
        vad_filter: bool = True,
        vad_parameters: dict[str, Any] | None = None,
        condition_on_previous_text: bool = False,
        hallucination_silence_threshold: float | None = 2.0,
    ) -> list[TranscriptSegment]:
        """Run `WhisperModel` or `BatchedInferencePipeline` with anti-hallucination flags."""
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found for ASR: {audio_path.as_posix()}")

        model = self._load_model()
        batch_size = self._resolve_batch_size()
        raw_lang = (language or "").strip().lower()
        eff_language: str | None = None if (not raw_lang or raw_lang == "auto") else raw_lang
        transcribe_kwargs: dict[str, Any] = {
            "language": eff_language,
            "vad_filter": vad_filter,
            "condition_on_previous_text": condition_on_previous_text,
            "word_timestamps": True,
            "compression_ratio_threshold": 2.4,
            "log_prob_threshold": -1.0,
            "no_speech_threshold": 0.6,
        }
        if vad_filter:
            transcribe_kwargs["vad_parameters"] = (
                dict(vad_parameters)
                if vad_parameters is not None
                else {
                    "min_silence_duration_ms": 700,
                    "max_speech_duration_s": 12.0,
                    "speech_pad_ms": 250,
                }
            )
        if hallucination_silence_threshold is not None:
            transcribe_kwargs["hallucination_silence_threshold"] = (
                hallucination_silence_threshold
            )
        if "beam_size" in self.config.extra_params:
            transcribe_kwargs["beam_size"] = int(self.config.extra_params["beam_size"])

        raw_hotwords = (
            hotwords if hotwords is not None else self.config.extra_params.get("hotwords")
        )
        filtered_hotwords = filter_hotwords_for_language(
            raw_hotwords if isinstance(raw_hotwords, str) else None,
            language=eff_language or "auto",
        )
        if filtered_hotwords:
            transcribe_kwargs["hotwords"] = filtered_hotwords

        runner: Any = model
        if batch_size > 1:
            fw_mod = sys.modules.get("faster_whisper")
            batched_cls = getattr(fw_mod, "BatchedInferencePipeline", None) if fw_mod else None
            if callable(batched_cls):
                if self._batched_model is None:
                    self._batched_model = batched_cls(model=model)
                runner = self._batched_model
                transcribe_kwargs["batch_size"] = batch_size

        try:
            sig = inspect.signature(runner.transcribe)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if not accepts_var_kw:
                supported = set(sig.parameters.keys())
                transcribe_kwargs = {
                    k: v for k, v in transcribe_kwargs.items() if k in supported
                }
        except (TypeError, ValueError):
            pass

        segments_iter, _info = runner.transcribe(str(audio_path), **transcribe_kwargs)

        results: list[TranscriptSegment] = []
        for idx, seg in enumerate(segments_iter):
            start = max(0.0, float(getattr(seg, "start", 0.0)))
            end = max(start, float(getattr(seg, "end", start)))
            text = str(getattr(seg, "text", "")).strip()

            raw_words = getattr(seg, "words", None)
            words: list[WordTimestamp] = []
            if raw_words:
                for w in raw_words:
                    w_start = max(0.0, float(getattr(w, "start", start)))
                    w_end = max(w_start, float(getattr(w, "end", w_start)))
                    raw_prob = getattr(w, "probability", None)
                    prob: float | None = None
                    if raw_prob is not None:
                        prob = min(1.0, max(0.0, float(raw_prob)))
                    words.append(
                        WordTimestamp(
                            start=w_start,
                            end=w_end,
                            word=str(getattr(w, "word", "")),
                            probability=prob,
                        )
                    )

            avg_logprob = getattr(seg, "avg_logprob", None)
            compression_ratio = getattr(seg, "compression_ratio", None)
            no_speech_prob = getattr(seg, "no_speech_prob", None)

            results.append(
                TranscriptSegment(
                    id=idx,
                    start=start,
                    end=end,
                    text=text,
                    avg_logprob=float(avg_logprob) if avg_logprob is not None else None,
                    compression_ratio=(
                        float(compression_ratio) if compression_ratio is not None else None
                    ),
                    no_speech_prob=(
                        float(no_speech_prob) if no_speech_prob is not None else None
                    ),
                    words=words,
                    source="asr",
                )
            )
        return results


class OnnxParakeetArbiterProvider(BaseASRArbiterProvider):
    """Local `onnx-asr` Parakeet TDT arbiter provider (`nemo-parakeet-tdt-0.6b-v3`)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None

    def unload(self) -> None:
        """Drop cached `onnx_asr` model and release memory."""
        self._model = None
        super().unload()

    def healthcheck(self) -> tuple[bool, str]:
        """Verify `onnx_asr` is importable and any custom ONNX weights path exists."""
        if importlib.util.find_spec("onnx_asr") is None:
            return (False, "onnx-asr package not installed (install extra [ml])")

        try:
            weights_path = self.resolve_weights_path()
        except ValueError as exc:
            return (False, str(exc))

        if weights_path is not None and not weights_path.exists():
            return (False, f"Configured ONNX model path missing: {weights_path.as_posix()}")

        return (True, f"onnx-asr ready ({self.config.model_name})")

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            onnx_mod = importlib.import_module("onnx_asr")
        except ImportError as exc:
            raise ProviderNotAvailableError(
                "onnx-asr is not installed; install with `uv sync --extra ml`"
            ) from exc

        model_name = self.config.model_name or "nemo-parakeet-tdt-0.6b-v3"
        weights_path = self.resolve_weights_path()
        if weights_path is not None:
            if not weights_path.exists():
                raise ProviderNotAvailableError(
                    f"Local ONNX weights path not found: {weights_path.as_posix()}"
                )
            model_dir = weights_path.parent if weights_path.is_file() else weights_path
            self._model = onnx_mod.load_model(model_name, str(model_dir))
        else:
            self._model = onnx_mod.load_model(model_name)
        return self._model

    def recognize(self, audio_path: Path, *, language: str | None = None) -> str:
        """Recognize speech in *audio_path* (expected <=25s mono 16 kHz WAV)."""
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio clip not found for arbiter: {audio_path.as_posix()}")

        if language is not None:
            norm_lang = language.strip().lower()
            if (
                norm_lang
                and norm_lang != "auto"
                and norm_lang not in PARAKEET_V3_SUPPORTED_LANGUAGES
            ):
                return ""

        model = self._load_model()
        raw = model.recognize(str(audio_path))
        if isinstance(raw, list):
            return " ".join(str(item).strip() for item in raw if str(item).strip()).strip()
        return str(raw).strip()


class OpenAICompatASRProvider(BaseASRProvider):
    """Optional OpenAI-compatible `/v1/audio/transcriptions` ASR adapter."""

    def _resolve_secret_key_name(self) -> str:
        return self.config.secret_name or "OPENAI_API_KEY"

    def _resolve_api_key(self) -> str | None:
        key_name = self._resolve_secret_key_name()
        if self.secrets is not None:
            return self.secrets.get(key_name)
        raw = os.environ.get(key_name)
        return raw.strip() if raw and raw.strip() else None

    def _transcriptions_url(self) -> str:
        base = (self.config.api_base_url or "").strip().rstrip("/")
        if not base:
            raise ProviderError("api_base_url is required for OpenAICompatASRProvider")
        return openai_endpoint_url(base, "audio/transcriptions")

    def healthcheck(self) -> tuple[bool, str]:
        """Verify base URL and optional secret availability (without exposing keys)."""
        if not self.config.api_base_url or not self.config.api_base_url.strip():
            return (False, "api_base_url is not configured for openai_compat ASR")

        if (
            self.config.mode == ProviderMode.EXTERNAL_API or self.config.secret_name is not None
        ) and not self._resolve_api_key():
            return (
                False,
                f"Missing secret '{self._resolve_secret_key_name()}' for external ASR API",
            )

        return (True, f"openai_compat ASR configured ({self.config.model_name})")

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = "en",
        hotwords: str | None = None,
    ) -> list[TranscriptSegment]:
        """Submit audio to `/v1/audio/transcriptions` and parse `verbose_json` segments."""
        del hotwords
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found for ASR: {audio_path.as_posix()}")

        url = self._transcriptions_url()
        api_key = self._resolve_api_key()
        if self.config.mode == ProviderMode.EXTERNAL_API and not api_key:
            raise ProviderError(
                f"Missing required secret '{self._resolve_secret_key_name()}' for external ASR"
            )

        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        raw_lang = (language or "").strip().lower()
        eff_language: str | None = None if (not raw_lang or raw_lang == "auto") else raw_lang
        form_data: dict[str, str] = {
            "model": self.config.model_name,
            "response_format": "verbose_json",
        }
        if eff_language is not None:
            form_data["language"] = eff_language

        timeout_sec = float(self.config.extra_params.get("timeout_sec", 120.0))
        with (
            make_http_client(url, timeout=timeout_sec, headers=headers) as client,
            audio_path.open("rb") as audio_handle,
        ):
            try:
                resp = client.post(
                    url,
                    files={"file": (audio_path.name, audio_handle, "audio/wav")},
                    data=form_data,
                )
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                raise ProviderError(
                    f"OpenAI-compat ASR request failed: {type(exc).__name__}"
                ) from exc

        payload = resp.json()
        if not isinstance(payload, dict):
            raise ProviderError("OpenAI-compat ASR returned non-object JSON payload")

        raw_segments = payload.get("segments")
        results: list[TranscriptSegment] = []
        if isinstance(raw_segments, list) and raw_segments:
            for idx, item in enumerate(raw_segments):
                if not isinstance(item, dict):
                    continue
                start = max(0.0, float(item.get("start", 0.0)))
                end = max(start, float(item.get("end", start)))
                text = str(item.get("text", "")).strip()
                avg_logprob = item.get("avg_logprob")
                compression_ratio = item.get("compression_ratio")
                no_speech_prob = item.get("no_speech_prob")
                results.append(
                    TranscriptSegment(
                        id=idx,
                        start=start,
                        end=end,
                        text=text,
                        avg_logprob=float(avg_logprob) if avg_logprob is not None else None,
                        compression_ratio=(
                            float(compression_ratio) if compression_ratio is not None else None
                        ),
                        no_speech_prob=(
                            float(no_speech_prob) if no_speech_prob is not None else None
                        ),
                        source="asr",
                    )
                )
            return results

        full_text = str(payload.get("text", "")).strip()
        if not full_text:
            return []
        duration = max(0.0, float(payload.get("duration") or 0.0))
        return [
            TranscriptSegment(
                id=0,
                start=0.0,
                end=duration,
                text=full_text,
                source="asr",
            )
        ]


class PyannoteDiarizationProvider(BaseDiarizationProvider):
    """Local `pyannote/speaker-diarization-community-1` provider (v4 `token=` API)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pipeline: Any = None

    def unload(self) -> None:
        """Drop cached pyannote pipeline and release GPU memory."""
        self._pipeline = None
        super().unload()

    def _resolve_hf_token(self) -> str | None:
        key_name = self.config.secret_name or "HF_TOKEN"
        if self.secrets is not None:
            return self.secrets.get(key_name)
        raw = os.environ.get(key_name)
        return raw.strip() if raw and raw.strip() else None

    def healthcheck(self) -> tuple[bool, str]:
        """Verify `pyannote.audio` is installed and token or local weights are available."""
        if importlib.util.find_spec("pyannote.audio") is None:
            return (False, "pyannote.audio package not installed (install extra [ml])")

        try:
            weights_path = self.resolve_weights_path()
        except ValueError as exc:
            return (False, str(exc))

        if weights_path is not None:
            if not weights_path.exists():
                return (False, f"Configured pyannote weights missing: {weights_path.as_posix()}")
            return (True, f"pyannote ready (local: {weights_path.name})")

        if not self._resolve_hf_token():
            return (False, "HF_TOKEN not set for gated pyannote/speaker-diarization-community-1")

        return (True, f"pyannote ready ({self.config.model_name})")

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline

        try:
            pyannote_mod = importlib.import_module("pyannote.audio")
            pipeline_cls: Any = pyannote_mod.Pipeline
        except ImportError as exc:
            raise ProviderNotAvailableError(
                "pyannote.audio is not installed; install with `uv sync --extra ml`"
            ) from exc

        weights_path = self.resolve_weights_path()
        hf_token = self._resolve_hf_token()
        if weights_path is not None:
            if not weights_path.exists():
                raise ProviderNotAvailableError(
                    f"Local pyannote model path not found: {weights_path.as_posix()}"
                )
            source = str(weights_path)
        else:
            source = self.config.model_name or "pyannote/speaker-diarization-community-1"

        if hf_token is not None:
            pipeline = pipeline_cls.from_pretrained(source, token=hf_token)
        else:
            pipeline = pipeline_cls.from_pretrained(source)

        self._configure_pipeline_clustering(pipeline)

        configured_device = self.config.device.strip().lower()
        wants_cuda = configured_device == "cuda" or (
            configured_device == "auto" and _is_cuda_available()
        )
        if wants_cuda:
            try:
                torch_mod = importlib.import_module("torch")
                if bool(torch_mod.cuda.is_available()) and hasattr(pipeline, "to"):
                    pipeline.to(torch_mod.device("cuda"))
            except Exception:
                pass

        self._pipeline = pipeline
        return self._pipeline

    def _configure_pipeline_clustering(
        self,
        pipeline: Any,
        *,
        threshold_override: float | None = None,
    ) -> float | None:
        """Configure community-1 VBx clustering parameters (`threshold`, `Fa`, `Fb`)."""
        instantiate_fn = getattr(pipeline, "instantiate", None)
        parameters_fn = getattr(pipeline, "parameters", None)
        if not callable(instantiate_fn) or not callable(parameters_fn):
            return None

        try:
            current_params = parameters_fn(instantiated=True)
        except TypeError:
            try:
                current_params = parameters_fn()
            except Exception:
                return None
        except Exception:
            return None

        if not isinstance(current_params, dict):
            return None
        clustering = current_params.get("clustering")
        if not isinstance(clustering, dict):
            return None

        prev_threshold = (
            float(clustering["threshold"])
            if "threshold" in clustering and clustering["threshold"] is not None
            else None
        )
        updated_clustering = dict(clustering)
        changed = False

        has_explicit_thresh = "clustering_threshold" in self.config.extra_params
        raw_thresh = (
            threshold_override
            if threshold_override is not None
            else self.config.extra_params.get(
                "clustering_threshold", DEFAULT_PYANNOTE_CLUSTERING_THRESHOLD
            )
        )
        if raw_thresh is not None and "threshold" in updated_clustering:
            target_thresh = float(raw_thresh)
            existing_thresh = float(updated_clustering["threshold"])
            if (
                threshold_override is not None
                or has_explicit_thresh
                or existing_thresh > target_thresh
            ) and abs(existing_thresh - target_thresh) > 1e-9:
                updated_clustering["threshold"] = target_thresh
                changed = True

        for extra_key, param_key, default_val, caster in (
            ("clustering_fa", "Fa", DEFAULT_PYANNOTE_CLUSTERING_FA, float),
            ("clustering_fb", "Fb", DEFAULT_PYANNOTE_CLUSTERING_FB, float),
            ("clustering_min_cluster_size", "min_cluster_size", None, int),
        ):
            if param_key not in updated_clustering:
                continue
            val = self.config.extra_params.get(extra_key, default_val)
            if val is not None:
                cast_val = caster(val)
                if updated_clustering[param_key] != cast_val:
                    updated_clustering[param_key] = cast_val
                    changed = True

        if changed:
            instantiate_fn({**current_params, "clustering": updated_clustering})
        return prev_threshold

    def _resolve_speaker_bounds(
        self,
        *,
        min_speakers: int | None,
        max_speakers: int | None,
    ) -> dict[str, int]:
        raw_min = (
            min_speakers
            if min_speakers is not None
            else self.config.extra_params.get("min_speakers")
        )
        raw_max = (
            max_speakers
            if max_speakers is not None
            else self.config.extra_params.get("max_speakers")
        )
        eff_min = int(raw_min) if raw_min is not None else None
        eff_max = int(raw_max) if raw_max is not None else None

        if eff_min is not None and eff_min < 1:
            raise ValueError(f"min_speakers must be >= 1, got {eff_min}")
        if eff_max is not None and eff_max < 1:
            raise ValueError(f"max_speakers must be >= 1, got {eff_max}")
        if eff_min is not None and eff_max is not None and eff_min > eff_max:
            raise ValueError(
                f"min_speakers ({eff_min}) must be <= max_speakers ({eff_max})"
            )

        kwargs: dict[str, int] = {}
        if eff_min is not None:
            kwargs["min_speakers"] = eff_min
        if eff_max is not None:
            kwargs["max_speakers"] = eff_max

        raw_num = self.config.extra_params.get("num_speakers")
        if raw_num is not None and not kwargs:
            eff_num = int(raw_num)
            if eff_num < 1:
                raise ValueError(f"num_speakers must be >= 1, got {eff_num}")
            kwargs["num_speakers"] = eff_num

        return kwargs

    def diarize(
        self,
        audio_path: Path,
        *,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        clustering_threshold: float | None = None,
    ) -> list[SpeakerTurn]:
        """Run diarization, preferring `exclusive_speaker_diarization`."""
        if not audio_path.exists():
            raise FileNotFoundError(
                f"Audio file not found for diarization: {audio_path.as_posix()}"
            )

        call_kwargs = self._resolve_speaker_bounds(
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
        pipeline = self._load_pipeline()
        audio_input = load_audio_for_pyannote(audio_path)

        prev_threshold: float | None = None
        if clustering_threshold is not None:
            prev_threshold = self._configure_pipeline_clustering(
                pipeline, threshold_override=clustering_threshold
            )
        try:
            output = pipeline(audio_input, **call_kwargs) if call_kwargs else pipeline(audio_input)
        finally:
            if clustering_threshold is not None and prev_threshold is not None:
                self._configure_pipeline_clustering(pipeline, threshold_override=prev_threshold)

        annotation = getattr(output, "exclusive_speaker_diarization", None)
        if annotation is None:
            annotation = getattr(output, "speaker_diarization", None)
        if annotation is None:
            annotation = output

        turns: list[SpeakerTurn] = []
        itertracks_fn = getattr(annotation, "itertracks", None)
        if callable(itertracks_fn):
            for segment, _track, speaker in itertracks_fn(yield_label=True):
                start = max(0.0, float(getattr(segment, "start", 0.0)))
                end = max(start, float(getattr(segment, "end", start)))
                turns.append(SpeakerTurn(start=start, end=end, speaker=str(speaker)))
        else:
            for item in annotation:
                if not isinstance(item, tuple):
                    continue
                if len(item) == 2:
                    segment, speaker = item
                elif len(item) >= 3:
                    segment, speaker = item[0], item[-1]
                else:
                    continue
                start = max(0.0, float(getattr(segment, "start", 0.0)))
                end = max(start, float(getattr(segment, "end", start)))
                turns.append(SpeakerTurn(start=start, end=end, speaker=str(speaker)))

        turns.sort(key=lambda t: (t.start, t.end, t.speaker))
        return turns


def _normalize_diarizen_speaker_label(raw_speaker: Any) -> str:
    text = str(raw_speaker).strip()
    if not text:
        return "SPEAKER_00"
    if text.isdigit():
        return f"SPEAKER_{int(text):02d}"
    match = _SPEAKER_NUM_RE.match(text)
    if match is not None:
        return f"SPEAKER_{int(match.group(1)):02d}"
    return text


def _override_pipeline_clustering_threshold(
    pipeline: Any,
    threshold: float,
) -> float | None:
    """Temporarily set clustering `threshold` via `instantiate`, returning previous value."""
    instantiate_fn = getattr(pipeline, "instantiate", None)
    parameters_fn = getattr(pipeline, "parameters", None)
    if not callable(instantiate_fn) or not callable(parameters_fn):
        return None
    try:
        current = parameters_fn(instantiated=True)
    except TypeError:
        try:
            current = parameters_fn()
        except Exception:
            return None
    except Exception:
        return None
    if not isinstance(current, dict):
        return None
    clustering = current.get("clustering")
    if not isinstance(clustering, dict) or "threshold" not in clustering:
        return None
    prev = float(clustering["threshold"]) if clustering["threshold"] is not None else None
    updated = dict(clustering)
    updated["threshold"] = float(threshold)
    instantiate_fn({**current, "clustering": updated})
    return prev


def _build_diarizen_pyannote4_pipeline(
    diarizen_hub: Path,
    embedding_model: str,
    *,
    batch_size: int = 8,
    extra_params: Mapping[str, Any] | None = None,
) -> Any:
    """Build a `pyannote.audio 4.x` compatible DiariZen WavLM-Conformer pipeline."""
    toml_mod = importlib.import_module("toml")
    torch_mod = importlib.import_module("torch")
    nn_mod = importlib.import_module("torch.nn")
    ndimage_mod = importlib.import_module("scipy.ndimage")
    py_model_mod = importlib.import_module("pyannote.audio.core.model")
    py_task_mod = importlib.import_module("pyannote.audio.core.task")
    py_plda_mod = importlib.import_module("pyannote.audio.core.plda")
    py_pipe_mod = importlib.import_module("pyannote.audio.pipelines")
    py_rf_mod = importlib.import_module("pyannote.audio.utils.receptive_field")
    dz_conformer_mod = importlib.import_module("diarizen.models.module.conformer")
    dz_wav2vec_mod = importlib.import_module("diarizen.models.module.wav2vec2.model")
    dz_cfg_mod = importlib.import_module("diarizen.models.module.wavlm_config")

    PyannoteModel: Any = py_model_mod.Model
    SpeakerDiarizationBase: Any = py_pipe_mod.SpeakerDiarization

    cfg = toml_mod.load((diarizen_hub / "config.toml").as_posix())
    model_args = dict(cfg["model"]["args"])
    inf_args = dict(cfg.get("inference", {}).get("args", {}))
    clustering_args = dict(cfg.get("clustering", {}).get("args", {}))

    class _DiariZenWavLMConformer(PyannoteModel):  # type: ignore[misc]
        def __init__(self, **kwargs: Any) -> None:
            sample_rate = int(kwargs.get("sample_rate", 16000))
            chunk_size = int(kwargs.get("chunk_size", 16))
            max_spk_chunk = int(kwargs.get("max_speakers_per_chunk", 4))
            max_spk_frame = int(kwargs.get("max_speakers_per_frame", 4))
            super().__init__(sample_rate=sample_rate, num_channels=1)
            self.specifications = py_task_mod.Specifications(
                problem=py_task_mod.Problem.MONO_LABEL_CLASSIFICATION,
                resolution=py_task_mod.Resolution.FRAME,
                duration=float(chunk_size),
                min_duration=None,
                warm_up=(0.0, 0.0),
                classes=[f"speaker#{i + 1}" for i in range(max_spk_chunk)],
                powerset_max_classes=max_spk_frame,
                permutation_invariant=True,
            )
            self.chunk_size = chunk_size
            self.sample_rate = sample_rate
            self.selected_channel = int(kwargs.get("selected_channel", 0))
            wavlm_cfg = dz_cfg_mod.get_config(str(kwargs["wavlm_src"]))
            self.wavlm_model = dz_wav2vec_mod.wav2vec2_model(**wavlm_cfg)
            self.weight_sum = nn_mod.Linear(int(kwargs["wavlm_layer_num"]), 1, bias=False)
            attn_in = int(kwargs["attention_in"])
            self.proj = nn_mod.Linear(int(kwargs["wavlm_feat_dim"]), attn_in)
            self.lnorm = nn_mod.LayerNorm(attn_in)
            self.conformer = dz_conformer_mod.ConformerEncoder(
                attention_in=attn_in,
                ffn_hidden=int(kwargs["ffn_hidden"]),
                num_head=int(kwargs["num_head"]),
                num_layer=int(kwargs["num_layer"]),
                kernel_size=int(kwargs.get("kernel_size", 31)),
                dropout=float(kwargs.get("dropout", 0.1)),
                use_posi=bool(kwargs.get("use_posi", False)),
                output_activate_function=kwargs.get("output_activate_function", False),
            )
            self.classifier = nn_mod.Linear(attn_in, self.dimension)
            self.activation = self.default_activation()

        @property
        def dimension(self) -> int:
            if self.specifications.powerset:
                return int(self.specifications.num_powerset_classes)
            return len(self.specifications.classes)

        @functools.lru_cache  # noqa: B019
        def num_frames(self, num_samples: int) -> int:
            return int(
                py_rf_mod.multi_conv_num_frames(
                    num_samples,
                    kernel_size=[10, 3, 3, 3, 3, 2, 2],
                    stride=[5, 2, 2, 2, 2, 2, 2],
                    padding=[0] * 7,
                    dilation=[1] * 7,
                )
            )

        def receptive_field_size(self, num_frames: int = 1) -> int:
            return int(
                py_rf_mod.multi_conv_receptive_field_size(
                    num_frames,
                    kernel_size=[10, 3, 3, 3, 3, 2, 2],
                    stride=[5, 2, 2, 2, 2, 2, 2],
                    padding=[0] * 7,
                    dilation=[1] * 7,
                )
            )

        def receptive_field_center(self, frame: int = 0) -> int:
            return int(
                py_rf_mod.multi_conv_receptive_field_center(
                    frame,
                    kernel_size=[10, 3, 3, 3, 3, 2, 2],
                    stride=[5, 2, 2, 2, 2, 2, 2],
                    padding=[0] * 7,
                    dilation=[1] * 7,
                )
            )

        def forward(self, waveforms: Any) -> Any:
            waveforms = waveforms[:, self.selected_channel, :]
            layer_reps, _ = self.wavlm_model.extract_features(waveforms)
            feat = torch_mod.squeeze(self.weight_sum(torch_mod.stack(layer_reps, dim=-1)), -1)
            out = self.conformer(self.lnorm(self.proj(feat)))
            return self.activation(self.classifier(out))

    class _DiariZenCompatPipeline(SpeakerDiarizationBase):  # type: ignore[misc]
        def __init__(self, *args: Any, apply_median_filtering: bool = True, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.apply_median_filtering = apply_median_filtering

        def get_segmentations(self, file: Any, hook: Any = None) -> Any:
            segs = super().get_segmentations(file, hook=hook)
            if self.apply_median_filtering:
                segs.data = ndimage_mod.median_filter(segs.data, size=(1, 11, 1), mode="reflect")
            return segs

    model = _DiariZenWavLMConformer(**model_args)
    ckpt = torch_mod.load(
        str(diarizen_hub / "pytorch_model.bin"), map_location="cpu", weights_only=False
    )
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=True)

    emb_model = PyannoteModel.from_pretrained(str(embedding_model))
    plda_dir = diarizen_hub / "plda"
    plda = (
        py_plda_mod.PLDA(
            plda_dir / "xvec_transform.npz",
            plda_dir / "plda.npz",
            lda_dimension=int(clustering_args.get("lda_dim", 128)),
        )
        if plda_dir.is_dir()
        else None
    )

    eff_batch = max(1, int(batch_size))
    pipe = _DiariZenCompatPipeline(
        segmentation=model,
        segmentation_step=float(inf_args.get("segmentation_step", 0.1)),
        embedding=emb_model,
        embedding_exclude_overlap=True,
        plda=plda,
        clustering=str(clustering_args.get("method", "VBxClustering")),
        segmentation_batch_size=eff_batch,
        embedding_batch_size=eff_batch,
        apply_median_filtering=bool(inf_args.get("apply_median_filtering", True)),
    )

    extra = extra_params or {}
    method = str(clustering_args.get("method", "VBxClustering"))
    thresh = float(
        extra.get(
            "clustering_threshold",
            extra.get("ahc_threshold", DEFAULT_DIARIZEN_CLUSTERING_THRESHOLD),
        )
    )
    if method == "AgglomerativeClustering":
        clust_params: dict[str, Any] = {
            "method": "centroid",
            "min_cluster_size": int(clustering_args.get("min_cluster_size", 13)),
            "threshold": thresh,
        }
    else:
        clust_params = {
            "threshold": thresh,
            "Fa": float(extra.get("clustering_fa", DEFAULT_DIARIZEN_CLUSTERING_FA)),
            "Fb": float(extra.get("clustering_fb", DEFAULT_DIARIZEN_CLUSTERING_FB)),
        }
    pipe.instantiate({"segmentation": {"min_duration_off": 0.0}, "clustering": clust_params})
    return pipe


class DiariZenDiarizationProvider(BaseDiarizationProvider):
    """Local `DiariZen` (`BUT-FIT/diarizen-wavlm-large-s80-md-v2`) with Pyannote fallback."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pipeline: Any = None
        self._fallback_provider: PyannoteDiarizationProvider | None = None
        self._uses_pyannote4_adapter: bool = False
        self.last_backend: str = "diarizen"
        self.last_fallback_reason: str | None = None
        patch_torchaudio_soundfile_fallback()

    def unload(self) -> None:
        """Drop cached DiariZen and fallback Pyannote pipelines and release GPU memory."""
        self._pipeline = None
        self._uses_pyannote4_adapter = False
        if self._fallback_provider is not None:
            self._fallback_provider.unload()
            self._fallback_provider = None
        super().unload()

    def _resolve_batch_size(self) -> int:
        raw_batch = self.config.batch_size
        if raw_batch is None:
            raw_batch = self.config.extra_params.get("batch_size")
        if raw_batch is None:
            return 8
        return max(1, int(raw_batch))

    def _resolve_hf_token(self) -> str | None:
        key_name = self.config.secret_name or "HF_TOKEN"
        if self.secrets is not None:
            return self.secrets.get(key_name)
        raw = os.environ.get(key_name)
        return raw.strip() if raw and raw.strip() else None

    def _allow_pyannote_fallback(self) -> bool:
        return bool(self.config.extra_params.get("allow_pyannote_fallback", True))

    def _build_pyannote_fallback(self) -> PyannoteDiarizationProvider:
        if self._fallback_provider is not None:
            return self._fallback_provider
        fallback_model = str(
            self.config.extra_params.get(
                "fallback_model_name", "pyannote/speaker-diarization-community-1"
            )
        )
        fb_extra = {
            k: v
            for k, v in self.config.extra_params.items()
            if k not in ("allow_pyannote_fallback", "fallback_model_name")
        }
        fb_cfg = self.config.model_copy(
            update={
                "provider_id": "pyannote",
                "model_name": fallback_model,
                "local_weights_path": None,
                "extra_params": fb_extra,
            }
        )
        self._fallback_provider = PyannoteDiarizationProvider(
            fb_cfg,
            models_dir=self.models_dir,
            secrets=self.secrets,
        )
        return self._fallback_provider

    @staticmethod
    def _has_local_diarizen_files(directory: Path) -> bool:
        if not directory.is_dir():
            return False
        if (directory / "config.toml").is_file() and (directory / "pytorch_model.bin").is_file():
            return True
        return any(
            p.is_file() and p.suffix in (".bin", ".safetensors", ".pt")
            for p in directory.iterdir()
        )

    def _resolve_model_source(self) -> tuple[str, bool]:
        weights_path = self.resolve_weights_path()
        if weights_path is not None:
            return (str(weights_path), weights_path.exists())
        local_dir = self.models_dir / "diarizen"
        if self._has_local_diarizen_files(local_dir):
            return (str(local_dir), True)
        return (self.config.model_name or DEFAULT_DIARIZEN_MODEL_NAME, True)

    def healthcheck(self) -> tuple[bool, str]:
        """Verify `diarizen` availability or readiness of the Pyannote fallback."""
        try:
            source, local_ok = self._resolve_model_source()
        except ValueError as exc:
            return (False, str(exc))

        if importlib.util.find_spec("diarizen") is not None and local_ok:
            return (True, f"diarizen ready ({self.config.model_name or source})")

        if self._allow_pyannote_fallback():
            fb_ok, fb_detail = self._build_pyannote_fallback().healthcheck()
            if fb_ok:
                return (True, f"diarizen unavailable, pyannote fallback ready ({fb_detail})")
            return (False, f"diarizen not installed and pyannote fallback unavailable: {fb_detail}")

        if not local_ok:
            return (False, f"Configured DiariZen weights missing: {source}")
        return (False, "diarizen package not installed")

    def _resolve_wespeaker_embedding_path(self, local_dir: Path) -> str:
        local_candidates = (
            local_dir / "wespeaker" / "pytorch_model.bin",
            local_dir / "wespeaker_pytorch_model.bin",
            self.models_dir / "diarizen" / "wespeaker" / "pytorch_model.bin",
        )
        for cand in local_candidates:
            if cand.is_file():
                return str(cand)

        hub_mod = importlib.import_module("huggingface_hub")
        hf_token = self._resolve_hf_token()
        wespeaker_dir = local_dir / "wespeaker"
        wespeaker_dir.mkdir(parents=True, exist_ok=True)
        return str(
            hub_mod.hf_hub_download(
                repo_id="pyannote/wespeaker-voxceleb-resnet34-LM",
                filename="pytorch_model.bin",
                local_dir=str(wespeaker_dir),
                token=hf_token,
            )
        )

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline

        patch_torchaudio_soundfile_fallback()

        try:
            dz_mod = importlib.import_module("diarizen.pipelines.inference")
            pipeline_cls: Any = dz_mod.DiariZenPipeline
        except ImportError as exc:
            raise ProviderNotAvailableError("diarizen package is not installed") from exc

        source, local_ok = self._resolve_model_source()
        if not local_ok:
            raise ProviderNotAvailableError(f"Local DiariZen model path not found: {source}")

        source_path = Path(source)
        self._uses_pyannote4_adapter = False
        if source_path.is_dir():
            resolved_dir = source_path.expanduser().resolve()
            embedding_model = self._resolve_wespeaker_embedding_path(source_path)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    pipeline = pipeline_cls(
                        diarizen_hub=resolved_dir,
                        embedding_model=embedding_model,
                    )
            except TypeError:
                pipeline = _build_diarizen_pyannote4_pipeline(
                    resolved_dir,
                    embedding_model,
                    batch_size=self._resolve_batch_size(),
                    extra_params=self.config.extra_params,
                )
                self._uses_pyannote4_adapter = True
        else:
            from_pretrained = pipeline_cls.from_pretrained
            kwargs: dict[str, Any] = {}
            try:
                sig = inspect.signature(from_pretrained)
                params = sig.parameters
                accepts_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                hf_token = self._resolve_hf_token()
                if hf_token is not None and (accepts_var or "token" in params):
                    kwargs["token"] = hf_token
            except (TypeError, ValueError):
                pass

            with contextlib.redirect_stdout(io.StringIO()):
                pipeline = from_pretrained(source, **kwargs)

        configured_device = self.config.device.strip().lower()
        wants_cuda = configured_device == "cuda" or (
            configured_device == "auto" and _is_cuda_available()
        )
        if wants_cuda:
            try:
                torch_mod = importlib.import_module("torch")
                if bool(torch_mod.cuda.is_available()) and hasattr(pipeline, "to"):
                    pipeline.to(torch_mod.device("cuda"))
            except Exception:
                pass

        self._pipeline = pipeline
        return self._pipeline

    def _diarize_native(
        self,
        audio_path: Path,
        *,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        clustering_threshold: float | None = None,
    ) -> list[SpeakerTurn]:
        patch_torchaudio_soundfile_fallback()
        pipeline = self._load_pipeline()
        call_kwargs: dict[str, Any] = {}
        eff_min = (
            min_speakers
            if min_speakers is not None
            else self.config.extra_params.get("min_speakers")
        )
        eff_max = (
            max_speakers
            if max_speakers is not None
            else self.config.extra_params.get("max_speakers")
        )
        if self._uses_pyannote4_adapter:
            if eff_min is not None:
                call_kwargs["min_speakers"] = int(eff_min)
            if eff_max is not None:
                call_kwargs["max_speakers"] = int(eff_max)
            audio_input: Any = load_audio_for_pyannote(audio_path)
            prev_threshold: float | None = None
            if clustering_threshold is not None:
                prev_threshold = _override_pipeline_clustering_threshold(
                    pipeline, float(clustering_threshold)
                )
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    output = (
                        pipeline(audio_input, **call_kwargs)
                        if call_kwargs
                        else pipeline(audio_input)
                    )
            finally:
                if clustering_threshold is not None and prev_threshold is not None:
                    _override_pipeline_clustering_threshold(pipeline, prev_threshold)
        else:
            try:
                sig = inspect.signature(pipeline.__call__ if callable(pipeline) else pipeline)
                params = sig.parameters
                accepts_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                if eff_min is not None and (accepts_var or "min_speakers" in params):
                    call_kwargs["min_speakers"] = int(eff_min)
                if eff_max is not None and (accepts_var or "max_speakers" in params):
                    call_kwargs["max_speakers"] = int(eff_max)
                if clustering_threshold is not None and (
                    accepts_var or "clustering_threshold" in params
                ):
                    call_kwargs["clustering_threshold"] = float(clustering_threshold)
            except (TypeError, ValueError):
                pass

            prev_min = getattr(pipeline, "min_speakers", None)
            prev_max = getattr(pipeline, "max_speakers", None)
            restore_bounds = False
            if not call_kwargs and (eff_min is not None or eff_max is not None):
                if eff_min is not None and hasattr(pipeline, "min_speakers"):
                    pipeline.min_speakers = int(eff_min)
                    restore_bounds = True
                if eff_max is not None and hasattr(pipeline, "max_speakers"):
                    pipeline.max_speakers = int(eff_max)
                    restore_bounds = True

            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    output = (
                        pipeline(str(audio_path), **call_kwargs)
                        if call_kwargs
                        else pipeline(str(audio_path))
                    )
            finally:
                if restore_bounds:
                    if prev_min is not None and hasattr(pipeline, "min_speakers"):
                        pipeline.min_speakers = prev_min
                    if prev_max is not None and hasattr(pipeline, "max_speakers"):
                        pipeline.max_speakers = prev_max
        annotation = getattr(output, "exclusive_speaker_diarization", None)
        if annotation is None:
            annotation = getattr(output, "speaker_diarization", None)
        if annotation is None:
            annotation = output

        turns: list[SpeakerTurn] = []
        itertracks_fn = getattr(annotation, "itertracks", None)
        if callable(itertracks_fn):
            for segment, _track, speaker in itertracks_fn(yield_label=True):
                start = max(0.0, float(getattr(segment, "start", 0.0)))
                end = max(start, float(getattr(segment, "end", start)))
                turns.append(
                    SpeakerTurn(
                        start=start,
                        end=end,
                        speaker=_normalize_diarizen_speaker_label(speaker),
                    )
                )
        else:
            for item in annotation:
                if not isinstance(item, tuple) or len(item) < 2:
                    continue
                segment = item[0]
                speaker = item[-1]
                start = max(0.0, float(getattr(segment, "start", 0.0)))
                end = max(start, float(getattr(segment, "end", start)))
                turns.append(
                    SpeakerTurn(
                        start=start,
                        end=end,
                        speaker=_normalize_diarizen_speaker_label(speaker),
                    )
                )

        turns.sort(key=lambda t: (t.start, t.end, t.speaker))
        return turns

    def diarize(
        self,
        audio_path: Path,
        *,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        clustering_threshold: float | None = None,
    ) -> list[SpeakerTurn]:
        """Run DiariZen diarization with automatic Pyannote fallback if unavailable."""
        if not audio_path.exists():
            raise FileNotFoundError(
                f"Audio file not found for diarization: {audio_path.as_posix()}"
            )

        try:
            turns = self._diarize_native(
                audio_path,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                clustering_threshold=clustering_threshold,
            )
            self.last_backend = "diarizen"
            self.last_fallback_reason = None
            return turns
        except (ImportError, ProviderNotAvailableError, OSError, RuntimeError, ValueError) as exc:
            if not self._allow_pyannote_fallback():
                raise
            self.last_backend = "pyannote_fallback"
            self.last_fallback_reason = type(exc).__name__
            fallback = self._build_pyannote_fallback()
            return fallback.diarize(
                audio_path,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                clustering_threshold=clustering_threshold,
            )


_GENDER_SAMPLE_RATE = 16000
_GENDER_MIN_SAMPLES = int(0.3 * _GENDER_SAMPLE_RATE)
_GENDER_MAX_SAMPLES = int(10.0 * _GENDER_SAMPLE_RATE)
_GENDER_WINDOW_SAMPLES = int(3.0 * _GENDER_SAMPLE_RATE)
_GENDER_FRAME_SAMPLES = int(0.02 * _GENDER_SAMPLE_RATE)
_GENDER_MIN_RMS = 0.0015
_GENDER_MIN_VAR = 1e-6
_GENDER_MIN_ACTIVE_RATIO = 0.15


def _normalize_gender_label(raw_label: str) -> str:
    cleaned = raw_label.strip().lower()
    if cleaned in ("female", "feminine", "woman", "girl", "f"):
        return "female"
    if cleaned in ("male", "masculine", "man", "boy", "m"):
        return "male"
    return "unknown"


class OnnxGenderClassifierProvider(BaseGenderClassifierProvider):
    """Lightweight ONNX Wav2Vec2 gender classifier (`Common-Voice-Gender-Detection-ONNX`)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._session: Any = None
        self._input_name: str = "input_values"
        self._id2label: dict[int, str] = {0: "female", 1: "male"}

    def unload(self) -> None:
        """Drop cached ONNX InferenceSession and release memory."""
        self._session = None
        super().unload()

    def _gender_dir(self) -> Path:
        return self.models_dir / "gender_onnx"

    def _find_model_file(self) -> Path | None:
        weights_path = self.resolve_weights_path()
        if weights_path is not None:
            if weights_path.is_file():
                return weights_path
            if weights_path.is_dir():
                for rel in ("onnx/model.onnx", "model.onnx"):
                    candidate = weights_path / rel
                    if candidate.is_file():
                        return candidate
                found = sorted(weights_path.rglob("*.onnx"))
                return found[0] if found else None
            return None

        gender_dir = self._gender_dir()
        for rel in ("onnx/model.onnx", "model.onnx"):
            candidate = gender_dir / rel
            if candidate.is_file():
                return candidate
        if gender_dir.is_dir():
            found = sorted(gender_dir.rglob("*.onnx"))
            return found[0] if found else None
        return None

    @staticmethod
    def _load_id2label(model_file: Path) -> dict[int, str]:
        for cfg_path in (
            model_file.parent / "config.json",
            model_file.parent.parent / "config.json",
        ):
            if not cfg_path.is_file():
                continue
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            raw_map = data.get("id2label") if isinstance(data, dict) else None
            if not isinstance(raw_map, dict):
                continue
            parsed: dict[int, str] = {}
            for k, v in raw_map.items():
                try:
                    idx = int(k)
                except (TypeError, ValueError):
                    continue
                norm = _normalize_gender_label(str(v))
                if norm != "unknown":
                    parsed[idx] = norm
            if parsed:
                return parsed
        return {0: "female", 1: "male"}

    def healthcheck(self) -> tuple[bool, str]:
        """Verify `onnxruntime` is installed and ONNX gender model weights exist."""
        if importlib.util.find_spec("onnxruntime") is None:
            return (False, "onnxruntime package not installed (install extra [ml])")
        try:
            model_file = self._find_model_file()
        except ValueError as exc:
            return (False, str(exc))
        if model_file is None or not model_file.exists():
            return (
                False,
                f"Gender ONNX weights not found in {self._gender_dir().as_posix()} "
                "(run `cine-pipeline prefetch --stage gender`)",
            )
        return (True, f"gender ONNX ready ({model_file.name})")

    def _load_session(self) -> Any | None:
        if self._session is not None:
            return self._session
        model_file = self._find_model_file()
        if model_file is None or not model_file.exists():
            return None
        try:
            ort = importlib.import_module("onnxruntime")
        except ImportError:
            return None

        available_fn = getattr(ort, "get_available_providers", None)
        available = list(available_fn()) if callable(available_fn) else ["CPUExecutionProvider"]
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        if not providers:
            providers = ["CPUExecutionProvider"]

        session = ort.InferenceSession(str(model_file), providers=providers)
        inputs = session.get_inputs()
        if inputs:
            self._input_name = str(inputs[0].name)
        self._id2label = self._load_id2label(model_file)
        self._session = session
        return self._session

    @staticmethod
    def _read_mono_16k_float32(audio_path: Path) -> npt.NDArray[np.float32]:
        try:
            sf: Any = importlib.import_module("soundfile")
        except ImportError:
            sf = None

        if sf is not None:
            data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
            mono = np.mean(np.asarray(data, dtype=np.float32), axis=1)
        else:
            with wave.open(str(audio_path), "rb") as wf:
                nchannels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            if sampwidth == 2:
                arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            elif sampwidth == 4:
                arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
            elif sampwidth == 1:
                arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                return np.zeros(0, dtype=np.float32)
            mono = arr.reshape(-1, max(1, nchannels)).mean(axis=1)

        if int(sr) != _GENDER_SAMPLE_RATE and mono.size > 0:
            dst_len = max(1, int(round(mono.size * float(_GENDER_SAMPLE_RATE) / float(sr))))
            src_idx = np.linspace(0.0, float(mono.size - 1), num=dst_len, dtype=np.float64)
            mono = np.interp(
                src_idx,
                np.arange(mono.size, dtype=np.float64),
                mono.astype(np.float64),
            ).astype(np.float32)
        return np.asarray(mono, dtype=np.float32)

    @staticmethod
    def _trim_edge_silence(
        wav: npt.NDArray[np.float32],
    ) -> tuple[npt.NDArray[np.float32], float]:
        """Trim edge silence without splicing speech; return `(wav, active_ratio)`."""
        if wav.size < _GENDER_MIN_SAMPLES:
            return (np.zeros(0, dtype=np.float32), 0.0)
        overall_rms = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64))))
        overall_var = float(np.var(wav))
        if overall_rms < _GENDER_MIN_RMS or overall_var < _GENDER_MIN_VAR:
            return (np.zeros(0, dtype=np.float32), 0.0)

        num_frames = wav.size // _GENDER_FRAME_SAMPLES
        if num_frames <= 0:
            return (wav, 1.0)
        frames = wav[: num_frames * _GENDER_FRAME_SAMPLES].reshape(
            num_frames, _GENDER_FRAME_SAMPLES
        )
        frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        thr = max(_GENDER_MIN_RMS, float(np.percentile(frame_rms, 90)) * 0.15)
        active_idx = np.flatnonzero(frame_rms >= thr)
        if active_idx.size == 0:
            return (np.zeros(0, dtype=np.float32), 0.0)

        first_frame = max(0, int(active_idx[0]) - 2)
        last_frame = min(num_frames, int(active_idx[-1]) + 3)
        span_frames = max(1, last_frame - first_frame)
        active_ratio = float(active_idx.size) / float(span_frames)
        start_sample = first_frame * _GENDER_FRAME_SAMPLES
        end_sample = min(wav.size, last_frame * _GENDER_FRAME_SAMPLES)
        return (wav[start_sample:end_sample], active_ratio)

    def _infer_window_probs(
        self,
        session: Any,
        segment: npt.NDArray[np.float32],
    ) -> tuple[npt.NDArray[np.float64], float] | None:
        """Run ONNX inference on one active speech window and return `(probs, rms)`."""
        if segment.size < _GENDER_MIN_SAMPLES:
            return None
        rms = float(np.sqrt(np.mean(np.square(segment, dtype=np.float64))))
        var = float(np.var(segment))
        if rms < _GENDER_MIN_RMS or var < _GENDER_MIN_VAR:
            return None

        mean = float(np.mean(segment))
        norm = ((segment - mean) / np.sqrt(var + 1e-7)).astype(np.float32)
        inp = norm.reshape(1, -1)

        outputs = session.run(None, {self._input_name: inp})
        logits = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
        if logits.size == 0:
            return None
        shifted = logits - np.max(logits)
        exp_vals = np.exp(shifted)
        probs = np.asarray(exp_vals / np.sum(exp_vals), dtype=np.float64)
        return (probs, rms)

    def classify_gender(self, audio_path: Path) -> tuple[str, float]:
        """Classify speaker gender on active >=0.3s clip, returning `(gender, confidence)`."""
        if not audio_path.exists():
            return ("unknown", 0.0)
        session = self._load_session()
        if session is None:
            return ("unknown", 0.0)

        try:
            wav = self._read_mono_16k_float32(audio_path)
        except Exception:
            return ("unknown", 0.0)

        if wav.size < _GENDER_MIN_SAMPLES:
            return ("unknown", 0.0)

        trimmed, active_ratio = self._trim_edge_silence(wav)
        if trimmed.size < _GENDER_MIN_SAMPLES or active_ratio < _GENDER_MIN_ACTIVE_RATIO:
            return ("unknown", 0.0)

        if trimmed.size > _GENDER_MAX_SAMPLES:
            trimmed = trimmed[:_GENDER_MAX_SAMPLES]

        if trimmed.size <= _GENDER_WINDOW_SAMPLES:
            single = self._infer_window_probs(session, trimmed)
            if single is None:
                return ("unknown", 0.0)
            probs = single[0]
        else:
            max_start = trimmed.size - _GENDER_WINDOW_SAMPLES
            candidate_starts = list(dict.fromkeys((0, max_start // 2, max_start)))
            weighted_probs: list[tuple[npt.NDArray[np.float64], float]] = []
            for st in candidate_starts:
                win_res = self._infer_window_probs(
                    session, trimmed[st : st + _GENDER_WINDOW_SAMPLES]
                )
                if win_res is not None:
                    weighted_probs.append(win_res)
            if not weighted_probs:
                return ("unknown", 0.0)
            total_weight = sum(w for _, w in weighted_probs)
            probs = np.zeros_like(weighted_probs[0][0])
            for win_probs, weight in weighted_probs:
                probs += win_probs * (weight / total_weight)

        best_idx = int(np.argmax(probs))
        conf = float(probs[best_idx])
        label = self._id2label.get(best_idx, "unknown")
        return (label, round(conf, 4))


_F0_MIN_HZ = 75.0
_F0_MAX_HZ = 310.0
_F0_CHECK_MAX_HZ = 500.0
_F0_MALE_MAX_HZ = 145.0
_F0_FEMALE_MIN_HZ = 175.0
_F0_FRAME_SAMPLES = 640
_F0_HOP_SAMPLES = 320


def estimate_vocal_f0_gender(audio_path: Path) -> tuple[str, float, float | None]:
    """Estimate speaker gender from voiced F0 median with subharmonic and outlier guards.

    Returns `(gender, confidence, median_f0_hz)` where `gender` is `"male"`, `"female"`, or
    `"unknown"`. Rejects out-of-band pure tones (e.g. 440 Hz), unvoiced noise, and octave jumps.
    """
    if not audio_path.exists():
        return ("unknown", 0.0, None)

    try:
        wav = OnnxGenderClassifierProvider._read_mono_16k_float32(audio_path)
    except Exception:
        return ("unknown", 0.0, None)

    if wav.size < _GENDER_MIN_SAMPLES:
        return ("unknown", 0.0, None)

    trimmed, active_ratio = OnnxGenderClassifierProvider._trim_edge_silence(wav)
    if trimmed.size < _F0_FRAME_SAMPLES or active_ratio < _GENDER_MIN_ACTIVE_RATIO:
        return ("unknown", 0.0, None)

    if trimmed.size > _GENDER_MAX_SAMPLES:
        trimmed = trimmed[:_GENDER_MAX_SAMPLES]

    num_frames = 1 + (trimmed.size - _F0_FRAME_SAMPLES) // _F0_HOP_SAMPLES
    if num_frames < 8:
        return ("unknown", 0.0, None)

    frame_starts = np.arange(num_frames) * _F0_HOP_SAMPLES
    frames = np.stack(
        [trimmed[st : st + _F0_FRAME_SAMPLES] for st in frame_starts],
        axis=0,
    )
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    rms_thr = max(0.003, float(np.percentile(frame_rms, 90)) * 0.20)
    active_frames = frames[frame_rms >= rms_thr]
    if active_frames.shape[0] < 8:
        return ("unknown", 0.0, None)

    hann = np.hanning(_F0_FRAME_SAMPLES).astype(np.float64)
    lag_check_min = max(8, int(round(_GENDER_SAMPLE_RATE / _F0_CHECK_MAX_HZ)))
    lag_max = min(_F0_FRAME_SAMPLES // 2, int(round(_GENDER_SAMPLE_RATE / _F0_MIN_HZ)))

    voiced_f0: list[float] = []
    for frame in active_frames:
        centered = frame.astype(np.float64) - float(np.mean(frame))
        windowed = centered * hann
        energy = float(np.dot(windowed, windowed))
        if energy <= 1e-8:
            continue

        acf_full = np.correlate(windowed, windowed, mode="full")[_F0_FRAME_SAMPLES - 1 :]
        if acf_full[0] <= 1e-8:
            continue
        acf = acf_full[: lag_max + 1] / acf_full[0]
        search = acf[lag_check_min : lag_max + 1]
        if search.size < 3:
            continue

        peak_mask = (search[1:-1] >= search[:-2]) & (search[1:-1] >= search[2:])
        peak_offsets = np.flatnonzero(peak_mask) + 1
        if peak_offsets.size == 0:
            continue

        peak_vals = search[peak_offsets]
        global_max = float(np.max(peak_vals))
        if global_max < 0.55:
            continue

        # McLeod/YIN first-maximum rule: pick first peak >= 0.85 * global_max from high-freq end.
        qualifying = peak_offsets[peak_vals >= max(0.55, 0.85 * global_max)]
        if qualifying.size == 0:
            continue
        best_lag = lag_check_min + int(qualifying[0])

        # Guard against subharmonic halving if half-lag also has high periodicity.
        half_lag = best_lag // 2
        if half_lag >= lag_check_min and acf[half_lag] >= 0.90 * acf[best_lag]:
            continue

        # Parabolic interpolation around best_lag for sub-sample precision.
        refined_lag = float(best_lag)
        if 1 <= best_lag < lag_max:
            denom = 2.0 * (acf[best_lag - 1] - 2.0 * acf[best_lag] + acf[best_lag + 1])
            if abs(denom) > 1e-9:
                delta = (acf[best_lag - 1] - acf[best_lag + 1]) / denom
                if abs(delta) <= 1.0:
                    refined_lag += float(delta)

        f0_hz = float(_GENDER_SAMPLE_RATE) / max(refined_lag, 1.0)
        if _F0_MIN_HZ <= f0_hz <= _F0_MAX_HZ:
            voiced_f0.append(f0_hz)

    if len(voiced_f0) < 8:
        return ("unknown", 0.0, None)

    arr_f0 = np.asarray(voiced_f0, dtype=np.float64)
    raw_med = float(np.median(arr_f0))
    clean_f0 = arr_f0[(arr_f0 >= 0.65 * raw_med) & (arr_f0 <= 1.50 * raw_med)]
    if clean_f0.size < 8:
        return ("unknown", 0.0, None)

    voiced_ratio = float(clean_f0.size) / float(active_frames.shape[0])
    if voiced_ratio < 0.25:
        return ("unknown", 0.0, None)

    med_f0 = float(np.median(clean_f0))
    q25, q75 = np.percentile(clean_f0, [25.0, 75.0])
    iqr_ratio = float(q75 - q25) / max(med_f0, 1e-6)
    if iqr_ratio > 0.35:
        return ("unknown", 0.0, round(med_f0, 2))

    if med_f0 <= _F0_MALE_MAX_HZ:
        conf = min(0.92, 0.60 + ((_F0_MALE_MAX_HZ - med_f0) / 70.0) * 0.32)
        return ("male", round(float(conf), 4), round(med_f0, 2))
    if med_f0 >= _F0_FEMALE_MIN_HZ:
        conf = min(0.92, 0.60 + ((med_f0 - _F0_FEMALE_MIN_HZ) / 65.0) * 0.32)
        return ("female", round(float(conf), 4), round(med_f0, 2))
    return ("unknown", 0.0, round(med_f0, 2))
