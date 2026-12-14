"""Unit tests for ASR & diarization providers and ProviderRegistry wiring."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from cine_pipeline.providers import (
    FasterWhisperProvider,
    OnnxGenderClassifierProvider,
    OnnxParakeetArbiterProvider,
    OpenAICompatASRProvider,
    ProviderNotAvailableError,
    ProviderRegistry,
    PyannoteDiarizationProvider,
    load_audio_for_pyannote,
)
from cine_pipeline.schemas import ModelsProfileConfig, ProviderMode, StageProviderConfig
from cine_pipeline.secrets_store import SecretsStore


def test_registry_resolves_default_asr_and_diarization_providers() -> None:
    registry = ProviderRegistry(ModelsProfileConfig())

    primary = registry.get_asr_primary()
    arbiter = registry.get_asr_arbiter()
    diarizer = registry.get_diarization()

    assert isinstance(primary, FasterWhisperProvider)
    assert isinstance(arbiter, OnnxParakeetArbiterProvider)
    assert isinstance(diarizer, PyannoteDiarizationProvider)
    assert primary.config.model_name == "large-v3-turbo"
    assert arbiter.config.model_name == "nemo-parakeet-tdt-0.6b-v3"
    assert diarizer.config.model_name == "pyannote/speaker-diarization-community-1"


def test_faster_whisper_provider_anti_hallucination_flags_and_local_weights(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models"
    local_ct2 = models_dir / "whisper_ct2"
    local_ct2.mkdir(parents=True)
    audio = tmp_path / "asr.wav"
    audio.write_bytes(b"RIFF")

    captured_init: dict[str, Any] = {}
    captured_transcribe: dict[str, Any] = {}

    class FakeWord:
        start = 0.1
        end = 0.4
        word = "Hello"
        probability = 0.98

    class FakeSegment:
        start = 0.1
        end = 1.2
        text = " Hello world. "
        avg_logprob = -0.25
        compression_ratio = 1.1
        no_speech_prob = 0.05
        words = [FakeWord()]

    class FakeWhisperModel:
        def __init__(self, model_size_or_path: str, **kwargs: Any) -> None:
            captured_init["path"] = model_size_or_path
            captured_init["kwargs"] = kwargs

        def transcribe(self, audio_path: str, **kwargs: Any) -> tuple[list[Any], dict[str, Any]]:
            captured_transcribe["audio_path"] = audio_path
            captured_transcribe["kwargs"] = kwargs
            return ([FakeSegment()], {"language": "en"})

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    monkeypatch.setattr("cine_pipeline.providers.asr._is_cuda_available", lambda: False)

    cfg = StageProviderConfig(
        provider_id="faster_whisper",
        model_name="large-v3-turbo",
        local_weights_path="whisper_ct2",
    )
    provider = FasterWhisperProvider(cfg, models_dir=models_dir)
    segments = provider.transcribe(audio, language="en")

    assert captured_init["path"] == str(local_ct2.resolve())
    assert captured_init["kwargs"]["device"] == "cpu"
    assert captured_init["kwargs"]["compute_type"] == "int8"

    kw = captured_transcribe["kwargs"]
    assert kw["language"] == "en"
    assert kw["vad_filter"] is True
    assert kw["condition_on_previous_text"] is False
    assert kw["word_timestamps"] is True
    assert kw["hallucination_silence_threshold"] == 2.0
    assert kw["compression_ratio_threshold"] == 2.4
    assert kw["log_prob_threshold"] == -1.0
    assert kw["no_speech_threshold"] == 0.6

    assert len(segments) == 1
    assert segments[0].text == "Hello world."
    assert len(segments[0].words) == 1
    assert segments[0].words[0].word == "Hello"

    provider.unload()
    assert provider._model is None


def test_onnx_parakeet_provider_local_weights_and_unload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models"
    local_onnx = models_dir / "parakeet_v3"
    local_onnx.mkdir(parents=True)
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF")

    load_calls: list[tuple[Any, ...]] = []

    class FakeModel:
        def recognize(self, path: str) -> str:
            assert path == str(clip)
            return "  clear speech  "

    fake_onnx = types.ModuleType("onnx_asr")

    def fake_load_model(*args: Any) -> FakeModel:
        load_calls.append(args)
        return FakeModel()

    fake_onnx.load_model = fake_load_model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnx_asr", fake_onnx)

    cfg = StageProviderConfig(
        provider_id="onnx_asr",
        model_name="nemo-parakeet-tdt-0.6b-v3",
        local_weights_path="parakeet_v3",
    )
    provider = OnnxParakeetArbiterProvider(cfg, models_dir=models_dir)
    assert provider.recognize(clip) == "clear speech"
    assert load_calls == [("nemo-parakeet-tdt-0.6b-v3", str(local_onnx.resolve()))]

    provider.unload()
    assert provider._model is None


def test_openai_compat_asr_provider_uses_secrets_and_healthcheck(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    secrets = SecretsStore(tmp_path / ".secrets.json")
    secrets.set("OPENAI_API_KEY", "sk-secret-value-12345")
    audio = tmp_path / "asr.wav"
    audio.write_bytes(b"RIFF")

    captured_req: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_req["url"] = str(request.url)
        captured_req["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.5,
                        "text": "Hello API",
                        "avg_logprob": -0.1,
                        "compression_ratio": 1.0,
                        "no_speech_prob": 0.01,
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    real_client_cls = httpx.Client

    def fake_make_client(
        base_url: str, *, timeout: float = 30.0, headers: dict[str, str] | None = None
    ) -> httpx.Client:
        return real_client_cls(transport=transport, timeout=timeout, headers=headers)

    monkeypatch.setattr("cine_pipeline.providers.asr.make_http_client", fake_make_client)

    cfg = StageProviderConfig(
        mode=ProviderMode.EXTERNAL_API,
        provider_id="openai_compat",
        model_name="whisper-1",
        api_base_url="https://api.example.com/v1",
        secret_name="OPENAI_API_KEY",
    )
    provider = OpenAICompatASRProvider(cfg, secrets=secrets)
    ok, detail = provider.healthcheck()
    assert ok is True
    assert "sk-secret-value-12345" not in detail

    segments = provider.transcribe(audio, language="en")
    assert captured_req["url"] == "https://api.example.com/v1/audio/transcriptions"
    assert captured_req["auth"] == "Bearer sk-secret-value-12345"
    assert len(segments) == 1
    assert segments[0].text == "Hello API"


def test_pyannote_provider_uses_token_and_exclusive_fallback_and_cuda(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    secrets = SecretsStore(tmp_path / ".secrets.json")
    secrets.set("HF_TOKEN", "hf_test_secret")
    audio = tmp_path / "asr.wav"
    audio.write_bytes(b"RIFF")

    captured_from_pretrained: dict[str, Any] = {}
    captured_pipeline_inputs: list[Any] = []
    captured_sf_calls: list[dict[str, Any]] = []
    moved_devices: list[str] = []

    class FakeTurn:
        def __init__(self, start: float, end: float) -> None:
            self.start = start
            self.end = end

    class FakeAnnotation:
        def __init__(self, items: list[tuple[FakeTurn, str]]) -> None:
            self._items = items

        def __iter__(self) -> Any:
            return iter(self._items)

    class FakeClassicAnnotation:
        def __init__(self, items: list[tuple[FakeTurn, str, str]]) -> None:
            self._items = items

        def itertracks(self, *, yield_label: bool = False) -> Any:
            assert yield_label is True
            return iter(self._items)

    class FakeOutput:
        def __init__(self, exclusive: Any, regular: Any) -> None:
            self.exclusive_speaker_diarization = exclusive
            self.speaker_diarization = regular

    class FakePipelineObj:
        def __init__(self, use_exclusive: bool, *, classic_only: bool = False) -> None:
            self._use_exclusive = use_exclusive
            self._classic_only = classic_only

        def to(self, device: Any) -> FakePipelineObj:
            moved_devices.append(str(device))
            return self

        def __call__(self, audio_input: Any) -> Any:
            captured_pipeline_inputs.append(audio_input)
            if self._classic_only:
                return FakeClassicAnnotation([(FakeTurn(1.0, 2.5), "_track_0", "SPEAKER_02")])
            reg = FakeAnnotation([(FakeTurn(0.0, 2.0), "SPEAKER_01")])
            excl = (
                FakeAnnotation([(FakeTurn(0.0, 2.0), "SPEAKER_00")])
                if self._use_exclusive
                else None
            )
            return FakeOutput(exclusive=excl, regular=reg)

    class FakePipelineCls:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> FakePipelineObj:
            captured_from_pretrained["model_id"] = model_id
            captured_from_pretrained["kwargs"] = kwargs
            return FakePipelineObj(use_exclusive=True)

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        empty_cache=lambda: None,
    )
    fake_torch.device = lambda name: name  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda arr: arr  # type: ignore[attr-defined]
    fake_sf = types.ModuleType("soundfile")

    def fake_sf_read(path_str: str, **kwargs: Any) -> tuple[np.ndarray, int]:
        captured_sf_calls.append({"path": path_str, "kwargs": kwargs})
        return (np.zeros((1600, 1), dtype=np.float32), 16000)

    fake_sf.read = fake_sf_read  # type: ignore[attr-defined]
    fake_pyannote = types.ModuleType("pyannote")
    fake_pyannote_audio = types.ModuleType("pyannote.audio")
    fake_pyannote_audio.Pipeline = FakePipelineCls  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)
    monkeypatch.setitem(sys.modules, "pyannote", fake_pyannote)
    monkeypatch.setitem(sys.modules, "pyannote.audio", fake_pyannote_audio)

    cfg = StageProviderConfig(
        provider_id="pyannote",
        model_name="pyannote/speaker-diarization-community-1",
    )
    provider = PyannoteDiarizationProvider(cfg, secrets=secrets)
    turns = provider.diarize(audio)

    assert captured_from_pretrained["model_id"] == "pyannote/speaker-diarization-community-1"
    assert captured_from_pretrained["kwargs"] == {"token": "hf_test_secret"}
    assert "use_auth_token" not in captured_from_pretrained["kwargs"]
    assert moved_devices == ["cuda"]
    assert captured_sf_calls[0] == {
        "path": str(audio),
        "kwargs": {"dtype": "float32", "always_2d": True},
    }
    assert isinstance(captured_pipeline_inputs[0], dict)
    assert captured_pipeline_inputs[0]["sample_rate"] == 16000
    assert captured_pipeline_inputs[0]["waveform"].shape == (1, 1600)
    assert len(turns) == 1
    assert turns[0].speaker == "SPEAKER_00"

    # Verify fallback to speaker_diarization when exclusive_speaker_diarization is None
    provider._pipeline = FakePipelineObj(use_exclusive=False)
    fallback_turns = provider.diarize(audio)
    assert fallback_turns[0].speaker == "SPEAKER_01"

    # Verify classic pyannote Annotation (itertracks) support
    provider._pipeline = FakePipelineObj(use_exclusive=False, classic_only=True)
    classic_turns = provider.diarize(audio)
    assert len(classic_turns) == 1
    assert classic_turns[0].speaker == "SPEAKER_02"
    assert classic_turns[0].start == 1.0
    assert classic_turns[0].end == 2.5

    provider.unload()
    assert provider._pipeline is None


def test_pyannote_provider_clustering_threshold_and_speaker_bounds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    secrets = SecretsStore(tmp_path / ".secrets.json")
    secrets.set("HF_TOKEN", "hf_test_secret")
    audio = tmp_path / "asr.wav"
    audio.write_bytes(b"RIFF")

    instantiated_params: list[dict[str, Any]] = []
    call_kwargs_log: list[dict[str, Any]] = []

    class FakeTurn:
        def __init__(self, start: float, end: float) -> None:
            self.start = start
            self.end = end

    class FakeOutput:
        def __init__(self) -> None:
            self.exclusive_speaker_diarization = [(FakeTurn(0.0, 1.5), "SPEAKER_00")]

    class FakePipelineObj:
        def __init__(self) -> None:
            self._params: dict[str, Any] = {
                "segmentation": {"min_duration_off": 0.0},
                "clustering": {"threshold": 0.70, "Fa": 0.07, "Fb": 0.8},
            }

        def parameters(self, *, instantiated: bool = False) -> dict[str, Any]:
            del instantiated
            return self._params

        def instantiate(self, params: dict[str, Any]) -> None:
            instantiated_params.append(params)
            self._params = params

        def __call__(self, audio_input: Any, **kwargs: Any) -> FakeOutput:
            del audio_input
            call_kwargs_log.append(kwargs)
            return FakeOutput()

    class FakePipelineCls:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> FakePipelineObj:
            del model_id, kwargs
            return FakePipelineObj()

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda arr: arr  # type: ignore[attr-defined]
    fake_sf = types.ModuleType("soundfile")
    fake_sf.read = lambda _p, **_kw: (np.zeros((1600, 1), dtype=np.float32), 16000)  # type: ignore[attr-defined]
    fake_pyannote = types.ModuleType("pyannote")
    fake_pyannote_audio = types.ModuleType("pyannote.audio")
    fake_pyannote_audio.Pipeline = FakePipelineCls  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)
    monkeypatch.setitem(sys.modules, "pyannote", fake_pyannote)
    monkeypatch.setitem(sys.modules, "pyannote.audio", fake_pyannote_audio)

    cfg = StageProviderConfig(
        provider_id="pyannote",
        model_name="pyannote/speaker-diarization-community-1",
        extra_params={"min_speakers": 2, "max_speakers": 5},
    )
    provider = PyannoteDiarizationProvider(cfg, secrets=secrets)
    provider.diarize(audio)

    assert len(instantiated_params) == 1
    assert instantiated_params[0]["segmentation"] == {"min_duration_off": 0.0}
    assert instantiated_params[0]["clustering"]["threshold"] == pytest.approx(0.58)
    assert instantiated_params[0]["clustering"]["Fa"] == pytest.approx(0.10)
    assert instantiated_params[0]["clustering"]["Fb"] == pytest.approx(0.75)
    assert call_kwargs_log[-1] == {"min_speakers": 2, "max_speakers": 5}

    # Explicit diarize() bounds override config.extra_params
    provider.diarize(audio, min_speakers=3, max_speakers=4)
    assert call_kwargs_log[-1] == {"min_speakers": 3, "max_speakers": 4}

    # Temporary clustering_threshold override (e.g. collapse auto-retry) must restore threshold
    provider.diarize(audio, min_speakers=2, clustering_threshold=0.45)
    assert instantiated_params[-2]["clustering"]["threshold"] == pytest.approx(0.45)
    assert instantiated_params[-1]["clustering"]["threshold"] == pytest.approx(0.58)

    # Explicit clustering_threshold / Fa / Fb in extra_params is respected
    cfg_custom = StageProviderConfig(
        provider_id="pyannote",
        model_name="pyannote/speaker-diarization-community-1",
        extra_params={
            "clustering_threshold": 0.52,
            "clustering_fa": 0.30,
            "clustering_fb": 0.65,
        },
    )
    provider_custom = PyannoteDiarizationProvider(cfg_custom, secrets=secrets)
    provider_custom.diarize(audio)
    assert instantiated_params[-1]["clustering"]["threshold"] == pytest.approx(0.52)
    assert instantiated_params[-1]["clustering"]["Fa"] == pytest.approx(0.30)
    assert instantiated_params[-1]["clustering"]["Fb"] == pytest.approx(0.65)
    assert call_kwargs_log[-1] == {}

    with pytest.raises(ValueError, match="min_speakers"):
        provider.diarize(audio, min_speakers=5, max_speakers=2)


def test_faster_whisper_hotwords_and_batched_inference_filtering(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "asr.wav"
    audio.write_bytes(b"RIFF")
    captured_batched: dict[str, Any] = {}

    class FakeSegment:
        start = 0.0
        end = 1.0
        text = "Hi John"
        avg_logprob = -0.15
        compression_ratio = 1.0
        no_speech_prob = 0.02
        words: list[Any] = []

    class FakeWhisperModel:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

    class FakeBatchedPipeline:
        def __init__(self, *, model: Any) -> None:
            captured_batched["model"] = model

        def transcribe(
            self,
            audio_path: str,
            *,
            language: str = "en",
            batch_size: int = 8,
            hotwords: str | None = None,
            vad_filter: bool = True,
            word_timestamps: bool = False,
        ) -> tuple[list[Any], dict[str, Any]]:
            captured_batched["audio_path"] = audio_path
            captured_batched["language"] = language
            captured_batched["batch_size"] = batch_size
            captured_batched["hotwords"] = hotwords
            captured_batched["vad_filter"] = vad_filter
            captured_batched["word_timestamps"] = word_timestamps
            return ([FakeSegment()], {"language": "en"})

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]
    fake_fw.BatchedInferencePipeline = FakeBatchedPipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    monkeypatch.setattr("cine_pipeline.providers.asr._is_cuda_available", lambda: False)

    cfg = StageProviderConfig(
        provider_id="faster_whisper",
        model_name="large-v3",
        batch_size=16,
    )
    provider = FasterWhisperProvider(cfg, models_dir=tmp_path / "models")
    segs = provider.transcribe(audio, language="en", hotwords="John, Elena")

    assert len(segs) == 1
    assert captured_batched["batch_size"] == 16
    assert captured_batched["hotwords"] == "John, Elena"
    assert captured_batched["word_timestamps"] is True

    provider.unload()
    assert provider._batched_model is None


def test_onnx_gender_classifier_lazy_fallback_and_inference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import json
    import wave

    models_dir = tmp_path / "models"
    cfg = StageProviderConfig(
        provider_id="onnx_gender",
        model_name="prithivMLmods/Common-Voice-Gender-Detection-ONNX",
    )
    provider = OnnxGenderClassifierProvider(cfg, models_dir=models_dir)

    # Missing weights -> safe fallback ("unknown", 0.0)
    clip = tmp_path / "clip.wav"
    with wave.open(str(clip), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes((np.sin(np.linspace(0, 20, 8000)) * 12000).astype("<i2").tobytes())
    assert provider.classify_gender(clip) == ("unknown", 0.0)

    # Create weights + config.json with feminine/masculine id2label
    onnx_dir = models_dir / "gender_onnx" / "onnx"
    onnx_dir.mkdir(parents=True)
    (onnx_dir / "model.onnx").write_bytes(b"fake-onnx")
    (models_dir / "gender_onnx" / "config.json").write_text(
        json.dumps({"id2label": {"0": "feminine", "1": "masculine"}}),
        encoding="utf-8",
    )

    captured_inputs: list[np.ndarray] = []

    class FakeSession:
        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="input_values")]

        def run(self, _out: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            arr = feed["input_values"]
            captured_inputs.append(arr)
            # Strong logit for class 0 (female)
            return [np.array([[3.5, -1.5]], dtype=np.float32)]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]  # type: ignore[attr-defined]
    fake_ort.InferenceSession = lambda *_a, **_kw: FakeSession()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    # Too short (<0.3s) -> safe ("unknown", 0.0) without invoking session
    short_clip = tmp_path / "short.wav"
    with wave.open(str(short_clip), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(1600, dtype="<i2").tobytes())
    assert provider.classify_gender(short_clip) == ("unknown", 0.0)
    assert captured_inputs == []

    # Valid 0.5s clip -> zero-mean/unit-variance normalized & classified as female
    label, conf = provider.classify_gender(clip)
    assert label == "female"
    assert conf > 0.99
    assert len(captured_inputs) == 1
    assert abs(float(np.mean(captured_inputs[0]))) < 1e-4
    assert abs(float(np.std(captured_inputs[0])) - 1.0) < 1e-2

    provider.unload()
    assert provider._session is None


def test_onnx_gender_classifier_silence_guard_edge_trim_and_multi_window(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import json
    import wave

    models_dir = tmp_path / "models"
    onnx_dir = models_dir / "gender_onnx" / "onnx"
    onnx_dir.mkdir(parents=True)
    (onnx_dir / "model.onnx").write_bytes(b"fake-onnx")
    (models_dir / "gender_onnx" / "config.json").write_text(
        json.dumps({"id2label": {"0": "female", "1": "male"}}),
        encoding="utf-8",
    )

    captured_lengths: list[int] = []

    class FakeSession:
        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="input_values")]

        def run(self, _out: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            arr = feed["input_values"]
            captured_lengths.append(int(arr.shape[1]))
            # First window (call 0 or low RMS) -> male, later windows -> strong female
            if len(captured_lengths) == 2:
                return [np.array([[-1.2, 1.4]], dtype=np.float32)]
            return [np.array([[3.2, -3.0]], dtype=np.float32)]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]  # type: ignore[attr-defined]
    fake_ort.InferenceSession = lambda *_a, **_kw: FakeSession()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    cfg = StageProviderConfig(
        provider_id="onnx_gender",
        model_name="prithivMLmods/Common-Voice-Gender-Detection-ONNX",
    )
    provider = OnnxGenderClassifierProvider(cfg, models_dir=models_dir)

    # 1. Pure silence / near-silent noise -> ("unknown", 0.0) without invoking ONNX
    silence_clip = tmp_path / "silence.wav"
    with wave.open(str(silence_clip), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000, dtype="<i2").tobytes())
    assert provider.classify_gender(silence_clip) == ("unknown", 0.0)
    assert captured_lengths == []

    # 2. 1s silence + 1s tone + 1s silence -> trimmed before ONNX (~1.0s + 40ms padding)
    t_1s = np.linspace(0, 20, 16000, dtype=np.float32)
    padded_wav = np.concatenate(
        [
            np.zeros(16000, dtype=np.float32),
            np.sin(t_1s) * 0.4,
            np.zeros(16000, dtype=np.float32),
        ]
    )
    padded_clip = tmp_path / "padded.wav"
    with wave.open(str(padded_clip), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.clip(padded_wav * 32767.0, -32768, 32767).astype("<i2").tobytes())

    lbl, conf = provider.classify_gender(padded_clip)
    assert lbl == "female"
    assert conf > 0.95
    assert len(captured_lengths) == 1
    assert 16000 <= captured_lengths[0] <= 18000

    # 3. Long 6s clip -> multi-window aggregation (1 male window + 2 female windows -> female)
    long_clip = tmp_path / "long.wav"
    t_6s = np.linspace(0, 120, 16000 * 6, dtype=np.float32)
    long_wav = (np.sin(t_6s) * 0.35).astype(np.float32)
    with wave.open(str(long_clip), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.clip(long_wav * 32767.0, -32768, 32767).astype("<i2").tobytes())

    long_lbl, long_conf = provider.classify_gender(long_clip)
    assert long_lbl == "female"
    assert long_conf > 0.65
    assert len(captured_lengths) == 4


def test_load_audio_for_pyannote_mono_and_stereo_contiguous(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")

    samples_by_call = [
        (np.arange(10, dtype=np.float32).reshape(10, 1), 16000),
        (np.arange(20, dtype=np.float32).reshape(10, 2), 44100),
    ]
    sf_calls: list[tuple[str, dict[str, Any]]] = []
    from_numpy_inputs: list[np.ndarray] = []

    fake_sf = types.ModuleType("soundfile")

    def fake_read(path_str: str, **kwargs: Any) -> tuple[np.ndarray, int]:
        sf_calls.append((path_str, kwargs))
        return samples_by_call.pop(0)

    fake_sf.read = fake_read  # type: ignore[attr-defined]
    fake_torch = types.ModuleType("torch")

    def fake_from_numpy(arr: np.ndarray) -> np.ndarray:
        from_numpy_inputs.append(arr)
        return arr

    fake_torch.from_numpy = fake_from_numpy  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    mono = load_audio_for_pyannote(audio)
    assert mono["sample_rate"] == 16000
    assert mono["waveform"].shape == (1, 10)
    assert from_numpy_inputs[0].flags["C_CONTIGUOUS"] is True

    stereo = load_audio_for_pyannote(audio)
    assert stereo["sample_rate"] == 44100
    assert stereo["waveform"].shape == (2, 10)
    assert from_numpy_inputs[1].flags["C_CONTIGUOUS"] is True
    assert np.allclose(stereo["waveform"][1], np.arange(1, 20, 2, dtype=np.float32))
    assert sf_calls[0] == (str(audio), {"dtype": "float32", "always_2d": True})


def test_load_audio_for_pyannote_missing_file_and_missing_deps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.wav"
    with pytest.raises(FileNotFoundError):
        load_audio_for_pyannote(missing)

    audio = tmp_path / "present.wav"
    audio.write_bytes(b"RIFF")

    import importlib

    def raise_missing_sf(name: str) -> Any:
        if name == "soundfile":
            raise ImportError("no soundfile")
        raise AssertionError(f"unexpected import {name}")

    monkeypatch.setattr(importlib, "import_module", raise_missing_sf)
    with pytest.raises(ProviderNotAvailableError, match="soundfile"):
        load_audio_for_pyannote(audio)

    def raise_missing_torch(name: str) -> Any:
        if name == "soundfile":
            return types.ModuleType("soundfile")
        if name == "torch":
            raise ImportError("no torch")
        raise AssertionError(f"unexpected import {name}")

    monkeypatch.setattr(importlib, "import_module", raise_missing_torch)
    with pytest.raises(ProviderNotAvailableError, match="torch"):
        load_audio_for_pyannote(audio)
