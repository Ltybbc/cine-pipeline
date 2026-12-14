"""Unit tests for InsightFaceProvider, PyannoteVoiceprintProvider, and ProviderRegistry."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from cine_pipeline.providers import (
    InsightFaceProvider,
    ProviderRegistry,
    PyannoteVoiceprintProvider,
    l2_normalize,
)
from cine_pipeline.schemas import ModelsProfileConfig, StageProviderConfig


def test_registry_resolves_face_recognition_and_voiceprint_defaults(tmp_path: Path) -> None:
    profile = ModelsProfileConfig()
    assert profile.requires_any_cloud_api_key() is False
    assert "face_recognition" in profile.all_stages()
    assert "voiceprint" in profile.all_stages()

    registry = ProviderRegistry(profile, models_dir=tmp_path)
    face_provider = registry.get_face_recognition()
    vp_provider = registry.get_voiceprint()

    assert isinstance(face_provider, InsightFaceProvider)
    assert isinstance(vp_provider, PyannoteVoiceprintProvider)
    assert registry.get_face_recognition() is face_provider
    assert registry.get_voiceprint() is vp_provider
    assert face_provider.config.model_name == "buffalo_l"
    assert vp_provider.config.model_name == "pyannote/wespeaker-voxceleb-resnet34-LM"


def test_insightface_provider_sorts_by_bbox_area_and_normalizes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_calls: list[dict[str, Any]] = []
    prepare_calls: list[dict[str, Any]] = []

    class FakeFaceAnalysis:
        def __init__(self, **kwargs: Any) -> None:
            init_calls.append(kwargs)

        def prepare(self, **kwargs: Any) -> None:
            prepare_calls.append(kwargs)

        def get(self, _img: Any) -> list[Any]:
            small_face = SimpleNamespace(
                bbox=[0.0, 0.0, 10.0, 10.0],
                det_score=0.99,
                normed_embedding=np.array([0.0, 3.0, 4.0], dtype=np.float32),
            )
            big_face = SimpleNamespace(
                bbox=[0.0, 0.0, 100.0, 100.0],
                det_score=0.90,
                normed_embedding=np.array([3.0, 0.0, 4.0], dtype=np.float32),
            )
            return [small_face, big_face]

    fake_insightface = ModuleType("insightface")
    fake_app_mod = ModuleType("insightface.app")
    fake_app_mod.FaceAnalysis = FakeFaceAnalysis  # type: ignore[attr-defined]
    fake_cv2 = ModuleType("cv2")
    fake_cv2.IMREAD_COLOR = 1  # type: ignore[attr-defined]
    fake_cv2.imdecode = lambda _buf, _flag: np.zeros((32, 32, 3), dtype=np.uint8)  # type: ignore[attr-defined]
    fake_ort = ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "insightface", fake_insightface)
    monkeypatch.setitem(sys.modules, "insightface.app", fake_app_mod)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    local_pack = tmp_path / "models" / "insightface_custom" / "models" / "buffalo_l"
    local_pack.mkdir(parents=True)
    img_path = tmp_path / "frame.jpg"
    img_path.write_bytes(b"fakejpeg")

    cfg = StageProviderConfig(
        provider_id="insightface",
        model_name="buffalo_l",
        local_weights_path="insightface_custom/models/buffalo_l",
        device="cpu",
    )
    provider = InsightFaceProvider(cfg, models_dir=tmp_path / "models")
    embs = provider.extract_face_embeddings(img_path)

    assert len(embs) == 2
    assert np.allclose(embs[0], np.array([0.6, 0.0, 0.8], dtype=np.float32), atol=1e-5)
    assert np.allclose(embs[1], np.array([0.0, 0.6, 0.8], dtype=np.float32), atol=1e-5)
    assert init_calls[0]["providers"] == ["CPUExecutionProvider"]
    assert init_calls[0]["name"] == "buffalo_l"
    assert prepare_calls[0]["ctx_id"] == -1
    assert "providers" not in prepare_calls[0]

    provider.unload()
    assert provider._app is None


def test_pyannote_voiceprint_provider_uses_token_and_window_whole(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from_pretrained_calls: list[tuple[str, dict[str, Any]]] = []
    inference_calls: list[dict[str, Any]] = []
    captured_audio_inputs: list[Any] = []

    class FakeModel:
        @classmethod
        def from_pretrained(cls, source: str, **kwargs: Any) -> FakeModel:
            from_pretrained_calls.append((source, kwargs))
            return cls()

    class FakeInference:
        def __init__(self, model: Any, **kwargs: Any) -> None:
            self.model = model
            inference_calls.append(kwargs)

        def __call__(self, audio_input: Any) -> np.ndarray:
            captured_audio_inputs.append(audio_input)
            return np.array([3.0, 4.0], dtype=np.float32)

    fake_torch = ModuleType("torch")
    fake_torch.from_numpy = lambda arr: arr  # type: ignore[attr-defined]
    fake_sf = ModuleType("soundfile")
    fake_sf.read = lambda _path, **_kw: (  # type: ignore[attr-defined]
        np.zeros((1600, 1), dtype=np.float32),
        16000,
    )
    fake_pyannote = ModuleType("pyannote")
    fake_pyannote_audio = ModuleType("pyannote.audio")
    fake_pyannote_audio.Model = FakeModel  # type: ignore[attr-defined]
    fake_pyannote_audio.Inference = FakeInference  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)
    monkeypatch.setitem(sys.modules, "pyannote", fake_pyannote)
    monkeypatch.setitem(sys.modules, "pyannote.audio", fake_pyannote_audio)
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret")

    audio_file = tmp_path / "spk.wav"
    audio_file.write_bytes(b"RIFF")

    cfg = StageProviderConfig(
        provider_id="pyannote",
        model_name="pyannote/wespeaker-voxceleb-resnet34-LM",
        device="cpu",
    )
    provider = PyannoteVoiceprintProvider(cfg, models_dir=tmp_path / "models")
    vec = provider.extract_voiceprint(audio_file)

    assert np.allclose(vec, np.array([0.6, 0.8], dtype=np.float32), atol=1e-5)
    assert from_pretrained_calls[0][0] == "pyannote/wespeaker-voxceleb-resnet34-LM"
    assert from_pretrained_calls[0][1]["token"] == "hf_test_secret"
    assert "use_auth_token" not in from_pretrained_calls[0][1]
    assert inference_calls[0]["window"] == "whole"
    assert isinstance(captured_audio_inputs[0], dict)
    assert captured_audio_inputs[0]["sample_rate"] == 16000
    assert captured_audio_inputs[0]["waveform"].shape == (1, 1600)

    # Also verify local weights path support via resolve_weights_path().
    local_weights = tmp_path / "models" / "vp" / "pytorch_model.bin"
    local_weights.parent.mkdir(parents=True)
    local_weights.write_bytes(b"weights")
    local_cfg = StageProviderConfig(
        provider_id="pyannote",
        model_name="local",
        local_weights_path="vp/pytorch_model.bin",
        device="cpu",
    )
    local_provider = PyannoteVoiceprintProvider(local_cfg, models_dir=tmp_path / "models")
    local_provider.extract_voiceprint(audio_file)
    assert from_pretrained_calls[1][0] == str(local_weights.resolve())
    assert isinstance(captured_audio_inputs[1], dict)
    assert captured_audio_inputs[1]["sample_rate"] == 16000
    assert captured_audio_inputs[1]["waveform"].shape == (1, 1600)

    local_provider.unload()
    assert local_provider._inference is None


def test_l2_normalize_rejects_zero_vector() -> None:
    with pytest.raises(ValueError, match="near-zero"):
        l2_normalize(np.zeros(4, dtype=np.float32))


def test_pyannote_voiceprint_autodiscovers_local_diarizen_wespeaker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cine_pipeline.providers.embeddings import PyannoteVoiceprintProvider

    models_dir = tmp_path / "models"
    ws_path = models_dir / "diarizen" / "wespeaker" / "pytorch_model.bin"
    ws_path.parent.mkdir(parents=True)
    ws_path.write_bytes(b"wespeaker")

    monkeypatch.setattr(
        "cine_pipeline.providers.embeddings.importlib.util.find_spec",
        lambda _n: object(),
    )
    monkeypatch.delenv("HF_TOKEN", raising=False)

    cfg = StageProviderConfig(
        provider_id="pyannote",
        model_name="pyannote/wespeaker-voxceleb-resnet34-LM",
    )
    provider = PyannoteVoiceprintProvider(cfg, models_dir=models_dir)
    ok, detail = provider.healthcheck()
    assert ok is True
    assert "pytorch_model.bin" in detail
    assert provider._resolve_local_wespeaker_path() == ws_path
