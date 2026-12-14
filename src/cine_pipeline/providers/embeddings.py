"""Face recognition and voiceprint embedding providers for Stage S04c & Extractor."""

from __future__ import annotations

import importlib
import importlib.util
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cine_pipeline.providers.asr import _is_cuda_available, _release_gpu_memory
from cine_pipeline.providers.base import (
    BaseProvider,
    ProviderError,
    ProviderNotAvailableError,
    load_audio_for_pyannote,
)


def l2_normalize(vec: npt.NDArray[Any]) -> npt.NDArray[np.float32]:
    """Flatten *vec* to 1D float32 and L2-normalize it safely."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Embedding vector is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vector contains NaN or Inf values")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Embedding vector has near-zero norm")
    return (arr / norm).astype(np.float32, copy=False)


@dataclass(frozen=True)
class FaceObservation:
    """Detected face with L2-normalized ArcFace embedding and optional gender/mouth cues."""

    embedding: npt.NDArray[np.float32]
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    det_score: float = 1.0
    gender: str = "unknown"
    age: int | None = None
    mouth_open_ratio: float | None = None


class BaseFaceProvider(BaseProvider, ABC):
    """Abstract interface for face detection and ArcFace embedding extraction."""

    @abstractmethod
    def extract_face_embeddings(self, image_path: Path) -> list[npt.NDArray[np.float32]]:
        """Return L2-normalized face embeddings ordered largest/best face first."""

    def extract_face_observations(self, image_path: Path) -> list[FaceObservation]:
        """Return face embeddings with optional bbox, gender, age, and lip-aperture cues."""
        return [
            FaceObservation(embedding=emb)
            for emb in self.extract_face_embeddings(image_path)
        ]

    def unload(self) -> None:
        """Release cached face analysis models and GPU memory."""
        _release_gpu_memory()


class BaseVoiceprintProvider(BaseProvider, ABC):
    """Abstract interface for speaker voiceprint embedding extraction."""

    @abstractmethod
    def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
        """Extract a single L2-normalized speaker voiceprint vector from *audio_path*."""

    def unload(self) -> None:
        """Release cached speaker embedding model and GPU memory."""
        _release_gpu_memory()


class InsightFaceProvider(BaseFaceProvider):
    """Local `insightface` (`buffalo_l`) provider with CUDA/CPU execution fallback."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._app: Any = None

    def unload(self) -> None:
        """Drop cached `FaceAnalysis` instance and release memory."""
        self._app = None
        super().unload()

    def _resolve_root_and_name(self) -> tuple[Path, str]:
        default_name = self.config.model_name or "buffalo_l"
        weights_path = self.resolve_weights_path()
        if weights_path is None:
            return (self.models_dir / "insightface", default_name)

        if weights_path.parent.name == "models":
            return (weights_path.parent.parent, weights_path.name)
        if (weights_path / "models" / default_name).is_dir():
            return (weights_path, default_name)
        if (weights_path / "models").is_dir():
            return (weights_path, default_name)
        return (weights_path, default_name)

    def _resolve_ort_providers(self) -> tuple[list[str], int, bool]:
        configured_device = self.config.device.strip().lower()
        cuda_requested = configured_device == "cuda"
        auto_mode = configured_device == "auto"

        if configured_device == "cpu":
            return (["CPUExecutionProvider"], -1, False)

        ort_has_cuda = False
        try:
            ort_mod = importlib.import_module("onnxruntime")
            get_providers = getattr(ort_mod, "get_available_providers", None)
            if callable(get_providers):
                ort_has_cuda = "CUDAExecutionProvider" in list(get_providers())
        except Exception:
            ort_has_cuda = False

        if cuda_requested or (auto_mode and (ort_has_cuda or _is_cuda_available())):
            return (["CUDAExecutionProvider", "CPUExecutionProvider"], 0, auto_mode)
        return (["CPUExecutionProvider"], -1, False)

    def healthcheck(self) -> tuple[bool, str]:
        """Verify `insightface`, `cv2`, and optional local weights directory."""
        if importlib.util.find_spec("insightface") is None:
            return (False, "insightface package not installed (install extra [ml])")
        if importlib.util.find_spec("cv2") is None:
            return (False, "opencv-python-headless package not installed (install extra [ml])")

        try:
            weights_path = self.resolve_weights_path()
        except ValueError as exc:
            return (False, str(exc))

        if weights_path is not None and not weights_path.exists():
            return (False, f"Configured InsightFace path missing: {weights_path.as_posix()}")

        providers, _ctx_id, _ = self._resolve_ort_providers()
        return (True, f"insightface ready ({self.config.model_name}, {providers[0]})")

    def _load_app(self) -> Any:
        if self._app is not None:
            return self._app

        try:
            app_mod = importlib.import_module("insightface.app")
            face_analysis_cls: Any = app_mod.FaceAnalysis
        except ImportError as exc:
            raise ProviderNotAvailableError(
                "insightface is not installed; install with `uv sync --extra ml`"
            ) from exc

        weights_path = self.resolve_weights_path()
        if weights_path is not None and not weights_path.exists():
            raise ProviderNotAvailableError(
                f"Local InsightFace model path not found: {weights_path.as_posix()}"
            )

        root_dir, model_name = self._resolve_root_and_name()
        root_dir.mkdir(parents=True, exist_ok=True)

        det_thresh = float(self.config.extra_params.get("det_thresh", 0.5))
        raw_det_size = self.config.extra_params.get("det_size", (640, 640))
        if isinstance(raw_det_size, (list, tuple)) and len(raw_det_size) == 2:
            det_size = (int(raw_det_size[0]), int(raw_det_size[1]))
        else:
            det_size = (640, 640)

        providers, ctx_id, allow_cpu_fallback = self._resolve_ort_providers()
        try:
            face_app = face_analysis_cls(
                name=model_name,
                root=str(root_dir),
                providers=providers,
            )
            face_app.prepare(ctx_id=ctx_id, det_thresh=det_thresh, det_size=det_size)
        except Exception:
            if not allow_cpu_fallback or providers == ["CPUExecutionProvider"]:
                raise
            face_app = face_analysis_cls(
                name=model_name,
                root=str(root_dir),
                providers=["CPUExecutionProvider"],
            )
            face_app.prepare(ctx_id=-1, det_thresh=det_thresh, det_size=det_size)

        self._app = face_app
        return self._app

    @staticmethod
    def _face_sort_key(face: Any) -> tuple[float, float]:
        bbox = getattr(face, "bbox", None)
        area = 0.0
        if bbox is not None and len(bbox) >= 4:
            x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        det_score = float(getattr(face, "det_score", 0.0) or 0.0)
        return (area, det_score)

    @staticmethod
    def _extract_face_gender(face: Any) -> str:
        raw_gender = getattr(face, "gender", None)
        if raw_gender is not None:
            try:
                g_val = int(raw_gender)
                if g_val == 1:
                    return "male"
                if g_val == 0:
                    return "female"
            except (TypeError, ValueError):
                pass
        raw_sex = getattr(face, "sex", None)
        if isinstance(raw_sex, str):
            norm = raw_sex.strip().lower()
            if norm in ("m", "male"):
                return "male"
            if norm in ("f", "female"):
                return "female"
        return "unknown"

    @staticmethod
    def _extract_mouth_open_ratio(
        face: Any,
        bbox: tuple[float, float, float, float],
    ) -> float | None:
        face_h = max(1.0, bbox[3] - bbox[1])
        lm106 = getattr(face, "landmark_2d_106", None)
        if lm106 is not None:
            pts = np.asarray(lm106, dtype=np.float32)
            if pts.ndim == 2 and pts.shape[0] >= 72 and pts.shape[1] >= 2:
                # InsightFace 2d106 mouth contour: upper/lower inner & outer vertical span
                upper = float(np.mean(pts[[62, 70], 1]))
                lower = float(np.mean(pts[[54, 65], 1]))
                return round(abs(lower - upper) / face_h, 5)
        lm68 = getattr(face, "landmark_3d_68", None)
        if lm68 is not None:
            pts68 = np.asarray(lm68, dtype=np.float32)
            if pts68.ndim == 2 and pts68.shape[0] >= 68 and pts68.shape[1] >= 2:
                upper = float(pts68[62, 1])
                lower = float(pts68[66, 1])
                return round(abs(lower - upper) / face_h, 5)
        return None

    def extract_face_observations(self, image_path: Path) -> list[FaceObservation]:
        """Detect faces and return embeddings with bbox, gender, age, and lip-aperture ratio."""
        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found for face recognition: {image_path.as_posix()}"
            )

        try:
            cv2_mod = importlib.import_module("cv2")
        except ImportError as exc:
            raise ProviderNotAvailableError(
                "opencv-python-headless is not installed; install with `uv sync --extra ml`"
            ) from exc

        raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
        if raw_bytes.size == 0:
            raise ProviderError(f"Failed to read empty image file: {image_path.name}")
        img = cv2_mod.imdecode(raw_bytes, cv2_mod.IMREAD_COLOR)
        if img is None:
            raise ProviderError(f"Failed to decode image for face analysis: {image_path.name}")

        face_app = self._load_app()
        faces = list(face_app.get(img))
        if not faces:
            return []

        faces.sort(key=self._face_sort_key, reverse=True)
        observations: list[FaceObservation] = []
        for face in faces:
            raw_emb = getattr(face, "normed_embedding", None)
            if raw_emb is None:
                raw_emb = getattr(face, "embedding", None)
            if raw_emb is None:
                continue
            emb = l2_normalize(np.asarray(raw_emb, dtype=np.float32))
            raw_bbox = getattr(face, "bbox", None)
            if raw_bbox is not None and len(raw_bbox) >= 4:
                bbox = (
                    float(raw_bbox[0]),
                    float(raw_bbox[1]),
                    float(raw_bbox[2]),
                    float(raw_bbox[3]),
                )
            else:
                bbox = (0.0, 0.0, 0.0, 0.0)
            det_score = float(getattr(face, "det_score", 1.0) or 1.0)
            raw_age = getattr(face, "age", None)
            age = int(raw_age) if isinstance(raw_age, (int, float)) else None
            observations.append(
                FaceObservation(
                    embedding=emb,
                    bbox=bbox,
                    det_score=det_score,
                    gender=self._extract_face_gender(face),
                    age=age,
                    mouth_open_ratio=self._extract_mouth_open_ratio(face, bbox),
                )
            )
        return observations

    def extract_face_embeddings(self, image_path: Path) -> list[npt.NDArray[np.float32]]:
        """Detect faces in *image_path* and return L2-normalized ArcFace embeddings."""
        return [obs.embedding for obs in self.extract_face_observations(image_path)]


class PyannoteVoiceprintProvider(BaseVoiceprintProvider):
    """Local `pyannote.audio` voiceprint provider (`Model` + `Inference(window='whole')`)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._inference: Any = None
        self._model: Any = None

    def unload(self) -> None:
        """Drop cached pyannote model/inference references and release GPU memory."""
        self._inference = None
        self._model = None
        super().unload()

    def _resolve_hf_token(self) -> str | None:
        key_name = self.config.secret_name or "HF_TOKEN"
        if self.secrets is not None:
            return self.secrets.get(key_name)
        raw = os.environ.get(key_name)
        return raw.strip() if raw and raw.strip() else None

    def _resolve_local_wespeaker_path(self) -> Path | None:
        weights_path = self.resolve_weights_path()
        if weights_path is not None:
            return weights_path
        for candidate in (
            self.models_dir / "diarizen" / "wespeaker" / "pytorch_model.bin",
            self.models_dir / "wespeaker" / "pytorch_model.bin",
        ):
            if candidate.is_file():
                return candidate
        return None

    def healthcheck(self) -> tuple[bool, str]:
        """Verify `pyannote.audio` is installed and local weights or HF_TOKEN exist."""
        if importlib.util.find_spec("pyannote.audio") is None:
            return (False, "pyannote.audio package not installed (install extra [ml])")

        try:
            weights_path = self._resolve_local_wespeaker_path()
        except ValueError as exc:
            return (False, str(exc))

        if weights_path is not None:
            if not weights_path.exists():
                return (
                    False,
                    f"Configured pyannote voiceprint weights missing: {weights_path.as_posix()}",
                )
            return (True, f"pyannote voiceprint ready (local: {weights_path.name})")

        if not self._resolve_hf_token():
            return (False, f"HF_TOKEN not set for gated voiceprint model {self.config.model_name}")

        return (True, f"pyannote voiceprint ready ({self.config.model_name})")

    def _load_inference(self) -> Any:
        if self._inference is not None:
            return self._inference

        try:
            pyannote_mod = importlib.import_module("pyannote.audio")
            model_cls: Any = pyannote_mod.Model
            inference_cls: Any = pyannote_mod.Inference
        except ImportError as exc:
            raise ProviderNotAvailableError(
                "pyannote.audio is not installed; install with `uv sync --extra ml`"
            ) from exc

        weights_path = self._resolve_local_wespeaker_path()
        hf_token = self._resolve_hf_token()
        if weights_path is not None:
            if not weights_path.exists():
                raise ProviderNotAvailableError(
                    f"Local pyannote voiceprint weights not found: {weights_path.as_posix()}"
                )
            source = str(weights_path)
        else:
            source = self.config.model_name or "pyannote/wespeaker-voxceleb-resnet34-LM"

        if hf_token is not None:
            model = model_cls.from_pretrained(source, token=hf_token)
        else:
            model = model_cls.from_pretrained(source)

        configured_device = self.config.device.strip().lower()
        wants_cuda = configured_device == "cuda" or (
            configured_device == "auto" and _is_cuda_available()
        )
        torch_device: Any = None
        if wants_cuda:
            try:
                torch_mod = importlib.import_module("torch")
                if bool(torch_mod.cuda.is_available()):
                    torch_device = torch_mod.device("cuda")
                    if hasattr(model, "to"):
                        model.to(torch_device)
            except Exception:
                torch_device = None

        if torch_device is not None:
            try:
                inference = inference_cls(model, window="whole", device=torch_device)
            except TypeError:
                inference = inference_cls(model, window="whole")
                if hasattr(inference, "to"):
                    inference.to(torch_device)
        else:
            inference = inference_cls(model, window="whole")

        self._model = model
        self._inference = inference
        return self._inference

    def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
        """Extract an L2-normalized speaker embedding from *audio_path*."""
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found for voiceprint: {audio_path.as_posix()}")

        inference = self._load_inference()
        audio_input = load_audio_for_pyannote(audio_path)
        raw_out = inference(audio_input)
        if hasattr(raw_out, "data"):
            raw_out = raw_out.data
        if hasattr(raw_out, "detach"):
            raw_out = raw_out.detach().cpu().numpy()

        arr = np.asarray(raw_out, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[0] if arr.shape[0] == 1 else np.mean(arr, axis=0)
        elif arr.ndim > 2:
            arr = np.mean(arr.reshape(-1, arr.shape[-1]), axis=0)

        return l2_normalize(arr)
