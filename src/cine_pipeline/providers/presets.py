"""Built-in provider, endpoint, environment, and model presets plus Ollama `/api/tags` discovery."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

import httpx

from cine_pipeline.config import AppSettings, is_running_in_docker
from cine_pipeline.http_client import make_http_client

ENDPOINT_PRESETS: list[dict[str, Any]] = [
    {
        "id": "ollama_native",
        "label": "Ollama (Локально 127.0.0.1:11434)",
        "url": "http://127.0.0.1:11434/v1",
        "group": "local",
        "provider_id": "openai_compat",
        "mode": "local_custom",
        "secret_name": None,
    },
    {
        "id": "ollama_docker_host",
        "label": "Ollama на хосте из Docker (host.docker.internal:11434)",
        "url": "http://host.docker.internal:11434/v1",
        "group": "docker",
        "provider_id": "openai_compat",
        "mode": "local_custom",
        "secret_name": None,
    },
    {
        "id": "ollama_docker_service",
        "label": "Ollama в Docker-сети (ollama:11434)",
        "url": "http://ollama:11434/v1",
        "group": "docker",
        "provider_id": "openai_compat",
        "mode": "local_custom",
        "secret_name": None,
    },
    {
        "id": "lm_studio_local",
        "label": "LM Studio (Локально 127.0.0.1:1234)",
        "url": "http://127.0.0.1:1234/v1",
        "group": "local",
        "provider_id": "openai_compat",
        "mode": "local_custom",
        "secret_name": None,
    },
    {
        "id": "lm_studio_docker_host",
        "label": "LM Studio на хосте из Docker (host.docker.internal:1234)",
        "url": "http://host.docker.internal:1234/v1",
        "group": "docker",
        "provider_id": "openai_compat",
        "mode": "local_custom",
        "secret_name": None,
    },
    {
        "id": "local_vllm_8000",
        "label": "vLLM / OpenAI-compat (127.0.0.1:8000)",
        "url": "http://127.0.0.1:8000/v1",
        "group": "local",
        "provider_id": "openai_compat",
        "mode": "local_custom",
        "secret_name": None,
    },
    {
        "id": "local_openai_8080",
        "label": "llama.cpp / OpenAI-compat (127.0.0.1:8080)",
        "url": "http://127.0.0.1:8080/v1",
        "group": "local",
        "provider_id": "openai_compat",
        "mode": "local_custom",
        "secret_name": None,
    },
    {
        "id": "cloud_openai",
        "label": "OpenAI API (api.openai.com)",
        "url": "https://api.openai.com/v1",
        "group": "cloud",
        "provider_id": "openai_compat",
        "mode": "external_api",
        "secret_name": "OPENAI_API_KEY",
    },
    {
        "id": "cloud_openrouter",
        "label": "OpenRouter API (openrouter.ai)",
        "url": "https://openrouter.ai/api/v1",
        "group": "cloud",
        "provider_id": "openai_compat",
        "mode": "external_api",
        "secret_name": "OPENROUTER_API_KEY",
    },
    {
        "id": "cloud_deepseek",
        "label": "DeepSeek API (api.deepseek.com)",
        "url": "https://api.deepseek.com/v1",
        "group": "cloud",
        "provider_id": "openai_compat",
        "mode": "external_api",
        "secret_name": "DEEPSEEK_API_KEY",
    },
    {
        "id": "cloud_gemini_openai",
        "label": "Google Gemini (OpenAI-compat)",
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "group": "cloud",
        "provider_id": "openai_compat",
        "mode": "external_api",
        "secret_name": "GEMINI_API_KEY",
    },
    {
        "id": "cloud_gemini_sdk",
        "label": "Google Gemini SDK (без URL)",
        "url": "",
        "group": "cloud",
        "provider_id": "gemini",
        "mode": "external_api",
        "secret_name": "GEMINI_API_KEY",
    },
]

STAGE_PRESETS: dict[str, dict[str, Any]] = {
    "audio_crowd": {
        "providers": ["audio_separator"],
        "supports_url": False,
        "supports_local_weights": True,
        "models": [
            {
                "provider_id": "audio_separator",
                "name": "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt",
                "label": "RoFormer Crowd ViperX (по умолчанию)",
            },
        ],
    },
    "audio_vocals": {
        "providers": ["audio_separator"],
        "supports_url": False,
        "supports_local_weights": True,
        "models": [
            {
                "provider_id": "audio_separator",
                "name": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
                "label": "BS-RoFormer ep_317 Vocals/M&E (по умолчанию)",
            },
        ],
    },
    "audio_dereverb": {
        "providers": ["audio_separator"],
        "supports_url": False,
        "supports_local_weights": True,
        "models": [
            {
                "provider_id": "audio_separator",
                "name": "dereverb_mel_band_roformer_mono_anvuew.ckpt",
                "label": "Mel-Band RoFormer DeReverb anvuew (по умолчанию)",
            },
            {
                "provider_id": "audio_separator",
                "name": "deverb_bs_roformer_8_384dim_10depth.ckpt",
                "label": "BS-RoFormer DeReverb (резервная)",
            },
        ],
    },
    "asr_primary": {
        "providers": ["faster_whisper", "openai_compat"],
        "supports_url": True,
        "supports_local_weights": True,
        "models": [
            {
                "provider_id": "faster_whisper",
                "name": "large-v3-turbo",
                "label": "Whisper large-v3-turbo (8 ГБ, быстро)",
            },
            {
                "provider_id": "faster_whisper",
                "name": "large-v3",
                "label": "Whisper large-v3 (40/80 ГБ, макс. точность)",
            },
            {
                "provider_id": "faster_whisper",
                "name": "distil-large-v3",
                "label": "Whisper distil-large-v3",
            },
            {
                "provider_id": "openai_compat",
                "name": "whisper-1",
                "label": "OpenAI-compat whisper-1",
            },
        ],
    },
    "asr_arbiter": {
        "providers": ["onnx_asr"],
        "supports_url": False,
        "supports_local_weights": True,
        "models": [
            {
                "provider_id": "onnx_asr",
                "name": "nemo-parakeet-tdt-0.6b-v3",
                "label": "NeMo Parakeet TDT 0.6B v3 (по умолчанию)",
            },
        ],
    },
    "diarization": {
        "providers": ["pyannote", "diarizen"],
        "supports_url": False,
        "supports_local_weights": True,
        "models": [
            {
                "provider_id": "pyannote",
                "name": "pyannote/speaker-diarization-community-1",
                "label": "Pyannote Community-1 (по умолчанию)",
            },
            {
                "provider_id": "pyannote",
                "name": "pyannote/speaker-diarization-3.1",
                "label": "Pyannote 3.1",
            },
            {
                "provider_id": "diarizen",
                "name": "BUT-FIT/diarizen-wavlm-large-s80-md-v2",
                "label": "DiariZen WavLM-Large (локальный конвейер)",
            },
        ],
    },
    "gender_classifier": {
        "providers": ["onnx_gender"],
        "supports_url": False,
        "supports_local_weights": True,
        "models": [
            {
                "provider_id": "onnx_gender",
                "name": "prithivMLmods/Common-Voice-Gender-Detection-ONNX",
                "label": "Common-Voice Gender Detection ONNX (по умолчанию)",
            },
        ],
    },
    "llm": {
        "providers": ["openai_compat", "gemini"],
        "supports_url": True,
        "supports_local_weights": False,
        "models": [
            {
                "provider_id": "openai_compat",
                "name": "qwen3:8b",
                "label": "Qwen 3 8B (Ollama 8 ГБ, по умолчанию)",
            },
            {
                "provider_id": "openai_compat",
                "name": "qwen3:14b",
                "label": "Qwen 3 14B (Ollama 16–24 ГБ)",
            },
            {
                "provider_id": "openai_compat",
                "name": "qwen3:32b",
                "label": "Qwen 3 32B (Ollama 40–80 ГБ)",
            },
            {
                "provider_id": "openai_compat",
                "name": "gemma3:27b",
                "label": "Gemma 3 27B (Ollama 40–80 ГБ)",
            },
            {
                "provider_id": "openai_compat",
                "name": "gpt-4o-mini",
                "label": "OpenAI gpt-4o-mini",
            },
            {
                "provider_id": "openai_compat",
                "name": "deepseek-chat",
                "label": "DeepSeek Chat",
            },
            {
                "provider_id": "gemini",
                "name": "gemini-4-hydrogen",
                "label": "Gemini 4 Hydrogen (Cloud)",
            },
            {
                "provider_id": "gemini",
                "name": "gemini-4-neon",
                "label": "Gemini 4 Neon (Cloud)",
            },
            {
                "provider_id": "gemini",
                "name": "gemini-2.5-flash",
                "label": "Gemini 2.5 Flash (Cloud)",
            },
        ],
    },
    "face_recognition": {
        "providers": ["insightface"],
        "supports_url": False,
        "supports_local_weights": True,
        "models": [
            {
                "provider_id": "insightface",
                "name": "buffalo_l",
                "label": "InsightFace buffalo_l (по умолчанию)",
            },
            {
                "provider_id": "insightface",
                "name": "antelopev2",
                "label": "InsightFace antelopev2",
            },
        ],
    },
    "voiceprint": {
        "providers": ["pyannote"],
        "supports_url": False,
        "supports_local_weights": True,
        "models": [
            {
                "provider_id": "pyannote",
                "name": "pyannote/wespeaker-voxceleb-resnet34-LM",
                "label": "Pyannote WeSpeaker ResNet34-LM (по умолчанию)",
            },
        ],
    },
    "accentizer": {
        "providers": ["ruaccent"],
        "supports_url": False,
        "supports_local_weights": True,
        "models": [
            {
                "provider_id": "ruaccent",
                "name": "turbo3.1",
                "label": "RUAccent turbo3.1 (по умолчанию)",
            },
            {
                "provider_id": "ruaccent",
                "name": "turbo3",
                "label": "RUAccent turbo3",
            },
        ],
    },
    "tts": {
        "providers": ["f5_tts", "openai_compat"],
        "supports_url": True,
        "supports_local_weights": True,
        "models": [
            {
                "provider_id": "f5_tts",
                "name": "Andreevai/f5-tts-russian-emotional",
                "label": "F5-TTS Russian Emotional (по умолчанию)",
            },
            {
                "provider_id": "f5_tts",
                "name": "Misha24-10/F5-TTS_RUSSIAN",
                "label": "F5-TTS Russian (Misha24-10)",
            },
            {
                "provider_id": "f5_tts",
                "name": "F5TTS_v1_Base",
                "label": "F5TTS_v1_Base (локальные веса)",
            },
            {
                "provider_id": "openai_compat",
                "name": "tts-1",
                "label": "OpenAI-compat tts-1",
            },
        ],
    },
    "video_upscale": {
        "providers": ["ffmpeg_clean"],
        "supports_url": False,
        "supports_local_weights": False,
        "models": [
            {
                "provider_id": "ffmpeg_clean",
                "name": "vidstab_hqdn3d",
                "label": "FFmpeg vidstab + hqdn3d (по умолчанию)",
            },
        ],
    },
}


def detect_environment_profile(settings: AppSettings) -> str:
    """Detect the active runtime environment profile key."""
    if is_running_in_docker():
        if "host.docker.internal" in settings.local_llm_base_url:
            return "docker_host_ollama"
        return "docker_embedded_ollama"
    if "host.docker.internal" in settings.local_llm_base_url:
        return "docker_host_ollama"
    return "windows_native"


def build_environment_profiles(settings: AppSettings) -> dict[str, dict[str, Any]]:
    """Return quick-switch environment profiles for LLM routing."""
    default_model = settings.local_llm_model or "qwen3:8b"
    return {
        "windows_native": {
            "label": "Windows Native",
            "hint": "Локальный запуск на хосте: Ollama по http://127.0.0.1:11434/v1.",
            "llm_patch": {
                "mode": "local_custom",
                "provider_id": "openai_compat",
                "api_base_url": "http://127.0.0.1:11434/v1",
                "model_name": default_model,
                "secret_name": None,
                "extra_params": {"think": False},
            },
        },
        "docker_host_ollama": {
            "label": "Docker → Host Ollama",
            "hint": "Контейнер обращается к Ollama на хосте через http://host.docker.internal:11434/v1.",
            "llm_patch": {
                "mode": "local_custom",
                "provider_id": "openai_compat",
                "api_base_url": "http://host.docker.internal:11434/v1",
                "model_name": default_model,
                "secret_name": None,
                "extra_params": {"think": False},
            },
        },
        "docker_embedded_ollama": {
            "label": "Docker Embedded Ollama",
            "hint": "Встроенный в контейнер процесс Ollama (START_OLLAMA=true, 127.0.0.1:11434).",
            "llm_patch": {
                "mode": "local_custom",
                "provider_id": "openai_compat",
                "api_base_url": "http://127.0.0.1:11434/v1",
                "model_name": default_model,
                "secret_name": None,
                "extra_params": {"think": False},
            },
        },
        "cloud_api": {
            "label": "Cloud API",
            "hint": "Облачный LLM через Gemini SDK (требуется GEMINI_API_KEY в секретах).",
            "llm_patch": {
                "mode": "external_api",
                "provider_id": "gemini",
                "api_base_url": None,
                "model_name": "gemini-4-hydrogen",
                "secret_name": "GEMINI_API_KEY",
                "extra_params": {},
            },
        },
    }


def derive_ollama_tags_url(base_url: str) -> str:
    """Validate *base_url* (`http`/`https`) and return its `{origin}/api/tags` URL."""
    clean = base_url.strip()
    if not clean:
        raise ValueError("base_url must not be empty")
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("base_url must be a valid http:// or https:// URL")
    trimmed = clean.rstrip("/")
    if trimmed.endswith("/v1"):
        trimmed = trimmed[:-3]
    return f"{trimmed}/api/tags"


def fetch_ollama_models(base_url: str, *, timeout: float = 3.0) -> dict[str, Any]:
    """Query `{base_url}/api/tags` and return available Ollama model descriptors."""
    tags_url = derive_ollama_tags_url(base_url)
    try:
        with make_http_client(tags_url, timeout=timeout) as client:
            resp = client.get(tags_url)
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "tags_url": tags_url,
            "models": [],
            "error": f"Ollama unreachable: {type(exc).__name__}",
        }

    if resp.status_code != 200:
        return {
            "ok": False,
            "tags_url": tags_url,
            "models": [],
            "error": f"HTTP {resp.status_code}",
        }

    try:
        payload = resp.json()
    except ValueError:
        return {
            "ok": False,
            "tags_url": tags_url,
            "models": [],
            "error": "Invalid JSON from Ollama /api/tags",
        }

    raw_models = payload.get("models", []) if isinstance(payload, dict) else []
    models: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw_models:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip() or name in seen:
            continue
        seen.add(name)
        size_val = item.get("size")
        size_bytes = int(size_val) if isinstance(size_val, int) and size_val >= 0 else None
        models.append({"name": name.strip(), "size_bytes": size_bytes})

    return {
        "ok": True,
        "tags_url": tags_url,
        "models": models,
        "error": None,
    }
