# cine-pipeline

100% local-first, tunnel-ready automated media dubbing, subtitle, and cleanup pipeline.

## Key Capabilities
- **3-Pass Audio Stem Separation** (`audio-separator` RoFormer: Crowd -> Vocals/M&E -> DeReverb).
- **Anti-Hallucination ASR & Subtitle Sync** (`faster-whisper` `large-v3-turbo` + `onnx-asr` Parakeet arbiter with confident-word protection + `DiariZen` `BUT-FIT/diarizen-wavlm-large-s80-md-v2` default with automatic `pyannote/speaker-diarization-community-1` fallback, explicit `source_language` / `auto` support, high-confidence speech preservation, or `ffsubsync` 5-point alignment).
- **Incremental Local LLM Translation** (Ollama `qwen3:8b` / `qwen3:14b` via `/v1`, explicit `source_language` -> `target_language`, ~10-min filtered glossary blocks + 3-min chunks with -3/+3 min sliding context, batched & plain-text missing-segment rescue, target-language script validator, number/abbreviation verbalization for TTS).
- **Voice Matching & Dual-Mode TTS** (`SOURCE_CLONE` or `VOICE_BANK` with Cast Filter `selected_voice_bank_ids`, strict 1-to-1 conflict resolution with face priority & reaction-frame guard, InsightFace visual gender override for all speakers, optional `deep_cast_anchoring` progressive frame scan + split local voiceprint anchor thresholds `0.55` free / `0.62` multi-cluster, `ruaccent` + `Andreevai/f5-tts-russian-emotional`, gap slack + 5% deadband, `atempo` clamped to `[0.9, 1.25]`).
- **M&E Sidechain Ducking, 2D Screen Auto-Crop & MKV Mux** (`mix_orig_vocals=False` default, static pre-mix RMS normalization, `sidechaincompress` + `alimiter` + robust Otsu/motion+brightness 2D `(x, y, w, h)` screen auto-crop with skip diagnostics + `libvidstab` / `hqdn3d` + explicit language streams).
- **Zero-Spoiler Blind Mode (`blind_mode=True`)**: numeric telemetry only in stdout, `pipeline.log`, `health_report.json`, SSE, and API responses.
- **4-Tab WebUI** (`/api/v1/` + Review Editor + language selectors, Cast Filter & deep cast anchoring toggle + provider/model presets & Ollama `/api/tags` discovery + chunked upload + SSE keepalive + optional password/Bearer auth).

---

## Windows Local Quickstart (Offline + Ollama)

1. **Install prerequisites**:
   - Python 3.11 & [`uv`](https://docs.astral.sh/uv/)
   - Full FFmpeg (with `libvidstab`):
     ```powershell
     winget install -e --id Gyan.FFmpeg
     ```
   - [Ollama](https://ollama.com/) with local model:
     ```powershell
     ollama pull qwen3:8b
     ```

2. **Install project dependencies**:
   ```powershell
   uv sync --extra ml
   ```

3. **Verify environment, run CPU quality eval, and launch WebUI**:
   ```powershell
   uv run --no-sync cine-pipeline doctor
   uv run --no-sync cine-pipeline eval
   uv run --no-sync cine-pipeline ui
   ```
   *(Pass `--no-sync` after `uv sync --extra ml` so `uv run` does not uninstall ML extras.)*
   Open `http://127.0.0.1:8000`.

---

## Quality Presets (`--preset`)

Choose a preset in the WebUI (**«Обработка»**) or via CLI (`cine-pipeline run movie.mkv --preset <name>`). Any manual checkbox/CLI flag overrides the preset without resetting your choices:

| Preset | Best for | Key settings |
| :--- | :--- | :--- |
| **`fast`** | Clean YouTube / web videos | Fast audio stem separation (`Vocals/M&E` only), `max_llm_length_retries=0`, no video filters, keeps your selected dub mode |
| **`balanced`** *(default)* | Regular movies & series | Full 3-pass RoFormer audio cleanup, `DiariZen` diarization, `voice_bank` mode, `max_llm_length_retries=1` |
| **`cinema`** | Noisy multi-speaker scenes & cam/screen rips | Full 3-pass audio cleanup, `deep_cast_anchoring=True` (with per-line face overrides), `hqdn3d` + `vidstab` video cleanup (`auto-crop` remains optional) |

---

## Preparing `voice_pack.zip` Locally

Extract actor/archetype references into `assets/voice_bank/` and pack them as a portable POSIX ZIP (strictly excluding `.env` and `.secrets.json`):

```powershell
uv run --no-sync cine-pipeline voice-bank extract `
  --id alex `
  --name "Alex" `
  --ru-source path\to\ru_sample.wav `
  --ru-text "Точный текст русской реплики." `
  --en-source path\to\en_sample.wav `
  --face-image path\to\face.jpg

uv run --no-sync cine-pipeline voice-bank export voice_pack.zip
```

You can also manage entries and download/upload `voice_pack.zip` in the **«Банк голосов»** tab of the WebUI.

Tracked character samples under `assets/voice_bank/cast/` are included in the repository. Expected layout per character ID:

```text
assets/voice_bank/cast/<character_id>/
  ru_ref.wav            # Target-language TTS reference
  face_embedding.npy    # Optional ArcFace embedding
  faces/                # Optional reference face photo(s)
```

---

## Docker & RunPod Deployment

- **Local / Server Docker Compose** (connects to host Ollama via `host.docker.internal:11434/v1` by default, or set `START_OLLAMA=true` for embedded Ollama):
  ```bash
  ollama pull qwen3:8b
  docker compose up --build -d
  ```
- **RunPod GPU Single-Container Guide**: see [docs/DEPLOY_RUNPOD.md](docs/DEPLOY_RUNPOD.md).
- **Native Windows GPU Server Guide (no Docker/WSL2)**: see [docs/DEPLOY_WINDOWS_SERVER.md](docs/DEPLOY_WINDOWS_SERVER.md).

---

## Verification Gates

```powershell
# Fast unit gate (ruff, mypy --strict, pytest tests/unit)
.\scripts\check.ps1

# Full gate including real FFmpeg/FFprobe E2E, crash-resume, and Zero-Spoiler audit
.\scripts\check.ps1 -Integration
```
