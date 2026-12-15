# cine-pipeline

100% local-first, tunnel-ready automated media dubbing, subtitle, and cleanup pipeline.

## Key Capabilities
- **3-Pass Audio Stem Separation** (`audio-separator` RoFormer: Crowd -> Vocals/M&E -> DeReverb).
- **Anti-Hallucination ASR & Subtitle Sync** (`faster-whisper` `large-v3-turbo` + `onnx-asr` Parakeet arbiter + `pyannote/speaker-diarization-community-1` or optional `DiariZen`, or `ffsubsync` 5-point alignment).
- **Incremental Local LLM Translation** (Ollama `qwen3:8b` / `qwen3:14b` via `/v1`, ~10-min glossary blocks + 3-min chunks with -3/+3 min sliding context, max 1 length retry, `seed`/`num_ctx` support).
- **Dual-Mode Russian TTS** (`SOURCE_CLONE` or `VOICE_BANK` with triple-signal Kuhn-Munkres matching: voice + InsightFace ArcFace + glossary context; `ruaccent` + `Andreevai/f5-tts-russian-emotional`; gap slack + 5% deadband, `atempo` clamped to `[0.9, 1.25]`, `soundfile` reference loading).
- **M&E Sidechain Ducking & MKV Mux** (`mix_orig_vocals=False` default, static pre-mix RMS normalization without breathing `loudnorm`, `sidechaincompress` + `alimiter` + `libvidstab` / `hqdn3d` + explicit `rus`/`eng` streams).
- **Zero-Spoiler Blind Mode (`blind_mode=True`)**: numeric telemetry only in stdout, `pipeline.log`, `health_report.json`, SSE, and API responses.
- **4-Tab Russian WebUI** (`/api/v1/` + Review Editor + provider/model presets & Ollama `/api/tags` discovery + chunked upload + SSE keepalive + optional password/Bearer auth).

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
