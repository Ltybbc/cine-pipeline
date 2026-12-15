# RunPod GPU Deployment Guide (`cine-pipeline`)

This guide covers deploying `cine-pipeline` to a Linux GPU Pod on RunPod in **single-container mode** (built-in `ollama serve`, `sshd` for SSH tunneling, and `cine-pipeline ui` on port `8000`) with persistent storage on `/workspace`.

---

## 1. Prepare `voice_pack.zip` at Home (Windows)

Before launching a GPU Pod, prepare your voice bank locally so you only upload a single clean ZIP archive:

1. Extract cast/archetype entries via WebUI (**«Банк голосов»**) or CLI:
   ```powershell
   uv run --no-sync cine-pipeline voice-bank extract `
     --id hero_alex `
     --name "Alex" `
     --ru-source samples\alex_ru.wav `
     --ru-text "Точная расшифровка русской реплики." `
     --en-source samples\alex_en.wav `
     --face-image samples\alex_face.jpg
   ```
2. Export portable archive:
   ```powershell
   uv run --no-sync cine-pipeline voice-bank export voice_pack.zip
   ```
   `export` writes strictly relative POSIX paths (`cast/...`, `archetypes/...`, `manifest.json`) and never includes `.env` or `.secrets.json`.

---

## 2. RunPod Pod & Persistent Volume Setup

1. **Network Volume**: attach a persistent volume mounted at `/workspace` (recommended: `>= 80 GB` for RoFormer, Whisper, Parakeet, F5-TTS, Ollama weights, and video intermediates).
2. **Docker Image**: build from `Dockerfile` in this repository.
   - `ffmpeg` with `libvidstab` is verified at build time.
   - `ollama` and `openssh-server` are installed inside the image.
   - `entrypoint.sh` automatically starts `sshd` (`START_SSH=true`) and background `ollama serve` (`START_OLLAMA=true`).
3. **Environment Variables** (set in RunPod Pod Template):
   | Variable | Default / Recommended | Purpose |
   |---|---|---|
   | `WORK_DIR` | `/workspace/work` | SQLite WAL `state.db`, job dirs, `.secrets.json` |
   | `MODELS_DIR` | `/workspace/models` | `audio_separator/`, `faster_whisper/`, `insightface/` |
   | `VOICE_BANK_DIR` | `/workspace/assets/voice_bank` | Imported `voice_pack.zip` |
   | `HF_HOME` | `/workspace/models/cache/huggingface` | HuggingFace cache (Parakeet, pyannote, F5-TTS) |
   | `TORCH_HOME` | `/workspace/models/cache/torch` | PyTorch cache |
   | `OLLAMA_MODELS` | `/workspace/models/ollama` | Persistent Ollama LLM weights |
   | `LOCAL_LLM_MODEL` | `qwen3:8b` (or `qwen3:14b` on 24 GB+ VRAM) | Local translation & glossary model |
   | `BLIND_MODE` | `true` | Zero-Spoiler enforcement |
   | `CINE_UI_PASSWORD` | *(strong password)* | Protects WebUI & `/api/v1/*` |
   | `CINE_API_TOKEN` | *(optional Bearer token)* | API/SSE automation token |
   | `HF_TOKEN` | *(optional)* | Needed only for gated `pyannote` diarization/voiceprint |
   | `PUBLIC_KEY` | *(your SSH public key)* | Auto-added to `/root/.ssh/authorized_keys` |
4. **Exposed Ports**: `22` (SSH) and `8000` (HTTP UI/API — keep private behind SSH tunnel unless auth is enabled).

---

## 3. Prefetch Model Weights on the Pod

Connect to the Pod terminal (or SSH) and cache all local weights onto `/workspace/models`:

```bash
# 1. Inspect download plan without network transfer
cine-pipeline prefetch --dry-run

# 2. Download all local ML weights (missing HF_TOKEN only warns & skips gated pyannote)
cine-pipeline prefetch

# 3. Pull the local Ollama LLM model onto /workspace/models/ollama
ollama pull qwen3:8b
# Or for 24 GB+ GPU profile:
# ollama pull qwen3:14b
```

---

## 4. Connect via SSH Tunnel (Recommended)

Do not expose port `8000` publicly without `CINE_UI_PASSWORD` / `CINE_API_TOKEN`. Forward it over SSH from your Windows machine:

```powershell
ssh -L 8000:127.0.0.1:8000 root@<RUNPOD_IP> -p <RUNPOD_SSH_PORT>
```

Keep the SSH session open and open `http://127.0.0.1:8000` in your browser.
- If `CINE_UI_PASSWORD` or `CINE_API_TOKEN` is set, click **«Войти»** in the header (or submit the login dialog).
- Import `voice_pack.zip` in the **«Банк голосов»** tab.

---

## 5. Blind Rehearsal Checklist (Dry Run)

Run these checks before processing a real film to verify environment health and Zero-Spoiler guarantees:

1. **System & GPU diagnostics**:
   ```bash
   cine-pipeline doctor --strict
   ```
   Verify `ffmpeg` (`vidstab=yes`, `nvenc=yes`), `cuda` (`OK`), `ollama` (`OK`), and `hf_token` (`OK`).
2. **CPU quality & invariant bench**:
   ```bash
   cine-pipeline eval --output /workspace/work/eval_report.json
   ```
   Confirm `passed: true` across ASR hallucinations, subtitle sync, `atempo` `[0.9, 1.25]`, and `VoiceMatcher`.
3. **Synthetic blind run**:
   ```bash
   cine-pipeline make-fixture -d 15 -o /workspace/work/dry_fixture.mp4
   cine-pipeline run /workspace/work/dry_fixture.mp4 --job-id dry_run_01 --blind
   ```
4. **Verify outputs without spoilers**:
   - Inspect `/workspace/work/dry_run_01/health_report.json` (numeric telemetry only).
   - Inspect streams of `/workspace/work/dry_run_01/output_final.mkv`:
     ```bash
     ffprobe -v quiet -print_format json -show_streams /workspace/work/dry_run_01/output_final.mkv
     ```
   - Confirm `rus` dub + `eng` original + `rus` subtitles are present and no dialogue text appeared in `pipeline.log` or terminal output.
