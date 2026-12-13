# Native Windows GPU Server Deployment Guide (`cine-pipeline`)

This guide covers running `cine-pipeline` natively on a **Windows GPU server** (without Docker or WSL2).

---

## 1. Prerequisites

1. **NVIDIA GPU Driver + CUDA Runtime** (verify `nvidia-smi` works in PowerShell).
2. **Python 3.11 & `uv`**:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
3. **Full FFmpeg with `libvidstab`**:
   ```powershell
   winget install -e --id Gyan.FFmpeg
   ```
   *(If `winget` is unavailable on Windows Server, download `ffmpeg-*-full_build.zip` from `https://github.com/GyanD/codexffmpeg/releases`, extract it e.g. to `C:\ffmpeg`, and add `C:\ffmpeg\bin` to `PATH`.)*
4. **Ollama for Windows**:
   Install from [ollama.com](https://ollama.com/download/windows), then pull the local translation model:
   ```powershell
   ollama pull qwen3:8b
   # Or for 24 GB+ VRAM GPUs:
   # ollama pull qwen3:14b
   ```

---

## 2. Install & Prefetch Local Model Weights

```powershell
uv sync --extra ml
uv run --no-sync cine-pipeline doctor
uv run --no-sync cine-pipeline prefetch --dry-run
uv run --no-sync cine-pipeline prefetch
uv run --no-sync cine-pipeline eval
```

- `--no-sync` prevents `uv run` from removing installed `--extra ml` packages.
- `doctor` verifies `ffmpeg` (`vidstab=yes`, `nvenc=yes`), `cuda`, `ollama`, and optional `HF_TOKEN`.
- `prefetch` downloads all default local ML weights; if `HF_TOKEN` is unset, gated `pyannote` models emit a `WARN` and remaining models still download.
- `eval` runs the CPU quality & invariant bench and writes `work\eval_report.json`.

---

## 3. Launch the Server (`scripts/start_server.ps1`)

By default, `scripts/start_server.ps1` binds to `127.0.0.1:8000` and automatically starts `ollama serve` in the background if Ollama is not already listening:

```powershell
.\scripts\start_server.ps1
```

### Storing Weights & Jobs on a Dedicated Drive (`-DataRoot`)

```powershell
.\scripts\start_server.ps1 -DataRoot D:\cine_data
```

This creates and exports `MODELS_DIR`, `WORK_DIR`, `VOICE_BANK_DIR`, `HF_HOME`, `TORCH_HOME`, `XDG_CACHE_HOME`, and `OLLAMA_MODELS` under `D:\cine_data`.

### Optional Flags
- `-HostAddr "0.0.0.0"` — bind to all interfaces (see security notes below).
- `-Port 8000` — HTTP port.
- `-StartOllama:$false` — skip automatic `ollama serve` startup if Ollama runs as a service.

---

## 4. Connecting Remotely

### Option A: RDP + Local Browser (Safest)
Keep `-HostAddr "127.0.0.1"`, connect to the Windows Server via RDP, and open `http://127.0.0.1:8000`.

### Option B: Windows OpenSSH Tunnel (Recommended for Remote Workstations)
Enable OpenSSH Server on the Windows GPU Server, keep `-HostAddr "127.0.0.1"`, and forward port `8000` from your client machine:

```powershell
ssh -L 8000:127.0.0.1:8000 <USER>@<WINDOWS_SERVER_IP>
```

Then open `http://127.0.0.1:8000` locally.

### Option C: Direct LAN / WAN Port (Password-Protected)
If binding `-HostAddr "0.0.0.0"`, **always** set `CINE_UI_PASSWORD` (or `CINE_API_TOKEN`) in `.env` or environment variables before launching, and allow TCP `8000` in Windows Defender Firewall:

```powershell
$env:CINE_UI_PASSWORD = "your-strong-studio-password"
.\scripts\start_server.ps1 -HostAddr "0.0.0.0" -Port 8000 -DataRoot D:\cine_data
```
