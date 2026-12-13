# Project Rules: cine-pipeline (Local-First)

## Mission
Build a 100% local-first, tunnel-ready automated media pipeline: 3-stem audio cleanup,
anti-hallucination ASR + subtitle sync, chunked local LLM translation with glossary,
dual-mode Russian TTS (source clone or triple-signal voice bank with face matching),
video cleanup, pluggable model registry (local weights + optional API), REST API /api/v1/,
and 4-tab Russian WebUI.

## Non-Negotiable Invariants
1. **Local-First Default (CRITICAL):** Default pipeline MUST work completely locally with zero
   cloud API keys required. Default LLM is local OpenAI-compatible Ollama (`http://127.0.0.1:11434/v1`,
   model `qwen3:8b`). Keep external API adapters strictly optional via `ProviderRegistry`.
2. **Local LLM Context Discipline:** Never dump a full 2.5-hour script into one LLM prompt.
   Run ASR repair and glossary extraction incrementally in ~10-minute blocks (merging glossary),
   and translation in 3-minute chunks with -3/+3 min sliding context.
3. **Zero-Spoiler Logging (CRITICAL):** When `blind_mode=True` (default), NEVER print or stream
   transcripts, glossary terms, character names, or translations to stdout, stderr, logs, SSE,
   or exception tracebacks. Output numeric telemetry only.
4. **No Test Weakening:** NEVER delete, skip, or relax existing tests to pass verification.
5. **Checkpoint Resumability:** Every stage and chunk persists state to SQLite WAL (`state.db`)
   and disk artifacts. Re-running resumes automatically.
6. **Cross-Platform Portability (Windows -> Linux Server):**
   - Store all paths inside `assets/voice_bank/` and `models/` as relative POSIX paths.
   - Block path traversal (`..`) outside allowed root directories.
7. **2026 Local Stack:**
   - `audio-separator` (RoFormer Crowd / Viperx / DeReverb), `faster-whisper` (`large-v3-turbo`),
     `onnx-asr` (`nemo-parakeet-tdt-0.6b-v3`), `pyannote/speaker-diarization-community-1` (`token=`),
     `insightface` (ArcFace), `ruaccent`, `f5-tts` (`Misha24-10/F5-TTS_RUSSIAN`), local Ollama via `httpx`.
8. **External Gate (Windows & Linux):** A stage is done only when `scripts/check.ps1` (or `make check`)
   running `ruff check`, `mypy src`, and `pytest tests/unit` passes with zero errors and `PROGRESS.md` is updated.
## MCP Usage Rules
- Use `context7` to verify current API signatures before writing code for `pyannote.audio`, `faster-whisper`, `audio-separator`, `onnx-asr`, `f5-tts`, `insightface`, or `fastapi`.
- Use `serena` symbol navigation when refactoring across `schemas.py`, `providers/`, and `stages/` (from S2 onward).
