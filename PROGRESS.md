# Build Progress: cine-pipeline

- [x] S1: Core scaffold, unified schemas, SQLite WAL state, SecretsStore, blind logger, fixture CLI
- [x] S2: ProviderRegistry base + s01_extract (ffprobe) + s02_audio_stems (3-pass RoFormer)
- [x] S3: ASR provider + s03_asr_diarize (Whisper + Parakeet arbiter + pyannote) + s03b_sub_sync
- [x] S4: LLM provider (local Ollama + OpenAI-compat) + s04_llm_translate (±3 min) + subtitles (.ass/.srt)
- [x] S5: Voice bank (POSIX + ZIP export/import), InsightFace triple-signal matcher, Voice extractor
- [x] S6: TTS provider (RUAccent + F5-TTS + optional API) + s05_tts_dub + s06_mix_video (MKV)
- [x] S7: REST API /api/v1/ + 4-tab WebUI (chunked upload, SSE keepalive, password/Bearer auth)
- [x] S8: Dockerfile (RunPod), prefetch, eval_bench, integration & Zero-Spoiler audit, WebUI polish
- [x] Pre-ML Audit Fixes: CUDA 12.6 `uv.lock` + `onnxruntime-gpu` + conflict exclusions, `--no-sync` scripts/docs, F5-TTS/RUAccent/AudioSeparator/LLM/VideoClean provider & VRAM fixes, S04c/S06/UTF-8 stage fixes, API path/voice-bank/reset/telemetry & live WebUI SSE fixes
