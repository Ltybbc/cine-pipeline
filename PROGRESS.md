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
- [x] Real-Scene Dubbing, Diarization & Mixing Quality: S03 adjacent same-speaker segment merging (`<0.45s` gap, `<=8.0s`) + Pyannote `min_speakers`/`max_speakers` & `clustering.threshold=0.55`, S04b `1.2s` min subtitle duration (`0.05s` gap guard), S05 no-hard-cut pause spillover (`0.08s` guard) + `atempo<=1.25` + `40ms` fade-out, S06 M&E `highpass=60`/`lowshelf` bass control + ducked original vocals reaction preservation
- [x] U1 Upgrade Package: cumulative SQLite `metrics_json` + `HealthReport` resume restoration & cascade reset + Zero-Spoiler diagnostics, S02 `dereverb_mel_band_roformer_mono_anvuew.ckpt` + CUDA `use_autocast` & 8/40/80 GB `roformer_batch_size` scaling, S05 `Andreevai/f5-tts-russian-emotional` + ref trimming (`<=10.5s`, `ref_text=""` on trim) + `0.6s` silence tail + bidirectional borrowing + `librubberband` (`pitchq=quality`, `atempo` fallback), S06 `acrossover` 2-band M&E + `agate` (`range=0.0`) + `loudnorm` (`48 kHz`) + `mvedges` auto-crop + WebUI checkbox
