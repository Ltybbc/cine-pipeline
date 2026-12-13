---
name: media-pipeline-guards
description: Provides FFmpeg filter graphs, anti-hallucination Whisper thresholds, audio-separator RoFormer model mappings, tunnel rules, and Zero-Spoiler telemetry rules for cine-pipeline. Use when editing files under src/cine_pipeline/stages/ or writing media processing tests. Do not use for general docs or git operations.
---

# Media Pipeline Engineering Guards

## 1. Audio Separator Exact Checkpoints
- Pass 1 (Crowd removal): `mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt`
- Pass 2 (Vocals vs M&E): `model_bs_roformer_ep_317_sdr_12.9755.ckpt`
- Pass 3 (DeReverb): `deverb_bs_roformer_8_384dim_10depth.ckpt`
Always inspect returned filenames to map primary vs inverted stems dynamically.

## 2. Anti-Hallucination Whisper Defaults
Always pass `language="en"`, `vad_filter=True`, `condition_on_previous_text=False`, `word_timestamps=True`, `hallucination_silence_threshold=2.0`.
Flag segment as `SUSPECT` if `compression_ratio > 2.2`, `avg_logprob < -0.75`, `no_speech_prob > 0.55`, chars/sec > 35, or phantom regex matches.

## 3. FFmpeg Safety Rules
- Always invoke FFmpeg via `subprocess.run(..., check=True)` with list arguments (never `shell=True`).
- Use `sidechaincompress=threshold=0.05:ratio=6:attack=20:release=250` for M&E ducking under Russian dialogue.
- Always map explicit streams (`-map 0:v:0 -map 1:a:0 -map 2:a:0 -map 3:s:0`) with language metadata (`rus`, `eng`).

## 4. Tunnel & Provider Rules
- SSE endpoints must set header `X-Accel-Buffering: no` and send `: ping\n\n` every 15s.
- Large uploads (video and model weights) use 16-20 MB chunked endpoints with resumable assembly.
- Every provider implements `healthcheck() -> tuple[bool, str]`.
- Face matching (`insightface`) aggregates 10-15 keyframes per speaker and requires ratio >= 0.40 for face-only match.
