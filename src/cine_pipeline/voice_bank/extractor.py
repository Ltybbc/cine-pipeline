"""Voice bank entry extractor: clean `ru_ref.wav` + `.npy` voiceprint & face embeddings."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from cine_pipeline.providers.embeddings import (
    BaseFaceProvider,
    BaseVoiceprintProvider,
    l2_normalize,
)
from cine_pipeline.providers.tts import MAX_F5_REF_DURATION_SEC, prepare_f5_reference_wav
from cine_pipeline.schemas import VoiceBankEntry, VoiceEntryType
from cine_pipeline.voice_bank.store import VoiceBankStore

DEFAULT_MIN_CLIP_SEC = 6.0
DEFAULT_MAX_CLIP_SEC = 12.0
DEFAULT_TARGET_CLIP_SEC = 8.0
DEFAULT_RU_REF_SAMPLE_RATE = 24000
ALLOWED_FACE_IMAGE_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})


def _read_pcm16_mono(wav_path: Path) -> tuple[npt.NDArray[np.float32], int]:
    with wave.open(str(wav_path), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sampwidth}")
        if framerate <= 0 or nframes <= 0:
            raise ValueError("WAV file contains no audio frames")
        raw = wf.readframes(nframes)

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nchannels > 1:
        samples = samples.reshape(-1, nchannels).mean(axis=1)
    return samples, framerate


def find_cleanest_speech_window(
    wav_path: Path,
    *,
    min_duration_sec: float = DEFAULT_MIN_CLIP_SEC,
    max_duration_sec: float = DEFAULT_MAX_CLIP_SEC,
    target_duration_sec: float = DEFAULT_TARGET_CLIP_SEC,
    step_sec: float = 0.5,
) -> tuple[float, float]:
    """Find the cleanest speech window `[start_sec, end_sec]` (6-12s) by RMS energy & stability."""
    if min_duration_sec <= 0.0 or max_duration_sec < min_duration_sec:
        raise ValueError("Invalid clip duration bounds")

    samples, framerate = _read_pcm16_mono(wav_path)
    total_dur = len(samples) / float(framerate)
    if total_dur < min_duration_sec:
        raise ValueError(
            f"Audio duration ({total_dur:.2f}s) is shorter than minimum {min_duration_sec:.2f}s"
        )

    win_dur = min(max(target_duration_sec, min_duration_sec), max_duration_sec, total_dur)
    if total_dur - win_dur <= 1e-3:
        return (0.0, round(total_dur, 3))

    sub_len = max(1, int(round(0.25 * framerate)))
    win_samples = int(round(win_dur * framerate))
    step_samples = max(1, int(round(step_sec * framerate)))

    best_score = -1.0
    best_start_idx = 0

    for start_idx in range(0, len(samples) - win_samples + 1, step_samples):
        chunk = samples[start_idx : start_idx + win_samples]
        n_sub = max(1, len(chunk) // sub_len)
        trimmed = chunk[: n_sub * sub_len].reshape(n_sub, sub_len)
        sub_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))

        mean_rms = float(np.mean(sub_rms))
        if mean_rms <= 1e-4:
            continue
        std_rms = float(np.std(sub_rms))
        silence_frac = float(np.mean(sub_rms < 0.015))
        clip_frac = float(np.mean(np.abs(chunk) >= 0.99))

        score = (
            mean_rms
            * (1.0 - 0.7 * silence_frac)
            * (1.0 - 0.8 * clip_frac)
            / (1.0 + 2.0 * std_rms)
        )
        if score > best_score:
            best_score = score
            best_start_idx = start_idx

    start_sec = round(best_start_idx / float(framerate), 3)
    end_sec = round(min(total_dur, start_sec + win_dur), 3)
    return (start_sec, end_sec)


def _auto_select_window_from_media(
    source_path: Path,
    *,
    ffmpeg_bin: str,
    min_duration_sec: float,
    max_duration_sec: float,
    target_duration_sec: float,
) -> tuple[float, float]:
    if source_path.suffix.lower() == ".wav":
        try:
            return find_cleanest_speech_window(
                source_path,
                min_duration_sec=min_duration_sec,
                max_duration_sec=max_duration_sec,
                target_duration_sec=target_duration_sec,
            )
        except (wave.Error, ValueError):
            pass

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_wav = Path(tmp_dir_str) / "probe_16k.wav"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(source_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(tmp_wav),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        return find_cleanest_speech_window(
            tmp_wav,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            target_duration_sec=target_duration_sec,
        )


def _to_relative_posix(path: Path, root_dir: Path) -> str:
    return path.resolve().relative_to(root_dir.resolve()).as_posix()


def _extract_en_voiceprint_asset(
    *,
    store: VoiceBankStore,
    bucket: str,
    entry_id: str,
    en_source_path: Path,
    en_start_sec: float | None,
    en_end_sec: float | None,
    voiceprint_provider: BaseVoiceprintProvider | None,
    ffmpeg_bin: str,
) -> str:
    if not en_source_path.exists():
        raise FileNotFoundError(f"EN audio source not found: {en_source_path.as_posix()}")
    if voiceprint_provider is None:
        raise ValueError("voiceprint_provider is required when en_source_path is provided")
    if en_start_sec is not None and en_start_sec < 0.0:
        raise ValueError("Invalid [en_start_sec, en_end_sec] interval")
    if en_end_sec is not None and en_end_sec <= 0.0:
        raise ValueError("Invalid [en_start_sec, en_end_sec] interval")
    if en_start_sec is not None and en_end_sec is not None and en_end_sec <= en_start_sec:
        raise ValueError("Invalid [en_start_sec, en_end_sec] interval")

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_en_wav = Path(tmp_dir_str) / "en_clip.wav"
        cmd = [ffmpeg_bin, "-y"]
        if en_start_sec is not None:
            cmd.extend(["-ss", f"{max(0.0, en_start_sec):.3f}"])
        if en_end_sec is not None:
            cmd.extend(["-to", f"{max(0.0, en_end_sec):.3f}"])
        cmd.extend(
            [
                "-i",
                str(en_source_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(tmp_en_wav),
            ]
        )
        subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        vp = l2_normalize(voiceprint_provider.extract_voiceprint(tmp_en_wav))

    vp_path = store.resolve_asset_path(f"{bucket}/{entry_id}/en_voiceprint.npy")
    vp_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(vp_path, vp)
    return _to_relative_posix(vp_path, store.root_dir)


def _extract_face_embedding_assets(
    *,
    store: VoiceBankStore,
    bucket: str,
    entry_id: str,
    face_images: Sequence[Path] | None,
    face_video: Path | None,
    face_timestamps_sec: Sequence[float] | None,
    face_provider: BaseFaceProvider | None,
    ffmpeg_bin: str | None,
) -> tuple[list[str], str]:
    if face_provider is None:
        raise ValueError("face_provider is required when face_images or face_video is provided")

    faces_dir = store.resolve_asset_path(f"{bucket}/{entry_id}/faces")
    faces_dir.mkdir(parents=True, exist_ok=True)
    candidate_images: list[Path] = []

    if face_images:
        for idx, src_img in enumerate(face_images):
            if not src_img.exists():
                raise FileNotFoundError(f"Face image not found: {src_img.as_posix()}")
            suffix = (src_img.suffix or ".jpg").lower()
            if suffix not in ALLOWED_FACE_IMAGE_SUFFIXES:
                raise ValueError(f"Unsupported face image format: '{suffix}'")
            dest_img = store.resolve_asset_path(
                f"{bucket}/{entry_id}/faces/ref_{idx:02d}{suffix}"
            )
            if src_img.resolve() != dest_img.resolve():
                shutil.copy2(src_img, dest_img)
            candidate_images.append(dest_img)

    if face_video is not None:
        if not face_video.exists():
            raise FileNotFoundError(f"Face video not found: {face_video.as_posix()}")
        if ffmpeg_bin is None:
            raise RuntimeError("ffmpeg not found in PATH")
        ts_list = list(face_timestamps_sec) if face_timestamps_sec else [1.0]
        for idx, ts in enumerate(ts_list):
            frame_dest = store.resolve_asset_path(
                f"{bucket}/{entry_id}/faces/frame_{idx:02d}.jpg"
            )
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-ss",
                    f"{max(0.0, ts):.3f}",
                    "-i",
                    str(face_video),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    str(frame_dest),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
            if frame_dest.exists():
                candidate_images.append(frame_dest)

    face_ref_rels: list[str] = []
    selected_embs: list[npt.NDArray[np.float32]] = []
    for img_path in candidate_images:
        embs = face_provider.extract_face_embeddings(img_path)
        if not embs:
            continue
        # Index 0 is the largest/highest-confidence face returned by BaseFaceProvider.
        selected_embs.append(l2_normalize(embs[0]))
        face_ref_rels.append(_to_relative_posix(img_path, store.root_dir))

    if not selected_embs:
        raise ValueError("No faces detected in any provided reference images or video frames")

    mean_face = l2_normalize(np.mean(np.stack(selected_embs, axis=0), axis=0))
    face_emb_path = store.resolve_asset_path(f"{bucket}/{entry_id}/face_embedding.npy")
    np.save(face_emb_path, mean_face)
    return (face_ref_rels, _to_relative_posix(face_emb_path, store.root_dir))


def extract_voice_bank_entry(
    *,
    store: VoiceBankStore,
    entry_id: str,
    display_name: str,
    ru_source_path: Path,
    ru_ref_text: str,
    entry_type: VoiceEntryType = VoiceEntryType.CAST,
    gender: str = "unknown",
    age_group: str = "adult",
    is_rumor: bool = False,
    aliases: Sequence[str] = (),
    tags: Sequence[str] = (),
    start_sec: float | None = None,
    end_sec: float | None = None,
    min_duration_sec: float = DEFAULT_MIN_CLIP_SEC,
    max_duration_sec: float = DEFAULT_MAX_CLIP_SEC,
    target_duration_sec: float = DEFAULT_TARGET_CLIP_SEC,
    sample_rate: int = DEFAULT_RU_REF_SAMPLE_RATE,
    en_source_path: Path | None = None,
    en_start_sec: float | None = None,
    en_end_sec: float | None = None,
    voiceprint_provider: BaseVoiceprintProvider | None = None,
    face_images: Sequence[Path] | None = None,
    face_video: Path | None = None,
    face_timestamps_sec: Sequence[float] | None = None,
    face_provider: BaseFaceProvider | None = None,
) -> VoiceBankEntry:
    """Extract reference audio and optional `.npy` embeddings into `VoiceBankStore`."""
    clean_id = entry_id.strip()
    if not clean_id or "/" in clean_id or "\\" in clean_id or ".." in clean_id:
        raise ValueError(f"Invalid voice bank entry id: '{entry_id}'")
    if not ru_source_path.exists():
        raise FileNotFoundError(f"Reference media not found: {ru_source_path.as_posix()}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg not found in PATH")

    if start_sec is not None and end_sec is not None:
        if start_sec < 0.0 or end_sec <= start_sec:
            raise ValueError("Invalid [start_sec, end_sec] interval")
        dur = end_sec - start_sec
        if dur < min_duration_sec or dur > max_duration_sec:
            raise ValueError(
                f"Clip duration {dur:.2f}s outside "
                f"[{min_duration_sec:.2f}, {max_duration_sec:.2f}]s"
            )
        win_start, win_end = float(start_sec), float(end_sec)
    elif start_sec is None and end_sec is None:
        win_start, win_end = _auto_select_window_from_media(
            ru_source_path,
            ffmpeg_bin=ffmpeg_bin,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            target_duration_sec=target_duration_sec,
        )
    else:
        raise ValueError("Both start_sec and end_sec must be provided together, or both omitted")

    store.ensure_dirs()
    bucket = "archetypes" if entry_type == VoiceEntryType.ARCHETYPE else "cast"
    entry_dir = store.resolve_asset_path(f"{bucket}/{clean_id}")
    entry_dir.mkdir(parents=True, exist_ok=True)

    ru_ref_path = store.resolve_asset_path(f"{bucket}/{clean_id}/ru_ref.wav")
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{win_start:.3f}",
            "-to",
            f"{win_end:.3f}",
            "-i",
            str(ru_source_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(ru_ref_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )

    with tempfile.TemporaryDirectory() as tail_tmp:
        prepped, _ = prepare_f5_reference_wav(
            ru_ref_path,
            Path(tail_tmp) / "ru_ref_clean.wav",
            max_duration_sec=MAX_F5_REF_DURATION_SEC - 0.15,
            silence_tail_sec=0.15,
            fade_out_ms=25.0,
        )
        if prepped != ru_ref_path and prepped.is_file():
            shutil.copy2(prepped, ru_ref_path)

    en_voiceprint_rel: str | None = None
    if en_source_path is not None:
        en_voiceprint_rel = _extract_en_voiceprint_asset(
            store=store,
            bucket=bucket,
            entry_id=clean_id,
            en_source_path=en_source_path,
            en_start_sec=en_start_sec,
            en_end_sec=en_end_sec,
            voiceprint_provider=voiceprint_provider,
            ffmpeg_bin=ffmpeg_bin,
        )

    face_ref_rels: list[str] = []
    face_emb_rel: str | None = None
    if bool(face_images) or (face_video is not None):
        face_ref_rels, face_emb_rel = _extract_face_embedding_assets(
            store=store,
            bucket=bucket,
            entry_id=clean_id,
            face_images=face_images,
            face_video=face_video,
            face_timestamps_sec=face_timestamps_sec,
            face_provider=face_provider,
            ffmpeg_bin=ffmpeg_bin,
        )

    entry = VoiceBankEntry(
        id=clean_id,
        display_name=display_name.strip() or clean_id,
        entry_type=entry_type,
        is_rumor=is_rumor,
        gender=gender.strip() or "unknown",
        age_group=age_group.strip() or "adult",
        aliases=[a.strip() for a in aliases if a.strip()],
        tags=[t.strip() for t in tags if t.strip()],
        ru_ref_wav=_to_relative_posix(ru_ref_path, store.root_dir),
        ru_ref_text=ru_ref_text.strip(),
        en_voiceprint_npy=en_voiceprint_rel,
        face_ref_images=face_ref_rels,
        face_embedding_npy=face_emb_rel,
    )
    return store.upsert_entry(entry)


def enrich_voice_bank_entry(
    *,
    store: VoiceBankStore,
    entry_id: str,
    en_source_path: Path | None = None,
    en_start_sec: float | None = None,
    en_end_sec: float | None = None,
    voiceprint_provider: BaseVoiceprintProvider | None = None,
    face_images: Sequence[Path] | None = None,
    face_video: Path | None = None,
    face_timestamps_sec: Sequence[float] | None = None,
    face_provider: BaseFaceProvider | None = None,
) -> VoiceBankEntry:
    """Add or update EN voiceprint and/or ArcFace face embedding on an existing entry."""
    clean_id = entry_id.strip()
    if not clean_id or "/" in clean_id or "\\" in clean_id or ".." in clean_id:
        raise ValueError(f"Invalid voice bank entry id: '{entry_id}'")

    existing = store.get_entry(clean_id)
    if existing is None:
        raise FileNotFoundError(f"Voice bank entry '{clean_id}' not found")

    has_face_inputs = bool(face_images) or (face_video is not None)
    if en_source_path is None and not has_face_inputs:
        raise ValueError("Provide at least face_images, face_video, or en_source_path")

    ffmpeg_bin: str | None = None
    if en_source_path is not None or face_video is not None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("ffmpeg not found in PATH")

    store.ensure_dirs()
    bucket = "archetypes" if existing.entry_type == VoiceEntryType.ARCHETYPE else "cast"

    new_en_vp = existing.en_voiceprint_npy
    if en_source_path is not None:
        assert ffmpeg_bin is not None
        new_en_vp = _extract_en_voiceprint_asset(
            store=store,
            bucket=bucket,
            entry_id=clean_id,
            en_source_path=en_source_path,
            en_start_sec=en_start_sec,
            en_end_sec=en_end_sec,
            voiceprint_provider=voiceprint_provider,
            ffmpeg_bin=ffmpeg_bin,
        )

    new_face_refs = list(existing.face_ref_images)
    new_face_emb = existing.face_embedding_npy
    if has_face_inputs:
        new_face_refs, new_face_emb = _extract_face_embedding_assets(
            store=store,
            bucket=bucket,
            entry_id=clean_id,
            face_images=face_images,
            face_video=face_video,
            face_timestamps_sec=face_timestamps_sec,
            face_provider=face_provider,
            ffmpeg_bin=ffmpeg_bin,
        )

    updated = existing.model_copy(
        update={
            "en_voiceprint_npy": new_en_vp,
            "face_ref_images": new_face_refs,
            "face_embedding_npy": new_face_emb,
        }
    )
    saved = store.upsert_entry(updated)

    if has_face_inputs:
        kept_set = set(new_face_refs)
        for old_rel in existing.face_ref_images:
            if old_rel not in kept_set:
                old_path = store.resolve_asset_path(old_rel)
                if old_path.is_file():
                    old_path.unlink(missing_ok=True)

    return saved
