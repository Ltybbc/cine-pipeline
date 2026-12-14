"""Unit tests for VoiceBank extractor and `voice-bank` CLI subcommands."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from typer.testing import CliRunner

from cine_pipeline.cli import app
from cine_pipeline.providers import BaseFaceProvider, BaseVoiceprintProvider
from cine_pipeline.schemas import StageProviderConfig, VoiceEntryType
from cine_pipeline.voice_bank import (
    VoiceBankStore,
    enrich_voice_bank_entry,
    extract_voice_bank_entry,
    find_cleanest_speech_window,
)


class DummyVP(BaseVoiceprintProvider):
    def healthcheck(self) -> tuple[bool, str]:
        return (True, "ok")

    def extract_voiceprint(self, _audio_path: Path) -> npt.NDArray[np.float32]:
        return np.array([3.0, 4.0, 0.0], dtype=np.float32)


class DummyFace(BaseFaceProvider):
    def __init__(self, config: StageProviderConfig, mapping: dict[str, list[list[float]]]) -> None:
        super().__init__(config)
        self.mapping = mapping

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "ok")

    def extract_face_embeddings(self, image_path: Path) -> list[npt.NDArray[np.float32]]:
        vecs = self.mapping.get(image_path.name, [])
        return [np.array(v, dtype=np.float32) for v in vecs]


def _make_speech_test_wav(path: Path, sample_rate: int = 16000) -> None:
    """Create 18s WAV where [8s..16s] is clean steady tone and [0s..8s] is near-silence."""
    t_silent = np.zeros(int(8.0 * sample_rate), dtype=np.float32)
    t_axis = np.arange(int(8.0 * sample_rate), dtype=np.float32) / sample_rate
    t_clean = 0.4 * np.sin(2.0 * np.pi * 220.0 * t_axis)
    t_tail = np.zeros(int(2.0 * sample_rate), dtype=np.float32)
    pcm = (np.concatenate([t_silent, t_clean, t_tail]) * 32767.0).astype(np.int16)

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def test_find_cleanest_speech_window_selects_active_speech(tmp_path: Path) -> None:
    wav_path = tmp_path / "dialog.wav"
    _make_speech_test_wav(wav_path)
    start_sec, end_sec = find_cleanest_speech_window(
        wav_path,
        min_duration_sec=6.0,
        max_duration_sec=12.0,
        target_duration_sec=8.0,
    )
    assert 7.5 <= start_sec <= 8.5
    assert pytest.approx(end_sec - start_sec, abs=1e-3) == 8.0


def test_extract_voice_bank_entry_with_embeddings_and_posix_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = VoiceBankStore(tmp_path / "voice_bank")
    ru_wav = tmp_path / "ru_source.wav"
    _make_speech_test_wav(ru_wav)
    en_wav = tmp_path / "en_source.wav"
    _make_speech_test_wav(en_wav)

    img_no_face = tmp_path / "blank.jpg"
    img_multi_face = tmp_path / "crowd.jpg"
    img_no_face.write_bytes(b"blank")
    img_multi_face.write_bytes(b"crowd")

    monkeypatch.setattr(
        "cine_pipeline.voice_bank.extractor.shutil.which",
        lambda name: "ffmpeg" if name == "ffmpeg" else None,
    )

    def fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"RIFF_MOCK_WAV")
        return None

    monkeypatch.setattr("cine_pipeline.voice_bank.extractor.subprocess.run", fake_run)

    vp_provider = DummyVP(StageProviderConfig(provider_id="pyannote", model_name="wespeaker"))
    face_provider = DummyFace(
        StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
        mapping={
            "ref_00.jpg": [],  # no face -> skipped
            "ref_01.jpg": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],  # picks index 0 (largest face)
        },
    )

    entry = extract_voice_bank_entry(
        store=store,
        entry_id="hero_1",
        display_name="Hero Name",
        ru_source_path=ru_wav,
        ru_ref_text="Чистая русская реплика.",
        entry_type=VoiceEntryType.CAST,
        gender="male",
        en_source_path=en_wav,
        voiceprint_provider=vp_provider,
        face_images=[img_no_face, img_multi_face],
        face_provider=face_provider,
    )

    assert entry.ru_ref_wav == "cast/hero_1/ru_ref.wav"
    assert entry.en_voiceprint_npy == "cast/hero_1/en_voiceprint.npy"
    assert entry.face_embedding_npy == "cast/hero_1/face_embedding.npy"
    assert entry.face_ref_images == ["cast/hero_1/faces/ref_01.jpg"]

    vp_arr = np.load(store.resolve_asset_path(entry.en_voiceprint_npy), allow_pickle=False)
    assert np.allclose(vp_arr, np.array([0.6, 0.8, 0.0], dtype=np.float32), atol=1e-5)

    face_arr = np.load(store.resolve_asset_path(entry.face_embedding_npy), allow_pickle=False)
    assert np.allclose(face_arr, np.array([1.0, 0.0, 0.0], dtype=np.float32), atol=1e-5)


def test_extract_voice_bank_entry_raises_when_zero_faces_detected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = VoiceBankStore(tmp_path / "voice_bank")
    ru_wav = tmp_path / "ru_source.wav"
    _make_speech_test_wav(ru_wav)
    img_no_face = tmp_path / "blank.jpg"
    img_no_face.write_bytes(b"blank")

    monkeypatch.setattr(
        "cine_pipeline.voice_bank.extractor.shutil.which",
        lambda name: "ffmpeg" if name == "ffmpeg" else None,
    )
    monkeypatch.setattr(
        "cine_pipeline.voice_bank.extractor.subprocess.run",
        lambda cmd, **_kwargs: Path(cmd[-1]).write_bytes(b"WAV"),
    )

    face_provider = DummyFace(
        StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
        mapping={"ref_00.jpg": []},
    )
    with pytest.raises(ValueError, match="No faces detected"):
        extract_voice_bank_entry(
            store=store,
            entry_id="hero_no_face",
            display_name="No Face",
            ru_source_path=ru_wav,
            ru_ref_text="Тест",
            start_sec=1.0,
            end_sec=8.0,
            face_images=[img_no_face],
            face_provider=face_provider,
        )


def test_cli_voice_bank_extract_list_export_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    bank_dir = tmp_path / "bank"
    ru_wav = tmp_path / "ru_src.wav"
    _make_speech_test_wav(ru_wav)

    monkeypatch.setattr(
        "cine_pipeline.voice_bank.extractor.shutil.which",
        lambda name: "ffmpeg" if name == "ffmpeg" else None,
    )

    def fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"WAV_BYTES")
        return None

    monkeypatch.setattr("cine_pipeline.voice_bank.extractor.subprocess.run", fake_run)

    res_extract = runner.invoke(
        app,
        [
            "voice-bank",
            "extract",
            "--id",
            "actor_cli",
            "--name",
            "SECRET_CLI_NAME",
            "--ru-source",
            str(ru_wav),
            "--ru-text",
            "SECRET_CLI_REF",
            "--start",
            "8.0",
            "--end",
            "15.0",
            "--bank-dir",
            str(bank_dir),
        ],
    )
    assert res_extract.exit_code == 0, res_extract.output

    # Blind list MUST hide display_name and ref text!
    res_list_blind = runner.invoke(
        app,
        ["voice-bank", "list", "--bank-dir", str(bank_dir), "--blind"],
    )
    assert res_list_blind.exit_code == 0
    assert "actor_cli" in res_list_blind.output
    assert "SECRET_CLI_NAME" not in res_list_blind.output
    assert "SECRET_CLI_REF" not in res_list_blind.output

    zip_path = tmp_path / "cli_pack.zip"
    res_export = runner.invoke(
        app,
        ["voice-bank", "export", str(zip_path), "--bank-dir", str(bank_dir)],
    )
    assert res_export.exit_code == 0
    assert zip_path.exists()

    bank_dir_2 = tmp_path / "bank2"
    res_import = runner.invoke(
        app,
        ["voice-bank", "import", str(zip_path), "--bank-dir", str(bank_dir_2)],
    )
    assert res_import.exit_code == 0
    assert (bank_dir_2 / "cast" / "actor_cli" / "ru_ref.wav").exists()


def test_enrich_voice_bank_entry_adds_averaged_faces_and_trimmed_en_voiceprint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = VoiceBankStore(tmp_path / "voice_bank")
    ru_wav = tmp_path / "ru_source.wav"
    _make_speech_test_wav(ru_wav)
    en_wav = tmp_path / "en_source.wav"
    _make_speech_test_wav(en_wav)

    ffmpeg_cmds: list[list[str]] = []
    monkeypatch.setattr(
        "cine_pipeline.voice_bank.extractor.shutil.which",
        lambda name: "ffmpeg" if name == "ffmpeg" else None,
    )

    def fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        ffmpeg_cmds.append(cmd)
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"RIFF_MOCK_WAV")
        return None

    monkeypatch.setattr("cine_pipeline.voice_bank.extractor.subprocess.run", fake_run)

    # 1. Start with RU-only cast entry
    base_entry = extract_voice_bank_entry(
        store=store,
        entry_id="tony_stark",
        display_name="Tony Stark",
        ru_source_path=ru_wav,
        ru_ref_text="Я есть Железный человек.",
        entry_type=VoiceEntryType.CAST,
        gender="male",
    )
    assert base_entry.face_embedding_npy is None
    assert base_entry.en_voiceprint_npy is None

    # 2. Enrich with 2 face photos -> averaged ArcFace embedding, RU wav preserved
    img1 = tmp_path / "face1.jpg"
    img2 = tmp_path / "face2.png"
    img1.write_bytes(b"img1")
    img2.write_bytes(b"img2")
    face_provider = DummyFace(
        StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
        mapping={
            "ref_00.jpg": [[1.0, 0.0, 0.0]],
            "ref_01.png": [[0.0, 1.0, 0.0]],
        },
    )
    after_faces = enrich_voice_bank_entry(
        store=store,
        entry_id="tony_stark",
        face_images=[img1, img2],
        face_provider=face_provider,
    )
    assert after_faces.ru_ref_wav == "cast/tony_stark/ru_ref.wav"
    assert after_faces.face_ref_images == [
        "cast/tony_stark/faces/ref_00.jpg",
        "cast/tony_stark/faces/ref_01.png",
    ]
    assert after_faces.face_embedding_npy == "cast/tony_stark/face_embedding.npy"
    assert after_faces.en_voiceprint_npy is None
    face_vec = np.load(store.resolve_asset_path(after_faces.face_embedding_npy), allow_pickle=False)
    expected_mean = np.array([1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0], dtype=np.float32)
    assert np.allclose(face_vec, expected_mean, atol=1e-5)

    # 3. Enrich with trimmed EN audio [1.5..6.5s] -> face embedding preserved, EN voiceprint added
    vp_provider = DummyVP(StageProviderConfig(provider_id="pyannote", model_name="wespeaker"))
    after_en = enrich_voice_bank_entry(
        store=store,
        entry_id="tony_stark",
        en_source_path=en_wav,
        en_start_sec=1.5,
        en_end_sec=6.5,
        voiceprint_provider=vp_provider,
    )
    assert after_en.en_voiceprint_npy == "cast/tony_stark/en_voiceprint.npy"
    assert after_en.face_embedding_npy == "cast/tony_stark/face_embedding.npy"
    assert any("-ss" in c and "1.500" in c and "-to" in c and "6.500" in c for c in ffmpeg_cmds)

    # 4. Replace face photos with 1 photo -> stale ref_01.png removed from disk
    stale_img = store.resolve_asset_path("cast/tony_stark/faces/ref_01.png")
    assert stale_img.is_file()
    face_provider_single = DummyFace(
        StageProviderConfig(provider_id="insightface", model_name="buffalo_l"),
        mapping={"ref_00.jpg": [[0.0, 0.0, 1.0]]},
    )
    after_replace = enrich_voice_bank_entry(
        store=store,
        entry_id="tony_stark",
        face_images=[img1],
        face_provider=face_provider_single,
    )
    assert after_replace.face_ref_images == ["cast/tony_stark/faces/ref_00.jpg"]
    assert not stale_img.exists()
