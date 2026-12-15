"""Unit tests for the idempotent torchaudio -> soundfile fallback patch."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from cine_pipeline import cli
from cine_pipeline.api.app import create_app
from cine_pipeline.config import AppSettings
from cine_pipeline.providers import F5TTSRussianProvider, patch_torchaudio_soundfile_fallback
from cine_pipeline.schemas import ProviderMode, StageProviderConfig


class _FakeTensor:
    """Minimal tensor stub supporting `.detach().cpu().numpy()`."""

    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._array


def _make_fake_torchaudio(
    load_fn: Any,
    save_fn: Any,
) -> types.ModuleType:
    mod = types.ModuleType("torchaudio")
    mod.load = load_fn  # type: ignore[attr-defined]
    mod.save = save_fn  # type: ignore[attr-defined]
    return mod


def test_patch_is_idempotent_and_handles_missing_torchaudio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def orig_load(*_args: Any, **_kwargs: Any) -> tuple[Any, int]:
        raise RuntimeError("Could not load libtorchcodec")

    def orig_save(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("Could not load libtorchcodec")

    fake_ta = _make_fake_torchaudio(orig_load, orig_save)
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)

    assert patch_torchaudio_soundfile_fallback() is True
    wrapped_load = fake_ta.load
    wrapped_save = fake_ta.save
    assert wrapped_load is not orig_load
    assert wrapped_save is not orig_save

    assert patch_torchaudio_soundfile_fallback() is True
    assert fake_ta.load is wrapped_load
    assert fake_ta.save is wrapped_save

    real_import_module = importlib.import_module

    def missing_ta(name: str, package: str | None = None) -> Any:
        if name == "torchaudio":
            raise ImportError("no torchaudio")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", missing_ta)
    assert patch_torchaudio_soundfile_fallback() is False


def test_torchaudio_load_fallback_mono_stereo_and_slicing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    orig_calls: list[str] = []

    def failing_load(uri: Any, *_args: Any, **_kwargs: Any) -> tuple[Any, int]:
        orig_calls.append(str(uri))
        raise RuntimeError("Could not load libtorchcodec")

    fake_ta = _make_fake_torchaudio(failing_load, lambda *_a, **_kw: None)
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)

    mono_data = np.arange(10, dtype=np.float32).reshape(10, 1) / 10.0
    stereo_ch0 = np.arange(10, dtype=np.float32) / 10.0
    stereo_ch1 = (np.arange(10, dtype=np.float32) + 100.0) / 10.0
    stereo_data = np.stack([stereo_ch0, stereo_ch1], axis=1)

    datasets: dict[str, tuple[np.ndarray, int]] = {
        str(tmp_path / "mono.wav"): (mono_data, 16000),
        str(tmp_path / "stereo.wav"): (stereo_data, 44100),
    }

    sf_calls: list[tuple[str, dict[str, Any]]] = []
    fake_sf = types.ModuleType("soundfile")

    def fake_read(target: str, **kwargs: Any) -> tuple[np.ndarray, int]:
        sf_calls.append((target, kwargs))
        arr, sr = datasets[target]
        start = int(kwargs.get("start", 0))
        frames = int(kwargs.get("frames", -1))
        sliced = arr[start:] if frames == -1 else arr[start : start + frames]
        return (sliced, sr)

    fake_sf.read = fake_read  # type: ignore[attr-defined]
    fake_torch = types.ModuleType("torch")
    fake_torch.from_numpy = lambda arr: arr  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert patch_torchaudio_soundfile_fallback() is True

    # 1. Mono load
    mono_wave, mono_sr = fake_ta.load(tmp_path / "mono.wav")
    assert mono_sr == 16000
    assert mono_wave.shape == (1, 10)
    assert mono_wave.dtype == np.float32
    assert mono_wave.flags["C_CONTIGUOUS"] is True
    assert np.allclose(mono_wave[0], mono_data[:, 0])

    # 2. Stereo load + fast-path skips orig_load after first libtorchcodec error
    stereo_wave, stereo_sr = fake_ta.load(tmp_path / "stereo.wav")
    assert stereo_sr == 44100
    assert stereo_wave.shape == (2, 10)
    assert stereo_wave.flags["C_CONTIGUOUS"] is True
    assert np.allclose(stereo_wave[0], stereo_ch0)
    assert np.allclose(stereo_wave[1], stereo_ch1)
    assert len(orig_calls) == 1

    # 3. frame_offset only
    off_wave, _ = fake_ta.load(tmp_path / "stereo.wav", frame_offset=4)
    assert off_wave.shape == (2, 6)
    assert np.allclose(off_wave[0], stereo_ch0[4:])
    assert np.allclose(off_wave[1], stereo_ch1[4:])

    # 4. num_frames only
    nf_wave, _ = fake_ta.load(tmp_path / "mono.wav", num_frames=5)
    assert nf_wave.shape == (1, 5)
    assert np.allclose(nf_wave[0], mono_data[:5, 0])

    # 5. Combined frame_offset + num_frames (keyword and positional)
    slice_kw, _ = fake_ta.load(tmp_path / "stereo.wav", frame_offset=2, num_frames=3)
    assert slice_kw.shape == (2, 3)
    assert np.allclose(slice_kw[0], stereo_ch0[2:5])
    assert np.allclose(slice_kw[1], stereo_ch1[2:5])

    slice_pos, _ = fake_ta.load(tmp_path / "stereo.wav", 3, 4)
    assert slice_pos.shape == (2, 4)
    assert np.allclose(slice_pos[0], stereo_ch0[3:7])

    # 6. num_frames=0 returns empty time axis
    empty_wave, _ = fake_ta.load(tmp_path / "stereo.wav", num_frames=0)
    assert empty_wave.shape == (2, 0)

    # 7. channels_first=False returns (time, channels)
    cf_false, _ = fake_ta.load(tmp_path / "stereo.wav", channels_first=False)
    assert cf_false.shape == (10, 2)
    assert np.allclose(cf_false[:, 1], stereo_ch1)

    # 8. Invalid frame_offset / num_frames
    with pytest.raises(ValueError, match="frame_offset"):
        fake_ta.load(tmp_path / "mono.wav", frame_offset=-1)
    with pytest.raises(ValueError, match="num_frames"):
        fake_ta.load(tmp_path / "mono.wav", num_frames=-2)


def test_torchaudio_load_passthrough_when_native_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    expected = (np.ones((1, 4), dtype=np.float32), 22050)
    sf_called: list[bool] = []

    def ok_load(_uri: Any, *_args: Any, **_kwargs: Any) -> tuple[Any, int]:
        return expected

    fake_ta = _make_fake_torchaudio(ok_load, lambda *_a, **_kw: None)
    fake_sf = types.ModuleType("soundfile")
    fake_sf.read = lambda *_a, **_kw: sf_called.append(True)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)

    assert patch_torchaudio_soundfile_fallback() is True
    out = fake_ta.load(tmp_path / "ok.wav")
    assert out is expected
    assert sf_called == []


def test_torchaudio_save_fallback_mono_stereo_and_channels_first(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    orig_calls: list[str] = []

    def failing_save(uri: Any, *_args: Any, **_kwargs: Any) -> None:
        orig_calls.append(str(uri))
        raise RuntimeError("Could not load libtorchcodec")

    fake_ta = _make_fake_torchaudio(lambda *_a, **_kw: (None, 16000), failing_save)
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)

    written: list[tuple[str, np.ndarray, int, dict[str, Any]]] = []
    fake_sf = types.ModuleType("soundfile")

    def fake_write(target: str, data: np.ndarray, sr: int, **kwargs: Any) -> None:
        written.append((target, data.copy(), sr, kwargs))

    fake_sf.write = fake_write  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)

    assert patch_torchaudio_soundfile_fallback() is True

    # 1. Mono (1, N) tensor -> (N, 1)
    mono_tensor = _FakeTensor(np.linspace(-0.5, 0.5, 8, dtype=np.float32).reshape(1, 8))
    mono_out = tmp_path / "mono_out.wav"
    fake_ta.save(mono_out, mono_tensor, 24000)
    assert written[0][0] == str(mono_out)
    assert written[0][1].shape == (8, 1)
    assert written[0][2] == 24000

    # 2. Stereo (2, N) tensor -> (N, 2) and fast-path skips orig_save
    ch0 = np.arange(6, dtype=np.float32) * 0.1
    ch1 = np.arange(6, dtype=np.float32) * -0.1
    stereo_tensor = _FakeTensor(np.stack([ch0, ch1], axis=0))
    stereo_out = tmp_path / "stereo_out.wav"
    fake_ta.save(stereo_out, stereo_tensor, 48000)
    assert written[1][1].shape == (6, 2)
    assert np.allclose(written[1][1][:, 0], ch0)
    assert np.allclose(written[1][1][:, 1], ch1)
    assert written[1][2] == 48000
    assert len(orig_calls) == 1

    # 3. channels_first=False keeps (N, 2) without transposing
    cf_false_tensor = _FakeTensor(np.zeros((6, 2), dtype=np.float32))
    fake_ta.save(tmp_path / "cf_false.wav", cf_false_tensor, 16000, channels_first=False)
    assert written[2][1].shape == (6, 2)

    # 4. 1D (N,) tensor saves cleanly
    one_d = _FakeTensor(np.zeros(5, dtype=np.float32))
    fake_ta.save(tmp_path / "oned.wav", one_d, 16000)
    assert written[3][1].shape == (5,)


def test_torchaudio_save_passthrough_when_native_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    native_calls: list[str] = []
    sf_calls: list[str] = []

    def ok_save(uri: Any, *_args: Any, **_kwargs: Any) -> None:
        native_calls.append(str(uri))

    fake_ta = _make_fake_torchaudio(lambda *_a, **_kw: (None, 16000), ok_save)
    fake_sf = types.ModuleType("soundfile")
    fake_sf.write = lambda target, *_a, **_kw: sf_calls.append(str(target))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)

    assert patch_torchaudio_soundfile_fallback() is True
    out = tmp_path / "ok.wav"
    fake_ta.save(out, _FakeTensor(np.zeros((1, 4), dtype=np.float32)), 16000)
    assert native_calls == [str(out)]
    assert sf_calls == []


def test_patch_wired_into_f5tts_webui_and_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. F5TTSRussianProvider.__init__ and synthesize()
    tts_patch_calls: list[bool] = []
    monkeypatch.setattr(
        "cine_pipeline.providers.tts.patch_torchaudio_soundfile_fallback",
        lambda: tts_patch_calls.append(True) or True,
    )

    class FakeF5:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def infer(self, **_kwargs: Any) -> tuple[np.ndarray, int, None]:
            return (np.zeros(1600, dtype=np.float32), 24000, None)

    fake_api = types.ModuleType("f5_tts.api")
    fake_api.F5TTS = FakeF5  # type: ignore[attr-defined]
    fake_root = types.ModuleType("f5_tts")
    fake_root.api = fake_api  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "f5_tts", fake_root)
    monkeypatch.setitem(sys.modules, "f5_tts.api", fake_api)

    ckpt = tmp_path / "f5.safetensors"
    vocab = tmp_path / "vocab.txt"
    ref_wav = tmp_path / "ref.wav"
    ckpt.write_bytes(b"ckpt")
    vocab.write_text("a\n", encoding="utf-8")
    ref_wav.write_bytes(b"RIFF")

    provider = F5TTSRussianProvider(
        StageProviderConfig(
            mode=ProviderMode.LOCAL_CUSTOM,
            provider_id="f5_tts",
            model_name="F5TTS_v1_Base",
            local_weights_path="f5.safetensors",
            local_vocab_path="vocab.txt",
            device="cpu",
        ),
        models_dir=tmp_path,
    )
    assert len(tts_patch_calls) == 1
    provider.synthesize("Тест", ref_wav, "Реф", tmp_path / "out.wav")
    assert len(tts_patch_calls) >= 2

    # 2. WebUI create_app()
    app_patch_calls: list[bool] = []
    monkeypatch.setattr(
        "cine_pipeline.api.app.patch_torchaudio_soundfile_fallback",
        lambda: app_patch_calls.append(True) or True,
    )
    settings = AppSettings(
        work_dir=tmp_path / "work",
        models_dir=tmp_path / "models",
        voice_bank_dir=tmp_path / "vb",
    )
    create_app(settings=settings)
    assert app_patch_calls == [True]

    # 3. CLI startup callback
    cli_patch_calls: list[bool] = []
    monkeypatch.setattr(
        "cine_pipeline.cli.patch_torchaudio_soundfile_fallback",
        lambda: cli_patch_calls.append(True) or True,
    )
    monkeypatch.setattr(cli, "check_ffmpeg", lambda: ("OK", "ffmpeg"))
    monkeypatch.setattr(cli, "check_cuda", lambda: ("OK", "cuda"))
    monkeypatch.setattr(cli, "check_ollama", lambda *_a: ("OK", "ollama"))
    monkeypatch.setattr(cli, "check_hf_token", lambda *_a: ("OK", "hf"))

    result = CliRunner().invoke(cli.app, ["doctor"])
    assert result.exit_code == 0
    assert cli_patch_calls == [True]


def test_torchaudio_fallback_handles_libnvrtc_oserror_and_f5_direct_soundfile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import wave

    def failing_nvrtc(uri: Any, *_args: Any, **_kwargs: Any) -> tuple[Any, int]:
        raise OSError(f"libnvrtc.so.13: cannot open shared object file for {uri}")

    fake_ta = _make_fake_torchaudio(failing_nvrtc, lambda *_a, **_kw: None)
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)
    fake_torch = types.ModuleType("torch")
    fake_torch.from_numpy = lambda arr: arr  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert patch_torchaudio_soundfile_fallback() is True

    wav_path = tmp_path / "ref.wav"
    pcm = (np.ones(2400, dtype=np.float32) * 0.25 * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm.tobytes())

    loaded_wave, loaded_sr = fake_ta.load(wav_path)
    assert loaded_sr == 24000
    assert loaded_wave.shape == (1, 2400)

    # Verify F5TTSRussianProvider.synthesize bypasses torchaudio.load via soundfile
    class DirectCheckF5TTS:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def infer(self, **kwargs: Any) -> tuple[np.ndarray, int, None]:
            w, s = fake_ta.load(kwargs["ref_file"])
            assert s == 24000
            assert w.shape[0] == 1
            return (np.zeros(2400, dtype=np.float32), 24000, None)

    fake_api = types.ModuleType("f5_tts.api")
    fake_api.F5TTS = DirectCheckF5TTS  # type: ignore[attr-defined]
    fake_root = types.ModuleType("f5_tts")
    fake_root.api = fake_api  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "f5_tts", fake_root)
    monkeypatch.setitem(sys.modules, "f5_tts.api", fake_api)
    monkeypatch.setattr("cine_pipeline.providers.tts._is_cuda_available", lambda: False)

    ckpt = tmp_path / "f5.safetensors"
    vocab = tmp_path / "vocab.txt"
    ckpt.write_bytes(b"ckpt")
    vocab.write_text("a\n", encoding="utf-8")

    provider = F5TTSRussianProvider(
        StageProviderConfig(
            mode=ProviderMode.LOCAL_CUSTOM,
            provider_id="f5_tts",
            model_name="F5TTS_v1_Base",
            local_weights_path="f5.safetensors",
            local_vocab_path="vocab.txt",
            device="cpu",
        ),
        models_dir=tmp_path,
    )
    out_wav = tmp_path / "out_nvrtc.wav"
    provider.synthesize("Тест", wav_path, "Реф.", out_wav)
    assert out_wav.exists()

