"""Unit tests for RUAccentProvider, F5TTSRussianProvider, and OpenAICompatTTSProvider."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from cine_pipeline.providers import (
    F5TTSRussianProvider,
    OpenAICompatTTSProvider,
    ProviderError,
    ProviderNotAvailableError,
    ProviderRegistry,
    RUAccentProvider,
)
from cine_pipeline.schemas import (
    ModelsProfileConfig,
    ProviderMode,
    StageProviderConfig,
)
from cine_pipeline.secrets_store import SecretsStore


def test_registry_resolves_default_accentizer_and_tts() -> None:
    registry = ProviderRegistry(ModelsProfileConfig())
    accentizer = registry.get_accentizer()
    tts = registry.get_tts()

    assert isinstance(accentizer, RUAccentProvider)
    assert isinstance(tts, F5TTSRussianProvider)
    assert accentizer.config.model_name == "turbo3.1"
    assert tts.config.model_name == "Andreevai/f5-tts-russian-emotional"


def test_registry_openai_compat_tts_mode_validation() -> None:
    profile = ModelsProfileConfig(
        tts=StageProviderConfig(
            mode=ProviderMode.BUILTIN,
            provider_id="openai_compat",
            model_name="tts-1",
            api_base_url="http://127.0.0.1:8000/v1",
        )
    )
    registry = ProviderRegistry(profile)
    with pytest.raises(ProviderError):
        registry.get_tts()

    profile_ok = ModelsProfileConfig(
        tts=StageProviderConfig(
            mode=ProviderMode.LOCAL_CUSTOM,
            provider_id="openai_compat",
            model_name="tts-1",
            api_base_url="http://127.0.0.1:8000/v1",
        )
    )
    assert isinstance(ProviderRegistry(profile_ok).get_tts(), OpenAICompatTTSProvider)


def test_ruaccent_provider_load_workdir_empty_skip_and_unload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights_dir = tmp_path / "ruaccent_models"
    weights_dir.mkdir(parents=True)

    load_calls: list[dict[str, Any]] = []
    process_calls: list[str] = []

    class FakeRUAccent:
        def load(self, **kwargs: Any) -> None:
            load_calls.append(kwargs)

        def process_all(self, text: str) -> str:
            process_calls.append(text)
            return f"+{text}"

    fake_mod = types.ModuleType("ruaccent")
    fake_mod.RUAccent = FakeRUAccent  # type: ignore[attr-defined]
    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ruaccent", fake_mod)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr("cine_pipeline.providers.tts.importlib.util.find_spec", lambda _n: object())
    monkeypatch.setattr("cine_pipeline.providers.tts._is_cuda_available", lambda: False)

    cfg = StageProviderConfig(
        mode=ProviderMode.LOCAL_CUSTOM,
        provider_id="ruaccent",
        model_name="turbo3.1",
        local_weights_path="ruaccent_models",
        device="auto",
    )
    provider = RUAccentProvider(cfg, models_dir=tmp_path)
    ok, detail = provider.healthcheck()
    assert ok is True
    assert "turbo3.1" in detail

    # Empty/whitespace strings must skip without loading the model
    assert provider.accentize("") == ""
    assert provider.accentize("   ") == "   "
    assert load_calls == []

    assert provider.accentize("замок") == "+замок"
    assert len(load_calls) == 1
    assert load_calls[0]["omograph_model_size"] == "turbo3.1"
    assert load_calls[0]["workdir"] == str(weights_dir.resolve())
    assert load_calls[0]["device"] == "CPU"
    assert process_calls == ["замок"]

    provider.unload()
    assert provider._model is None


def test_ruaccent_default_workdir_uses_models_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_calls: list[dict[str, Any]] = []

    class FakeRUAccent:
        def load(self, **kwargs: Any) -> None:
            load_calls.append(kwargs)

        def process_all(self, text: str) -> str:
            return text

    fake_mod = types.ModuleType("ruaccent")
    fake_mod.RUAccent = FakeRUAccent  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ruaccent", fake_mod)
    monkeypatch.setattr("cine_pipeline.providers.tts._is_cuda_available", lambda: False)

    cfg = StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="ruaccent",
        model_name="turbo3.1",
        device="cpu",
    )
    provider = RUAccentProvider(cfg, models_dir=tmp_path)
    assert provider.accentize("тест") == "тест"
    assert load_calls[0]["workdir"] == str((tmp_path / "ruaccent").resolve())
    assert (tmp_path / "ruaccent").is_dir()


def test_f5_tts_provider_weights_vocab_cuda_fallback_and_unload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_file = tmp_path / "f5" / "model.safetensors"
    vocab_file = tmp_path / "f5" / "vocab.txt"
    ckpt_file.parent.mkdir(parents=True)
    ckpt_file.write_bytes(b"ckpt")
    vocab_file.write_text("a\nb\n", encoding="utf-8")

    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"RIFF")

    init_calls: list[dict[str, Any]] = []
    infer_calls: list[dict[str, Any]] = []
    empty_cache_calls: list[bool] = []
    gc_calls: list[bool] = []

    class FakeF5TTS:
        def __init__(self, **kwargs: Any) -> None:
            init_calls.append(kwargs)
            if kwargs.get("device") == "cuda":
                raise RuntimeError("CUDA init failed")

        def infer(self, **kwargs: Any) -> tuple[np.ndarray, int, None]:
            infer_calls.append(kwargs)
            # Return waveform without writing file_wave to test fallback WAV writer
            return (np.zeros(2400, dtype=np.float32), 24000, None)

    fake_api_mod = types.ModuleType("f5_tts.api")
    fake_api_mod.F5TTS = FakeF5TTS  # type: ignore[attr-defined]
    fake_root_mod = types.ModuleType("f5_tts")
    fake_root_mod.api = fake_api_mod  # type: ignore[attr-defined]

    fake_torch = types.ModuleType("torch")
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: empty_cache_calls.append(True),
    )
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "f5_tts", fake_root_mod)
    monkeypatch.setitem(sys.modules, "f5_tts.api", fake_api_mod)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr("cine_pipeline.providers.tts.importlib.util.find_spec", lambda _n: object())
    monkeypatch.setattr("cine_pipeline.providers.tts._is_cuda_available", lambda: True)
    monkeypatch.setattr(
        "cine_pipeline.providers.asr.gc.collect",
        lambda: gc_calls.append(True) or 0,
    )

    cfg = StageProviderConfig(
        mode=ProviderMode.LOCAL_CUSTOM,
        provider_id="f5_tts",
        model_name="Misha24-10/F5-TTS_RUSSIAN",
        local_weights_path="f5/model.safetensors",
        local_vocab_path="f5/vocab.txt",
        device="auto",
    )
    provider = F5TTSRussianProvider(cfg, models_dir=tmp_path)
    ok, _ = provider.healthcheck()
    assert ok is True

    out_wav = tmp_path / "out" / "line.wav"
    res_path = provider.synthesize("Прив+ет", ref_wav, "Текст", out_wav, speed=1.05)
    assert res_path == out_wav
    assert out_wav.exists()

    assert [c["device"] for c in init_calls] == ["cuda", "cpu"]
    assert init_calls[0]["ckpt_file"] == str(ckpt_file.resolve())
    assert init_calls[0]["vocab_file"] == str(vocab_file.resolve())
    assert infer_calls[0]["gen_text"] == "Прив+ет"
    assert infer_calls[0]["speed"] == 1.05
    # show_info must be suppressed to avoid stdout spoilers
    assert callable(infer_calls[0]["show_info"])
    infer_calls[0]["show_info"]("should not print")

    provider.unload()
    assert provider._model is None
    assert gc_calls == [True]
    assert empty_cache_calls == [True]


def test_f5_tts_missing_local_weights_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_api_mod = types.ModuleType("f5_tts.api")
    fake_api_mod.F5TTS = object  # type: ignore[attr-defined]
    fake_root_mod = types.ModuleType("f5_tts")
    fake_root_mod.api = fake_api_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "f5_tts", fake_root_mod)
    monkeypatch.setitem(sys.modules, "f5_tts.api", fake_api_mod)
    monkeypatch.setattr("cine_pipeline.providers.tts.importlib.util.find_spec", lambda _n: object())

    cfg = StageProviderConfig(
        mode=ProviderMode.LOCAL_CUSTOM,
        provider_id="f5_tts",
        model_name="Misha24-10/F5-TTS_RUSSIAN",
        local_weights_path="f5/missing.safetensors",
    )
    provider = F5TTSRussianProvider(cfg, models_dir=tmp_path)
    ok, detail = provider.healthcheck()
    assert ok is False
    assert "missing" in detail.lower()

    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"RIFF")
    with pytest.raises(ProviderNotAvailableError):
        provider.synthesize("Привет", ref_wav, "Текст", tmp_path / "out.wav")


def test_f5_tts_downloads_local_paths_via_hf_hub_and_suppresses_prints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    download_calls: list[dict[str, Any]] = []
    init_calls: list[dict[str, Any]] = []

    def fake_hf_hub_download(**kwargs: Any) -> str:
        download_calls.append(kwargs)
        p = Path(kwargs["cache_dir"]) / Path(kwargs["filename"]).name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"data")
        return str(p)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = fake_hf_hub_download  # type: ignore[attr-defined]

    class FakeF5TTS:
        def __init__(self, **kwargs: Any) -> None:
            init_calls.append(kwargs)

        def infer(self, **_kwargs: Any) -> tuple[np.ndarray, int, None]:
            print("SECRET_DIALOGUE_LINE_STDOUT")
            print("SECRET_DIALOGUE_LINE_STDERR", file=sys.stderr)
            return (np.zeros(2400, dtype=np.float32), 24000, None)

    fake_api_mod = types.ModuleType("f5_tts.api")
    fake_api_mod.F5TTS = FakeF5TTS  # type: ignore[attr-defined]
    fake_root_mod = types.ModuleType("f5_tts")
    fake_root_mod.api = fake_api_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setitem(sys.modules, "f5_tts", fake_root_mod)
    monkeypatch.setitem(sys.modules, "f5_tts.api", fake_api_mod)
    monkeypatch.setattr("cine_pipeline.providers.tts._is_cuda_available", lambda: False)

    cfg = StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="f5_tts",
        model_name="Misha24-10/F5-TTS_RUSSIAN",
        device="cpu",
    )
    provider = F5TTSRussianProvider(cfg, models_dir=tmp_path)
    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"RIFF")
    out_wav = tmp_path / "out.wav"

    provider.synthesize("Прив+ет", ref_wav, "Текст", out_wav)
    captured = capsys.readouterr()
    assert "SECRET_DIALOGUE_LINE_STDOUT" not in captured.out
    assert "SECRET_DIALOGUE_LINE_STDERR" not in captured.err

    assert len(download_calls) == 2
    assert all(c["cache_dir"] == str((tmp_path / "f5_tts").resolve()) for c in download_calls)
    assert not init_calls[0]["ckpt_file"].startswith("hf://")
    assert not init_calls[0]["vocab_file"].startswith("hf://")
    assert Path(init_calls[0]["ckpt_file"]).exists()
    assert Path(init_calls[0]["vocab_file"]).exists()


def test_openai_compat_tts_uses_http_client_and_secrets_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secrets = SecretsStore(tmp_path / ".secrets.json")
    secrets.set("TTS_API_KEY", "sk-secret-tts-999")

    captured_requests: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((str(request.url), body, dict(request.headers)))
        return httpx.Response(200, content=b"RIFFmockwavbytes")

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "cine_pipeline.providers.tts.make_http_client",
        lambda _url, **kwargs: httpx.Client(transport=transport, headers=kwargs.get("headers")),
    )

    cfg = StageProviderConfig(
        mode=ProviderMode.EXTERNAL_API,
        provider_id="openai_compat",
        model_name="gpt-4o-mini-tts",
        api_base_url="https://tts.example.com/v1",
        secret_name="TTS_API_KEY",
        extra_params={"voice": "onyx"},
    )
    provider = OpenAICompatTTSProvider(cfg, models_dir=tmp_path, secrets=secrets)
    ok, _ = provider.healthcheck()
    assert ok is True

    out_wav = tmp_path / "speech.wav"
    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"RIFF")
    provider.synthesize("Привет мир", ref_wav, "Ref", out_wav, speed=1.1)

    assert out_wav.read_bytes() == b"RIFFmockwavbytes"
    url, body, headers = captured_requests[0]
    assert url == "https://tts.example.com/v1/audio/speech"
    assert body["model"] == "gpt-4o-mini-tts"
    assert body["input"] == "Привет мир"
    assert body["voice"] == "onyx"
    assert body["speed"] == 1.1
    assert headers.get("authorization") == "Bearer sk-secret-tts-999"


def test_f5_tts_trims_long_ref_clears_ref_text_and_appends_silence_tail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import wave

    def _write_tone_wav(path: Path, dur_sec: float, sr: int = 24000) -> None:
        n = int(round(dur_sec * sr))
        pcm = (np.ones(n, dtype=np.float32) * 0.25 * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    long_ref = tmp_path / "long_ref.wav"
    short_ref = tmp_path / "short_ref.wav"
    _write_tone_wav(long_ref, 14.0, sr=24000)
    _write_tone_wav(short_ref, 5.0, sr=24000)

    captured_calls: list[tuple[str, float]] = []

    class InspectingF5TTS:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def infer(self, **kwargs: Any) -> tuple[np.ndarray, int, None]:
            ref_path = Path(kwargs["ref_file"])
            with wave.open(str(ref_path), "rb") as wf:
                dur = float(wf.getnframes()) / float(wf.getframerate())
            captured_calls.append((str(kwargs["ref_text"]), dur))
            return (np.zeros(2400, dtype=np.float32), 24000, None)

    fake_api_mod = types.ModuleType("f5_tts.api")
    fake_api_mod.F5TTS = InspectingF5TTS  # type: ignore[attr-defined]
    fake_root_mod = types.ModuleType("f5_tts")
    fake_root_mod.api = fake_api_mod  # type: ignore[attr-defined]
    fake_hub = types.ModuleType("huggingface_hub")

    def _fake_dl(**kw: Any) -> str:
        p = tmp_path / "f5_tts" / Path(kw["filename"]).name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"data")
        return str(p)

    fake_hub.hf_hub_download = _fake_dl  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setitem(sys.modules, "f5_tts", fake_root_mod)
    monkeypatch.setitem(sys.modules, "f5_tts.api", fake_api_mod)
    monkeypatch.setattr("cine_pipeline.providers.tts._is_cuda_available", lambda: False)

    cfg = StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="f5_tts",
        model_name="Andreevai/f5-tts-russian-emotional",
        device="cpu",
    )
    provider = F5TTSRussianProvider(cfg, models_dir=tmp_path)

    # Long ref (>10.5s): trimmed to 10.5s + 0.6s silence = 11.1s AND ref_text cleared to ""
    provider.synthesize("Привет", long_ref, "Полный текст референса", tmp_path / "out1.wav")
    # Short ref (5.0s): not trimmed -> 5.0s + 0.6s silence = 5.6s AND ref_text preserved
    provider.synthesize("Пока", short_ref, "Короткий референс", tmp_path / "out2.wav")

    assert len(captured_calls) == 2
    assert captured_calls[0][0] == ""
    assert captured_calls[0][1] == pytest.approx(11.1, abs=0.05)
    assert captured_calls[1][0] == "Короткий референс"
    assert captured_calls[1][1] == pytest.approx(5.6, abs=0.05)


def test_prepare_f5_reference_wav_normalizes_quiet_ref_without_clipping(tmp_path: Path) -> None:
    import wave

    from cine_pipeline.providers.tts import prepare_f5_reference_wav

    sr = 24000
    quiet_ref = tmp_path / "quiet_ref.wav"
    n = int(2.0 * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    # ~ -40 dBFS sine (amp 0.015 -> RMS ~0.0106)
    samples = 0.015 * np.sin(2.0 * np.pi * 220.0 * t)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(quiet_ref), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    dst_wav = tmp_path / "prepared.wav"
    out_path, was_trimmed = prepare_f5_reference_wav(quiet_ref, dst_wav, silence_tail_sec=0.0)
    assert out_path == dst_wav
    assert was_trimmed is False

    with wave.open(str(dst_wav), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(np.square(arr))))
    peak = float(np.max(np.abs(arr)))
    assert rms >= 0.08
    assert peak <= 0.91


def test_estimate_f5_fix_duration_and_reference_tail_integrity(tmp_path: Path) -> None:
    import wave

    from cine_pipeline.providers.tts import (
        check_reference_tail_integrity,
        estimate_f5_fix_duration,
        prepare_f5_reference_wav,
    )

    # Accents '+' must not inflate character budget; short Russian phrase gets >= 1.15s headroom
    dur_plain = estimate_f5_fix_duration(8.0, "Тестовая фраза референса.", "Привет!")
    dur_acc = estimate_f5_fix_duration(8.0, "Тест+овая фр+аза рефер+енса.", "Прив+ет!")
    assert dur_plain == dur_acc
    assert dur_plain >= 9.15

    # Punctuated longer phrase gets pause allowance
    dur_punct = estimate_f5_fix_duration(
        8.0,
        "Тестовая фраза референса.",
        "Стой! Подожди, пожалуйста.",
    )
    assert dur_punct > dur_plain

    # Abrupt cut WAV fails integrity check; prepared WAV with fade-out & silence tail passes
    sr = 24000
    raw_wav = tmp_path / "abrupt.wav"
    t = np.arange(int(2.0 * sr), dtype=np.float32) / float(sr)
    pcm = (0.3 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    assert "abrupt_tail_cut" in check_reference_tail_integrity(raw_wav)
    prep_wav = tmp_path / "prep.wav"
    prepare_f5_reference_wav(raw_wav, prep_wav, silence_tail_sec=0.2)
    assert check_reference_tail_integrity(prep_wav) == []


def test_f5_tts_retries_once_on_truncated_or_silent_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import wave

    sr = 24000
    ref_wav = tmp_path / "ref.wav"
    t_ref = np.arange(int(3.0 * sr), dtype=np.float32) / float(sr)
    ref_pcm = (0.2 * np.sin(2.0 * np.pi * 200.0 * t_ref) * 32767.0).astype(np.int16)
    with wave.open(str(ref_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(ref_pcm.tobytes())

    infer_calls: list[dict[str, Any]] = []

    class RetryCheckingF5TTS:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def infer(self, **kwargs: Any) -> tuple[np.ndarray, int, None]:
            infer_calls.append(dict(kwargs))
            if len(infer_calls) == 1:
                # First call: 0.5s full-amplitude tone ending abruptly -> truncated_tail
                t = np.arange(int(0.5 * sr), dtype=np.float32) / float(sr)
                wav = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
            else:
                # Second call: speech followed by 0.2s clean silence
                t = np.arange(int(0.5 * sr), dtype=np.float32) / float(sr)
                speech = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
                wav = np.concatenate([speech, np.zeros(int(0.2 * sr), dtype=np.float32)])
            return (wav, sr, None)

    fake_api_mod = types.ModuleType("f5_tts.api")
    fake_api_mod.F5TTS = RetryCheckingF5TTS  # type: ignore[attr-defined]
    fake_root_mod = types.ModuleType("f5_tts")
    fake_root_mod.api = fake_api_mod  # type: ignore[attr-defined]
    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = lambda **kw: str(  # type: ignore[attr-defined]
        (tmp_path / Path(kw["filename"]).name).write_bytes(b"x")
        and (tmp_path / Path(kw["filename"]).name)
    )

    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setitem(sys.modules, "f5_tts", fake_root_mod)
    monkeypatch.setitem(sys.modules, "f5_tts.api", fake_api_mod)
    monkeypatch.setattr("cine_pipeline.providers.tts._is_cuda_available", lambda: False)

    cfg = StageProviderConfig(
        mode=ProviderMode.BUILTIN,
        provider_id="f5_tts",
        model_name="Andreevai/f5-tts-russian-emotional",
        device="cpu",
    )
    provider = F5TTSRussianProvider(cfg, models_dir=tmp_path)
    out_wav = tmp_path / "out.wav"
    provider.synthesize("Прив+ет!", ref_wav, "Реф текст.", out_wav)

    assert len(infer_calls) == 2
    assert infer_calls[1]["fix_duration"] > infer_calls[0]["fix_duration"]


def test_estimate_f5_fix_duration_caps_slow_sparse_source_clone_refs() -> None:
    from cine_pipeline.providers.tts import estimate_f5_fix_duration

    # 12s sparse ref with only 37 chars (0.324 s/char) must be capped to <= 0.115 s/char,
    # keeping a 54-char Russian line well under 20s instead of ~33s.
    dur = estimate_f5_fix_duration(
        12.0,
        "Short sparse english reference clip.",
        "Довольно длинная русская реплика из пятидесяти четырёх.",
    )
    assert dur < 21.0


def test_u10_normalize_short_tts_text_and_tightened_fix_duration() -> None:
    from cine_pipeline.providers.tts import (
        estimate_f5_fix_duration,
        normalize_short_tts_text,
        normalize_tts_text,
    )

    assert normalize_short_tts_text("  Да , ") == "Да."
    assert normalize_short_tts_text("Товарищ...") == "Товарищ."
    assert normalize_tts_text("Слушай... я не уверен?! Пошли!!") == "Слушай, я не уверен? Пошли!"
    assert normalize_tts_text("Подожд+и…") == "Подожд+и."
    assert normalize_tts_text("Что?...") == "Что?"
    assert normalize_tts_text("Да!...") == "Да!"
    assert normalize_tts_text("Да?!...") == "Да?"
    assert normalize_tts_text("Привет?.. Пошли.") == "Привет? Пошли."
    assert normalize_tts_text("Привет?...Пошли.") == "Привет? Пошли."
    assert normalize_tts_text("«Привет...»") == "«Привет.»"
    short_dur = estimate_f5_fix_duration(6.0, "Привет мир.", "Товарищ.")
    assert short_dur < 8.0


def test_tts_helpers_support_float32_wav_via_soundfile(tmp_path: Path) -> None:
    import soundfile as sf

    from cine_pipeline.providers.tts import (
        check_reference_tail_integrity,
        prepare_f5_reference_wav,
    )

    sr = 24000
    t = np.arange(int(1.5 * sr), dtype=np.float32) / float(sr)
    samples = 0.015 * np.sin(2.0 * np.pi * 220.0 * t)
    float_ref = tmp_path / "ref_float32.wav"
    sf.write(str(float_ref), samples, sr, subtype="FLOAT")

    prep_wav = tmp_path / "ref_prep.wav"
    out_path, was_trimmed = prepare_f5_reference_wav(float_ref, prep_wav, silence_tail_sec=0.2)
    assert out_path == prep_wav
    assert was_trimmed is False
    assert check_reference_tail_integrity(prep_wav) == []
