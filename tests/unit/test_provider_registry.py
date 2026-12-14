"""Unit tests for ProviderRegistry and audio-separator stem classification."""

from __future__ import annotations

from pathlib import Path

import pytest

from cine_pipeline.providers import (
    AudioSeparatorProvider,
    BaseProvider,
    ProviderError,
    ProviderRegistry,
    classify_separated_stems,
)
from cine_pipeline.schemas import ModelsProfileConfig, StageProviderConfig


def test_registry_resolves_default_audio_separator_checkpoints() -> None:
    profile = ModelsProfileConfig()
    registry = ProviderRegistry(profile)

    crowd = registry.get_audio_separator("audio_crowd")
    vocals = registry.get_audio_separator("audio_vocals")
    dereverb = registry.get_audio_separator("audio_dereverb")

    assert isinstance(crowd, AudioSeparatorProvider)
    assert isinstance(vocals, AudioSeparatorProvider)
    assert isinstance(dereverb, AudioSeparatorProvider)
    assert crowd.config.model_name == "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt"
    assert vocals.config.model_name == "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    assert dereverb.config.model_name == "dereverb_mel_band_roformer_mono_anvuew.ckpt"


def test_registry_register_override_and_healthcheck(tmp_path: Path) -> None:
    class DummyProvider(BaseProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, f"dummy:{self.config.model_name}")

    registry = ProviderRegistry(ModelsProfileConfig(), models_dir=tmp_path)
    registry.register(
        "audio_crowd",
        lambda cfg, mdir, sec: DummyProvider(cfg, models_dir=mdir, secrets=sec),
    )

    resolved = registry.get("audio_crowd")
    assert isinstance(resolved, DummyProvider)
    assert registry.get("audio_crowd") is resolved

    checks = registry.healthcheck_all(["audio_crowd"])
    assert checks["audio_crowd"] == (
        True,
        "dummy:mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt",
    )


def test_base_provider_resolve_weights_path(tmp_path: Path) -> None:
    class DummyProvider(BaseProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

    cfg = StageProviderConfig(
        provider_id="audio_separator",
        model_name="custom.ckpt",
        local_weights_path="roformer/custom.ckpt",
        local_vocab_path="roformer/vocab.txt",
    )
    provider = DummyProvider(cfg, models_dir=tmp_path)
    weights = provider.resolve_weights_path()
    vocab = provider.resolve_vocab_path()
    assert weights == (tmp_path / "roformer" / "custom.ckpt").resolve()
    assert vocab == (tmp_path / "roformer" / "vocab.txt").resolve()


@pytest.mark.parametrize(
    ("pass_kind", "files", "expected_primary", "expected_secondary"),
    [
        (
            "crowd",
            ["src_(Crowd)_mel.wav", "src_(No Crowd)_mel.wav"],
            "src_(No Crowd)_mel.wav",
            "src_(Crowd)_mel.wav",
        ),
        (
            "crowd",
            [
                "source_audio_(crowd)_mel_band_roformer_crowd_aufr33_viperx_sdr_8.wav",
                "source_audio_(other)_mel_band_roformer_crowd_aufr33_viperx_sdr_8.wav",
            ],
            "source_audio_(other)_mel_band_roformer_crowd_aufr33_viperx_sdr_8.wav",
            "source_audio_(crowd)_mel_band_roformer_crowd_aufr33_viperx_sdr_8.wav",
        ),
        (
            "crowd",
            [
                "source_audio_(other)_mel_band_roformer_crowd_aufr33_viperx_sdr_8.wav",
                "source_audio_(crowd)_mel_band_roformer_crowd_aufr33_viperx_sdr_8.wav",
            ],
            "source_audio_(other)_mel_band_roformer_crowd_aufr33_viperx_sdr_8.wav",
            "source_audio_(crowd)_mel_band_roformer_crowd_aufr33_viperx_sdr_8.wav",
        ),
        (
            "crowd",
            ["source_audio_(crowd)_mel.wav", "source_audio_(no_crowd)_mel.wav"],
            "source_audio_(no_crowd)_mel.wav",
            "source_audio_(crowd)_mel.wav",
        ),
        (
            "crowd",
            ["source_audio_(nocrowd)_mel.wav", "source_audio_(crowd)_mel.wav"],
            "source_audio_(nocrowd)_mel.wav",
            "source_audio_(crowd)_mel.wav",
        ),
        (
            "crowd",
            [
                "crowd_other_take_(crowd)_mel_band_roformer_crowd.wav",
                "crowd_other_take_(no_crowd)_mel_band_roformer_crowd.wav",
            ],
            "crowd_other_take_(no_crowd)_mel_band_roformer_crowd.wav",
            "crowd_other_take_(crowd)_mel_band_roformer_crowd.wav",
        ),
        (
            "crowd",
            ["src_(crowd)_mel.wav", "src_(inverted)_mel.wav"],
            "src_(inverted)_mel.wav",
            "src_(crowd)_mel.wav",
        ),
        (
            "vocals",
            ["src_(Instrumental)_bs.wav", "src_(Vocals)_bs.wav"],
            "src_(Vocals)_bs.wav",
            "src_(Instrumental)_bs.wav",
        ),
        (
            "vocals",
            [
                "01_no_crowd_(Instrumental)_model_bs_roformer_ep_317_sdr_12.wav",
                "01_no_crowd_(Vocals)_model_bs_roformer_ep_317_sdr_12.wav",
            ],
            "01_no_crowd_(Vocals)_model_bs_roformer_ep_317_sdr_12.wav",
            "01_no_crowd_(Instrumental)_model_bs_roformer_ep_317_sdr_12.wav",
        ),
        (
            "vocals",
            ["src_(vocals)_bs.wav", "src_(no_vocals)_bs.wav"],
            "src_(vocals)_bs.wav",
            "src_(no_vocals)_bs.wav",
        ),
        (
            "vocals",
            [
                "02_vocals_raw_(no_vocals)_model_vocals.wav",
                "02_vocals_raw_(vocals)_model_vocals.wav",
            ],
            "02_vocals_raw_(vocals)_model_vocals.wav",
            "02_vocals_raw_(no_vocals)_model_vocals.wav",
        ),
        (
            "dereverb",
            [
                "02_vocals_raw_(reverb)_deverb_bs_roformer_8_384dim_10depth.wav",
                "02_vocals_raw_(noreverb)_deverb_bs_roformer_8_384dim_10depth.wav",
            ],
            "02_vocals_raw_(noreverb)_deverb_bs_roformer_8_384dim_10depth.wav",
            "02_vocals_raw_(reverb)_deverb_bs_roformer_8_384dim_10depth.wav",
        ),
        (
            "dereverb",
            [
                "02_vocals_raw_(noreverb)_deverb_bs_roformer_8_384dim_10depth.wav",
                "02_vocals_raw_(reverb)_deverb_bs_roformer_8_384dim_10depth.wav",
            ],
            "02_vocals_raw_(noreverb)_deverb_bs_roformer_8_384dim_10depth.wav",
            "02_vocals_raw_(reverb)_deverb_bs_roformer_8_384dim_10depth.wav",
        ),
        (
            "dereverb",
            ["src_(reverb)_deverb.wav", "src_(noreverb)_deverb.wav"],
            "src_(noreverb)_deverb.wav",
            "src_(reverb)_deverb.wav",
        ),
        (
            "dereverb",
            [
                "02_vocals_raw_(no_reverb)_dereverb_mel.wav",
                "02_vocals_raw_(reverb)_dereverb_mel.wav",
            ],
            "02_vocals_raw_(no_reverb)_dereverb_mel.wav",
            "02_vocals_raw_(reverb)_dereverb_mel.wav",
        ),
        (
            "dereverb",
            ["02_vocals_raw_(no reverb)_uvr.wav", "02_vocals_raw_(reverb)_uvr.wav"],
            "02_vocals_raw_(no reverb)_uvr.wav",
            "02_vocals_raw_(reverb)_uvr.wav",
        ),
        (
            "dereverb",
            ["02_vocals_clean_(no dry)_dereverb.wav", "02_vocals_clean_(dry)_dereverb.wav"],
            "02_vocals_clean_(dry)_dereverb.wav",
            "02_vocals_clean_(no dry)_dereverb.wav",
        ),
        (
            "dereverb",
            ["src_(dry)_deverb.wav", "src_(wet)_deverb.wav"],
            "src_(dry)_deverb.wav",
            "src_(wet)_deverb.wav",
        ),
        (
            "dereverb",
            ["Film (2024)_(reverb)_deverb.wav", "Film (2024)_(noreverb)_deverb.wav"],
            "Film (2024)_(noreverb)_deverb.wav",
            "Film (2024)_(reverb)_deverb.wav",
        ),
        (
            "dereverb",
            ["audio_(reverb).wav", "audio_(noreverb).wav"],
            "audio_(noreverb).wav",
            "audio_(reverb).wav",
        ),
    ],
)
def test_classify_separated_stems(
    pass_kind: str,
    files: list[str],
    expected_primary: str,
    expected_secondary: str,
) -> None:
    primary, secondary = classify_separated_stems(
        [Path(f) for f in files],
        pass_kind,  # type: ignore[arg-type]
    )
    assert primary.name == expected_primary
    assert secondary.name == expected_secondary


def test_classify_separated_stems_errors() -> None:
    with pytest.raises(ProviderError):
        classify_separated_stems([Path("only_one.wav")], "vocals")
    with pytest.raises(ProviderError):
        classify_separated_stems([Path("stem_a.wav"), Path("stem_b.wav")], "vocals")
    with pytest.raises(ProviderError):
        classify_separated_stems(
            [Path("src_(prereverb)_m.wav"), Path("src_(other_reverb)_m.wav")],
            "dereverb",
        )
    with pytest.raises(ProviderError):
        classify_separated_stems(
            [Path("src_(reverb)_m.wav"), Path("src_(wet)_m.wav")],
            "dereverb",
        )


def test_registry_resolves_video_upscale_ffmpeg_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    monkeypatch.setattr(
        "cine_pipeline.providers.registry.shutil.which",
        lambda _n: "/usr/bin/ffmpeg",
    )
    monkeypatch.setattr(
        "cine_pipeline.providers.registry.subprocess.run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd,
            0,
            stdout=" ... hqdn3d ... vidstabdetect ... vidstabtransform ... ",
            stderr="",
        ),
    )

    registry = ProviderRegistry(ModelsProfileConfig())
    checks = registry.healthcheck_all(["video_upscale"])
    assert checks["video_upscale"][0] is True
    assert "ffmpeg_clean ready" in checks["video_upscale"][1]


def test_provider_registry_vram_policy_and_cuda_oom() -> None:
    import sys
    import types

    events: list[str] = []

    class _TrackProvider(BaseProvider):
        def __init__(self, cfg: StageProviderConfig, name: str) -> None:
            super().__init__(cfg)
            self._name = name

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def unload(self) -> None:
            events.append(self._name)

    # strict_unload: unloads every stage
    reg_8 = ProviderRegistry(ModelsProfileConfig(vram_policy="strict_unload"))
    p_asr_8 = _TrackProvider(reg_8.profile.asr_primary, "asr_8")
    assert reg_8.maybe_unload("asr_primary", p_asr_8) is True
    assert events == ["asr_8"]

    # balanced_40gb: unloads heavy stages (S02/S04/S05), keeps light stages (ASR/diarization)
    events.clear()
    reg_40 = ProviderRegistry(ModelsProfileConfig(vram_policy="balanced_40gb"))
    p_asr_40 = _TrackProvider(reg_40.profile.asr_primary, "asr_40")
    p_llm_40 = _TrackProvider(reg_40.profile.llm, "llm_40")
    assert reg_40.maybe_unload("asr_primary", p_asr_40) is False
    assert reg_40.maybe_unload("llm", p_llm_40) is True
    assert events == ["llm_40"]

    # resident_80gb: keeps all models loaded until unload_all() or CUDA OOM
    events.clear()
    reg_80 = ProviderRegistry(ModelsProfileConfig(vram_policy="resident_80gb"))
    p_llm_80 = _TrackProvider(reg_80.profile.llm, "llm_80")
    p_tts_80 = _TrackProvider(reg_80.profile.tts, "tts_80")
    reg_80.register_instance("llm", p_llm_80)
    reg_80.register_instance("tts", p_tts_80)
    assert reg_80.maybe_unload("llm", p_llm_80) is False
    assert reg_80.maybe_unload("tts", p_tts_80) is False
    assert events == []

    # Simulate torch.cuda.OutOfMemoryError
    class _FakeOOM(RuntimeError):
        pass

    orig_torch = sys.modules.get("torch")
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        OutOfMemoryError=_FakeOOM,
        is_available=lambda: False,
        empty_cache=lambda: None,
    )
    sys.modules["torch"] = fake_torch
    try:
        assert reg_80.is_cuda_oom(_FakeOOM("CUDA out of memory")) is True
        reg_80.handle_cuda_oom()
        assert events == ["llm_80", "tts_80"]
    finally:
        if orig_torch is not None:
            sys.modules["torch"] = orig_torch
        else:
            sys.modules.pop("torch", None)


def test_audio_separator_provider_unload_clears_ref_and_cuda_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    empty_calls: list[bool] = []
    gc_calls: list[bool] = []
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        empty_cache=lambda: empty_calls.append(True),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(
        "cine_pipeline.providers.asr.gc.collect",
        lambda: gc_calls.append(True) or 0,
    )

    provider = AudioSeparatorProvider(ModelsProfileConfig().audio_crowd)
    provider._separator = object()
    provider.unload()
    assert provider._separator is None
    assert gc_calls == [True]
    assert empty_calls == [True]
