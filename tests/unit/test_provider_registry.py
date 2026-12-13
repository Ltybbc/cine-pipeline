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
    assert dereverb.config.model_name == "deverb_bs_roformer_8_384dim_10depth.ckpt"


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
            ["src_(vocals)_bs.wav", "src_(no_vocals)_bs.wav"],
            "src_(vocals)_bs.wav",
            "src_(no_vocals)_bs.wav",
        ),
        (
            "dereverb",
            ["src_(reverb)_deverb.wav", "src_(noreverb)_deverb.wav"],
            "src_(noreverb)_deverb.wav",
            "src_(reverb)_deverb.wav",
        ),
        (
            "dereverb",
            ["src_(dry)_deverb.wav", "src_(wet)_deverb.wav"],
            "src_(dry)_deverb.wav",
            "src_(wet)_deverb.wav",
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
