"""Unit tests for model prefetch catalog, dry-run, stage filtering, and token safety."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from cine_pipeline.cli import app
from cine_pipeline.prefetch import build_prefetch_plan, resolve_selected_stages, run_prefetch
from cine_pipeline.schemas import ModelsProfileConfig
from cine_pipeline.secrets_store import SecretsStore


def test_build_prefetch_plan_covers_all_default_models(tmp_path: Path) -> None:
    profile = ModelsProfileConfig()
    plan = build_prefetch_plan(profile, tmp_path / "models")
    stage_keys = {item.stage_key for item in plan}
    assert stage_keys == {
        "audio_crowd",
        "audio_vocals",
        "audio_dereverb",
        "asr_primary",
        "asr_arbiter",
        "diarization",
        "gender_classifier",
        "voiceprint",
        "face_recognition",
        "accentizer",
        "tts",
        "llm",
    }
    model_names = {item.model_name for item in plan}
    assert "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt" in model_names
    assert "model_bs_roformer_ep_317_sdr_12.9755.ckpt" in model_names
    assert "dereverb_mel_band_roformer_mono_anvuew.ckpt" in model_names
    assert "large-v3-turbo" in model_names
    assert "nemo-parakeet-tdt-0.6b-v3" in model_names
    assert "BUT-FIT/diarizen-wavlm-large-s80-md-v2" in model_names
    assert "prithivMLmods/Common-Voice-Gender-Detection-ONNX" in model_names
    assert "pyannote/wespeaker-voxceleb-resnet34-LM" in model_names
    assert "buffalo_l" in model_names
    assert "turbo3.1" in model_names
    assert "Andreevai/f5-tts-russian-emotional" in model_names
    assert "qwen3:8b" in model_names


def test_resolve_selected_stages_supports_groups_and_rejects_unknown() -> None:
    assert resolve_selected_stages(["audio"]) == [
        "audio_crowd",
        "audio_vocals",
        "audio_dereverb",
    ]
    assert resolve_selected_stages(["asr_primary", "llm"]) == ["asr_primary", "llm"]
    with pytest.raises(ValueError):
        resolve_selected_stages(["nonexistent_stage"])


def test_run_prefetch_dry_run_and_missing_hf_token_warn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types
    from typing import Any

    monkeypatch.delenv("HF_TOKEN", raising=False)
    secrets = SecretsStore(tmp_path / ".secrets.json")
    from cine_pipeline.schemas import StageProviderConfig

    profile = ModelsProfileConfig(
        diarization=StageProviderConfig(
            provider_id="pyannote",
            model_name="pyannote/speaker-diarization-community-1",
        )
    )

    planned = run_prefetch(
        profile,
        models_dir=tmp_path / "models",
        secrets=secrets,
        stages=["diarize", "llm"],
        dry_run=True,
    )
    assert len(planned) == 2
    assert all(r.status == "planned" for r in planned)
    assert "HF_TOKEN unset" in planned[0].detail
    assert "ollama pull qwen3:8b" in planned[1].detail

    # Mock insightface.app so non-gated embeddings prefetch stays offline & fast
    class FakeFaceAnalysis:
        def __init__(self, **_kw: Any) -> None:
            pass

        def prepare(self, **_kw: Any) -> None:
            return None

    fake_if_pkg = types.ModuleType("insightface")
    fake_if_app = types.ModuleType("insightface.app")
    fake_if_app.FaceAnalysis = FakeFaceAnalysis  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "insightface", fake_if_pkg)
    monkeypatch.setitem(sys.modules, "insightface.app", fake_if_app)

    # Without dry_run, missing HF_TOKEN must emit WARN (not FAIL) for gated pyannote models
    warn_res = run_prefetch(
        profile,
        models_dir=tmp_path / "models",
        secrets=secrets,
        stages=["diarize", "embeddings"],
        dry_run=False,
    )
    by_stage = {r.stage_key: r for r in warn_res}
    assert by_stage["diarization"].status == "warn"
    assert by_stage["voiceprint"].status == "warn"
    assert by_stage["face_recognition"].status == "ok"
    assert "HF_TOKEN not set" in by_stage["diarization"].detail


def test_cli_prefetch_dry_run_never_leaks_hf_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_token = "hf_super_secret_prefetch_token_991122"
    monkeypatch.setenv("HF_TOKEN", raw_token)
    monkeypatch.setenv("WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["prefetch", "--dry-run", "--stage", "diarize", "--models-dir", str(tmp_path / "m2")],
    )
    assert res.exit_code == 0, res.output
    assert raw_token not in res.output
    assert "PLANNED" in res.output


def test_prefetch_faster_whisper_ruaccent_and_f5_tts_use_consistent_cache_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types
    from typing import Any

    fw_calls: list[dict[str, Any]] = []
    ru_calls: list[dict[str, Any]] = []
    hub_calls: list[dict[str, Any]] = []

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.download_model = lambda model_name, **kw: fw_calls.append(  # type: ignore[attr-defined]
        {"model_name": model_name, **kw}
    )

    class FakeRUAccent:
        def load(self, **kw: Any) -> None:
            ru_calls.append(kw)

    fake_ru = types.ModuleType("ruaccent")
    fake_ru.RUAccent = FakeRUAccent  # type: ignore[attr-defined]

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = lambda **kw: hub_calls.append(kw) or "ok"  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    monkeypatch.setitem(sys.modules, "ruaccent", fake_ru)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    models_dir = tmp_path / "models"
    secrets = SecretsStore(tmp_path / ".secrets.json")
    results = run_prefetch(
        ModelsProfileConfig(),
        models_dir=models_dir,
        secrets=secrets,
        stages=["asr_primary", "accentizer", "tts"],
        dry_run=False,
    )
    assert all(r.status == "ok" for r in results)

    assert fw_calls[0]["cache_dir"] == str(models_dir / "faster_whisper")
    assert "output_dir" not in fw_calls[0]
    assert ru_calls[0]["workdir"] == str(models_dir / "ruaccent")
    assert all(c["cache_dir"] == str(models_dir / "f5_tts") for c in hub_calls)
    assert [c["filename"] for c in hub_calls] == ["model.safetensors", "vocab.txt"]


def test_prefetch_legacy_f5_repo_and_dereverb_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types
    from typing import Any

    hub_calls: list[dict[str, Any]] = []
    sep_downloads: list[str] = []

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = lambda **kw: hub_calls.append(kw) or "ok"  # type: ignore[attr-defined]

    class FakeSep:
        def __init__(self, **_kw: Any) -> None:
            pass

        def download_model_files(self, filename: str) -> None:
            sep_downloads.append(filename)

    fake_sep_pkg = types.ModuleType("audio_separator")
    fake_sep_mod = types.ModuleType("audio_separator.separator")
    fake_sep_mod.Separator = FakeSep  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setitem(sys.modules, "audio_separator", fake_sep_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sep_mod)

    profile = ModelsProfileConfig()
    profile.tts.model_name = "Misha24-10/F5-TTS_RUSSIAN"
    profile.audio_dereverb.model_name = "dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt"
    results = run_prefetch(
        profile,
        models_dir=tmp_path / "models",
        secrets=SecretsStore(tmp_path / ".secrets.json"),
        stages=["audio_dereverb", "tts"],
        dry_run=False,
    )
    assert all(r.status == "ok" for r in results)
    assert sep_downloads == ["dereverb_mel_band_roformer_mono_anvuew.ckpt"]
    assert [c["filename"] for c in hub_calls] == [
        "F5TTS_v1_Base_v2/model_last_inference.safetensors",
        "F5TTS_v1_Base/vocab.txt",
    ]


def test_prefetch_gender_onnx_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types
    from typing import Any

    snapshot_calls: list[dict[str, Any]] = []
    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.snapshot_download = lambda **kw: snapshot_calls.append(kw) or str(kw["local_dir"])  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    models_dir = tmp_path / "models"
    results = run_prefetch(
        ModelsProfileConfig(),
        models_dir=models_dir,
        secrets=SecretsStore(tmp_path / ".secrets.json"),
        stages=["gender"],
        dry_run=False,
    )
    assert len(results) == 1
    assert results[0].stage_key == "gender_classifier"
    assert results[0].status == "ok"
    assert results[0].target == (models_dir / "gender_onnx").as_posix()
    assert snapshot_calls[0]["repo_id"] == "prithivMLmods/Common-Voice-Gender-Detection-ONNX"
    assert snapshot_calls[0]["local_dir"] == str(models_dir / "gender_onnx")
    assert snapshot_calls[0]["allow_patterns"] == [
        "config.json",
        "preprocessor_config.json",
        "onnx/model.onnx",
    ]


def test_prefetch_diarizen_to_models_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types
    from typing import Any

    from cine_pipeline.schemas import StageProviderConfig

    snapshot_calls: list[dict[str, Any]] = []
    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.snapshot_download = lambda **kw: snapshot_calls.append(kw) or str(kw["local_dir"])  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    profile = ModelsProfileConfig(
        diarization=StageProviderConfig(
            provider_id="diarizen",
            model_name="BUT-FIT/diarizen-wavlm-large-s80-md-v2",
        )
    )
    models_dir = tmp_path / "models"
    results = run_prefetch(
        profile,
        models_dir=models_dir,
        secrets=SecretsStore(tmp_path / ".secrets.json"),
        stages=["diarize"],
        dry_run=False,
    )
    assert len(results) == 1
    assert results[0].stage_key == "diarization"
    assert results[0].status == "ok"
    assert results[0].target == (models_dir / "diarizen").as_posix()
    assert snapshot_calls[0]["repo_id"] == "BUT-FIT/diarizen-wavlm-large-s80-md-v2"
    assert snapshot_calls[0]["local_dir"] == str(models_dir / "diarizen")
