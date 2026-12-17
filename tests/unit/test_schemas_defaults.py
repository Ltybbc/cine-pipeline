"""Unit tests for schemas, local-first model defaults, and AppSettings."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from cine_pipeline.config import AppSettings
from cine_pipeline.schemas import (
    HealthReport,
    ModelsProfileConfig,
    PipelineJobConfig,
    ProviderMode,
    SegmentStatus,
    StageProviderConfig,
    VoiceBankEntry,
)


def test_models_profile_defaults_require_no_cloud_keys() -> None:
    profile = ModelsProfileConfig()
    assert profile.requires_any_cloud_api_key() is False
    for stage_name, cfg in profile.all_stages().items():
        assert cfg.mode != ProviderMode.EXTERNAL_API, stage_name
        assert cfg.secret_name is None, stage_name


def test_models_profile_llm_ollama_defaults() -> None:
    profile = ModelsProfileConfig()
    assert profile.llm.mode == ProviderMode.LOCAL_CUSTOM
    assert profile.llm.provider_id == "openai_compat"
    assert profile.llm.api_base_url == "http://127.0.0.1:11434/v1"
    assert profile.llm.model_name == "qwen3:8b"
    assert profile.llm.extra_params == {"think": False}


def test_models_profile_audio_split_and_video_upscale() -> None:
    profile = ModelsProfileConfig()
    assert "crowd" in profile.audio_crowd.model_name
    assert "ep_317" in profile.audio_vocals.model_name
    assert profile.audio_dereverb.model_name == "dereverb_mel_band_roformer_mono_anvuew.ckpt"
    assert profile.tts.model_name == "Andreevai/f5-tts-russian-emotional"
    assert profile.video_upscale.mode == ProviderMode.BUILTIN
    assert profile.video_upscale.provider_id == "ffmpeg_clean"
    assert profile.video_upscale.model_name == "vidstab_hqdn3d"


def test_health_report_u1_diagnostic_defaults() -> None:
    report = HealthReport(job_id="j_diag")
    assert report.speaker_collapse_warning is False
    assert report.high_suspect_rate_warning is False
    assert report.speech_coverage_pct == 0.0
    assert report.mean_atempo == 1.0
    assert report.gender_distribution == {}


def test_segment_status_enum_values() -> None:
    assert [s.value for s in SegmentStatus] == [
        "ok",
        "suspect",
        "dropped_hallucination",
        "repaired",
    ]


@pytest.mark.parametrize(
    "bad_path",
    [
        r"C:\models\weights.pt",
        "/abs/path/weights.pt",
        "../escape/weights.pt",
        "models/../../escape.pt",
        r"models\sub\weights.pt",
        "",
    ],
)
def test_stage_provider_and_voice_bank_reject_unsafe_paths(bad_path: str) -> None:
    with pytest.raises(ValidationError):
        StageProviderConfig(
            provider_id="custom",
            model_name="m",
            local_weights_path=bad_path,
        )
    with pytest.raises(ValidationError):
        StageProviderConfig(
            provider_id="custom",
            model_name="m",
            local_vocab_path=bad_path,
        )
    with pytest.raises(ValidationError):
        VoiceBankEntry(
            id="actor_1",
            display_name="Actor",
            ru_ref_wav=bad_path,
            ru_ref_text="Привет",
        )


def test_stage_provider_and_voice_bank_accept_relative_posix_paths() -> None:
    cfg = StageProviderConfig(
        provider_id="f5_tts",
        model_name="custom",
        local_weights_path="models/tts/custom.pt",
        local_vocab_path="models/tts/vocab.txt",
    )
    assert cfg.local_weights_path == "models/tts/custom.pt"
    assert cfg.local_vocab_path == "models/tts/vocab.txt"

    entry = VoiceBankEntry(
        id="hero",
        display_name="Hero",
        is_rumor=False,
        ru_ref_wav="cast/hero/ru_ref.wav",
        ru_ref_text="Тестовая фраза",
        en_voiceprint_npy="cast/hero/en_voiceprint.npy",
        face_ref_images=["cast/hero/face_01.jpg", "cast/hero/face_02.jpg"],
        face_embedding_npy="cast/hero/face_emb.npy",
    )
    assert entry.ru_ref_wav == "cast/hero/ru_ref.wav"
    assert len(entry.face_ref_images) == 2


def test_pipeline_job_config_bounds() -> None:
    job = PipelineJobConfig(job_id="j1", input_video="movie.mkv")
    assert job.blind_mode is True
    assert job.mix_orig_vocals is False
    assert job.enable_auto_crop_screen is False
    assert job.atempo_min == 0.9
    assert job.atempo_max == 1.25
    assert job.diarization_min_speakers is None
    assert job.diarization_max_speakers is None
    assert job.max_llm_length_retries == 1

    with pytest.raises(ValidationError):
        PipelineJobConfig(job_id="j1", input_video="movie.mkv", atempo_min=0.8)
    with pytest.raises(ValidationError):
        PipelineJobConfig(job_id="j1", input_video="movie.mkv", atempo_max=1.3)
    with pytest.raises(ValidationError):
        PipelineJobConfig(job_id="j1", input_video="movie.mkv", atempo_min=1.15, atempo_max=1.0)

    job_spk = PipelineJobConfig(
        job_id="j2",
        input_video="movie.mkv",
        diarization_min_speakers=2,
        diarization_max_speakers=5,
    )
    assert job_spk.diarization_min_speakers == 2
    assert job_spk.diarization_max_speakers == 5
    with pytest.raises(ValidationError):
        PipelineJobConfig(
            job_id="j3",
            input_video="movie.mkv",
            diarization_min_speakers=4,
            diarization_max_speakers=2,
        )


def test_app_settings_env_propagation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11435/v1")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "qwen3:14b")
    monkeypatch.setenv("HF_TOKEN", "hf_test_token_12345")
    monkeypatch.setenv("CINE_UI_PASSWORD", "ui_secret_pass")
    monkeypatch.setenv("CINE_API_TOKEN", "api_bearer_token")

    settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
    assert settings.ollama_tags_url == "http://127.0.0.1:11435/api/tags"
    assert settings.hf_token is not None
    assert settings.cine_ui_password is not None
    assert settings.cine_api_token is not None

    profile = settings.default_models_profile()
    assert profile.llm.api_base_url == "http://127.0.0.1:11435/v1"
    assert profile.llm.model_name == "qwen3:14b"
    assert profile.requires_any_cloud_api_key() is False


def test_u15_legacy_job_config_defaults_and_backward_compatibility() -> None:
    from cine_pipeline.schemas import PipelineJobConfig

    legacy_payload = {
        "job_id": "legacy_job_01",
        "input_video": "uploads/legacy.mp4",
    }
    cfg = PipelineJobConfig.model_validate(legacy_payload)
    assert cfg.source_language == "en"
    assert cfg.target_language == "ru"
    assert cfg.selected_voice_bank_ids == []
    assert cfg.deep_cast_anchoring is False
    assert cfg.local_anchor_voice_threshold == pytest.approx(0.55)
    assert cfg.multi_cluster_voice_threshold == pytest.approx(0.62)
    assert cfg.mix_orig_vocals is False

    profile = ModelsProfileConfig()
    assert profile.diarization.provider_id == "diarizen"
    assert profile.diarization.model_name == "BUT-FIT/diarizen-wavlm-large-s80-md-v2"


def test_quality_presets_and_explicit_overrides() -> None:
    from cine_pipeline.schemas import DubVoiceMode, QualityPreset

    # 1. fast preset: fast audio cleanup, retries=0, no video filters, preserves dub_voice_mode
    fast_default = PipelineJobConfig(
        job_id="p_fast",
        input_video="movie.mkv",
        quality_preset=QualityPreset.FAST,
    )
    assert fast_default.audio_cleanup_mode == "fast"
    assert fast_default.enable_audio_cleanup is True
    assert fast_default.deep_cast_anchoring is False
    assert fast_default.enable_video_cleanup is False
    assert fast_default.enable_video_stabilize is False
    assert fast_default.enable_auto_crop_screen is False
    assert fast_default.max_llm_length_retries == 0
    assert fast_default.dub_voice_mode == DubVoiceMode.SOURCE_CLONE

    fast_vb = PipelineJobConfig(
        job_id="p_fast_vb",
        input_video="movie.mkv",
        quality_preset=QualityPreset.FAST,
        dub_voice_mode=DubVoiceMode.VOICE_BANK,
    )
    assert fast_vb.dub_voice_mode == DubVoiceMode.VOICE_BANK

    # 2. balanced preset: full audio, voice_bank, no video filters, retries=1
    balanced = PipelineJobConfig(
        job_id="p_bal",
        input_video="movie.mkv",
        quality_preset=QualityPreset.BALANCED,
    )
    assert balanced.audio_cleanup_mode == "full"
    assert balanced.dub_voice_mode == DubVoiceMode.VOICE_BANK
    assert balanced.deep_cast_anchoring is False
    assert balanced.enable_video_cleanup is False
    assert balanced.enable_video_stabilize is False
    assert balanced.max_llm_length_retries == 1

    # 3. cinema preset: full audio, voice_bank, deep_cast_anchoring, video cleanup + stabilize
    cinema = PipelineJobConfig(
        job_id="p_cin",
        input_video="movie.mkv",
        quality_preset=QualityPreset.CINEMA,
    )
    assert cinema.audio_cleanup_mode == "full"
    assert cinema.dub_voice_mode == DubVoiceMode.VOICE_BANK
    assert cinema.deep_cast_anchoring is True
    assert cinema.enable_video_cleanup is True
    assert cinema.enable_video_stabilize is True
    assert cinema.enable_auto_crop_screen is False
    assert cinema.max_llm_length_retries == 1

    # 4. Explicit override wins over preset
    cinema_override = PipelineJobConfig(
        job_id="p_cin_ov",
        input_video="movie.mkv",
        quality_preset=QualityPreset.CINEMA,
        enable_video_stabilize=False,
        enable_auto_crop_screen=True,
    )
    assert cinema_override.deep_cast_anchoring is True
    assert cinema_override.enable_video_stabilize is False
    assert cinema_override.enable_auto_crop_screen is True
