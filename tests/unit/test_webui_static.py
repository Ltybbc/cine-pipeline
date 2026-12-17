"""Unit tests for the offline 4-tab Russian WebUI static assets."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from cine_pipeline.api import create_app
from cine_pipeline.config import AppSettings

_EXTERNAL_TAG_RE = re.compile(
    r"""<(?:script|link)\b[^>]+(?:src|href)=["']https?://""",
    re.IGNORECASE,
)


def test_webui_serves_all_four_russian_tabs_without_external_cdns(tmp_path: Path) -> None:
    settings = AppSettings(
        _env_file=None,  # type: ignore[call-arg]
        work_dir=tmp_path / "work",
        models_dir=tmp_path / "models",
        voice_bank_dir=tmp_path / "voice_bank",
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "text/html" in index_resp.headers["content-type"]
        html = index_resp.text

        for tab_title in ("Обработка", "Банк голосов", "Модели и API", "Система"):
            assert tab_title in html
        assert 'id="btn-login"' in html
        assert 'id="btn-logout"' in html

        assert not _EXTERNAL_TAG_RE.search(html)

        for asset in (
            "/styles.css",
            "/app.js",
            "/js/api.js",
            "/js/tab_process.js",
            "/js/review_editor.js",
            "/js/tab_voices.js",
            "/js/tab_models.js",
            "/js/tab_system.js",
        ):
            resp = client.get(asset)
            assert resp.status_code == 200, asset
            assert "http://" not in resp.text or "127.0.0.1" in resp.text
            assert "https://" not in resp.text
            if asset == "/styles.css":
                assert "[hidden]" in resp.text
            if asset == "/app.js":
                assert "refreshAllTabs" in resp.text
                tab_proc = client.get("/js/tab_process.js")
                assert "chk-auto-crop" in tab_proc.text
                assert "enable_auto_crop_screen" in tab_proc.text
                assert "Автообрезка экрана (2D)" in tab_proc.text
                assert "sel-source-language" in tab_proc.text
                assert "sel-target-language" in tab_proc.text
                assert "chk-deep-cast-anchoring" in tab_proc.text
                assert "cast-filter-list" in tab_proc.text
                assert "btn-cast-select-all" in tab_proc.text
                assert "btn-cast-clear-all" in tab_proc.text
                assert "selected_voice_bank_ids" in tab_proc.text
                assert "deep_cast_anchoring" in tab_proc.text
                index_html = client.get("/").text
                assert "Локальный студийный конвейер" not in index_html
                assert "inp-min-speakers" in tab_proc.text
                assert "inp-max-speakers" in tab_proc.text
                assert "applyJobToForm" in tab_proc.text
                assert "btn-open-review" in tab_proc.text
                assert "Редактор реплик" in tab_proc.text
                assert "chk-mix-orig-vocals" in tab_proc.text
                assert "mix_orig_vocals" in tab_proc.text
                for marker in (
                    "quality-preset-switch",
                    "preset-fast",
                    "preset-balanced",
                    "preset-cinema",
                    "preset-custom-badge",
                    "quality_preset",
                    "audio_cleanup_mode",
                ):
                    assert marker in tab_proc.text
                review_js = client.get("/js/review_editor.js")
                for marker in (
                    "audio_clip",
                    "Сохранить и переозвучить (S04b → S06)",
                    "Применить ко всем репликам этого спикера",
                    "btn-review-save-resume",
                ):
                    assert marker in review_js.text
                tab_models = client.get("/js/tab_models.js")
                assert "btn-preset-local-8gb" in tab_models.text
                assert "btn-preset-server-40gb" in tab_models.text
                assert "btn-preset-server-80gb" in tab_models.text
                assert "btn-preset-hybrid-gemini4" in tab_models.text
                assert "sel-vram-policy" in tab_models.text
                for marker in (
                    "btn-env-windows-native",
                    "btn-env-docker-host-ollama",
                    "btn-env-docker-embedded-ollama",
                    "btn-env-cloud-api",
                    "btn-refresh-ollama-tags",
                    "api/v1/models/presets",
                    "api/v1/models/ollama-tags",
                    "onCommit",
                    "highlightDetectedEnvButton",
                ):
                    assert marker in tab_models.text
                tab_voices = client.get("/js/tab_voices.js")
                for marker in (
                    "Лицо + EN-голос + RU-референс",
                    "Лицо + RU-референс",
                    "EN-голос + RU-референс",
                    "Только RU-референс",
                    "+ Фото",
                    "+ EN-голос",
                    "vb-enrich-dialog",
                    "vb-face-files",
                    "vb-en-file",
                    "/embeddings",
                ):
                    assert marker in tab_voices.text
