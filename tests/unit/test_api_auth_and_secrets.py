"""Unit tests for API authentication (Bearer, Basic, cookie session) and masked secrets."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cine_pipeline.api import create_app
from cine_pipeline.config import AppSettings


def _make_settings(
    tmp_path: Path,
    *,
    api_token: str | None = None,
    ui_password: str | None = None,
) -> AppSettings:
    return AppSettings(
        _env_file=None,  # type: ignore[call-arg]
        work_dir=tmp_path / "work",
        models_dir=tmp_path / "models",
        voice_bank_dir=tmp_path / "voice_bank",
        cine_api_token=api_token,  # type: ignore[arg-type]
        cine_ui_password=ui_password,  # type: ignore[arg-type]
    )


def test_open_local_mode_when_no_auth_configured(tmp_path: Path) -> None:
    app = create_app(settings=_make_settings(tmp_path))
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        status_resp = client.get("/api/v1/auth/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["auth_enabled"] is False
        assert status_resp.json()["authenticated"] is True
        assert client.get("/api/v1/jobs").status_code == 200


def test_bearer_token_and_secrets_never_expose_raw_values(tmp_path: Path) -> None:
    token_val = "super_secret_bearer_token_98765"
    secret_val = "sk-raw-openai-key-must-never-leak-12345"
    app = create_app(settings=_make_settings(tmp_path, api_token=token_val))

    with TestClient(app) as client:
        # /healthz is always open
        assert client.get("/healthz").status_code == 200

        # Protected endpoints reject without token
        assert client.get("/api/v1/jobs").status_code == 401
        assert client.get("/api/v1/secrets").status_code == 401

        # Bearer header grants access
        headers = {"Authorization": f"Bearer {token_val}"}
        put_resp = client.put(
            "/api/v1/secrets/OPENAI_API_KEY",
            json={"value": secret_val},
            headers=headers,
        )
        assert put_resp.status_code == 200
        assert secret_val not in put_resp.text
        assert put_resp.json()["secret"]["source"] == "file"

        get_resp = client.get("/api/v1/secrets", headers=headers)
        assert get_resp.status_code == 200
        assert secret_val not in get_resp.text
        assert token_val not in get_resp.text
        masked = get_resp.json()["secrets"]["OPENAI_API_KEY"]["masked"]
        assert masked is not None
        assert "****" in masked

        # Query token works for EventSource/SSE & audio
        assert client.get(f"/api/v1/jobs?token={token_val}").status_code == 200

        # Delete secret
        del_resp = client.delete("/api/v1/secrets/OPENAI_API_KEY", headers=headers)
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True


def test_ui_password_basic_auth_and_cookie_session_flow(tmp_path: Path) -> None:
    ui_pass = "studio_pass_2026"
    app = create_app(settings=_make_settings(tmp_path, ui_password=ui_pass))

    with TestClient(app) as client:
        assert client.get("/api/v1/jobs").status_code == 401

        # Wrong login -> 401
        bad_login = client.post("/api/v1/auth/login", json={"password": "wrong"})
        assert bad_login.status_code == 401

        # Basic Auth header -> 200
        basic_creds = base64.b64encode(f"studio:{ui_pass}".encode()).decode("ascii")
        assert (
            client.get(
                "/api/v1/jobs",
                headers={"Authorization": f"Basic {basic_creds}"},
            ).status_code
            == 200
        )

        # Cookie session login -> 200, then logout -> 401
        login_resp = client.post("/api/v1/auth/login", json={"password": ui_pass})
        assert login_resp.status_code == 200
        assert "cine_session" in login_resp.cookies
        assert client.get("/api/v1/jobs").status_code == 200

        logout_resp = client.post("/api/v1/auth/logout")
        assert logout_resp.status_code == 200
        assert client.get("/api/v1/jobs").status_code == 401


def test_secrets_endpoint_reflects_dotenv_hf_token_masked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    raw_hf = "hf_dotenv_token_secret_123456"
    settings = AppSettings(
        _env_file=None,  # type: ignore[call-arg]
        work_dir=tmp_path / "work",
        models_dir=tmp_path / "models",
        voice_bank_dir=tmp_path / "voice_bank",
        hf_token=raw_hf,  # type: ignore[arg-type]
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        secrets_resp = client.get("/api/v1/secrets")
        assert secrets_resp.status_code == 200
        assert raw_hf not in secrets_resp.text
        hf_info = secrets_resp.json()["secrets"]["HF_TOKEN"]
        assert hf_info["source"] == "env"
        assert hf_info["masked"] is not None
        assert "****" in hf_info["masked"]

        doc_resp = client.get("/api/v1/system/doctor")
        assert doc_resp.status_code == 200
        assert doc_resp.json()["checks"]["hf_token"]["status"] == "OK"
