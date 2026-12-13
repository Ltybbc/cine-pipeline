"""Optional authentication for `/api/v1/*` (Bearer token, Basic Auth, HttpOnly cookie)."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import secrets as py_secrets
import time
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel

from cine_pipeline.config import AppSettings
from cine_pipeline.secrets_store import SecretsStore

SESSION_COOKIE_NAME = "cine_session"
SESSION_TTL_SEC = 24 * 60 * 60


class AuthLoginRequest(BaseModel):
    """Credentials payload for `/api/v1/auth/login`."""

    password: str | None = None
    token: str | None = None


class AuthManager:
    """Evaluates optional Bearer, query-token, Basic Auth, and signed cookie sessions."""

    def __init__(self, settings: AppSettings, secrets: SecretsStore) -> None:
        self._settings = settings
        self._secrets = secrets
        self._instance_key = py_secrets.token_bytes(32)

    @property
    def api_token(self) -> str | None:
        if self._settings.cine_api_token is not None:
            raw = self._settings.cine_api_token.get_secret_value().strip()
            if raw:
                return raw
        return self._secrets.get("CINE_API_TOKEN")

    @property
    def ui_password(self) -> str | None:
        if self._settings.cine_ui_password is not None:
            raw = self._settings.cine_ui_password.get_secret_value().strip()
            if raw:
                return raw
        return self._secrets.get("CINE_UI_PASSWORD")

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_token or self.ui_password)

    def _signing_key(self) -> bytes:
        material = f"{self.api_token or ''}:{self.ui_password or ''}".encode()
        return hashlib.sha256(self._instance_key + material).digest()

    def create_session_cookie(self) -> str:
        exp = int(time.time()) + SESSION_TTL_SEC
        nonce = py_secrets.token_hex(8)
        payload = f"{exp}.{nonce}"
        sig = hmac.new(self._signing_key(), payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{payload}.{sig}"

    def verify_session_cookie(self, cookie_val: str | None) -> bool:
        if not cookie_val:
            return False
        parts = cookie_val.split(".")
        if len(parts) != 3:
            return False
        exp_str, nonce, sig = parts
        if not exp_str.isdigit() or not nonce or not sig:
            return False
        if int(exp_str) < int(time.time()):
            return False
        payload = f"{exp_str}.{nonce}"
        expected = hmac.new(
            self._signing_key(), payload.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        return hmac.compare_digest(sig, expected)

    def _matches_token(self, candidate: str | None) -> bool:
        token = self.api_token
        if not token or not candidate:
            return False
        return hmac.compare_digest(candidate, token)

    def _matches_password(self, candidate: str | None) -> bool:
        password = self.ui_password
        if not password or candidate is None:
            return False
        return hmac.compare_digest(candidate, password)

    def _check_basic_header(self, auth_header: str) -> bool:
        encoded = auth_header[6:].strip()
        if not encoded:
            return False
        try:
            decoded = base64.b64decode(encoded, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            return False
        if ":" not in decoded:
            return False
        _user, password = decoded.split(":", 1)
        return self._matches_password(password)

    def is_authenticated(self, request: Request) -> bool:
        if not self.auth_enabled:
            return True

        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            if self._matches_token(auth_header[7:].strip()):
                return True
        elif auth_header.startswith("Basic ") and self._check_basic_header(auth_header):
            return True

        query_token = request.query_params.get("token")
        if self._matches_token(query_token):
            return True

        session_cookie = request.cookies.get(SESSION_COOKIE_NAME)
        return self.verify_session_cookie(session_cookie)


def get_auth_manager(request: Request) -> AuthManager:
    """Resolve the active `AuthManager` from FastAPI app state."""
    manager = getattr(request.app.state, "auth_manager", None)
    if not isinstance(manager, AuthManager):
        raise RuntimeError("AuthManager is not initialized on app.state")
    return manager


def require_auth(
    request: Request,
    auth_manager: Annotated[AuthManager, Depends(get_auth_manager)],
) -> None:
    """Enforce optional Bearer, Basic, query-token, or session cookie auth."""
    if not auth_manager.is_authenticated(request):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Bearer"},
        )


router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/status")
def auth_status(
    request: Request,
    auth_manager: Annotated[AuthManager, Depends(get_auth_manager)],
) -> dict[str, bool]:
    """Return whether authentication is enabled and whether the caller is authenticated."""
    return {
        "auth_enabled": auth_manager.auth_enabled,
        "authenticated": auth_manager.is_authenticated(request),
        "password_enabled": auth_manager.ui_password is not None,
        "token_enabled": auth_manager.api_token is not None,
    }


@router.post("/login")
def auth_login(
    payload: AuthLoginRequest,
    response: Response,
    auth_manager: Annotated[AuthManager, Depends(get_auth_manager)],
) -> dict[str, bool]:
    """Verify UI password or API token and issue an HttpOnly session cookie."""
    if not auth_manager.auth_enabled:
        return {"authenticated": True, "auth_enabled": False}

    valid = (
        payload.password is not None and auth_manager._matches_password(payload.password)
    ) or (payload.token is not None and auth_manager._matches_token(payload.token))

    if not valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )

    cookie_val = auth_manager.create_session_cookie()
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=cookie_val,
        max_age=SESSION_TTL_SEC,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return {"authenticated": True, "auth_enabled": True}


@router.post("/logout")
def auth_logout(response: Response) -> dict[str, bool]:
    """Clear the HttpOnly session cookie."""
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"authenticated": False}
