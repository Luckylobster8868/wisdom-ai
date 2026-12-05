"""
WISDOM — Shared FastAPI Dependencies
====================================
Centralizes API key authentication for protected inference and utility routers.
"""

from __future__ import annotations

from typing import Optional

from fastapi import Cookie, Header, HTTPException, Request

from backend.config import cfg
from backend.providers.openai_compat_service import authenticate_api_request
from security.auth import SESSION_COOKIE_NAME, verify_cookie_csrf


def require_api_auth(
    request: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    wisdom_session: Optional[str] = Cookie(None, alias=SESSION_COOKIE_NAME),
) -> str:
    """
    Enforce Bearer / X-API-Key header or signed HttpOnly browser session cookie
    using API_KEYS whenever REQUIRE_API_KEY is enabled (fail-closed by default).
    """
    cookie_val = wisdom_session if isinstance(wisdom_session, str) else None
    ok, status, err, caller_id = authenticate_api_request(
        authorization,
        x_api_key,
        session_cookie=cookie_val,
        allow_session_cookie=True,
        env_var="REQUIRE_API_KEY",
    )
    if not ok:
        headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
        raise HTTPException(status_code=status, detail=err, headers=headers)
    if caller_id.startswith("sess:"):
        csrf_ok, csrf_err = verify_cookie_csrf(
            request.method,
            request.headers,
            url_scheme=request.url.scheme,
            url_netloc=request.url.netloc,
            allowed_origins=cfg.app.cors_origins,
        )
        if not csrf_ok:
            raise HTTPException(status_code=403, detail=csrf_err)
    return caller_id
