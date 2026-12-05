"""SENTIENT AI v2 — Health & Browser Session Auth Router"""
import os
import time
from typing import Optional
from fastapi import APIRouter, Body, Cookie, Depends, Header, HTTPException, Request, Response
from backend.config import cfg
from backend.dependencies import require_api_auth
from backend.providers.openai_compat_service import _rate_limiter, authenticate_api_request, get_configured_api_keys
from backend.routers.admin import get_registered_agent_url
from monitoring.logger import metrics
from security.auth import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    create_session_token,
    verify_cookie_csrf,
    verify_session_token,
    verify_shared_secret,
)

router     = APIRouter()
_start     = time.time()

@router.api_route("/health", methods=["GET","HEAD"])
async def health() -> dict:
    """Public readiness probe — strictly free of secrets, internals, and stack traces."""
    compute_nodes_active = 0
    try:
        from backend.providers.node_registry import get_node_registry
        compute_nodes_active = len(get_node_registry().list_active_nodes())
    except Exception:
        pass

    return {
        "status":               "online" if cfg.app.active else "maintenance",
        "version":              cfg.app.version,
        "active":               cfg.app.active,
        "uptime_seconds":       int(time.time() - _start),
        "agent_connected":      bool(get_registered_agent_url()),
        "compute_nodes_active": compute_nodes_active,
    }

@router.get("/providers")
async def provider_status(request: Request, _caller: str = Depends(require_api_auth)) -> dict:
    """Show status of all AI providers (authenticated)."""
    return {"providers": request.app.state.pipeline.router.get_status()}

@router.get("/metrics")
async def get_metrics(_caller: str = Depends(require_api_auth)) -> dict:
    """Show operational metrics counters (authenticated)."""
    return {"metrics": metrics.get_all()}

@router.post("/kill")
async def kill(secret: str = "", x_kill_secret: Optional[str] = Header(None)) -> dict:
    if secret and not x_kill_secret and cfg.app.environment == "production":
        raise HTTPException(403, "Pass X-Kill-Secret header instead of query parameter in production")
    ok, err = verify_shared_secret(x_kill_secret or secret, "KILL_SECRET", min_length=8)
    if not ok:
        status = 503 if "not configured" in err or "placeholder" in err else 403
        raise HTTPException(status, err)
    cfg.app.active = False
    return {"status": "offline"}

@router.post("/restore")
async def restore(secret: str = "", x_kill_secret: Optional[str] = Header(None)) -> dict:
    if secret and not x_kill_secret and cfg.app.environment == "production":
        raise HTTPException(403, "Pass X-Kill-Secret header instead of query parameter in production")
    ok, err = verify_shared_secret(x_kill_secret or secret, "KILL_SECRET", min_length=8)
    if not ok:
        status = 503 if "not configured" in err or "placeholder" in err else 403
        raise HTTPException(status, err)
    cfg.app.active = True
    return {"status": "online"}


def _is_https_request(request: Request) -> bool:
    proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    return proto == "https" or request.url.scheme == "https"


@router.post("/auth/session")
async def create_browser_session(
    request: Request,
    response: Response,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    payload: Optional[dict] = Body(None),
) -> dict:
    """
    Exchange a valid WISDOM API key for a stateless signed HttpOnly session cookie
    so the browser UI does not need to store API keys in localStorage.
    """
    client_host = request.client.host if request.client else "unknown"
    if not _rate_limiter.allow(f"auth_session:{client_host}"):
        raise HTTPException(429, "Too many authentication attempts. Please wait.")

    body_key = ""
    if isinstance(payload, dict) and isinstance(payload.get("api_key"), str):
        body_key = payload["api_key"].strip()

    ok, status, err, caller_id = authenticate_api_request(
        authorization,
        x_api_key or (body_key or None),
        allow_session_cookie=False,
        env_var="REQUIRE_API_KEY",
    )
    if not ok:
        raise HTTPException(status, err)

    allowed_keys = get_configured_api_keys()
    if allowed_keys:
        sess_token = create_session_token(caller_id, allowed_keys, ttl_seconds=SESSION_TTL_SECONDS)
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=sess_token,
            max_age=SESSION_TTL_SECONDS,
            httponly=True,
            samesite="lax",
            secure=_is_https_request(request),
            path="/",
        )
    return {
        "authenticated": True,
        "caller": caller_id,
        "cookie_mode": bool(allowed_keys),
        "expires_in": SESSION_TTL_SECONDS,
    }


@router.get("/auth/session")
async def get_browser_session(
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    wisdom_session: Optional[str] = Cookie(None, alias=SESSION_COOKIE_NAME),
) -> dict:
    """Check whether the current browser session or header credentials are authenticated."""
    require_auth = os.getenv(
        "REQUIRE_API_KEY",
        "true" if cfg.security.require_api_key else "false",
    ).strip().lower() in ("true", "1", "yes")
    allowed_keys = get_configured_api_keys()

    cookie_val = wisdom_session if isinstance(wisdom_session, str) else None
    ok, _status, _err, caller_id = authenticate_api_request(
        authorization,
        x_api_key,
        session_cookie=cookie_val,
        allow_session_cookie=True,
        env_var="REQUIRE_API_KEY",
    )
    has_cookie = bool(cookie_val and allowed_keys and verify_session_token(cookie_val, allowed_keys)[0])
    return {
        "authenticated": ok,
        "requires_auth": require_auth,
        "configured": bool(allowed_keys) or not require_auth,
        "cookie_active": has_cookie,
        "caller": caller_id if ok else None,
    }


@router.post("/auth/logout")
async def logout_browser_session(
    request: Request,
    response: Response,
    wisdom_session: Optional[str] = Cookie(None, alias=SESSION_COOKIE_NAME),
) -> dict:
    """Clear the HttpOnly browser session cookie (CSRF-checked when cookie is present)."""
    if isinstance(wisdom_session, str) and wisdom_session:
        csrf_ok, csrf_err = verify_cookie_csrf(
            request.method,
            request.headers,
            url_scheme=request.url.scheme,
            url_netloc=request.url.netloc,
            allowed_origins=cfg.app.cors_origins,
        )
        if not csrf_ok:
            raise HTTPException(403, csrf_err)
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        samesite="lax",
        secure=_is_https_request(request),
    )
    return {"authenticated": False, "status": "logged_out"}
