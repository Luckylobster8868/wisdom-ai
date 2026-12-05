"""SENTIENT AI v2 — Admin Router"""
import asyncio
import functools
import os
from typing import Optional
import httpx as _httpx
from fastapi import APIRouter, Header, Request, HTTPException
from backend.agent_client import AgentConfigError, AgentSecurityError, post_to_device_agent
from backend.config import cfg
from monitoring.logger import get_logger
from security.auth import is_production, validate_remote_node_url, verify_shared_secret

logger = get_logger("sentient.router.admin")
router = APIRouter()

# ── In-memory device agent URL (updated by wisdom_agent.py on startup) ────────
_device_agent_url: str = ""

def get_registered_agent_url() -> str:
    """Return runtime-registered URL first, fall back to env var."""
    return _device_agent_url or os.getenv("DEVICE_AGENT_URL", "")

def clear_agent_url() -> None:
    """Wipe the in-memory agent URL (called when the agent returns 404/offline)."""
    global _device_agent_url
    _device_agent_url = ""

def _require_admin(secret: str = "", x_admin_secret: Optional[str] = None) -> None:
    if secret and not x_admin_secret and is_production():
        raise HTTPException(403, "Pass X-Admin-Secret header instead of query parameter in production")
    provided = x_admin_secret or secret
    ok, err = verify_shared_secret(provided, "ADMIN_SECRET", min_length=8)
    if not ok:
        status = 503 if "not configured" in err or "placeholder" in err else 403
        raise HTTPException(status, err)

@router.post("/agent-register")
async def agent_register(request: Request) -> dict:
    """
    Called by wisdom_agent.py on startup to register its ngrok URL.
    No Render redeploy needed — URL is stored in memory instantly.
    Protected by WISDOM_AGENT_SECRET.
    """
    global _device_agent_url
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Invalid JSON payload")
    if not isinstance(body, dict):
        raise HTTPException(400, "JSON object body required")
    secret = request.headers.get("x-agent-secret") or (body.get("secret", "") if isinstance(body.get("secret"), str) else "")
    url    = str(body.get("url", "")).strip().rstrip("/")
    ok, err = verify_shared_secret(secret, "WISDOM_AGENT_SECRET", min_length=8)
    if not ok:
        status = 503 if "not configured" in err or "placeholder" in err else 403
        raise HTTPException(status, err)
    allow_http = os.getenv(
        "ALLOW_INSECURE_NODE_HTTP",
        "true" if cfg.nodes.allow_insecure_http else "false",
    ).strip().lower() in ("true", "1", "yes")
    url_ok, clean_or_err = validate_remote_node_url(
        url, allow_insecure_http=allow_http,
    )
    if not url_ok:
        raise HTTPException(400, f"Invalid agent URL: {clean_or_err}")
    _device_agent_url = clean_or_err
    logger.info("Device agent registered", extra={"url": clean_or_err})
    return {"status": "ok", "url": clean_or_err}

@router.get("/agent-status")
async def agent_status(secret: str = "", x_admin_secret: Optional[str] = Header(None)) -> dict:
    _require_admin(secret, x_admin_secret)
    return {"device_agent_url": get_registered_agent_url(), "source": "runtime" if _device_agent_url else "env"}

@router.get("/stats")
async def stats(request: Request, secret: str = "", x_admin_secret: Optional[str] = Header(None)) -> dict:
    _require_admin(secret, x_admin_secret)
    p = request.app.state.pipeline
    return {"ai_stats": p.get_ai_stats(), "groq": p.groq.get_token_usage(),
            "rate_limiter": p.rate_limiter.get_status("admin")}

@router.post("/ban/{user_id}")
async def ban(user_id: str, secret: str = "", x_admin_secret: Optional[str] = Header(None)) -> dict:
    _require_admin(secret, x_admin_secret)
    cfg.security.banned_users.append(user_id)
    logger.warning(f"User banned: {user_id}")
    return {"status": "ok", "banned": user_id}

@router.get("/kb/search")
async def kb_search(request: Request, topic: str, secret: str = "", x_admin_secret: Optional[str] = Header(None)) -> dict:
    """Search the knowledge base directly — for debugging."""
    _require_admin(secret, x_admin_secret)
    p     = request.app.state.pipeline
    facts = p.kb.get_about(topic)
    return {"topic": topic, "facts": [str(f) for f in facts[:20]], "count": len(facts)}


@router.post("/vision_task")
async def vision_task(request: Request, secret: str = "", x_admin_secret: Optional[str] = Header(None)) -> dict:
    """
    Drive a multi-turn see→think→act loop on the connected device agent.
    POST body: {"goal": "click the first YouTube result", "max_steps": 5}
    Proxies to /vision_act on the laptop agent.
    """
    _require_admin(secret, x_admin_secret)
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Invalid JSON payload")
    if not isinstance(body, dict):
        raise HTTPException(400, "JSON object body required")
    goal = str(body.get("goal", "")).strip()
    try:
        max_steps = max(1, min(20, int(body.get("max_steps", 5))))
    except (TypeError, ValueError):
        raise HTTPException(400, "max_steps must be an integer between 1 and 20")
    agent_url    = get_registered_agent_url()

    if not goal:
        raise HTTPException(400, "goal is required")

    loop = asyncio.get_running_loop()
    try:
        resp = await loop.run_in_executor(
            None,
            functools.partial(
                post_to_device_agent,
                agent_url,
                "/vision_act",
                {"goal": goal, "max_steps": max_steps},
                timeout_sec=120.0,
            ),
        )
        resp.raise_for_status()
        return resp.json()
    except AgentConfigError as e:
        raise HTTPException(503, str(e))
    except AgentSecurityError as e:
        raise HTTPException(502, str(e))
    except _httpx.TimeoutException:
        raise HTTPException(504, "Vision loop timed out on device agent")
    except Exception as e:
        logger.warning(f"Device agent vision_task error: {e}")
        raise HTTPException(502, "Device agent unavailable or returned an error")


@router.get("/nra-shadow")
async def nra_shadow_status(
    history_limit: int = 20,
    secret: str = "",
    x_admin_secret: Optional[str] = Header(None),
) -> dict:
    """Read-only diagnostics for opt-in NRA-X adaptive telemetry shadow mode."""
    _require_admin(secret, x_admin_secret)
    from backend.cognition.nra_adapter import get_nra_shadow_adapter

    return get_nra_shadow_adapter().get_status(history_limit=history_limit)
