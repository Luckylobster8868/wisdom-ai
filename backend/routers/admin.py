"""WISDOM — protected administration and device-agent registration."""

import hmac
import os
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Header, HTTPException, Query, Request

from monitoring.logger import get_logger

logger = get_logger("wisdom.router.admin")
router = APIRouter()

_device_agent_url: str = ""


def _require_secret(
    supplied: str,
    env_name: str,
    *,
    missing_message: str,
) -> None:
    """Fail closed when a production secret is absent or does not match."""
    expected = os.getenv(env_name, "")
    if not expected:
        logger.error("Protected endpoint unavailable: %s is not configured", env_name)
        raise HTTPException(status_code=503, detail=missing_message)
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=403, detail="Invalid secret")


def _admin_secret(
    x_admin_secret: str = Header(default="", alias="X-Admin-Secret"),
    secret: str = Query(default=""),
) -> str:
    # Keep query support for existing clients; prefer the header to avoid
    # placing credentials in URLs, browser history, and access logs.
    return x_admin_secret or secret


def get_registered_agent_url() -> str:
    """Return runtime-registered URL first, then the configured fallback."""
    return _device_agent_url or os.getenv("DEVICE_AGENT_URL", "")


def clear_agent_url() -> None:
    """Clear the runtime-registered device URL."""
    global _device_agent_url
    _device_agent_url = ""


@router.post("/agent-register")
async def agent_register(request: Request) -> dict:
    """Register a device agent URL using the shared WISDOM_AGENT_SECRET."""
    global _device_agent_url
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON object required")

    _require_secret(
        str(body.get("secret", "")),
        "WISDOM_AGENT_SECRET",
        missing_message="Device-agent registration is not configured",
    )

    url = body.get("url", "")
    if not isinstance(url, str):
        raise HTTPException(status_code=400, detail="Invalid URL")
    url = url.strip().rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        raise HTTPException(status_code=400, detail="A valid HTTP(S) URL is required")

    _device_agent_url = url
    logger.info("Device agent registered", extra={"host": parsed.hostname})
    return {"status": "ok", "url": url}


@router.get("/agent-status")
async def agent_status(secret: str = Query(default=""), x_admin_secret: str = Header(default="", alias="X-Admin-Secret")) -> dict:
    _require_secret(
        x_admin_secret or secret,
        "ADMIN_SECRET",
        missing_message="Admin access is not configured",
    )
    return {
        "device_agent_url": get_registered_agent_url(),
        "source": "runtime" if _device_agent_url else "env",
    }


@router.get("/stats")
async def stats(
    request: Request,
    secret: str = Query(default=""),
    x_admin_secret: str = Header(default="", alias="X-Admin-Secret"),
) -> dict:
    _require_secret(x_admin_secret or secret, "ADMIN_SECRET", missing_message="Admin access is not configured")
    pipeline = request.app.state.pipeline
    return {
        "ai_stats": pipeline.get_ai_stats(),
        "groq": pipeline.groq.get_token_usage(),
        "rate_limiter": pipeline.rate_limiter.get_status("admin"),
    }


@router.post("/ban/{user_id}")
async def ban(
    user_id: str,
    secret: str = Query(default=""),
    x_admin_secret: str = Header(default="", alias="X-Admin-Secret"),
) -> dict:
    _require_secret(x_admin_secret or secret, "ADMIN_SECRET", missing_message="Admin access is not configured")
    from backend.config import cfg

    if user_id not in cfg.security.banned_users:
        cfg.security.banned_users.append(user_id)
    logger.warning("User banned", extra={"user_id": user_id})
    return {"status": "ok", "banned": user_id}


@router.get("/kb/search")
async def kb_search(
    request: Request,
    topic: str,
    secret: str = Query(default=""),
    x_admin_secret: str = Header(default="", alias="X-Admin-Secret"),
) -> dict:
    """Search the knowledge base directly — for debugging."""
    _require_secret(x_admin_secret or secret, "ADMIN_SECRET", missing_message="Admin access is not configured")
    pipeline = request.app.state.pipeline
    facts = pipeline.kb.get_about(topic)
    return {"topic": topic, "facts": [str(fact) for fact in facts[:20]], "count": len(facts)}


@router.post("/vision_task")
async def vision_task(
    request: Request,
    secret: str = Query(default=""),
    x_admin_secret: str = Header(default="", alias="X-Admin-Secret"),
) -> dict:
    """Run a bounded see→think→act task on the registered device agent."""
    _require_secret(x_admin_secret or secret, "ADMIN_SECRET", missing_message="Admin access is not configured")

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON object required")

    goal = body.get("goal", "")
    if not isinstance(goal, str) or not goal.strip():
        raise HTTPException(status_code=400, detail="goal is required")
    try:
        max_steps = int(body.get("max_steps", 5))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="max_steps must be an integer")
    if not 1 <= max_steps <= 10:
        raise HTTPException(status_code=400, detail="max_steps must be between 1 and 10")

    agent_url = get_registered_agent_url()
    if not agent_url:
        raise HTTPException(status_code=503, detail="Device agent not connected")

    agent_secret = os.getenv("WISDOM_AGENT_SECRET", "")
    if not agent_secret:
        raise HTTPException(status_code=503, detail="Device-agent authentication is not configured")

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                f"{agent_url}/vision_act",
                json={"goal": goal.strip(), "max_steps": max_steps},
                headers={"x-secret": agent_secret},
            )
            response.raise_for_status()
            return response.json()
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Vision loop timed out on device agent")
    except httpx.HTTPStatusError as exc:
        logger.warning("Device agent returned HTTP error", extra={"status": exc.response.status_code})
        raise HTTPException(status_code=502, detail="Device agent rejected the request")
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="Device agent is unavailable")
