"""SENTIENT AI v2 — Admin Router"""
import os
from fastapi import APIRouter, Request, HTTPException
from monitoring.logger import get_logger

logger = get_logger("sentient.router.admin")
router = APIRouter()

# ── In-memory device agent URL (updated by wisdom_agent.py on startup) ────────
_device_agent_url: str = ""

def get_registered_agent_url() -> str:
    """Return runtime-registered URL first, fall back to env var."""
    return _device_agent_url or os.getenv("DEVICE_AGENT_URL", "")

@router.post("/agent-register")
async def agent_register(request: Request) -> dict:
    """
    Called by wisdom_agent.py on startup to register its ngrok URL.
    No Render redeploy needed — URL is stored in memory instantly.
    Protected by WISDOM_AGENT_SECRET.
    """
    global _device_agent_url
    body = await request.json()
    secret = body.get("secret", "")
    url    = body.get("url", "").strip().rstrip("/")
    expected = os.getenv("WISDOM_AGENT_SECRET", "wisdom-secret-change-me")
    if secret != expected:
        raise HTTPException(403, "Invalid secret")
    if not url.startswith("http"):
        raise HTTPException(400, "Invalid URL")
    _device_agent_url = url
    logger.info(f"Device agent registered: {url}")
    return {"status": "ok", "url": url}

@router.get("/agent-status")
async def agent_status(secret: str = "") -> dict:
    if secret != os.getenv("ADMIN_SECRET", "change_me"): raise HTTPException(403, "Invalid secret")
    return {"device_agent_url": get_registered_agent_url(), "source": "runtime" if _device_agent_url else "env"}

@router.get("/stats")
async def stats(request: Request, secret: str = "") -> dict:
    if secret != os.getenv("ADMIN_SECRET", "change_me"): raise HTTPException(403, "Invalid secret")
    p = request.app.state.pipeline
    return {"ai_stats": p.get_ai_stats(), "groq": p.groq.get_token_usage(),
            "rate_limiter": p.rate_limiter.get_status("admin")}

@router.post("/ban/{user_id}")
async def ban(user_id: str, secret: str = "") -> dict:
    from backend.config import cfg
    if secret != os.getenv("ADMIN_SECRET", "change_me"): raise HTTPException(403, "Invalid secret")
    cfg.security.banned_users.append(user_id)
    logger.warning(f"User banned: {user_id}")
    return {"status": "ok", "banned": user_id}

@router.get("/kb/search")
async def kb_search(request: Request, topic: str, secret: str = "") -> dict:
    """Search the knowledge base directly — for debugging."""
    if secret != os.getenv("ADMIN_SECRET", "change_me"): raise HTTPException(403, "Invalid secret")
    p     = request.app.state.pipeline
    facts = p.kb.get_about(topic)
    return {"topic": topic, "facts": [str(f) for f in facts[:20]], "count": len(facts)}
