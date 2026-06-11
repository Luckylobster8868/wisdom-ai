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

def clear_agent_url() -> None:
    """Wipe the in-memory agent URL (called when the agent returns 404/offline)."""
    global _device_agent_url
    _device_agent_url = ""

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


@router.post("/vision_task")
async def vision_task(request: Request) -> dict:
    """
    Drive a multi-turn see→think→act loop on the connected device agent.
    POST body: {"goal": "click the first YouTube result", "max_steps": 5}
    Proxies to /vision_act on the laptop agent.
    """
    import httpx as _httpx
    body         = await request.json()
    goal         = body.get("goal", "")
    max_steps    = int(body.get("max_steps", 5))
    agent_url    = get_registered_agent_url()
    agent_secret = os.getenv("WISDOM_AGENT_SECRET", "wisdom-secret-change-me")

    if not goal:
        raise HTTPException(400, "goal is required")
    if not agent_url:
        raise HTTPException(503, "Device agent not connected — run wisdom_agent.py on your laptop")

    try:
        resp = _httpx.post(
            f"{agent_url}/vision_act",
            json={"goal": goal, "max_steps": max_steps},
            headers={"x-secret": agent_secret, "Content-Type": "application/json"},
            timeout=120,   # vision loop can take up to 2 min
        )
        resp.raise_for_status()
        return resp.json()
    except _httpx.TimeoutException:
        raise HTTPException(504, "Vision loop timed out on device agent")
    except Exception as e:
        raise HTTPException(502, f"Device agent error: {e}")
