"""SENTIENT AI v2 — Admin Router"""
import os
from fastapi import APIRouter, Request, HTTPException
from monitoring.logger import get_logger

logger = get_logger("sentient.router.admin")
router = APIRouter()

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
