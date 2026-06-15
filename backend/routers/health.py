"""SENTIENT AI v2 — Health Router"""
import time
from fastapi import APIRouter, Request, HTTPException
from backend.models.schemas import HealthResponse
from backend.config import cfg
from monitoring.logger import metrics

router     = APIRouter()
_start     = time.time()

@router.api_route("/health", methods=["GET","HEAD"])
async def health(request: Request) -> dict:
    import os as _os
    p = request.app.state.pipeline
    ai_stats = p.get_ai_stats()
    agent_connected = bool(_os.getenv("DEVICE_AGENT_URL", ""))

    cache_stats = {}
    try:
        cache_stats = p.smart_cache.stats()
    except Exception:
        pass

    quantum_status = {}
    try:
        quantum_status = p.deep_engine.quantum.backend_status()
    except Exception:
        pass

    return {
        "status":          "online" if cfg.app.active else "maintenance",
        "version":         cfg.app.version,
        "environment":     cfg.app.environment,
        "active":          cfg.app.active,
        "memory_docs":     ai_stats["episodic_memory"],
        "kb_facts":        ai_stats["knowledge_base"]["total_facts"],
        "uptime_seconds":  int(time.time() - _start),
        "agent_connected": agent_connected,
        "smart_cache":     cache_stats,
        "quantum":         quantum_status,
    }

@router.get("/providers")
async def provider_status(request: Request) -> dict:
    """Show status of all AI providers — which are available and rate limits."""
    return {"providers": request.app.state.pipeline.router.get_status()}

@router.get("/metrics")
async def get_metrics() -> dict:
    return {"metrics": metrics.get_all()}

@router.post("/kill")
async def kill(secret: str) -> dict:
    import os
    if secret != os.getenv("KILL_SECRET", "change_me"):
        raise HTTPException(403, "Invalid secret")
    cfg.app.active = False
    return {"status": "offline"}

@router.post("/restore")
async def restore(secret: str) -> dict:
    import os
    if secret != os.getenv("KILL_SECRET", "change_me"):
        raise HTTPException(403, "Invalid secret")
    cfg.app.active = True
    return {"status": "online"}
