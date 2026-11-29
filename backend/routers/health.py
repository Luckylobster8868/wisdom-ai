"""SENTIENT AI v2 — Health Router"""
import hmac
import os
import time
from fastapi import APIRouter, Header, Query, Request, HTTPException
from backend.models.schemas import HealthResponse
from backend.config import cfg
from monitoring.logger import metrics

router     = APIRouter()
_start     = time.time()

@router.api_route("/health", methods=["GET","HEAD"])
async def health(request: Request) -> dict:
    from backend.routers.admin import get_registered_agent_url

    p = request.app.state.pipeline
    ai_stats = p.get_ai_stats()
    agent_connected = bool(get_registered_agent_url())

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

    # ── Self-verifying build check ──────────────────────────────────────
    # Instead of a hardcoded version string (which itself could be stale
    # or forgotten in a commit), this INSPECTS the actual running code for
    # specific markers from recent fixes — a definitive way to answer
    # "is my fix actually live on Render" with one curl instead of
    # another round of guessing from screenshots/logs. Each entry is
    # True only if the exact fix is present in the deployed source.
    build_check = {}
    try:
        import inspect as _inspect
        _reasoning_src = _inspect.getsource(p._stream_reasoning)
        build_check["stream_reasoning_hard_deadline"] = "DEADLINE_SECONDS" in _reasoning_src
        build_check["stream_reasoning_watchdog_thread"] = "_worker" in _reasoning_src and "daemon=True" in _reasoning_src
    except Exception as e:
        build_check["stream_reasoning_check_error"] = str(e)
    try:
        import backend.groq_client as _gc
        build_check["groq_generate_stream_exists"] = hasattr(_gc.GroqClient, "generate_stream")
    except Exception as e:
        build_check["groq_client_check_error"] = str(e)
    try:
        import inspect as _inspect
        import backend.routers.stream as _stream_mod
        _stream_src = _inspect.getsource(_stream_mod.stream_chat)
        build_check["stream_code_gen_heartbeat"] = "heartbeat_n" in _stream_src
        _with_hb_src = _inspect.getsource(_stream_mod._with_heartbeat)
        build_check["stream_conversational_heartbeat"] = "_with_heartbeat" in _stream_src
    except Exception as e:
        build_check["stream_heartbeat_check_error"] = str(e)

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
        "build_check":     build_check,
    }

@router.get("/providers")
async def provider_status(request: Request) -> dict:
    """Show status of all AI providers — which are available and rate limits."""
    return {"providers": request.app.state.pipeline.router.get_status()}

@router.get("/metrics")
async def get_metrics() -> dict:
    return {"metrics": metrics.get_all()}

def _require_kill_secret(supplied: str) -> None:
    expected = os.getenv("KILL_SECRET", "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Kill/restore control is disabled: KILL_SECRET is not configured.",
        )
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=403, detail="Invalid secret")


@router.post("/kill")
async def kill(
    secret: str = Query(default=""),
    x_kill_secret: str = Header(default="", alias="X-Kill-Secret"),
) -> dict:
    _require_kill_secret(x_kill_secret or secret)
    cfg.app.active = False
    return {"status": "offline"}


@router.post("/restore")
async def restore(
    secret: str = Query(default=""),
    x_kill_secret: str = Header(default="", alias="X-Kill-Secret"),
) -> dict:
    _require_kill_secret(x_kill_secret or secret)
    cfg.app.active = True
    return {"status": "online"}
