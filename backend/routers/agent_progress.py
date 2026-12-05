"""
Agent Activity / Progress Streaming
====================================

Lets the laptop agent (wisdom_agent.py) push live progress updates while it
runs long autonomous tasks (build_from_source / deploy_project), and lets the
frontend subscribe to those updates in real time via Server-Sent Events (SSE).

Flow:
  1. Frontend starts a task with a `run_id` (e.g. a UUID it generates).
  2. Frontend opens GET /agent/progress/stream/{run_id} (SSE) to watch live.
  3. wisdom_agent.py, while executing, POSTs each progress line to
     POST /agent/progress with {run_id, message}.
  4. This router fans those messages out to any connected SSE listeners
     for that run_id, and also keeps a short history so a late-connecting
     frontend can catch up.

In-memory only — fine for a single-user personal assistant. If multiple
laptops/agents are ever used concurrently, run_id namespacing already keeps
them separate.
"""

from __future__ import annotations

import asyncio
import functools
import os
import time
from collections import deque
from typing import Any, Deque, Dict

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from backend.agent_client import AgentConfigError, AgentSecurityError, post_to_device_agent
from backend.dependencies import require_api_auth
from backend.routers.admin import clear_agent_url, get_registered_agent_url
from security.auth import verify_shared_secret

router = APIRouter(prefix="/agent", tags=["agent-progress"])

# ── In-memory state ──────────────────────────────────────────────────────
_MAX_HISTORY = 500          # lines kept per run for late-joining clients
_RUN_HISTORY: Dict[str, Deque[dict]] = {}
_RUN_SUBSCRIBERS: Dict[str, list[asyncio.Queue]] = {}
_RUN_STATUS: Dict[str, str] = {}   # "running" | "done" | "error"


class ProgressMessage(BaseModel):
    run_id: str
    message: str
    step: str | None = None       # short machine-readable step name, optional
    status: str | None = None     # "running" | "done" | "error" — updates run status


class AgentActionRequest(BaseModel):
    action: str = Field(..., min_length=1, max_length=128)
    params: dict[str, Any] = Field(default_factory=dict)
    device: str = Field(default="laptop", max_length=32)


@router.post("/action")
async def proxy_agent_action(
    req: AgentActionRequest,
    _caller: str = Depends(require_api_auth),
) -> dict:
    """
    Proxy direct UI device actions to the registered wisdom_agent.py /action endpoint.
    Requires API key auth on the caller side and validates WISDOM_AGENT_SECRET +
    SSRF/DNS pinning on the outbound agent connection.
    """
    agent_url = get_registered_agent_url()
    loop = asyncio.get_running_loop()
    try:
        resp = await loop.run_in_executor(
            None,
            functools.partial(
                post_to_device_agent,
                agent_url,
                "/action",
                {"action": req.action, "params": req.params, "device": req.device},
                timeout_sec=45.0,
            ),
        )
    except AgentConfigError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except AgentSecurityError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Device agent timed out")
    except Exception:
        raise HTTPException(status_code=502, detail="Device agent unavailable or returned an error")

    if resp.status_code == 404:
        clear_agent_url()
        raise HTTPException(status_code=502, detail="Device agent endpoint not found (404)")
    if resp.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Device agent returned HTTP {resp.status_code}")

    try:
        return resp.json()
    except Exception:
        raise HTTPException(status_code=502, detail="Invalid JSON response from device agent")


def _verify_agent_secret(x_agent_secret: str | None):
    """Reuse the same shared secret the laptop agent authenticates with (constant-time, fail-closed)."""
    ok, err = verify_shared_secret(x_agent_secret, "WISDOM_AGENT_SECRET", min_length=8)
    if not ok:
        status = 503 if "not configured" in err or "placeholder" in err else 401
        raise HTTPException(status_code=status, detail=err)


@router.post("/progress")
async def post_progress(msg: ProgressMessage, x_agent_secret: str | None = Header(None)):
    """Called by wisdom_agent.py for every line of progress during a run."""
    _verify_agent_secret(x_agent_secret)

    entry = {
        "message": msg.message,
        "step": msg.step,
        "timestamp": time.time(),
    }

    history = _RUN_HISTORY.setdefault(msg.run_id, deque(maxlen=_MAX_HISTORY))
    history.append(entry)

    if msg.status:
        _RUN_STATUS[msg.run_id] = msg.status

    for q in _RUN_SUBSCRIBERS.get(msg.run_id, []):
        # Drop if a subscriber's queue is full/backed up rather than blocking the agent
        try:
            q.put_nowait(entry)
        except asyncio.QueueFull:
            pass

    return {"ok": True}


@router.get("/progress/status/{run_id}")
async def get_status(run_id: str, _caller: str = Depends(require_api_auth)):
    return {
        "run_id": run_id,
        "status": _RUN_STATUS.get(run_id, "unknown"),
        "lines": len(_RUN_HISTORY.get(run_id, [])),
    }


@router.get("/progress/stream/{run_id}")
async def stream_progress(run_id: str, _caller: str = Depends(require_api_auth)):
    """
    SSE stream of live progress for a run. Sends history first (so a
    late-connecting frontend catches up), then streams new lines as they
    arrive. Closes automatically once status becomes 'done' or 'error'
    and no new lines have arrived for a short grace period.
    """

    async def event_generator():
        queue: asyncio.Queue = asyncio.Queue(maxsize=1000)
        _RUN_SUBSCRIBERS.setdefault(run_id, []).append(queue)

        try:
            # 1. Replay history
            for entry in list(_RUN_HISTORY.get(run_id, [])):
                yield _sse(entry)

            # If already finished and no live subscribers needed, send final event and stop
            if _RUN_STATUS.get(run_id) in ("done", "error"):
                yield _sse({"message": f"[run {_RUN_STATUS[run_id]}]", "step": "_final"})
                return

            # 2. Stream live updates
            idle_seconds = 0
            while True:
                try:
                    entry = await asyncio.wait_for(queue.get(), timeout=15)
                    idle_seconds = 0
                    yield _sse(entry)
                    if entry.get("step") == "_final":
                        break
                except asyncio.TimeoutError:
                    idle_seconds += 15
                    status = _RUN_STATUS.get(run_id)
                    if status in ("done", "error"):
                        yield _sse({"message": f"[run {status}]", "step": "_final"})
                        break
                    if idle_seconds >= 300:
                        # 5 min of total silence — avoid hanging connections forever
                        yield _sse({"message": "[stream idle, closing]", "step": "_final"})
                        break
                    # heartbeat comment to keep proxies/connections alive
                    yield ": heartbeat\n\n"
        finally:
            subs = _RUN_SUBSCRIBERS.get(run_id, [])
            if queue in subs:
                subs.remove(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable proxy buffering (nginx etc.)
            "Connection": "keep-alive",
        },
    )


def _sse(entry: dict) -> str:
    import json
    return f"data: {json.dumps(entry)}\n\n"
