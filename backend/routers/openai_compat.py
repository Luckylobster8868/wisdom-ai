"""
OpenAI-compatible /v1/chat/completions and /v1/models endpoints.

Routes standard OpenAI-format requests through WISDOM's single AIRouter
(own model, registered compute nodes, and external cloud providers) with:
  - Bearer / x-api-key authentication (fail-closed when API_KEYS is unset)
  - Per-key rate limiting and InputGuard / OutputGuard screening
  - Non-blocking thread-pool execution so the FastAPI event loop never stalls
  - Optional SSE streaming (`stream: true`) in OpenAI chunk format
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, Optional

from fastapi import APIRouter, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.config import cfg
from backend.providers.openai_compat_service import (
    authenticate_openai_request,
    build_prompt_from_messages,
    check_output_safety,
    check_request_limits,
    generate_non_blocking,
    resolve_task_type,
)
from backend.providers.router import get_router
from monitoring.logger import get_logger

logger = get_logger("wisdom.router.openai_compat")
router = APIRouter()


class OAIMessage(BaseModel):
    role: str
    content: Any


class OAIChatRequest(BaseModel):
    model: str = "wisdom-router"
    messages: list[OAIMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=0, ge=0, le=128_000)
    stream: bool = False


def _oai_error(message: str, err_type: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": err_type}},
        status_code=status_code,
    )


@router.post("/v1/chat/completions")
async def chat_completions(
    req: OAIChatRequest,
    request: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_wisdom_task_type: Optional[str] = Header(None),
):
    """
    OpenAI-compatible chat completions endpoint routed through AIRouter.
    Supports non-streaming JSON responses and OpenAI-formatted SSE streaming.
    """
    auth_ok, status_code, err_msg, caller_id = authenticate_openai_request(authorization, x_api_key)
    if not auth_ok:
        err_type = "server_error" if status_code == 503 else "authentication_error"
        return _oai_error(err_msg, err_type, status_code)

    system, prompt = build_prompt_from_messages(req.messages)
    if not prompt:
        return _oai_error("At least one non-system message with content is required.", "invalid_request_error", 400)

    client_key = caller_id if caller_id != "anonymous" else (
        request.client.host if request.client else "anonymous"
    )
    allowed, limit_code, limit_msg = check_request_limits(client_key, prompt)
    if not allowed:
        err_type = "rate_limit_error" if limit_code == 429 else "invalid_request_error"
        return _oai_error(limit_msg, err_type, limit_code)

    task_type, preferred_model = resolve_task_type(req.model, x_wisdom_task_type)
    domain = "coding" if task_type == "coding" else "general"

    router_instance = get_router()
    t0 = time.time()
    try:
        text = await generate_non_blocking(
            router_instance,
            prompt=prompt,
            task_type=task_type,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            system=system,
            domain=domain,
            preferred_model=preferred_model,
        )
    except Exception as e:
        logger.warning(f"openai_compat generate failed: {e}")
        return _oai_error("Inference failed.", "internal_error", 500)

    out_ok, _ = check_output_safety(text)
    if not out_ok:
        return _oai_error("Generated response was blocked by output guard.", "content_policy_error", 400)

    latency_ms = int((time.time() - t0) * 1000)
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created_ts = int(time.time())

    if req.stream:
        async def _sse_generator():
            words = text.split(" ")
            chunk_size = 6
            for i in range(0, len(words), chunk_size):
                piece = " ".join(words[i:i + chunk_size])
                if i > 0:
                    piece = " " + piece
                chunk_payload = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": req.model,
                    "choices": [{
                        "index": 0,
                        "delta": {"role": "assistant", "content": piece} if i == 0 else {"content": piece},
                        "finish_reason": None,
                    }],
                }
                yield f"data: {json.dumps(chunk_payload)}\n\n"
                await asyncio.sleep(0.01)

            final_payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": req.model,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }],
            }
            yield f"data: {json.dumps(final_payload)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _sse_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created_ts,
        "model": req.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": len(prompt.split()),
            "completion_tokens": len(text.split()),
            "total_tokens": len(prompt.split()) + len(text.split()),
        },
        "_wisdom_meta": {"latency_ms": latency_ms, "task_type": task_type},
    }


@router.get("/v1/models")
async def list_models(
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
):
    """Return available WISDOM virtual models and active distributed compute models."""
    auth_ok, status_code, err_msg, _ = authenticate_openai_request(authorization, x_api_key)
    if not auth_ok:
        err_type = "server_error" if status_code == 503 else "authentication_error"
        return _oai_error(err_msg, err_type, status_code)

    now = int(time.time())
    model_ids = ["wisdom-router", "wisdom-coder"]
    if cfg.providers.own_model_repo and cfg.providers.own_model_space_url:
        model_ids.append("wisdom-own")

    try:
        from backend.providers.node_registry import get_node_registry
        for node in get_node_registry().list_active_nodes():
            if node.model_id and node.model_id not in model_ids:
                model_ids.append(node.model_id)
    except Exception:
        pass

    return {
        "object": "list",
        "data": [
            {
                "id": mid,
                "object": "model",
                "created": now,
                "owned_by": "wisdom",
            }
            for mid in model_ids
        ],
    }
