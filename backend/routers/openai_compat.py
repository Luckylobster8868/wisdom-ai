"""
OpenAI-compatible /v1/chat/completions endpoint.

WHY THIS EXISTS: tools like OpenCode (and most other coding agents,
IDE plugins, and OpenAI-SDK-based scripts) only know how to talk to a
provider shaped like OpenAI's API — POST /v1/chat/completions with
{"model":..., "messages":[...]}. Wisdom's own model lives behind a
Gradio-shaped API on the HF Space (see the app.py Space file), and the
rest of Wisdom's providers live behind AIRouter's own internal
interface — neither is directly usable by an external OpenAI-compatible
client. This endpoint is a thin translation layer: it accepts the
standard OpenAI request shape and calls straight into
AIRouter.generate(), which ALREADY tries WISDOM's own model first and
falls back through Cerebras/Groq/etc. automatically (see router.py's
"Priority 0: WISDOM's own trained model" comment) — so pointing an
external tool at this endpoint gets "our own model first, real
fallback chain after" for free, without reimplementing that logic here.

SETUP FOR OPENCODE: add a custom provider in OpenCode's config pointing
at this server's base URL + /v1, e.g.:
  {
    "provider": {
      "wisdom": {
        "npm": "@ai-sdk/openai-compatible",
        "options": { "baseURL": "https://<your-render-url>/v1" },
        "models": { "wisdom-router": {} }
      }
    }
  }
Set OPENAI_COMPAT_API_KEY on the server and pass it from OpenCode
as an Authorization: Bearer token (or x-api-key header). Both /v1 routes
fail closed if the secret is not configured.
"""

import hmac
import time
import uuid
from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import JSONResponse

from backend.config import cfg
from pydantic import BaseModel

from backend.providers.router import get_router
from monitoring.logger import get_logger

logger = get_logger("wisdom.router.openai_compat")
router = APIRouter()


class OAIMessage(BaseModel):
    role:    str
    content: str


class OAIChatRequest(BaseModel):
    model:       str = "wisdom-router"
    messages:    list[OAIMessage]
    temperature: float = 0.7
    max_tokens:  int   = 0
    stream:      bool  = False   # streaming not implemented — see note below


def _require_api_key(authorization: str | None, x_api_key: str | None) -> None:
    """Fail closed unless a dedicated OpenAI-compatible API key is configured."""
    expected = cfg.security.openai_compat_api_key
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="OpenAI-compatible API is disabled: configure OPENAI_COMPAT_API_KEY.",
        )

    supplied = x_api_key or ""
    if authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


@router.post("/v1/chat/completions")
async def chat_completions(
    req: OAIChatRequest,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _require_api_key(authorization, x_api_key)
    """
    Minimal OpenAI-compatible chat completion. Non-streaming only for
    now — if OpenCode (or whatever you're wiring this to) requires
    streaming, this needs a second pass to emit SSE `data: {...}\n\n`
    chunks in OpenAI's streaming format instead of one JSON blob. Left
    as a clear TODO rather than silently pretending streaming works.
    """
    if req.stream:
        return JSONResponse(
            {"error": {"message": "streaming not yet implemented on this endpoint — set stream:false", "type": "not_implemented"}},
            status_code=501,
        )

    system_msgs = [m.content for m in req.messages if m.role == "system"]
    system = "\n".join(system_msgs)

    convo = [m for m in req.messages if m.role != "system"]
    prompt_parts = []
    for m in convo:
        prefix = "User" if m.role == "user" else "Assistant"
        prompt_parts.append(f"{prefix}: {m.content}")
    prompt = "\n\n".join(prompt_parts)

    router_instance = get_router()
    t0 = time.time()
    try:
        text = router_instance.generate(
            prompt      = prompt,
            task_type   = "coding",   # biases toward coding-capable providers/models
            temperature = req.temperature,
            max_tokens  = req.max_tokens,
            system      = system,
            domain      = "coding",
        )
    except Exception as e:
        logger.warning(f"openai_compat generate failed: {e}")
        return JSONResponse(
            {"error": {"message": str(e), "type": "internal_error"}},
            status_code=500,
        )

    latency_ms = int((time.time() - t0) * 1000)
    return {
        "id":      f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object":  "chat.completion",
        "created": int(time.time()),
        "model":   req.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "usage": {
            # Real token counts aren't tracked through AIRouter's chain today —
            # this is a rough word-count estimate, not a billing-accurate count.
            # Fine for OpenCode's UI display purposes, not fine if anything
            # downstream does real cost accounting off these numbers.
            "prompt_tokens":     len(prompt.split()),
            "completion_tokens": len(text.split()),
            "total_tokens":      len(prompt.split()) + len(text.split()),
        },
        "_wisdom_meta": {"latency_ms": latency_ms},  # non-standard, harmless extra field for debugging
    }


@router.get("/v1/models")
async def list_models(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _require_api_key(authorization, x_api_key)
    """OpenCode (and most OpenAI-SDK clients) call this on startup to
    populate the model picker — needs to return at least one entry or
    the custom provider won't show up as usable."""
    return {
        "object": "list",
        "data": [{
            "id": "wisdom-router",
            "object": "model",
            "created": int(time.time()),
            "owned_by": "wisdom",
        }],
    }
