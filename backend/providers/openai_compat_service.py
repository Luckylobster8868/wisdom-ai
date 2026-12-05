"""
WISDOM — OpenAI-Compatible Service Logic
=========================================
Framework-independent helpers for authentication, rate limiting, input/output
screening, prompt formatting, model resolution, and non-blocking execution
used by `backend/routers/openai_compat.py`.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from typing import Any, Optional

from backend.config import Limits, cfg
from security.auth import extract_bearer_token, verify_api_key, verify_session_token
from security.guard import InputGuard, OutputGuard
from security.rate_limiter import RateLimiter

_input_guard = InputGuard()
_output_guard = OutputGuard()
_rate_limiter = RateLimiter()


def get_configured_api_keys() -> list[str]:
    raw = os.getenv("API_KEYS", "")
    if raw.strip():
        return [k.strip() for k in raw.split(",") if k.strip()]
    return [k.strip() for k in cfg.security.api_keys if k.strip()]


def authenticate_api_request(
    authorization: Optional[str],
    x_api_key: Optional[str] = None,
    *,
    session_cookie: Optional[str] = None,
    allow_session_cookie: bool = False,
    env_var: str = "REQUIRE_API_KEY",
    default_enabled: Optional[bool] = None,
    caller_prefix: str = "key",
) -> tuple[bool, int, str, str]:
    """
    Validate Bearer / x-api-key header credentials or (when opted-in) an HttpOnly
    signed session cookie. Fails closed (503) when auth is enabled and API_KEYS is unset.
    """
    default_flag = cfg.security.require_api_key if default_enabled is None else default_enabled
    require_auth = os.getenv(
        env_var,
        "true" if default_flag else "false",
    ).strip().lower() in ("true", "1", "yes")

    if not require_auth:
        return True, 200, "", "anonymous"

    allowed_keys = get_configured_api_keys()
    if not allowed_keys:
        return False, 503, "API authentication is enabled but no API_KEYS are configured on the server.", ""

    token = extract_bearer_token(authorization, x_api_key)
    if token and verify_api_key(token, allowed_keys):
        key_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
        return True, 200, "", f"{caller_prefix}:{key_hash}"

    if allow_session_cookie and session_cookie:
        sess_ok, sess_caller = verify_session_token(session_cookie, allowed_keys)
        if sess_ok:
            return True, 200, "", f"sess:{sess_caller}"

    return False, 401, "Invalid or missing API key.", ""


def authenticate_openai_request(
    authorization: Optional[str],
    x_api_key: Optional[str] = None,
) -> tuple[bool, int, str, str]:
    """
    Validate Bearer / x-api-key credentials for /v1/* endpoints.
    Returns (ok, status_code, error_message, caller_id).
    """
    return authenticate_api_request(
        authorization,
        x_api_key,
        env_var="OPENAI_COMPAT_REQUIRE_AUTH",
        default_enabled=cfg.security.openai_compat_require_auth,
        caller_prefix="oai",
    )


def extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content or "")


def build_prompt_from_messages(messages: list[Any]) -> tuple[str, str]:
    """Convert OpenAI message objects/dicts into (system, prompt)."""
    system_msgs = []
    prompt_parts = []
    for m in messages:
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", "")
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
        text = extract_message_text(content).strip()
        if not text:
            continue
        if role == "system":
            system_msgs.append(text)
        else:
            prefix = "User" if role == "user" else "Assistant"
            prompt_parts.append(f"{prefix}: {text}")

    return "\n".join(system_msgs).strip(), "\n\n".join(prompt_parts)


def resolve_task_type(
    model: str,
    explicit_task_type: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    """Map requested OpenAI model name + optional header to (task_type, preferred_model)."""
    if explicit_task_type and explicit_task_type.strip():
        task_type = explicit_task_type.strip().lower()
    elif (model or "").strip().lower() == "wisdom-coder":
        task_type = "coding"
    else:
        task_type = "default"

    cleaned = (model or "").strip()
    if not cleaned or cleaned.lower() in ("wisdom-router", "wisdom-coder", "auto"):
        return task_type, None
    return task_type, cleaned


def check_request_limits(
    caller_id: str,
    prompt: str,
    limiter: Optional[RateLimiter] = None,
) -> tuple[bool, int, str]:
    """Enforce rate limiting and input validation."""
    rl = limiter or _rate_limiter
    if not rl.allow(caller_id):
        return False, 429, "Rate limit exceeded. Please wait before retrying."
    guard = _input_guard.check(prompt, caller_id)
    if not guard.safe:
        return False, 400, guard.reason or "Request blocked by input guard."
    return True, 200, ""


def check_output_safety(text: str) -> tuple[bool, str]:
    guard = _output_guard.check(text)
    return guard.safe, guard.reason


async def generate_non_blocking(
    router_instance: Any,
    *,
    prompt: str,
    task_type: str,
    temperature: float,
    max_tokens: int,
    system: str,
    domain: str,
    preferred_model: Optional[str] = None,
) -> str:
    """Run synchronous AIRouter.generate() on the executor thread pool."""
    loop = asyncio.get_running_loop()
    capped = min(max_tokens, Limits.MAX_RESPONSE_TOKENS) if max_tokens > 0 else cfg.providers.max_tokens

    def _call() -> str:
        try:
            return router_instance.generate(
                prompt=prompt,
                task_type=task_type,
                temperature=temperature,
                max_tokens=capped,
                system=system,
                domain=domain,
                preferred_model=preferred_model,
            )
        except TypeError:
            return router_instance.generate(
                prompt=prompt,
                task_type=task_type,
                temperature=temperature,
                max_tokens=capped,
                system=system,
                domain=domain,
            )

    return await loop.run_in_executor(None, _call)
