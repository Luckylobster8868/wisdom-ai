"""
Self-hosted model endpoints (Ollama / llama.cpp server / vLLM — anything OpenAI-compatible).

Env:
  SELF_HOSTED_LLM_URLS    comma list, priority order, e.g.
                          http://127.0.0.1:11434/v1,http://100.64.1.2:11434/v1
  SELF_HOSTED_LLM_FAST    small/fast model name   (planning, quick answers)
  SELF_HOSTED_LLM_SMART   bigger model name       (reasoning, coding, agents)
  SELF_HOSTED_LLM_KEY     bearer token (optional for private links, REQUIRED for public hosts)
  SELF_HOSTED_LLM_TIMEOUT seconds (default 120 — CPU inference is slow)
  SELF_HOSTED_LLM_TRUST_PUBLIC=true  treat public hostnames as private-context-safe
                          (only if you control the hop end-to-end)
"""
from __future__ import annotations

import ipaddress
import os
import socket
import threading
import time
from typing import Any
from urllib.parse import urlparse

_reach_lock = threading.Lock()
_reach_cache: dict[str, tuple[float, bool]] = {}
_REACH_TTL = 15.0


def _reachable(base: str) -> bool:
    """Fast TCP probe (cached) so a powered-off laptop fails over instantly instead of hanging."""
    now = time.time()
    with _reach_lock:
        hit = _reach_cache.get(base)
        if hit and now - hit[0] < _REACH_TTL:
            return hit[1]
    u = urlparse(base)
    port = u.port or (443 if u.scheme == "https" else 80)
    ok = False
    try:
        with socket.create_connection((u.hostname, port), timeout=1.5):
            ok = True
    except OSError:
        ok = False
    with _reach_lock:
        _reach_cache[base] = (now, ok)
    return ok


def endpoint_status() -> list[dict]:
    return [{"index": i, "reachable": _reachable(b)} for i, b in enumerate(_env_list("SELF_HOSTED_LLM_URLS"))]

FAST_TASKS = ["fast", "planning", "default", "classification"]
SMART_TASKS = ["reasoning", "coding", "agent", "long_context", "default"]


def _env_list(key: str) -> list[str]:
    return [x.strip().rstrip("/") for x in os.getenv(key, "").split(",") if x.strip()]


def is_private_host(host: str) -> bool:
    h = (host or "").lower()
    if h in ("localhost", "host.docker.internal", "host.containers.internal") or "." not in h and h and not h[0].isdigit() and ":" not in h:
        return True  # loopback, Docker host alias, or a single-label name (docker-compose service)
    if h.endswith((".local", ".internal", ".ts.net", ".lan")):
        return True
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local or ip in ipaddress.ip_network("100.64.0.0/10")


def configured() -> bool:
    return bool(_env_list("SELF_HOSTED_LLM_URLS"))


def get_self_hosted_candidates(task_type: str, candidate_cls: Any, log: Any = None) -> list[Any]:
    fast = os.getenv("SELF_HOSTED_LLM_FAST", "").strip()
    smart = os.getenv("SELF_HOSTED_LLM_SMART", "").strip() or fast
    fast = fast or smart
    if not fast:
        return []
    key = os.getenv("SELF_HOSTED_LLM_KEY", "").strip()
    try:
        timeout = int(os.getenv("SELF_HOSTED_LLM_TIMEOUT", "120"))
    except ValueError:
        timeout = 120
    trust_public = os.getenv("SELF_HOSTED_LLM_TRUST_PUBLIC", "false").strip().lower() in ("true", "1", "yes")

    wants_fast = task_type in FAST_TASKS and task_type != "default"
    models = [fast, smart] if wants_fast else [smart, fast]
    if models[0] == models[1]:
        models = models[:1]

    out: list[Any] = []
    for i, base in enumerate(_env_list("SELF_HOSTED_LLM_URLS")):
        parsed = urlparse(base)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            continue
        if not _reachable(base):
            continue
        private = is_private_host(parsed.hostname) or trust_public
        if not private and (parsed.scheme != "https" or not key):
            if log:
                log.warning("Skipping public self-hosted endpoint: needs https and SELF_HOSTED_LLM_KEY")
            continue
        tier = "self_hosted" if private else "self_hosted_public"
        for m in models:
            out.append(candidate_cls(
                provider_name=f"selfhosted{i}", model_id=m, task_types=list(set(FAST_TASKS + SMART_TASKS)),
                supports_vision=False, context_length=8_192, source_tier=tier,
                endpoint_url=f"{base}/chat/completions", auth_token=key or None,
                health_key=f"selfhosted{i}:{m}", timeout_sec=timeout))
    return out


# ── One-endpoint cloud gateway (e.g. the Cloudflare Worker in deploy/cloudflare-gateway) ─────────
# This is a CLOUD path: tier "external" => needs consent, private memory withheld, secrets redacted.
#   CLOUD_GATEWAY_URL=https://wisdom-gateway.<you>.workers.dev/v1
#   CLOUD_GATEWAY_KEY=<the GATEWAY_KEY secret you set on the Worker>

def gateway_configured() -> bool:
    return bool(os.getenv("CLOUD_GATEWAY_URL", "").strip() and os.getenv("CLOUD_GATEWAY_KEY", "").strip())


def get_gateway_candidates(task_type: str, candidate_cls: Any) -> list[Any]:
    if not gateway_configured():
        return []
    base = os.getenv("CLOUD_GATEWAY_URL", "").strip().rstrip("/")
    key = os.getenv("CLOUD_GATEWAY_KEY", "").strip()
    wants_fast = task_type in ("fast", "planning", "classification")
    tiers = ["fast", "smart"] if wants_fast else ["smart", "fast"]
    return [
        candidate_cls(
            provider_name="cloudgw", model_id=t, task_types=list(set(FAST_TASKS + SMART_TASKS + ["vision_text"])),
            supports_vision=False, context_length=32_768, source_tier="external",
            endpoint_url=f"{base}/chat/completions", auth_token=key,
            health_key=f"cloudgw:{t}", timeout_sec=60)
        for t in tiers
    ]
