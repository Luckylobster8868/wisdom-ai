"""
WISDOM — Secure Device Agent Client
===================================
Centralizes outbound communication to the user's connected wisdom_agent.py
with WISDOM_AGENT_SECRET validation, SSRF/redirect guards, and DNS pinning.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urljoin

import httpx
import requests

from backend.config import cfg
from security.auth import is_production, is_weak_secret, pinned_dns_context, resolve_and_validate_remote_url


class AgentConfigError(RuntimeError):
    """Raised when device agent URL or WISDOM_AGENT_SECRET is missing/insecure."""


class AgentSecurityError(ValueError):
    """Raised when the agent URL fails SSRF validation or attempts a redirect."""


def post_to_device_agent(
    agent_url: str,
    path: str,
    payload: dict[str, Any],
    *,
    timeout_sec: float = 45.0,
) -> httpx.Response:
    """
    Send an authenticated JSON POST to the registered device agent while
    enforcing secret validation, SSRF checks, DNS pinning, and no redirects.
    """
    clean_url = (agent_url or "").strip().rstrip("/")
    if not clean_url:
        raise AgentConfigError("Device agent not connected — run wisdom_agent.py on your laptop")

    agent_secret = os.getenv("WISDOM_AGENT_SECRET", "").strip()
    if is_weak_secret(agent_secret, min_length=8):
        raise AgentConfigError("WISDOM_AGENT_SECRET is not configured or is insecure")

    allow_http = os.getenv(
        "ALLOW_INSECURE_NODE_HTTP",
        "true" if cfg.nodes.allow_insecure_http else "false",
    ).strip().lower() in ("true", "1", "yes")

    ok, clean_or_err, resolved_records = resolve_and_validate_remote_url(
        clean_url,
        allow_insecure_http=allow_http,
        resolve_dns=True,
    )
    if not ok:
        raise AgentSecurityError(f"Blocked device agent request (SSRF guard): {clean_or_err}")

    rel_path = path if path.startswith("/") else f"/{path}"
    target = f"{clean_or_err}{rel_path}"

    with pinned_dns_context(clean_or_err, resolved_records):
        resp = httpx.post(
            target,
            json=payload,
            headers={"x-secret": agent_secret, "Content-Type": "application/json"},
            timeout=timeout_sec,
            follow_redirects=False,
        )

    if 300 <= resp.status_code < 400:
        raise AgentSecurityError(f"Device agent attempted HTTP redirect ({resp.status_code}), blocked")
    return resp


def safe_public_get(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout_sec: float = 15.0,
    max_redirects: int = 3,
) -> requests.Response:
    """
    Fetch an external web URL while validating every hop against SSRF rules
    and pinning resolved DNS IPs to block DNS rebinding or redirect-to-internal.
    """
    current_url = url
    for _ in range(max_redirects + 1):
        ok, clean_or_err, resolved_records = resolve_and_validate_remote_url(
            current_url,
            allow_insecure_http=not is_production(),
            resolve_dns=True,
            allow_query=True,
        )
        if not ok:
            raise AgentSecurityError(f"Blocked outbound URL (SSRF guard): {clean_or_err}")
        with pinned_dns_context(clean_or_err, resolved_records):
            resp = requests.get(
                clean_or_err,
                headers=headers or {},
                timeout=timeout_sec,
                allow_redirects=False,
            )
        if 300 <= resp.status_code < 400:
            loc = resp.headers.get("location", "").strip()
            if not loc:
                raise AgentSecurityError("Redirect missing Location header")
            current_url = urljoin(clean_or_err, loc)
            continue
        return resp
    raise AgentSecurityError("Exceeded maximum safe redirect hops")
