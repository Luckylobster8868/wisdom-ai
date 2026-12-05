"""
WISDOM — Privacy Gateway
========================
Single choke point deciding what may leave this machine, and in what form.

Trust tiers (``ModelCandidate.source_tier``):
  self_hosted         your own machine / private link (localhost, LAN, Tailscale)
                      -> may see private context (memory, history, profile)
  self_hosted_public  your own server behind a public hostname
  own_model           your HF Space model
  compute_node        your Kaggle / Lightning / Termux workers
                      -> allowed without consent, but private context is withheld
  external            third-party APIs (Groq, Gemini, OpenRouter, ...)
                      -> need consent, private context withheld, secrets redacted

Private context is marked by the orchestrator with ``private_block()``.
Policy (env CLOUD_INFERENCE_POLICY):
  local_only  external providers are never used
  consent     (default) external only when the request carries consent
              (header X-Wisdom-Cloud-Consent: allow) or CLOUD_CONSENT_DEFAULT=true
  open        legacy behaviour: external allowed, redaction still applied
"""
from __future__ import annotations

import contextvars
import os
import re
import threading
from collections import deque
from typing import Optional

PRIV_OPEN = "\u27e6WISDOM_PRIVATE\u27e7"
PRIV_CLOSE = "\u27e6/WISDOM_PRIVATE\u27e7"
_BLOCK_RE = re.compile(re.escape(PRIV_OPEN) + r".*?" + re.escape(PRIV_CLOSE), re.DOTALL)
_TAG_RE = re.compile(re.escape(PRIV_OPEN) + "|" + re.escape(PRIV_CLOSE))

PRIVATE_OK_TIERS = frozenset({"self_hosted"})
OWNED_TIERS = frozenset({"self_hosted_public", "own_model", "compute_node"})

CONSENT_HEADER = "x-wisdom-cloud-consent"
_consent: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar("wisdom_cloud_consent", default=None)


def _truthy(v: str) -> bool:
    return (v or "").strip().lower() in ("true", "1", "yes", "allow")


def policy() -> str:
    p = os.getenv("CLOUD_INFERENCE_POLICY", "consent").strip().lower()
    return p if p in ("local_only", "consent", "open") else "consent"


def set_cloud_consent(value: Optional[bool]):
    return _consent.set(value)


def reset_cloud_consent(token) -> None:
    _consent.reset(token)


def external_allowed() -> bool:
    p = policy()
    if p == "local_only":
        return False
    if p == "open":
        return True
    c = _consent.get()
    if c is not None:
        return bool(c)
    return _truthy(os.getenv("CLOUD_CONSENT_DEFAULT", "false"))


# ── marking / stripping private context ───────────────────────────────────────

def private_block(text: str) -> str:
    """Mark text as private: kept for trusted tiers, removed for everyone else."""
    if not text or not text.strip():
        return text
    return f"{PRIV_OPEN}{text}{PRIV_CLOSE}"


def unwrap_private(text: str) -> str:
    return _TAG_RE.sub("", text or "")


def strip_private(text: str) -> tuple[str, int]:
    return _BLOCK_RE.subn("", text or "")


# ── redaction ─────────────────────────────────────────────────────────────────

def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL)),
    ("api_key", re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{16,}|gsk_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_\-]{30,}|"
                           r"gh[pousr]_[A-Za-z0-9]{30,}|xox[abprs]-[A-Za-z0-9\-]{10,}|hf_[A-Za-z0-9]{20,}|"
                           r"AKIA[0-9A-Z]{16})\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}")),
    ("password", re.compile(r"(?i)\b(pass(?:word|wd)?|secret|token|api[_-]?key)\s*[:=]\s*[\"']?[^\s\"',;]{6,}")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("pan_in", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")),
    ("aadhaar", re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b")),
    ("phone", re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")),
]
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


def redact(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    out = text or ""

    def _card(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            counts["card"] = counts.get("card", 0) + 1
            return "[REDACTED:card]"
        return m.group(0)

    out = _CARD_RE.sub(_card, out)
    for name, pat in _PATTERNS:
        out, n = pat.subn(f"[REDACTED:{name}]", out)
        if n:
            counts[name] = counts.get(name, 0) + n
    return out, counts


# ── audit (metadata only, never content) ──────────────────────────────────────

_audit_lock = threading.Lock()
_audit: deque = deque(maxlen=200)
_totals = {"outbound_external": 0, "outbound_owned": 0, "outbound_private_ok": 0,
           "private_blocks_withheld": 0, "redactions": 0, "external_blocked": 0}


def _record(entry: dict) -> None:
    with _audit_lock:
        _audit.append(entry)


def note_external_blocked() -> None:
    with _audit_lock:
        _totals["external_blocked"] += 1


def status() -> dict:
    with _audit_lock:
        return {"policy": policy(), "external_allowed_now": external_allowed(),
                "totals": dict(_totals), "recent": list(_audit)[-20:]}


def outbound(prompt: str, system: str, tier: str, provider: str = "") -> tuple[str, str]:
    """Return (prompt, system) as they may be sent to a candidate of this tier."""
    if tier in PRIVATE_OK_TIERS:
        with _audit_lock:
            _totals["outbound_private_ok"] += 1
        return unwrap_private(prompt), unwrap_private(system)
    p, n1 = strip_private(prompt)
    s, n2 = strip_private(system)
    p, c1 = redact(p)
    s, c2 = redact(s)
    redactions = sum(c1.values()) + sum(c2.values())
    key = "outbound_owned" if tier in OWNED_TIERS else "outbound_external"
    with _audit_lock:
        _totals[key] += 1
        _totals["private_blocks_withheld"] += n1 + n2
        _totals["redactions"] += redactions
    _record({"provider": provider, "tier": tier, "chars": len(p) + len(s),
             "withheld_blocks": n1 + n2, "redactions": redactions})
    return p, s


def sanitize_for_training(text: str) -> str:
    """Teacher/student training data must never contain private context or secrets."""
    t, _ = strip_private(text)
    t, _ = redact(t)
    return t


# ── ASGI plumbing ─────────────────────────────────────────────────────────────

class CloudConsentMiddleware:
    """Pure ASGI middleware: X-Wisdom-Cloud-Consent: allow|deny -> request-scoped consent."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        value = None
        for k, v in scope.get("headers") or []:
            if k.decode("latin-1").lower() == CONSENT_HEADER:
                raw = v.decode("latin-1").strip().lower()
                value = True if raw in ("allow", "true", "1", "yes") else False
                break
        token = _consent.set(value)
        try:
            await self.app(scope, receive, send)
        finally:
            _consent.reset(token)


def make_context_executor(max_workers: int = 16):
    """ThreadPoolExecutor that carries contextvars (consent) into worker threads."""
    from concurrent.futures import ThreadPoolExecutor

    class _CtxExecutor(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            ctx = contextvars.copy_context()
            return super().submit(ctx.run, fn, *args, **kwargs)

    return _CtxExecutor(max_workers=max_workers, thread_name_prefix="wisdom")
