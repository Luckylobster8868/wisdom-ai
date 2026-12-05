"""
WISDOM — Shared Authentication, Secret Validation & SSRF Protection
===================================================================
Centralizes constant-time secret verification, API key extraction/checking,
weak/placeholder secret detection, and remote node URL SSRF validation.
"""

from __future__ import annotations

from contextlib import contextmanager
import base64
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import socket
import threading
import time
from typing import Iterable, Iterator, Optional, Tuple
from urllib.parse import urlparse

SESSION_COOKIE_NAME = "wisdom_session"
SESSION_TTL_SECONDS = 8 * 3600
_PROCESS_SESSION_FALLBACK = secrets.token_bytes(32)

_WEAK_PLACEHOLDERS = frozenset({
    "",
    "change_me",
    "changeme",
    "wisdom-secret-change-me",
    "change_me_to_any_secret",
    "change_to_a_strong_32_char_random_secret",
    "random_string_min_20_chars",
    "different_random_string",
    "wisdom_api_key_1",
    "wisdom_api_key_2",
    "your_groq_api_key_here",
    "secret",
    "password",
    "test",
})

_BLOCKED_HOSTNAMES = frozenset({
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
    "metadata.azure.com",
    "169.254.169.254",
})

_BLOCKED_SUFFIXES = (".local", ".internal", ".localhost", ".arpa", ".localdomain")


def constant_time_equals(a: Optional[str], b: Optional[str]) -> bool:
    """Compare two strings in constant time to prevent timing side-channels."""
    if a is None or b is None:
        return False
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def is_weak_secret(secret: Optional[str], min_length: int = 12) -> bool:
    """Return True if secret is empty, a known placeholder, or too short."""
    if not secret:
        return True
    cleaned = secret.strip()
    if cleaned.lower() in _WEAK_PLACEHOLDERS:
        return True
    return len(cleaned) < min_length


def is_production() -> bool:
    """Return True when ENVIRONMENT is configured as production."""
    return os.getenv("ENVIRONMENT", "development").strip().lower() == "production"


def verify_shared_secret(
    provided: Optional[str],
    env_var: str,
    *,
    min_length: int = 8,
) -> Tuple[bool, str]:
    """
    Validate a shared secret against an environment variable in constant time.
    Fails closed if the environment variable is unset or uses a known placeholder.
    """
    expected = os.getenv(env_var, "").strip()
    if not expected:
        return False, f"{env_var} is not configured on the server"
    if expected.lower() in _WEAK_PLACEHOLDERS or len(expected) < min_length:
        return False, f"{env_var} is set to an insecure placeholder or is too short"
    if not provided or not constant_time_equals(provided.strip(), expected):
        return False, "Invalid secret"
    return True, ""


def extract_bearer_token(
    authorization: Optional[str],
    x_api_key: Optional[str] = None,
) -> str:
    """Extract API token from Authorization: Bearer <tok> or x-api-key header."""
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
    if x_api_key:
        return x_api_key.strip()
    return ""


def verify_api_key(token: Optional[str], allowed_keys: Iterable[str]) -> bool:
    """Check token against all allowed API keys without short-circuit timing leaks."""
    if not token:
        return False
    cleaned = token.strip()
    matched = False
    for key in allowed_keys:
        k = (key or "").strip()
        if k and constant_time_equals(cleaned, k):
            matched = True
    return matched


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_disallowed_ip(ip_obj.ipv4_mapped)
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def resolve_and_validate_remote_url(
    raw_url: str,
    *,
    allow_insecure_http: bool = False,
    resolve_dns: bool = True,
    allow_query: bool = False,
) -> Tuple[bool, str, Optional[list[tuple[int, str]]]]:
    """
    Validate a remote worker/agent URL and return pinned public IP records.

    Enforces:
      - Insecure http:// is forbidden in production even if allow_insecure_http=True
      - Disallows userinfo, query strings, and fragments
      - ALWAYS blocks localhost, .local/.internal domains, metadata hosts, and
        private/loopback/link-local/CGNAT/reserved IPs even when HTTP is allowed
      - Resolves DNS when resolve_dns=True, rejects if any record is disallowed,
        and returns validated (family, ip) records for connection-time DNS pinning
    """
    url = (raw_url or "").strip().rstrip("/")
    if not url:
        return False, "URL is required", None

    try:
        parsed = urlparse(url)
    except Exception:
        return False, "Malformed URL", None

    scheme = parsed.scheme.lower()
    if scheme == "http" and is_production():
        return False, "Insecure http:// URLs are forbidden in production", None

    effective_allow_http = bool(allow_insecure_http) and not is_production()
    allowed_schemes = ("https", "http") if effective_allow_http else ("https",)
    if scheme not in allowed_schemes:
        return False, f"URL scheme must be {' or '.join(allowed_schemes)}", None

    if not parsed.netloc or not parsed.hostname:
        return False, "URL must include a valid hostname", None

    if parsed.username or parsed.password:
        return False, "URL must not include embedded credentials", None

    if not allow_query and (parsed.query or parsed.fragment):
        return False, "Base node URL must not contain query parameters or fragments", None

    host = parsed.hostname.strip().lower()
    if host in _BLOCKED_HOSTNAMES or host.endswith(_BLOCKED_SUFFIXES):
        return False, f"Blocked internal hostname: {host}", None

    # Direct IP literal check (ALWAYS enforced regardless of HTTP/HTTPS)
    try:
        ip_obj = ipaddress.ip_address(host)
        if _is_disallowed_ip(ip_obj):
            return False, f"Blocked private/internal IP address: {host}", None
        fam = socket.AF_INET6 if ip_obj.version == 6 else socket.AF_INET
        return True, url, [(fam, str(ip_obj))]
    except ValueError:
        pass

    if not resolve_dns:
        return True, url, None

    default_port = 443 if scheme == "https" else 80
    try:
        infos = socket.getaddrinfo(host, parsed.port or default_port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return False, f"Could not resolve hostname: {host}", None

    if not infos:
        return False, f"No DNS records found for hostname: {host}", None

    validated: list[tuple[int, str]] = []
    for info in infos:
        addr = info[4][0].split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(addr)
        except ValueError:
            return False, f"Invalid resolved IP address for {host}", None
        if _is_disallowed_ip(ip_obj):
            return False, f"Hostname {host} resolves to disallowed IP {addr}", None
        fam = socket.AF_INET6 if ip_obj.version == 6 else socket.AF_INET
        entry = (fam, str(ip_obj))
        if entry not in validated:
            validated.append(entry)

    return True, url, validated


def validate_remote_node_url(
    raw_url: str,
    *,
    allow_insecure_http: bool = False,
    resolve_dns: bool = True,
) -> Tuple[bool, str]:
    """
    Validate a remote worker/agent URL to prevent SSRF and unencrypted transport.
    """
    ok, url_or_err, _ = resolve_and_validate_remote_url(
        raw_url,
        allow_insecure_http=allow_insecure_http,
        resolve_dns=resolve_dns,
    )
    return ok, url_or_err


_dns_pin_tls = threading.local()
_dns_pin_lock = threading.Lock()
_dns_pin_depth = 0
_orig_socket_getaddrinfo = None


def _pinned_socket_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    pins = getattr(_dns_pin_tls, "pins", None)
    if isinstance(host, bytes):
        key = host.decode("ascii", "ignore").strip().lower()
    elif isinstance(host, str):
        key = host.strip().lower()
    else:
        key = ""
    if pins and key in pins:
        default_port, records = pins[key]
        try:
            resolved_port = int(port) if port is not None else default_port
        except (TypeError, ValueError):
            resolved_port = default_port
        sock_type = type or socket.SOCK_STREAM
        sock_proto = proto or socket.IPPROTO_TCP
        matched = [
            (fam, sock_type, sock_proto, "", (ip_str, resolved_port, 0, 0) if fam == socket.AF_INET6 else (ip_str, resolved_port))
            for fam, ip_str in records
            if family in (0, fam)
        ]
        if matched:
            return matched
        raise socket.gaierror(socket.EAI_NONAME, f"No pinned records match requested address family for {key}")
    orig = _orig_socket_getaddrinfo
    if orig is None or orig is _pinned_socket_getaddrinfo:
        raise socket.gaierror(socket.EAI_FAIL, "Original socket.getaddrinfo unavailable")
    return orig(host, port, family, type, proto, flags)


@contextmanager
def pinned_dns_context(url: str, resolved_records: Optional[list[tuple[int, str]]]) -> Iterator[None]:
    """
    Pin socket DNS lookups for `url`'s hostname in the current thread to the
    already-validated IP records, preventing DNS rebinding (TOCTOU) between
    SSRF validation and HTTP/TLS connection establishment.
    """
    global _dns_pin_depth, _orig_socket_getaddrinfo

    if not resolved_records:
        yield
        return

    parsed = urlparse(url)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        yield
        return

    default_port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    prev_pins = getattr(_dns_pin_tls, "pins", None)
    new_pins = dict(prev_pins or {})
    new_pins[host] = (default_port, list(resolved_records))
    _dns_pin_tls.pins = new_pins

    with _dns_pin_lock:
        if _dns_pin_depth == 0:
            _orig_socket_getaddrinfo = socket.getaddrinfo
            socket.getaddrinfo = _pinned_socket_getaddrinfo
        _dns_pin_depth += 1

    try:
        yield
    finally:
        if prev_pins is None:
            if hasattr(_dns_pin_tls, "pins"):
                delattr(_dns_pin_tls, "pins")
        else:
            _dns_pin_tls.pins = prev_pins
        with _dns_pin_lock:
            _dns_pin_depth -= 1
            if _dns_pin_depth == 0 and _orig_socket_getaddrinfo is not None:
                socket.getaddrinfo = _orig_socket_getaddrinfo
                _orig_socket_getaddrinfo = None


def _compute_keys_epoch(allowed_keys: Iterable[str]) -> str:
    """Bind browser sessions to the active set of configured API keys."""
    normalized = sorted({k.strip() for k in allowed_keys if k and k.strip()})
    digest = hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()
    return digest[:16]


def _get_session_signing_key(allowed_keys: Iterable[str] = ()) -> bytes:
    """
    Derive an HMAC key for stateless HttpOnly browser sessions without ever
    storing the raw API key inside the cookie payload.
    """
    explicit = (os.getenv("WISDOM_SESSION_SECRET") or os.getenv("WISDOM_COOKIE_SECRET") or "").strip()
    if explicit and not is_weak_secret(explicit, min_length=16):
        material = explicit.encode("utf-8")
    else:
        anchors = [
            os.getenv("ADMIN_SECRET", "").strip(),
            os.getenv("KILL_SECRET", "").strip(),
            "|".join(sorted({k.strip() for k in allowed_keys if k and k.strip()})),
        ]
        joined = "||".join(a for a in anchors if a)
        material = joined.encode("utf-8") if joined else _PROCESS_SESSION_FALLBACK
    return hmac.new(b"wisdom-session-v1", material, hashlib.sha256).digest()


def create_session_token(
    caller_id: str,
    allowed_keys: Iterable[str],
    *,
    ttl_seconds: int = SESSION_TTL_SECONDS,
) -> str:
    """Create a signed stateless session token bound to caller_id and keys epoch."""
    payload = {
        "c": caller_id,
        "e": _compute_keys_epoch(allowed_keys),
        "x": int(time.time()) + max(60, int(ttl_seconds)),
    }
    raw_b64 = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).decode("ascii").rstrip("=")
    key = _get_session_signing_key(allowed_keys)
    sig_b64 = base64.urlsafe_b64encode(
        hmac.new(key, raw_b64.encode("ascii"), hashlib.sha256).digest()
    ).decode("ascii").rstrip("=")
    return f"{raw_b64}.{sig_b64}"


def verify_session_token(
    token: Optional[str],
    allowed_keys: Iterable[str],
) -> Tuple[bool, str]:
    """Verify HMAC signature, expiration, and active API_KEYS epoch in constant time."""
    if not token or not isinstance(token, str) or "." not in token:
        return False, ""
    raw_b64, sig_b64 = token.strip().split(".", 1)
    if not raw_b64 or not sig_b64:
        return False, ""

    key = _get_session_signing_key(allowed_keys)
    expected_sig = base64.urlsafe_b64encode(
        hmac.new(key, raw_b64.encode("ascii"), hashlib.sha256).digest()
    ).decode("ascii").rstrip("=")
    if not hmac.compare_digest(sig_b64, expected_sig):
        return False, ""

    try:
        padded = raw_b64 + "=" * (-len(raw_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception:
        return False, ""

    if not isinstance(payload, dict):
        return False, ""
    exp = payload.get("x")
    epoch = payload.get("e")
    caller = payload.get("c")
    if not isinstance(exp, int) or exp < int(time.time()):
        return False, ""
    if not isinstance(epoch, str) or not hmac.compare_digest(epoch, _compute_keys_epoch(allowed_keys)):
        return False, ""
    if not isinstance(caller, str) or not caller:
        return False, ""
    return True, caller


_UNSAFE_HTTP_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _normalize_origin(raw_url: str) -> str:
    """Return lowercase 'scheme://netloc' for Origin/Referer comparison, or ''."""
    cleaned = (raw_url or "").strip()
    if not cleaned or cleaned.lower() == "null":
        return ""
    try:
        parsed = urlparse(cleaned)
    except Exception:
        return ""
    if not parsed.scheme or not parsed.netloc:
        return ""
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def verify_cookie_csrf(
    method: str,
    headers: dict[str, str] | Any,
    *,
    url_scheme: str = "",
    url_netloc: str = "",
    allowed_origins: Iterable[str] = (),
) -> Tuple[bool, str]:
    """
    Enforce Origin / Sec-Fetch-Site CSRF protection on cookie-authenticated
    unsafe HTTP requests (POST/PUT/PATCH/DELETE).
    """
    if (method or "GET").upper() not in _UNSAFE_HTTP_METHODS:
        return True, ""

    lower_hdrs = {str(k).lower(): str(v).strip() for k, v in dict(headers or {}).items()}
    sec_fetch_site = lower_hdrs.get("sec-fetch-site", "").lower()
    if sec_fetch_site == "cross-site":
        return False, "Cross-site cookie request blocked (CSRF guard)"

    proto = lower_hdrs.get("x-forwarded-proto", "").split(",")[0].strip().lower() or (url_scheme or "http").lower()
    host = lower_hdrs.get("x-forwarded-host", "").split(",")[0].strip().lower() or lower_hdrs.get("host", "").lower() or (url_netloc or "").lower()

    trusted = set()
    if host:
        trusted.add(f"{proto}://{host}")
        trusted.add(f"{(url_scheme or proto).lower()}://{host}")
    for origin in allowed_origins:
        norm = _normalize_origin(origin)
        if norm:
            trusted.add(norm)

    origin_hdr = lower_hdrs.get("origin", "")
    if origin_hdr:
        if origin_hdr.lower() == "null":
            return False, "Null Origin blocked for cookie request (CSRF guard)"
        norm_origin = _normalize_origin(origin_hdr)
        if not norm_origin or (trusted and norm_origin not in trusted):
            return False, "Origin mismatch on cookie request (CSRF guard)"
        return True, ""

    referer_hdr = lower_hdrs.get("referer", "")
    if referer_hdr:
        norm_ref = _normalize_origin(referer_hdr)
        if not norm_ref or (trusted and norm_ref not in trusted):
            return False, "Referer mismatch on cookie request (CSRF guard)"

    return True, ""
