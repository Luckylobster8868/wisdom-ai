"""
WISDOM — Distributed Compute Node Registry
===========================================
Manages ephemeral inference nodes (Kaggle, Lightning AI, optional Termux phone).

Security invariants:
  - Workers authenticate to WISDOM via NODE_REGISTRATION_SECRET (never hold
    Supabase service_role keys).
  - Node URLs are SSRF-validated (HTTPS required by default, no private/loopback IPs).
  - Every node MUST supply a per-session inference_token (>=16 chars) so no
    unauthenticated Ollama/llama-server endpoint is ever registered.
  - Registration returns a scoped heartbeat_token (stored hashed via SHA-256)
    used exclusively for heartbeat/deregistration of that specific node_id.
  - Nodes automatically expire when heartbeats stop (TTL = cfg.nodes.heartbeat_ttl_sec).
"""

from __future__ import annotations

import hashlib
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from backend.config import cfg
from monitoring.logger import get_logger
from security.auth import constant_time_equals, is_production, validate_remote_node_url

logger = get_logger("wisdom.providers.node_registry")

VALID_NODE_TYPES = frozenset({"kaggle", "lightning", "termux", "custom"})

# GPU nodes preferred over edge/phone nodes; Termux is strictly optional
_DEFAULT_TIER_PRIORITY = {
    "lightning": 1,
    "kaggle":    2,
    "custom":    3,
    "termux":    4,
}


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass
class ComputeNode:
    node_id:              str
    node_type:            str
    base_url:             str
    model_id:             str
    task_types:           list[str]
    inference_token:      str
    heartbeat_token_hash: str
    max_context:          int = 8_192
    priority_weight:      int = 0
    registered_at:        float = field(default_factory=time.time)
    last_heartbeat:       float = field(default_factory=time.time)
    expires_at:           float = 0.0
    metadata:             dict[str, Any] = field(default_factory=dict)

    def is_expired(self, now: Optional[float] = None) -> bool:
        ts = now if now is not None else time.time()
        return self.expires_at <= ts

    def to_db_row(self) -> dict[str, Any]:
        return {
            "node_id":              self.node_id,
            "node_type":            self.node_type,
            "base_url":             self.base_url,
            "model_id":             self.model_id,
            "task_types":           self.task_types,
            "inference_token":      self.inference_token,
            "heartbeat_token_hash": self.heartbeat_token_hash,
            "max_context":          self.max_context,
            "priority_weight":      self.priority_weight,
            "registered_at":        self.registered_at,
            "last_heartbeat":       self.last_heartbeat,
            "expires_at":           self.expires_at,
            "metadata":             self.metadata,
        }

    @classmethod
    def from_db_row(cls, row: dict[str, Any]) -> "ComputeNode":
        return cls(
            node_id=str(row["node_id"]),
            node_type=str(row["node_type"]),
            base_url=str(row["base_url"]),
            model_id=str(row["model_id"]),
            task_types=list(row.get("task_types") or ["default"]),
            inference_token=str(row["inference_token"]),
            heartbeat_token_hash=str(row["heartbeat_token_hash"]),
            max_context=int(row.get("max_context") or 8_192),
            priority_weight=int(row.get("priority_weight") or 0),
            registered_at=float(row.get("registered_at") or 0.0),
            last_heartbeat=float(row.get("last_heartbeat") or 0.0),
            expires_at=float(row.get("expires_at") or 0.0),
            metadata=dict(row.get("metadata") or {}),
        )

    def sanitized_summary(self, now: Optional[float] = None) -> dict[str, Any]:
        ts = now if now is not None else time.time()
        return {
            "node_id":        self.node_id,
            "node_type":      self.node_type,
            "model_id":       self.model_id,
            "task_types":     list(self.task_types),
            "max_context":    self.max_context,
            "expires_in_sec": max(0, int(self.expires_at - ts)),
        }


class NodeRegistry:
    """
    Thread-safe registry for ephemeral distributed inference nodes.
    Persists to Supabase when configured (backend-only service_role key)
    and caches in memory with automatic heartbeat TTL eviction.
    """

    def __init__(
        self,
        *,
        supabase_client: Any = None,
        heartbeat_ttl_sec: Optional[int] = None,
        cache_ttl_sec: Optional[int] = None,
        allow_insecure_http: Optional[bool] = None,
        resolve_dns: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._nodes: dict[str, ComputeNode] = {}
        self._heartbeat_ttl = (
            heartbeat_ttl_sec
            if heartbeat_ttl_sec is not None
            else int(os.getenv("NODE_HEARTBEAT_TTL_SEC", str(cfg.nodes.heartbeat_ttl_sec)))
        )
        self._cache_ttl = (
            cache_ttl_sec
            if cache_ttl_sec is not None
            else int(os.getenv("NODE_REGISTRY_CACHE_TTL_SEC", str(cfg.nodes.cache_ttl_sec)))
        )
        self._allow_insecure_http = (
            allow_insecure_http
            if allow_insecure_http is not None
            else os.getenv(
                "ALLOW_INSECURE_NODE_HTTP",
                "true" if cfg.nodes.allow_insecure_http else "false",
            ).strip().lower() in ("true", "1", "yes")
        )
        self._resolve_dns = resolve_dns
        self._table_name = cfg.nodes.table_name
        self._last_sync = 0.0
        self._supabase = supabase_client
        if self._supabase is None:
            self._supabase = self._init_supabase()

    def _init_supabase(self) -> Any:
        url = os.getenv("SUPABASE_URL", "").strip().strip('"').strip("'") or cfg.nodes.supabase_url
        key = (
            os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip().strip('"').strip("'")
            or os.getenv("SUPABASE_KEY", "").strip().strip('"').strip("'")
            or cfg.nodes.supabase_service_key
        )
        if not url or not key:
            return None
        try:
            from supabase import create_client
            client = create_client(url, key)
            logger.info("NodeRegistry connected to Supabase")
            return client
        except Exception as e:
            logger.warning(f"NodeRegistry Supabase init failed, using in-memory fallback: {e}")
            return None

    def register_node(
        self,
        *,
        node_id: str,
        node_type: str,
        base_url: str,
        model_id: str,
        inference_token: str,
        task_types: Optional[list[str]] = None,
        max_context: int = 8_192,
        priority_weight: int = 0,
        metadata: Optional[dict[str, Any]] = None,
    ) -> tuple[Optional[ComputeNode], str, str]:
        """
        Validate and register (or refresh) a compute node.
        Returns (ComputeNode | None, heartbeat_token, error_message).
        """
        clean_id = (node_id or "").strip()
        if not clean_id or len(clean_id) > 128:
            return None, "", "node_id must be 1-128 characters"

        ntype = (node_type or "").strip().lower()
        if ntype not in VALID_NODE_TYPES:
            return None, "", f"Unsupported node_type: {node_type!r}"

        clean_model = (model_id or "").strip()
        if not clean_model:
            return None, "", "model_id is required"

        clean_token = (inference_token or "").strip()
        if len(clean_token) < 16:
            return None, "", "inference_token must be at least 16 characters (unauthenticated endpoints are forbidden)"

        url_ok, clean_url_or_err = validate_remote_node_url(
            base_url,
            allow_insecure_http=False if is_production() else self._allow_insecure_http,
            resolve_dns=True if is_production() else self._resolve_dns,
        )
        if not url_ok:
            return None, "", clean_url_or_err

        clean_tasks = [t.strip().lower() for t in (task_types or ["default"]) if t and t.strip()]
        if "default" not in clean_tasks:
            clean_tasks.append("default")

        now = time.time()
        hb_token = secrets.token_urlsafe(32)
        node = ComputeNode(
            node_id=clean_id,
            node_type=ntype,
            base_url=clean_url_or_err,
            model_id=clean_model,
            task_types=clean_tasks,
            inference_token=clean_token,
            heartbeat_token_hash=_hash_token(hb_token),
            max_context=max(512, int(max_context)),
            priority_weight=int(priority_weight),
            registered_at=now,
            last_heartbeat=now,
            expires_at=now + self._heartbeat_ttl,
            metadata=dict(metadata or {}),
        )

        with self._lock:
            self._nodes[clean_id] = node
            self._persist_upsert(node)

        logger.info(
            "Compute node registered",
            extra={"node_id": clean_id, "node_type": ntype, "model_id": clean_model},
        )
        return node, hb_token, ""

    def heartbeat(self, node_id: str, heartbeat_token: str) -> tuple[bool, int, str]:
        """
        Extend node TTL using its scoped heartbeat_token.
        Returns (ok, status_code, message).
        """
        clean_id = (node_id or "").strip()
        if not clean_id or not heartbeat_token:
            return False, 401, "Missing node_id or heartbeat token"

        now = time.time()
        with self._lock:
            self._maybe_sync_from_supabase(now)
            node = self._nodes.get(clean_id)
            if not node:
                return False, 404, "Node not found or expired — re-register required"
            if node.is_expired(now):
                self._remove_local_and_remote(clean_id)
                return False, 404, "Node heartbeat expired — re-register required"
            if not constant_time_equals(node.heartbeat_token_hash, _hash_token(heartbeat_token.strip())):
                return False, 403, "Invalid heartbeat token"

            node.last_heartbeat = now
            node.expires_at = now + self._heartbeat_ttl
            self._persist_upsert(node)
            return True, 200, "ok"

    def deregister_node(
        self,
        node_id: str,
        heartbeat_token: Optional[str] = None,
        *,
        admin_override: bool = False,
    ) -> tuple[bool, int, str]:
        """Remove a node immediately on clean shutdown or admin revocation."""
        clean_id = (node_id or "").strip()
        if not clean_id:
            return False, 400, "node_id is required"

        with self._lock:
            self._maybe_sync_from_supabase(time.time())
            node = self._nodes.get(clean_id)
            if not node:
                return False, 404, "Node not found"
            if not admin_override:
                if not heartbeat_token or not constant_time_equals(
                    node.heartbeat_token_hash, _hash_token(heartbeat_token.strip())
                ):
                    return False, 403, "Invalid heartbeat token"

            self._remove_local_and_remote(clean_id)

        logger.info("Compute node deregistered", extra={"node_id": clean_id})
        return True, 200, "deregistered"

    def list_active_nodes(
        self,
        task_type: Optional[str] = None,
        now: Optional[float] = None,
    ) -> list[ComputeNode]:
        """Return active, non-expired nodes sorted by tier priority and freshness."""
        ts = now if now is not None else time.time()
        with self._lock:
            self._maybe_sync_from_supabase(ts)
            expired_ids = [nid for nid, n in self._nodes.items() if n.is_expired(ts)]
            for nid in expired_ids:
                self._remove_local_and_remote(nid)

            nodes = list(self._nodes.values())
            if task_type:
                tt = task_type.strip().lower()
                matched = [n for n in nodes if tt in n.task_types]
                if not matched and tt != "default":
                    matched = [n for n in nodes if "default" in n.task_types]
                nodes = matched

            nodes.sort(
                key=lambda n: (
                    _DEFAULT_TIER_PRIORITY.get(n.node_type, 99),
                    -n.priority_weight,
                    -n.last_heartbeat,
                )
            )
            return nodes

    def public_summary(self) -> list[dict[str, Any]]:
        """Sanitized status suitable for /health, /providers, and /nodes."""
        now = time.time()
        return [n.sanitized_summary(now) for n in self.list_active_nodes(now=now)]

    def count_local_active_nodes(self, now: Optional[float] = None) -> int:
        """Non-blocking count of in-memory non-expired compute nodes (no remote sync)."""
        ts = now if now is not None else time.time()
        with self._lock:
            return sum(1 for n in self._nodes.values() if not n.is_expired(ts))

    # ── Supabase persistence helpers ──────────────────────────────────────────

    def _persist_upsert(self, node: ComputeNode) -> None:
        if not self._supabase:
            return
        try:
            self._supabase.table(self._table_name).upsert(
                node.to_db_row(), on_conflict="node_id"
            ).execute()
        except Exception as e:
            logger.warning(f"NodeRegistry Supabase upsert failed: {e}")

    def _remove_local_and_remote(self, node_id: str) -> None:
        self._nodes.pop(node_id, None)
        if not self._supabase:
            return
        try:
            self._supabase.table(self._table_name).delete().eq("node_id", node_id).execute()
        except Exception as e:
            logger.warning(f"NodeRegistry Supabase delete failed: {e}")

    def _maybe_sync_from_supabase(self, now: float) -> None:
        if not self._supabase:
            return
        if (now - self._last_sync) < self._cache_ttl:
            return
        self._last_sync = now
        try:
            resp = (
                self._supabase.table(self._table_name)
                .select("*")
                .gt("expires_at", now)
                .execute()
            )
            rows = getattr(resp, "data", None) or []
            synced: dict[str, ComputeNode] = {}
            for row in rows:
                try:
                    n = ComputeNode.from_db_row(row)
                    if not n.is_expired(now):
                        synced[n.node_id] = n
                except Exception:
                    continue
            self._nodes = synced
        except Exception as e:
            logger.warning(f"NodeRegistry Supabase sync failed (keeping cache): {e}")


_registry_instance: Optional[NodeRegistry] = None
_registry_lock = threading.Lock()


def get_node_registry() -> NodeRegistry:
    """Get or create the global NodeRegistry singleton."""
    global _registry_instance
    if _registry_instance is None:
        with _registry_lock:
            if _registry_instance is None:
                _registry_instance = NodeRegistry()
    return _registry_instance


def reset_node_registry() -> None:
    """Reset singleton (intended for test isolation)."""
    global _registry_instance
    with _registry_lock:
        _registry_instance = None


def get_active_node_count_nonblocking() -> int:
    """Return local active node count without initializing registry or syncing Supabase."""
    inst = _registry_instance
    if inst is None:
        return 0
    return inst.count_local_active_nodes()
