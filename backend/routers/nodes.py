"""
WISDOM — Distributed Compute Node Registration & Heartbeat Router
=================================================================
Allows ephemeral compute workers (Kaggle, Lightning, optional Termux) to
register securely with WISDOM without holding Supabase service_role keys.
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from backend.providers.node_registry import get_node_registry
from security.auth import extract_bearer_token, is_production, verify_shared_secret

router = APIRouter(prefix="/nodes", tags=["compute-nodes"])


class NodeRegisterRequest(BaseModel):
    node_id:         str = Field(..., min_length=1, max_length=128)
    node_type:       str = Field(..., description="kaggle | lightning | termux | custom")
    base_url:        str = Field(..., min_length=8, max_length=512)
    model_id:        str = Field(..., min_length=1, max_length=200)
    inference_token: str = Field(..., min_length=16, max_length=512)
    task_types:      list[str] = Field(default_factory=lambda: ["default"])
    max_context:     int = Field(default=8_192, ge=512, le=1_000_000)
    priority_weight: int = Field(default=0, ge=-100, le=100)
    metadata:        dict[str, Any] = Field(default_factory=dict)


class NodeHeartbeatRequest(BaseModel):
    node_id: str = Field(..., min_length=1, max_length=128)


class NodeDeregisterRequest(BaseModel):
    node_id: str = Field(..., min_length=1, max_length=128)


def _require_registration_secret(
    x_node_registration_secret: Optional[str],
    authorization: Optional[str],
) -> None:
    provided = x_node_registration_secret or extract_bearer_token(authorization)
    ok, err = verify_shared_secret(provided, "NODE_REGISTRATION_SECRET", min_length=12)
    if not ok:
        status = 503 if "not configured" in err or "placeholder" in err else 403
        raise HTTPException(status_code=status, detail=err)


@router.post("/register")
async def register_compute_node(
    req: NodeRegisterRequest,
    x_node_registration_secret: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
) -> dict:
    """Register or refresh an ephemeral compute node and issue a scoped heartbeat token."""
    _require_registration_secret(x_node_registration_secret, authorization)

    registry = get_node_registry()
    node, hb_token, err = registry.register_node(
        node_id=req.node_id,
        node_type=req.node_type,
        base_url=req.base_url,
        model_id=req.model_id,
        inference_token=req.inference_token,
        task_types=req.task_types,
        max_context=req.max_context,
        priority_weight=req.priority_weight,
        metadata=req.metadata,
    )
    if not node:
        raise HTTPException(status_code=400, detail=err)

    return {
        "status": "ok",
        "node_id": node.node_id,
        "node_type": node.node_type,
        "model_id": node.model_id,
        "heartbeat_token": hb_token,
        "ttl_sec": registry._heartbeat_ttl,
    }


@router.post("/heartbeat")
async def heartbeat_compute_node(
    req: NodeHeartbeatRequest,
    x_node_heartbeat_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
) -> dict:
    """Renew an active node's TTL using its scoped heartbeat_token."""
    token = x_node_heartbeat_token or extract_bearer_token(authorization)
    ok, status_code, msg = get_node_registry().heartbeat(req.node_id, token)
    if not ok:
        raise HTTPException(status_code=status_code, detail=msg)
    return {"status": "ok", "node_id": req.node_id}


@router.post("/deregister")
async def deregister_compute_node(
    req: NodeDeregisterRequest,
    x_node_heartbeat_token: Optional[str] = Header(None),
    x_admin_secret: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
) -> dict:
    """Deregister a node cleanly using its heartbeat token or ADMIN_SECRET."""
    admin_ok, _ = verify_shared_secret(x_admin_secret, "ADMIN_SECRET", min_length=8)
    token = x_node_heartbeat_token or extract_bearer_token(authorization)
    ok, status_code, msg = get_node_registry().deregister_node(
        req.node_id,
        heartbeat_token=token,
        admin_override=admin_ok,
    )
    if not ok:
        raise HTTPException(status_code=status_code, detail=msg)
    return {"status": "ok", "node_id": req.node_id}


@router.get("")
async def list_compute_nodes(
    x_admin_secret: Optional[str] = Header(None),
    secret: str = "",
) -> dict:
    """List active compute nodes (sanitized — URLs and tokens are redacted)."""
    if secret and not x_admin_secret and is_production():
        raise HTTPException(403, "Pass X-Admin-Secret header instead of query parameter in production")
    ok, err = verify_shared_secret(x_admin_secret or secret, "ADMIN_SECRET", min_length=8)
    if not ok:
        status = 503 if "not configured" in err or "placeholder" in err else 403
        raise HTTPException(status_code=status, detail=err)

    nodes = get_node_registry().public_summary()
    return {"active_count": len(nodes), "nodes": nodes}
