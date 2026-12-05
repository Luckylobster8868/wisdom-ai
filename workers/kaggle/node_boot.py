"""
WISDOM — Kaggle Ephemeral GPU Inference Node Boot
==================================================
Run inside a Kaggle GPU notebook to lend temporary inference capacity to WISDOM.
Uses Kaggle Secrets (or env vars):
  - WISDOM_BACKEND_URL       (e.g. https://wisdom-ai-99q1.onrender.com)
  - NODE_REGISTRATION_SECRET (shared backend registration token — NEVER Supabase service_role)
  - MODEL_ID                 (e.g. qwen2.5-7b-instruct)
  - LLAMA_MODEL_PATH         (optional GGUF path; if set, launches llama-server on 127.0.0.1)
  - UPSTREAM_URL             (default http://127.0.0.1:8081)
"""

from __future__ import annotations

import os
import socket
import uuid

from workers.common.node_agent import run_worker_node


def _get_secret(name: str, default: str = "") -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient
        return (UserSecretsClient().get_secret(name) or default).strip()
    except Exception:
        return default


def main() -> None:
    backend_url = _get_secret("WISDOM_BACKEND_URL")
    reg_secret  = _get_secret("NODE_REGISTRATION_SECRET")
    if not backend_url or not reg_secret:
        raise SystemExit("WISDOM_BACKEND_URL and NODE_REGISTRATION_SECRET must be configured.")

    model_id    = _get_secret("MODEL_ID", "wisdom-kaggle-gpu")
    upstream    = _get_secret("UPSTREAM_URL", "http://127.0.0.1:8081")
    proxy_port  = int(_get_secret("NODE_PROXY_PORT", "8080"))
    tunnel_mode = _get_secret("NODE_TUNNEL_MODE", "cloudflared")
    public_url  = _get_secret("NODE_PUBLIC_URL", "")
    model_path  = _get_secret("LLAMA_MODEL_PATH", "")
    node_id     = _get_secret("NODE_ID", f"kaggle-{socket.gethostname()}-{uuid.uuid4().hex[:6]}")
    task_types  = [
        t.strip()
        for t in _get_secret("NODE_TASK_TYPES", "default,reasoning,coding,planning,fast").split(",")
        if t.strip()
    ]

    local_cmd = None
    if model_path:
        llama_bin = _get_secret("LLAMA_SERVER_BIN", "llama-server")
        ctx = _get_secret("NODE_MAX_CONTEXT", "8192")
        ngl = _get_secret("LLAMA_GPU_LAYERS", "99")
        local_cmd = [
            llama_bin,
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", "8081",
            "-c", ctx,
            "-ngl", ngl,
        ]

    run_worker_node(
        node_type="kaggle",
        node_id=node_id,
        backend_url=backend_url,
        registration_secret=reg_secret,
        model_id=model_id,
        upstream_url=upstream,
        proxy_port=proxy_port,
        task_types=task_types,
        max_context=int(_get_secret("NODE_MAX_CONTEXT", "8192")),
        public_url=public_url,
        tunnel_mode=tunnel_mode,
        local_server_cmd=local_cmd,
    )


if __name__ == "__main__":
    main()
