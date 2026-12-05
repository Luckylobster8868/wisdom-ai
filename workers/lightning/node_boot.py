"""
WISDOM — Lightning AI Studio Inference Node Boot
=================================================
Run inside a Lightning AI Studio to connect temporary GPU inference to WISDOM.
Env vars:
  - WISDOM_BACKEND_URL
  - NODE_REGISTRATION_SECRET
  - MODEL_ID                 (default: wisdom-lightning-gpu)
  - LLAMA_MODEL_PATH         (optional GGUF path to launch llama-server on 127.0.0.1)
  - UPSTREAM_URL             (default: http://127.0.0.1:8081)
  - NODE_PUBLIC_URL          (optional Lightning exposed HTTPS URL if not using cloudflared)
"""

from __future__ import annotations

import os
import socket
import uuid

from workers.common.node_agent import run_worker_node


def main() -> None:
    backend_url = os.getenv("WISDOM_BACKEND_URL", "").strip()
    reg_secret  = os.getenv("NODE_REGISTRATION_SECRET", "").strip()
    if not backend_url or not reg_secret:
        raise SystemExit("WISDOM_BACKEND_URL and NODE_REGISTRATION_SECRET must be set.")

    model_id    = os.getenv("MODEL_ID", "wisdom-lightning-gpu").strip()
    upstream    = os.getenv("UPSTREAM_URL", "http://127.0.0.1:8081").strip()
    proxy_port  = int(os.getenv("NODE_PROXY_PORT", "8080"))
    tunnel_mode = os.getenv("NODE_TUNNEL_MODE", "cloudflared").strip()
    public_url  = os.getenv("NODE_PUBLIC_URL", "").strip()
    model_path  = os.getenv("LLAMA_MODEL_PATH", "").strip()
    max_ctx     = int(os.getenv("NODE_MAX_CONTEXT", "8192"))
    node_id     = os.getenv("NODE_ID", f"lightning-{socket.gethostname()}-{uuid.uuid4().hex[:6]}").strip()
    task_types  = [
        t.strip()
        for t in os.getenv("NODE_TASK_TYPES", "default,reasoning,coding,planning,fast").split(",")
        if t.strip()
    ]

    local_cmd = None
    if model_path:
        llama_bin = os.getenv("LLAMA_SERVER_BIN", "llama-server").strip()
        ngl = os.getenv("LLAMA_GPU_LAYERS", "99").strip()
        local_cmd = [
            llama_bin,
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", "8081",
            "-c", str(max_ctx),
            "-ngl", ngl,
        ]

    run_worker_node(
        node_type="lightning",
        node_id=node_id,
        backend_url=backend_url,
        registration_secret=reg_secret,
        model_id=model_id,
        upstream_url=upstream,
        proxy_port=proxy_port,
        task_types=task_types,
        max_context=max_ctx,
        public_url=public_url,
        tunnel_mode=tunnel_mode,
        local_server_cmd=local_cmd,
    )


if __name__ == "__main__":
    main()
