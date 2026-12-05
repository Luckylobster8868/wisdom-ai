"""
WISDOM — Optional Android Termux Inference Node Boot
=====================================================
Connects an Android phone running Termux + llama.cpp (`llama-server`) as an
OPTIONAL edge compute node. WISDOM never depends on this node being online.

Termux setup:
  pkg install llama-cpp cloudflared python
  pip install starlette uvicorn httpx
  export WISDOM_BACKEND_URL=https://<your-wisdom-backend>
  export NODE_REGISTRATION_SECRET=<your-secret>
  export LLAMA_MODEL_PATH=~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf
  python -m workers.termux.node_boot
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

    model_id    = os.getenv("MODEL_ID", "wisdom-termux-edge").strip()
    upstream    = os.getenv("UPSTREAM_URL", "http://127.0.0.1:8081").strip()
    proxy_port  = int(os.getenv("NODE_PROXY_PORT", "8080"))
    tunnel_mode = os.getenv("NODE_TUNNEL_MODE", "cloudflared").strip()
    public_url  = os.getenv("NODE_PUBLIC_URL", "").strip()
    model_path  = os.getenv("LLAMA_MODEL_PATH", "").strip()
    max_ctx     = int(os.getenv("NODE_MAX_CONTEXT", "4096"))
    threads     = os.getenv("TERMUX_THREADS", "4").strip()
    node_id     = os.getenv("NODE_ID", f"termux-{socket.gethostname()}-{uuid.uuid4().hex[:6]}").strip()
    task_types  = [
        t.strip()
        for t in os.getenv("NODE_TASK_TYPES", "fast,default").split(",")
        if t.strip()
    ]

    local_cmd = None
    if model_path:
        llama_bin = os.getenv("LLAMA_SERVER_BIN", "llama-server").strip()
        local_cmd = [
            llama_bin,
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", "8081",
            "-c", str(max_ctx),
            "-t", threads,
        ]

    run_worker_node(
        node_type="termux",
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
