"""
WISDOM — Shared Compute Node Agent
===================================
Provides:
  1. Authenticated OpenAI-compatible reverse proxy around a localhost-only
     inference server (llama-server, vLLM, or Ollama bound to 127.0.0.1).
     Prevents exposing unauthenticated inference endpoints publicly.
  2. Free HTTPS tunnel management (cloudflared quick tunnel or pyngrok).
  3. Restricted node registration + periodic heartbeat + clean deregistration
     with WISDOM's backend (/nodes/register, /nodes/heartbeat, /nodes/deregister).

Workers NEVER hold Supabase service_role credentials.
"""

from __future__ import annotations

import atexit
import hmac
import os
import re
import secrets
import shutil
import signal
import subprocess
import threading
import time
from typing import Any, Optional

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route


def _const_eq(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def _check_bearer(request: Request, expected_token: str) -> bool:
    auth = request.headers.get("authorization", "")
    parts = auth.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    return _const_eq(parts[1].strip(), expected_token)


def create_authenticated_proxy_app(
    upstream_base_url: str,
    inference_token: str,
    model_id: str,
    request_timeout_sec: float = 120.0,
) -> Starlette:
    """
    Create a Starlette ASGI app requiring `Authorization: Bearer <inference_token>`
    for /v1/models and /v1/chat/completions, forwarding to localhost upstream.
    """
    upstream = upstream_base_url.rstrip("/")

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "model": model_id})

    async def list_models(request: Request) -> JSONResponse:
        if not _check_bearer(request, inference_token):
            return JSONResponse(
                {"error": {"message": "Unauthorized", "type": "authentication_error"}},
                status_code=401,
            )
        return JSONResponse({
            "object": "list",
            "data": [{"id": model_id, "object": "model", "owned_by": "wisdom-node"}],
        })

    async def chat_completions(request: Request) -> JSONResponse:
        if not _check_bearer(request, inference_token):
            return JSONResponse(
                {"error": {"message": "Unauthorized", "type": "authentication_error"}},
                status_code=401,
            )
        try:
            payload = await request.json()
        except Exception:
            return JSONResponse(
                {"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}},
                status_code=400,
            )

        payload.setdefault("model", model_id)
        if payload.get("stream"):
            client = httpx.AsyncClient(
                timeout=request_timeout_sec,
                follow_redirects=False,
                trust_env=False,
            )
            stream_cm = client.stream(
                "POST",
                f"{upstream}/v1/chat/completions",
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            try:
                resp = await stream_cm.__aenter__()
            except httpx.TimeoutException:
                await client.aclose()
                return JSONResponse(
                    {"error": {"message": "Upstream inference timed out", "type": "timeout_error"}},
                    status_code=504,
                )
            except Exception as e:
                await client.aclose()
                return JSONResponse(
                    {"error": {"message": f"Upstream inference error: {e}", "type": "upstream_error"}},
                    status_code=502,
                )

            if resp.status_code >= 400:
                err_status = resp.status_code
                try:
                    raw = await resp.aread()
                    err_body = raw.decode("utf-8", errors="replace")
                except Exception:
                    err_body = ""
                finally:
                    await stream_cm.__aexit__(None, None, None)
                    await client.aclose()
                return JSONResponse(
                    {"error": {"message": err_body or f"Upstream HTTP {err_status}", "type": "upstream_error"}},
                    status_code=err_status,
                )

            async def _relay_sse():
                try:
                    async for chunk in resp.aiter_bytes():
                        yield chunk
                finally:
                    await stream_cm.__aexit__(None, None, None)
                    await client.aclose()

            return StreamingResponse(
                _relay_sse(),
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "text/event-stream"),
            )

        try:
            async with httpx.AsyncClient(
                timeout=request_timeout_sec,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                resp = await client.post(
                    f"{upstream}/v1/chat/completions",
                    json=payload,
                    headers={"Content-Type": "application/json"},
                )
            try:
                body = resp.json()
            except ValueError:
                return JSONResponse(
                    {"error": {"message": "Upstream returned non-JSON response", "type": "upstream_error"}},
                    status_code=502,
                )
            return JSONResponse(body, status_code=resp.status_code)
        except httpx.TimeoutException:
            return JSONResponse(
                {"error": {"message": "Upstream inference timed out", "type": "timeout_error"}},
                status_code=504,
            )
        except Exception as e:
            return JSONResponse(
                {"error": {"message": f"Upstream inference error: {e}", "type": "upstream_error"}},
                status_code=502,
            )

    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/v1/models", list_models, methods=["GET"]),
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        ]
    )


def wait_for_upstream(upstream_base_url: str, timeout_sec: float = 60.0) -> bool:
    """Poll localhost upstream /health or /v1/models until ready."""
    base = upstream_base_url.rstrip("/")
    deadline = time.time() + timeout_sec
    with httpx.Client(timeout=2.0, trust_env=False) as client:
        while time.time() < deadline:
            for path in ("/health", "/v1/models"):
                try:
                    r = client.get(f"{base}{path}")
                    if r.status_code < 500:
                        return True
                except Exception:
                    pass
            time.sleep(1.0)
    return False


def start_cloudflared_tunnel(
    local_port: int,
    timeout_sec: float = 30.0,
) -> tuple[subprocess.Popen, str]:
    """Start a free trycloudflare.com HTTPS tunnel targeting 127.0.0.1:<local_port>."""
    binary = shutil.which("cloudflared")
    if not binary:
        raise RuntimeError("cloudflared binary not found in PATH")

    proc = subprocess.Popen(
        [binary, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{local_port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    deadline = time.time() + timeout_sec
    assert proc.stdout is not None
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                break
            time.sleep(0.1)
            continue
        match = pattern.search(line)
        if match:
            return proc, match.group(0)

    proc.terminate()
    raise RuntimeError("Timed out waiting for cloudflared public HTTPS URL")


def start_ngrok_tunnel(local_port: int, token: Optional[str] = None) -> str:
    """Start an HTTPS ngrok tunnel targeting 127.0.0.1:<local_port>."""
    from pyngrok import ngrok
    if token:
        ngrok.set_auth_token(token)
    tunnel = ngrok.connect(local_port, "http", bind_tls=True)
    return str(tunnel.public_url).rstrip("/")


class NodeRegistrationClient:
    """Manages backend registration, periodic heartbeats, and clean deregistration."""

    def __init__(
        self,
        *,
        backend_url: str,
        registration_secret: str,
        node_id: str,
        node_type: str,
        base_url: str,
        model_id: str,
        inference_token: str,
        task_types: Optional[list[str]] = None,
        max_context: int = 8_192,
        heartbeat_interval_sec: int = 25,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.backend_url = backend_url.rstrip("/")
        self.registration_secret = registration_secret
        self.node_id = node_id
        self.node_type = node_type
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.inference_token = inference_token
        self.task_types = task_types or ["default"]
        self.max_context = max_context
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self.metadata = metadata or {}
        self.heartbeat_token = ""
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def register(self) -> dict[str, Any]:
        resp = httpx.post(
            f"{self.backend_url}/nodes/register",
            json={
                "node_id": self.node_id,
                "node_type": self.node_type,
                "base_url": self.base_url,
                "model_id": self.model_id,
                "inference_token": self.inference_token,
                "task_types": self.task_types,
                "max_context": self.max_context,
                "metadata": self.metadata,
            },
            headers={"X-Node-Registration-Secret": self.registration_secret},
            timeout=15.0,
        )
        resp.raise_for_status()
        data = resp.json()
        self.heartbeat_token = data["heartbeat_token"]
        return data

    def heartbeat_once(self) -> int:
        if not self.heartbeat_token:
            self.register()
            return 200
        resp = httpx.post(
            f"{self.backend_url}/nodes/heartbeat",
            json={"node_id": self.node_id},
            headers={"X-Node-Heartbeat-Token": self.heartbeat_token},
            timeout=10.0,
        )
        if resp.status_code == 404:
            self.register()
            return 200
        resp.raise_for_status()
        return resp.status_code

    def start_heartbeat_loop(self) -> None:
        if self._thread and self._thread.is_alive():
            return

        def _loop() -> None:
            while not self._stop_event.wait(self.heartbeat_interval_sec):
                try:
                    self.heartbeat_once()
                except Exception as e:
                    print(f"[node_agent] heartbeat error: {e}")

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def deregister(self) -> None:
        self._stop_event.set()
        if not self.heartbeat_token:
            return
        try:
            httpx.post(
                f"{self.backend_url}/nodes/deregister",
                json={"node_id": self.node_id},
                headers={"X-Node-Heartbeat-Token": self.heartbeat_token},
                timeout=8.0,
            )
        except Exception:
            pass


def run_worker_node(
    *,
    node_type: str,
    node_id: str,
    backend_url: str,
    registration_secret: str,
    model_id: str,
    upstream_url: str,
    proxy_port: int = 8080,
    task_types: Optional[list[str]] = None,
    max_context: int = 8_192,
    public_url: str = "",
    tunnel_mode: str = "cloudflared",
    local_server_cmd: Optional[list[str]] = None,
) -> None:
    """
    Launch local inference server (optional), wrap it in an authenticated
    localhost proxy, open HTTPS tunnel (if public_url not supplied), register
    with WISDOM, and keep heartbeating until interrupted.
    """
    import uvicorn

    inference_token = secrets.token_urlsafe(32)
    server_proc: Optional[subprocess.Popen] = None
    tunnel_proc: Optional[subprocess.Popen] = None
    client: Optional[NodeRegistrationClient] = None

    def _cleanup(*_args: Any) -> None:
        if client is not None:
            client.deregister()
        for proc in (tunnel_proc, server_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()

    atexit.register(_cleanup)
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _cleanup)
        except Exception:
            pass

    if local_server_cmd:
        server_proc = subprocess.Popen(local_server_cmd)
        if not wait_for_upstream(upstream_url, timeout_sec=120.0):
            _cleanup()
            raise RuntimeError(f"Local inference server did not become ready at {upstream_url}")
    else:
        if not wait_for_upstream(upstream_url, timeout_sec=15.0):
            raise RuntimeError(f"Upstream inference server unreachable at {upstream_url}")

    app = create_authenticated_proxy_app(upstream_url, inference_token, model_id)
    uv_config = uvicorn.Config(app, host="127.0.0.1", port=proxy_port, log_level="warning")
    uv_server = uvicorn.Server(uv_config)
    # uvicorn runs inside a background thread; skip main-thread-only signal setup
    uv_server.install_signal_handlers = lambda: None

    def _shutdown(*_args: Any) -> None:
        uv_server.should_exit = True
        _cleanup()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _shutdown)
        except Exception:
            pass

    uv_thread = threading.Thread(target=uv_server.run, daemon=True)
    uv_thread.start()

    if not wait_for_upstream(f"http://127.0.0.1:{proxy_port}", timeout_sec=15.0):
        _cleanup()
        raise RuntimeError("Authenticated proxy failed to start")

    resolved_public = public_url.strip().rstrip("/")
    if not resolved_public:
        if tunnel_mode == "ngrok":
            resolved_public = start_ngrok_tunnel(proxy_port, os.getenv("NGROK_TOKEN"))
        else:
            tunnel_proc, resolved_public = start_cloudflared_tunnel(proxy_port)

    client = NodeRegistrationClient(
        backend_url=backend_url,
        registration_secret=registration_secret,
        node_id=node_id,
        node_type=node_type,
        base_url=resolved_public,
        model_id=model_id,
        inference_token=inference_token,
        task_types=task_types or ["default", "reasoning", "coding"],
        max_context=max_context,
    )
    reg = client.register()
    print(f"[{node_type}] Registered node '{node_id}' ({model_id}) -> TTL {reg.get('ttl_sec')}s")
    client.start_heartbeat_loop()

    try:
        while uv_thread.is_alive():
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        uv_server.should_exit = True
        _cleanup()
