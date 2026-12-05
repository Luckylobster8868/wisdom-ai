"""FastAPI route-level integration tests for auth, SSRF, and node lifecycle."""

import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import connectors
from backend.models.schemas import ChatResponse, ResponseStatus
from backend.providers.node_registry import NodeRegistry, reset_node_registry
from backend.routers import (
    admin,
    agent_progress,
    chat,
    codegen,
    documents,
    generate,
    health,
    images,
    nodes,
    openai_compat,
    quantum,
    stream,
    transcribe,
)


def _build_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(health.router)
    app.include_router(admin.router, prefix="/admin")
    app.include_router(openai_compat.router)
    app.include_router(nodes.router)
    app.include_router(chat.router)
    app.include_router(stream.router)
    app.include_router(generate.router)
    app.include_router(codegen.router)
    app.include_router(images.router)
    app.include_router(transcribe.router)
    app.include_router(documents.router)
    app.include_router(quantum.router)
    app.include_router(connectors.router, prefix="/connectors")
    app.include_router(agent_progress.router)

    fake_router = MagicMock()
    fake_router.get_status.return_value = {"groq": {"available": True}, "compute_nodes": {"active_count": 0, "nodes": []}}
    fake_router.generate.return_value = (
        "## main.py\n```python\nprint('hello wisdom')\n```\n"
    )
    fake_pipeline = SimpleNamespace(
        get_ai_stats=lambda: {"episodic_memory": 0, "knowledge_base": {"total_facts": 0}},
        smart_cache=SimpleNamespace(stats=lambda: {}),
        deep_engine=SimpleNamespace(quantum=SimpleNamespace(backend_status=lambda: {})),
        router=fake_router,
        process=AsyncMock(
            return_value=ChatResponse(
                status=ResponseStatus.OK,
                response="Authenticated legacy reply",
                response_id="resp-123",
                verified=True,
                verification_score=9,
            )
        ),
        memory=SimpleNamespace(
            ingest_document=MagicMock(),
            retrieve=MagicMock(return_value=[]),
            count=MagicMock(return_value=1),
        ),
        learner=SimpleNamespace(_extract_facts=MagicMock(return_value=[])),
        kb=SimpleNamespace(store=MagicMock(), stats=MagicMock(return_value={"total_facts": 0})),
        reflection=SimpleNamespace(record_feedback=MagicMock()),
        _stream_reasoning=lambda *a, **kw: None,
        _classify_query=lambda *a, **kw: ("chat", "simple"),
        groq=SimpleNamespace(generate_stream=lambda *a, **kw: iter(())),
    )
    app.state.pipeline = fake_pipeline
    return app


class TestAPIRoutes(unittest.TestCase):
    def setUp(self):
        reset_node_registry()
        self.app = _build_test_app()
        self.client = TestClient(self.app)
        # Clear rate limiter state between tests
        from backend.providers.openai_compat_service import _rate_limiter
        _rate_limiter._buckets.clear()

    def test_health_endpoint(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("status", body)
        self.assertIn("compute_nodes_active", body)

    def test_v1_models_and_chat_completions_auth_matrix(self):
        # 1. Missing API_KEYS env var -> 503 fail-closed
        with patch.dict(os.environ, {"OPENAI_COMPAT_REQUIRE_AUTH": "true", "API_KEYS": ""}, clear=False):
            r_models = self.client.get("/v1/models")
            r_chat = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(r_models.status_code, 503)
            self.assertEqual(r_chat.status_code, 503)

        with patch.dict(
            os.environ,
            {"OPENAI_COMPAT_REQUIRE_AUTH": "true", "API_KEYS": "valid-test-key-1234"},
            clear=False,
        ):
            # 2. No key -> 401
            self.assertEqual(self.client.get("/v1/models").status_code, 401)
            self.assertEqual(
                self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}).status_code,
                401,
            )

            # 3. Wrong key -> 401
            self.assertEqual(
                self.client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code,
                401,
            )
            self.assertEqual(
                self.client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer wrong"},
                    json={"messages": [{"role": "user", "content": "hi"}]},
                ).status_code,
                401,
            )

            # 4. Malformed body -> 422
            self.assertEqual(
                self.client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer valid-test-key-1234"},
                    json={"model": "wisdom-router"},
                ).status_code,
                422,
            )

            # 5. Valid key -> 200
            r_ok_models = self.client.get("/v1/models", headers={"Authorization": "Bearer valid-test-key-1234"})
            self.assertEqual(r_ok_models.status_code, 200)
            self.assertIn("wisdom-router", [m["id"] for m in r_ok_models.json()["data"]])

            fake_router = MagicMock()
            fake_router.generate.return_value = "Authenticated Wisdom reply."
            with patch("backend.routers.openai_compat.get_router", return_value=fake_router):
                r_ok_chat = self.client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer valid-test-key-1234"},
                    json={"model": "wisdom-router", "messages": [{"role": "user", "content": "Hello"}]},
                )
                self.assertEqual(r_ok_chat.status_code, 200)
                self.assertEqual(r_ok_chat.json()["choices"][0]["message"]["content"], "Authenticated Wisdom reply.")

                # Streaming SSE works when authenticated
                r_stream = self.client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer valid-test-key-1234"},
                    json={"model": "wisdom-router", "messages": [{"role": "user", "content": "Hello"}], "stream": True},
                )
                self.assertEqual(r_stream.status_code, 200)
                self.assertIn("data: [DONE]", r_stream.text)

    def test_nodes_routes_auth_ssrf_and_lifecycle(self):
        reg = NodeRegistry(heartbeat_ttl_sec=60, resolve_dns=False)
        with patch("backend.routers.nodes.get_node_registry", return_value=reg):
            # Missing NODE_REGISTRATION_SECRET -> 503
            with patch.dict(os.environ, {"NODE_REGISTRATION_SECRET": ""}, clear=False):
                r = self.client.post("/nodes/register", json={
                    "node_id": "k1", "node_type": "kaggle",
                    "base_url": "https://k1.trycloudflare.com",
                    "model_id": "qwen2.5-7b", "inference_token": "a" * 24,
                })
                self.assertEqual(r.status_code, 503)

            env = {
                "NODE_REGISTRATION_SECRET": "reg-secret-strong-123456",
                "ADMIN_SECRET": "admin-secret-strong-1234",
            }
            with patch.dict(os.environ, env, clear=False):
                # Invalid registration secret -> 403
                r_bad = self.client.post(
                    "/nodes/register",
                    headers={"X-Node-Registration-Secret": "wrong"},
                    json={
                        "node_id": "k1", "node_type": "kaggle",
                        "base_url": "https://k1.trycloudflare.com",
                        "model_id": "qwen2.5-7b", "inference_token": "a" * 24,
                    },
                )
                self.assertEqual(r_bad.status_code, 403)

                # SSRF URL rejected -> 400
                r_ssrf = self.client.post(
                    "/nodes/register",
                    headers={"X-Node-Registration-Secret": "reg-secret-strong-123456"},
                    json={
                        "node_id": "k1", "node_type": "kaggle",
                        "base_url": "https://169.254.169.254",
                        "model_id": "qwen2.5-7b", "inference_token": "a" * 24,
                    },
                )
                self.assertEqual(r_ssrf.status_code, 400)

                # Malformed body -> 422
                r_mal = self.client.post(
                    "/nodes/register",
                    headers={"X-Node-Registration-Secret": "reg-secret-strong-123456"},
                    json={"node_id": "k1"},
                )
                self.assertEqual(r_mal.status_code, 422)

                # Valid registration -> 200 + scoped heartbeat token
                r_ok = self.client.post(
                    "/nodes/register",
                    headers={"X-Node-Registration-Secret": "reg-secret-strong-123456"},
                    json={
                        "node_id": "kaggle-1", "node_type": "kaggle",
                        "base_url": "https://k1.trycloudflare.com",
                        "model_id": "qwen2.5-7b", "inference_token": "inf-secret-1234567890",
                    },
                )
                self.assertEqual(r_ok.status_code, 200)
                hb_tok = r_ok.json()["heartbeat_token"]

                # Heartbeat auth checks
                self.assertEqual(self.client.post("/nodes/heartbeat", json={"node_id": "kaggle-1"}).status_code, 401)
                self.assertEqual(
                    self.client.post(
                        "/nodes/heartbeat",
                        headers={"X-Node-Heartbeat-Token": "wrong"},
                        json={"node_id": "kaggle-1"},
                    ).status_code,
                    403,
                )
                self.assertEqual(
                    self.client.post(
                        "/nodes/heartbeat",
                        headers={"X-Node-Heartbeat-Token": hb_tok},
                        json={"node_id": "kaggle-1"},
                    ).status_code,
                    200,
                )

                # GET /nodes requires ADMIN_SECRET and redacts sensitive fields
                self.assertEqual(self.client.get("/nodes").status_code, 403)
                r_list = self.client.get("/nodes", headers={"X-Admin-Secret": "admin-secret-strong-1234"})
                self.assertEqual(r_list.status_code, 200)
                listed = r_list.json()["nodes"][0]
                self.assertNotIn("base_url", listed)
                self.assertNotIn("inference_token", listed)

                # Deregister requires matching node heartbeat token (or admin)
                self.assertEqual(
                    self.client.post(
                        "/nodes/deregister",
                        headers={"X-Node-Heartbeat-Token": "wrong"},
                        json={"node_id": "kaggle-1"},
                    ).status_code,
                    403,
                )
                self.assertEqual(
                    self.client.post(
                        "/nodes/deregister",
                        headers={"X-Node-Heartbeat-Token": hb_tok},
                        json={"node_id": "kaggle-1"},
                    ).status_code,
                    200,
                )
                # Heartbeat after deregister -> 404
                self.assertEqual(
                    self.client.post(
                        "/nodes/heartbeat",
                        headers={"X-Node-Heartbeat-Token": hb_tok},
                        json={"node_id": "kaggle-1"},
                    ).status_code,
                    404,
                )

    def test_kill_and_admin_fail_closed(self):
        with patch.dict(os.environ, {"KILL_SECRET": "change_me", "ADMIN_SECRET": ""}, clear=False):
            self.assertEqual(self.client.post("/kill?secret=change_me").status_code, 503)
            self.assertEqual(self.client.get("/admin/agent-status?secret=change_me").status_code, 503)

        with patch.dict(
            os.environ,
            {
                "WISDOM_AGENT_SECRET": "agent-secret-strong-1234",
                "ADMIN_SECRET": "admin-secret-strong-1234",
            },
            clear=False,
        ):
            # Unauthenticated / wrong secret on agent-register -> 403
            r_bad = self.client.post("/admin/agent-register", json={"url": "https://a.trycloudflare.com", "secret": "wrong"})
            self.assertEqual(r_bad.status_code, 403)
            # SSRF on agent-register -> 400
            r_ssrf = self.client.post(
                "/admin/agent-register",
                json={"url": "http://127.0.0.1:8765", "secret": "agent-secret-strong-1234"},
            )
            self.assertEqual(r_ssrf.status_code, 400)
            # /providers and /metrics require API auth when enabled
            self.assertEqual(self.client.get("/providers").status_code, 503)
            with patch.dict(os.environ, {"REQUIRE_API_KEY": "true", "API_KEYS": "valid-test-key-1234"}, clear=False):
                self.assertEqual(self.client.get("/providers").status_code, 401)
                self.assertEqual(
                    self.client.get("/providers", headers={"Authorization": "Bearer valid-test-key-1234"}).status_code,
                    200,
                )
                self.assertEqual(self.client.get("/metrics").status_code, 401)
                self.assertEqual(
                    self.client.get("/metrics", headers={"Authorization": "Bearer valid-test-key-1234"}).status_code,
                    200,
                )

    def test_legacy_routes_auth_matrix_fail_closed_and_positive(self):
        legacy_cases = [
            ("POST", "/chat", {"json": {"message": "hello wisdom"}}),
            ("POST", "/feedback", {"json": {"response_id": "r1", "rating": 5}}),
            ("POST", "/chat/stream", {"json": {"message": "hello stream"}}),
            ("POST", "/generate/project", {"json": {"description": "CLI tool", "project_name": "demo"}}),
            ("POST", "/generate/file", {"json": {"filename": "a.py", "content": "print(1)"}}),
            ("POST", "/generate/code", {"json": {"task": "hello world", "language": "python"}}),
            ("POST", "/agent/action", {"json": {"action": "notify", "params": {"title": "Hi"}}}),
            ("GET", "/providers", {}),
            ("GET", "/metrics", {}),
            ("GET", "/images/styles", {}),
            ("GET", "/images/themes", {}),
            ("POST", "/images/generate", {"json": {"prompt": "a sunset"}}),
            ("POST", "/transcribe", {"files": {"audio": ("rec.webm", io.BytesIO(b"0" * 1200), "audio/webm")}}),
            ("POST", "/ingest", {"json": {"content": "A" * 80, "title": "Note"}}),
            ("GET", "/memory/count", {}),
            ("GET", "/quantum/backends", {}),
            ("POST", "/quantum/run", {"json": {"task_type": "invalid_task"}}),
            ("GET", "/connectors/status", {}),
        ]

        # 1. Fail-closed by default when API_KEYS is empty (REQUIRE_API_KEY defaults true)
        clean_env = os.environ.copy()
        clean_env.pop("REQUIRE_API_KEY", None)
        clean_env["API_KEYS"] = ""
        with patch.dict(os.environ, clean_env, clear=True):
            for method, path, kwargs in legacy_cases:
                r = self.client.request(method, path, **kwargs)
                self.assertEqual(r.status_code, 503, f"Expected 503 for {method} {path}, got {r.status_code}")

        # 2. Missing/invalid key -> 401; valid Bearer & X-API-Key -> passes auth cleanly
        with patch.dict(
            os.environ,
            {"REQUIRE_API_KEY": "true", "API_KEYS": "valid-test-key-1234", "GROQ_API_KEY": "", "OPENROUTER_API_KEY": ""},
            clear=False,
        ):
            for method, path, kwargs in legacy_cases:
                r_missing = self.client.request(method, path, **kwargs)
                self.assertEqual(r_missing.status_code, 401, f"Missing key should 401 on {method} {path}")
                self.assertEqual(r_missing.headers.get("www-authenticate"), "Bearer")

                r_bad = self.client.request(
                    method,
                    path,
                    headers={"Authorization": "Bearer wrong-key"},
                    **kwargs,
                )
                self.assertEqual(r_bad.status_code, 401, f"Wrong key should 401 on {method} {path}")

            bearer = {"Authorization": "Bearer valid-test-key-1234"}
            xkey = {"X-API-Key": "valid-test-key-1234"}

            self.assertEqual(self.client.post("/chat", headers=bearer, json={"message": "hello"}).status_code, 200)
            self.assertEqual(self.client.post("/chat", headers=xkey, json={"message": "hello"}).status_code, 200)
            self.assertEqual(self.client.post("/feedback", headers=bearer, json={"response_id": "r1", "rating": 5}).status_code, 200)

            r_stream = self.client.post("/chat/stream", headers=bearer, json={"message": "hello stream"})
            self.assertEqual(r_stream.status_code, 200)

            r_proj = self.client.post(
                "/generate/project",
                headers=bearer,
                json={"description": "CLI tool", "project_name": "demo"},
            )
            self.assertEqual(r_proj.status_code, 200)
            self.assertEqual(r_proj.headers.get("content-type"), "application/zip")
            self.assertTrue(self.app.state.pipeline.router.generate.called)

            self.assertEqual(self.client.get("/images/styles", headers=bearer).status_code, 200)
            self.assertEqual(self.client.get("/images/themes", headers=xkey).status_code, 200)

            # Authenticated /transcribe with tiny payload reaches handler logic (200 audio_too_short)
            with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_dummy_key", "CLOUD_CONSENT_DEFAULT": "true"}, clear=False):
                r_tr = self.client.post(
                    "/transcribe",
                    headers=bearer,
                    files={"audio": ("rec.webm", io.BytesIO(b"short"), "audio/webm")},
                )
            self.assertEqual(r_tr.status_code, 200)
            self.assertEqual(r_tr.json().get("error"), "audio_too_short")

            self.assertEqual(self.client.post("/ingest", headers=bearer, json={"content": "A" * 80, "title": "Doc"}).status_code, 200)
            self.assertEqual(self.client.get("/memory/count", headers=xkey).status_code, 200)
            self.assertEqual(self.client.get("/quantum/backends", headers=bearer).status_code, 200)
            self.assertEqual(
                self.client.post("/quantum/run", headers=bearer, json={"task_type": "invalid_task"}).status_code,
                400,
            )
            self.assertEqual(self.client.get("/connectors/status", headers=bearer).status_code, 200)

            r_file = self.client.post("/generate/file", headers=bearer, json={"filename": "../sub/app.py", "content": "print(1)"})
            self.assertEqual(r_file.status_code, 200)
            self.assertIn('filename="app.py"', r_file.headers.get("content-disposition", ""))

            r_code = self.client.post("/generate/code", headers=bearer, json={"task": "hello", "language": "python"})
            self.assertEqual(r_code.status_code, 200)
            self.assertIn("print('hello wisdom')", r_code.json().get("response", ""))

    def test_agent_action_route_security_ssrf_and_proxy(self):
        with patch.dict(
            os.environ,
            {
                "REQUIRE_API_KEY": "true",
                "API_KEYS": "valid-test-key-1234",
                "WISDOM_AGENT_SECRET": "agent-secret-strong-1234",
            },
            clear=False,
        ):
            bearer = {"Authorization": "Bearer valid-test-key-1234"}
            # Offline -> 503
            with patch("backend.routers.agent_progress.get_registered_agent_url", return_value=""):
                r_off = self.client.post("/agent/action", headers=bearer, json={"action": "notify", "params": {}})
                self.assertEqual(r_off.status_code, 503)

            # Weak/missing WISDOM_AGENT_SECRET -> 503
            with patch.dict(os.environ, {"WISDOM_AGENT_SECRET": "change_me"}, clear=False):
                with patch("backend.routers.agent_progress.get_registered_agent_url", return_value="https://agent.trycloudflare.com"):
                    r_weak = self.client.post("/agent/action", headers=bearer, json={"action": "notify", "params": {}})
                    self.assertEqual(r_weak.status_code, 503)

            # SSRF blocked -> 502 (even when ALLOW_INSECURE_NODE_HTTP=true)
            with patch.dict(os.environ, {"ALLOW_INSECURE_NODE_HTTP": "true"}, clear=False):
                with patch("backend.routers.agent_progress.get_registered_agent_url", return_value="http://127.0.0.1:8765"):
                    r_ssrf = self.client.post("/agent/action", headers=bearer, json={"action": "notify", "params": {}})
                    self.assertEqual(r_ssrf.status_code, 502)

            # Redirect blocked (follow_redirects=False) -> 502
            with patch("backend.routers.agent_progress.get_registered_agent_url", return_value="https://agent.trycloudflare.com"), \
                 patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("104.16.132.229", 443))]), \
                 patch("backend.agent_client.httpx.post") as mock_post:
                redir_resp = MagicMock(status_code=302)
                mock_post.return_value = redir_resp
                r_redir = self.client.post("/agent/action", headers=bearer, json={"action": "notify", "params": {}})
                self.assertEqual(r_redir.status_code, 502)
                self.assertFalse(mock_post.call_args.kwargs["follow_redirects"])

                # Valid upstream response -> 200
                ok_resp = MagicMock(status_code=200)
                ok_resp.json.return_value = {"success": True, "output": "Notified"}
                mock_post.return_value = ok_resp
                r_ok = self.client.post("/agent/action", headers=bearer, json={"action": "notify", "params": {"title": "Hi"}})
                self.assertEqual(r_ok.status_code, 200)
                self.assertEqual(r_ok.json().get("output"), "Notified")
                self.assertEqual(mock_post.call_args.kwargs["headers"]["x-secret"], "agent-secret-strong-1234")

    def test_frontend_uses_api_fetch_helper(self):
        html = Path(__file__).resolve().parents[1].joinpath("frontend", "index.html").read_text(encoding="utf-8")
        self.assertIn("function _apiFetch(", html)
        self.assertIn('id="wisdomApiKeyInput"', html)
        for protected_path in ("/chat", "/chat/stream", "/generate/project", "/images/", "/transcribe", "/feedback", "/connectors/"):
            self.assertNotIn(f"fetch(`${{API}}{protected_path}", html)

    def test_device_action_uses_airouter_and_fails_closed_on_weak_secret(self):
        import asyncio
        from backend.orchestrator import SentientPipelineV2

        stub_pipeline = SentientPipelineV2.__new__(SentientPipelineV2)
        stub_router = MagicMock()
        stub_router.generate.return_value = '{"device":"laptop","description":"open app","steps":[]}'
        stub_pipeline.router = stub_router

        with patch("backend.routers.admin.get_registered_agent_url", return_value="https://agent.trycloudflare.com"):
            with patch.dict(os.environ, {"WISDOM_AGENT_SECRET": ""}, clear=False):
                out = asyncio.run(stub_pipeline._execute_device_action("open chrome"))
                self.assertIn("WISDOM_AGENT_SECRET", out["response"])
                self.assertFalse(stub_router.generate.called)

            with patch.dict(os.environ, {"WISDOM_AGENT_SECRET": "strong-agent-secret-9999"}, clear=False):
                with patch("backend.orchestrator._rule_based_intent", return_value=None):
                    out2 = asyncio.run(stub_pipeline._execute_device_action("do something ambiguous"))
                self.assertTrue(stub_router.generate.called)
                self.assertEqual(stub_router.generate.call_args.kwargs.get("task_type"), "agent")

    def test_real_asgi_lifespan_startup_and_production_gates(self):
        from backend.config import cfg, validate_production_security
        from fastapi.routing import APIRoute

        # Production refuses insecure startup configurations
        for bad_env, expected_msg in [
            (
                {
                    "ENVIRONMENT": "production",
                    "REQUIRE_API_KEY": "false",
                    "OPENAI_COMPAT_REQUIRE_AUTH": "true",
                    "API_KEYS": "prod-strong-key-abcdef123456",
                    "CORS_ORIGINS": "https://app.wisdom.example",
                },
                "REQUIRE_API_KEY",
            ),
            (
                {
                    "ENVIRONMENT": "production",
                    "REQUIRE_API_KEY": "true",
                    "OPENAI_COMPAT_REQUIRE_AUTH": "false",
                    "API_KEYS": "prod-strong-key-abcdef123456",
                    "CORS_ORIGINS": "https://app.wisdom.example",
                },
                "OPENAI_COMPAT_REQUIRE_AUTH",
            ),
            (
                {
                    "ENVIRONMENT": "production",
                    "REQUIRE_API_KEY": "true",
                    "OPENAI_COMPAT_REQUIRE_AUTH": "true",
                    "API_KEYS": "",
                    "CORS_ORIGINS": "https://app.wisdom.example",
                },
                "API_KEYS",
            ),
            (
                {
                    "ENVIRONMENT": "production",
                    "REQUIRE_API_KEY": "true",
                    "OPENAI_COMPAT_REQUIRE_AUTH": "true",
                    "API_KEYS": "wisdom_api_key_1",
                    "CORS_ORIGINS": "https://app.wisdom.example",
                },
                "weak",
            ),
            (
                {
                    "ENVIRONMENT": "production",
                    "REQUIRE_API_KEY": "true",
                    "OPENAI_COMPAT_REQUIRE_AUTH": "true",
                    "API_KEYS": "prod-strong-key-abcdef123456",
                    "CORS_ORIGINS": "*",
                },
                "CORS_ORIGINS",
            ),
            (
                {
                    "ENVIRONMENT": "production",
                    "REQUIRE_API_KEY": "true",
                    "OPENAI_COMPAT_REQUIRE_AUTH": "true",
                    "API_KEYS": "prod-strong-key-abcdef123456",
                    "CORS_ORIGINS": "https://app.wisdom.example",
                    "NODE_SKIP_RUNTIME_DNS_CHECK": "true",
                },
                "NODE_SKIP_RUNTIME_DNS_CHECK",
            ),
            (
                {
                    "ENVIRONMENT": "production",
                    "REQUIRE_API_KEY": "true",
                    "OPENAI_COMPAT_REQUIRE_AUTH": "true",
                    "API_KEYS": "prod-strong-key-abcdef123456",
                    "CORS_ORIGINS": "https://app.wisdom.example",
                    "ALLOW_INSECURE_NODE_HTTP": "true",
                },
                "ALLOW_INSECURE_NODE_HTTP",
            ),
        ]:
            with patch.dict(os.environ, bad_env, clear=False):
                with self.assertRaises(RuntimeError) as ctx:
                    validate_production_security()
                self.assertIn(expected_msg, str(ctx.exception))

        # Production with hardened config succeeds
        with patch.dict(
            os.environ,
            {
                "ENVIRONMENT": "production",
                "REQUIRE_API_KEY": "true",
                "OPENAI_COMPAT_REQUIRE_AUTH": "true",
                "API_KEYS": "prod-strong-key-abcdef123456",
                "CORS_ORIGINS": "https://app.wisdom.example",
            },
            clear=False,
        ):
            validate_production_security()

        # Verify actual production app routes & startup
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.dict(
                os.environ,
                {
                    "ENVIRONMENT": "production",
                    "AUTO_LEARN_ENABLED": "false",
                    "GROQ_API_KEY": "gsk_test_dummy_for_startup_only",
                    "CHROMA_PATH": tmpdir,
                    "API_KEYS": "prod-strong-key-abcdef123456",
                    "REQUIRE_API_KEY": "true",
                    "OPENAI_COMPAT_REQUIRE_AUTH": "true",
                    "CORS_ORIGINS": "https://app.wisdom.example",
                },
                clear=False,
            ), patch.object(cfg.providers, "groq_api_key", "gsk_test_dummy_for_startup_only"):
                import backend.main as main_mod

                # Ensure no duplicate (method, path) routes on production app
                seen_routes = set()
                for route in main_mod.app.routes:
                    if isinstance(route, APIRoute):
                        for m in route.methods:
                            pair = (m, route.path)
                            self.assertNotIn(pair, seen_routes, f"Duplicate route mounted: {pair}")
                            seen_routes.add(pair)
                self.assertIn(("POST", "/generate/project"), seen_routes)
                self.assertIn(("POST", "/generate/file"), seen_routes)
                self.assertIn(("POST", "/generate/code"), seen_routes)
                self.assertIn(("POST", "/agent/action"), seen_routes)

                with TestClient(main_mod.app) as live_client:
                    r_health = live_client.get("/health")
                    self.assertEqual(r_health.status_code, 200)
                    h_body = r_health.json()
                    for forbidden in ("build_check", "environment", "smart_cache", "quantum", "memory_docs", "kb_facts"):
                        self.assertNotIn(forbidden, h_body)
                    self.assertEqual(live_client.post("/chat", json={"message": "hi"}).status_code, 401)
                    self.assertEqual(live_client.post("/agent/action", json={"action": "notify"}).status_code, 401)
                    self.assertEqual(live_client.post("/generate/file", json={"filename": "a.py", "content": "1"}).status_code, 401)
                    self.assertEqual(live_client.post("/generate/code", json={"task": "x"}).status_code, 401)
                    r_file_ok = live_client.post(
                        "/generate/file",
                        headers={"Authorization": "Bearer prod-strong-key-abcdef123456"},
                        json={"filename": "demo.py", "content": "print(42)"},
                    )
                    self.assertEqual(r_file_ok.status_code, 200)
                    r_models_ok = live_client.get("/v1/models", headers={"Authorization": "Bearer prod-strong-key-abcdef123456"})
                    self.assertEqual(r_models_ok.status_code, 200)

    def test_safe_public_get_blocks_ssrf_and_internal_redirects(self):
        from backend.agent_client import AgentSecurityError, safe_public_get
        from backend.multimodal.processor import MultimodalProcessor

        with patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("104.16.132.229", 443))]):
            # Direct metadata/loopback URL rejected before any network call
            with self.assertRaises(AgentSecurityError):
                safe_public_get("https://169.254.169.254/latest/meta-data")

            # Redirect from public site to loopback rejected before second request runs
            redir_resp = MagicMock(status_code=302, headers={"location": "https://127.0.0.1:8000/admin/stats"})
            with patch("backend.agent_client.requests.get", return_value=redir_resp) as mock_get:
                with self.assertRaises(AgentSecurityError):
                    safe_public_get("https://public.example.com/article?id=1")
                self.assertEqual(mock_get.call_count, 1)
                self.assertFalse(mock_get.call_args.kwargs["allow_redirects"])

        with patch("backend.multimodal.processor.get_router", return_value=MagicMock()):
            proc = MultimodalProcessor()
        out = proc.process_url("https://127.0.0.1:8000/secret")
        self.assertFalse(out.success)
        self.assertIn("SSRF", out.error)


if __name__ == "__main__":
    unittest.main()
