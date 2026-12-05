"""Security, HttpOnly session cookie, agent progress auth, and consolidated routing tests."""

import os
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from backend.main import app
from security.auth import SESSION_COOKIE_NAME, create_session_token, verify_session_token


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSessionTokens(unittest.TestCase):
    def test_session_token_roundtrip_tamper_expiry_and_rotation(self):
        with patch.dict(
            os.environ,
            {"API_KEYS": "wisdom-key-alpha-1234", "WISDOM_SESSION_SECRET": "session-secret-0123456789"},
            clear=False,
        ):
            keys = ["wisdom-key-alpha-1234"]
            now = int(time.time())
            tok = create_session_token("key:12345678", keys, ttl_seconds=60)
            ok, caller = verify_session_token(tok, keys)
            self.assertTrue(ok)
            self.assertEqual(caller, "key:12345678")

            # Tampered signature fails
            tampered = tok[:-1] + ("A" if tok[-1] != "A" else "B")
            self.assertFalse(verify_session_token(tampered, keys)[0])

            # Expired token fails
            with patch("security.auth.time.time", return_value=now + 120):
                self.assertFalse(verify_session_token(tok, keys)[0])

            # Rotating API_KEYS invalidates previously issued tokens
            self.assertFalse(verify_session_token(tok, ["wisdom-key-beta-5678"])[0])

            # Disabling/emptying keys invalidates session
            self.assertFalse(verify_session_token(tok, [])[0])


class TestBrowserSessionAndAgentProgressAuth(unittest.TestCase):
    def setUp(self):
        self._mock_pipeline = MagicMock()
        self._mock_pipeline.memory = MagicMock()
        self._mock_pipeline.router = MagicMock()
        self._mock_pipeline.router.status.return_value = {"groq": {"available": True}}
        self._mock_pipeline.router.agenerate_stream = MagicMock(return_value=None)
        self._mock_pipeline.node_registry = MagicMock()
        self._mock_pipeline.node_registry.summary.return_value = {"active": 0, "total": 0, "nodes": []}
        self._mock_pipeline.process = AsyncMock(
            return_value={"response": "Streamed response cleanly.", "provider": "router", "tokens_used": 5}
        )
        self._mock_pipeline.get_stats.return_value = {"total_queries": 1}
        self._prev_pipeline = getattr(app.state, "pipeline", None)
        app.state.pipeline = self._mock_pipeline
        self.client = TestClient(app)

    def tearDown(self):
        app.state.pipeline = self._prev_pipeline

    def test_agent_progress_routes_fail_closed_and_accept_auth(self):
        # Missing API_KEYS with REQUIRE_API_KEY=true -> 503 fail-closed
        with patch.dict(os.environ, {"REQUIRE_API_KEY": "true", "API_KEYS": ""}, clear=False):
            self.assertEqual(self.client.get("/agent/progress/status/run-1").status_code, 503)
            self.assertEqual(self.client.get("/agent/progress/stream/run-1").status_code, 503)

        with patch.dict(
            os.environ,
            {
                "REQUIRE_API_KEY": "true",
                "API_KEYS": "valid-test-key-1234",
                "WISDOM_SESSION_SECRET": "strong-session-secret-12345",
            },
            clear=False,
        ):
            # Unauthenticated -> 401
            self.assertEqual(self.client.get("/agent/progress/status/run-1").status_code, 401)
            self.assertEqual(self.client.get("/agent/progress/stream/run-1").status_code, 401)

            # Bearer header succeeds
            r_hdr = self.client.get(
                "/agent/progress/status/run-1",
                headers={"Authorization": "Bearer valid-test-key-1234"},
            )
            self.assertEqual(r_hdr.status_code, 200)
            self.assertEqual(r_hdr.json()["run_id"], "run-1")

    def test_httponly_cookie_session_lifecycle_and_openai_header_only_boundary(self):
        with patch.dict(
            os.environ,
            {
                "REQUIRE_API_KEY": "true",
                "API_KEYS": "valid-test-key-1234",
                "WISDOM_SESSION_SECRET": "strong-session-secret-12345",
                "WISDOM_AGENT_SECRET": "agent-secret-strong-1234",
            },
            clear=False,
        ):
            # Invalid key -> 401
            bad_login = self.client.post("/auth/session", json={"api_key": "wrong-key"})
            self.assertEqual(bad_login.status_code, 401)

            # Valid key -> HttpOnly cookie set, status confirms cookie_active
            login = self.client.post("/auth/session", json={"api_key": "valid-test-key-1234"})
            self.assertEqual(login.status_code, 200)
            body = login.json()
            self.assertTrue(body["authenticated"])
            self.assertTrue(body["cookie_mode"])
            set_cookie_hdr = login.headers.get("set-cookie", "")
            self.assertIn(f"{SESSION_COOKIE_NAME}=", set_cookie_hdr)
            self.assertIn("httponly", set_cookie_hdr.lower())
            self.assertIn("samesite=lax", set_cookie_hdr.lower())

            # Cookie works on browser-facing authenticated routes WITHOUT headers
            r_stat = self.client.get("/auth/session")
            self.assertEqual(r_stat.status_code, 200)
            self.assertTrue(r_stat.json()["authenticated"])
            self.assertTrue(r_stat.json()["cookie_active"])

            self.assertEqual(self.client.get("/providers").status_code, 200)
            self.assertEqual(self.client.get("/metrics").status_code, 200)
            self.assertEqual(self.client.get("/agent/progress/status/run-cookie").status_code, 200)

            # Post progress with X-Agent-Secret, then stream via HttpOnly cookie auth
            r_post = self.client.post(
                "/agent/progress",
                headers={"X-Agent-Secret": "agent-secret-strong-1234"},
                json={"run_id": "run-cookie", "message": "finished cleanly", "status": "done"},
            )
            self.assertEqual(r_post.status_code, 200)
            r_sse = self.client.get("/agent/progress/stream/run-cookie")
            self.assertEqual(r_sse.status_code, 200)
            self.assertIn("finished cleanly", r_sse.text)
            self.assertIn("[run done]", r_sse.text)

            # OpenAI /v1/models and /v1/chat/completions remain strict header-only (cookie ignored)
            self.assertEqual(self.client.get("/v1/models").status_code, 401)
            self.assertEqual(
                self.client.post(
                    "/v1/chat/completions",
                    json={"model": "wisdom-router", "messages": [{"role": "user", "content": "hi"}]},
                ).status_code,
                401,
            )

            # Logout clears cookie; subsequent protected call returns 401
            r_out = self.client.post("/auth/logout")
            self.assertEqual(r_out.status_code, 200)
            self.assertEqual(self.client.get("/providers").status_code, 401)
            self.assertEqual(self.client.get("/agent/progress/status/run-cookie").status_code, 401)

    def test_frontend_and_routing_consolidation_guards(self):
        html = (REPO_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("localStorage.setItem('wisdom_api_key'", html)
        self.assertNotIn('localStorage.setItem("wisdom_api_key"', html)
        self.assertNotIn("localStorage.setItem(WISDOM_API_KEY_STORAGE", html)
        self.assertIn("localStorage.removeItem(WISDOM_API_KEY_STORAGE)", html)
        self.assertIn("/auth/session", html)
        self.assertIn("/auth/logout", html)
        self.assertIn("withCredentials: true", html)

        sw_js = (REPO_ROOT / "frontend" / "sw.js").read_text(encoding="utf-8")
        self.assertIn('CACHE_NAME = "wisdom-v3"', sw_js)
        self.assertIn('!url.pathname.startsWith("/static/")', sw_js)

        # Round 3 XSS hardening guards on frontend/index.html
        self.assertIn('replace(/"/g,"&quot;")', html)
        self.assertIn("text=esc(text);", html)
        self.assertNotIn("marked.parse(text)", html)
        self.assertNotIn("genZip('${(data._userMsg", html)

        stream_py = (REPO_ROOT / "backend" / "routers" / "stream.py").read_text(encoding="utf-8")
        self.assertNotIn("def _stream_groq", stream_py)
        self.assertNotIn("def _stream_openrouter", stream_py)
        self.assertNotIn('"Access-Control-Allow-Origin": "*"', stream_py)
        self.assertIn("agenerate_stream", stream_py)

        for rel_path in (
            "backend/groq_client.py",
            "backend/routers/generate.py",
            "backend/image_generator.py",
            "backend/routers/images.py",
            "auto_learner.py",
        ):
            src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
            self.assertNotIn("api.groq.com", src, f"{rel_path} should route through AIRouter instead of api.groq.com")

    def test_hipporag_keeps_chromadb_when_supabase_env_configured(self):
        import tempfile
        from backend.config import cfg
        from memory.hipporag import HippoRAG

        with tempfile.TemporaryDirectory() as tmp:
            orig_url = cfg.memory.supabase_url
            orig_key = cfg.memory.supabase_key
            orig_path = cfg.memory.chromadb_path
            try:
                cfg.memory.supabase_url = "https://example.supabase.co"
                cfg.memory.supabase_key = "sb-anon-or-test-key"
                cfg.memory.chromadb_path = tmp
                self.assertTrue(cfg.memory.use_supabase)
                mem = HippoRAG()
                self.assertEqual(mem._backend, "chromadb")
                mem.store("Supabase staging check", "Episodic memory remains operational on ChromaDB.")
                self.assertEqual(mem.count(), 1)
            finally:
                cfg.memory.supabase_url = orig_url
                cfg.memory.supabase_key = orig_key
                cfg.memory.chromadb_path = orig_path


    def test_cookie_csrf_production_query_secrets_admin_validation_and_rate_limiter_bound(self):
        from backend.config import cfg
        from security.auth import verify_cookie_csrf
        from security.rate_limiter import RateLimiter

        # Unit check for CSRF helper
        self.assertFalse(verify_cookie_csrf("POST", {"Sec-Fetch-Site": "cross-site"}, url_scheme="https", url_netloc="app.example")[0])
        self.assertFalse(verify_cookie_csrf("POST", {"Origin": "https://evil.example"}, url_scheme="https", url_netloc="app.example")[0])
        self.assertFalse(verify_cookie_csrf("POST", {"Origin": "null"}, url_scheme="https", url_netloc="app.example")[0])
        self.assertFalse(verify_cookie_csrf("POST", {"Referer": "https://evil.example/a"}, url_scheme="https", url_netloc="app.example")[0])
        self.assertTrue(verify_cookie_csrf("POST", {"Origin": "https://app.example"}, url_scheme="https", url_netloc="app.example")[0])

        # RateLimiter bounds bucket memory
        rl = RateLimiter()
        rl.MAX_BUCKETS = 300
        for i in range(450):
            rl.allow(f"ip-{i}")
        self.assertLessEqual(len(rl._buckets), 350)

        # HTTP Cookie CSRF & production query-secret rejections
        orig_env = cfg.app.environment
        try:
            with patch.dict(
                os.environ,
                {
                    "REQUIRE_API_KEY": "true",
                    "API_KEYS": "valid-test-key-1234",
                    "WISDOM_SESSION_SECRET": "strong-session-secret-12345",
                    "ADMIN_SECRET": "admin-secret-strong-1234",
                    "KILL_SECRET": "kill-secret-strong-1234",
                },
                clear=False,
            ):
                login = self.client.post("/auth/session", json={"api_key": "valid-test-key-1234"})
                self.assertEqual(login.status_code, 200)

                # Cross-site cookie POST is rejected 403
                self.assertEqual(
                    self.client.post("/feedback", headers={"Sec-Fetch-Site": "cross-site"}, json={"response_id": "r1", "rating": 5}).status_code,
                    403,
                )
                self.assertEqual(
                    self.client.post("/auth/logout", headers={"Origin": "https://evil.example"}).status_code,
                    403,
                )
                # Explicit Bearer header still works regardless of Origin/Sec-Fetch-Site
                self.assertEqual(
                    self.client.post(
                        "/feedback",
                        headers={"Authorization": "Bearer valid-test-key-1234", "Origin": "https://evil.example"},
                        json={"response_id": "r1", "rating": 5},
                    ).status_code,
                    200,
                )
                # Production blocks URL ?secret=... query parameters
                cfg.app.environment = "production"
                with patch.dict(os.environ, {"ENVIRONMENT": "production"}, clear=False):
                    self.assertEqual(self.client.post("/kill?secret=kill-secret-strong-1234").status_code, 403)
                    self.assertEqual(self.client.get("/admin/stats?secret=admin-secret-strong-1234").status_code, 403)
                    self.assertEqual(self.client.get("/nodes?secret=admin-secret-strong-1234").status_code, 403)

                # Malformed JSON or invalid max_steps on admin routes -> 400 (never 500)
                self.assertEqual(
                    self.client.post(
                        "/admin/agent-register",
                        content="{bad json",
                        headers={"Content-Type": "application/json"},
                    ).status_code,
                    400,
                )
                self.assertEqual(
                    self.client.post(
                        "/admin/vision_task",
                        headers={"X-Admin-Secret": "admin-secret-strong-1234"},
                        json={"goal": "open tab", "max_steps": "not-an-int"},
                    ).status_code,
                    400,
                )
                # /v1/chat/completions rejects absurd max_tokens > 128000 -> 422
                self.assertEqual(
                    self.client.post(
                        "/v1/chat/completions",
                        headers={"Authorization": "Bearer valid-test-key-1234"},
                        json={"model": "wisdom-router", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 9999999},
                    ).status_code,
                    422,
                )
        finally:
            cfg.app.environment = orig_env

    def test_all_project_python_files_parse_and_image_generator_works(self):
        import ast
        from backend.image_generator import enhance_prompt

        for pkg in ("backend", "security", "memory", "workers", "pipeline", "monitoring", "training", "tests"):
            for py_file in (REPO_ROOT / pkg).rglob("*.py"):
                ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

        with patch("backend.providers.router.get_router") as mock_get_router:
            mock_get_router.return_value.generate_json.return_value = {}
            out = enhance_prompt("futuristic skyline", "cinematic")
            self.assertIn("positive", out)
            self.assertIn("themes_found", out)


if __name__ == "__main__":
    unittest.main()
