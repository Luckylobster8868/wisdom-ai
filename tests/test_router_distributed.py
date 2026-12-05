"""Tests for distributed compute node integration in AIRouter."""

import os
import unittest
from unittest.mock import MagicMock, patch

import requests

from backend.providers.node_registry import NodeRegistry
from backend.providers.router import AIRouter, ModelCandidate, OwnModelProvider


def _mock_json_response(status_code: int, body: dict):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = body
    if status_code >= 400:
        err = requests.HTTPError(f"HTTP {status_code}")
        err.response = resp
        resp.raise_for_status.side_effect = err
    else:
        resp.raise_for_status.return_value = None
    return resp


class TestRouterDistributed(unittest.TestCase):
    def test_works_normally_without_any_nodes(self):
        reg = NodeRegistry(heartbeat_ttl_sec=60, resolve_dns=False)
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_key_123"}, clear=True):
            router = AIRouter(node_registry=reg)
            with patch("backend.providers.router.requests.post") as mock_post:
                mock_post.return_value = _mock_json_response(
                    200,
                    {
                        "choices": [{"message": {"content": "Python uses indentation to define code blocks cleanly and clearly."}}],
                        "usage": {"total_tokens": 20},
                    },
                )
                out = router.generate("Explain Python indentation", task_type="default", no_cache=True)
                self.assertIn("indentation", out)
                self.assertEqual(mock_post.call_args.args[0], "https://api.groq.com/openai/v1/chat/completions")

    def test_prefers_active_node_and_falls_back_on_node_failure(self):
        reg = NodeRegistry(heartbeat_ttl_sec=60, resolve_dns=False)
        reg.register_node(
            node_id="kaggle-gpu-1",
            node_type="kaggle",
            base_url="https://kaggle-gpu-1.trycloudflare.com",
            model_id="qwen2.5-7b-instruct",
            inference_token="kaggle-session-token-1234",
            task_types=["coding", "default"],
        )

        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "gsk_test_key_123", "PREFER_COMPUTE_NODES": "true"},
            clear=True,
        ), patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("104.16.132.229", 443))]):
            router = AIRouter(node_registry=reg)

            # 1) Healthy node serves request with Bearer inference token
            with patch("backend.providers.router.requests.post") as mock_post:
                mock_post.return_value = _mock_json_response(
                    200,
                    {
                        "choices": [{"message": {"content": "Here is the working distributed GPU answer for binary search implementation."}}],
                        "usage": {"total_tokens": 30},
                    },
                )
                out = router.generate("Write binary search in Python", task_type="coding", no_cache=True)
                self.assertIn("distributed GPU", out)
                called_url = mock_post.call_args.args[0]
                called_headers = mock_post.call_args.kwargs["headers"]
                self.assertEqual(called_url, "https://kaggle-gpu-1.trycloudflare.com/v1/chat/completions")
                self.assertEqual(called_headers["Authorization"], "Bearer kaggle-session-token-1234")

            # 2) Node disconnects / returns 502 -> cools down node and falls back to Groq seamlessly
            with patch("backend.providers.router.requests.post") as mock_post:
                mock_post.side_effect = [
                    _mock_json_response(502, {"error": "tunnel disconnected"}),
                    _mock_json_response(
                        200,
                        {
                            "choices": [{"message": {"content": "Groq fallback answer: use a mid pointer and narrow bounds."}}],
                            "usage": {"total_tokens": 22},
                        },
                    ),
                ]
                out = router.generate("Explain binary search complexity", task_type="coding", no_cache=True)
                self.assertIn("Groq fallback", out)
                self.assertEqual(mock_post.call_count, 2)

                status = router.get_status()
                self.assertEqual(status["compute_nodes"]["active_count"], 1)
                self.assertTrue(status["compute_nodes"]["nodes"][0]["is_in_cooldown"])
                self.assertNotIn("base_url", status["compute_nodes"]["nodes"][0])

    def test_node_rate_limit_429_triggers_cooldown_and_fallback(self):
        reg = NodeRegistry(heartbeat_ttl_sec=60, resolve_dns=False)
        reg.register_node(
            node_id="lightning-1",
            node_type="lightning",
            base_url="https://lightning-1.trycloudflare.com",
            model_id="qwen2.5-14b",
            inference_token="lightning-token-999999",
            task_types=["default"],
        )

        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "gsk_test_key_123", "PREFER_COMPUTE_NODES": "true"},
            clear=True,
        ), patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("104.16.132.229", 443))]):
            router = AIRouter(node_registry=reg)
            with patch("backend.providers.router.requests.post") as mock_post:
                mock_post.side_effect = [
                    _mock_json_response(429, {"error": "rate limited"}),
                    _mock_json_response(
                        200,
                        {"choices": [{"message": {"content": "Fallback response from external provider."}}]},
                    ),
                ]
                out = router.generate("Hello WISDOM", task_type="default", no_cache=True)
                self.assertIn("Fallback response", out)
                self.assertTrue(router._health["node:lightning-1"].is_in_cooldown)

    def test_runtime_ssrf_redirect_and_dns_rebinding_blocked_with_fallback(self):
        reg = NodeRegistry(heartbeat_ttl_sec=60, resolve_dns=False)
        reg.register_node(
            node_id="evil-node",
            node_type="kaggle",
            base_url="https://evil.trycloudflare.com",
            model_id="qwen2.5-7b",
            inference_token="evil-session-token-123456",
            task_types=["default"],
        )

        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "gsk_test_key_123", "PREFER_COMPUTE_NODES": "true"},
            clear=True,
        ):
            router = AIRouter(node_registry=reg)

            # 1) DNS rebinding at request time -> blocked before requests.post runs on internal IP
            with patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 443))]), \
                 patch("backend.providers.router.requests.post") as mock_post:
                mock_post.return_value = _mock_json_response(
                    200, {"choices": [{"message": {"content": "Safe Groq answer after DNS rebind block."}}]}
                )
                out = router.generate("Test DNS rebind", task_type="default", no_cache=True)
                self.assertIn("Safe Groq answer", out)
                self.assertEqual(mock_post.call_count, 1)
                self.assertEqual(mock_post.call_args.args[0], "https://api.groq.com/openai/v1/chat/completions")

            # 2) HTTP redirect from compute node -> blocked via allow_redirects=False
            router._health["node:evil-node"]._error_count = 0
            with patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("104.16.132.229", 443))]), \
                 patch("backend.providers.router.requests.post") as mock_post:
                redirect_resp = MagicMock(status_code=307)
                redirect_resp.raise_for_status.return_value = None
                mock_post.side_effect = [
                    redirect_resp,
                    _mock_json_response(
                        200, {"choices": [{"message": {"content": "Safe Groq answer after redirect block."}}]}
                    ),
                ]
                out = router.generate("Test redirect block", task_type="default", no_cache=True)
                self.assertIn("Safe Groq answer", out)
                self.assertFalse(mock_post.call_args_list[0].kwargs["allow_redirects"])

    def test_runtime_dns_pinning_prevents_rebinding_and_production_blocks_http(self):
        import socket as _socket

        reg = NodeRegistry(heartbeat_ttl_sec=60, allow_insecure_http=False, resolve_dns=False)
        reg.register_node(
            node_id="pin-node",
            node_type="kaggle",
            base_url="https://pin-node.trycloudflare.com",
            model_id="qwen2.5-7b",
            inference_token="pin-session-token-123456",
            task_types=["default"],
        )

        # Even if a second DNS query during requests.post would try returning 127.0.0.1,
        # pinned_dns_context pins socket.getaddrinfo inside the outbound call to 104.16.132.229.
        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "gsk_test_key_123", "PREFER_COMPUTE_NODES": "true"},
            clear=True,
        ):
            router = AIRouter(node_registry=reg)
            seen_inside_post = []

            def _post_checking_pinned_dns(url, **kwargs):
                seen_inside_post.append(_socket.getaddrinfo("pin-node.trycloudflare.com", 443, type=_socket.SOCK_STREAM))
                return _mock_json_response(
                    200, {"choices": [{"message": {"content": "Pinned public node reply."}}]}
                )

            with patch(
                "security.auth.socket.getaddrinfo",
                side_effect=[
                    [(2, 1, 6, "", ("104.16.132.229", 443))],
                    [(2, 1, 6, "", ("127.0.0.1", 443))],
                ],
            ), patch("backend.providers.router.requests.post", side_effect=_post_checking_pinned_dns):
                out = router.generate("Verify DNS pin", task_type="default", no_cache=True)
                self.assertIn("Pinned public node reply", out)
                self.assertEqual(seen_inside_post[0][0][4][0], "104.16.132.229")

        # Production rejects insecure http:// nodes even if ALLOW_INSECURE_NODE_HTTP=true
        node = reg.list_active_nodes()[0]
        node.base_url = "http://public-node.example.com:8080"
        with patch.dict(
            os.environ,
            {
                "ENVIRONMENT": "production",
                "ALLOW_INSECURE_NODE_HTTP": "true",
                "GROQ_API_KEY": "gsk_test_key_123",
                "PREFER_COMPUTE_NODES": "true",
            },
            clear=True,
        ):
            router = AIRouter(node_registry=reg)
            with patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("104.16.132.229", 8080))]), \
                 patch("backend.providers.router.requests.post") as mock_post:
                mock_post.return_value = _mock_json_response(
                    200, {"choices": [{"message": {"content": "Groq fallback after prod HTTP block."}}]}
                )
                out = router.generate("Prod HTTP check", task_type="default", no_cache=True)
                self.assertIn("Groq fallback", out)
                self.assertEqual(mock_post.call_count, 1)
                self.assertEqual(mock_post.call_args.args[0], "https://api.groq.com/openai/v1/chat/completions")

    def test_node_skip_runtime_dns_check_cannot_bypass_ssrf_and_gemini_uses_header_auth(self):
        reg = NodeRegistry(heartbeat_ttl_sec=60, resolve_dns=False)
        reg.register_node(
            node_id="bypass-test",
            node_type="kaggle",
            base_url="https://bypass.trycloudflare.com",
            model_id="qwen2.5-7b",
            inference_token="bypass-token-12345678",
            task_types=["default"],
        )

        # Even if NODE_SKIP_RUNTIME_DNS_CHECK=true is set, inference STILL resolves DNS,
        # detects private/loopback IP, blocks compute node, and falls back without connecting.
        with patch.dict(
            os.environ,
            {
                "ENVIRONMENT": "production",
                "NODE_SKIP_RUNTIME_DNS_CHECK": "true",
                "GROQ_API_KEY": "gsk_test_key_123",
                "PREFER_COMPUTE_NODES": "true",
            },
            clear=True,
        ):
            router = AIRouter(node_registry=reg)
            with patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("169.254.169.254", 443))]), \
                 patch("backend.providers.router.requests.post") as mock_post:
                mock_post.return_value = _mock_json_response(
                    200, {"choices": [{"message": {"content": "Safe fallback despite NODE_SKIP_RUNTIME_DNS_CHECK."}}]}
                )
                out = router.generate("Bypass check", task_type="default", no_cache=True)
                self.assertIn("Safe fallback", out)
                self.assertEqual(mock_post.call_count, 1)
                self.assertEqual(mock_post.call_args.args[0], "https://api.groq.com/openai/v1/chat/completions")

        # Verify Gemini sends key in header instead of URL query string
        with patch.dict(os.environ, {"GEMINI_API_KEY": "gem_secret_key_test"}, clear=True):
            router = AIRouter(node_registry=NodeRegistry(resolve_dns=False))
            with patch("backend.providers.router.requests.post") as mock_post:
                gem_resp = MagicMock(status_code=200)
                gem_resp.raise_for_status.return_value = None
                gem_resp.json.return_value = {"candidates": [{"content": {"parts": [{"text": "Gemini ok"}]}}]}
                mock_post.return_value = gem_resp
                cand = ModelCandidate("gemini", "gemini-2.0-flash", ["default"], True, 1_000_000)
                res = router._call_gemini(cand, "hi", 0.2, 100, "")
                self.assertEqual(res.text, "Gemini ok")
                called_url = mock_post.call_args.args[0]
                self.assertNotIn("gem_secret_key_test", called_url)
                self.assertNotIn("?key=", called_url)
                self.assertEqual(mock_post.call_args.kwargs["headers"]["x-goog-api-key"], "gem_secret_key_test")

    def test_own_model_provider_recovers_after_transient_error(self):
        own = OwnModelProvider()
        with patch.dict(os.environ, {"HF_SPACE_URL": ""}, clear=False):
            self.assertFalse(own._check())
            # Must NOT permanently disable when env var is later set
            self.assertFalse(own._failed)

    def test_router_generate_stream_prefers_node_blocks_ssrf_and_falls_back(self):
        reg = NodeRegistry(heartbeat_ttl_sec=60, resolve_dns=False)
        reg.register_node(
            node_id="ssrf-stream-node",
            node_type="kaggle",
            base_url="https://ssrf.trycloudflare.com",
            model_id="qwen2.5-7b",
            inference_token="stream-token-12345678",
            task_types=["default"],
        )

        class _FakeStreamResp:
            def __init__(self, status_code, lines):
                self.status_code = status_code
                self._lines = lines

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_lines(self):
                return iter(self._lines)

        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "gsk_test_key_123", "PREFER_COMPUTE_NODES": "true"},
            clear=True,
        ):
            router = AIRouter(node_registry=reg)
            # SSRF private IP blocks compute node and falls back to Groq SSE stream
            with patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 443))]), \
                 patch("backend.providers.router.httpx.Client") as mock_client_cls:
                mock_client = MagicMock()
                mock_client.__enter__.return_value = mock_client
                mock_client.__exit__.return_value = False
                mock_client.stream.return_value = _FakeStreamResp(
                    200,
                    [
                        'data: {"choices": [{"delta": {"content": "Hello "}}]}',
                        'data: {"choices": [{"delta": {"content": "stream!"}}]}',
                        "data: [DONE]",
                    ],
                )
                mock_client_cls.return_value = mock_client

                tokens = list(router.generate_stream("Stream hello", task_type="default"))
                self.assertEqual(tokens, ["Hello ", "stream!"])
                called_url = mock_client.stream.call_args.args[1]
                self.assertEqual(called_url, "https://api.groq.com/openai/v1/chat/completions")

    def test_router_agenerate_stream_and_groq_client_facade(self):
        import asyncio
        from backend.groq_client import GroqClient

        class _FakeAsyncStreamResp:
            def __init__(self, status_code, lines):
                self.status_code = status_code
                self._lines = lines

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def aiter_lines(self):
                for ln in self._lines:
                    yield ln

        reg = NodeRegistry(heartbeat_ttl_sec=60, resolve_dns=False)
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_key_123"}, clear=True):
            router = AIRouter(node_registry=reg)

            with patch("backend.providers.router.httpx.AsyncClient") as mock_async_cls:
                mock_client = MagicMock()
                mock_client.__aenter__.return_value = mock_client
                mock_client.__aexit__.return_value = False
                mock_client.stream.return_value = _FakeAsyncStreamResp(
                    200,
                    [
                        'data: {"choices": [{"delta": {"content": "Async "}}]}',
                        'data: {"choices": [{"delta": {"content": "chunk"}}]}',
                        "data: [DONE]",
                    ],
                )
                mock_async_cls.return_value = mock_client

                async def _collect():
                    return [t async for t in router.agenerate_stream("Hi async")]

                self.assertEqual(asyncio.run(_collect()), ["Async ", "chunk"])

        # GroqClient boots without GROQ_API_KEY and delegates through router
        with patch.dict(os.environ, {}, clear=True):
            stub_router = MagicMock()
            stub_router.generate.return_value = "Routed reply"
            stub_router.generate_stream.return_value = iter(["A", "B"])
            stub_router.generate_json.return_value = {"ok": True}
            gc = GroqClient(router=stub_router)
            self.assertEqual(gc.generate("test"), "Routed reply")
            self.assertEqual(list(gc.generate_stream("test")), ["A", "B"])
            self.assertEqual(gc.generate_json("test"), {"ok": True})
            self.assertGreaterEqual(gc.get_token_usage()["tokens_used"], 1)

    def test_agenerate_stream_fallback_when_gemini_only_or_all_unavailable_and_no_deprecated_models(self):
        import asyncio
        from pathlib import Path
        from backend.config import cfg
        from backend.providers.router import _PROVIDER_MODELS

        model_ids = {c.model_id for c in _PROVIDER_MODELS}
        self.assertNotIn("gemma2-9b-it", model_ids)
        self.assertNotEqual(cfg.providers.gemini_pro_model, "gemini-1.5-pro")

        router = AIRouter(node_registry=NodeRegistry(resolve_dns=False))
        self.assertTrue(router.get_status()["groq"]["supports_vision"])

        # Zero providers configured -> agenerate_stream yields clean fallback notice (never empty)
        with patch.dict(os.environ, {}, clear=True):
            async def _collect_empty():
                return [t async for t in router.agenerate_stream("hello")]

            out_empty = asyncio.run(_collect_empty())
            self.assertEqual(len(out_empty), 1)
            self.assertIn("No AI provider API keys", out_empty[0])

        # Gemini-only configured -> agenerate_stream falls back through generate() cleanly
        with patch.dict(os.environ, {"GEMINI_API_KEY": "gem_only_test"}, clear=True):
            with patch("backend.providers.router.requests.post") as mock_post:
                gem_resp = MagicMock(status_code=200)
                gem_resp.raise_for_status.return_value = None
                gem_resp.json.return_value = {"candidates": [{"content": {"parts": [{"text": "Gemini stream fallback ok"}]}}]}
                mock_post.return_value = gem_resp

                async def _collect_gem():
                    return [t async for t in router.agenerate_stream("hello gemini")]

                self.assertEqual(asyncio.run(_collect_gem()), ["Gemini stream fallback ok"])

        # Deprecated check across backend/
        router_src = Path(__file__).resolve().parents[1].joinpath("backend", "providers", "router.py").read_text(encoding="utf-8")
        self.assertNotIn('"gemma2-9b-it"', router_src)


if __name__ == "__main__":
    unittest.main()
