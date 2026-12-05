"""Tests for worker authenticated proxy, node client, and dataset sync."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from starlette.testclient import TestClient

from training.sync_dataset import normalize_record, sync_local_datasets
from workers.common.node_agent import NodeRegistrationClient, create_authenticated_proxy_app


class TestWorkerAndTraining(unittest.TestCase):
    def test_worker_proxy_enforces_bearer_auth(self):
        app = create_authenticated_proxy_app(
            upstream_base_url="http://127.0.0.1:8081",
            inference_token="worker-secret-token-12345",
            model_id="qwen2.5-7b",
        )
        client = TestClient(app)

        # Health endpoint is public (no secrets exposed)
        r = client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["model"], "qwen2.5-7b")

        # Unauthenticated inference/models rejected
        self.assertEqual(client.get("/v1/models").status_code, 401)
        self.assertEqual(
            client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}).status_code,
            401,
        )
        self.assertEqual(
            client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer wrong-token"},
                json={"messages": [{"role": "user", "content": "hi"}]},
            ).status_code,
            401,
        )

        # Authenticated request forwards to localhost upstream
        upstream_resp = MagicMock()
        upstream_resp.status_code = 200
        upstream_resp.json.return_value = {
            "id": "cmpl-1",
            "choices": [{"message": {"role": "assistant", "content": "Local llama-server reply"}}],
        }
        with patch("workers.common.node_agent.httpx.AsyncClient.post", return_value=upstream_resp) as mock_post:
            r_ok = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer worker-secret-token-12345"},
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(r_ok.json()["choices"][0]["message"]["content"], "Local llama-server reply")
            self.assertEqual(mock_post.call_args.args[0], "http://127.0.0.1:8081/v1/chat/completions")

        # Authenticated streaming request relays SSE bytes cleanly
        class _FakeWorkerSSE:
            status_code = 200
            headers = {"content-type": "text/event-stream"}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def aiter_bytes(self):
                yield b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
                yield b"data: [DONE]\n\n"

        with patch("workers.common.node_agent.httpx.AsyncClient.stream", return_value=_FakeWorkerSSE()):
            r_sse = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer worker-secret-token-12345"},
                json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            self.assertEqual(r_sse.status_code, 200)
            self.assertIn("data: [DONE]", r_sse.text)

    def test_node_registration_client_auto_reregisters_on_404(self):
        client = NodeRegistrationClient(
            backend_url="https://wisdom.example.com",
            registration_secret="strong-reg-secret-123",
            node_id="kaggle-node-1",
            node_type="kaggle",
            base_url="https://node.trycloudflare.com",
            model_id="qwen2.5-7b",
            inference_token="inf-token-1234567890",
        )
        reg_resp = MagicMock(status_code=200)
        reg_resp.json.return_value = {"heartbeat_token": "hb-tok-1", "ttl_sec": 90}
        hb_404 = MagicMock(status_code=404)
        reg_resp2 = MagicMock(status_code=200)
        reg_resp2.json.return_value = {"heartbeat_token": "hb-tok-2", "ttl_sec": 90}

        with patch("workers.common.node_agent.httpx.post", side_effect=[reg_resp, hb_404, reg_resp2]):
            client.register()
            self.assertEqual(client.heartbeat_token, "hb-tok-1")
            code = client.heartbeat_once()
            self.assertEqual(code, 200)
            self.assertEqual(client.heartbeat_token, "hb-tok-2")

    def test_dataset_normalization_and_sync(self):
        msg_norm = normalize_record({
            "messages": [
                {"role": "user", "content": "What is binary search algorithm in computer science?"},
                {"role": "assistant", "content": "Binary search repeatedly halves a sorted array to locate a target value in O(log n) time."},
            ]
        })
        self.assertIsNotNone(msg_norm)
        self.assertIn("Binary search", msg_norm["output"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "teacher_student").mkdir(parents=True)
            (root / "refinement_training").mkdir(parents=True)
            (root / "pipeline_queue").mkdir(parents=True)
            (root / "agent_learning").mkdir(parents=True)
            (root / "sdft").mkdir(parents=True)

            (root / "teacher_student" / "teacher_queue.jsonl").write_text(
                json.dumps({
                    "instruction": "Explain Python list comprehensions cleanly",
                    "input": "",
                    "output": "List comprehensions provide a concise way to construct lists from iterables in Python.",
                    "quality": 8.5,
                    "domain": "coding",
                }) + "\n",
                encoding="utf-8",
            )
            (root / "refinement_training" / "refinement_pairs.jsonl").write_text(
                json.dumps({
                    "instruction": "How does HTTP caching work?",
                    "raw_output": "Uses headers.",
                    "refined_output": "HTTP caching uses Cache-Control and ETag headers so clients reuse valid responses.",
                    "domain": "general",
                }) + "\n",
                encoding="utf-8",
            )
            (root / "pipeline_queue" / "training_queue.jsonl").write_text(
                json.dumps({
                    "messages": [
                        {"role": "user", "content": "What is an AVL tree in data structures?"},
                        {"role": "assistant", "content": "An AVL tree is a self-balancing binary search tree where subtree heights differ by at most one."},
                    ]
                }) + "\n",
                encoding="utf-8",
            )

            out_dir = root / "kaggle_export"
            counts = sync_local_datasets(data_root=root, out_dir=out_dir)
            self.assertEqual(counts["teacher_queue.jsonl"], 2)
            self.assertEqual(counts["training_batch.jsonl"], 1)
            self.assertTrue((out_dir / "teacher_queue.jsonl").exists())

            # Verify kaggle_train.py parses cleanly and imports Optional
            kaggle_src = Path("training/kaggle_train.py").read_text(encoding="utf-8")
            self.assertIn("from typing import Optional", kaggle_src)
            import ast
            ast.parse(kaggle_src)

            # Verify upload_synced_datasets posts non-empty files to HF datasets API
            with patch("httpx.put", return_value=MagicMock(status_code=200)) as mock_put:
                from training.sync_dataset import upload_synced_datasets
                uploaded = upload_synced_datasets(
                    out_dir=out_dir, hf_token="hf_test_tok", hf_data_repo="user/ds"
                )
                self.assertEqual(sorted(uploaded), ["teacher_queue.jsonl", "training_batch.jsonl"])
                self.assertEqual(mock_put.call_count, 2)

    def test_airouter_streams_through_worker_authenticated_proxy(self):
        import asyncio
        import os
        import httpx
        from backend.providers.node_registry import NodeRegistry
        from backend.providers.router import AIRouter

        proxy_app = create_authenticated_proxy_app(
            upstream_base_url="http://127.0.0.1:8081",
            inference_token="worker-e2e-token-12345678",
            model_id="qwen2.5-7b-instruct",
        )
        reg = NodeRegistry(heartbeat_ttl_sec=60, resolve_dns=False)
        reg.register_node(
            node_id="worker-sse-e2e",
            node_type="kaggle",
            base_url="https://worker-e2e.trycloudflare.com",
            model_id="qwen2.5-7b-instruct",
            inference_token="worker-e2e-token-12345678",
            task_types=["default"],
        )

        proxy_transport = httpx.ASGITransport(app=proxy_app)

        class _SplitAsyncTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):
                if request.url.host == "127.0.0.1":
                    return httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        content=(
                            b'data: {"choices":[{"delta":{"content":"Dist "}}]}\n\n'
                            b'data: {"choices":[{"delta":{"content":"stream OK"}}]}\n\n'
                            b"data: [DONE]\n\n"
                        ),
                    )
                return await proxy_transport.handle_async_request(request)

        orig_async_client = httpx.AsyncClient
        with patch.dict(os.environ, {"PREFER_COMPUTE_NODES": "true"}, clear=True), \
             patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("104.16.132.229", 443))]):
            router = AIRouter(node_registry=reg)

            def _routed_async_client(*args, **kwargs):
                return orig_async_client(transport=_SplitAsyncTransport())

            with patch("httpx.AsyncClient", side_effect=_routed_async_client):
                async def _collect():
                    return [tok async for tok in router.agenerate_stream("Ping worker")]

                self.assertEqual(asyncio.run(_collect()), ["Dist ", "stream OK"])

    def test_worker_malformed_timeout_interrupted_stream_and_secret_isolation(self):
        import os
        import httpx
        from backend.providers.node_registry import NodeRegistry
        from backend.providers.router import AIRouter

        proxy_app = create_authenticated_proxy_app(
            upstream_base_url="http://127.0.0.1:8081",
            inference_token="worker-neg-token-12345678",
            model_id="qwen2.5-7b",
        )
        client = TestClient(proxy_app)
        hdrs = {"Authorization": "Bearer worker-neg-token-12345678"}

        # 1) Malformed JSON -> 400
        r_bad_json = client.post("/v1/chat/completions", headers=hdrs, content="{not-json")
        self.assertEqual(r_bad_json.status_code, 400)

        # 2) Upstream timeout (JSON & stream=True) -> 504
        with patch("workers.common.node_agent.httpx.AsyncClient.post", side_effect=httpx.ReadTimeout("timeout")):
            self.assertEqual(
                client.post("/v1/chat/completions", headers=hdrs, json={"messages": [{"role": "user", "content": "hi"}]}).status_code,
                504,
            )

        class _TimeoutStreamCM:
            async def __aenter__(self):
                raise httpx.ReadTimeout("stream timeout")

            async def __aexit__(self, *args):
                return False

        with patch("workers.common.node_agent.httpx.AsyncClient.stream", return_value=_TimeoutStreamCM()):
            self.assertEqual(
                client.post(
                    "/v1/chat/completions",
                    headers=hdrs,
                    json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
                ).status_code,
                504,
            )

        # 3) Interrupted upstream mid-stream in AIRouter -> does not crash, falls back cleanly
        reg = NodeRegistry(heartbeat_ttl_sec=60, resolve_dns=False)
        reg.register_node(
            node_id="flaky-node",
            node_type="kaggle",
            base_url="https://flaky.trycloudflare.com",
            model_id="qwen2.5-7b",
            inference_token="flaky-token-12345678",
            task_types=["default"],
        )

        class _FlakySSE:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_lines(self):
                yield 'data: {"choices": [{"delta": {"content": "partial"}}]}'
                raise httpx.ReadError("tunnel dropped mid-stream")

        with patch.dict(os.environ, {"PREFER_COMPUTE_NODES": "true"}, clear=True), \
             patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("104.16.132.229", 443))]), \
             patch("backend.providers.router.httpx.Client") as mock_c:
            mc = MagicMock()
            mc.__enter__.return_value = mc
            mc.__exit__.return_value = False
            mc.stream.return_value = _FlakySSE()
            mock_c.return_value = mc
            router = AIRouter(node_registry=reg)
            toks = list(router.generate_stream("Hello flaky"))
            self.assertEqual(toks, ["partial"])
            self.assertTrue(router._health["node:flaky-node"].is_in_cooldown)

        # 4) Verify worker scripts never access or embed privileged backend secrets
        for py_path in Path("workers").rglob("*.py"):
            src = py_path.read_text(encoding="utf-8")
            for forbidden in ("SUPABASE_SERVICE_ROLE_KEY", "API_KEYS", "ADMIN_SECRET", "KILL_SECRET", "WISDOM_SESSION_SECRET"):
                self.assertNotIn(f'"{forbidden}"', src, f"{py_path} must not read {forbidden}")
                self.assertNotIn(f"'{forbidden}'", src, f"{py_path} must not read {forbidden}")


if __name__ == "__main__":
    unittest.main()
