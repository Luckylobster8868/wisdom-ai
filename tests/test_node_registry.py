"""Tests for backend/providers/node_registry.py."""

import os
import time
import unittest
from unittest.mock import patch

from backend.providers.node_registry import NodeRegistry


class _FakeQuery:
    def __init__(self, store: dict, table: str):
        self._store = store.setdefault(table, {})
        self._op = None
        self._payload = None
        self._eq_col = None
        self._eq_val = None
        self._gt_val = None

    def upsert(self, row: dict, on_conflict: str = "node_id"):
        self._op = "upsert"
        self._payload = dict(row)
        return self

    def delete(self):
        self._op = "delete"
        return self

    def select(self, _cols: str):
        self._op = "select"
        return self

    def eq(self, col: str, val):
        self._eq_col = col
        self._eq_val = val
        return self

    def gt(self, _col: str, val):
        self._gt_val = val
        return self

    def execute(self):
        class _Resp:
            def __init__(self, data):
                self.data = data

        if self._op == "upsert":
            self._store[self._payload["node_id"]] = dict(self._payload)
            return _Resp([self._payload])
        if self._op == "delete":
            self._store.pop(self._eq_val, None)
            return _Resp([])
        if self._op == "select":
            rows = [
                dict(r)
                for r in self._store.values()
                if self._gt_val is None or r.get("expires_at", 0) > self._gt_val
            ]
            return _Resp(rows)
        return _Resp([])


class _FakeSupabase:
    def __init__(self):
        self.tables = {}

    def table(self, name: str):
        return _FakeQuery(self.tables, name)


class TestNodeRegistry(unittest.TestCase):
    def test_register_rejects_unauthenticated_and_invalid_nodes(self):
        reg = NodeRegistry(heartbeat_ttl_sec=60, resolve_dns=False)

        # Short / empty inference token rejected
        node, hb, err = reg.register_node(
            node_id="k1",
            node_type="kaggle",
            base_url="https://abc.trycloudflare.com",
            model_id="qwen2.5-7b",
            inference_token="short",
        )
        self.assertIsNone(node)
        self.assertEqual(hb, "")
        self.assertIn("inference_token", err)

        # Invalid node_type rejected
        node, _, err = reg.register_node(
            node_id="k1",
            node_type="unknown_cloud",
            base_url="https://abc.trycloudflare.com",
            model_id="qwen2.5-7b",
            inference_token="a" * 24,
        )
        self.assertIsNone(node)
        self.assertIn("node_type", err)

        # SSRF URL rejected
        node, _, err = reg.register_node(
            node_id="k1",
            node_type="kaggle",
            base_url="http://127.0.0.1:11434",
            model_id="qwen2.5-7b",
            inference_token="a" * 24,
        )
        self.assertIsNone(node)

    def test_heartbeat_expiry_and_deregister(self):
        reg = NodeRegistry(heartbeat_ttl_sec=30, resolve_dns=False)
        node, hb_token, err = reg.register_node(
            node_id="kaggle-1",
            node_type="kaggle",
            base_url="https://kaggle-node.trycloudflare.com",
            model_id="qwen2.5-7b",
            inference_token="secret-inference-token-1234",
            task_types=["coding", "default"],
        )
        self.assertEqual(err, "")
        self.assertIsNotNone(node)
        self.assertNotEqual(node.heartbeat_token_hash, hb_token)

        # Wrong token rejected
        ok, code, _ = reg.heartbeat("kaggle-1", "wrong-token")
        self.assertFalse(ok)
        self.assertEqual(code, 403)

        # Valid heartbeat extends TTL
        ok, code, _ = reg.heartbeat("kaggle-1", hb_token)
        self.assertTrue(ok)
        self.assertEqual(code, 200)
        self.assertEqual(len(reg.list_active_nodes()), 1)

        # Simulated expiry evicts node automatically
        node.expires_at = time.time() - 1
        self.assertEqual(len(reg.list_active_nodes()), 0)
        ok, code, _ = reg.heartbeat("kaggle-1", hb_token)
        self.assertFalse(ok)
        self.assertEqual(code, 404)

    def test_tier_ordering_and_supabase_sync(self):
        sb = _FakeSupabase()
        reg1 = NodeRegistry(supabase_client=sb, heartbeat_ttl_sec=60, cache_ttl_sec=0, resolve_dns=False)

        reg1.register_node(
            node_id="phone-1",
            node_type="termux",
            base_url="https://phone.trycloudflare.com",
            model_id="qwen2.5-1.5b",
            inference_token="token-phone-12345678",
            task_types=["fast", "default"],
        )
        reg1.register_node(
            node_id="kaggle-1",
            node_type="kaggle",
            base_url="https://kaggle.trycloudflare.com",
            model_id="qwen2.5-7b",
            inference_token="token-kaggle-12345678",
            task_types=["coding", "default"],
        )
        reg1.register_node(
            node_id="lightning-1",
            node_type="lightning",
            base_url="https://lightning.trycloudflare.com",
            model_id="qwen2.5-14b",
            inference_token="token-lightning-123456",
            task_types=["coding", "default"],
        )

        # Fresh instance simulates server restart loading from Supabase
        reg2 = NodeRegistry(supabase_client=sb, heartbeat_ttl_sec=60, cache_ttl_sec=0, resolve_dns=False)
        active = reg2.list_active_nodes()
        self.assertEqual([n.node_id for n in active], ["lightning-1", "kaggle-1", "phone-1"])

        # Public summary must redact URLs and tokens
        summary = reg2.public_summary()
        self.assertEqual(len(summary), 3)
        for item in summary:
            self.assertNotIn("base_url", item)
            self.assertNotIn("inference_token", item)
            self.assertNotIn("heartbeat_token_hash", item)

        # Admin deregister removes from Supabase too
        ok, code, _ = reg2.deregister_node("phone-1", admin_override=True)
        self.assertTrue(ok)
        self.assertEqual(code, 200)
        self.assertEqual([n.node_id for n in reg2.list_active_nodes()], ["lightning-1", "kaggle-1"])

    def test_production_forces_dns_resolution_and_blocks_http_even_with_bypass_flags(self):
        reg = NodeRegistry(allow_insecure_http=True, resolve_dns=False)
        with patch.dict(os.environ, {"ENVIRONMENT": "production"}, clear=False):
            with patch("security.auth.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 443))]):
                node, _, err = reg.register_node(
                    node_id="evil-prod",
                    node_type="kaggle",
                    base_url="https://rebind.trycloudflare.com",
                    model_id="qwen2.5-7b",
                    inference_token="prod-token-1234567890",
                )
                self.assertIsNone(node)
                self.assertIn("disallowed IP", err)

            node2, _, err2 = reg.register_node(
                node_id="http-prod",
                node_type="kaggle",
                base_url="http://public-node.example.com:8080",
                model_id="qwen2.5-7b",
                inference_token="prod-token-1234567890",
            )
            self.assertIsNone(node2)
            self.assertIn("production", err2)


if __name__ == "__main__":
    unittest.main()
