import os
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.config import cfg
from backend.routers.health import router


class HealthControlAuthTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(router)
        self.client = TestClient(self.app)
        self.original_active = cfg.app.active

    def tearDown(self):
        cfg.app.active = self.original_active
        self.client.close()

    def test_kill_and_restore_fail_closed_without_configured_secret(self):
        with patch.dict(os.environ, {"KILL_SECRET": ""}):
            denied = self.client.post("/kill", headers={"X-Kill-Secret": "change_me"})
            self.assertEqual(denied.status_code, 503, denied.text)
            denied_restore = self.client.post("/restore", headers={"X-Kill-Secret": "change_me"})
            self.assertEqual(denied_restore.status_code, 503, denied_restore.text)

    def test_kill_and_restore_require_correct_secret(self):
        with patch.dict(os.environ, {"KILL_SECRET": "separate-long-kill-secret"}):
            denied = self.client.post("/kill", headers={"X-Kill-Secret": "wrong"})
            self.assertEqual(denied.status_code, 403, denied.text)

            stopped = self.client.post(
                "/kill",
                headers={"X-Kill-Secret": "separate-long-kill-secret"},
            )
            self.assertEqual(stopped.status_code, 200, stopped.text)
            self.assertFalse(cfg.app.active)

            restored = self.client.post(
                "/restore",
                headers={"X-Kill-Secret": "separate-long-kill-secret"},
            )
            self.assertEqual(restored.status_code, 200, restored.text)
            self.assertTrue(cfg.app.active)

    def test_legacy_query_secret_remains_compatible(self):
        with patch.dict(os.environ, {"KILL_SECRET": "separate-long-kill-secret"}):
            response = self.client.post("/restore?secret=separate-long-kill-secret")
            self.assertEqual(response.status_code, 200, response.text)


if __name__ == "__main__":
    unittest.main()
