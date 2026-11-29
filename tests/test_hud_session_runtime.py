import os
import time
import unittest

os.environ["WISDOM_AGENT_SECRET"] = "ci-hud-session-secret"

from fastapi.testclient import TestClient

import wisdom_agent as agent


class HudSessionRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.original_secret = agent.SECRET_KEY
        agent.SECRET_KEY = "ci-hud-session-secret"
        with agent._HUD_PAIRING_LOCK:
            agent._HUD_PAIRING_CODE = ""
            agent._HUD_PAIRING_EXPIRES_AT = 0.0
        self.client = TestClient(agent.app)

    def tearDown(self):
        self.client.close()
        agent.SECRET_KEY = self.original_secret
        with agent._HUD_PAIRING_LOCK:
            agent._HUD_PAIRING_CODE = ""
            agent._HUD_PAIRING_EXPIRES_AT = 0.0

    def test_pairing_code_expires_and_can_only_be_consumed_once(self):
        code = agent._issue_hud_pairing_code(now=1000)
        self.assertTrue(agent._consume_hud_pairing_code(code, now=1001))
        self.assertFalse(agent._consume_hud_pairing_code(code, now=1002))

        expired = agent._issue_hud_pairing_code(now=2000)
        self.assertFalse(
            agent._consume_hud_pairing_code(expired, now=2000 + agent.HUD_PAIRING_TTL_SECONDS)
        )

    def test_session_signature_rejects_expiry_and_tampering(self):
        now = int(time.time())
        token = agent._make_hud_session(now=now)
        self.assertTrue(agent._valid_hud_session(token, now=now + 1))
        self.assertFalse(
            agent._valid_hud_session(token, now=now + agent.HUD_SESSION_TTL_SECONDS)
        )
        self.assertFalse(agent._valid_hud_session(token + "x", now=now + 1))

    def test_hud_login_sets_http_only_cookie_and_unlocks_protected_page(self):
        code = agent._issue_hud_pairing_code()
        response = self.client.post("/hud/session", json={"pairing_code": code})
        self.assertEqual(response.status_code, 200, response.text)
        cookie = response.headers.get("set-cookie", "").lower()
        self.assertIn("httponly", cookie)
        self.assertIn("samesite=strict", cookie)
        self.assertIn(agent.HUD_SESSION_COOKIE, cookie)

        protected = self.client.get("/hud/app")
        self.assertEqual(protected.status_code, 200)
        self.assertIn("wisdom", protected.text.lower())

        replay = self.client.post("/hud/session", json={"pairing_code": code})
        self.assertEqual(replay.status_code, 403)

    def test_protected_hud_page_rejects_missing_session(self):
        response = self.client.get("/hud/app")
        self.assertEqual(response.status_code, 401)


if __name__ == "__main__":
    unittest.main()
