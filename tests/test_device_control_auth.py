import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from backend.routers.device_control import (
    DEVICE_CONTROL_COOKIE,
    _session_token,
    _valid_session,
    require_device_control,
    router as device_control_router,
)
from backend.routers.chat import router as chat_router
from backend.routers.stream import router as stream_router
from backend.routers.agent_progress import router as agent_progress_router
from backend.routers.images import router as images_router
from backend.routers.generate import router as generate_router
from backend.routers.documents import router as documents_router
from backend.routers.quantum import router as quantum_router
from backend.connectors import router as connectors_router
from backend.models.schemas import ChatResponse, ResponseStatus


class _PipelineStub:
    async def process(self, body):
        return ChatResponse(status=ResponseStatus.OK, response="owner-authorized")


class DeviceControlAuthTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(
            os.environ,
            {
                "DEVICE_CONTROL_KEY": "owner-control-key-for-ci",
                "WISDOM_AGENT_SECRET": "device-secret-for-ci",
            },
        )
        self.env.start()
        self.app = FastAPI()
        self.app.include_router(device_control_router)
        self.app.include_router(chat_router)
        self.app.include_router(stream_router)
        self.app.include_router(agent_progress_router)
        self.app.include_router(images_router)
        self.app.include_router(generate_router)
        self.app.include_router(documents_router)
        self.app.include_router(quantum_router)
        self.app.include_router(connectors_router, prefix="/connectors")
        self.app.state.pipeline = _PipelineStub()
        self.client = TestClient(self.app)

    def tearDown(self):
        self.client.close()
        self.env.stop()

    def test_session_signature_expiry_and_tampering(self):
        token = _session_token(now=1000)
        self.assertTrue(_valid_session(token, now=1001))
        self.assertFalse(
            _valid_session(token, now=1000 + 8 * 60 * 60)
        )
        self.assertFalse(_valid_session(token + "x", now=1001))

    def test_browser_login_sets_http_only_owner_cookie(self):
        response = self.client.post(
            "/device/session",
            json={"key": "owner-control-key-for-ci"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        cookie = response.headers.get("set-cookie", "").lower()
        self.assertIn(DEVICE_CONTROL_COOKIE, cookie)
        self.assertIn("httponly", cookie)
        self.assertIn("samesite=strict", cookie)
        self.assertTrue(self.client.get("/device/session").json()["active"])

    def test_authenticated_browser_session_can_use_agent_mode(self):
        login = self.client.post(
            "/device/session",
            json={"key": "owner-control-key-for-ci"},
        )
        self.assertEqual(login.status_code, 200)
        response = self.client.post(
            "/chat",
            json={"message": "open Chrome", "agent_mode": True},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["response"], "owner-authorized")

    def test_invalid_or_missing_owner_key_cannot_create_session(self):
        bad = self.client.post("/device/session", json={"key": "wrong"})
        self.assertEqual(bad.status_code, 403)
        missing = self.client.post("/device/session", json={"key": ""})
        self.assertEqual(missing.status_code, 422)

    def test_logout_revokes_browser_cookie(self):
        self.client.post(
            "/device/session",
            json={"key": "owner-control-key-for-ci"},
        )
        response = self.client.delete("/device/session")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(self.client.get("/device/session").json()["active"])

    def test_device_agent_process_can_authenticate_without_browser_cookie(self):
        request = SimpleNamespace(cookies={})
        require_device_control(request, "device-secret-for-ci")

    def test_invalid_device_agent_secret_is_rejected(self):
        request = SimpleNamespace(cookies={})
        with self.assertRaises(HTTPException):
            require_device_control(request, "wrong-secret")

    def test_normal_chat_remains_available_without_device_control_login(self):
        response = self.client.post(
            "/chat",
            json={"message": "Explain recursion", "agent_mode": False},
        )
        self.assertEqual(response.status_code, 200, response.text)

    def test_local_voice_agent_uses_private_device_secret_header(self):
        source = (Path(__file__).resolve().parents[1] / "wisdom_agent.py").read_text(encoding="utf-8")
        self.assertIn('headers={"X-Device-Control-Secret": SECRET_KEY}', source)

    def test_connected_account_connectors_require_owner_session(self):
        status = self.client.get("/connectors/status")
        self.assertEqual(status.status_code, 403, status.text)
        write = self.client.post(
            "/connectors/discord",
            json={"action": "send_message", "text": "not authorized"},
        )
        self.assertEqual(write.status_code, 403, write.text)

    def test_public_connector_catalog_remains_available(self):
        response = self.client.get("/connectors/list")
        self.assertEqual(response.status_code, 200, response.text)

    def test_quantum_jobs_require_owner_session_but_metadata_is_public(self):
        run = self.client.post(
            "/quantum/run",
            json={"task_type": "bell_state", "params": {}, "shots": 128},
        )
        self.assertEqual(run.status_code, 403, run.text)
        jobs = self.client.get("/quantum/jobs")
        self.assertEqual(jobs.status_code, 403, jobs.text)
        backends = self.client.get("/quantum/backends")
        self.assertEqual(backends.status_code, 200, backends.text)
        tasks = self.client.get("/quantum/tasks")
        self.assertEqual(tasks.status_code, 200, tasks.text)

    def test_shared_document_ingest_and_memory_counts_require_owner_session(self):
        ingest = self.client.post(
            "/ingest",
            json={"content": "This is a sufficiently long document payload that would poison the shared knowledge base if anonymous ingestion were allowed.", "source": "anonymous", "title": "bad"},
        )
        self.assertEqual(ingest.status_code, 403, ingest.text)
        count = self.client.get("/memory/count")
        self.assertEqual(count.status_code, 403, count.text)

    def test_server_project_generation_requires_owner_session(self):
        response = self.client.post(
            "/generate/project",
            json={"description": "private project", "project_name": "private", "language": "python"},
        )
        self.assertEqual(response.status_code, 403, response.text)

    def test_provider_backed_image_generation_requires_owner_session(self):
        response = self.client.post(
            "/images/generate",
            json={"prompt": "private test image", "count": 1},
        )
        self.assertEqual(response.status_code, 403, response.text)

    def test_public_image_style_metadata_remains_available(self):
        response = self.client.get("/images/styles")
        self.assertEqual(response.status_code, 200, response.text)

    def test_canva_push_requires_owner_session(self):
        response = self.client.post(
            "/images/send_to_canva",
            json={"image_b64": "ZmFrZQ==", "design_type": "poster", "title": "test"},
        )
        self.assertEqual(response.status_code, 403, response.text)

    def test_agent_progress_ingest_requires_configured_device_secret(self):
        missing = self.client.post(
            "/agent/progress",
            json={"run_id": "ci-run", "message": "private task output"},
        )
        self.assertEqual(missing.status_code, 401)
        accepted = self.client.post(
            "/agent/progress",
            headers={"X-Agent-Secret": "device-secret-for-ci"},
            json={"run_id": "ci-run", "message": "private task output"},
        )
        self.assertEqual(accepted.status_code, 200, accepted.text)

    def test_agent_progress_fails_closed_when_device_secret_is_missing(self):
        with patch.dict(os.environ, {"WISDOM_AGENT_SECRET": ""}):
            response = self.client.post(
                "/agent/progress",
                headers={"X-Agent-Secret": "anything"},
                json={"run_id": "missing-secret", "message": "should not be accepted"},
            )
        self.assertEqual(response.status_code, 503)

    def test_agent_progress_status_and_stream_require_owner_session(self):
        status = self.client.get("/agent/progress/status/ci-run")
        self.assertEqual(status.status_code, 403)
        stream = self.client.get("/agent/progress/stream/ci-run")
        self.assertEqual(stream.status_code, 403)

        self.client.post(
            "/device/session",
            json={"key": "owner-control-key-for-ci"},
        )
        status = self.client.get("/agent/progress/status/ci-run")
        self.assertEqual(status.status_code, 200, status.text)

    def test_public_chat_cannot_request_device_actions_without_owner_session(self):
        response = self.client.post(
            "/chat",
            json={"message": "open Chrome", "agent_mode": True},
        )
        self.assertEqual(response.status_code, 403, response.text)

    def test_frontend_uses_owner_session_and_never_embeds_device_secret(self):
        frontend = (Path(__file__).resolve().parents[1] / "frontend" / "index.html").read_text(encoding="utf-8")
        self.assertIn("ensureDeviceControlSession", frontend)
        self.assertIn("credentials:\"same-origin\"", frontend)
        self.assertIn("DEVICE_CONTROL_KEY", frontend)
        self.assertIn("if(!(await ensureDeviceControlSession()))", frontend)
        self.assertIn("No computer action was sent", frontend)
        self.assertNotIn("mysecret123", frontend)
        self.assertNotIn("device-secret-for-ci", frontend)

    def test_stream_chat_cannot_request_device_actions_without_owner_session(self):
        response = self.client.post(
            "/chat/stream",
            json={"message": "open Chrome", "agent_mode": True},
        )
        self.assertEqual(response.status_code, 403, response.text)


if __name__ == "__main__":
    unittest.main()
