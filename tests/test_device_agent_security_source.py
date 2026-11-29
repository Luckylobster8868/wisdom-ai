import ast
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AGENT_PATH = ROOT / "wisdom_agent.py"
CANVA_PATH = ROOT / "canva_connector.py"
ORCHESTRATOR_PATH = ROOT / "backend" / "orchestrator.py"


class DeviceAgentSecuritySourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = AGENT_PATH.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source, filename=str(AGENT_PATH))
        cls.functions = {
            node.name: node
            for node in ast.walk(cls.tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        cls.canva_source = CANVA_PATH.read_text(encoding="utf-8")
        cls.canva_tree = ast.parse(cls.canva_source, filename=str(CANVA_PATH))
        cls.canva_functions = {
            node.name: node
            for node in ast.walk(cls.canva_tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        cls.orchestrator_source = ORCHESTRATOR_PATH.read_text(encoding="utf-8")
        cls.orchestrator_tree = ast.parse(
            cls.orchestrator_source, filename=str(ORCHESTRATOR_PATH)
        )
        cls.orchestrator_functions = {
            node.name: node
            for node in ast.walk(cls.orchestrator_tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

    def test_device_agent_source_compiles(self):
        self.assertIsNotNone(self.tree)

    def test_sensitive_voice_and_vision_routes_require_shared_secret(self):
        protected = {
            "enroll_voice_endpoint",
            "list_voice_profiles",
            "delete_voice_profile",
            "vision_start",
            "vision_stop",
            "vision_query",
            "vision_context",
        }
        for name in protected:
            with self.subTest(route=name):
                node = self.functions[name]
                calls = {
                    call.func.id
                    for call in ast.walk(node)
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                }
                self.assertIn("verify_secret", calls)

    def test_sensitive_hud_routes_require_expiring_session(self):
        protected = {
            "serve_hud_app",
            "hud_data",
            "learning_stats",
            "memory_stats",
            "memory_context",
            "export_finetune",
            "task_history",
        }
        for name in protected:
            with self.subTest(route=name):
                calls = {
                    call.func.id
                    for call in ast.walk(self.functions[name])
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                }
                self.assertIn("verify_hud_session", calls)

    def test_hud_session_uses_expiry_and_constant_time_signature_check(self):
        validator = self.functions["_valid_hud_session"]
        calls = {
            call.func.attr
            for call in ast.walk(validator)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
        }
        self.assertIn("compare_digest", calls)
        self.assertIn("time", self.source)
        self.assertIn("HUD_SESSION_TTL_SECONDS", self.source)

    def test_hud_pairing_uses_one_time_expiring_console_code(self):
        issuer = self.functions["_issue_hud_pairing_code"]
        consumer = self.functions["_consume_hud_pairing_code"]
        self.assertIn("token_urlsafe", ast.get_source_segment(self.source, issuer))
        self.assertIn("HUD_PAIRING_TTL_SECONDS", ast.get_source_segment(self.source, issuer))
        consume_source = ast.get_source_segment(self.source, consumer)
        self.assertIn("compare_digest", consume_source)
        self.assertIn("_HUD_PAIRING_CODE = \"\"", consume_source)
        self.assertIn("current < _HUD_PAIRING_EXPIRES_AT", consume_source)

    def test_hud_login_accepts_pairing_code_not_device_secret(self):
        route = self.functions["create_hud_session"]
        names = {node.id for node in ast.walk(route) if isinstance(node, ast.Name)}
        self.assertIn("_consume_hud_pairing_code", names)
        route_source = ast.get_source_segment(self.source, route)
        self.assertNotIn("req.secret", route_source)
        self.assertNotIn("compare_digest(req.secret", route_source)

    def test_hud_cookie_is_http_only_and_same_site_strict(self):
        login = self.functions["create_hud_session"]
        cookie_keywords = {
            keyword.arg: keyword.value
            for node in ast.walk(login)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "set_cookie"
            for keyword in node.keywords
        }
        self.assertTrue(ast.literal_eval(cookie_keywords["httponly"]))
        self.assertEqual(ast.literal_eval(cookie_keywords["samesite"]), "strict")

    def test_canva_management_routes_require_authenticated_hud_session(self):
        for name in ("canva_auth", "canva_status"):
            with self.subTest(route=name):
                calls = {
                    call.func.id
                    for call in ast.walk(self.functions[name])
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                }
                self.assertIn("verify_hud_session", calls)

    def test_canva_oauth_never_falls_back_to_an_unmatched_pkce_verifier(self):
        exchange = self.canva_functions["exchange_code_for_token"]
        calls = {
            call.func.attr
            for call in ast.walk(exchange)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
        }
        self.assertIn("pop", calls)
        self.assertNotIn("popitem", calls)
        self.assertIn('_pkce_state.pop(state, "")', self.canva_source)

    def test_device_registration_retries_after_backend_restart(self):
        heartbeat = self.functions["_registration_heartbeat"]
        source = ast.get_source_segment(self.source, heartbeat)
        self.assertIn("/admin/agent-register", source)
        self.assertIn("AGENT_HEARTBEAT_SECONDS", source)
        self.assertIn("time.sleep", source)
        register = ast.get_source_segment(
            self.source, self.functions["auto_register_backend"]
        )
        self.assertIn("_registration_heartbeat", register)
        self.assertIn("daemon=True", register)

    def test_public_health_endpoint_does_not_disclose_process_list(self):
        node = self.functions["health"]
        source = ast.get_source_segment(self.source, node)
        self.assertNotIn("_running_procs", source)
        self.assertNotIn("adb(", source)
        self.assertIn("capabilities_endpoint", source)

    def test_local_device_exposes_authenticated_capability_manifest(self):
        node = self.functions["get_capabilities"]
        calls = {
            call.func.id
            for call in ast.walk(node)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
        }
        self.assertIn("verify_secret", calls)
        self.assertIn("device_capability_manifest", calls)
        self.assertIn("SUPPORTED_LAPTOP_ACTIONS", self.source)
        self.assertIn("SUPPORTED_PHONE_ACTIONS", self.source)
        self.assertIn('"toggle_mute"', self.source)

    def test_manifest_action_names_stay_in_sync_with_action_implementations(self):
        def declared_actions(name):
            assignment = next(
                node for node in ast.walk(self.tree)
                if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == name
                        for target in node.targets)
            )
            return set(ast.literal_eval(assignment.value.args[0]))

        laptop_start = self.source.index("def laptop_action(")
        phone_start = self.source.index("def phone_action(")
        api_start = self.source.index("# API ROUTES", phone_start)
        laptop_source = self.source[laptop_start:phone_start]
        phone_source = self.source[phone_start:api_start]

        def implemented_actions(source):
            names = set(re.findall(
                r"""(?:if|elif)\s+action\s*==\s*["']([^"']+)["']""",
                source,
            ))
            for group in re.findall(r"""action\s+in\s*\(([^)]*)\)""", source):
                names.update(re.findall(r"""["']([^"']+)["']""", group))
            return names

        self.assertEqual(implemented_actions(laptop_source),
                         declared_actions("SUPPORTED_LAPTOP_ACTIONS"))
        self.assertEqual(implemented_actions(phone_source),
                         declared_actions("SUPPORTED_PHONE_ACTIONS"))

    def test_optional_capabilities_report_dependency_health_not_module_import_only(self):
        manifest = self.functions["device_capability_manifest"]
        source = ast.get_source_segment(self.source, manifest)
        for capability in ("camera_capture", "screen_capture", "object_detection",
                           "vision_provider", "voice_biometrics"):
            with self.subTest(capability=capability):
                self.assertIn(capability, source)
        self.assertIn("RESEMBLYZER_OK", source)
        self.assertIn("MSS_OK", source)
        self.assertIn("YOLO_OK", source)

    def test_local_action_endpoint_rejects_unknown_device_actions(self):
        node = self.functions["execute_action"]
        names = {
            child.id for child in ast.walk(node) if isinstance(child, ast.Name)
        }
        self.assertIn("allowed_actions", names)
        self.assertIn("SUPPORTED_LAPTOP_ACTIONS", self.source)
        self.assertIn("SUPPORTED_PHONE_ACTIONS", self.source)

    def test_valid_gemini_and_cerebras_plans_stop_fallback_chain(self):
        node = self.orchestrator_functions["_execute_device_action"]
        source = ast.get_source_segment(self.orchestrator_source, node)
        for marker in ("mg.group(0)", "mc.group(0)"):
            with self.subTest(marker=marker):
                parsed_at = source.index(f"intent = _j.loads({marker})")
                accepted_at = source.index("_intent_parsed = True", parsed_at)
                self.assertGreater(accepted_at, parsed_at)

    def test_gemini_planner_key_is_not_put_in_url(self):
        node = self.orchestrator_functions["_execute_device_action"]
        source = ast.get_source_segment(self.orchestrator_source, node)
        self.assertIn('headers={"x-goog-api-key": gemini_key', source)
        self.assertNotIn(":generateContent?key={gemini_key}", source)

    def test_device_planning_and_dispatch_use_async_http(self):
        node = self.orchestrator_functions["_execute_device_action"]
        source = ast.get_source_segment(self.orchestrator_source, node)
        self.assertIn("async def _device_get", source)
        self.assertIn("async def _device_post", source)
        self.assertIn("await _device_get(", source)
        self.assertIn("await _device_post(", source)
        self.assertNotIn("= httpx.get(", source)
        self.assertNotIn("= httpx.post(", source)

    def test_central_device_planner_uses_live_manifest_and_validates_before_execution(self):
        node = self.orchestrator_functions["_execute_device_action"]
        source = ast.get_source_segment(self.orchestrator_source, node)
        self.assertIn("/capabilities", source)
        self.assertIn("validated_steps = []", source)
        self.assertIn("len(steps) > 25", source)
        self.assertIn("action not in allowed", source)
        self.assertIn("Nothing was executed", source)

    def test_voice_command_authorization_fails_closed_and_requires_owner(self):
        helper = self.functions["_orb_authorize_voice_command"]
        source = ast.get_source_segment(self.source, helper)
        self.assertIn("_voice_biometrics is None", source)
        self.assertIn('require_role="owner"', source)
        self.assertIn('getattr(result, "authorized", False)', source)

    def test_wake_loop_authenticates_recorded_audio_before_transcription(self):
        wake = self.functions["_orb_wake_loop"]
        calls = [
            node.func.id for node in ast.walk(wake)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        ]
        self.assertIn("_orb_authorize_voice_command", calls)
        self.assertIn("_orb_transcribe", calls)
        source = ast.get_source_segment(self.source, wake)
        self.assertLess(source.index("_orb_authorize_voice_command(audio_bytes)"),
                        source.index("_orb_transcribe(audio_bytes)"))

    def test_vision_is_not_started_automatically_on_agent_boot(self):
        loader = self.functions["_load_wisdom_modules"]
        calls = [
            call
            for call in ast.walk(loader)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "start"
        ]
        self.assertEqual(calls, [])

    def test_server_binds_to_configured_loopback_default(self):
        host_assignment = next(
            node for node in ast.walk(self.tree)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "AGENT_HOST"
                    for target in node.targets)
        )
        defaults = [
            ast.literal_eval(call.args[1])
            for call in ast.walk(host_assignment.value)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "getenv"
            and len(call.args) > 1
            and isinstance(call.args[1], ast.Constant)
        ]
        self.assertIn("127.0.0.1", defaults)

        server_calls = [
            node for node in ast.walk(self.tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "run"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "uvicorn"
        ]
        self.assertTrue(server_calls)
        host_keywords = [kw.value.id for call in server_calls for kw in call.keywords
                         if kw.arg == "host" and isinstance(kw.value, ast.Name)]
        self.assertIn("AGENT_HOST", host_keywords)


if __name__ == "__main__":
    unittest.main()
