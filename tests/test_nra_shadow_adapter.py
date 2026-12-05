"""Comprehensive Phase 2 tests for isolated NRA-X adaptive telemetry shadow integration."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.cognition.nra_adapter import (
    NRATelemetrySampler,
    NRATelemetryShadowAdapter,
    get_nra_shadow_adapter,
    reset_nra_shadow_adapter,
    sample_operational_signals,
    start_nra_shadow_sampler,
    stop_nra_shadow_sampler,
)
from backend.config import cfg, get_nra_norm_mode, is_nra_enabled, is_nra_shadow_enabled
from backend.models.schemas import ChatResponse, ResponseStatus
from backend.routers import admin, chat
from monitoring.logger import MetricsStore, metrics


REPO_ROOT = str(Path(__file__).resolve().parent.parent)


class TestNRAConfigAndLazyInit(unittest.TestCase):
    def tearDown(self) -> None:
        reset_nra_shadow_adapter()

    def test_flags_default_disabled(self) -> None:
        env_clean = {k: v for k, v in os.environ.items() if k not in ("NRA_ENABLED", "NRA_SHADOW_ENABLED")}
        with patch.dict(os.environ, env_clean, clear=True):
            self.assertFalse(cfg.nra.enabled)
            self.assertFalse(cfg.nra.shadow_enabled)
            self.assertFalse(is_nra_enabled())
            self.assertFalse(is_nra_shadow_enabled())

        # Shadow flag alone cannot enable NRA when NRA_ENABLED=false
        with patch.dict(os.environ, {"NRA_ENABLED": "false", "NRA_SHADOW_ENABLED": "true"}, clear=False):
            self.assertFalse(is_nra_enabled())
            self.assertFalse(is_nra_shadow_enabled())

        with patch.dict(os.environ, {"NRA_ENABLED": "true", "NRA_SHADOW_ENABLED": "true"}, clear=False):
            self.assertTrue(is_nra_enabled())
            self.assertTrue(is_nra_shadow_enabled())

    def test_lazy_import_and_disabled_noop(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "from backend.cognition.nra_adapter import NRATelemetryShadowAdapter; "
                    "a = NRATelemetryShadowAdapter(enabled=False); "
                    "r = a.observe('http_mean_latency_ms', 42.0); "
                    "assert r['status'] == 'disabled'; "
                    "assert not a.is_initialized; "
                    "assert 'backend.cognition.nra_x' not in sys.modules; "
                    "print('LAZY_OK')"
                ),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("LAZY_OK", proc.stdout)


class TestNRAAdapterSafetyAndIsolation(unittest.TestCase):
    def tearDown(self) -> None:
        reset_nra_shadow_adapter()

    def test_cold_start_warmup_and_causal_scoring(self) -> None:
        adapter = NRATelemetryShadowAdapter(
            enabled=True,
            window_size=6,
            block_len=6,
            audit_len=4,
            max_history=32,
            min_samples_for_confidence=4,
            step_budget_ms=50.0,
        )
        self.assertFalse(adapter.is_initialized)
        status_cold = adapter.get_status()
        self.assertEqual(status_cold["stream_count"], 0)
        self.assertEqual(status_cold["recent_history"], [])

        # First window_size - 1 observations MUST stay in warmup (zero fabricated history)
        for i in range(5):
            rec = adapter.observe("http_mean_latency_ms", 10.0 + i)
            self.assertEqual(rec["status"], "warmup")
            self.assertFalse(rec["ready"])
            self.assertIsNone(rec["prediction"])
            self.assertFalse(rec["actual_scored"])

        # Step 6 completes window -> causal prediction produced for step 7
        rec6 = adapter.observe("http_mean_latency_ms", 15.0)
        self.assertEqual(rec6["status"], "shadow_ok")
        self.assertTrue(rec6["ready"])
        self.assertIsInstance(rec6["prediction"], float)
        self.assertFalse(rec6["actual_scored"])

        # Step 7 scores step 6's prediction against actual observation
        rec7 = adapter.observe("http_mean_latency_ms", 16.0)
        self.assertEqual(rec7["status"], "shadow_ok")
        self.assertTrue(rec7["actual_scored"])
        self.assertAlmostEqual(rec7["prediction_error"], abs(16.0 - rec6["prediction"]), places=6)
        self.assertAlmostEqual(rec7["persistence_error"], abs(16.0 - 15.0), places=6)

    def test_invalid_inputs_nan_inf_and_recovery(self) -> None:
        adapter = NRATelemetryShadowAdapter(enabled=True, window_size=4, max_history=50, step_budget_ms=50.0)
        bad_values = [True, False, np.bool_(True), None, "12.5", "", float("nan"), float("inf"), float("-inf"), [1], {"a": 1}]
        for bad in bad_values:
            rec = adapter.observe("http_error_rate", bad)
            self.assertEqual(rec["status"], "rejected")
            self.assertFalse(rec["valid"])
            self.assertTrue(rec["skipped"])

        # Sensitive / prompt-like signal IDs are rejected without echoing prompt content
        prompt_rec = adapter.observe("Bearer sk-secret-user-prompt-text-do-not-store", 10.0)
        self.assertEqual(prompt_rec["status"], "rejected")
        self.assertEqual(prompt_rec["signal_id"], "<invalid>")

        # Valid observations recover cleanly after garbage inputs
        for v in (0.01, 0.02, 0.03, 0.04, 0.05):
            r = adapter.observe("http_error_rate", v)
            self.assertTrue(r["valid"])
            self.assertFalse(r["skipped"])
        self.assertEqual(r["status"], "shadow_ok")
        self.assertTrue(np.isfinite(r["prediction"]))

        # Verify no prompt substring leaked anywhere in status dump
        status_text = repr(adapter.get_status(history_limit=50))
        self.assertNotIn("sk-secret", status_text)

    def test_signal_isolation_and_bounded_memory(self) -> None:
        max_hist = 12
        adapter = NRATelemetryShadowAdapter(
            enabled=True,
            window_size=4,
            block_len=4,
            audit_len=2,
            max_history=max_hist,
            max_streams=2,
            step_budget_ms=50.0,
        )
        for i in range(40):
            adapter.observe("latency_ms", 100.0 + i)
            adapter.observe("error_rate", (i % 3) * 0.01)

        # Third unknown stream rejected cleanly by max_streams=2 cap
        dropped = adapter.observe("third_stream", 5.0)
        self.assertTrue(dropped["skipped"])
        self.assertEqual(dropped["reason"], "max_streams_reached")

        status = adapter.get_status(history_limit=50)
        self.assertEqual(status["stream_count"], 2)
        self.assertEqual(status["dropped_unknown_streams"], 1)
        self.assertEqual(len(status["recent_history"]), max_hist)
        self.assertEqual(status["streams"]["latency_ms"]["history_len"], max_hist)
        self.assertEqual(status["streams"]["error_rate"]["history_len"], max_hist)
        self.assertEqual(status["streams"]["latency_ms"]["samples_valid"], 40)
        self.assertEqual(status["streams"]["error_rate"]["samples_valid"], 40)
        self.assertAlmostEqual(status["streams"]["latency_ms"]["latest"]["value"], 139.0)
        self.assertAlmostEqual(status["streams"]["error_rate"]["latest"]["value"], (39 % 3) * 0.01)

    def test_concurrent_observation_and_status_reads(self) -> None:
        adapter = NRATelemetryShadowAdapter(enabled=True, window_size=4, max_history=64, max_streams=4, step_budget_ms=50.0)
        errors: list[Exception] = []

        def worker(tid: int) -> None:
            try:
                sig = f"sig_{tid % 3}"
                for step in range(30):
                    res = adapter.observe(sig, float(step + tid))
                    if res["status"] not in ("warmup", "shadow_ok"):
                        raise AssertionError(f"Unexpected status: {res}")
                    if step % 5 == 0:
                        _ = adapter.get_status(history_limit=10)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(worker, range(6)))

        self.assertEqual(errors, [])
        status = adapter.get_status()
        total_valid = sum(s["samples_valid"] for s in status["streams"].values())
        self.assertEqual(total_valid, 180)
        self.assertEqual(status["exceptions_total"], 0)

    def test_execution_budget_and_exception_isolation(self) -> None:
        adapter = NRATelemetryShadowAdapter(
            enabled=True,
            window_size=4,
            block_len=8,
            audit_len=4,
            step_budget_ms=1.0,
            cooldown_steps=2,
        )
        for v in (1.0, 2.0, 3.0, 4.0):
            adapter.observe("slow_sig", v)

        stream = adapter._streams["slow_sig"]
        orig_predict = stream.stepper.predict

        def slow_predict(window: np.ndarray) -> float:
            time.sleep(0.015)
            return orig_predict(window)

        stream.stepper.predict = slow_predict
        budget_res = adapter.observe("slow_sig", 5.0)
        self.assertEqual(budget_res["status"], "budget_exceeded")
        self.assertTrue(budget_res["budget_exceeded"])
        self.assertTrue(budget_res["skipped"])

        # Immediate follow-up hits cooldown cleanly in microseconds without invoking slow_predict
        cooldown_res = adapter.observe("slow_sig", 6.0)
        self.assertEqual(cooldown_res["reason"], "budget_cooldown")
        self.assertTrue(cooldown_res["skipped"])

        # Step after cooldown recovers once predictor raises, then fails open without crashing
        adapter.observe("slow_sig", 7.0)  # consumes cooldown step 2
        adapter.step_budget_ms = 50.0

        def broken_predict(_window: np.ndarray) -> float:
            raise RuntimeError("simulated math failure")

        stream.stepper.predict = broken_predict
        err_res = adapter.observe("slow_sig", 8.0)
        self.assertEqual(err_res["status"], "error")
        self.assertEqual(err_res["error"], "RuntimeError")
        self.assertTrue(err_res["skipped"])

        # Restore working predictor and confirm stream recovers cleanly
        stream.stepper.predict = orig_predict
        ok_res = adapter.observe("slow_sig", 9.0)
        self.assertEqual(ok_res["status"], "shadow_ok")
        self.assertTrue(np.isfinite(ok_res["prediction"]))


class TestTelemetrySamplerAdminAndChatNonInterference(unittest.TestCase):
    def tearDown(self) -> None:
        stop_nra_shadow_sampler()
        reset_nra_shadow_adapter()

    def test_metrics_store_interval_and_sampler_lifecycle(self) -> None:
        store = MetricsStore()
        store.mark_http_start()
        self.assertEqual(store.in_flight_requests(), 1)
        store.mark_http_end(latency_ms=25.0, status_code=200)
        store.mark_http_start()
        store.mark_http_end(latency_ms=75.0, status_code=503)
        self.assertEqual(store.in_flight_requests(), 0)

        snap = store.snapshot_interval(reset=True)
        self.assertAlmostEqual(snap["http_mean_latency_ms"], 50.0)
        self.assertAlmostEqual(snap["http_max_latency_ms"], 75.0)
        self.assertAlmostEqual(snap["http_error_rate"], 0.5)
        self.assertEqual(snap["in_flight_requests"], 0.0)
        self.assertEqual(store.get_all()["requests_total"], 0)

        # Idle interval reports genuine zeros (zero carry-forward)
        idle_snap = store.snapshot_interval(reset=True)
        self.assertEqual(idle_snap["http_mean_latency_ms"], 0.0)
        self.assertEqual(idle_snap["http_requests_per_sec"], 0.0)

        # Sampler refuses start when disabled
        with patch.dict(os.environ, {"NRA_ENABLED": "false", "NRA_SHADOW_ENABLED": "false"}, clear=False):
            self.assertFalse(start_nra_shadow_sampler())

        # Sampler starts and ticks cleanly in background when both flags true
        adapter = NRATelemetryShadowAdapter(enabled=True, window_size=4, sample_interval_sec=0.05, step_budget_ms=50.0)
        sampler = NRATelemetrySampler(adapter=adapter, signal_collector=sample_operational_signals, interval_sec=0.05)
        self.assertTrue(sampler.start())
        try:
            deadline = time.monotonic() + 2.0
            while sampler.ticks < 5 and time.monotonic() < deadline:
                time.sleep(0.03)
            self.assertGreaterEqual(sampler.ticks, 5)
            self.assertEqual(sampler.tick_errors, 0)
        finally:
            sampler.stop()
        self.assertFalse(sampler.is_running)

    def test_admin_nra_shadow_auth_and_zero_effect_on_chat(self) -> None:
        app = FastAPI()
        app.include_router(admin.router, prefix="/admin")
        app.include_router(chat.router)

        @app.middleware("http")
        async def _http_mw(request, call_next):
            start = time.time()
            code = 500
            metrics.mark_http_start()
            try:
                resp = await call_next(request)
                code = resp.status_code
                return resp
            finally:
                metrics.mark_http_end((time.time() - start) * 1000, code)

        fake_pipeline = SimpleNamespace(
            process=AsyncMock(
                return_value=ChatResponse(
                    status=ResponseStatus.OK,
                    response="Deterministic test answer",
                    response_id="resp-shadow-check",
                    verified=True,
                    verification_score=9,
                )
            )
        )
        app.state.pipeline = fake_pipeline

        env_cfg = {
            "API_KEYS": "valid_api_key_for_chat_testing_123",
            "REQUIRE_API_KEY": "true",
            "ADMIN_SECRET": "strong_admin_secret_123",
            "ENVIRONMENT": "development",
        }
        client = TestClient(app)

        with patch.dict(os.environ, env_cfg, clear=False):
            # Admin endpoint fails closed without secret
            unauth = client.get("/admin/nra-shadow")
            self.assertIn(unauth.status_code, (401, 403))

            # Disabled baseline
            with patch.dict(os.environ, {"NRA_ENABLED": "false", "NRA_SHADOW_ENABLED": "false"}, clear=False):
                admin_off = client.get("/admin/nra-shadow", headers={"X-Admin-Secret": "strong_admin_secret_123"})
                self.assertEqual(admin_off.status_code, 200)
                self.assertFalse(admin_off.json()["active"])
                self.assertFalse(admin_off.json()["initialized"])

                r_off = client.post(
                    "/chat",
                    json={"message": "Explain Newton second law"},
                    headers={"X-API-Key": "valid_api_key_for_chat_testing_123"},
                )

            # Shadow-enabled run + sampler tick
            with patch.dict(os.environ, {"NRA_ENABLED": "true", "NRA_SHADOW_ENABLED": "true"}, clear=False):
                reset_nra_shadow_adapter()
                adapter = get_nra_shadow_adapter()
                sampler = NRATelemetrySampler(adapter=adapter, interval_sec=0.05)
                sampler.tick()

                r_on = client.post(
                    "/chat",
                    json={"message": "Explain Newton second law"},
                    headers={"X-API-Key": "valid_api_key_for_chat_testing_123"},
                )
                sampler.tick()

                admin_on = client.get("/admin/nra-shadow", headers={"X-Admin-Secret": "strong_admin_secret_123"})
                self.assertEqual(admin_on.status_code, 200)
                payload = admin_on.json()
                self.assertTrue(payload["active"])
                self.assertTrue(payload["shadow_only"])
                self.assertIn("http_mean_latency_ms", payload["streams"])
                # User message prompt MUST NOT appear in NRA telemetry diagnostics
                self.assertNotIn("Newton", repr(payload))

        self.assertEqual(r_off.status_code, 200)
        self.assertEqual(r_on.status_code, 200)
        self.assertEqual(r_off.json(), r_on.json())

        # Confirm AIRouter and HippoRAG have zero imports of nra_x or nra_adapter
        router_src = (Path(REPO_ROOT) / "backend" / "providers" / "router.py").read_text(encoding="utf-8")
        hippo_src = (Path(REPO_ROOT) / "memory" / "hipporag.py").read_text(encoding="utf-8")
        self.assertNotIn("nra_x", router_src)
        self.assertNotIn("nra_adapter", router_src)
        self.assertNotIn("nra_x", hippo_src)
        self.assertNotIn("nra_adapter", hippo_src)


class TestCausalNormalizationAndRegimeDetection(unittest.TestCase):
    def tearDown(self) -> None:
        reset_nra_shadow_adapter()

    def test_causal_prefix_equivalence_no_future_leakage(self) -> None:
        """Identical prefixes must yield byte-identical predictions and scalers regardless of future values."""
        prefix = [12.0 + 3.0 * np.sin(0.5 * i) + 0.2 * i for i in range(40)]
        future_a = prefix + [99999.0, -99999.0, 50000.0]
        future_b = prefix + [1.0, 2.0, 3.0]

        for mode in ("none", "zscore", "robust"):
            a1 = NRATelemetryShadowAdapter(
                enabled=True,
                window_size=8,
                block_len=8,
                audit_len=4,
                normalization_mode=mode,
                norm_window=16,
                step_budget_ms=50.0,
            )
            a2 = NRATelemetryShadowAdapter(
                enabled=True,
                window_size=8,
                block_len=8,
                audit_len=4,
                normalization_mode=mode,
                norm_window=16,
                step_budget_ms=50.0,
            )
            out1 = [a1.observe("sig", v) for v in future_a][: len(prefix)]
            out2 = [a2.observe("sig", v) for v in future_b][: len(prefix)]

            for r1, r2 in zip(out1, out2):
                self.assertEqual(r1["norm_loc"], r2["norm_loc"])
                self.assertEqual(r1["norm_scale"], r2["norm_scale"])
                self.assertEqual(r1["prediction"], r2["prediction"])
                self.assertEqual(r1["raw_nra_prediction"], r2["raw_nra_prediction"])
                self.assertEqual(r1["regime_id"], r2["regime_id"])
                self.assertEqual(r1["confidence"], r2["confidence"])

    def test_zero_variance_spikes_scale_jump_and_missing_obs_stability(self) -> None:
        for mode in ("zscore", "robust"):
            adapter = NRATelemetryShadowAdapter(
                enabled=True,
                window_size=8,
                block_len=8,
                audit_len=4,
                normalization_mode=mode,
                norm_window=16,
                step_budget_ms=50.0,
            )
            # Zero-variance constant plateau
            for _ in range(24):
                rec = adapter.observe("const_sig", 100.0)
                self.assertTrue(np.isfinite(rec["norm_scale"]))
                self.assertGreater(rec["norm_scale"], 0.0)
                if rec["ready"]:
                    self.assertTrue(np.isfinite(rec["prediction"]))
                    self.assertAlmostEqual(rec["prediction"], 100.0, delta=15.0)

            # Single huge spike + missing (None/NaN) + return to baseline
            spike_rec = adapter.observe("const_sig", 5000.0)
            self.assertTrue(np.isfinite(spike_rec["prediction"]))
            miss_rec = adapter.observe("const_sig", None)
            self.assertTrue(miss_rec["skipped"])
            nan_rec = adapter.observe("const_sig", float("nan"))
            self.assertTrue(nan_rec["skipped"])

            for _ in range(12):
                rec = adapter.observe("const_sig", 100.0)
                self.assertTrue(np.isfinite(rec["prediction"]))
                self.assertGreater(rec["norm_scale"], 0.0)

            if mode == "robust":
                # Robust median stays anchored at 100.0 despite transient 5000.0 spike
                self.assertAlmostEqual(rec["norm_loc"], 100.0, delta=1e-6)

            # Sustained scale jump to 250.0 tracks in original units cleanly
            for _ in range(25):
                jump_rec = adapter.observe("const_sig", 250.0)
                self.assertTrue(np.isfinite(jump_rec["prediction"]))
            self.assertAlmostEqual(jump_rec["prediction"], 250.0, delta=25.0)

    def test_scale_invariance_and_original_unit_reconstruction(self) -> None:
        base_wave = [1.0 + 0.5 * np.sin(0.6 * i) + 0.2 * np.cos(1.2 * i) for i in range(48)]
        scaled_wave = [500.0 + 1000.0 * v for v in base_wave]

        for mode in ("zscore", "robust"):
            a_base = NRATelemetryShadowAdapter(
                enabled=True, window_size=8, block_len=8, audit_len=4,
                normalization_mode=mode, norm_window=16, step_budget_ms=50.0,
            )
            a_scaled = NRATelemetryShadowAdapter(
                enabled=True, window_size=8, block_len=8, audit_len=4,
                normalization_mode=mode, norm_window=16, step_budget_ms=50.0,
            )
            r_base = [a_base.observe("lat", v) for v in base_wave]
            r_scaled = [a_scaled.observe("lat", v) for v in scaled_wave]

            # Original-unit reconstruction matches 1000x affine scaling cleanly
            last_b = r_base[-1]
            last_s = r_scaled[-1]
            self.assertTrue(last_s["ready"])
            self.assertAlmostEqual(last_s["prediction"], 500.0 + 1000.0 * last_b["prediction"], delta=1e-4)
            if last_b["raw_nra_prediction"] is not None and last_s["raw_nra_prediction"] is not None:
                self.assertAlmostEqual(
                    last_s["raw_nra_prediction"],
                    500.0 + 1000.0 * last_b["raw_nra_prediction"],
                    delta=1e-4,
                )

    def test_regime_tracking_and_bounded_normalizer_state(self) -> None:
        adapter = NRATelemetryShadowAdapter(
            enabled=True,
            window_size=8,
            block_len=8,
            audit_len=8,
            normalization_mode="zscore",
            norm_window=20,
            step_budget_ms=50.0,
        )
        # Feed 250 samples alternating two distinct stationary/oscillatory regimes
        for i in range(120):
            rec = adapter.observe("load", 10.0 + 0.2 * np.sin(0.5 * i))
        for i in range(130):
            rec = adapter.observe("load", 80.0 + 12.0 * np.sin(1.4 * i))

        self.assertIn("regime_id", rec)
        self.assertIn("regime_created", rec)
        self.assertIn("regime_changed", rec)
        self.assertLessEqual(len(adapter._streams["load"].normalizer._buffer), 20)
        status = adapter.get_status()
        self.assertEqual(status["normalization_mode"], "zscore")
        self.assertEqual(status["streams"]["load"]["norm_mode"], "zscore")
        self.assertGreaterEqual(status["streams"]["load"]["n_regimes"], 1)

    def test_norm_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            NRATelemetryShadowAdapter(enabled=True, normalization_mode="bogus_scaler")

        with patch.dict(os.environ, {"NRA_NORM_MODE": "robust"}, clear=False):
            self.assertEqual(get_nra_norm_mode(), "robust")
        with patch.dict(os.environ, {"NRA_NORM_MODE": "invalid_xyz"}, clear=False):
            self.assertEqual(get_nra_norm_mode(), "none")


if __name__ == "__main__":
    unittest.main()
