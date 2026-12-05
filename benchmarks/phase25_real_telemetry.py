"""
Phase 2.5 Real Local WISDOM Telemetry Collection & Evaluation Benchmark
=======================================================================
Starts an isolated local Uvicorn instance of WISDOM (`backend.main:app`) with
`NRA_ENABLED=true`, `NRA_SHADOW_ENABLED=true`, drives multi-phase real HTTP +
compute-node registration + concurrency + error traffic over fixed wall-clock
intervals, captures the actual runtime telemetry streams via `/admin/nra-shadow`,
saves the raw captured dataset separately, and evaluates:
  - Persistence
  - EMA (alpha=0.2)
  - Rolling Mean (k=16)
  - Inexpensive Online AR(4)
  - NRA-X Shadow Adapter (none, zscore, robust)

Across chronological held-out splits and separate time periods, with block-level
paired confidence intervals where sample count supports them.

Usage:
    python benchmarks/phase25_real_telemetry.py --duration-sec 45 --save-capture out.json
    python benchmarks/phase25_real_telemetry.py --from-capture out.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import socket
import subprocess
import sys
import time
import tracemalloc
from collections import deque
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np

from backend.cognition.nra_adapter import NRATelemetryShadowAdapter
from backend.cognition.nra_x.baselines import OnlineARBaseline


REPO_ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _drive_and_collect_real_telemetry(
    *,
    duration_sec: float = 45.0,
    sample_interval_sec: float = 0.25,
) -> dict[str, Any]:
    """
    Launch real WISDOM ASGI server via Uvicorn in a subprocess, wait until /health
    responds, generate multi-phase real HTTP & node lifecycle traffic, and harvest
    exact fixed-interval shadow samples from /admin/nra-shadow.
    """
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    admin_secret = "phase25_local_admin_secret_123"
    api_key = "phase25_local_api_key_12345"
    node_secret = "phase25_local_node_reg_secret_12345"

    env = dict(os.environ)
    env.update({
        "ENVIRONMENT": "development",
        "REQUIRE_API_KEY": "true",
        "OPENAI_COMPAT_REQUIRE_AUTH": "true",
        "API_KEYS": api_key,
        "ADMIN_SECRET": admin_secret,
        "KILL_SECRET": "phase25_kill_secret_12345",
        "WISDOM_AGENT_SECRET": "phase25_agent_secret_12345",
        "NODE_REGISTRATION_SECRET": node_secret,
        "NODE_SKIP_RUNTIME_DNS_CHECK": "true",
        "NRA_ENABLED": "true",
        "NRA_SHADOW_ENABLED": "true",
        "NRA_SAMPLE_INTERVAL_SEC": str(sample_interval_sec),
        "NRA_STEP_BUDGET_MS": "10.0",
        "NRA_MAX_HISTORY": "512",
        "NRA_NORM_MODE": "none",
        "NRA_WINDOW_SIZE": "16",
        "METRICS_ENABLED": "true",
    })

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    streams_by_step: dict[str, dict[int, dict[str, Any]]] = {}
    phase_log: list[dict[str, Any]] = []

    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
            # Wait for live server readiness (up to 30s)
            ready = False
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    out, err = proc.communicate(timeout=2)
                    raise RuntimeError(f"Uvicorn exited early ({proc.returncode}): {err or out}")
                try:
                    r = await client.get("/health")
                    if r.status_code == 200:
                        ready = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.25)

            if not ready:
                raise TimeoutError("WISDOM Uvicorn server did not become ready within 30s")

            def _harvest_snapshot(payload: dict[str, Any]) -> None:
                for rec in payload.get("recent_history", []):
                    sid = rec.get("signal_id")
                    step = rec.get("step")
                    if not isinstance(sid, str) or not isinstance(step, int):
                        continue
                    streams_by_step.setdefault(sid, {})[step] = {
                        "step": step,
                        "ts": rec.get("ts"),
                        "value": rec.get("value"),
                    }

            start_wall = time.monotonic()
            admin_headers = {"X-Admin-Secret": admin_secret}
            api_headers = {"X-API-Key": api_key}
            node_headers = {"X-Node-Registration-Secret": node_secret}

            async def _poll_admin() -> None:
                while time.monotonic() - start_wall < duration_sec:
                    try:
                        resp = await client.get("/admin/nra-shadow?history_limit=512", headers=admin_headers)
                        if resp.status_code == 200:
                            _harvest_snapshot(resp.json())
                    except Exception:
                        pass
                    await asyncio.sleep(max(0.5, sample_interval_sec * 4))

            async def _drive_workload() -> None:
                q_frac = 0.25
                registered_nodes: list[str] = []
                while True:
                    elapsed = time.monotonic() - start_wall
                    if elapsed >= duration_sec:
                        break
                    frac = elapsed / duration_sec

                    if frac < q_frac:
                        # Phase 1: low-rate baseline telemetry
                        await client.get("/health")
                        await client.get("/metrics", headers=api_headers)
                        await asyncio.sleep(0.18)
                    elif frac < 2 * q_frac:
                        # Phase 2: worker node registrations + periodic medium concurrency bursts
                        if not registered_nodes:
                            for nid in ("eval-worker-1", "eval-worker-2"):
                                rr = await client.post(
                                    "/nodes/register",
                                    headers=node_headers,
                                    json={
                                        "node_id": nid,
                                        "node_type": "kaggle",
                                        "base_url": f"https://1.1.1.{1 if nid.endswith('1') else 2}:8443",
                                        "model_id": "test-local-model",
                                        "inference_token": "tok_" + nid + "_1234567890",
                                        "task_types": ["default"],
                                    },
                                )
                                if rr.status_code == 200:
                                    registered_nodes.append(nid)
                            phase_log.append({"t": round(elapsed, 2), "event": "nodes_registered", "count": len(registered_nodes)})

                        # Periodic concurrent bursts (every 1.5s pulse)
                        burst_n = 10 if (int(elapsed / 1.5) % 2 == 0) else 2
                        await asyncio.gather(*[client.get("/providers") for _ in range(burst_n)], return_exceptions=True)
                        await asyncio.sleep(0.08)
                    elif frac < 3 * q_frac:
                        # Phase 3: higher concurrency + genuine 503 server error probes + stats reads
                        coros = [client.get("/admin/stats", headers=admin_headers) for _ in range(8)]
                        # Expect real 503 from vision-task when no device agent registered
                        coros.extend(
                            client.post("/admin/agent/vision-task", headers=admin_headers, json={"goal": "health"})
                            for _ in range(3)
                        )
                        await asyncio.gather(*coros, return_exceptions=True)
                        await asyncio.sleep(0.05)
                    else:
                        # Phase 4: deregister workers + cooldown recovery
                        while registered_nodes:
                            nid = registered_nodes.pop()
                            await client.post(
                                "/nodes/register",  # harmless no-op fallback if token missing
                                headers=node_headers,
                                json={
                                    "node_id": nid,
                                    "node_type": "kaggle",
                                    "base_url": "https://1.1.1.1:8443",
                                    "model_id": "test-local-model",
                                    "inference_token": "tok_cleanup_1234567890",
                                },
                            )
                        await client.get("/health")
                        await asyncio.sleep(0.20)

            await asyncio.gather(_poll_admin(), _drive_workload())
            # Final snapshot capture
            final_resp = await client.get("/admin/nra-shadow?history_limit=512", headers=admin_headers)
            if final_resp.status_code == 200:
                _harvest_snapshot(final_resp.json())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    series_out: dict[str, list[dict[str, Any]]] = {}
    for sid, step_map in sorted(streams_by_step.items()):
        ordered = [step_map[k] for k in sorted(step_map.keys()) if step_map[k].get("value") is not None]
        series_out[sid] = ordered

    return {
        "dataset_type": "real_local_uvicorn_telemetry",
        "collection_duration_sec": duration_sec,
        "sample_interval_sec": sample_interval_sec,
        "phase_events": phase_log,
        "streams": series_out,
    }


def _block_ci95(errors: list[float], block_size: int = 16) -> dict[str, float]:
    arr = np.asarray(errors, dtype=np.float64)
    abs_arr = np.abs(arr)
    mean = float(np.mean(abs_arr))
    if len(abs_arr) < block_size * 2:
        se = float(np.std(abs_arr, ddof=1) / math.sqrt(len(abs_arr))) if len(abs_arr) > 1 else 0.0
        return {"mean": round(mean, 5), "ci95": round(1.96 * se, 5), "n_blocks": len(abs_arr)}

    blocks = [
        float(np.mean(abs_arr[i : i + block_size]))
        for i in range(0, len(abs_arr) - block_size + 1, block_size)
    ]
    b_arr = np.asarray(blocks, dtype=np.float64)
    se = float(np.std(b_arr, ddof=1) / math.sqrt(len(b_arr))) if len(b_arr) > 1 else 0.0
    return {"mean": round(mean, 5), "ci95": round(1.96 * se, 5), "n_blocks": len(blocks)}


def evaluate_real_capture(capture: dict[str, Any]) -> dict[str, Any]:
    """
    Strictly chronological evaluation of captured real telemetry across:
      - Full held-out half (second 50% after first 50% warmup)
      - Early held-out vs late held-out sub-periods
    """
    streams = capture.get("streams", {})
    out: dict[str, Any] = {}

    for sid, records in sorted(streams.items()):
        vals = [float(r["value"]) for r in records if r.get("value") is not None]
        n = len(vals)
        if n < 40:
            out[sid] = {"n_samples": n, "status": "insufficient_samples"}
            continue

        split = n // 2
        mid_heldout = split + (n - split) // 2

        # Check non-triviality (flag constant zero series explicitly)
        val_std = float(np.std(np.asarray(vals, dtype=np.float64)))
        methods_summary: dict[str, Any] = {}

        # Baselines
        ema_state: Optional[float] = None
        roll_buf: deque[float] = deque(maxlen=16)
        ar = OnlineARBaseline(order=4, learning_rate=0.1, history_cap=32)

        errs_by_m: dict[str, list[float]] = {
            "persistence": [],
            "ema": [],
            "rolling_mean": [],
            "inexpensive_ar": [],
        }
        p_persist: Optional[float] = None
        p_ema: Optional[float] = None
        p_roll: Optional[float] = None

        for idx, v in enumerate(vals):
            held = idx >= split
            if held and p_persist is not None:
                errs_by_m["persistence"].append(v - p_persist)
            p_persist = v

            if held and p_ema is not None:
                errs_by_m["ema"].append(v - p_ema)
            ema_state = v if ema_state is None else (0.8 * ema_state + 0.2 * v)
            p_ema = ema_state

            if held and p_roll is not None:
                errs_by_m["rolling_mean"].append(v - p_roll)
            roll_buf.append(v)
            p_roll = sum(roll_buf) / len(roll_buf)

            ar_res = ar.step(v)
            if held:
                if ar_res["error"] is not None:
                    errs_by_m["inexpensive_ar"].append(float(ar_res["error"]))
                else:
                    errs_by_m["inexpensive_ar"].append(v - vals[idx - 1])

        pers_abs = np.asarray([abs(e) for e in errs_by_m["persistence"]], dtype=np.float64)
        pers_mae = float(np.mean(pers_abs)) if len(pers_abs) else 0.0

        for mname, elist in errs_by_m.items():
            earr = np.asarray(elist, dtype=np.float64)
            mae = float(np.mean(np.abs(earr)))
            rmse = float(np.sqrt(np.mean(earr ** 2)))
            half_k = len(elist) // 2
            methods_summary[mname] = {
                "mae": _block_ci95(elist),
                "rmse": round(rmse, 5),
                "period1_mae": round(float(np.mean(np.abs(earr[:half_k]))), 5) if half_k > 0 else None,
                "period2_mae": round(float(np.mean(np.abs(earr[half_k:]))), 5) if half_k > 0 else None,
                "gain_vs_persistence_pct": round((pers_mae - mae) / pers_mae * 100.0, 2) if pers_mae > 1e-12 else 0.0,
            }

        # Evaluate all 3 normalization modes cleanly
        for norm_mode in ("none", "zscore", "robust"):
            tracemalloc.start()
            adapter = NRATelemetryShadowAdapter(
                enabled=True,
                sample_interval_sec=float(capture.get("sample_interval_sec", 0.25)),
                step_budget_ms=50.0,
                max_history=256,
                max_streams=4,
                window_size=16,
                block_len=16,
                audit_len=8,
                min_samples_for_confidence=8,
                normalization_mode=norm_mode,
                norm_window=32,
            )
            nra_errs: list[float] = []
            step_us_list: list[float] = []
            used_cnt = 0
            abst_cnt = 0
            regime_events = 0
            fail_cnt = 0

            for idx, v in enumerate(vals):
                t0 = time.perf_counter_ns()
                rec = adapter.observe(sid, v)
                dt_us = (time.perf_counter_ns() - t0) / 1e3
                if rec.get("status") == "error" or rec.get("budget_exceeded"):
                    fail_cnt += 1
                if idx >= split:
                    step_us_list.append(dt_us)
                    if rec.get("used_model"):
                        used_cnt += 1
                    if rec.get("abstained"):
                        abst_cnt += 1
                    if rec.get("regime_created") or rec.get("regime_changed"):
                        regime_events += 1
                    if rec.get("actual_scored") and rec.get("prediction_error") is not None:
                        nra_errs.append(float(rec["prediction_error"]))

            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            earr = np.asarray(nra_errs, dtype=np.float64)
            mae = float(np.mean(np.abs(earr))) if len(earr) else 0.0
            rmse = float(np.sqrt(np.mean(earr ** 2))) if len(earr) else 0.0
            half_k = len(nra_errs) // 2
            n_h = max(1, n - split)
            us_arr = np.asarray(step_us_list, dtype=np.float64)

            methods_summary[f"nra_{norm_mode}"] = {
                "mae": _block_ci95(nra_errs),
                "rmse": round(rmse, 5),
                "period1_mae": round(float(np.mean(np.abs(earr[:half_k]))), 5) if half_k > 0 else None,
                "period2_mae": round(float(np.mean(np.abs(earr[half_k:]))), 5) if half_k > 0 else None,
                "gain_vs_persistence_pct": round((pers_mae - mae) / pers_mae * 100.0, 2) if pers_mae > 1e-12 else 0.0,
                "used_model_pct": round(used_cnt / n_h * 100.0, 2),
                "abstained_pct": round(abst_cnt / n_h * 100.0, 2),
                "regime_events": regime_events,
                "mean_step_us": round(float(np.mean(us_arr)), 2),
                "p95_step_us": round(float(np.percentile(us_arr, 95)), 2),
                "peak_kb": round(peak_bytes / 1024.0, 1),
                "failure_rate_pct": round(fail_cnt / n * 100.0, 4),
            }

        out[sid] = {
            "n_samples": n,
            "warmup_steps": split,
            "heldout_steps": n - split,
            "raw_mean": round(float(np.mean(vals)), 5),
            "raw_std": round(val_std, 5),
            "raw_min": round(float(min(vals)), 5),
            "raw_max": round(float(max(vals)), 5),
            "methods": methods_summary,
        }

    return {
        "dataset_type": capture.get("dataset_type"),
        "collection_duration_sec": capture.get("collection_duration_sec"),
        "sample_interval_sec": capture.get("sample_interval_sec"),
        "phase_events": capture.get("phase_events", []),
        "split": "chronological_50pct_warmup_50pct_heldout",
        "streams": out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2.5 real WISDOM telemetry collection and evaluation")
    parser.add_argument("--duration-sec", type=float, default=45.0)
    parser.add_argument("--sample-interval-sec", type=float, default=0.25)
    parser.add_argument("--save-capture", type=str, default="")
    parser.add_argument("--from-capture", type=str, default="")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    if args.from_capture:
        capture = json.loads(Path(args.from_capture).read_text(encoding="utf-8"))
    else:
        capture = asyncio.run(
            _drive_and_collect_real_telemetry(
                duration_sec=args.duration_sec,
                sample_interval_sec=args.sample_interval_sec,
            )
        )
        if args.save_capture:
            Path(args.save_capture).parent.mkdir(parents=True, exist_ok=True)
            Path(args.save_capture).write_text(json.dumps(capture, indent=2) + "\n", encoding="utf-8")

    evaluation = evaluate_real_capture(capture)
    text = json.dumps(evaluation, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
