"""
Reproducible Chronological Held-Out Benchmark: WISDOM Operational Telemetry
=========================================================================
Compares three predictors side by side on fixed-interval numerical telemetry
streams with strict causal 1-step-ahead ordering and chronological warmup ->
held-out evaluation split (no random shuffling, no fabricated history):

  1. Persistence baseline:      x_hat_{t+1} = x_t
  2. WISDOM EMA heuristic:      causal exponential moving average (alpha = 0.1)
  3. NRA-X shadow adapter:      NRATelemetryShadowAdapter (AdaptivePredictor +
                                ResonanceEncoder + WorldModel + ConfidenceEstimator)

Also includes a real ASGI HTTP middleware trace (via FastAPI TestClient and
monitoring.logger.MetricsStore) replaying deterministic multi-regime traffic.

Usage:
    python benchmarks/nra_telemetry_benchmark.py --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import time
import tracemalloc
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.cognition.nra_adapter import NRATelemetryShadowAdapter
from monitoring.logger import MetricsStore


@dataclass(frozen=True)
class TraceSpec:
    name: str
    values: list[float]
    transition_indices: list[int]


def _generate_telemetry_traces(seed: int, n_steps: int = 1600) -> list[TraceSpec]:
    """
    Generate deterministic multi-regime operational telemetry streams matching
    realistic serving regimes: baseline quiet -> periodic burst wave -> degraded
    plateau -> recovery oscillation.
    """
    rng = np.random.default_rng(seed)
    quarter = n_steps // 4
    transitions = [quarter, 2 * quarter, 3 * quarter]

    # 1) HTTP mean latency (ms)
    lat = np.empty(n_steps, dtype=np.float64)
    for t in range(n_steps):
        if t < quarter:
            lat[t] = 18.0 + 1.5 * math.sin(2 * math.pi * t / 8.0) + rng.normal(0.0, 1.2)
        elif t < 2 * quarter:
            lat[t] = 75.0 + 28.0 * math.sin(2 * math.pi * t / 12.0) + rng.normal(0.0, 3.0)
        elif t < 3 * quarter:
            lat[t] = 220.0 + 10.0 * math.cos(2 * math.pi * t / 6.0) + rng.normal(0.0, 5.0)
        else:
            lat[t] = 22.0 + 4.0 * math.sin(2 * math.pi * t / 10.0) + rng.normal(0.0, 1.5)
    lat = np.clip(lat, 1.0, None)

    # 2) HTTP server error rate [0, 1]
    err = np.empty(n_steps, dtype=np.float64)
    for t in range(n_steps):
        if t < quarter:
            err[t] = 0.002 + abs(rng.normal(0.0, 0.001))
        elif t < 2 * quarter:
            err[t] = 0.015 + 0.01 * max(0.0, math.sin(2 * math.pi * t / 16.0)) + rng.normal(0.0, 0.003)
        elif t < 3 * quarter:
            err[t] = 0.090 + 0.025 * math.sin(2 * math.pi * t / 8.0) + rng.normal(0.0, 0.006)
        else:
            err[t] = 0.004 + rng.normal(0.0, 0.0015)
    err = np.clip(err, 0.0, 1.0)

    # 3) In-flight concurrent request depth
    queue = np.empty(n_steps, dtype=np.float64)
    for t in range(n_steps):
        if t < quarter:
            queue[t] = 2.0 + 1.0 * math.sin(2 * math.pi * t / 8.0) + rng.normal(0.0, 0.35)
        elif t < 2 * quarter:
            queue[t] = 10.0 + 5.0 * math.sin(2 * math.pi * t / 10.0) + rng.normal(0.0, 0.8)
        elif t < 3 * quarter:
            queue[t] = 18.0 + 2.0 * math.sin(2 * math.pi * t / 6.0) + rng.normal(0.0, 1.0)
        else:
            queue[t] = 3.0 + 1.0 * math.sin(2 * math.pi * t / 8.0) + rng.normal(0.0, 0.4)
    queue = np.clip(queue, 0.0, None)

    # 4) Throughput req/sec with periodic batch cron wave
    rps = np.empty(n_steps, dtype=np.float64)
    for t in range(n_steps):
        base = 12.0 if (t < quarter or t >= 3 * quarter) else (35.0 if t < 2 * quarter else 24.0)
        periodic = 8.0 * math.sin(2 * math.pi * t / 14.0) + 4.0 * math.cos(2 * math.pi * t / 7.0)
        rps[t] = max(0.0, base + periodic + rng.normal(0.0, 1.2))

    # 5) Real FastAPI TestClient middleware trace (200 deterministic intervals)
    asgi_store = MetricsStore()
    app = FastAPI()

    @app.middleware("http")
    async def _mw(request, call_next):
        start_ns = time.perf_counter_ns()
        code = 500
        asgi_store.mark_http_start()
        try:
            resp = await call_next(request)
            code = resp.status_code
            return resp
        finally:
            lat_ms = (time.perf_counter_ns() - start_ns) / 1e6
            asgi_store.mark_http_end(lat_ms, code)

    @app.get("/probe")
    async def _probe(delay_ms: float = 0.0):
        # Simulate non-blocking deterministic work metric scale without sleeping excessively
        return {"ok": True, "delay_ms": delay_ms}

    asgi_vals: list[float] = []
    client = TestClient(app)
    for idx in range(200):
        n_calls = 1 if idx < 50 else (4 if idx < 100 else (2 if idx < 150 else 1))
        for _ in range(n_calls):
            client.get("/probe")
        snap = asgi_store.snapshot_interval(reset=True)
        asgi_vals.append(float(snap["http_mean_latency_ms"]))

    return [
        TraceSpec("http_mean_latency_ms", lat.tolist(), transitions),
        TraceSpec("http_error_rate", err.tolist(), transitions),
        TraceSpec("in_flight_requests", queue.tolist(), transitions),
        TraceSpec("http_requests_per_sec", rps.tolist(), transitions),
        TraceSpec("asgi_live_mean_latency_ms", asgi_vals, [50, 100, 150]),
    ]


def _mae_rmse(errors: list[float]) -> tuple[Optional[float], Optional[float]]:
    if not errors:
        return None, None
    arr = np.asarray(errors, dtype=np.float64)
    return float(np.mean(np.abs(arr))), float(np.sqrt(np.mean(arr ** 2)))


def benchmark_trace(trace: TraceSpec, *, ema_alpha: float = 0.1, window_size: int = 16) -> dict[str, Any]:
    values = trace.values
    n = len(values)
    split = n // 2  # Strictly chronological warmup [0..split-1] -> held-out [split..n-1]
    transition_window = 20

    transition_steps: set[int] = set()
    for tr in trace.transition_indices:
        if tr >= split:
            for offset in range(transition_window):
                if tr + offset < n:
                    transition_steps.add(tr + offset)

    # Track peak memory + latency exclusively for NRA-X shadow adapter
    tracemalloc.start()
    adapter = NRATelemetryShadowAdapter(
        enabled=True,
        sample_interval_sec=1.0,
        step_budget_ms=50.0,
        max_history=min(256, n),
        max_streams=4,
        window_size=window_size,
        block_len=16,
        audit_len=8,
        min_samples_for_confidence=8,
    )

    ema_state: float | None = None
    pending_ema: float | None = None
    pending_persist: float | None = None

    err_persist_all: list[float] = []
    err_ema_all: list[float] = []
    err_nra_all: list[float] = []

    err_persist_trans: list[float] = []
    err_ema_trans: list[float] = []
    err_nra_trans: list[float] = []

    heldout_step_us: list[float] = []
    ran_count = 0
    used_count = 0
    active_mode_count = 0
    abstain_count = 0
    failure_count = 0
    heldout_scored_pairs: list[tuple[float, float]] = []  # (confidence, abs_err)
    heldout_abstain_errs: list[float] = []
    heldout_nonabstain_errs: list[float] = []

    prev_conf = 0.0
    prev_abstained = True

    for t, val in enumerate(values):
        t0 = time.perf_counter_ns()
        res = adapter.observe(trace.name, val)
        step_us = (time.perf_counter_ns() - t0) / 1e3

        if res.get("status") == "error" or res.get("budget_exceeded"):
            failure_count += 1

        # Held-out chronological evaluation strictly on t >= split
        if t >= split:
            heldout_step_us.append(step_us)
            if res.get("ready"):
                if res.get("ran_model"):
                    ran_count += 1
                if res.get("used_model"):
                    used_count += 1
                if res.get("mode") == "ACTIVE":
                    active_mode_count += 1
                if res.get("abstained"):
                    abstain_count += 1

            if res.get("actual_scored") and res.get("prediction_error") is not None and pending_ema is not None and pending_persist is not None:
                nra_err = float(res["prediction_error"])
                pers_err = abs(val - pending_persist)
                ema_err = abs(val - pending_ema)

                err_nra_all.append(nra_err)
                err_persist_all.append(pers_err)
                err_ema_all.append(ema_err)

                if t in transition_steps:
                    err_nra_trans.append(nra_err)
                    err_persist_trans.append(pers_err)
                    err_ema_trans.append(ema_err)

                heldout_scored_pairs.append((prev_conf, nra_err))
                if prev_abstained:
                    heldout_abstain_errs.append(nra_err)
                else:
                    heldout_nonabstain_errs.append(nra_err)

        # Update causal EMA & persistence baselines AFTER scoring t
        if ema_state is None:
            ema_state = val
        else:
            ema_state = (1.0 - ema_alpha) * ema_state + ema_alpha * val
        pending_ema = ema_state
        pending_persist = val
        prev_conf = float(res.get("confidence", 0.0))
        prev_abstained = bool(res.get("abstained", True))

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    nra_mae, nra_rmse = _mae_rmse(err_nra_all)
    pers_mae, pers_rmse = _mae_rmse(err_persist_all)
    ema_mae, ema_rmse = _mae_rmse(err_ema_all)

    nra_t_mae, _ = _mae_rmse(err_nra_trans)
    pers_t_mae, _ = _mae_rmse(err_persist_trans)
    ema_t_mae, _ = _mae_rmse(err_ema_trans)

    # Confidence calibration: correlation between predicted confidence and error + high/low split
    conf_err_corr = None
    if len(heldout_scored_pairs) >= 5:
        cs = np.asarray([p[0] for p in heldout_scored_pairs], dtype=np.float64)
        es = np.asarray([p[1] for p in heldout_scored_pairs], dtype=np.float64)
        if np.std(cs) > 1e-12 and np.std(es) > 1e-12:
            conf_err_corr = round(float(np.corrcoef(cs, es)[0, 1]), 4)

    n_heldout = max(1, n - split)
    us_arr = np.asarray(heldout_step_us, dtype=np.float64) if heldout_step_us else np.asarray([0.0])

    return {
        "signal_id": trace.name,
        "total_steps": n,
        "warmup_steps": split,
        "heldout_steps": n - split,
        "scored_heldout_steps": len(err_nra_all),
        "persistence": {
            "mae": round(pers_mae, 5) if pers_mae is not None else None,
            "rmse": round(pers_rmse, 5) if pers_rmse is not None else None,
            "transition_mae": round(pers_t_mae, 5) if pers_t_mae is not None else None,
        },
        "wisdom_ema": {
            "mae": round(ema_mae, 5) if ema_mae is not None else None,
            "rmse": round(ema_rmse, 5) if ema_rmse is not None else None,
            "transition_mae": round(ema_t_mae, 5) if ema_t_mae is not None else None,
        },
        "nra_shadow": {
            "mae": round(nra_mae, 5) if nra_mae is not None else None,
            "rmse": round(nra_rmse, 5) if nra_rmse is not None else None,
            "transition_mae": round(nra_t_mae, 5) if nra_t_mae is not None else None,
            "mae_gain_vs_persistence_pct": (
                round((pers_mae - nra_mae) / pers_mae * 100.0, 2)
                if (pers_mae and nra_mae is not None)
                else None
            ),
            "mae_gain_vs_ema_pct": (
                round((ema_mae - nra_mae) / ema_mae * 100.0, 2)
                if (ema_mae and nra_mae is not None)
                else None
            ),
            "ran_model_pct": round(ran_count / n_heldout * 100.0, 2),
            "used_model_pct": round(used_count / n_heldout * 100.0, 2),
            "active_mode_pct": round(active_mode_count / n_heldout * 100.0, 2),
            "abstained_pct": round(abstain_count / n_heldout * 100.0, 2),
            "abstained_mae": round(float(np.mean(heldout_abstain_errs)), 5) if heldout_abstain_errs else None,
            "non_abstained_mae": round(float(np.mean(heldout_nonabstain_errs)), 5) if heldout_nonabstain_errs else None,
            "conf_error_pearson_r": conf_err_corr,
            "mean_step_us": round(float(np.mean(us_arr)), 2),
            "p95_step_us": round(float(np.percentile(us_arr, 95)), 2),
            "failure_rate_pct": round(failure_count / n * 100.0, 4),
            "peak_tracemalloc_kb": round(peak_mem_bytes / 1024.0, 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chronological held-out WISDOM telemetry benchmark")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    traces = _generate_telemetry_traces(seed=args.seed, n_steps=args.steps)
    results = [benchmark_trace(tr) for tr in traces]

    payload = {
        "seed": args.seed,
        "steps_per_synthetic_trace": args.steps,
        "split_protocol": "chronological_50pct_warmup_50pct_heldout",
        "results": results,
    }
    text = json.dumps(payload, indent=2)
    print(text)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
