"""
Phase 2.5 Synthetic Calibration & Regime-Detection Study
========================================================
Reproducible multi-seed chronological study comparing:
  - Normalization modes: none vs causal zscore vs causal robust (median/MAD)
  - Baselines: Persistence, EMA(alpha=0.2), RollingMean(16), OnlineAR(order=4)
  - Controlled scenarios: stationary, gradual_drift, sudden_spikes,
    step_changes, periodic, noisy_stationary, missing_observations

Strict controls:
  - Identical raw sequences and chronological 50% warmup -> 50% held-out splits.
  - Zero future leakage; exact missing-observation skips passed to adapter.
  - Separate from any real-telemetry evaluation.

Usage:
    python benchmarks/phase25_synthetic_study.py --seeds 11 22 33 44 55
"""

from __future__ import annotations

import argparse
import json
import math
import time
import tracemalloc
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from backend.cognition.nra_adapter import NRATelemetryShadowAdapter
from backend.cognition.nra_x.baselines import OnlineARBaseline


@dataclass(frozen=True)
class ScenarioTrace:
    name: str
    values: list[Optional[float]]  # None represents a genuinely missing telemetry interval
    ground_truth_steps: list[int]  # Ground-truth sustained step transition indices (valid-index space)
    spike_indices: list[int]       # Ground-truth transient spike indices (valid-index space)


def _generate_scenarios(seed: int, n_steps: int = 1000) -> list[ScenarioTrace]:
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=np.float64)

    # 1. Stationary (moderate noise)
    stationary = (50.0 + rng.normal(0.0, 1.5, n_steps)).tolist()

    # 2. Gradual drift (linear trend + small jitter)
    gradual_drift = (20.0 + 0.12 * t + rng.normal(0.0, 1.5, n_steps)).tolist()

    # 3. Sudden transient spikes on stationary plateau
    spikes_arr = 40.0 + rng.normal(0.0, 1.2, n_steps)
    spike_locs = [220, 420, 620, 820]
    for idx in spike_locs:
        spikes_arr[idx] += 300.0
    sudden_spikes = spikes_arr.tolist()

    # 4. Sustained step changes (quarter blocks; held-out transitions at 600 & 800)
    step_locs = [250, 600, 800]
    step_arr = np.empty(n_steps, dtype=np.float64)
    for i in range(n_steps):
        if i < 250:
            step_arr[i] = 25.0 + rng.normal(0.0, 1.8)
        elif i < 600:
            step_arr[i] = 160.0 + rng.normal(0.0, 2.5)
        elif i < 800:
            step_arr[i] = 45.0 + rng.normal(0.0, 1.8)
        else:
            step_arr[i] = 210.0 + rng.normal(0.0, 3.0)
    step_changes = step_arr.tolist()

    # 5. Periodic multi-harmonic serving load wave
    periodic = (
        60.0
        + 25.0 * np.sin(2.0 * math.pi * t / 12.0)
        + 10.0 * np.cos(2.0 * math.pi * t / 6.0)
        + rng.normal(0.0, 1.5, n_steps)
    ).tolist()

    # 6. Noisy stationary
    noisy_stationary = (50.0 + rng.normal(0.0, 12.0, n_steps)).tolist()

    # 7. Periodic + step wave with ~10% missing observations (None) injected deterministically
    base_miss = (
        40.0
        + np.where(t >= n_steps // 2, 35.0, 0.0)
        + 15.0 * np.sin(2.0 * math.pi * t / 10.0)
        + rng.normal(0.0, 1.5, n_steps)
    )
    miss_mask = rng.random(n_steps) < 0.10
    miss_mask[:25] = False  # ensure clean initial stream start
    missing_vals: list[Optional[float]] = [
        None if miss_mask[i] else float(base_miss[i]) for i in range(n_steps)
    ]

    return [
        ScenarioTrace("stationary", stationary, [], []),
        ScenarioTrace("gradual_drift", gradual_drift, [], []),
        ScenarioTrace("sudden_spikes", sudden_spikes, [], spike_locs),
        ScenarioTrace("step_changes", step_arr.tolist(), step_locs, []),
        ScenarioTrace("periodic", periodic, [], []),
        ScenarioTrace("noisy_stationary", noisy_stationary, [], []),
        ScenarioTrace("missing_observations", missing_vals, [], []),
    ]


def _evaluate_baselines_single(
    raw_sequence: list[Optional[float]],
    heldout_valid_start: int,
    *,
    ema_alpha: float = 0.2,
    rolling_k: int = 16,
) -> dict[str, dict[str, Any]]:
    """
    Evaluate simple causal baselines on the EXACT valid observation stream seen
    when skipping missing (None) entries identically to NRATelemetryShadowAdapter.
    """
    valid_vals = [v for v in raw_sequence if v is not None]
    errs: dict[str, list[float]] = {
        "persistence": [],
        "ema": [],
        "rolling_mean": [],
        "inexpensive_ar": [],
    }
    us_lists: dict[str, list[float]] = {k: [] for k in errs}

    ema_state: Optional[float] = None
    roll_buf: deque[float] = deque(maxlen=rolling_k)
    ar_model = OnlineARBaseline(order=4, learning_rate=0.1, history_cap=32)

    pending_persist: Optional[float] = None
    pending_ema: Optional[float] = None
    pending_roll: Optional[float] = None
    pending_ar: Optional[float] = None

    for idx, val in enumerate(valid_vals):
        is_heldout = idx >= heldout_valid_start

        # Persistence
        t0 = time.perf_counter_ns()
        if pending_persist is not None and is_heldout:
            errs["persistence"].append(val - pending_persist)
        pending_persist = val
        if is_heldout:
            us_lists["persistence"].append((time.perf_counter_ns() - t0) / 1e3)

        # EMA
        t0 = time.perf_counter_ns()
        if pending_ema is not None and is_heldout:
            errs["ema"].append(val - pending_ema)
        ema_state = val if ema_state is None else ((1.0 - ema_alpha) * ema_state + ema_alpha * val)
        pending_ema = ema_state
        if is_heldout:
            us_lists["ema"].append((time.perf_counter_ns() - t0) / 1e3)

        # Rolling Mean
        t0 = time.perf_counter_ns()
        if pending_roll is not None and is_heldout:
            errs["rolling_mean"].append(val - pending_roll)
        roll_buf.append(val)
        pending_roll = sum(roll_buf) / len(roll_buf)
        if is_heldout:
            us_lists["rolling_mean"].append((time.perf_counter_ns() - t0) / 1e3)

        # Inexpensive Online AR(4)
        t0 = time.perf_counter_ns()
        ar_res = ar_model.step(val)
        if is_heldout and ar_res["error"] is not None:
            errs["inexpensive_ar"].append(float(ar_res["error"]))
        elif is_heldout and pending_ar is None:
            errs["inexpensive_ar"].append(val - pending_persist)
        pending_ar = ar_res["prediction"]
        if is_heldout:
            us_lists["inexpensive_ar"].append((time.perf_counter_ns() - t0) / 1e3)

    summary: dict[str, dict[str, Any]] = {}
    for name, e_list in errs.items():
        arr = np.asarray(e_list, dtype=np.float64)
        u_arr = np.asarray(us_lists[name], dtype=np.float64)
        summary[name] = {
            "mae": float(np.mean(np.abs(arr))),
            "rmse": float(np.sqrt(np.mean(arr ** 2))),
            "mean_step_us": float(np.mean(u_arr)),
            "p95_step_us": float(np.percentile(u_arr, 95)),
        }
    return summary


def _evaluate_nra_single(
    trace: ScenarioTrace,
    norm_mode: str,
    heldout_valid_start: int,
    *,
    window_size: int = 16,
    norm_window: int = 32,
) -> dict[str, Any]:
    tracemalloc.start()
    adapter = NRATelemetryShadowAdapter(
        enabled=True,
        sample_interval_sec=1.0,
        step_budget_ms=50.0,
        max_history=256,
        max_streams=4,
        window_size=window_size,
        block_len=16,
        audit_len=8,
        min_samples_for_confidence=8,
        normalization_mode=norm_mode,
        norm_window=norm_window,
    )

    valid_idx = -1
    heldout_errs: list[float] = []
    heldout_step_us: list[float] = []
    ran_cnt = 0
    used_cnt = 0
    abstain_cnt = 0
    heldout_valid_cnt = 0
    false_regime_events = 0
    failure_cnt = 0

    # Per valid index event trace for regime detection delay analysis
    events_by_valid_idx: dict[int, dict[str, Any]] = {}

    for raw_val in trace.values:
        t0 = time.perf_counter_ns()
        res = adapter.observe(trace.name, raw_val)
        step_us = (time.perf_counter_ns() - t0) / 1e3

        if raw_val is None:
            continue

        valid_idx += 1
        if res.get("status") == "error" or res.get("budget_exceeded"):
            failure_cnt += 1

        events_by_valid_idx[valid_idx] = {
            "regime_changed": bool(res.get("regime_changed", False)),
            "regime_created": bool(res.get("regime_created", False)),
            "abstained": bool(res.get("abstained", True)),
            "should_update": bool(res.get("should_update", True)),
            "ran_model": bool(res.get("ran_model", False)),
            "err": res.get("prediction_error"),
        }

        if valid_idx >= heldout_valid_start:
            heldout_valid_cnt += 1
            heldout_step_us.append(step_us)
            if res.get("ready"):
                if res.get("ran_model"):
                    ran_cnt += 1
                if res.get("used_model"):
                    used_cnt += 1
                if res.get("abstained"):
                    abstain_cnt += 1
                if res.get("regime_created") or res.get("regime_changed"):
                    if not trace.ground_truth_steps:
                        false_regime_events += 1
            if res.get("actual_scored") and res.get("prediction_error") is not None:
                heldout_errs.append(float(res["prediction_error"]))

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Detection delay on true held-out step transitions (valid index space)
    wm_delays: list[int] = []
    abst_or_novel_delays: list[int] = []
    for gt_step in trace.ground_truth_steps:
        if gt_step < heldout_valid_start:
            continue
        wm_d: Optional[int] = None
        an_d: Optional[int] = None
        for offset in range(60):
            ev = events_by_valid_idx.get(gt_step + offset)
            if not ev:
                continue
            if wm_d is None and (ev["regime_changed"] or ev["regime_created"]):
                wm_d = offset
            if an_d is None and ev["ran_model"] and (not ev["should_update"] or ev["abstained"] or ev["regime_changed"] or ev["regime_created"]):
                an_d = offset
        if wm_d is not None:
            wm_delays.append(wm_d)
        if an_d is not None:
            abst_or_novel_delays.append(an_d)

    # Post-spike recovery error (steps +1 .. +10 after held-out transient spikes)
    post_spike_errs: list[float] = []
    spike_false_regimes = 0
    for sp in trace.spike_indices:
        if sp < heldout_valid_start:
            continue
        for offset in range(1, 11):
            ev = events_by_valid_idx.get(sp + offset)
            if ev and ev["err"] is not None:
                post_spike_errs.append(float(ev["err"]))
            if ev and (ev["regime_created"] or ev["regime_changed"]):
                spike_false_regimes += 1

    arr = np.asarray(heldout_errs, dtype=np.float64)
    us_arr = np.asarray(heldout_step_us, dtype=np.float64)
    n_h = max(1, heldout_valid_cnt)
    n_gt_heldout = sum(1 for g in trace.ground_truth_steps if g >= heldout_valid_start)

    return {
        "mae": float(np.mean(np.abs(arr))),
        "rmse": float(np.sqrt(np.mean(arr ** 2))),
        "ran_model_pct": ran_cnt / n_h * 100.0,
        "used_model_pct": used_cnt / n_h * 100.0,
        "abstained_pct": abstain_cnt / n_h * 100.0,
        "false_regime_events": false_regime_events,
        "step_detection_hits": len(wm_delays),
        "step_detection_total": n_gt_heldout,
        "step_detection_mean_delay": float(np.mean(wm_delays)) if wm_delays else None,
        "novelty_or_abstain_hits": len(abst_or_novel_delays),
        "novelty_or_abstain_mean_delay": float(np.mean(abst_or_novel_delays)) if abst_or_novel_delays else None,
        "post_spike_mae": float(np.mean(post_spike_errs)) if post_spike_errs else None,
        "spike_false_regimes": spike_false_regimes,
        "mean_step_us": float(np.mean(us_arr)),
        "p95_step_us": float(np.percentile(us_arr, 95)),
        "peak_kb": peak_bytes / 1024.0,
        "failure_rate_pct": failure_cnt / max(1, valid_idx + 1) * 100.0,
    }


def _mean_ci95(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) <= 1:
        return {"mean": round(mean, 5), "ci95": 0.0}
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
    return {"mean": round(mean, 5), "ci95": round(1.96 * se, 5)}


def run_study(seeds: list[int], n_steps: int) -> dict[str, Any]:
    scenario_names = [
        "stationary",
        "gradual_drift",
        "sudden_spikes",
        "step_changes",
        "periodic",
        "noisy_stationary",
        "missing_observations",
    ]
    per_scenario: dict[str, dict[str, list[dict[str, Any]]]] = {
        sc: {
            "persistence": [],
            "ema": [],
            "rolling_mean": [],
            "inexpensive_ar": [],
            "nra_none": [],
            "nra_zscore": [],
            "nra_robust": [],
        }
        for sc in scenario_names
    }

    for seed in seeds:
        traces = _generate_scenarios(seed=seed, n_steps=n_steps)
        for tr in traces:
            n_valid = sum(1 for v in tr.values if v is not None)
            heldout_valid_start = n_valid // 2

            base = _evaluate_baselines_single(tr.values, heldout_valid_start)
            for bname, bmetrics in base.items():
                per_scenario[tr.name][bname].append(bmetrics)

            for norm_mode in ("none", "zscore", "robust"):
                nra_m = _evaluate_nra_single(tr, norm_mode, heldout_valid_start)
                per_scenario[tr.name][f"nra_{norm_mode}"].append(nra_m)

    summary: dict[str, Any] = {}
    for sc in scenario_names:
        sc_out: dict[str, Any] = {}
        pers_maes = [r["mae"] for r in per_scenario[sc]["persistence"]]
        ema_maes = [r["mae"] for r in per_scenario[sc]["ema"]]
        roll_maes = [r["mae"] for r in per_scenario[sc]["rolling_mean"]]
        ar_maes = [r["mae"] for r in per_scenario[sc]["inexpensive_ar"]]

        for method, runs in per_scenario[sc].items():
            maes = [r["mae"] for r in runs]
            rmses = [r["rmse"] for r in runs]
            entry: dict[str, Any] = {
                "mae": _mean_ci95(maes),
                "rmse": _mean_ci95(rmses),
                "mean_step_us": round(float(np.mean([r["mean_step_us"] for r in runs])), 2),
                "p95_step_us": round(float(np.mean([r["p95_step_us"] for r in runs])), 2),
                "gain_vs_persistence_pct": round(float(np.mean([(p - m) / p * 100.0 for p, m in zip(pers_maes, maes)])), 2),
                "gain_vs_ema_pct": round(float(np.mean([(e - m) / e * 100.0 for e, m in zip(ema_maes, maes)])), 2),
                "gain_vs_rolling_mean_pct": round(float(np.mean([(rm - m) / rm * 100.0 for rm, m in zip(roll_maes, maes)])), 2),
                "gain_vs_inexpensive_ar_pct": round(float(np.mean([(a - m) / a * 100.0 for a, m in zip(ar_maes, maes)])), 2),
            }
            if method.startswith("nra_"):
                entry.update({
                    "used_model_pct": round(float(np.mean([r["used_model_pct"] for r in runs])), 2),
                    "abstained_pct": round(float(np.mean([r["abstained_pct"] for r in runs])), 2),
                    "false_regime_events_mean": round(float(np.mean([r["false_regime_events"] for r in runs])), 2),
                    "failure_rate_pct": round(float(np.mean([r["failure_rate_pct"] for r in runs])), 4),
                    "peak_kb_mean": round(float(np.mean([r["peak_kb"] for r in runs])), 1),
                })
                if sc == "step_changes":
                    delays = [r["step_detection_mean_delay"] for r in runs if r["step_detection_mean_delay"] is not None]
                    novel_delays = [r["novelty_or_abstain_mean_delay"] for r in runs if r["novelty_or_abstain_mean_delay"] is not None]
                    entry["step_detect_rate"] = round(sum(r["step_detection_hits"] for r in runs) / max(1, sum(r["step_detection_total"] for r in runs)), 3)
                    entry["step_detect_delay_mean"] = round(float(np.mean(delays)), 2) if delays else None
                    entry["novelty_detect_rate"] = round(sum(r["novelty_or_abstain_hits"] for r in runs) / max(1, sum(r["step_detection_total"] for r in runs)), 3)
                    entry["novelty_detect_delay_mean"] = round(float(np.mean(novel_delays)), 2) if novel_delays else None
                if sc == "sudden_spikes":
                    sp_errs = [r["post_spike_mae"] for r in runs if r["post_spike_mae"] is not None]
                    entry["post_spike_mae"] = round(float(np.mean(sp_errs)), 4) if sp_errs else None
                    entry["spike_false_regimes_mean"] = round(float(np.mean([r["spike_false_regimes"] for r in runs])), 2)
            sc_out[method] = entry
        summary[sc] = sc_out

    return {
        "dataset_type": "synthetic_controlled_regimes",
        "seeds": seeds,
        "steps_per_seed": n_steps,
        "split": "chronological_50pct_warmup_50pct_heldout",
        "scenarios": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2.5 synthetic regime and normalization comparison")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    result = run_study(seeds=args.seeds, n_steps=args.steps)
    text = json.dumps(result, indent=2)
    print(text)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
