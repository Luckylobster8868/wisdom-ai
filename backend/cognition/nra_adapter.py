"""
WISDOM × NRA — Isolated Adaptive Telemetry Intelligence (Phase 2 Shadow Adapter)
=================================================================================
Strictly opt-in, isolated, read-only shadow engine observing WISDOM's periodic
operational telemetry signals (queue depth, HTTP latency, error rates, compute
nodes, process memory).

Invariants:
  - Default disabled via NRA_ENABLED=false and NRA_SHADOW_ENABLED=false.
  - Lazy initialization: backend.cognition.nra_x is never imported until enabled
    and observing valid numerical data.
  - Shadow-only: never modifies WISDOM responses, AIRouter, HippoRAG,
    SentientPipelineV2, planners, or tools.
  - Strictly validates inputs (rejects booleans, strings, None, NaN, ±inf, and
    oversized/malformed signal IDs) without poisoning stream state.
  - Bounded memory per stream and bounded global diagnostic history.
  - Clean cold start on process restart (zero fabricated historical observations).
"""

from __future__ import annotations

import math
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Optional, Sequence

from backend.config import cfg, get_nra_norm_mode, is_nra_enabled, is_nra_shadow_enabled
from monitoring.logger import get_logger, metrics

try:
    import resource as _resource
except ImportError:  # pragma: no cover - Windows fallback
    _resource = None  # type: ignore[assignment]

logger = get_logger("wisdom.cognition.nra_adapter")

_SIGNAL_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
VALID_NORM_MODES = frozenset({"none", "zscore", "robust"})


def _sorted_quantile(sorted_vals: list[float], q: float) -> float:
    """Linearly interpolated quantile on a non-empty pre-sorted finite list."""
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


class _CausalNormalizer:
    """
    Bounded per-stream causal scaler preserving exact original-unit reconstruction.
    Computes (loc, scale) exclusively from past + current observed samples (<= t).
    """

    def __init__(
        self,
        *,
        mode: str = "none",
        window_len: int = 32,
        min_scale: float = 1e-4,
        clip_sigma: float = 8.0,
    ) -> None:
        if mode not in VALID_NORM_MODES:
            raise ValueError(f"Unsupported normalization mode: {mode!r}")
        self.mode = mode
        self.window_len = max(4, int(window_len))
        self.min_scale = max(1e-8, float(min_scale))
        self.clip_sigma = max(0.0, float(clip_sigma))
        self._buffer: Deque[float] = deque(maxlen=self.window_len)

    def push(self, value: float) -> None:
        self._buffer.append(float(value))

    def current_params(self) -> tuple[float, float]:
        if self.mode == "none" or not self._buffer:
            return 0.0, 1.0

        vals = list(self._buffer)
        n = len(vals)

        if self.mode == "zscore":
            loc = sum(vals) / n
            var = sum((v - loc) ** 2 for v in vals) / n
            std = math.sqrt(max(0.0, var))
            floor = max(self.min_scale, abs(loc) * 1e-2)
            scale = std if std > floor else floor
            return float(loc), float(scale)

        # 'robust': median + scaled MAD (1.4826 * MAD) with IQR -> std -> floor fallback
        sorted_vals = sorted(vals)
        loc = _sorted_quantile(sorted_vals, 0.5)
        devs = sorted(abs(v - loc) for v in sorted_vals)
        mad_scale = 1.4826 * _sorted_quantile(devs, 0.5)
        floor = max(self.min_scale, abs(loc) * 1e-2)

        if mad_scale > floor:
            return float(loc), float(mad_scale)

        iqr = _sorted_quantile(sorted_vals, 0.75) - _sorted_quantile(sorted_vals, 0.25)
        iqr_scale = iqr / 1.34898
        if iqr_scale > floor:
            return float(loc), float(iqr_scale)

        mean = sum(vals) / n
        std = math.sqrt(max(0.0, sum((v - mean) ** 2 for v in vals) / n))
        scale = std if std > floor else floor
        return float(loc), float(scale)

    def scale_value(self, value: float, loc: float, scale: float, *, clip: bool = False) -> float:
        safe_scale = scale if scale > 0.0 and math.isfinite(scale) else 1.0
        z = (float(value) - float(loc)) / safe_scale
        if clip and self.clip_sigma > 0.0:
            z = max(-self.clip_sigma, min(self.clip_sigma, z))
        if not math.isfinite(z):
            raise ValueError("Non-finite normalized value")
        return float(z)

    def scale_window(self, window: Sequence[float], loc: float, scale: float, *, clip: bool = False) -> list[float]:
        return [self.scale_value(v, loc, scale, clip=clip) for v in window]

    def reconstruct(self, scaled_value: float, loc: float, scale: float) -> float:
        out = float(loc) + float(scale) * float(scaled_value)
        if not math.isfinite(out):
            raise ValueError("Non-finite reconstructed prediction")
        return float(out)


def _get_process_rss_mb() -> float:
    """Best-effort stdlib process RSS measurement in MiB (zero external deps)."""
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            parts = fh.read().split()
            if len(parts) >= 2:
                rss_pages = int(parts[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                return float((rss_pages * page_size) / (1024.0 * 1024.0))
    except Exception:
        pass

    if _resource is not None:
        try:
            rss = float(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss)
            # Linux reports KiB; macOS/BSD report bytes
            if os.name == "posix":
                return rss / 1024.0
        except Exception:
            pass
    return 0.0


def _get_active_compute_nodes() -> float:
    """Read local active compute node count without remote Supabase calls."""
    try:
        from backend.providers.node_registry import get_active_node_count_nonblocking

        return float(get_active_node_count_nonblocking())
    except Exception:
        return 0.0


def sample_operational_signals() -> dict[str, float]:
    """
    Collect one fixed-interval snapshot of strictly numerical WISDOM operational
    telemetry signals. Contains zero prompts, keys, cookies, or user text.
    """
    http_snapshot = metrics.snapshot_interval(reset=True)
    return {
        "http_requests_per_sec": float(http_snapshot["http_requests_per_sec"]),
        "http_mean_latency_ms": float(http_snapshot["http_mean_latency_ms"]),
        "http_max_latency_ms": float(http_snapshot["http_max_latency_ms"]),
        "http_error_rate": float(http_snapshot["http_error_rate"]),
        "in_flight_requests": float(http_snapshot["in_flight_requests"]),
        "compute_nodes_active": _get_active_compute_nodes(),
        "process_rss_mb": _get_process_rss_mb(),
    }


def _validate_signal_id(signal_id: Any) -> tuple[bool, str]:
    """Ensure signal identifier is a safe short token rather than arbitrary text."""
    if not isinstance(signal_id, str) or not _SIGNAL_ID_RE.match(signal_id):
        return False, "<invalid>"
    return True, signal_id


def _validate_numeric_observation(value: Any) -> tuple[bool, Optional[float], str]:
    """
    Validate strictly finite numerical input.
    Explicitly rejects bool (subclass of int in Python), strings, None, NaN, and ±inf.
    """
    if isinstance(value, bool):
        return False, None, "boolean_rejected"
    if value is None:
        return False, None, "none_rejected"
    if isinstance(value, (str, bytes, list, dict, tuple, set, complex)):
        return False, None, "non_numeric_type"

    try:
        # Reject numpy/array bools and non-scalar arrays without importing numpy eagerly
        if type(value).__name__ in ("bool", "bool_") or str(getattr(value, "dtype", "")) == "bool":
            return False, None, "boolean_rejected"
        if getattr(value, "ndim", 0) != 0:
            return False, None, "non_scalar_rejected"
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return False, None, "conversion_failed"

    if math.isnan(num):
        return False, None, "nan_rejected"
    if math.isinf(num):
        return False, None, "inf_rejected"
    return True, num, ""


@dataclass
class _PendingPrediction:
    prediction: float
    raw_nra_prediction: Optional[float]
    persistence_baseline: float
    epistemic_confidence: float
    aleatoric_confidence: float
    confidence: float
    mode: str
    ran_model: bool
    used_model: bool
    abstained: bool
    n_regimes: int
    norm_loc: float
    norm_scale: float


class _NRAXTelemetryStepper:
    """
    Wraps vendored NRA-X modules cleanly inside the AdaptivePredictor stepper protocol.
    Preserves NRA-X core math unmodified.
    """

    def __init__(
        self,
        *,
        np_mod: Any,
        encoder_cls: Any,
        world_model_cls: Any,
        confidence_cls: Any,
        window_size: int,
        sample_fs: float,
        min_samples_for_confidence: int,
    ) -> None:
        self._np = np_mod
        self.encoder = encoder_cls(
            window_size=window_size,
            fs=sample_fs,
            n_bands=4,
            include_last_k=min(2, window_size),
        )
        self.world_model = world_model_cls(
            dim=self.encoder.output_dim,
            signature_dim=self.encoder.output_dim,
            max_regimes=8,
            new_regime_threshold=0.5,
            centroid_alpha=0.02,
            learning_rate=0.1,
            novelty_ema_alpha=0.2,
            min_novel_samples=min(20, max(5, window_size)),
        )
        self.confidence = confidence_cls(
            distance_scale=1.0,
            min_samples_for_confidence=min_samples_for_confidence,
            error_ema_alpha=0.05,
        )
        self.n_samples_seen = 0
        self.last_z: Optional[Any] = None
        self.last_pred: float = 0.0
        self.last_regime_id: int = 0
        self.last_distance: float = 0.0
        self.last_is_new: bool = False
        self.last_should_update: bool = True
        self.last_epistemic: float = 0.0
        self.last_aleatoric: float = 0.0
        self.last_abstained: bool = True

    def predict(self, window: Any) -> float:
        arr = self._np.asarray(window, dtype=self._np.float64)
        z = self.encoder.encode(arr)
        pred, regime_id, dist, is_new, should_update = self.world_model.predict(z)
        pred_f = float(pred)
        if not math.isfinite(pred_f):
            raise ValueError("NRA-X predicted non-finite value")

        epistemic = float(self.confidence.epistemic_confidence(dist, self.n_samples_seen))
        aleatoric = float(self.confidence.aleatoric_confidence(regime_id))
        abstained = bool(self.confidence.should_abstain(dist, self.n_samples_seen, regime_id))

        self.last_z = z
        self.last_pred = pred_f
        self.last_regime_id = int(regime_id)
        self.last_distance = float(dist)
        self.last_is_new = bool(is_new)
        self.last_should_update = bool(should_update)
        self.last_epistemic = epistemic
        self.last_aleatoric = aleatoric
        self.last_abstained = abstained
        return pred_f

    def update(self, target: float) -> None:
        if self.last_z is None:
            return
        err = float(target) - self.last_pred
        if not math.isfinite(err):
            raise ValueError("Non-finite prediction error")
        if self.last_should_update:
            self.world_model.update(self.last_z, self.last_regime_id, err)
        self.confidence.update_aleatoric(self.last_regime_id, err)
        self.n_samples_seen += 1
        self.last_z = None


@dataclass
class _SignalStreamState:
    signal_id: str
    window_size: int
    max_history: int
    normalizer: _CausalNormalizer
    lock: threading.Lock = field(default_factory=threading.Lock)
    window: Deque[float] = field(init=False)
    history: Deque[dict[str, Any]] = field(init=False)
    stepper: Any = None
    adaptive: Any = None
    pending: Optional[_PendingPrediction] = None
    last_regime_id: Optional[int] = None
    total_valid: int = 0
    total_invalid: int = 0
    total_errors: int = 0
    total_budget_exceeded: int = 0
    budget_cooldown: int = 0
    cumulative_nra_error: float = 0.0
    cumulative_persistence_error: float = 0.0
    scored_predictions: int = 0
    regime_changes: int = 0
    regimes_created: int = 0
    abstained_steps: int = 0

    def __post_init__(self) -> None:
        self.window = deque(maxlen=self.window_size)
        self.history = deque(maxlen=self.max_history)


class NRATelemetryShadowAdapter:
    """
    Isolated, thread-safe, bounded shadow adapter around vendored NRA-X.

    Lazy imports and model creation only happen when active flags permit AND
    the first valid numerical observation arrives for a stream.
    """

    def __init__(
        self,
        *,
        enabled: Optional[bool] = None,
        sample_interval_sec: Optional[float] = None,
        step_budget_ms: Optional[float] = None,
        max_history: Optional[int] = None,
        max_streams: Optional[int] = None,
        window_size: Optional[int] = None,
        block_len: Optional[int] = None,
        audit_len: Optional[int] = None,
        min_samples_for_confidence: Optional[int] = None,
        cooldown_steps: int = 3,
        normalization_mode: Optional[str] = None,
        norm_window: Optional[int] = None,
        norm_min_scale: Optional[float] = None,
        norm_clip_sigma: Optional[float] = None,
    ) -> None:
        self._explicit_enabled = enabled
        mode_raw = normalization_mode if normalization_mode is not None else get_nra_norm_mode()
        mode_clean = str(mode_raw).strip().lower()
        if mode_clean not in VALID_NORM_MODES:
            raise ValueError(f"Unsupported normalization_mode: {normalization_mode!r}")
        self.normalization_mode = mode_clean
        self.norm_window = max(
            4, int(norm_window if norm_window is not None else cfg.nra.norm_window)
        )
        self.norm_min_scale = max(
            1e-8, float(norm_min_scale if norm_min_scale is not None else cfg.nra.norm_min_scale)
        )
        self.norm_clip_sigma = max(
            0.0, float(norm_clip_sigma if norm_clip_sigma is not None else cfg.nra.norm_clip_sigma)
        )
        self.sample_interval_sec = max(
            0.05, float(sample_interval_sec if sample_interval_sec is not None else cfg.nra.sample_interval_sec)
        )
        self.step_budget_ms = max(
            0.01, float(step_budget_ms if step_budget_ms is not None else cfg.nra.step_budget_ms)
        )
        self.max_history = max(
            1, int(max_history if max_history is not None else cfg.nra.max_history)
        )
        self.max_streams = max(
            1, int(max_streams if max_streams is not None else cfg.nra.max_streams)
        )
        self.window_size = max(
            4, int(window_size if window_size is not None else cfg.nra.window_size)
        )
        self.block_len = max(
            4, int(block_len if block_len is not None else cfg.nra.block_len)
        )
        self.audit_len = max(
            2, min(self.block_len, int(audit_len if audit_len is not None else cfg.nra.audit_len))
        )
        self.min_samples_for_confidence = max(
            1, int(min_samples_for_confidence if min_samples_for_confidence is not None else cfg.nra.min_samples_for_confidence)
        )
        self.cooldown_steps = max(1, int(cooldown_steps))

        self._meta_lock = threading.Lock()
        self._streams: dict[str, _SignalStreamState] = {}
        self._global_history: Deque[dict[str, Any]] = deque(maxlen=self.max_history)

        # Lazy-loaded NRA-X symbols (None until first enabled valid observation)
        self._nra_loaded = False
        self._np: Any = None
        self._encoder_cls: Any = None
        self._world_model_cls: Any = None
        self._confidence_cls: Any = None
        self._adaptive_cls: Any = None
        self._adaptive_cfg_cls: Any = None

        # Telemetry counters
        self._rejected_invalid_total = 0
        self._dropped_unknown_streams = 0
        self._budget_exceeded_total = 0
        self._exceptions_total = 0

    def is_active(self) -> bool:
        """True only when explicitly enabled (or env flags allow shadow mode)."""
        if self._explicit_enabled is not None:
            return bool(self._explicit_enabled)
        return is_nra_shadow_enabled()

    @property
    def is_initialized(self) -> bool:
        """True only after NRA-X modules were lazily imported and initialized."""
        return self._nra_loaded

    def _ensure_nra_loaded(self) -> None:
        if self._nra_loaded:
            return
        with self._meta_lock:
            if self._nra_loaded:
                return
            import numpy as np

            from backend.cognition.nra_x.adaptive import AdaptiveConfig, AdaptivePredictor
            from backend.cognition.nra_x.metacognition import ConfidenceEstimator
            from backend.cognition.nra_x.representation import ResonanceEncoder
            from backend.cognition.nra_x.world_model import WorldModel

            self._np = np
            self._encoder_cls = ResonanceEncoder
            self._world_model_cls = WorldModel
            self._confidence_cls = ConfidenceEstimator
            self._adaptive_cls = AdaptivePredictor
            self._adaptive_cfg_cls = AdaptiveConfig
            self._nra_loaded = True

    def _create_stream_engines(self, stream: _SignalStreamState) -> None:
        if stream.adaptive is not None and stream.stepper is not None:
            return
        self._ensure_nra_loaded()
        stepper = _NRAXTelemetryStepper(
            np_mod=self._np,
            encoder_cls=self._encoder_cls,
            world_model_cls=self._world_model_cls,
            confidence_cls=self._confidence_cls,
            window_size=self.window_size,
            sample_fs=max(1e-3, 1.0 / self.sample_interval_sec),
            min_samples_for_confidence=self.min_samples_for_confidence,
        )
        adaptive_cfg = self._adaptive_cfg_cls(
            block_len=self.block_len,
            audit_len=self.audit_len,
            promote_threshold=0.05,
            demote_threshold=0.0,
            budget_blocks=8,
            max_active_blocks=4,
            choose_alpha=0.1,
        )
        stream.stepper = stepper
        stream.adaptive = self._adaptive_cls(stepper, config=adaptive_cfg)

    def _get_or_create_stream(self, signal_id: str) -> Optional[_SignalStreamState]:
        with self._meta_lock:
            state = self._streams.get(signal_id)
            if state is not None:
                return state
            if len(self._streams) >= self.max_streams:
                self._dropped_unknown_streams += 1
                return None
            state = _SignalStreamState(
                signal_id=signal_id,
                window_size=self.window_size,
                max_history=self.max_history,
                normalizer=_CausalNormalizer(
                    mode=self.normalization_mode,
                    window_len=self.norm_window,
                    min_scale=self.norm_min_scale,
                    clip_sigma=self.norm_clip_sigma,
                ),
            )
            self._streams[signal_id] = state
            return state

    def _append_global_record(self, record: dict[str, Any]) -> None:
        with self._meta_lock:
            self._global_history.append(record)

    def observe(self, signal_id: Any, value: Any) -> dict[str, Any]:
        """
        Observe one scalar operational signal in shadow mode.
        Never raises, never mutates WISDOM inference state, and enforces bounded
        time and memory budgets.
        """
        ts = time.time()
        if not self.is_active():
            return {
                "ts": ts,
                "signal_id": signal_id if isinstance(signal_id, str) and _SIGNAL_ID_RE.match(signal_id) else "<invalid>",
                "status": "disabled",
                "valid": False,
                "skipped": True,
                "reason": "nra_shadow_disabled",
            }

        id_ok, safe_signal_id = _validate_signal_id(signal_id)
        if not id_ok:
            with self._meta_lock:
                self._rejected_invalid_total += 1
            return {
                "ts": ts,
                "signal_id": "<invalid>",
                "status": "rejected",
                "valid": False,
                "skipped": True,
                "reason": "invalid_signal_id",
            }

        val_ok, numeric_val, val_reason = _validate_numeric_observation(value)
        if not val_ok or numeric_val is None:
            with self._meta_lock:
                self._rejected_invalid_total += 1
                stream_existing = self._streams.get(safe_signal_id)
            if stream_existing is not None:
                with stream_existing.lock:
                    stream_existing.total_invalid += 1
                    rec = {
                        "ts": ts,
                        "signal_id": safe_signal_id,
                        "status": "rejected",
                        "valid": False,
                        "skipped": True,
                        "reason": val_reason,
                        "budget_exceeded": False,
                    }
                    stream_existing.history.append(rec)
                self._append_global_record(rec)
                return rec
            rec = {
                "ts": ts,
                "signal_id": safe_signal_id,
                "status": "rejected",
                "valid": False,
                "skipped": True,
                "reason": val_reason,
                "budget_exceeded": False,
            }
            self._append_global_record(rec)
            return rec

        stream = self._get_or_create_stream(safe_signal_id)
        if stream is None:
            return {
                "ts": ts,
                "signal_id": safe_signal_id,
                "status": "skipped",
                "valid": True,
                "skipped": True,
                "reason": "max_streams_reached",
                "budget_exceeded": False,
            }

        start_ns = time.perf_counter_ns()

        with stream.lock:
            stream.total_valid += 1
            try:
                self._create_stream_engines(stream)
            except Exception as exc:
                stream.total_errors += 1
                with self._meta_lock:
                    self._exceptions_total += 1
                latency_ms = (time.perf_counter_ns() - start_ns) / 1e6
                rec = {
                    "ts": ts,
                    "signal_id": safe_signal_id,
                    "status": "error",
                    "valid": True,
                    "skipped": True,
                    "reason": "init_error",
                    "error": type(exc).__name__,
                    "latency_ms": round(latency_ms, 4),
                    "budget_exceeded": False,
                }
                stream.history.append(rec)
                self._append_global_record(rec)
                return rec

            if stream.budget_cooldown > 0:
                stream.budget_cooldown -= 1
                stream.pending = None
                stream.window.append(numeric_val)
                stream.normalizer.push(numeric_val)
                latency_ms = (time.perf_counter_ns() - start_ns) / 1e6
                rec = {
                    "ts": ts,
                    "step": stream.total_valid,
                    "signal_id": safe_signal_id,
                    "status": "skipped",
                    "valid": True,
                    "value": numeric_val,
                    "ready": False,
                    "skipped": True,
                    "reason": "budget_cooldown",
                    "budget_exceeded": True,
                    "latency_ms": round(latency_ms, 4),
                }
                stream.history.append(rec)
                self._append_global_record(rec)
                return rec

            # 1) Score prior causal prediction against real observation x_t
            actual_scored = False
            pred_err: Optional[float] = None
            pers_err: Optional[float] = None
            prior_pred_value: Optional[float] = None
            prior_mode: Optional[str] = None
            budget_exceeded = False

            try:
                if stream.pending is not None:
                    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
                    if elapsed_ms > self.step_budget_ms:
                        budget_exceeded = True
                    else:
                        target_scaled = stream.normalizer.scale_value(
                            numeric_val,
                            stream.pending.norm_loc,
                            stream.pending.norm_scale,
                            clip=True,
                        )
                        stream.adaptive.update(target_scaled)
                        pred_err = abs(numeric_val - stream.pending.prediction)
                        pers_err = abs(numeric_val - stream.pending.persistence_baseline)
                        prior_pred_value = stream.pending.prediction
                        prior_mode = stream.pending.mode
                        actual_scored = True
                        stream.scored_predictions += 1
                        stream.cumulative_nra_error += pred_err
                        stream.cumulative_persistence_error += pers_err
                        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
                        if elapsed_ms > self.step_budget_ms:
                            budget_exceeded = True
                stream.pending = None

                # Append current observation cleanly to sliding window and causal normalizer
                stream.window.append(numeric_val)
                stream.normalizer.push(numeric_val)
                norm_loc, norm_scale = stream.normalizer.current_params()

                if budget_exceeded:
                    stream.total_budget_exceeded += 1
                    stream.budget_cooldown = self.cooldown_steps
                    with self._meta_lock:
                        self._budget_exceeded_total += 1
                    latency_ms = (time.perf_counter_ns() - start_ns) / 1e6
                    rec = {
                        "ts": ts,
                        "step": stream.total_valid,
                        "signal_id": safe_signal_id,
                        "status": "budget_exceeded",
                        "valid": True,
                        "value": numeric_val,
                        "ready": False,
                        "actual_scored": actual_scored,
                        "prediction_error": pred_err,
                        "persistence_error": pers_err,
                        "skipped": True,
                        "reason": "step_budget_exceeded",
                        "budget_exceeded": True,
                        "latency_ms": round(latency_ms, 4),
                    }
                    stream.history.append(rec)
                    self._append_global_record(rec)
                    return rec

                # 2) If full warmup window collected, produce next-step prediction for t+1
                ready = len(stream.window) == self.window_size
                if not ready:
                    latency_ms = (time.perf_counter_ns() - start_ns) / 1e6
                    rec = {
                        "ts": ts,
                        "step": stream.total_valid,
                        "signal_id": safe_signal_id,
                        "status": "warmup",
                        "valid": True,
                        "value": numeric_val,
                        "ready": False,
                        "prediction": None,
                        "raw_nra_prediction": None,
                        "persistence_baseline": numeric_val,
                        "confidence": 0.0,
                        "epistemic_confidence": 0.0,
                        "aleatoric_confidence": 0.0,
                        "mode": "WARMUP",
                        "ran_model": False,
                        "used_model": False,
                        "abstained": True,
                        "n_regimes": int(stream.stepper.world_model.n_regimes),
                        "norm_mode": self.normalization_mode,
                        "norm_loc": norm_loc,
                        "norm_scale": norm_scale,
                        "regime_id": stream.last_regime_id,
                        "regime_created": False,
                        "regime_changed": False,
                        "regime_distance": None,
                        "should_update": False,
                        "actual_scored": actual_scored,
                        "prior_prediction": prior_pred_value,
                        "prior_mode": prior_mode,
                        "prediction_error": pred_err,
                        "persistence_error": pers_err,
                        "skipped": False,
                        "reason": f"collecting_window_{len(stream.window)}_of_{self.window_size}",
                        "budget_exceeded": False,
                        "latency_ms": round(latency_ms, 4),
                    }
                    stream.history.append(rec)
                    self._append_global_record(rec)
                    return rec

                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
                if elapsed_ms > self.step_budget_ms:
                    stream.total_budget_exceeded += 1
                    stream.budget_cooldown = self.cooldown_steps
                    with self._meta_lock:
                        self._budget_exceeded_total += 1
                    rec = {
                        "ts": ts,
                        "step": stream.total_valid,
                        "signal_id": safe_signal_id,
                        "status": "budget_exceeded",
                        "valid": True,
                        "value": numeric_val,
                        "ready": True,
                        "skipped": True,
                        "reason": "step_budget_exceeded",
                        "budget_exceeded": True,
                        "latency_ms": round(elapsed_ms, 4),
                    }
                    stream.history.append(rec)
                    self._append_global_record(rec)
                    return rec

                scaled_window = stream.normalizer.scale_window(
                    stream.window, norm_loc, norm_scale, clip=True
                )
                window_arr = self._np.asarray(scaled_window, dtype=self._np.float64)
                next_pred_scaled = float(stream.adaptive.predict(window_arr))
                latency_ms = (time.perf_counter_ns() - start_ns) / 1e6

                if not math.isfinite(next_pred_scaled):
                    raise ValueError("Non-finite prediction returned by AdaptivePredictor")

                if latency_ms > self.step_budget_ms:
                    stream.total_budget_exceeded += 1
                    stream.budget_cooldown = self.cooldown_steps
                    stream.pending = None
                    with self._meta_lock:
                        self._budget_exceeded_total += 1
                    rec = {
                        "ts": ts,
                        "step": stream.total_valid,
                        "signal_id": safe_signal_id,
                        "status": "budget_exceeded",
                        "valid": True,
                        "value": numeric_val,
                        "ready": True,
                        "actual_scored": actual_scored,
                        "prediction_error": pred_err,
                        "persistence_error": pers_err,
                        "skipped": True,
                        "reason": "step_budget_exceeded",
                        "budget_exceeded": True,
                        "latency_ms": round(latency_ms, 4),
                    }
                    stream.history.append(rec)
                    self._append_global_record(rec)
                    return rec

                ran_model = bool(stream.adaptive.ran)
                used_model = bool(stream.adaptive.used)
                mode_label = str(stream.adaptive.mode).upper()
                next_pred = (
                    stream.normalizer.reconstruct(next_pred_scaled, norm_loc, norm_scale)
                    if used_model
                    else numeric_val
                )
                raw_nra_pred = (
                    stream.normalizer.reconstruct(float(stream.stepper.last_pred), norm_loc, norm_scale)
                    if ran_model
                    else None
                )
                epistemic = float(stream.stepper.last_epistemic) if ran_model else 0.0
                aleatoric = float(stream.stepper.last_aleatoric) if ran_model else 0.0
                abstained = bool(stream.stepper.last_abstained) if ran_model else True
                n_regimes = int(stream.stepper.world_model.n_regimes)

                regime_id = int(stream.stepper.last_regime_id) if ran_model else stream.last_regime_id
                regime_created = bool(stream.stepper.last_is_new) if ran_model else False
                regime_changed = (
                    ran_model
                    and stream.last_regime_id is not None
                    and regime_id != stream.last_regime_id
                )
                regime_distance = float(stream.stepper.last_distance) if ran_model else None
                should_update = bool(stream.stepper.last_should_update) if ran_model else False

                if ran_model:
                    stream.last_regime_id = regime_id
                if regime_created:
                    stream.regimes_created += 1
                if regime_changed:
                    stream.regime_changes += 1
                if abstained:
                    stream.abstained_steps += 1

                stream.pending = _PendingPrediction(
                    prediction=next_pred,
                    raw_nra_prediction=raw_nra_pred,
                    persistence_baseline=numeric_val,
                    epistemic_confidence=epistemic,
                    aleatoric_confidence=aleatoric,
                    confidence=aleatoric,
                    mode=mode_label,
                    ran_model=ran_model,
                    used_model=used_model,
                    abstained=abstained,
                    n_regimes=n_regimes,
                    norm_loc=norm_loc,
                    norm_scale=norm_scale,
                )

                rec = {
                    "ts": ts,
                    "step": stream.total_valid,
                    "signal_id": safe_signal_id,
                    "status": "shadow_ok",
                    "valid": True,
                    "value": numeric_val,
                    "ready": True,
                    "prediction": next_pred,
                    "raw_nra_prediction": raw_nra_pred,
                    "persistence_baseline": numeric_val,
                    "epistemic_confidence": epistemic,
                    "aleatoric_confidence": aleatoric,
                    "confidence": aleatoric,
                    "mode": mode_label,
                    "ran_model": ran_model,
                    "used_model": used_model,
                    "abstained": abstained,
                    "n_regimes": n_regimes,
                    "norm_mode": self.normalization_mode,
                    "norm_loc": norm_loc,
                    "norm_scale": norm_scale,
                    "regime_id": regime_id,
                    "regime_created": regime_created,
                    "regime_changed": regime_changed,
                    "regime_distance": regime_distance,
                    "should_update": should_update,
                    "actual_scored": actual_scored,
                    "prior_prediction": prior_pred_value,
                    "prior_mode": prior_mode,
                    "prediction_error": pred_err,
                    "persistence_error": pers_err,
                    "skipped": False,
                    "reason": "",
                    "budget_exceeded": False,
                    "latency_ms": round(latency_ms, 4),
                }
                stream.history.append(rec)
                self._append_global_record(rec)
                return rec

            except Exception as exc:
                stream.total_errors += 1
                stream.pending = None
                with self._meta_lock:
                    self._exceptions_total += 1
                latency_ms = (time.perf_counter_ns() - start_ns) / 1e6
                rec = {
                    "ts": ts,
                    "step": stream.total_valid,
                    "signal_id": safe_signal_id,
                    "status": "error",
                    "valid": True,
                    "value": numeric_val,
                    "ready": False,
                    "actual_scored": actual_scored,
                    "prediction_error": pred_err,
                    "persistence_error": pers_err,
                    "skipped": True,
                    "reason": "predictor_exception",
                    "error": type(exc).__name__,
                    "budget_exceeded": False,
                    "latency_ms": round(latency_ms, 4),
                }
                stream.history.append(rec)
                self._append_global_record(rec)
                return rec

    def observe_batch(self, signals: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Observe one snapshot dictionary of signal_id -> numerical value independently."""
        if not isinstance(signals, dict):
            return {}
        return {sid: self.observe(sid, val) for sid, val in signals.items()}

    def get_status(self, history_limit: int = 20) -> dict[str, Any]:
        """Return bounded, non-sensitive telemetry diagnostics without triggering init."""
        limit = max(0, min(int(history_limit), self.max_history))
        with self._meta_lock:
            stream_items = list(self._streams.items())
            global_hist = list(self._global_history)[-limit:] if limit > 0 else []
            rejected_invalid_total = self._rejected_invalid_total
            dropped_unknown_streams = self._dropped_unknown_streams
            budget_exceeded_total = self._budget_exceeded_total
            exceptions_total = self._exceptions_total
            nra_loaded = self._nra_loaded

        streams_summary: dict[str, Any] = {}
        for sid, s in stream_items:
            with s.lock:
                n_scored = s.scored_predictions
                mean_err = (s.cumulative_nra_error / n_scored) if n_scored > 0 else None
                mean_pers_err = (s.cumulative_persistence_error / n_scored) if n_scored > 0 else None
                last_rec = s.history[-1] if s.history else None
                norm_loc, norm_scale = s.normalizer.current_params()
                n_reg = int(s.stepper.world_model.n_regimes) if s.stepper is not None else 0
                streams_summary[sid] = {
                    "samples_valid": s.total_valid,
                    "samples_invalid": s.total_invalid,
                    "errors": s.total_errors,
                    "budget_exceeded": s.total_budget_exceeded,
                    "scored_predictions": n_scored,
                    "mean_abs_error": round(mean_err, 6) if mean_err is not None else None,
                    "mean_persistence_abs_error": round(mean_pers_err, 6) if mean_pers_err is not None else None,
                    "norm_mode": s.normalizer.mode,
                    "norm_loc": norm_loc,
                    "norm_scale": norm_scale,
                    "n_regimes": n_reg,
                    "regimes_created": s.regimes_created,
                    "regime_changes": s.regime_changes,
                    "abstained_steps": s.abstained_steps,
                    "window_fill": len(s.window),
                    "window_size": s.window_size,
                    "history_len": len(s.history),
                    "latest": last_rec,
                }

        nra_enabled = is_nra_enabled()
        nra_shadow_enabled = is_nra_shadow_enabled()
        return {
            "nra_enabled": nra_enabled,
            "nra_shadow_enabled": nra_shadow_enabled,
            "active": self.is_active(),
            "initialized": nra_loaded,
            "shadow_only": True,
            "normalization_mode": self.normalization_mode,
            "norm_window": self.norm_window,
            "sample_interval_sec": self.sample_interval_sec,
            "step_budget_ms": self.step_budget_ms,
            "max_history": self.max_history,
            "max_streams": self.max_streams,
            "window_size": self.window_size,
            "stream_count": len(streams_summary),
            "rejected_invalid_total": rejected_invalid_total,
            "dropped_unknown_streams": dropped_unknown_streams,
            "budget_exceeded_total": budget_exceeded_total,
            "exceptions_total": exceptions_total,
            "streams": streams_summary,
            "recent_history": global_hist,
        }


class NRATelemetrySampler:
    """
    Non-blocking fixed-interval background sampler feeding WISDOM's operational
    telemetry streams into NRATelemetryShadowAdapter.
    """

    def __init__(
        self,
        adapter: Optional[NRATelemetryShadowAdapter] = None,
        signal_collector: Callable[[], dict[str, float]] = sample_operational_signals,
        interval_sec: Optional[float] = None,
    ) -> None:
        self._adapter = adapter or get_nra_shadow_adapter()
        self._collector = signal_collector
        self._interval_sec = max(
            0.05, float(interval_sec if interval_sec is not None else self._adapter.sample_interval_sec)
        )
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.ticks = 0
        self.tick_errors = 0

    @property
    def is_running(self) -> bool:
        t = self._thread
        return bool(t is not None and t.is_alive())

    def start(self) -> bool:
        if not self._adapter.is_active():
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="wisdom-nra-shadow-sampler",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self, timeout: float = 2.0) -> None:
        with self._lock:
            t = self._thread
            self._stop_event.set()
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        with self._lock:
            if self._thread is t and (t is None or not t.is_alive()):
                self._thread = None

    def tick(self) -> dict[str, dict[str, Any]]:
        """Collect one fixed-interval sample batch safely (fail-open)."""
        if not self._adapter.is_active():
            return {}
        try:
            signals = self._collector()
            self.ticks += 1
            return self._adapter.observe_batch(signals)
        except Exception as exc:
            self.tick_errors += 1
            logger.warning(f"NRA shadow telemetry tick failed safely: {exc}")
            return {}

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self._interval_sec):
            if not self._adapter.is_active():
                continue
            self.tick()


_adapter_instance: Optional[NRATelemetryShadowAdapter] = None
_sampler_instance: Optional[NRATelemetrySampler] = None
_singleton_lock = threading.Lock()


def get_nra_shadow_adapter() -> NRATelemetryShadowAdapter:
    """Get or create global NRATelemetryShadowAdapter (lazy; no nra_x import when disabled)."""
    global _adapter_instance
    if _adapter_instance is None:
        with _singleton_lock:
            if _adapter_instance is None:
                _adapter_instance = NRATelemetryShadowAdapter()
    return _adapter_instance


def reset_nra_shadow_adapter() -> None:
    """Stop sampler and reset singletons (simulates clean cold restart in tests)."""
    global _adapter_instance, _sampler_instance
    with _singleton_lock:
        sampler = _sampler_instance
        _sampler_instance = None
        _adapter_instance = None
    if sampler is not None:
        sampler.stop(timeout=2.0)


def start_nra_shadow_sampler() -> bool:
    """Start background telemetry sampler ONLY when shadow mode flags are enabled."""
    if not is_nra_shadow_enabled():
        return False
    global _sampler_instance
    with _singleton_lock:
        adapter = _adapter_instance or NRATelemetryShadowAdapter()
        _adapter_instance = adapter
        if _sampler_instance is None:
            _sampler_instance = NRATelemetrySampler(adapter=adapter)
        return _sampler_instance.start()


def stop_nra_shadow_sampler() -> None:
    """Stop background telemetry sampler cleanly on shutdown."""
    sampler = _sampler_instance
    if sampler is not None:
        sampler.stop(timeout=2.0)
