"""SENTIENT AI v2 — Structured Logging & Monitoring"""
import sys, json, time, logging, traceback, threading
from datetime import datetime, timezone
from typing import Any
from pathlib import Path

class JSONFormatter(logging.Formatter):
    def format(self, record):
        obj = {"ts": datetime.now(timezone.utc).isoformat(),
               "level": record.levelname, "logger": record.name,
               "msg": record.getMessage()}
        for k, v in record.__dict__.items():
            if k not in {"name","msg","args","levelname","levelno","pathname","filename",
                         "module","exc_info","exc_text","stack_info","lineno","funcName",
                         "created","msecs","relativeCreated","thread","threadName",
                         "processName","process","message","taskName"}:
                obj[k] = v
        if record.exc_info:
            obj["exception"] = traceback.format_exception(*record.exc_info)
        return json.dumps(obj, default=str)

_configured = set()
def get_logger(name: str) -> logging.Logger:
    if name in _configured: return logging.getLogger(name)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(JSONFormatter())
    logger.addHandler(h)
    _configured.add(name)
    return logger

class MetricsStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._data = {
            "requests_total": 0, "requests_blocked": 0,
            "requests_successful": 0, "requests_failed": 0,
            "total_latency_ms": 0, "revisions_total": 0,
            "verifications_pass": 0, "verifications_fail": 0,
            "memory_stores": 0, "memory_retrievals": 0,
            "facts_learned_total": 0, "interactions_learned_from": 0,
            "uptime_start": time.time(),
        }
        self._in_flight_http: int = 0
        self._interval_http_requests: int = 0
        self._interval_http_errors: int = 0
        self._interval_latency_sum_ms: float = 0.0
        self._interval_latency_max_ms: float = 0.0
        self._last_interval_ts: float = time.monotonic()

    def increment(self, key: str, amount=1):
        with self._lock:
            self._data[key] = self._data.get(key, 0) + amount

    def mark_http_start(self) -> None:
        with self._lock:
            self._in_flight_http += 1

    def mark_http_end(self, latency_ms: float, status_code: int) -> None:
        lat = max(0.0, float(latency_ms))
        with self._lock:
            self._in_flight_http = max(0, self._in_flight_http - 1)
            self._interval_http_requests += 1
            if int(status_code) >= 500:
                self._interval_http_errors += 1
            self._interval_latency_sum_ms += lat
            if lat > self._interval_latency_max_ms:
                self._interval_latency_max_ms = lat

    def in_flight_requests(self) -> int:
        with self._lock:
            return self._in_flight_http

    def snapshot_interval(self, reset: bool = True) -> dict[str, float]:
        """
        Return strictly numeric operational HTTP telemetry for the elapsed interval.
        When no HTTP responses completed in the interval, latency and error rate are 0.0
        (real observed interval count = 0; no past values carried forward).
        """
        with self._lock:
            now = time.monotonic()
            elapsed = max(1e-6, now - self._last_interval_ts)
            reqs = self._interval_http_requests
            errs = self._interval_http_errors
            lat_sum = self._interval_latency_sum_ms
            lat_max = self._interval_latency_max_ms
            in_flight = self._in_flight_http
            if reset:
                self._interval_http_requests = 0
                self._interval_http_errors = 0
                self._interval_latency_sum_ms = 0.0
                self._interval_latency_max_ms = 0.0
                self._last_interval_ts = now
        return {
            "http_requests_per_sec": float(reqs / elapsed),
            "http_mean_latency_ms": float(lat_sum / reqs) if reqs > 0 else 0.0,
            "http_max_latency_ms": float(lat_max),
            "http_error_rate": float(errs / reqs) if reqs > 0 else 0.0,
            "in_flight_requests": float(in_flight),
        }

    def get_all(self) -> dict:
        with self._lock:
            snapshot = dict(self._data)
            in_flight = self._in_flight_http
        uptime = int(time.time() - snapshot["uptime_start"])
        total  = max(snapshot["requests_total"], 1)
        return {**snapshot, "uptime_seconds": uptime,
                "in_flight_http": in_flight,
                "block_rate_pct": round(snapshot["requests_blocked"]/total*100, 2),
                "avg_latency_ms": round(snapshot["total_latency_ms"]/total, 1)}

metrics = MetricsStore()
