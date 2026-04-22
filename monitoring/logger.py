"""SENTIENT AI v2 — Structured Logging & Monitoring"""
import sys, json, time, logging, traceback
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
        self._data = {
            "requests_total": 0, "requests_blocked": 0,
            "requests_successful": 0, "requests_failed": 0,
            "total_latency_ms": 0, "revisions_total": 0,
            "verifications_pass": 0, "verifications_fail": 0,
            "memory_stores": 0, "memory_retrievals": 0,
            "facts_learned_total": 0, "interactions_learned_from": 0,
            "uptime_start": time.time(),
        }

    def increment(self, key: str, amount=1):
        self._data[key] = self._data.get(key, 0) + amount

    def get_all(self) -> dict:
        uptime = int(time.time() - self._data["uptime_start"])
        total  = max(self._data["requests_total"], 1)
        return {**self._data, "uptime_seconds": uptime,
                "block_rate_pct": round(self._data["requests_blocked"]/total*100, 2),
                "avg_latency_ms": round(self._data["total_latency_ms"]/total, 1)}

metrics = MetricsStore()
