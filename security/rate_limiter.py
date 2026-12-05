"""SENTIENT AI v2 — Rate Limiter"""
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from threading import Lock
from backend.config import cfg
from monitoring.logger import get_logger

logger = get_logger("sentient.rate_limiter")

@dataclass
class UserBucket:
    minute_requests: deque = field(default_factory=deque)
    burst_requests:  deque = field(default_factory=deque)
    total_requests:  int   = 0
    total_blocked:   int   = 0
    last_seen:       float = field(default_factory=time.time)

class RateLimiter:
    BURST_WINDOW = 5
    MAX_BUCKETS = 4096

    def __init__(self):
        self.max_per_min = cfg.security.rpm
        self.window      = cfg.security.window_sec
        self.max_burst   = cfg.security.burst
        self._buckets: dict[str, UserBucket] = defaultdict(UserBucket)
        self._lock = Lock()

    def allow(self, user_id: str) -> bool:
        with self._lock:
            now    = time.time()
            if user_id not in self._buckets and len(self._buckets) >= self.MAX_BUCKETS:
                # Evict stale/oldest entries to bound memory under IP/caller churn
                cutoff = now - max(self.window, 300)
                stale = [k for k, v in self._buckets.items() if v.last_seen < cutoff]
                for k in stale[:512]:
                    del self._buckets[k]
                if len(self._buckets) >= self.MAX_BUCKETS:
                    oldest = sorted(self._buckets.items(), key=lambda kv: kv[1].last_seen)[:256]
                    for k, _ in oldest:
                        del self._buckets[k]
            b      = self._buckets[user_id]
            b.last_seen = now
            cutoff_m = now - self.window
            cutoff_b = now - self.BURST_WINDOW
            while b.minute_requests and b.minute_requests[0] < cutoff_m: b.minute_requests.popleft()
            while b.burst_requests  and b.burst_requests[0]  < cutoff_b: b.burst_requests.popleft()
            if len(b.burst_requests)   >= self.max_burst:   b.total_blocked += 1; return False
            if len(b.minute_requests)  >= self.max_per_min: b.total_blocked += 1; return False
            b.minute_requests.append(now)
            b.burst_requests.append(now)
            b.total_requests += 1
            return True

    def get_status(self, user_id: str) -> dict:
        with self._lock:
            now = time.time()
            b   = self._buckets.get(user_id)
            if not b: return {"requests_remaining": self.max_per_min}
            active = sum(1 for t in b.minute_requests if t >= now - self.window)
            return {"requests_used": active, "requests_remaining": max(0, self.max_per_min - active),
                    "total_requests": b.total_requests}
