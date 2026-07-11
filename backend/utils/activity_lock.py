"""
Shared "is a live user request in flight" signal.

Why this exists: auto_learner.py runs on its own background thread and makes
its own API calls (Groq/Gemini/OpenRouter) to build training data. Those
calls share the exact same rate-limited free-tier quota as live user
requests. Confirmed in production logs: an auto-learning cycle kicked off
in the middle of an active code-generation request, competing for the same
already-scarce Gemini/OpenRouter quota that the user's request needed.

This is a lightweight, dependency-free way for orchestrator.py to say
"a real user is waiting right now" and for auto_learner.py to check that
before burning shared quota on non-urgent background work.
"""

import threading
import time

_active_requests = 0
_lock = threading.Lock()


def mark_request_start() -> None:
    """Call when a live user request begins handling."""
    global _active_requests
    with _lock:
        _active_requests += 1


def mark_request_end() -> None:
    """Call when a live user request finishes (success or failure)."""
    global _active_requests
    with _lock:
        _active_requests = max(0, _active_requests - 1)


def is_busy() -> bool:
    """True if at least one live user request is currently being handled."""
    with _lock:
        return _active_requests > 0


def wait_until_idle(max_wait_seconds: float = 120.0, poll_seconds: float = 5.0) -> bool:
    """
    Block (in the calling background thread only) until no live requests are
    in flight, or until max_wait_seconds elapses. Returns True if it became
    idle, False if it timed out and gave up waiting.
    """
    waited = 0.0
    while is_busy() and waited < max_wait_seconds:
        time.sleep(poll_seconds)
        waited += poll_seconds
    return not is_busy()
