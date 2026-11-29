"""Small, dependency-free guard against repeated agent tool-call cycles."""
from __future__ import annotations

import hashlib
import json


class ExecutionLoopGuard:
    """Detect repeated tool calls with identical inputs within one agent run."""

    def __init__(self, repeat_window: int = 4) -> None:
        self.repeat_window = max(2, repeat_window)
        self._recent: list[str] = []

    def is_repeat(self, tool_name: str, tool_input: dict) -> bool:
        fingerprint = hashlib.sha256(
            json.dumps([tool_name, tool_input], sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        if fingerprint in self._recent[-self.repeat_window:]:
            return True
        self._recent.append(fingerprint)
        self._recent = self._recent[-self.repeat_window:]
        return False
