"""Translate proposed tool calls into grounded DecisionEngine candidates."""
from __future__ import annotations

import re
from typing import Mapping, Sequence


def build_tool_candidates(
    task: str,
    options: Sequence[Mapping],
    tool_specs: Mapping,
    tool_stats: Mapping | None = None,
) -> list[dict]:
    """Build candidates using tool metadata and observed latency, never model scores."""
    task_words = set(re.findall(r"[a-z0-9_]+", task.lower()))
    stats = tool_stats or {}
    candidates = []
    for index, option in enumerate(options):
        name = str(option.get("tool", "")).strip().lower()
        tool_input = option.get("input", {})
        spec = tool_specs.get(name)
        if spec is None or not isinstance(tool_input, dict):
            continue
        description = str(spec.description)
        words = set(re.findall(r"[a-z0-9_]+", description.lower()))
        overlap = len(task_words & words)
        benefit = min(1.0, overlap / max(1, min(len(task_words), 8)))
        permission = getattr(spec.permission, "value", str(spec.permission))
        risk = {"safe": 0.10, "confirm": 0.55, "restricted": 0.95}.get(permission, 0.75)
        record = stats.get(name, {})
        calls = int(record.get("calls", 0) or 0)
        average_ms = (float(record.get("ms_total", 0)) / calls) if calls else None
        cost = min(1.0, average_ms / 10000.0) if average_ms is not None else 0.5
        if name in {"calculate", "read_file", "list_files"} and not calls:
            cost = 0.1
        reversibility = 0.4 if name == "write_file" else 1.0 if permission == "safe" else 0.5
        candidates.append({
            "id": f"{name}:{index}",
            "description": description,
            "expected_benefit": round(benefit, 4),
            "cost": round(cost, 4),
            "risk": risk,
            "reversibility": reversibility,
            "tool": name,
            "input": dict(tool_input),
        })
    return candidates
