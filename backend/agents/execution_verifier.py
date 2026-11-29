"""Deterministic post-execution checks for agent tools.

Verification is deliberately separate from execution: a tool returning success
is not treated as proof that its intended effect actually occurred.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


class ExecutionVerifier:
    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace).resolve()

    def verify(self, tool_name: str, tool_input: dict, result: Any) -> dict:
        if not result.success:
            return {"status": "failed", "verified": False,
                    "reason": result.error or "Tool execution reported failure."}

        try:
            if tool_name == "write_file":
                target = self._path(tool_input.get("filepath", ""))
                if not target.is_file():
                    raise OSError("Target file does not exist after write.")
                expected = str(tool_input.get("content", ""))
                actual = target.read_text(encoding="utf-8")
                if actual != expected:
                    raise OSError("Written file content does not match requested content.")
                return {"status": "verified", "verified": True,
                        "reason": "File exists and its contents match the requested text."}

            if tool_name == "read_file":
                target = self._path(tool_input.get("filepath", ""))
                if not target.is_file():
                    raise OSError("Read target no longer exists.")
                return {"status": "verified", "verified": True,
                        "reason": "Read target exists in the agent workspace."}

            if tool_name == "list_files":
                directory = str(tool_input.get("directory", "") or "")
                target = self._path(directory) if directory else self.workspace
                if not target.is_dir():
                    raise OSError("Listed directory does not exist.")
                return {"status": "verified", "verified": True,
                        "reason": "Target directory exists and was enumerated."}

            if tool_name in {"web_search", "fetch_url", "calculate"}:
                if not str(result.output).strip():
                    raise OSError("Tool returned success but produced no usable output.")
                return {"status": "verified", "verified": True,
                        "reason": "Tool returned non-empty output."}

            return {"status": "unverified", "verified": False,
                    "reason": "No deterministic verifier is defined for this tool."}
        except (OSError, ValueError) as exc:
            return {"status": "failed", "verified": False, "reason": str(exc)}

    def _path(self, value: str) -> Path:
        if not value:
            raise ValueError("A workspace path is required for verification.")
        path = Path(value)
        if not path.is_absolute():
            path = self.workspace / path
        resolved = path.resolve()
        if resolved != self.workspace and self.workspace not in resolved.parents:
            raise ValueError("Verification target is outside the agent workspace.")
        return resolved
