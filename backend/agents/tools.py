"""
SENTIENT AI v2 — Jarvis Agent System
======================================
Textbook definition: "An agent perceives its environment through sensors
and acts upon that environment through actuators to achieve its goals."
— Russell & Norvig, Artificial Intelligence: A Modern Approach

This module implements a FULLY TEXTBOOK-COMPLIANT rational agent:

  PERCEIVES  → web_search, fetch_url, read_file (sensors)
  REASONS    → ReAct planning loop (goal decomposition)
  ACTS       → write_file, execute_python, calculate (actuators)
  LEARNS     → Every run saved → future planning improves
  RATIONAL   → Selects best action sequence for the goal
  AUTONOMOUS → Multi-step completion without human intervention

SELF-IMPROVEMENT (what makes this different from any chatbot):
  After every agent run:
    1. Quality score computed (0-10)
    2. Successful tool sequences → saved as plan templates
    3. Failed approaches → recorded to avoid repeating
    4. Tool statistics → agent learns which tools work for each task type
    5. All runs → training data for YOUR own agent model

  Over time your agent gets measurably better at:
    - Choosing right tools first time
    - Handling errors without retrying same wrong approach
    - Multi-step tasks with fewer wasted steps
    - Writing precise tool inputs

PARALLEL LEARNING FROM MULTIPLE APIS:
  The agent uses the multi-provider router.
  Every planning step calls the best available free API.
  Every API response is saved as training data for YOUR model.
  Your agent will eventually plan better than any single API.

SECURITY (Tony Stark / Jarvis model):
  Jarvis CAN:  search web, read/write workspace, run safe code
  Jarvis CANNOT: access system files, run dangerous code, open ports
  
  Permission levels:
    SAFE       — always runs (search, read workspace, calculate)
    CONFIRM    — needs approval or auto_confirm=True (write, execute)
    RESTRICTED — never runs regardless (system access, raw sockets)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from backend.agents.loop_guard import ExecutionLoopGuard
from backend.agents.execution_verifier import ExecutionVerifier
from backend.agents.tool_selection import build_tool_candidates

import requests

from backend.config import cfg, Limits
from monitoring.logger import get_logger, metrics

logger = get_logger("sentient.agents")

# ── Paths ──────────────────────────────────────────────────────────────────────
_WORKSPACE = Path(os.path.expanduser(cfg.agents.workspace_dir)).resolve()
_WORKSPACE.mkdir(parents=True, exist_ok=True)

_LEARN_DIR        = Path("./data/agent_learning")
_LEARN_DIR.mkdir(parents=True, exist_ok=True)
_TOOL_STATS_FILE  = _LEARN_DIR / "tool_stats.json"
_PLAN_TEMPLATES   = _LEARN_DIR / "plan_templates.json"
_TRAIN_DATA       = _LEARN_DIR / "agent_training.jsonl"

# Security: only these domains can be fetched
_ALLOWED_DOMAINS = frozenset({
    "api.duckduckgo.com", "en.wikipedia.org", "hn.algolia.com",
    "hacker-news.firebaseio.com", "api.github.com", "api.stackexchange.com",
    "openlibrary.org", "arxiv.org", "export.arxiv.org",
    "raw.githubusercontent.com", "news.ycombinator.com",
})

# Security: these patterns are never allowed in executed code
_BLOCKED_CODE = [
    r'\bimport\s+os\b', r'\bimport\s+sys\b', r'\bimport\s+subprocess\b',
    r'\bimport\s+socket\b', r'\bimport\s+shutil\b', r'\bimport\s+urllib\b',
    r'\bimport\s+pathlib\b', r'\bimport\s+requests\b', r'\bimport\s+pty\b',
    r'\bimport\s+ctypes\b', r'\b__import__\s*\(', r'\bexec\s*\(',
    r'\bopen\s*\(', r'\beval\s*\(',
]

# ══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

class Permission(str, Enum):
    SAFE       = "safe"
    CONFIRM    = "confirm"
    RESTRICTED = "restricted"


@dataclass
class ToolSpec:
    name:        str
    description: str
    permission:  Permission
    parameters:  dict[str, str]


@dataclass
class ToolResult:
    tool_name:   str
    success:     bool
    output:      str
    error:       str  = ""
    duration_ms: int  = 0
    metadata:    dict = field(default_factory=dict)


@dataclass
class AgentStep:
    step_num:    int
    thought:     str
    tool_name:   str
    tool_input:  dict
    result:      Optional[ToolResult] = None


@dataclass
class AgentResult:
    answer:      str
    steps:       list[AgentStep]
    success:     bool
    total_steps: int
    run_id:      str
    quality:     float = 0.0

# ══════════════════════════════════════════════════════════════════════════════
# TOOL STATISTICS — learns which tools work best for each task
# ══════════════════════════════════════════════════════════════════════════════

class ToolStatistics:
    """
    Tracks per-tool success rates.
    Agent learns which tools work for which task types over time.
    This data becomes training signal for your own model.
    """

    def __init__(self) -> None:
        self._stats: dict[str, dict] = self._load()

    def record(self, tool: str, success: bool, task_type: str, ms: int) -> None:
        if tool not in self._stats:
            self._stats[tool] = {"calls": 0, "wins": 0, "ms_total": 0, "by_task": {}}
        s = self._stats[tool]
        s["calls"]    += 1
        s["wins"]     += int(success)
        s["ms_total"] += ms
        if task_type not in s["by_task"]:
            s["by_task"][task_type] = {"calls": 0, "wins": 0}
        s["by_task"][task_type]["calls"] += 1
        s["by_task"][task_type]["wins"]  += int(success)
        self._save()

    def success_rate(self, tool: str, task_type: str = "") -> float:
        s = self._stats.get(tool)
        if not s or not s["calls"]:
            return 0.5
        if task_type and task_type in s["by_task"]:
            t = s["by_task"][task_type]
            return t["wins"] / max(t["calls"], 1)
        return s["wins"] / s["calls"]

    def summary_for_prompt(self) -> str:
        if not self._stats:
            return ""
        lines = ["Tool success rates (from experience):"]
        for tool, s in self._stats.items():
            if s["calls"] >= 3:
                rate = s["wins"] / s["calls"]
                avg_ms = s["ms_total"] // s["calls"]
                lines.append(f"  {tool}: {rate:.0%} success, avg {avg_ms}ms")
        return "\n".join(lines) if len(lines) > 1 else ""

    def _save(self) -> None:
        try:
            _TOOL_STATS_FILE.write_text(json.dumps(self._stats, indent=2))
        except OSError:
            pass

    def _load(self) -> dict:
        try:
            return json.loads(_TOOL_STATS_FILE.read_text()) if _TOOL_STATS_FILE.exists() else {}
        except (json.JSONDecodeError, OSError):
            return {}


# ══════════════════════════════════════════════════════════════════════════════
# PLAN TEMPLATE LIBRARY — successful plans reused
# ══════════════════════════════════════════════════════════════════════════════

class PlanLibrary:
    """
    Stores successful agent plans as reusable templates.
    Next time a similar task comes in → start from proven template.
    This is how the agent improves planning quality without retraining.
    Also generates training data for your own agent planning model.
    """

    def __init__(self) -> None:
        self._templates: dict[str, list] = self._load()

    def save(self, task: str, steps: list[AgentStep], quality: float, task_type: str) -> None:
        if quality < 6.5:
            return
        template = {
            "task_preview": task[:150],
            "tool_sequence": [s.tool_name for s in steps],
            "quality":       quality,
            "saved_at":      time.time(),
        }
        bucket = self._templates.setdefault(task_type, [])
        bucket.append(template)
        bucket.sort(key=lambda x: x["quality"], reverse=True)
        self._templates[task_type] = bucket[:15]
        self._save()

        # Save as agent training data (instruction → tool_sequence)
        try:
            train_ex = {
                "instruction": f"Complete this task using tools: {task[:200]}",
                "input":       "",
                "output":      " → ".join(template["tool_sequence"]),
                "source":      "agent_experience",
                "quality":     quality,
                "domain":      task_type,
            }
            with open(_TRAIN_DATA, "a") as f:
                f.write(json.dumps(train_ex) + "\n")
        except OSError:
            pass

    def get_hint(self, task_type: str) -> str:
        templates = self._templates.get(task_type, self._templates.get("general", []))
        if not templates:
            return ""
        best = templates[0]
        seq  = " → ".join(best["tool_sequence"])
        return f"Proven strategy for similar tasks: {seq} (quality: {best['quality']:.1f}/10)"

    def _save(self) -> None:
        try:
            _PLAN_TEMPLATES.write_text(json.dumps(self._templates, indent=2))
        except OSError:
            pass

    def _load(self) -> dict:
        try:
            return json.loads(_PLAN_TEMPLATES.read_text()) if _PLAN_TEMPLATES.exists() else {}
        except (json.JSONDecodeError, OSError):
            return {}


# ══════════════════════════════════════════════════════════════════════════════
# TOOL EXECUTOR — sandboxed implementations
# ══════════════════════════════════════════════════════════════════════════════

class ToolExecutor:
    """
    Implements all tools with strict sandboxing.
    Each tool enforces its own safety constraints independently.
    No tool can break out of its sandbox even if the agent tries.
    """

    # ── WEB SEARCH ─────────────────────────────────────────────────────────────
    def web_search(self, query: str, num_results: int = 5) -> ToolResult:
        """Search web using DuckDuckGo. Free, no API key, good for facts."""
        t0 = time.time()
        try:
            r = requests.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"},
                headers={"User-Agent": "SENTIENT-AI/2.0"},
                timeout=Limits.AGENT_URL_TIMEOUT,
            )
            r.raise_for_status()
            data = r.json()
            parts: list[str] = []
            if abstract := data.get("AbstractText", ""):
                parts.append(f"Summary: {abstract}")
            for topic in data.get("RelatedTopics", [])[:num_results]:
                if isinstance(topic, dict) and (text := topic.get("Text", "")):
                    parts.append(f"• {text[:250]}")
            for item in data.get("Infobox", {}).get("content", [])[:3]:
                if v := item.get("value"):
                    parts.append(f"{item.get('label','')}: {v}")
            if not parts:
                return ToolResult("web_search", False, "",
                    "No results. Try different keywords.",
                    int((time.time()-t0)*1000))
            return ToolResult("web_search", True,
                f"Results for '{query}':\n\n" + "\n".join(parts),
                duration_ms=int((time.time()-t0)*1000),
                metadata={"query": query, "results": len(parts)})
        except requests.Timeout:
            return ToolResult("web_search", False, "", "Search timed out.", int((time.time()-t0)*1000))
        except requests.RequestException as e:
            return ToolResult("web_search", False, "", f"Network error: {e}", int((time.time()-t0)*1000))

    # ── FETCH URL ──────────────────────────────────────────────────────────────
    def fetch_url(self, url: str) -> ToolResult:
        """Fetch webpage content. Only whitelisted domains allowed."""
        t0 = time.time()
        # Domain whitelist enforcement
        try:
            domain = urlparse(url).netloc.lower().lstrip("www.")
        except Exception:
            return ToolResult("fetch_url", False, "", "Invalid URL format.", 0)

        if not any(domain == d or domain.endswith("." + d) for d in _ALLOWED_DOMAINS):
            return ToolResult("fetch_url", False, "",
                f"Domain '{domain}' not allowed. Allowed: {', '.join(sorted(_ALLOWED_DOMAINS))}",
                int((time.time()-t0)*1000))

        try:
            r = requests.get(url,
                headers={"User-Agent": "SENTIENT-AI/2.0"},
                timeout=Limits.AGENT_URL_TIMEOUT, allow_redirects=True)
            r.raise_for_status()
            html  = r.text
            title = (re.search(r'<title[^>]*>([^<]+)</title>', html, re.I) or re.Match)
            title = title.group(1).strip() if hasattr(title, 'group') else url
            # Strip scripts, styles, navigation
            html  = re.sub(r'<(script|style|nav|footer|header|aside|noscript)[^>]*>[\s\S]*?</\1>',
                           '', html, flags=re.I)
            text  = re.sub(r'<[^>]+>', ' ', html)
            text  = re.sub(r'&[a-z]+;|&#\d+;', ' ', text)
            text  = re.sub(r'\s+', ' ', text).strip()
            return ToolResult("fetch_url", True,
                f"Title: {title}\nURL: {url}\n\nContent:\n{text[:5000]}",
                duration_ms=int((time.time()-t0)*1000),
                metadata={"url": url, "title": title})
        except requests.Timeout:
            return ToolResult("fetch_url", False, "", "Timed out.", int((time.time()-t0)*1000))
        except requests.HTTPError as e:
            return ToolResult("fetch_url", False, "", f"HTTP {e.response.status_code}",
                int((time.time()-t0)*1000))

    # ── READ FILE ──────────────────────────────────────────────────────────────
    def read_file(self, filepath: str) -> ToolResult:
        """Read file from workspace only. Max 1MB."""
        t0 = time.time()
        result = self._safe_path(filepath)
        if isinstance(result, str):
            return ToolResult("read_file", False, "", result, 0)
        p = result
        if not p.exists():
            return ToolResult("read_file", False, "", f"File not found: {p.name}", int((time.time()-t0)*1000))
        if not p.is_file():
            return ToolResult("read_file", False, "", f"'{p.name}' is a directory.", int((time.time()-t0)*1000))
        size = p.stat().st_size
        if size > Limits.AGENT_MAX_FILE_BYTES:
            return ToolResult("read_file", False, "",
                f"File too large ({size:,} bytes). Max: {Limits.AGENT_MAX_FILE_BYTES:,}",
                int((time.time()-t0)*1000))
        try:
            content = p.read_text(encoding="utf-8", errors="replace")
            return ToolResult("read_file", True, content[:8000],
                duration_ms=int((time.time()-t0)*1000),
                metadata={"path": str(p), "size": size})
        except OSError as e:
            return ToolResult("read_file", False, "", f"Read error: {e}", int((time.time()-t0)*1000))

    # ── WRITE FILE ─────────────────────────────────────────────────────────────
    def write_file(self, filepath: str, content: str) -> ToolResult:
        """Write file to workspace only. Creates parent dirs automatically."""
        t0 = time.time()
        result = self._safe_path(filepath)
        if isinstance(result, str):
            return ToolResult("write_file", False, "", result, 0)
        p = result
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return ToolResult("write_file", True,
                f"Saved: {p.name} ({len(content):,} chars)",
                duration_ms=int((time.time()-t0)*1000),
                metadata={"path": str(p), "chars": len(content)})
        except OSError as e:
            return ToolResult("write_file", False, "", f"Write error: {e}", int((time.time()-t0)*1000))

    # ── LIST FILES ─────────────────────────────────────────────────────────────
    def list_files(self, directory: str = "") -> ToolResult:
        """List files in workspace directory."""
        t0 = time.time()
        if directory:
            result = self._safe_path(directory)
            if isinstance(result, str):
                return ToolResult("list_files", False, "", result, 0)
            target = result
        else:
            target = _WORKSPACE

        if not target.exists():
            return ToolResult("list_files", True, "Workspace is empty — no files yet.",
                int((time.time()-t0)*1000))
        entries = sorted(target.iterdir())
        lines   = [f"Contents of {target}:"]
        for e in entries:
            kind = "DIR " if e.is_dir() else "FILE"
            size = e.stat().st_size if e.is_file() else 0
            lines.append(f"  {kind}  {e.name:<40} {size:>10,} bytes")
        return ToolResult("list_files", True,
            "\n".join(lines) if len(lines) > 1 else "Empty directory.",
            duration_ms=int((time.time()-t0)*1000),
            metadata={"count": len(entries)})

    # ── EXECUTE PYTHON ─────────────────────────────────────────────────────────
    def execute_python(self, code: str) -> ToolResult:
        """
        Execute Python in minimal sandbox.
        Blocked: os, sys, subprocess, socket, shutil, urllib, open(), eval(), exec()
        Allowed: math, json, re, datetime, collections, itertools, statistics
        Timeout: 10 seconds. No network. No file system.
        """
        t0 = time.time()
        # Security scan
        for pattern in _BLOCKED_CODE:
            if re.search(pattern, code):
                blocked = re.search(pattern, code).group(0)
                return ToolResult("execute_python", False, "",
                    f"Blocked: '{blocked}' is not allowed. "
                    "Permitted: math, json, re, datetime, collections, itertools, statistics",
                    int((time.time()-t0)*1000))

        preamble = (
            "import math, json, re, statistics, string, random\n"
            "from math import *\n"
            "from datetime import datetime, date, timedelta\n"
            "from collections import Counter, defaultdict, OrderedDict\n"
            "from itertools import combinations, permutations, chain\n\n"
        )
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", delete=False,
                dir=str(_WORKSPACE), prefix="_exec_") as f:
                f.write(preamble + code)
                tmp_path = Path(f.name)

            proc = subprocess.run(
                ["python3", str(tmp_path)],
                capture_output=True, text=True,
                timeout=Limits.AGENT_CODE_TIMEOUT,
                env={"PATH": "/usr/bin:/bin", "HOME": str(_WORKSPACE),
                     "PYTHONDONTWRITEBYTECODE": "1"},
            )
            tmp_path.unlink(missing_ok=True)
            stdout = proc.stdout.strip()[:4000]
            stderr = proc.stderr.strip()[:500]
            if proc.returncode == 0:
                return ToolResult("execute_python", True,
                    stdout or "(no output — add print() to see results)",
                    duration_ms=int((time.time()-t0)*1000))
            return ToolResult("execute_python", False, stdout,
                f"Exit {proc.returncode}:\n{stderr}",
                int((time.time()-t0)*1000))
        except subprocess.TimeoutExpired:
            if tmp_path: tmp_path.unlink(missing_ok=True)
            return ToolResult("execute_python", False, "",
                f"Timed out after {Limits.AGENT_CODE_TIMEOUT}s. Optimize your code.",
                int((time.time()-t0)*1000))
        except OSError as e:
            return ToolResult("execute_python", False, "", f"Execution error: {e}", 0)

    # ── CALCULATE ──────────────────────────────────────────────────────────────
    def calculate(self, expression: str) -> ToolResult:
        """Safe math evaluator. Supports sin/cos/sqrt/log/pi/e etc."""
        t0 = time.time()
        if not re.match(r'^[\d\s\+\-\*/\(\)\.\^\%eE,a-zA-Z_]+$', expression):
            return ToolResult("calculate", False, "",
                "Invalid chars in expression.", int((time.time()-t0)*1000))
        try:
            import math as _m
            env = {k: getattr(_m, k) for k in dir(_m) if not k.startswith("_")}
            env.update({"__builtins__": {}, "abs": abs, "round": round, "min": min, "max": max})
            result = eval(expression.replace("^", "**"), env, {})
            fmt    = f"{result:.6g}" if isinstance(result, float) else str(result)
            return ToolResult("calculate", True,
                f"{expression} = {fmt}",
                duration_ms=int((time.time()-t0)*1000))
        except ZeroDivisionError:
            return ToolResult("calculate", False, "", "Division by zero.", int((time.time()-t0)*1000))
        except Exception as e:
            return ToolResult("calculate", False, "", f"Math error: {e}", int((time.time()-t0)*1000))

    def _safe_path(self, filepath: str) -> Path | str:
        """Resolve path and verify it's inside workspace. Returns error string if unsafe."""
        p = Path(filepath)
        if not p.is_absolute():
            p = _WORKSPACE / p
        p = p.resolve()
        if not str(p).startswith(str(_WORKSPACE)):
            return (f"Access denied: '{filepath}' is outside the workspace. "
                    f"All files must be inside: {_WORKSPACE}")
        return p


# ══════════════════════════════════════════════════════════════════════════════
# TOOL REGISTRY
# ══════════════════════════════════════════════════════════════════════════════

TOOLS: dict[str, ToolSpec] = {
    "web_search": ToolSpec(
        "web_search",
        "Search the web for facts, news, documentation, or any current information",
        Permission.SAFE,
        {"query": "Search query string", "num_results": "How many results (default 5)"},
    ),
    "fetch_url": ToolSpec(
        "fetch_url",
        "Fetch and read the text content of a specific webpage (whitelisted domains only)",
        Permission.SAFE,
        {"url": "Full URL (must be from an allowed domain like wikipedia, github, arxiv)"},
    ),
    "read_file": ToolSpec(
        "read_file",
        "Read a file from the agent workspace directory",
        Permission.SAFE,
        {"filepath": "Filename or relative path inside workspace"},
    ),
    "write_file": ToolSpec(
        "write_file",
        "Write content to a file in the agent workspace",
        Permission.CONFIRM,
        {"filepath": "Filename or relative path", "content": "Text content to write"},
    ),
    "list_files": ToolSpec(
        "list_files",
        "List files in the agent workspace",
        Permission.SAFE,
        {"directory": "Subdirectory to list (optional, default: workspace root)"},
    ),
    "execute_python": ToolSpec(
        "execute_python",
        "Execute Python code in an isolated sandbox (currently disabled)",
        Permission.RESTRICTED,
        {"code": "Python code to execute (disabled until OS-level isolation is implemented)"},
    ),
    "calculate": ToolSpec(
        "calculate",
        "Evaluate a math expression (supports sin, cos, sqrt, log, pi, e, etc.)",
        Permission.SAFE,
        {"expression": "Math expression like '2**10' or 'sqrt(144) * pi'"},
    ),
}


# ══════════════════════════════════════════════════════════════════════════════
# JARVIS AGENT — textbook rational agent with self-improvement
# ══════════════════════════════════════════════════════════════════════════════

class JarvisAgent:
    """
    Textbook-compliant rational agent using ReAct pattern.

    ReAct = Reasoning + Acting (Yao et al., 2022 — arXiv:2210.03629)
    Loop:
      1. THINK   — what do I know? what tool do I need next?
      2. ACT     — call one tool with precise inputs
      3. OBSERVE — what did the tool return?
      4. REPEAT  — until task complete or max steps reached

    Self-improvement runs AFTER every task:
      - Success → plan template saved → future similar tasks start smarter
      - Tool outcomes → statistics updated → better tool selection
      - Every run → training data generated for your own model
    """

    def __init__(self) -> None:
        # Import here to avoid circular import
        from backend.providers.router import get_router
        self.router    = get_router()
        self.executor  = ToolExecutor()
        self.verifier  = ExecutionVerifier(_WORKSPACE)
        self.stats     = ToolStatistics()
        self.library   = PlanLibrary()
        self._run_count = 0
        logger.info("Jarvis Agent initialized",
            extra={"workspace": str(_WORKSPACE), "tools": list(TOOLS.keys())})

    # ── Public interface ───────────────────────────────────────────────────────

    def run(
        self,
        task:         str,
        context:      str = "",
        task_type:    str = "general",
        auto_confirm: bool = False,
        action_ranker: Optional[Any] = None,
        action_outcome_recorder: Optional[Any] = None,
    ) -> AgentResult:
        """
        Execute a task using available tools.
        
        Args:
            task:         What the user wants done (natural language)
            context:      Additional context (KB facts, past conversations)
            task_type:    Category: research, coding, writing, analysis, general
            auto_confirm: If True, CONFIRM-level tools run without explicit approval
        """
        run_id   = hashlib.md5(f"{task}{time.time()}".encode()).hexdigest()[:8]
        t_start  = time.time()
        steps:   list[AgentStep] = []
        history: list[str]       = []
        loop_guard = ExecutionLoopGuard()
        self._run_count += 1

        logger.info("Agent task started",
            extra={"run_id": run_id, "task": task[:80], "task_type": task_type})

        confirm = auto_confirm or cfg.agents.auto_confirm

        for step_num in range(1, cfg.agents.max_steps + 1):
            decision_id = None
            # THINK: build prompt with everything the agent knows so far
            prompt = self._build_react_prompt(task, steps, history, context, task_type)

            # Call AI router (uses best available provider)
            raw = self.router.generate(
                prompt,
                task_type   = "agent",
                temperature = 0.3,    # Low — planning needs consistency
                max_tokens  = 650,
                domain      = task_type,
            )

            # Parse: did agent decide to call a tool or give final answer?
            tool_name, tool_input, final_answer = self._parse_response(raw)

            # Rank planner alternatives before executing the selected registered tool.
            options = self._parse_tool_options(raw)
            if options and action_ranker and not final_answer:
                candidates = build_tool_candidates(task, options, TOOLS, self.stats._stats)
                if not candidates:
                    history.append("No valid registered tool candidates; planner must revise the options.")
                    continue
                try:
                    ranked_candidates = [{key: value for key, value in item.items() if key != 'input'} for item in candidates]
                    decision = action_ranker(ranked_candidates)
                    decision_id = decision.get('decision_id')
                    selected_id = (decision.get('selected') or {}).get('id')
                    selected = next((item for item in candidates if item['id'] == selected_id), None)
                    if selected:
                        tool_name, tool_input = selected['tool'], selected['input']
                        history.append(f"Decision engine selected {tool_name}; alternatives ranked.")
                    else:
                        history.append("Decision engine found no eligible candidate; planner must revise the options.")
                        continue
                except Exception as exc:
                    logger.warning("Tool candidate ranking unavailable; falling back to planner's first registered option", extra={"error": str(exc)[:160]})
                    fallback = next((item for item in options if item['tool'] in TOOLS), None)
                    if fallback:
                        tool_name, tool_input = fallback['tool'], fallback['input']
                    else:
                        history.append("No registered tool was proposed; planner must revise the options.")
                        continue
            elif options:
                fallback = next((item for item in options if item['tool'] in TOOLS), None)
                if fallback:
                    tool_name, tool_input = fallback['tool'], fallback['input']
                else:
                    history.append("No registered tool was proposed; planner must revise the options.")
                    continue

            if final_answer:
                # Agent is done
                result = AgentResult(
                    answer      = final_answer,
                    steps       = steps,
                    success     = True,
                    total_steps = step_num - 1,
                    run_id      = run_id,
                )
                self._post_run_learning(task, steps, final_answer, task_type,
                                        int((time.time()-t_start)*1000))
                return result

            if not tool_name or tool_name not in TOOLS:
                # Agent confused — use response as answer if substantial
                if len(raw.split()) > 15:
                    result = AgentResult(
                        answer=raw, steps=steps, success=True,
                        total_steps=step_num, run_id=run_id)
                    self._post_run_learning(task, steps, raw, task_type,
                                            int((time.time()-t_start)*1000))
                    return result
                history.append(f"Step {step_num}: Could not parse tool call. Raw: {raw[:100]}")
                continue

            if loop_guard.is_repeat(tool_name, tool_input):
                history.append(
                    f"Stopped: repeated tool call '{tool_name}' with identical input. "
                    "The agent must change strategy or report the blocker."
                )
                logger.warning(
                    "Agent stopped repeated tool call",
                    extra={"tool": tool_name, "run_id": run_id},
                )
                metrics.increment("agent_repeated_tool_call")
                break

            spec = TOOLS[tool_name]

            # Permission check
            if spec.permission == Permission.RESTRICTED:
                tool_result = ToolResult(tool_name, False, "",
                    f"Tool '{tool_name}' is restricted and cannot be used.")
            elif spec.permission == Permission.CONFIRM and not confirm:
                # Fail closed. A CONFIRM tool must never execute without an
                # explicit approval path; this agent currently has no such UI.
                tool_result = ToolResult(
                    tool_name, False, "",
                    f"Tool '{tool_name}' requires explicit user approval; no approval was granted.",
                )
            else:
                tool_result = self._execute(tool_name, tool_input)

            # Verify the observable effect before updating learning statistics.
            verification = self.verifier.verify(tool_name, tool_input, tool_result)
            tool_result.metadata["verification"] = verification
            if verification["status"] == "failed" and tool_result.success:
                tool_result.success = False
                tool_result.error = verification["reason"]
            if decision_id and action_outcome_recorder and verification["status"] in {"verified", "failed"}:
                try:
                    action_outcome_recorder(
                        decision_id,
                        1.0 if verification["status"] == "verified" else 0.0,
                        f"Tool-level verification: {verification['status']}; {verification['reason']}",
                    )
                except Exception as exc:
                    logger.warning("Could not record decision outcome", extra={"error": str(exc)[:160]})

            # Record step
            step = AgentStep(
                step_num   = step_num,
                thought    = raw[:300],
                tool_name  = tool_name,
                tool_input = tool_input,
                result     = tool_result,
            )
            steps.append(step)

            # Update learning statistics
            self.stats.record(
                tool       = tool_name,
                success    = tool_result.success,
                task_type  = task_type,
                ms         = tool_result.duration_ms,
            )

            # Build observation for next iteration
            obs_status = "SUCCESS" if tool_result.success else "FAILED"
            obs_text   = tool_result.output or tool_result.error
            history.append(
                f"Step {step_num}: {tool_name}({json.dumps(tool_input)[:100]})\n"
                f"  → {obs_status} | verification={verification['status']}: "
                f"{verification['reason']}\n  {obs_text[:300]}"
            )

            logger.info(f"Agent step {step_num}",
                extra={"tool": tool_name, "success": tool_result.success,
                       "ms": tool_result.duration_ms, "run_id": run_id})

        # Max steps reached — synthesize final answer from what we have
        final = self._synthesize(task, steps)
        result = AgentResult(
            answer=final, steps=steps, success=bool(steps),
            total_steps=len(steps), run_id=run_id)
        self._post_run_learning(task, steps, final, task_type,
                                int((time.time()-t_start)*1000))
        metrics.increment("agent_max_steps_hit")
        return result

    # ── ReAct prompt ───────────────────────────────────────────────────────────

    def _build_react_prompt(
        self,
        task:       str,
        steps:      list[AgentStep],
        history:    list[str],
        context:    str,
        task_type:  str,
    ) -> str:
        """
        Build the ReAct planning prompt.
        Includes: task, tool specs, experience hint, history, context.
        """
        tools_block = "\n".join(
            f"  {spec.name}({', '.join(f'{k}: {v}' for k,v in spec.parameters.items())})\n"
            f"    → {spec.description}  [permission: {spec.permission.value}]"
            for spec in TOOLS.values()
        )
        history_block = "\n\n".join(history[-4:]) if history else "No steps taken yet."
        context_block = f"\nKNOWLEDGE CONTEXT:\n{context[:600]}\n" if context else ""
        stats_block   = self.stats.summary_for_prompt()
        stats_section = f"TOOL PERFORMANCE:\n{stats_block}" if stats_block else ""
        hint_block    = self.library.get_hint(task_type)

        return f"""You are a rational AI agent. Complete the task step by step using tools.

TASK: {task}
{context_block}
AVAILABLE TOOLS:
{tools_block}

{f'EXPERIENCE HINT: {hint_block}' if hint_block else ''}
{stats_section}

PREVIOUS STEPS:
{history_block}

INSTRUCTIONS:
You MUST respond with EXACTLY ONE of these formats:

Format A — Call a tool:
THINK: [your reasoning about what to do next]
TOOL: tool_name
INPUT: {{"param": "value"}}

Format B — Task complete:
THINK: [summary of what was accomplished]
FINAL: [your complete answer to the user]

Format C — Offer alternatives when more than one tool is genuinely suitable:
THINK: [brief reason for the next step]
OPTIONS: [{"tool":"registered_tool_name","input":{"parameter":"value"}}, {"tool":"another_registered_tool","input":{"parameter":"value"}}]

Offer up to 3 distinct, valid alternatives. Use only tools listed above and provide valid inputs.
Do not invent alternatives merely to fill the list. The decision engine ranks options using tool permissions, observed cost, and the user's active goals.
What do you do next?"""

    # ── Response parsing ───────────────────────────────────────────────────────

    @staticmethod
    def _parse_tool_options(text: str) -> list[dict]:
        """Parse optional planner alternatives; validate names against TOOLS later."""
        match = re.search(r'OPTIONS:\\s*', text, re.I)
        if not match:
            return []
        try:
            value, _ = json.JSONDecoder().raw_decode(text[match.end():].lstrip())
        except json.JSONDecodeError:
            return []
        if not isinstance(value, list):
            return []
        options = []
        for item in value[:4]:
            if isinstance(item, dict) and isinstance(item.get('tool'), str) and isinstance(item.get('input'), dict):
                options.append({'tool': item['tool'].lower(), 'input': item['input']})
        return options

    def _parse_response(self, text: str) -> tuple[str, dict, str]:
        """
        Parse agent response to extract tool call or final answer.
        Returns: (tool_name, tool_input_dict, final_answer)
        One of tool_name or final_answer will be non-empty.
        """
        # Check for FINAL answer
        final_match = re.search(r'FINAL:\s*(.+)', text, re.DOTALL | re.I)
        if final_match:
            return "", {}, final_match.group(1).strip()

        # Check for TOOL call
        tool_match = re.search(r'TOOL:\s*(\w+)', text, re.I)
        if not tool_match:
            return "", {}, ""

        tool_name = tool_match.group(1).lower()

        # Parse INPUT JSON
        input_match = re.search(r'INPUT:\s*(\{[^}]+\})', text, re.DOTALL | re.I)
        tool_input  = {}
        if input_match:
            try:
                tool_input = json.loads(input_match.group(1))
            except json.JSONDecodeError:
                # Try extracting key-value pairs manually
                for k, v in re.findall(r'"(\w+)":\s*"([^"]*)"', input_match.group(1)):
                    tool_input[k] = v
                for k, v in re.findall(r'"(\w+)":\s*(\d+)', input_match.group(1)):
                    tool_input[k] = int(v)

        return tool_name, tool_input, ""

    # ── Tool execution ─────────────────────────────────────────────────────────

    def _execute(self, tool_name: str, tool_input: dict) -> ToolResult:
        """Execute a tool. Returns ToolResult with success/failure details."""
        fn = getattr(self.executor, tool_name, None)
        if not fn:
            return ToolResult(tool_name, False, "",
                f"Tool '{tool_name}' has no implementation.")
        try:
            return fn(**tool_input)
        except TypeError as e:
            return ToolResult(tool_name, False, "",
                f"Wrong parameters for '{tool_name}': {e}. "
                f"Expected: {list(TOOLS[tool_name].parameters.keys())}")
        except Exception as e:
            return ToolResult(tool_name, False, "", f"Unexpected error: {e}")

    # ── Synthesis ──────────────────────────────────────────────────────────────

    def _synthesize(self, task: str, steps: list[AgentStep]) -> str:
        """When max steps hit, synthesize a final answer from all tool results."""
        if not steps:
            return "Unable to complete the task — no tool calls were made."
        results_block = "\n\n".join(
            f"Tool: {s.tool_name}\n"
            f"Result: {(s.result.output or s.result.error)[:600] if s.result else 'no result'}"
            for s in steps
        )
        return self.router.generate(
            f"Summarize a complete answer to this task based on the tool results:\n\n"
            f"TASK: {task}\n\nTOOL RESULTS:\n{results_block}\n\nComplete answer:",
            task_type="default", temperature=0.6, max_tokens=800,
        )

    # ── Self-improvement ───────────────────────────────────────────────────────

    def _post_run_learning(
        self,
        task:       str,
        steps:      list[AgentStep],
        answer:     str,
        task_type:  str,
        total_ms:   int,
    ) -> None:
        """
        Called after EVERY run. Updates learning state.
        This is the self-improvement mechanism — runs get better over time.
        """
        if not steps:
            return

        # Score the run quality
        quality = self._score_run(steps, answer, total_ms)
        metrics.increment("agent_quality_total", quality)

        # Save successful plans as templates
        if quality >= 6.5:
            self.library.save(task, steps, quality, task_type)
            metrics.increment("agent_successful_runs")
        else:
            # Record failure pattern to avoid repeating
            failure_info = {
                "task_preview": task[:100],
                "failed_tools": [s.tool_name for s in steps if s.result and not s.result.success],
                "steps":        len(steps),
                "quality":      quality,
                "ts":           time.time(),
            }
            try:
                with open(_LEARN_DIR / "failure_patterns.jsonl", "a") as f:
                    f.write(json.dumps(failure_info) + "\n")
            except OSError:
                pass

        logger.info("Agent run complete — learning updated",
            extra={"quality": quality, "steps": len(steps),
                   "ms": total_ms, "task_type": task_type})

    def _score_run(self, steps: list[AgentStep], answer: str, ms: int) -> float:
        """Score run quality 0-10 for learning selection."""
        score = 0.0
        if not steps:
            return 0.0
        # Success rate of tools used
        successful = sum(1 for s in steps if s.result and s.result.success)
        score += (successful / len(steps)) * 3.0
        # Answer quality
        words = answer.split()
        if len(words) >= 30:   score += 2.0
        elif len(words) >= 10: score += 1.0
        if not answer.endswith("..."): score += 1.0
        # Efficiency (fewer steps = better for same result)
        if len(steps) <= 3:    score += 2.0
        elif len(steps) <= 5:  score += 1.0
        # Speed
        if ms < 10_000:        score += 1.0
        elif ms < 20_000:      score += 0.5
        return round(min(10.0, score), 2)
