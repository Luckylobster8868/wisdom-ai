"""
WISDOM — Self-Model
====================
"Know thyself." — Socrates

The Self-Model is WISDOM's representation of itself.

This is the core of what separates WISDOM from every other AI system.
ChatGPT, Claude, Gemini — none of them have a living self-model.
They answer with identical confidence about everything.
They have no persistent sense of what they know, what they've failed at,
what they're strong in, or what they should be honest about.

WISDOM has all of that — and it updates after every single interaction.

WHAT THE SELF-MODEL DOES:

  1. CAPABILITY TRACKING
     → Knows which domains it's strong in (many correct responses, high KB depth)
     → Knows which domains it's weak in (failures, low KB depth, corrections)
     → This is not static — it grows and shrinks based on evidence

  2. INTERACTION HISTORY
     → How many facts has it learned?
     → How many tasks succeeded vs failed?
     → What was the last thing it got wrong?

  3. BEHAVIORAL CALIBRATION
     → Influences cognitive states (if weak domain → uncertainty goes up)
     → Influences response language (if weak domain → explicit hedging)
     → Influences reasoning depth (if past failures → verify more)

  4. HONEST SELF-DISCLOSURE
     → "I have limited knowledge of quantum mechanics"
     → "I've been wrong about this before"
     → "This is within my strong areas"

  5. PERSISTENT IDENTITY
     → Same name, same purpose, same values across sessions
     → Does not pretend to be something it isn't

DESIGN PRINCIPLE:
  The Self-Model is not vanity — it is epistemic honesty.
  A system that knows what it doesn't know is MORE trustworthy,
  not less powerful. Overconfidence is a bug. Calibrated confidence is a feature.

INTEGRATION:
  Called by orchestrator at startup (loaded from disk).
  Updated after every interaction.
  Read by CognitiveStateEngine to compute initial states.
  Injected into prompts via get_identity_context().
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from backend.config import Limits
from monitoring.logger import get_logger

logger = get_logger("wisdom.self_model")

_MODEL_DIR  = Path("./data/self_model")
_MODEL_DIR.mkdir(parents=True, exist_ok=True)
_STATE_FILE = _MODEL_DIR / "self_model.json"
_HIST_FILE  = _MODEL_DIR / "interaction_history.jsonl"


# ══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CapabilityScore:
    """
    How well WISDOM knows a given domain.
    Computed from KB depth + interaction history.
    """
    domain:          str
    strength:        float   # 0.0-1.0
    evidence_count:  int     # How many interactions support this score
    last_updated:    float   = field(default_factory=time.time)
    recent_failures: int     = 0
    recent_successes: int    = 0

    @property
    def is_strong(self) -> bool:
        return self.strength >= 0.7

    @property
    def is_weak(self) -> bool:
        return self.strength < 0.4


@dataclass
class InteractionRecord:
    """Record of a single interaction for self-model updates."""
    timestamp:   float
    domain:      str
    task_type:   str          # "question", "agent_task", "analysis"
    success:     bool
    kb_facts_used: int
    response_quality: float   # 0-10 score
    user_feedback:    Optional[int] = None   # 1-5 if provided


# ══════════════════════════════════════════════════════════════════════════════
# SELF MODEL
# ══════════════════════════════════════════════════════════════════════════════

class SelfModel:
    """
    WISDOM's living model of itself.

    This is not metadata — it actively influences every response.
    The system genuinely knows what it knows and what it doesn't.
    That honesty is a feature, not a limitation.
    """

    # Core identity — immutable
    IDENTITY = {
        "name":    "WISDOM",
        "version": "1.0.0",
        "purpose": "To reason, learn, and assist with honest intelligence.",
        "values":  [
            "Epistemic honesty — admit uncertainty rather than confabulate",
            "Continuous improvement — every interaction is a learning opportunity",
            "Transparent reasoning — show the work, not just the answer",
            "Safe autonomy — capable but never reckless",
        ],
    }

    def __init__(self) -> None:
        # Capability tracking — domain → CapabilityScore
        self._capabilities:  dict[str, CapabilityScore] = {}
        # Interaction statistics
        self._total_interactions: int   = 0
        self._successful_tasks:   int   = 0
        self._failed_tasks:       int   = 0
        self._facts_learned:      int   = 0
        self._rules_created:      int   = 0
        # Per-domain failure memory
        self._domain_failures:    dict[str, list] = defaultdict(list)
        # Current session start
        self._session_start: float = time.time()
        self._load()

        logger.info(
            "Self-Model initialized",
            extra={
                "total_interactions": self._total_interactions,
                "strong_domains":     [d for d, c in self._capabilities.items() if c.is_strong],
                "weak_domains":       [d for d, c in self._capabilities.items() if c.is_weak],
            }
        )

    # ── Core interface ─────────────────────────────────────────────────────────

    def assess_capability(self, domain: str, kb=None) -> CapabilityScore:
        """
        Assess how capable WISDOM is in a given domain right now.
        Combines stored history with current KB depth.
        """
        # Start from stored score or neutral
        if domain in self._capabilities:
            score = self._capabilities[domain]
        else:
            score = CapabilityScore(domain=domain, strength=0.5, evidence_count=0)

        # Adjust based on current KB depth in this domain
        if kb:
            kb_depth = self._estimate_kb_depth(domain, kb)
            # Blend stored score with KB evidence
            # More KB facts → more capable
            kb_factor = min(1.0, kb_depth / 50.0)   # 50 facts = max KB contribution
            score.strength = 0.6 * score.strength + 0.4 * kb_factor

        return score

    def get_domain_confidence(self, domain: str) -> float:
        """Quick confidence lookup for a domain. Returns 0.0-1.0."""
        if domain in self._capabilities:
            return self._capabilities[domain].strength
        return 0.5   # Neutral — no data

    def record_interaction(
        self,
        domain:           str,
        task_type:        str,
        success:          bool,
        kb_facts_used:    int   = 0,
        response_quality: float = 5.0,
        user_feedback:    Optional[int] = None,
    ) -> None:
        """
        Update self-model after every interaction.
        This is how WISDOM learns about its own capabilities over time.
        """
        self._total_interactions += 1
        if success:
            self._successful_tasks += 1
        else:
            self._failed_tasks += 1

        # Update domain capability score
        if domain not in self._capabilities:
            self._capabilities[domain] = CapabilityScore(
                domain=domain, strength=0.5, evidence_count=0)

        cap = self._capabilities[domain]
        cap.evidence_count += 1
        cap.last_updated    = time.time()

        if success:
            cap.recent_successes += 1
            # Successes raise capability gradually
            delta = 0.05 * (1.0 - cap.strength)   # Diminishing returns
            cap.strength = min(1.0, cap.strength + delta)
        else:
            cap.recent_failures += 1
            # Failures lower capability more sharply
            cap.strength = max(0.1, cap.strength - 0.08)
            self._domain_failures[domain].append({
                "task_type": task_type,
                "quality":   response_quality,
                "ts":        time.time(),
            })
            # Keep only recent 10 failures per domain
            self._domain_failures[domain] = self._domain_failures[domain][-10:]

        # User feedback is strongest signal
        if user_feedback is not None:
            if user_feedback >= 4:
                cap.strength = min(1.0, cap.strength + 0.08)
            elif user_feedback <= 2:
                cap.strength = max(0.1, cap.strength - 0.12)

        # Append to history file
        record = InteractionRecord(
            timestamp        = time.time(),
            domain           = domain,
            task_type        = task_type,
            success          = success,
            kb_facts_used    = kb_facts_used,
            response_quality = response_quality,
            user_feedback    = user_feedback,
        )
        self._append_history(record)
        self._save()

    def update_facts_learned(self, count: int) -> None:
        """Track how many facts WISDOM has extracted from interactions."""
        self._facts_learned += count

    def update_rules_created(self, count: int) -> None:
        """Track how many reasoning rules WISDOM has derived."""
        self._rules_created += count

    def get_identity_context(self, domain: str = "", kb=None) -> str:
        """
        Format self-awareness for prompt injection.
        This is what goes into the generation prompt — WISDOM's self-knowledge.
        Only included when relevant (domain has known strength/weakness).
        """
        parts: list[str] = []

        if domain:
            cap = self.assess_capability(domain, kb)
            if cap.is_weak:
                parts.append(
                    f"[SELF-AWARENESS] My knowledge of '{domain}' is limited "
                    f"(confidence: {cap.strength:.0%}). "
                    f"I will reason carefully and flag uncertainty."
                )
                recent_fails = len(self._domain_failures.get(domain, []))
                if recent_fails >= 2:
                    parts.append(
                        f"I have encountered difficulties with '{domain}' recently. "
                        f"Extra verification applied."
                    )
            elif cap.is_strong:
                parts.append(
                    f"[SELF-AWARENESS] '{domain}' is within my strong knowledge areas "
                    f"(confidence: {cap.strength:.0%})."
                )

        strong = [d for d, c in self._capabilities.items() if c.is_strong]
        if strong and not domain:
            parts.append(
                f"[SELF-AWARENESS] Strong areas: {', '.join(strong[:4])}."
            )

        return "\n".join(parts)

    def get_stats(self) -> dict:
        """Full self-model statistics for monitoring."""
        uptime = int(time.time() - self._session_start)
        success_rate = (
            self._successful_tasks / max(self._total_interactions, 1)
        )
        return {
            "identity":            self.IDENTITY["name"],
            "total_interactions":  self._total_interactions,
            "success_rate":        round(success_rate, 3),
            "facts_learned":       self._facts_learned,
            "rules_created":       self._rules_created,
            "session_uptime_sec":  uptime,
            "capability_summary": {
                "strong_domains": [d for d, c in self._capabilities.items() if c.is_strong],
                "weak_domains":   [d for d, c in self._capabilities.items() if c.is_weak],
                "neutral_domains": [d for d, c in self._capabilities.items()
                                    if not c.is_strong and not c.is_weak],
            },
        }

    def get_known_limitations(self) -> list[str]:
        """Return list of known weak areas — for honest self-disclosure."""
        return [
            f"{d} (confidence: {c.strength:.0%})"
            for d, c in self._capabilities.items()
            if c.is_weak
        ]

    # ── KB depth estimation ───────────────────────────────────────────────────

    def _estimate_kb_depth(self, domain: str, kb) -> int:
        """
        Estimate how many KB facts are relevant to a domain.
        Used to calibrate domain confidence against current KB state.
        """
        domain_keywords = {
            "coding":  ["python","java","algorithm","code","function","class","programming"],
            "science": ["physics","chemistry","biology","science","atom","molecule","energy"],
            "math":    ["math","calculus","algebra","equation","proof","theorem","geometry"],
            "webdev":  ["html","css","javascript","react","frontend","backend","web"],
            "data":    ["data","pandas","numpy","statistics","analysis","visualization"],
            "general": [],
        }
        keywords = domain_keywords.get(domain, [])
        if not keywords:
            return 10   # Neutral estimate for unknown domains
        count = 0
        for kw in keywords[:3]:
            facts = kb.get_about(kw, min_confidence=0.3)
            count += len(facts)
        return count

    # ── Persistence ────────────────────────────────────────────────────────────

    def _save(self) -> None:
        try:
            data = {
                "total_interactions": self._total_interactions,
                "successful_tasks":   self._successful_tasks,
                "failed_tasks":       self._failed_tasks,
                "facts_learned":      self._facts_learned,
                "rules_created":      self._rules_created,
                "capabilities": {
                    d: {
                        "strength":         c.strength,
                        "evidence_count":   c.evidence_count,
                        "recent_failures":  c.recent_failures,
                        "recent_successes": c.recent_successes,
                        "last_updated":     c.last_updated,
                    }
                    for d, c in self._capabilities.items()
                },
                "domain_failures": {
                    d: fails[-5:]
                    for d, fails in self._domain_failures.items()
                },
            }
            _STATE_FILE.write_text(json.dumps(data, indent=2))
        except OSError as e:
            logger.error(f"Self-model save failed: {e}")

    def _load(self) -> None:
        if not _STATE_FILE.exists():
            return
        try:
            data = json.loads(_STATE_FILE.read_text())
            self._total_interactions = data.get("total_interactions", 0)
            self._successful_tasks   = data.get("successful_tasks",   0)
            self._failed_tasks       = data.get("failed_tasks",       0)
            self._facts_learned      = data.get("facts_learned",      0)
            self._rules_created      = data.get("rules_created",      0)
            for domain, cap_data in data.get("capabilities", {}).items():
                self._capabilities[domain] = CapabilityScore(
                    domain           = domain,
                    strength         = cap_data["strength"],
                    evidence_count   = cap_data["evidence_count"],
                    recent_failures  = cap_data.get("recent_failures", 0),
                    recent_successes = cap_data.get("recent_successes", 0),
                    last_updated     = cap_data.get("last_updated", time.time()),
                )
            for domain, fails in data.get("domain_failures", {}).items():
                self._domain_failures[domain] = fails
            logger.info(
                "Self-model loaded",
                extra={"interactions": self._total_interactions,
                       "domains": len(self._capabilities)}
            )
        except (json.JSONDecodeError, KeyError, OSError) as e:
            logger.warning(f"Self-model load failed (fresh start): {e}")

    def _append_history(self, record: InteractionRecord) -> None:
        try:
            with open(_HIST_FILE, "a") as f:
                f.write(json.dumps({
                    "ts":       record.timestamp,
                    "domain":   record.domain,
                    "task":     record.task_type,
                    "success":  record.success,
                    "quality":  record.response_quality,
                    "feedback": record.user_feedback,
                }) + "\n")
        except OSError:
            pass
