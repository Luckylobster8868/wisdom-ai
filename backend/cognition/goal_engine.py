"""
WISDOM — Goal Engine
======================
"Purpose gives direction to intelligence." — Anonymous

THE PROBLEM THIS SOLVES:
══════════════════════════
Every AI system today is purely REACTIVE.
User sends message → AI responds → interaction is over.
No memory of intent. No persistence of purpose. No direction.

WISDOM's Goal Engine changes this.

WISDOM now has PERSISTENT GOALS that span across interactions:
  - "Help this user learn Python effectively"
  - "Reduce knowledge gaps in science domain"
  - "Improve accuracy on math questions"

These goals are NOT hardcoded. They are:
  1. Inferred from conversation patterns
  2. Created from user-stated intentions
  3. Derived from WISDOM's self-model (where is it weak?)

GOAL TYPES:
════════════
  SESSION GOALS   — inferred for this conversation
    "User is debugging a Python error" → goal: resolve this specific bug
    Lifetime: current session only

  LEARNING GOALS  — created when knowledge gap detected
    "WISDOM has poor coverage of React" → goal: learn more about React
    Lifetime: until knowledge gap closes

  USER GOALS      — explicitly stated by user
    "Help me prepare for a Python interview"
    Lifetime: until user signals completion

  SYSTEM GOALS    — WISDOM's own improvement targets
    "Increase accuracy in math domain from 42% to 65%"
    Lifetime: ongoing

GOAL STRUCTURE:
════════════════
  Goal {
    goal_id:      unique identifier
    description:  human-readable purpose
    goal_type:    session | learning | user | system
    priority:     0.0-1.0 (higher = more important)
    progress:     0.0-1.0 (how complete)
    sub_goals:    list of smaller steps
    created_at:   timestamp
    expires_at:   when this goal becomes irrelevant
    context:      what triggered this goal
    status:       active | achieved | failed | expired
  }

SUB-GOAL GENERATION:
════════════════════
For complex goals, WISDOM generates sub-goals automatically:

  Goal: "Help user learn Python"
  Sub-goals:
    1. Assess user's current Python level (priority: 1.0)
    2. Identify specific areas of weakness (priority: 0.9)
    3. Provide structured explanations for weak areas (priority: 0.8)
    4. Give practice problems (priority: 0.7)
    5. Track progress across sessions (priority: 0.6)

GOAL TENSION SYSTEM:
══════════════════════
Multiple goals can conflict:
  Goal A: "Be thorough — explain everything"
  Goal B: "Be concise — user wants quick answers"

The tension system resolves conflicts by:
  1. Comparing priorities
  2. Checking user feedback signals
  3. Choosing the higher-priority goal when they conflict
  4. Adjusting both goals' influence proportionally

GOAL INFLUENCE ON RESPONSES:
══════════════════════════════
Active goals influence:
  - Response focus (what to emphasize)
  - Follow-up questions (what to ask)
  - Level of detail (beginner vs expert)
  - Proactive suggestions ("Based on your goal X, you might also want Y")

SAFETY:
════════
  Goals cannot override safety rules.
  Goals cannot push WISDOM to take unsafe actions.
  User can always override any goal.
  All goals are logged and visible in /health endpoint.

INTEGRATION:
═════════════
  GoalEngine.infer_goals() called at session start
  GoalEngine.update_goals() called after each interaction
  GoalEngine.get_active_context() injects into generation prompt
  GoalEngine.mark_progress() called by reflection engine
"""

from __future__ import annotations
import re

import json
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from monitoring.logger import get_logger, metrics

logger = get_logger("wisdom.goal_engine")

_GOAL_DIR   = Path("./data/goals")
_GOAL_DIR.mkdir(parents=True, exist_ok=True)
_GOALS_FILE = _GOAL_DIR / "active_goals.json"
_HIST_FILE  = _GOAL_DIR / "goal_history.jsonl"

# Goal types
SESSION  = "session"
LEARNING = "learning"
USER     = "user"
SYSTEM   = "system"

# Goal statuses
ACTIVE   = "active"
ACHIEVED = "achieved"
FAILED   = "failed"
EXPIRED  = "expired"

# Session goal TTL (seconds)
SESSION_GOAL_TTL = 3600    # 1 hour
LEARNING_GOAL_TTL= 86400 * 30  # 30 days


@dataclass
class SubGoal:
    """A step toward completing a larger goal."""
    description: str
    priority:    float
    completed:   bool = False


@dataclass
class Goal:
    """A persistent goal WISDOM is working toward."""
    goal_id:     str
    description: str
    goal_type:   str        # session | learning | user | system
    priority:    float      # 0.0-1.0
    progress:    float      # 0.0-1.0
    sub_goals:   list[SubGoal]
    context:     str        # what triggered this goal
    status:      str        # active | achieved | failed | expired
    created_at:  float      = field(default_factory=time.time)
    expires_at:  float      = field(default_factory=lambda: time.time() + SESSION_GOAL_TTL)
    updated_at:  float      = field(default_factory=time.time)
    domain:      str        = "general"

    @property
    def is_active(self) -> bool:
        return (self.status == ACTIVE and
                time.time() < self.expires_at)

    @property
    def completion_pct(self) -> str:
        return f"{self.progress:.0%}"

    def next_sub_goal(self) -> Optional[SubGoal]:
        """Get the highest-priority incomplete sub-goal."""
        incomplete = [sg for sg in self.sub_goals if not sg.completed]
        if not incomplete:
            return None
        return max(incomplete, key=lambda sg: sg.priority)


# ══════════════════════════════════════════════════════════════════════════════
# GOAL ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class GoalEngine:
    """
    WISDOM's persistent goal management system.

    Tracks what WISDOM is trying to achieve across interactions.
    Infers goals from conversation, creates sub-goals,
    measures progress, and injects goal context into responses.

    This is what takes WISDOM from reactive to purposeful.
    """

    def __init__(self, storage_dir: Optional[Path] = None) -> None:
        self._goals_file = (storage_dir or _GOAL_DIR) / "active_goals.json"
        self._history_file = (storage_dir or _GOAL_DIR) / "goal_history.jsonl"
        self._goals_file.parent.mkdir(parents=True, exist_ok=True)
        self._active_goals:   dict[str, Goal] = {}
        self._session_id:     str = ""
        self._total_goals:    int = 0
        self._achieved_goals: int = 0
        self._load()
        # Initialize system goals if none exist
        self._ensure_system_goals()
        logger.info(
            "GoalEngine initialized",
            extra={
                "active_goals":   len(self._active_goals),
                "total_goals":    self._total_goals,
                "achieved_goals": self._achieved_goals,
            }
        )

    # ── Main interface ─────────────────────────────────────────────────────────

    def infer_goals(
        self,
        message:      str,
        session_id:   str,
        domain:       str,
        self_model    = None,
    ) -> list[Goal]:
        """
        Infer session goals from the current message + context.
        Called at the start of each process() cycle.

        Returns list of newly created goals (existing ones carry over).
        """
        new_goals: list[Goal] = []
        self._session_id = session_id
        msg_lower = message.lower()

        # Expire stale session goals
        self._expire_stale()

        # Detect learning intent
        learning_keywords = {
            "learn", "understand", "teach", "explain", "how does",
            "how do", "tutorial", "beginner", "getting started",
            "introduction", "basics", "what is", "what are"
        }
        if any(kw in msg_lower for kw in learning_keywords):
            topic = self._extract_topic(message)
            if topic:
                goal_id = f"learn:{topic}:{session_id[:6]}"
                if goal_id not in self._active_goals:
                    goal = self._create_learning_goal(topic, domain, message)
                    self._active_goals[goal.goal_id] = goal
                    new_goals.append(goal)
                    self._total_goals += 1

        # Detect debugging/problem-solving intent
        debug_keywords = {"error", "bug", "fix", "broken", "wrong", "issue",
                          "problem", "doesn't work", "not working", "fails", "exception"}
        if any(kw in msg_lower for kw in debug_keywords):
            goal = self._create_debugging_goal(domain, message, session_id)
            self._active_goals[goal.goal_id] = goal
            new_goals.append(goal)
            self._total_goals += 1

        # Detect project/build intent
        build_keywords = {"build", "create", "make", "develop", "implement",
                          "project", "application", "app", "system", "tool"}
        if any(kw in msg_lower for kw in build_keywords):
            project = self._extract_project_name(message)
            goal = self._create_project_goal(project, domain, message, session_id)
            self._active_goals[goal.goal_id] = goal
            new_goals.append(goal)
            self._total_goals += 1

        # Create knowledge gap goals from self-model weak areas
        if self_model:
            weak_domains = [
                d for d, c in self_model._capabilities.items()
                if c.is_weak and not self._has_learning_goal_for(d)
            ]
            for weak_domain in weak_domains[:2]:   # Max 2 at a time
                goal = self._create_gap_goal(weak_domain)
                self._active_goals[goal.goal_id] = goal
                new_goals.append(goal)
                self._total_goals += 1

        if new_goals:
            self._save()
        return new_goals

    def update_from_interaction(
        self,
        message:   str,
        response:  str,
        domain:    str,
        quality:   float,
        verified:  bool,
    ) -> None:
        """
        Update goal progress after each interaction.
        Goals that are progressing get their progress score updated.
        Completed goals are marked achieved.
        """
        for goal in list(self._active_goals.values()):
            if not goal.is_active:
                continue

            # Update progress based on quality and domain match
            if goal.domain == domain or goal.goal_type == SYSTEM:
                progress_delta = 0.0
                if quality >= 7.0 and verified:
                    progress_delta = 0.08
                elif quality >= 5.0:
                    progress_delta = 0.03
                else:
                    progress_delta = -0.02   # Low quality = setback

                goal.progress   = max(0.0, min(1.0, goal.progress + progress_delta))
                goal.updated_at = time.time()

                # Mark next sub-goal complete if quality was high
                if quality >= 7.0:
                    next_sg = goal.next_sub_goal()
                    if next_sg:
                        next_sg.completed = True

                # Check if goal is achieved
                if goal.progress >= 0.95:
                    goal.status = ACHIEVED
                    self._achieved_goals += 1
                    self._log_achieved(goal)
                    metrics.increment("goals_achieved")
                    logger.info(f"Goal achieved: {goal.description[:60]}")

        self._save()

    def get_active_context(self, domain: str) -> str:
        """
        Format active goal context for prompt injection.
        Only inject when relevant to current domain.
        """
        relevant_goals = [
            g for g in self._active_goals.values()
            if g.is_active and (
                domain in g.description.lower() or
                g.goal_type == SYSTEM or
                g.priority >= 0.8
            )
        ]

        if not relevant_goals:
            return ""

        # Sort by priority
        relevant_goals.sort(key=lambda g: -g.priority)

        lines = ["[ACTIVE GOALS]"]
        for goal in relevant_goals[:3]:   # Max 3 goals in context
            next_sg = goal.next_sub_goal()
            line    = f"  • {goal.description} ({goal.completion_pct} complete)"
            if next_sg:
                line += f" → Next: {next_sg.description}"
            lines.append(line)

        return "\n".join(lines)

    def get_stats(self) -> dict:
        active   = [g for g in self._active_goals.values() if g.is_active]
        by_type  = defaultdict(int)
        for g in active:
            by_type[g.goal_type] += 1
        return {
            "active_goals":   len(active),
            "total_created":  self._total_goals,
            "achieved":       self._achieved_goals,
            "by_type":        dict(by_type),
            "avg_progress":   round(
                sum(g.progress for g in active) / max(len(active), 1), 3),
        }

    # ── Goal creators ──────────────────────────────────────────────────────────

    def _create_learning_goal(
        self, topic: str, domain: str, trigger: str
    ) -> Goal:
        return Goal(
            goal_id     = f"learn:{topic}:{uuid.uuid4().hex[:6]}",
            description = f"Help user learn {topic}",
            goal_type   = USER,
            priority    = 0.85,
            progress    = 0.0,
            context     = trigger[:100],
            status      = ACTIVE,
            expires_at  = time.time() + LEARNING_GOAL_TTL,
            domain      = domain,
            sub_goals   = [
                SubGoal("Assess current knowledge level", 1.0),
                SubGoal(f"Explain {topic} core concepts clearly", 0.9),
                SubGoal("Provide concrete examples", 0.8),
                SubGoal("Check understanding with questions", 0.7),
                SubGoal("Build on understanding progressively", 0.6),
            ],
        )

    def _create_debugging_goal(
        self, domain: str, trigger: str, session_id: str
    ) -> Goal:
        return Goal(
            goal_id     = f"debug:{domain}:{session_id[:6]}",
            description = f"Resolve the {domain} issue the user is facing",
            goal_type   = SESSION,
            priority    = 0.90,
            progress    = 0.0,
            context     = trigger[:100],
            status      = ACTIVE,
            expires_at  = time.time() + SESSION_GOAL_TTL,
            domain      = domain,
            sub_goals   = [
                SubGoal("Identify the exact error or problem", 1.0),
                SubGoal("Diagnose root cause", 0.95),
                SubGoal("Provide working fix", 0.90),
                SubGoal("Explain why it failed and how to avoid recurrence", 0.70),
            ],
        )

    def _create_project_goal(
        self, project: str, domain: str, trigger: str, session_id: str
    ) -> Goal:
        return Goal(
            goal_id     = f"build:{project}:{session_id[:6]}",
            description = f"Help user build: {project}",
            goal_type   = SESSION,
            priority    = 0.80,
            progress    = 0.0,
            context     = trigger[:100],
            status      = ACTIVE,
            expires_at  = time.time() + SESSION_GOAL_TTL * 4,
            domain      = domain,
            sub_goals   = [
                SubGoal("Understand requirements clearly", 1.0),
                SubGoal("Design architecture and approach", 0.9),
                SubGoal("Guide implementation step by step", 0.8),
                SubGoal("Help debug and refine", 0.7),
                SubGoal("Review and improve final result", 0.6),
            ],
        )

    def _create_gap_goal(self, weak_domain: str) -> Goal:
        return Goal(
            goal_id     = f"gap:{weak_domain}:{uuid.uuid4().hex[:6]}",
            description = f"Improve knowledge depth in {weak_domain}",
            goal_type   = SYSTEM,
            priority    = 0.60,
            progress    = 0.0,
            context     = f"Self-model identified {weak_domain} as weak area",
            status      = ACTIVE,
            expires_at  = time.time() + LEARNING_GOAL_TTL,
            domain      = weak_domain,
            sub_goals   = [
                SubGoal(f"Gather more {weak_domain} facts from interactions", 0.9),
                SubGoal(f"Verify existing {weak_domain} facts via belief revision", 0.8),
                SubGoal(f"Build ontology coverage for {weak_domain}", 0.7),
            ],
        )

    def _ensure_system_goals(self) -> None:
        """Create persistent system goals if not already present."""
        system_goal_ids = [g.goal_id for g in self._active_goals.values()
                           if g.goal_type == SYSTEM and g.is_active]
        if not system_goal_ids:
            quality_goal = Goal(
                goal_id     = "system:improve_quality",
                description = "Continuously improve response quality and accuracy",
                goal_type   = SYSTEM,
                priority    = 0.70,
                progress    = 0.0,
                context     = "Core system goal",
                status      = ACTIVE,
                expires_at  = time.time() + 86400 * 365,   # 1 year
                sub_goals   = [
                    SubGoal("Maintain verification rate above 80%", 0.9),
                    SubGoal("Reduce uncertainty in known domains", 0.8),
                    SubGoal("Grow knowledge base daily", 0.7),
                    SubGoal("Improve prediction accuracy", 0.6),
                ],
            )
            self._active_goals[quality_goal.goal_id] = quality_goal
            self._total_goals += 1
            self._save()

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _extract_topic(self, message: str) -> Optional[str]:
        """Extract the main topic from a learning request."""
        patterns = [
            r'(?:learn|understand|study|explain)\s+(?:about\s+)?([A-Za-z][A-Za-z\s]{2,25})',
            r'(?:what\s+is|what\s+are)\s+([A-Za-z][A-Za-z\s]{2,20})',
            r'([A-Za-z][A-Za-z\s]{2,20})\s+(?:tutorial|guide|introduction)',
        ]
        for pattern in patterns:
            match = re.search(pattern, message, re.IGNORECASE)
            if match:
                topic = match.group(1).strip().lower()
                if len(topic) > 2:
                    return topic[:30].replace(" ", "_")
        return None

    def _extract_project_name(self, message: str) -> str:
        """Extract project description from message."""
        patterns = [
            r'(?:build|create|make|develop)\s+(?:a\s+|an\s+)?([A-Za-z][A-Za-z\s]{2,30})',
        ]
        for pattern in patterns:
            match = re.search(pattern, message, re.IGNORECASE)
            if match:
                return match.group(1).strip()[:30]
        return "project"

    def _has_learning_goal_for(self, domain: str) -> bool:
        return any(
            g.domain == domain and g.goal_type in (USER, SYSTEM)
            for g in self._active_goals.values()
            if g.is_active
        )

    def _expire_stale(self) -> None:
        now = time.time()
        for goal in list(self._active_goals.values()):
            if goal.status == ACTIVE and now > goal.expires_at:
                goal.status = EXPIRED
                self._log_achieved(goal, expired=True)

    def _log_achieved(self, goal: Goal, expired: bool = False) -> None:
        try:
            with open(self._history_file, "a") as f:
                f.write(json.dumps({
                    "ts":          time.time(),
                    "goal_id":     goal.goal_id,
                    "description": goal.description[:80],
                    "type":        goal.goal_type,
                    "status":      goal.status,
                    "progress":    goal.progress,
                    "duration":    time.time() - goal.created_at,
                }) + "\n")
        except OSError:
            pass

    def _save(self) -> None:
        try:
            # Only save active goals
            data = {
                "total_goals":    self._total_goals,
                "achieved_goals": self._achieved_goals,
                "goals": {
                    gid: {
                        "goal_id":     g.goal_id,
                        "description": g.description,
                        "goal_type":   g.goal_type,
                        "domain":      g.domain,
                        "priority":    g.priority,
                        "progress":    g.progress,
                        "context":     g.context,
                        "status":      g.status,
                        "created_at":  g.created_at,
                        "expires_at":  g.expires_at,
                        "updated_at":  g.updated_at,
                        "sub_goals": [
                            {"description": sg.description,
                             "priority": sg.priority,
                             "completed": sg.completed}
                            for sg in g.sub_goals
                        ],
                    }
                    for gid, g in self._active_goals.items()
                    if g.status == ACTIVE
                }
            }
            self._goals_file.write_text(json.dumps(data, indent=2))
        except OSError as e:
            logger.error(f"GoalEngine save failed: {e}")

    def _load(self) -> None:
        if not self._goals_file.exists():
            return
        try:
            data      = json.loads(self._goals_file.read_text())
            self._total_goals    = data.get("total_goals",    0)
            self._achieved_goals = data.get("achieved_goals", 0)
            for gid, gd in data.get("goals", {}).items():
                sub_goals = [
                    SubGoal(
                        description = sg["description"],
                        priority    = sg["priority"],
                        completed   = sg.get("completed", False),
                    )
                    for sg in gd.get("sub_goals", [])
                ]
                self._active_goals[gid] = Goal(
                    goal_id     = gd["goal_id"],
                    description = gd["description"],
                    goal_type   = gd["goal_type"],
                    priority    = gd["priority"],
                    progress    = gd["progress"],
                    context     = gd.get("context", ""),
                    status      = gd["status"],
                    created_at  = gd.get("created_at", time.time()),
                    expires_at  = gd.get("expires_at",  time.time() + SESSION_GOAL_TTL),
                    updated_at  = gd.get("updated_at",  time.time()),
                    domain      = gd.get("domain", "general"),
                    sub_goals   = sub_goals,
                )
            active_count = sum(1 for g in self._active_goals.values() if g.is_active)
            logger.info(f"GoalEngine loaded: {active_count} active goals")
        except (json.JSONDecodeError, KeyError, OSError) as e:
            logger.warning(f"GoalEngine load failed (fresh start): {e}")
