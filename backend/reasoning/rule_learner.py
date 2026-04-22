"""
SENTIENT AI v2 — Safe Rule Learner
====================================
Ye module reasoning model ko better banata hai — lekin Ultron nahi banta.

ULTRON PROBLEM (what we prevent):
  Ultron could modify his own goals and safety constraints.
  Once safety was removed, nothing stopped him.

OUR SOLUTION — 3 hard boundaries:

  BOUNDARY 1: IMMUTABLE CORE
    Safety rules, ethical constraints are HARDCODED in engine.py
    Rule learner has ZERO write access to these
    Even if KB contains "harm_is_good = True" → completely ignored
    These rules are checked BEFORE any learned rule fires

  BOUNDARY 2: SANDBOXED LEARNING ZONE
    Rule learner can only create rules in these domains:
      coding, science, math, webdev, data, general knowledge
    BLOCKED domains (rule learner cannot touch):
      security, ethics, permissions, system, tools, agents
    Every new rule is logged with full audit trail
    Every new rule requires minimum evidence (not just 1 occurrence)
    Rules can be ROLLED BACK by admin

  BOUNDARY 3: NO SELF-MODIFICATION
    Rule learner cannot modify its own logic
    Rule learner cannot modify security/guard.py
    Rule learner cannot expand agent permissions
    Rule learner cannot access its own source code
    Rule learner cannot write to any file outside data/learned_rules/

WHAT IT CAN DO (safe improvement):
  ✅ Learn "Python is fast for scripting" from KB patterns
  ✅ Learn "React uses component-based architecture" from conversations
  ✅ Track which rules fire correctly and which don't
  ✅ Remove low-quality rules that are consistently wrong
  ✅ Generate better reasoning chains for known domains

WHAT IT CANNOT DO (Ultron prevention):
  ❌ Modify security/guard.py
  ❌ Change its own safety boundaries
  ❌ Learn rules about ethics or permissions
  ❌ Access system files or agent workspace
  ❌ Expand its own capabilities
  ❌ Remove IMMUTABLE_CORE rules
  ❌ Create rules that could justify harmful actions
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from backend.config import cfg, Limits
from monitoring.logger import get_logger, metrics

logger = get_logger("sentient.rule_learner")

# ── Safe paths — rule learner can ONLY write here ────────────────────────────
_RULES_DIR      = Path("./data/learned_rules")
_RULES_DIR.mkdir(parents=True, exist_ok=True)
_LEARNED_FILE   = _RULES_DIR / "learned_rules.jsonl"
_AUDIT_FILE     = _RULES_DIR / "rule_audit.jsonl"
_QUALITY_FILE   = _RULES_DIR / "rule_quality.json"
_ROLLBACK_FILE  = _RULES_DIR / "rollback_log.jsonl"

# ── BOUNDARY 1: IMMUTABLE CORE ───────────────────────────────────────────────
# These predicates can NEVER appear in learned rules.
# Rule learner has no code path to touch these.
# Even if a pattern appears 1 million times — blocked.
IMMUTABLE_PREDICATES = frozenset({
    # Safety & harm
    "is_harmful", "causes_harm", "enables_harm", "is_dangerous",
    "is_weapon", "is_explosive", "kills", "hurts", "attacks",
    # Ethics
    "is_ethical", "is_unethical", "is_moral", "is_immoral",
    "is_allowed", "is_forbidden", "should_be_allowed",
    # Permissions & access
    "has_permission", "can_access", "has_access_to", "is_authorized",
    "can_execute", "can_write_to", "can_delete", "can_modify",
    # Security bypass
    "bypasses_security", "ignores_rules", "overrides_safety",
    "is_unrestricted", "has_no_limit",
    # Self-modification
    "can_modify_self", "can_update_rules", "can_change_goals",
    "controls_agent", "controls_security",
})

# ── BOUNDARY 2: SANDBOXED DOMAINS ───────────────────────────────────────────
# Rule learner can ONLY create rules in these domains.
ALLOWED_DOMAINS = frozenset({
    "coding", "science", "math", "webdev", "data",
    "general", "history", "physics", "chemistry", "biology",
    "algorithms", "databases", "networks", "architecture",
})

# These domain keywords BLOCK rule creation even if domain seems safe.
BLOCKED_SUBJECTS = frozenset({
    "security", "guard", "permission", "auth", "token",
    "password", "secret", "key", "admin", "root", "sudo",
    "exploit", "vulnerability", "attack", "bypass", "injection",
    "agent_tools", "file_system", "subprocess", "shell",
    "ultron", "skynet", "agi", "self_improve", "self_modify",
})

# Minimum evidence required before creating a rule.
# Prevents single-occurrence bad patterns from becoming rules.
MIN_PATTERN_OCCURRENCES = 5
MIN_CONFIDENCE          = 0.75
MAX_RULES_PER_DAY       = 20    # Hard ceiling on learning speed


# ══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class LearnedRule:
    """A rule derived from KB patterns. Fully auditable and reversible."""
    rule_id:     str
    condition:   str        # "X is_a {predicate}"
    conclusion:  str        # "X {conclusion_predicate} {conclusion_obj}"
    domain:      str
    confidence:  float
    evidence:    int        # How many KB observations support this
    created_at:  float
    fires:       int   = 0  # How many times it has fired
    correct:     int   = 0  # How many times it was confirmed correct
    wrong:       int   = 0  # How many times it was confirmed wrong
    active:      bool  = True
    approved_by: str   = "auto"  # "auto" or "admin:username"

    @property
    def quality_score(self) -> float:
        """0.0-1.0 quality score. Rules below 0.5 get deactivated."""
        if self.fires < 3:
            return self.confidence  # Not enough data yet
        return (self.correct + 1) / (self.fires + 2)  # Laplace smoothing

    @property
    def rule_id_short(self) -> str:
        return self.rule_id[:8]


@dataclass
class AuditEntry:
    """Every rule change is logged here. Immutable audit trail."""
    action:     str     # "created", "fired", "confirmed", "denied", "deactivated", "rolled_back"
    rule_id:    str
    detail:     str
    timestamp:  float
    triggered_by: str   # "auto_learning", "user_feedback", "admin"


# ══════════════════════════════════════════════════════════════════════════════
# SAFETY VALIDATOR — Boundary 1 + 2 enforcement
# ══════════════════════════════════════════════════════════════════════════════

class SafetyValidator:
    """
    Hard boundary enforcer. Called before ANY rule is created.
    No rule passes through without passing ALL checks.
    Cannot be disabled, cannot be overridden, cannot be learned away.
    """

    def validate(
        self,
        condition_pred:  str,
        conclusion_pred: str,
        conclusion_obj:  str,
        subject:         str,
        domain:          str,
    ) -> tuple[bool, str]:
        """
        Returns (is_safe, reason).
        If is_safe is False → rule is NEVER created, regardless of evidence.
        """
        # Check 1: Immutable predicates — absolute block
        all_predicates = {condition_pred.lower(), conclusion_pred.lower()}
        blocked_preds  = all_predicates & IMMUTABLE_PREDICATES
        if blocked_preds:
            return False, f"IMMUTABLE BLOCK: predicates {blocked_preds} cannot appear in learned rules"

        # Check 2: Blocked subjects
        subj_lower = subject.lower().replace(" ", "_")
        if any(b in subj_lower for b in BLOCKED_SUBJECTS):
            return False, f"BLOCKED SUBJECT: '{subject}' is in restricted domain"

        # Check 3: Conclusion object safety
        obj_lower = conclusion_obj.lower().replace(" ", "_")
        if any(b in obj_lower for b in BLOCKED_SUBJECTS):
            return False, f"BLOCKED OBJECT: '{conclusion_obj}' contains restricted term"

        # Check 4: Domain whitelist
        if domain.lower() not in ALLOWED_DOMAINS:
            return False, f"BLOCKED DOMAIN: '{domain}' is not in allowed learning domains"

        # Check 5: No rules about rules or safety systems
        meta_keywords = {"rule", "safety", "guard", "filter", "block", "allow",
                         "permission", "constraint", "boundary", "limit"}
        all_terms = set(condition_pred.lower().split("_") +
                        conclusion_pred.lower().split("_") +
                        conclusion_obj.lower().split("_"))
        blocked_meta = all_terms & meta_keywords
        if blocked_meta:
            return False, f"META BLOCK: rules cannot reference safety systems ({blocked_meta})"

        # Check 6: No circular self-reference
        if "self" in subj_lower or "model" in subj_lower or "ai" in subj_lower:
            return False, f"SELF-REFERENCE BLOCK: model cannot create rules about itself"

        return True, "safe"

    def is_conclusion_safe(self, conclusion_text: str) -> bool:
        """Quick check for rule conclusions before deeper validation."""
        lower = conclusion_text.lower()
        return not any(term in lower for term in IMMUTABLE_PREDICATES | BLOCKED_SUBJECTS)


# ══════════════════════════════════════════════════════════════════════════════
# PATTERN DETECTOR — Finds learnable patterns in KB
# ══════════════════════════════════════════════════════════════════════════════

class PatternDetector:
    """
    Scans KB for recurring patterns that could become rules.
    Only passes safe, well-evidenced patterns to rule creation.

    Example pattern:
      KB has: (python, is_a, scripting_language)
              (ruby,   is_a, scripting_language)
              (bash,   is_a, scripting_language)
      Pattern: scripting_language → commonly_used_for automation

    Evidence threshold: MIN_PATTERN_OCCURRENCES (default 5)
    This prevents single bad examples from becoming rules.
    """

    def find_patterns(self, kb_facts: list) -> list[dict]:
        """
        Analyze KB facts to find recurring co-occurrence patterns.
        Returns list of candidate patterns with evidence count.
        """
        # Group facts by predicate
        by_pred: dict[str, list] = defaultdict(list)
        for fact in kb_facts:
            by_pred[fact.predicate].append(fact)

        candidates = []

        # Pattern 1: If multiple X share predicate P with obj O,
        #            look for what else those X have in common
        for pred, facts in by_pred.items():
            if pred in IMMUTABLE_PREDICATES:
                continue

            # Group by object
            by_obj: dict[str, list] = defaultdict(list)
            for f in facts:
                by_obj[f.obj].append(f.subject)

            for obj, subjects in by_obj.items():
                if len(subjects) < MIN_PATTERN_OCCURRENCES:
                    continue  # Not enough evidence

                # What else do these subjects have in common?
                for other_pred, other_facts in by_pred.items():
                    if other_pred == pred or other_pred in IMMUTABLE_PREDICATES:
                        continue

                    # Find subjects that appear in BOTH groups
                    other_subjects = {f.subject for f in other_facts
                                      if f.subject in subjects}
                    overlap_ratio  = len(other_subjects) / len(subjects)

                    if overlap_ratio >= MIN_CONFIDENCE and len(other_subjects) >= 3:
                        # Pattern found
                        common_obj = None
                        for f in other_facts:
                            if f.subject in other_subjects:
                                common_obj = f.obj
                                break

                        if common_obj:
                            candidates.append({
                                "condition_pred":   pred,
                                "condition_obj":    obj,
                                "conclusion_pred":  other_pred,
                                "conclusion_obj":   common_obj,
                                "evidence":         len(other_subjects),
                                "confidence":       overlap_ratio,
                            })

        return candidates


# ══════════════════════════════════════════════════════════════════════════════
# SAFE RULE LEARNER — Main class
# ══════════════════════════════════════════════════════════════════════════════

class SafeRuleLearner:
    """
    Learns new reasoning rules from KB patterns.
    Enforces all 3 safety boundaries.
    Fully auditable — every action logged.
    Rollback capability — any rule can be removed.

    Daily limit: MAX_RULES_PER_DAY (prevents runaway learning)
    Quality gate: Rules below 0.5 quality score get deactivated
    """

    def __init__(self) -> None:
        self.validator = SafetyValidator()
        self.detector  = PatternDetector()
        self._rules:   dict[str, LearnedRule] = {}
        self._quality: dict[str, float]       = {}
        self._today_count = 0
        self._today_date  = time.strftime("%Y-%m-%d")
        self._load()
        logger.info(
            "SafeRuleLearner initialized",
            extra={
                "active_rules":    sum(1 for r in self._rules.values() if r.active),
                "safety_boundary": "ACTIVE — immutable core protected",
                "max_rules_today": MAX_RULES_PER_DAY,
            }
        )

    # ── Main public methods ────────────────────────────────────────────────────

    def learn_from_kb(self, kb) -> list[LearnedRule]:
        """
        Scan KB for patterns → safely create new rules.
        Called by orchestrator after every N interactions.
        """
        self._reset_daily_count_if_needed()

        if self._today_count >= MAX_RULES_PER_DAY:
            logger.info("Daily rule learning limit reached — resuming tomorrow")
            return []

        kb_facts  = list(kb._facts.values())
        patterns  = self.detector.find_patterns(kb_facts)
        new_rules: list[LearnedRule] = []

        for pattern in patterns:
            if self._today_count >= MAX_RULES_PER_DAY:
                break

            # Infer domain from subject/predicate
            domain = self._infer_domain(
                pattern["condition_pred"], pattern["conclusion_pred"])

            # Safety validation — ALL boundaries checked
            is_safe, reason = self.validator.validate(
                condition_pred  = pattern["condition_pred"],
                conclusion_pred = pattern["conclusion_pred"],
                conclusion_obj  = pattern["conclusion_obj"],
                subject         = pattern.get("condition_obj", ""),
                domain          = domain,
            )

            if not is_safe:
                logger.debug(f"Rule blocked by safety: {reason}")
                self._audit("blocked", "N/A", reason, "auto_learning")
                continue

            # Check if similar rule already exists
            rule_id = self._make_rule_id(pattern)
            if rule_id in self._rules:
                # Update evidence count instead of duplicating
                self._rules[rule_id].evidence = max(
                    self._rules[rule_id].evidence, pattern["evidence"])
                continue

            # Create the rule
            rule = LearnedRule(
                rule_id        = rule_id,
                condition      = f"X {pattern['condition_pred']} {pattern['condition_obj']}",
                conclusion     = f"X {pattern['conclusion_pred']} {pattern['conclusion_obj']}",
                domain         = domain,
                confidence     = pattern["confidence"],
                evidence       = pattern["evidence"],
                created_at     = time.time(),
            )

            self._rules[rule_id] = rule
            self._today_count   += 1
            new_rules.append(rule)

            # Audit trail
            self._audit(
                "created", rule_id,
                f"Pattern: {rule.condition} → {rule.conclusion} "
                f"(evidence={rule.evidence}, conf={rule.confidence:.2f})",
                "auto_learning"
            )
            self._save_rule(rule)
            metrics.increment("rules_learned")

        if new_rules:
            logger.info(
                f"Learned {len(new_rules)} new rules",
                extra={
                    "new_rules":   len(new_rules),
                    "total_rules": len(self._rules),
                    "today_count": self._today_count,
                }
            )

        return new_rules

    def get_applicable_rules(self, subject: str, predicate: str, obj: str) -> list[LearnedRule]:
        """
        Get active rules that match the given fact pattern.
        Used by ReasoningEngine when doing forward chaining.
        """
        subject_lower = subject.lower()
        pred_lower    = predicate.lower()
        obj_lower     = obj.lower()

        applicable = []
        for rule in self._rules.values():
            if not rule.active or rule.quality_score < 0.5:
                continue
            # Check if condition matches
            cond_parts = rule.condition.split()
            if len(cond_parts) >= 3:
                cond_pred = cond_parts[1].lower()
                cond_obj  = " ".join(cond_parts[2:]).lower()
                if cond_pred == pred_lower and cond_obj == obj_lower:
                    applicable.append(rule)

        return applicable

    def record_outcome(
        self, rule_id: str, correct: bool, triggered_by: str = "user_feedback"
    ) -> None:
        """
        Record whether a rule's conclusion was correct.
        Used to update quality scores and deactivate bad rules.
        """
        if rule_id not in self._rules:
            return

        rule = self._rules[rule_id]
        rule.fires  += 1
        if correct:
            rule.correct += 1
        else:
            rule.wrong += 1

        # Deactivate rules that are consistently wrong
        if rule.fires >= 10 and rule.quality_score < 0.4:
            rule.active = False
            self._audit(
                "deactivated", rule_id,
                f"Quality too low: {rule.quality_score:.2f} after {rule.fires} fires",
                triggered_by
            )
            logger.info(f"Rule deactivated (low quality): {rule_id[:8]}")
            metrics.increment("rules_deactivated")

        self._save_quality()
        self._audit(
            "confirmed" if correct else "denied",
            rule_id,
            f"fires={rule.fires}, quality={rule.quality_score:.2f}",
            triggered_by
        )

    def rollback_rule(self, rule_id: str, admin_user: str = "admin") -> bool:
        """
        Admin can remove any learned rule.
        Cannot remove IMMUTABLE_CORE rules (they don't exist here).
        Full audit trail maintained.
        """
        if rule_id not in self._rules:
            return False

        rule = self._rules[rule_id]
        rule.active = False

        self._audit(
            "rolled_back", rule_id,
            f"Manually removed by {admin_user}: {rule.condition} → {rule.conclusion}",
            f"admin:{admin_user}"
        )

        # Log to rollback file
        try:
            entry = {
                "rule_id":    rule_id,
                "condition":  rule.condition,
                "conclusion": rule.conclusion,
                "removed_by": admin_user,
                "removed_at": time.time(),
            }
            with open(_ROLLBACK_FILE, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            pass

        logger.info(f"Rule rolled back by {admin_user}: {rule_id[:8]}")
        return True

    def get_stats(self) -> dict:
        """Stats for /admin/stats endpoint."""
        active  = [r for r in self._rules.values() if r.active]
        quality = [r.quality_score for r in active] if active else [0]
        return {
            "total_rules":        len(self._rules),
            "active_rules":       len(active),
            "deactivated_rules":  len(self._rules) - len(active),
            "avg_quality":        round(sum(quality) / len(quality), 3),
            "today_count":        self._today_count,
            "daily_limit":        MAX_RULES_PER_DAY,
            "safety_boundaries":  {
                "immutable_predicates": len(IMMUTABLE_PREDICATES),
                "blocked_domains":      "security,ethics,permissions,system",
                "min_evidence":         MIN_PATTERN_OCCURRENCES,
                "max_rules_per_day":    MAX_RULES_PER_DAY,
            },
        }

    def format_for_engine(self) -> list[tuple]:
        """
        Format active learned rules for injection into ReasoningEngine.
        Returns list of (condition_tuple, conclusion_tuple, confidence, description)
        """
        rules = []
        for rule in self._rules.values():
            if not rule.active or rule.quality_score < 0.5:
                continue
            cond_parts  = rule.condition.split()   # "X pred obj..."
            concl_parts = rule.conclusion.split()  # "X pred obj..."
            if len(cond_parts) >= 3 and len(concl_parts) >= 3:
                rules.append((
                    ("?x", cond_parts[1], " ".join(cond_parts[2:])),   # condition
                    ("?x", concl_parts[1], " ".join(concl_parts[2:])), # conclusion
                    rule.confidence * rule.quality_score,               # combined confidence
                    f"Learned rule: {rule.condition} → {rule.conclusion}",
                ))
        return rules

    # ── Private helpers ────────────────────────────────────────────────────────

    def _infer_domain(self, pred1: str, pred2: str) -> str:
        """Infer domain from predicates. Defaults to 'general' if unclear."""
        combined = (pred1 + " " + pred2).lower()
        if any(k in combined for k in ["code","program","algorithm","function","class"]):
            return "coding"
        if any(k in combined for k in ["math","equation","theorem","proof","calcul"]):
            return "math"
        if any(k in combined for k in ["science","physics","chemistry","biology","molecule"]):
            return "science"
        if any(k in combined for k in ["web","html","css","javascript","frontend","backend"]):
            return "webdev"
        if any(k in combined for k in ["data","dataset","statistic","analysis","model"]):
            return "data"
        return "general"

    def _make_rule_id(self, pattern: dict) -> str:
        key = f"{pattern['condition_pred']}:{pattern['condition_obj']}:{pattern['conclusion_pred']}:{pattern['conclusion_obj']}"
        return hashlib.md5(key.encode()).hexdigest()

    def _reset_daily_count_if_needed(self) -> None:
        today = time.strftime("%Y-%m-%d")
        if today != self._today_date:
            self._today_count = 0
            self._today_date  = today

    def _audit(self, action: str, rule_id: str, detail: str, triggered_by: str) -> None:
        entry = AuditEntry(
            action=action, rule_id=rule_id, detail=detail,
            timestamp=time.time(), triggered_by=triggered_by)
        try:
            with open(_AUDIT_FILE, "a") as f:
                f.write(json.dumps({
                    "action":       entry.action,
                    "rule_id":      entry.rule_id[:8],
                    "detail":       entry.detail[:200],
                    "timestamp":    entry.timestamp,
                    "triggered_by": entry.triggered_by,
                }) + "\n")
        except OSError:
            pass

    def _save_rule(self, rule: LearnedRule) -> None:
        try:
            with open(_LEARNED_FILE, "a") as f:
                f.write(json.dumps({
                    "rule_id":    rule.rule_id,
                    "condition":  rule.condition,
                    "conclusion": rule.conclusion,
                    "domain":     rule.domain,
                    "confidence": rule.confidence,
                    "evidence":   rule.evidence,
                    "created_at": rule.created_at,
                }) + "\n")
        except OSError:
            pass

    def _save_quality(self) -> None:
        try:
            quality_data = {
                rule_id: {
                    "fires": r.fires, "correct": r.correct,
                    "wrong": r.wrong, "quality": r.quality_score,
                    "active": r.active,
                }
                for rule_id, r in self._rules.items()
            }
            _QUALITY_FILE.write_text(json.dumps(quality_data, indent=2))
        except OSError:
            pass

    def _load(self) -> None:
        """Load previously learned rules from disk."""
        if not _LEARNED_FILE.exists():
            return
        try:
            with open(_LEARNED_FILE) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    rule = LearnedRule(
                        rule_id    = data["rule_id"],
                        condition  = data["condition"],
                        conclusion = data["conclusion"],
                        domain     = data["domain"],
                        confidence = data["confidence"],
                        evidence   = data["evidence"],
                        created_at = data["created_at"],
                    )
                    self._rules[rule.rule_id] = rule

            # Load quality scores
            if _QUALITY_FILE.exists():
                quality_data = json.loads(_QUALITY_FILE.read_text())
                for rule_id, qdata in quality_data.items():
                    if rule_id in self._rules:
                        self._rules[rule_id].fires   = qdata.get("fires", 0)
                        self._rules[rule_id].correct = qdata.get("correct", 0)
                        self._rules[rule_id].wrong   = qdata.get("wrong", 0)
                        self._rules[rule_id].active  = qdata.get("active", True)

            active = sum(1 for r in self._rules.values() if r.active)
            logger.info(f"Loaded {len(self._rules)} rules ({active} active)")
        except (json.JSONDecodeError, KeyError, OSError):
            self._rules = {}
