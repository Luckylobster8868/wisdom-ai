"""
WISDOM — Belief Revision System
=================================
"When the facts change, I change my mind. What do you do, sir?" — Keynes

In v2, contradiction detection existed but did nothing about it.
WISDOM could store:
    "Earth is_a flat_object"
    "Earth is_a spherical_object"
...and continue reasoning on both as if nothing was wrong.

This module fixes that permanently.

BELIEF REVISION THEORY (from AGM postulates — Alchourrón, Gärdenfors, Makinson):
  The three fundamental operations on a belief set are:

  1. EXPANSION  — add new belief when no conflict exists
                  (just store the fact, like v2 did)

  2. CONTRACTION — remove a belief without adding anything new
                   (when we learn something was wrong)

  3. REVISION   — add new belief that conflicts with old ones
                  → requires CHOOSING which to keep
                  → evidence, source quality, recency determine the winner
                  → loser is NOT deleted — it is WEAKENED

WHY NOT JUST DELETE?

  Deleting a fact means losing that information forever.
  But losing is different from being wrong.

  "I was told Earth is flat" is valuable — it tells us:
    → this claim was made
    → we rejected it  
    → why we rejected it
    → we are 95% sure of the spherical model

  WISDOM stores the loser with very low confidence.
  If overwhelming new evidence came in for the flat model later,
  it can be reconsidered. (It won't. But the mechanism is sound.)

EVIDENCE WEIGHTING:

  When two beliefs conflict, the winner is chosen by:

  1. Evidence count    — how many sources support each?
  2. Source quality    — common_sense_seed > api_teacher > user_claim
  3. Confidence delta  — how confident was each fact?
  4. Recency           — newer information slightly preferred for dynamic facts

  Score = evidence_count * source_weight * confidence * recency_factor

BELIEF DECAY:

  Facts that are never reinforced become less certain over time.
  This is how WISDOM avoids "belief calcification" — having confident
  beliefs about things it hasn't verified in a long time.

  Decay is slow (1% per 30 days by default) and only affects low-evidence facts.
  High-evidence, high-source-quality facts barely decay at all.

INTEGRATION:
  Called by KnowledgeBase.store() instead of storing directly.
  If no conflict → expand (normal store).
  If conflict detected → run revision protocol.
  Results logged with full audit trail.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from monitoring.logger import get_logger, metrics

logger = get_logger("wisdom.belief_revision")

_REVISION_DIR  = Path("./data/belief_revision")
_REVISION_DIR.mkdir(parents=True, exist_ok=True)
_AUDIT_FILE    = _REVISION_DIR / "revision_audit.jsonl"
_STATS_FILE    = _REVISION_DIR / "revision_stats.json"

# Source quality weights — determines priority in conflicts
SOURCE_WEIGHTS = {
    "common_sense_seed":   1.0,   # Highest — near-universal human knowledge
    "verified_research":   0.95,
    "api_teacher":         0.85,   # High-quality API response
    "user_confirmed":      0.80,
    "realtime_learned":    0.70,
    "api_unverified":      0.60,
    "hypothesis":          0.40,   # Lowest — speculative
    "unknown":             0.65,   # Default for unspecified sources
}

# Decay constants
DECAY_PERIOD_DAYS   = 30
DECAY_RATE_PER_PERIOD = 0.01    # 1% per 30 days
MIN_CONFIDENCE      = 0.05      # Floor — never fully deleted


@dataclass
class RevisionResult:
    """Result of a belief revision operation."""
    action:         str     # "expanded", "revised", "rejected", "reinforced"
    winner_subject: str
    winner_pred:    str
    winner_obj:     str
    winner_conf:    float
    loser_conf:     float   = 0.0   # New confidence of the losing fact
    reason:         str     = ""


# ══════════════════════════════════════════════════════════════════════════════
# BELIEF REVISION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class BeliefRevisionEngine:
    """
    Manages truth consistency in WISDOM's Knowledge Base.

    Called on every KB store operation.
    Ensures the KB remains internally consistent while preserving
    the history of conflicting beliefs at low confidence.

    This transforms WISDOM from a system that detects contradictions
    into a system that RESOLVES them — a fundamental cognitive upgrade.
    """

    def __init__(self) -> None:
        self._total_revisions:    int = 0
        self._total_expansions:   int = 0
        self._total_rejections:   int = 0
        self._load_stats()
        logger.info(
            "BeliefRevisionEngine initialized",
            extra={
                "total_revisions":  self._total_revisions,
                "total_expansions": self._total_expansions,
            }
        )

    def process_new_fact(self, new_fact, kb) -> RevisionResult:
        """
        Process a new fact before it enters the Knowledge Base.

        Operations:
          EXPAND   — no conflict, just store (most common)
          REINFORCE — same fact from new source, raise confidence
          REVISE   — conflict found, run evidence weighting
          REJECT   — new fact clearly weaker than existing belief

        Returns RevisionResult describing what happened.
        """
        # REINFORCE: Same triple already exists — check first, before conflict scan
        existing_known, existing_conf = kb.knows(
            new_fact.subject, new_fact.predicate, new_fact.obj)
        if existing_known:
            # Find the actual fact object to update
            for fid, fact in kb._facts.items():
                if (fact.subject   == new_fact.subject and
                        fact.predicate == new_fact.predicate and
                        fact.obj       == new_fact.obj and
                        not fact.source.startswith("superseded")):
                    new_conf = self._reinforce(fact, new_fact)
                    fact.confidence = new_conf
                    return RevisionResult(
                        action         = "reinforced",
                        winner_subject = new_fact.subject,
                        winner_pred    = new_fact.predicate,
                        winner_obj     = new_fact.obj,
                        winner_conf    = new_conf,
                        reason         = f"Same fact reinforced to {new_conf:.2f}",
                    )

        # Check for conflicting belief (same subject+predicate, DIFFERENT object)
        conflicting = self._find_conflict(new_fact, kb)

        if conflicting is None:
            # EXPAND: No conflict — standard storage
            self._total_expansions += 1
            metrics.increment("belief_expansions")
            return RevisionResult(
                action         = "expanded",
                winner_subject = new_fact.subject,
                winner_pred    = new_fact.predicate,
                winner_obj     = new_fact.obj,
                winner_conf    = new_fact.confidence,
                reason         = "No conflict found — direct expansion",
            )

        # CONFLICT found — run revision
        if False:  # placeholder so next block connects cleanly
            new_conf = self._reinforce(conflicting, new_fact)
            conflicting.confidence = new_conf
            return RevisionResult(
                action         = "reinforced",
                winner_subject = new_fact.subject,
                winner_pred    = new_fact.predicate,
                winner_obj     = new_fact.obj,
                winner_conf    = new_conf,
                reason         = f"Same fact from new source — confidence reinforced to {new_conf:.2f}",
            )

        # REVISION: Real conflict — need to choose
        return self._revise(new_fact, conflicting, kb)

    def apply_decay(self, kb) -> int:
        """
        Apply time-based confidence decay to low-evidence facts.
        Called periodically (every 100 interactions in orchestrator).

        Returns number of facts whose confidence was reduced.
        """
        decayed = 0
        now     = time.time()
        decay_threshold = DECAY_PERIOD_DAYS * 24 * 3600   # seconds

        for fact in list(kb._facts.values()):
            # Only decay low-evidence, low-source-quality facts
            source_weight  = SOURCE_WEIGHTS.get(fact.source, SOURCE_WEIGHTS["unknown"])
            age_seconds    = now - fact.created_at if hasattr(fact, "created_at") else 0

            if (fact.confidence < 0.85 and
                    source_weight < 0.85 and
                    age_seconds > decay_threshold):
                periods_elapsed = age_seconds / decay_threshold
                decay_factor    = DECAY_RATE_PER_PERIOD * periods_elapsed
                old_conf        = fact.confidence
                fact.confidence = max(MIN_CONFIDENCE, fact.confidence - decay_factor)
                if fact.confidence != old_conf:
                    decayed += 1

        if decayed:
            logger.info(f"Belief decay: {decayed} facts weakened")
            metrics.increment("beliefs_decayed", decayed)
        return decayed

    def get_stats(self) -> dict:
        return {
            "total_revisions":  self._total_revisions,
            "total_expansions": self._total_expansions,
            "total_rejections": self._total_rejections,
        }

    # ── Private: revision logic ────────────────────────────────────────────────

    def _revise(self, new_fact, existing_fact, kb) -> RevisionResult:
        """
        Evidence-weighted truth revision.
        The higher-evidence, higher-quality belief wins.
        The loser's confidence is halved — not deleted.
        """
        new_score      = self._evidence_score(new_fact)
        existing_score = self._evidence_score(existing_fact)

        if new_score > existing_score:
            # NEW fact wins
            winner = new_fact
            loser  = existing_fact
            action = "revised"

            # Weaken the loser in KB
            loser.confidence = max(MIN_CONFIDENCE, loser.confidence * 0.35)
            loser.source     = f"superseded:{loser.source}"

            # Store winner normally (orchestrator will call kb.store)
            new_fact.confidence = min(1.0, new_fact.confidence * 1.1)

            reason = (
                f"New fact supersedes existing — "
                f"score {new_score:.3f} > {existing_score:.3f}. "
                f"'{existing_fact.subject} {existing_fact.predicate} {existing_fact.obj}' "
                f"weakened to {loser.confidence:.2f}."
            )
        elif existing_score > new_score * 1.5:
            # REJECT: Existing is strongly better — don't even store new fact
            action = "rejected"
            winner = existing_fact
            loser  = new_fact
            # Slightly reinforce winner
            existing_fact.confidence = min(1.0, existing_fact.confidence * 1.05)
            reason = (
                f"Existing belief strongly outweighs new claim — "
                f"existing score {existing_score:.3f} vs new {new_score:.3f}. "
                f"New claim rejected."
            )
        else:
            # COEXIST: Too close to call — store both with reduced confidence
            action = "coexist"
            winner = new_fact
            loser  = existing_fact
            new_fact.confidence      = new_fact.confidence * 0.75
            existing_fact.confidence = existing_fact.confidence * 0.75
            reason = (
                f"Conflicting beliefs with similar evidence — "
                f"both stored with reduced confidence ({new_fact.confidence:.2f}, "
                f"{existing_fact.confidence:.2f})."
            )

        self._total_revisions += 1
        if action == "rejected":
            self._total_rejections += 1
        metrics.increment("belief_revisions")

        # Audit log
        self._audit(action, new_fact, existing_fact, new_score, existing_score, reason)
        self._save_stats()

        logger.info(
            "Belief revised",
            extra={
                "action":   action,
                "new":      f"{new_fact.subject}:{new_fact.predicate}:{new_fact.obj}",
                "existing": f"{existing_fact.subject}:{existing_fact.predicate}:{existing_fact.obj}",
                "reason":   reason[:100],
            }
        )

        return RevisionResult(
            action         = action,
            winner_subject = winner.subject,
            winner_pred    = winner.predicate,
            winner_obj     = winner.obj,
            winner_conf    = winner.confidence,
            loser_conf     = loser.confidence,
            reason         = reason,
        )

    def _find_conflict(self, new_fact, kb) -> Optional[object]:
        """
        Find a conflicting fact in KB.
        Conflict = same subject + same predicate but DIFFERENT object.
        (Same subject + same predicate + same object = reinforcement, not conflict)
        """
        if new_fact.subject not in kb._by_subject:
            return None

        fact_ids = kb._by_subject[new_fact.subject]
        for fid in fact_ids:
            existing = kb._facts.get(fid)
            if not existing:
                continue
            # Same subject and predicate but different object = conflict
            if (existing.predicate == new_fact.predicate and
                    existing.obj       != new_fact.obj and
                    not existing.source.startswith("superseded")):
                return existing
        return None

    def _reinforce(self, existing, new_fact) -> float:
        """
        Same fact from a new source — raise confidence.
        More sources = higher certainty, but with diminishing returns.
        """
        source_weight = SOURCE_WEIGHTS.get(new_fact.source, SOURCE_WEIGHTS["unknown"])
        # Bayesian-inspired update: confidence moves toward 1.0 based on source quality
        delta     = source_weight * (1.0 - existing.confidence) * 0.25
        new_conf  = min(1.0, existing.confidence + delta)
        return round(new_conf, 4)

    def _evidence_score(self, fact) -> float:
        """
        Compute evidence score for a fact.
        Used to decide the winner in revision.
        
        Score = source_weight * confidence * (1 + log(evidence_count))
        """
        import math
        source_weight  = SOURCE_WEIGHTS.get(fact.source, SOURCE_WEIGHTS["unknown"])
        evidence_count = getattr(fact, "evidence_count", 1)
        # Log scale for evidence count — 10 sources isn't 10x better than 1
        evidence_bonus = 1.0 + math.log(max(1, evidence_count)) * 0.2
        return source_weight * fact.confidence * evidence_bonus

    def _audit(
        self,
        action:         str,
        new_fact,
        existing_fact,
        new_score:      float,
        existing_score: float,
        reason:         str,
    ) -> None:
        try:
            entry = {
                "ts":          time.time(),
                "action":      action,
                "new":         f"{new_fact.subject}:{new_fact.predicate}:{new_fact.obj}",
                "existing":    f"{existing_fact.subject}:{existing_fact.predicate}:{existing_fact.obj}",
                "new_score":   round(new_score, 4),
                "exist_score": round(existing_score, 4),
                "reason":      reason[:150],
            }
            with open(_AUDIT_FILE, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            pass

    def _save_stats(self) -> None:
        try:
            _STATS_FILE.write_text(json.dumps({
                "revisions":  self._total_revisions,
                "expansions": self._total_expansions,
                "rejections": self._total_rejections,
            }, indent=2))
        except OSError:
            pass

    def _load_stats(self) -> None:
        if not _STATS_FILE.exists():
            return
        try:
            data = json.loads(_STATS_FILE.read_text())
            self._total_revisions  = data.get("revisions",  0)
            self._total_expansions = data.get("expansions", 0)
            self._total_rejections = data.get("rejections", 0)
        except (json.JSONDecodeError, OSError):
            pass
