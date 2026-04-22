"""
WISDOM — Reflection Engine
============================
"Without reflection, we go blindly on our way." — Margaret Wheatley

The Reflection Engine closes the cognitive loop.

Without reflection:
  WISDOM generates responses → discards context → starts fresh next time
  Every interaction is isolated. No learning from outcomes. No growth.

With reflection:
  WISDOM generates response → evaluates it → extracts lessons
  → updates self-model → improves next interaction

This is Phase 1's most important mechanism. Not because it's the most complex,
but because it is the mechanism that makes WISDOM genuinely improve
(at the reasoning level, not just the knowledge level).

WHAT REFLECTION DOES:

  After every response is generated, the Reflection Engine:

  1. QUALITY ASSESSMENT
     Scores the response quality based on:
       → Cognitive state alignment (did we behave correctly for the situation?)
       → Verification result (did symbolic verifier pass?)
       → Response characteristics (complete? structured? appropriately hedged?)
       → Response matches cognitive state (uncertain topics = hedged language?)

  2. LESSON EXTRACTION
     Identifies what can be learned:
       → Domain-specific: was this domain actually hard or easy?
       → Process: which reasoning step added the most value?
       → Failure mode: if quality was low, why?

  3. SELF-MODEL UPDATE
     Feeds quality and lessons back to SelfModel:
       → record_interaction() called with domain + success/fail
       → Capability scores updated
       → Session statistics maintained

  4. COGNITIVE STATE FEEDBACK
     Validates the original cognitive state:
       → Was uncertainty estimate accurate?
       → Was curiosity level appropriate?
       → Calibration data stored for future state computation

  5. TRAINING DATA GENERATION
     High-quality reflections become training signals:
       → "In domain X with uncertainty Y, approach Z worked well"
       → Fed to teacher pipeline as meta-learning data

REFLECTION VS VERIFICATION:

  Verification (layer4_symbolic.py) asks:
    "Does this response follow the rules?"

  Reflection asks:
    "Was this response actually good? Was my approach right?
     What should I do differently next time?"

  These are fundamentally different questions.
  Verification is checking constraints.
  Reflection is learning from outcomes.

THE INTERNAL MONOLOGUE:

  Reflection also maintains WISDOM's "thought trace" — a structured
  record of its reasoning process. This is what makes WISDOM's
  behavior explainable and auditable.

  Not a system log. A reasoning log.
  "Why did I say X?" can be answered from the thought trace.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from monitoring.logger import get_logger, metrics

logger = get_logger("wisdom.reflection")

_REFLECT_DIR   = Path("./data/reflection")
_REFLECT_DIR.mkdir(parents=True, exist_ok=True)
_TRACE_FILE    = _REFLECT_DIR / "thought_trace.jsonl"
_LESSONS_FILE  = _REFLECT_DIR / "lessons_learned.jsonl"
_TRAIN_FILE    = _REFLECT_DIR / "reflection_training.jsonl"


# ══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ReflectionResult:
    """
    Complete reflection on a single interaction.
    Stored in thought trace and used to update self-model.
    """
    interaction_id:   str
    domain:           str
    quality_score:    float       # 0.0-10.0
    was_successful:   bool
    lessons:          list[str]
    cognitive_alignment: float    # How well did cognitive state match the task?
    uncertainty_calibration: str  # "over", "under", "calibrated"
    timestamp:        float = field(default_factory=time.time)


@dataclass
class ThoughtTrace:
    """
    WISDOM's internal reasoning record for one interaction.
    This is what makes WISDOM's behavior explainable.
    """
    interaction_id:   str
    user_message:     str
    domain:           str
    cognitive_state:  dict
    kb_facts_used:    int
    reasoning_derived: int
    plan_applied:     bool
    verification:     dict
    response_preview: str         # First 100 chars
    reflection:       Optional[dict] = None


# ══════════════════════════════════════════════════════════════════════════════
# REFLECTION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class ReflectionEngine:
    """
    Post-response evaluation and learning.

    Called by orchestrator after every response is generated.
    Updates self-model, extracts lessons, maintains thought trace.
    """

    def __init__(self) -> None:
        self._reflection_count    = 0
        self._quality_sum:  float = 0.0
        self._success_count: int  = 0
        logger.info("ReflectionEngine initialized")

    # ── Main interface ─────────────────────────────────────────────────────────

    def reflect(
        self,
        interaction_id:   str,
        user_message:     str,
        response:         str,
        domain:           str,
        cognitive_state,              # CognitiveSnapshot
        verification_score: int,
        verified:         bool,
        revision_count:   int,
        facts_learned:    int,
        latency_ms:       int,
        self_model        = None,
    ) -> ReflectionResult:
        """
        Evaluate this interaction and extract lessons.

        This runs AFTER the response is sent.
        It updates WISDOM's self-model and generates training data.
        """
        # ── Quality Assessment ─────────────────────────────────────────────────
        quality = self._assess_quality(
            response           = response,
            verification_score = verification_score,
            verified           = verified,
            revision_count     = revision_count,
            cognitive_state    = cognitive_state,
            latency_ms         = latency_ms,
            facts_learned      = facts_learned,
        )

        was_successful = quality >= 6.0

        # ── Cognitive Alignment ────────────────────────────────────────────────
        # Did WISDOM's cognitive state actually match the task difficulty?
        alignment = self._assess_cognitive_alignment(
            cognitive_state    = cognitive_state,
            quality            = quality,
            verified           = verified,
        )

        # ── Uncertainty Calibration ────────────────────────────────────────────
        calibration = self._assess_uncertainty_calibration(
            cognitive_state = cognitive_state,
            quality         = quality,
            verified        = verified,
        )

        # ── Lesson Extraction ──────────────────────────────────────────────────
        lessons = self._extract_lessons(
            domain          = domain,
            quality         = quality,
            was_successful  = was_successful,
            cognitive_state = cognitive_state,
            verified        = verified,
            revision_count  = revision_count,
            facts_learned   = facts_learned,
        )

        # ── Build result ───────────────────────────────────────────────────────
        result = ReflectionResult(
            interaction_id           = interaction_id,
            domain                   = domain,
            quality_score            = quality,
            was_successful           = was_successful,
            lessons                  = lessons,
            cognitive_alignment      = alignment,
            uncertainty_calibration  = calibration,
        )

        # ── Update self-model ──────────────────────────────────────────────────
        if self_model:
            self_model.record_interaction(
                domain           = domain,
                task_type        = "question",
                success          = was_successful,
                kb_facts_used    = facts_learned,
                response_quality = quality,
            )
            self_model.update_facts_learned(facts_learned)

        # ── Persist thought trace ──────────────────────────────────────────────
        self._persist_trace(
            interaction_id    = interaction_id,
            user_message      = user_message,
            domain            = domain,
            cognitive_state   = cognitive_state,
            facts_learned     = facts_learned,
            verified          = verified,
            verification_score= verification_score,
            response_preview  = response[:120],
            result            = result,
        )

        # ── Save lessons ───────────────────────────────────────────────────────
        if lessons:
            self._persist_lessons(domain, lessons, quality)

        # ── Generate training signal ───────────────────────────────────────────
        if quality >= 7.0:
            self._generate_training_signal(
                user_message = user_message,
                response     = response,
                domain       = domain,
                quality      = quality,
                lessons      = lessons,
            )

        # ── Statistics ────────────────────────────────────────────────────────
        self._reflection_count += 1
        self._quality_sum      += quality
        if was_successful:
            self._success_count += 1

        metrics.increment("reflections_completed")
        metrics.increment("reflection_quality_total", quality)

        logger.info(
            "Reflection complete",
            extra={
                "id":         interaction_id,
                "quality":    quality,
                "success":    was_successful,
                "alignment":  round(alignment, 3),
                "calibration": calibration,
                "lessons":    len(lessons),
            }
        )
        return result

    def record_feedback(
        self,
        interaction_id: str,
        rating:         int,
        domain:         str,
        self_model      = None,
    ) -> None:
        """
        Process explicit user feedback (thumbs up/down).
        This is the strongest learning signal — direct human evaluation.
        """
        if self_model:
            self_model.record_interaction(
                domain           = domain,
                task_type        = "feedback",
                success          = rating >= 4,
                response_quality = float(rating * 2),
                user_feedback    = rating,
            )
        # Append to trace
        try:
            entry = {
                "ts":             time.time(),
                "interaction_id": interaction_id,
                "event":          "user_feedback",
                "rating":         rating,
                "domain":         domain,
            }
            with open(_TRACE_FILE, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            pass
        logger.info(f"Feedback recorded: {rating}/5 for interaction {interaction_id[:8]}")

    def get_stats(self) -> dict:
        avg_quality = (
            self._quality_sum / self._reflection_count
            if self._reflection_count > 0 else 0.0
        )
        success_rate = (
            self._success_count / self._reflection_count
            if self._reflection_count > 0 else 0.0
        )
        return {
            "total_reflections": self._reflection_count,
            "avg_quality":       round(avg_quality, 2),
            "success_rate":      round(success_rate, 3),
        }

    # ── Quality assessment ─────────────────────────────────────────────────────

    def _assess_quality(
        self,
        response:            str,
        verification_score:  int,
        verified:            bool,
        revision_count:      int,
        cognitive_state,
        latency_ms:          int,
        facts_learned:       int,
    ) -> float:
        """
        Score this interaction quality 0.0-10.0.
        Combines multiple signals.
        """
        score = 5.0   # Neutral start

        # Verification result (0-3 points)
        if verified:
            score += 1.0
            score += min(2.0, verification_score / 5.0)
        else:
            score -= 1.0

        # Response quality signals (0-2 points)
        words = response.split()
        if len(words) >= 30:   score += 0.5
        if len(words) >= 80:   score += 0.5
        if "```" in response:  score += 0.3    # Code blocks = structured
        if "\n\n" in response: score += 0.2    # Paragraphs = organized

        # Cognitive state alignment (+/- 1.5 points)
        if cognitive_state.should_hedge:
            # Did response actually hedge?
            hedge_words = ["uncertain", "not sure", "may", "might", "possibly",
                           "limited", "I'm not certain", "verify"]
            hedged = any(w in response.lower() for w in hedge_words)
            if hedged:
                score += 0.8   # Correctly expressed uncertainty
            else:
                score -= 0.8   # Should have hedged but didn't

        # Facts learned = WISDOM gained something (+0.5)
        if facts_learned > 0:
            score += min(0.5, facts_learned * 0.1)

        # Speed signal (not heavily weighted — quality > speed)
        if latency_ms < 2000:
            score += 0.2
        elif latency_ms > 10000:
            score -= 0.2

        return round(max(0.0, min(10.0, score)), 2)

    # ── Cognitive alignment ────────────────────────────────────────────────────

    def _assess_cognitive_alignment(
        self, cognitive_state, quality: float, verified: bool
    ) -> float:
        """
        Did the cognitive state correctly anticipate the task difficulty?
        High alignment = cognitive state accurately reflected reality.
        """
        # If uncertain + quality was actually low → correct anticipation
        if cognitive_state.uncertainty > 0.6 and quality < 6.0:
            return 0.90   # Correctly anticipated difficulty
        # If confident + quality was high → correct anticipation
        if cognitive_state.uncertainty < 0.4 and quality >= 7.0:
            return 0.90
        # If uncertain but quality was high → over-cautious (still ok)
        if cognitive_state.uncertainty > 0.6 and quality >= 7.0:
            return 0.70   # A bit over-cautious
        # If confident but quality was low → under-estimated difficulty
        if cognitive_state.uncertainty < 0.4 and quality < 6.0:
            return 0.40   # Poor calibration
        return 0.65   # Moderate alignment

    # ── Uncertainty calibration ───────────────────────────────────────────────

    def _assess_uncertainty_calibration(
        self, cognitive_state, quality: float, verified: bool
    ) -> str:
        """
        Was WISDOM's uncertainty estimate correct?
        Returns "over_cautious", "under_cautious", or "calibrated"
        """
        # Very uncertain but turned out fine
        if cognitive_state.uncertainty > 0.7 and quality >= 7.5 and verified:
            return "over_cautious"
        # Very confident but turned out poorly
        if cognitive_state.uncertainty < 0.3 and (quality < 5.0 or not verified):
            return "under_cautious"
        return "calibrated"

    # ── Lesson extraction ─────────────────────────────────────────────────────

    def _extract_lessons(
        self,
        domain:           str,
        quality:          float,
        was_successful:   bool,
        cognitive_state,
        verified:         bool,
        revision_count:   int,
        facts_learned:    int,
    ) -> list[str]:
        """
        Extract actionable lessons from this interaction.
        """
        lessons: list[str] = []

        if not was_successful:
            lessons.append(
                f"Domain '{domain}' produced below-average quality ({quality:.1f}/10). "
                f"Increase uncertainty weight for '{domain}' queries."
            )

        if revision_count >= 3 and quality < 6.0:
            lessons.append(
                f"Three revision passes still yielded quality {quality:.1f}/10. "
                f"Root cause: insufficient KB depth or overly strict verifier."
            )

        if revision_count == 1 and quality >= 8.0:
            lessons.append(
                f"Single-pass generation achieved {quality:.1f}/10 in '{domain}'. "
                f"Domain confidence can be raised."
            )

        if cognitive_state.uncertainty > 0.7 and quality >= 7.5:
            lessons.append(
                f"Overcautious about '{domain}' — actual quality was {quality:.1f}/10. "
                f"Reduce uncertainty estimate for this domain type."
            )

        if facts_learned > 5:
            lessons.append(
                f"High fact extraction ({facts_learned} facts) in '{domain}'. "
                f"This interaction significantly expanded knowledge base."
            )

        return lessons

    # ── Persistence ────────────────────────────────────────────────────────────

    def _persist_trace(
        self,
        interaction_id:    str,
        user_message:      str,
        domain:            str,
        cognitive_state,
        facts_learned:     int,
        verified:          bool,
        verification_score: int,
        response_preview:  str,
        result:            ReflectionResult,
    ) -> None:
        try:
            trace = {
                "ts":           time.time(),
                "id":           interaction_id,
                "msg":          user_message[:100],
                "domain":       domain,
                "uncertainty":  cognitive_state.uncertainty,
                "curiosity":    cognitive_state.curiosity,
                "confidence":   cognitive_state.confidence,
                "load":         cognitive_state.cognitive_load,
                "facts":        facts_learned,
                "verified":     verified,
                "v_score":      verification_score,
                "response":     response_preview,
                "quality":      result.quality_score,
                "success":      result.was_successful,
                "calibration":  result.uncertainty_calibration,
            }
            with open(_TRACE_FILE, "a") as f:
                f.write(json.dumps(trace) + "\n")
        except OSError:
            pass

    def _persist_lessons(
        self, domain: str, lessons: list[str], quality: float
    ) -> None:
        try:
            with open(_LESSONS_FILE, "a") as f:
                for lesson in lessons:
                    f.write(json.dumps({
                        "ts":      time.time(),
                        "domain":  domain,
                        "quality": quality,
                        "lesson":  lesson,
                    }) + "\n")
        except OSError:
            pass

    def _generate_training_signal(
        self,
        user_message: str,
        response:     str,
        domain:       str,
        quality:      float,
        lessons:      list[str],
    ) -> None:
        """
        High-quality reflections become meta-learning training data.
        WISDOM learns not just WHAT to say, but HOW to approach problems.
        """
        try:
            lesson_text = " | ".join(lessons) if lessons else "High quality response"
            example = {
                "instruction": (
                    f"In domain '{domain}', user asked: {user_message[:200]}"
                ),
                "input":       "",
                "output":      response[:800],
                "source":      "reflection_training",
                "quality":     quality,
                "domain":      domain,
                "meta_lesson": lesson_text,
            }
            with open(_TRAIN_FILE, "a") as f:
                f.write(json.dumps(example) + "\n")
        except OSError:
            pass
