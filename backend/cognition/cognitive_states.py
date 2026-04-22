"""
WISDOM — Cognitive State Engine
=================================
The brain does not process every input with the same depth.
A simple question gets a fast, shallow response.
A novel, ambiguous, high-stakes question triggers deep careful reasoning.
Confusion triggers more questions. Confidence triggers assertion.
Curiosity triggers exploration. Urgency triggers shortcuts.

This is the fundamental difference between a system that PROCESSES
and a system that THINKS.

WISDOM's Cognitive State Engine implements five core states that modulate
how every response is generated. States are not metadata — they directly
change reasoning depth, language, verification strictness, and self-disclosure.

THE FIVE STATES:

  UNCERTAINTY (0.0 — 1.0)
  ═══════════════════════
  What it measures: How confident is WISDOM about this topic?
  
  Low  (< 0.3): Domain is known, KB is rich, no contradictions
                → Direct answer, no hedging, single reasoning pass
  
  Mid  (0.3-0.7): Partial knowledge, some KB gaps
                  → Careful answer, mild hedging, may use hypothesis
  
  High (> 0.7): Weak domain, contradictions found, no KB facts
                → Explicit uncertainty disclosure, extra verification,
                  acknowledge limitations, recommend other sources


  CURIOSITY (0.0 — 1.0)
  ═══════════════════════
  What it measures: How novel / interesting is this topic?
  
  Low  (< 0.3): Factual lookup, repetitive task
                → Direct efficient response, no exploration
  
  High (> 0.6): Novel concept, cross-domain question, "why/how"
                → Activate analogy engine, generate hypotheses,
                  explore tangents, ask clarifying questions


  CONFIDENCE (0.0 — 1.0)
  ═══════════════════════
  Distinct from uncertainty. Uncertainty = epistemic (knowledge gaps).
  Confidence = performance track record (has WISDOM done this well before?)
  
  Low:  Recent failures in this domain, negative feedback received
        → Cautious language, extra verification, peer review suggestion
  
  High: Consistent success, positive feedback, rich KB coverage
        → Assertive language, direct answers


  COGNITIVE_LOAD (0.0 — 1.0)
  ══════════════════════════
  What it measures: How complex is this task?
  
  Low  (< 0.3): Simple factual question
                → Single-pass generation, no planning needed
  
  High (> 0.7): Multi-part question, requires tool use, code generation
                → Full planning pass, structured breakdown,
                  step-by-step output


  FOCUS (0.0 — 1.0)
  ══════════════════
  What it measures: Should WISDOM stay narrow or explore?
  
  High (> 0.7): Agent mode, time-sensitive task, user specified domain
                → Ignore tangents, execute directly, minimal elaboration
  
  Low  (< 0.4): Open question, creative task, exploration requested
                → Allow analogies, hypotheses, broader thinking


HOW STATES CHANGE BEHAVIOR (the mechanic that matters):
═══════════════════════════════════════════════════════
  States feed into orchestrator to change:
  
  1. max_revision_loops     — more uncertainty = more verification passes
  2. prompt contents        — curiosity = add analogy/hypothesis context
  3. response language      — low confidence = explicit hedging language
  4. planning depth         — high cognitive_load = full WorldModel planning
  5. self-disclosure        — high uncertainty = include self-awareness context
  6. temperature            — high curiosity = higher temperature (more creative)

STATE DYNAMICS:
  States are computed fresh for each request.
  They are ALSO influenced by history:
    → Recent failure in domain → next request starts with higher uncertainty
    → Positive feedback streak → confidence carries over
    → Complex task completed → cognitive_load estimate improves

DESIGN NOTE:
  These are not "emotions" in a philosophical sense.
  They are computational control signals.
  But the behavioral result is indistinguishable from
  what we'd call emotional modulation in humans.
  A system that hesitates when uncertain and explores when curious
  BEHAVES more intelligently — regardless of the underlying mechanism.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Optional

from monitoring.logger import get_logger

logger = get_logger("wisdom.cognitive_states")


# ══════════════════════════════════════════════════════════════════════════════
# STATE SNAPSHOT
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CognitiveSnapshot:
    """
    Complete cognitive state at a moment in time.
    Computed once per request, used throughout the pipeline.
    """
    uncertainty:    float   # 0.0-1.0
    curiosity:      float   # 0.0-1.0
    confidence:     float   # 0.0-1.0
    cognitive_load: float   # 0.0-1.0
    focus:          float   # 0.0-1.0
    # Derived flags for orchestrator logic
    timestamp:      float   = 0.0

    def __post_init__(self) -> None:
        self.timestamp = time.time()

    @property
    def needs_deep_reasoning(self) -> bool:
        """True when topic is uncertain or complex enough to need more passes."""
        return self.uncertainty > 0.6 or self.cognitive_load > 0.65

    @property
    def should_explore(self) -> bool:
        """True when curiosity is high and focus is low."""
        return self.curiosity > 0.55 and self.focus < 0.6

    @property
    def should_hedge(self) -> bool:
        """True when WISDOM should not sound fully confident."""
        return self.uncertainty > 0.5 or self.confidence < 0.45

    @property
    def requires_planning(self) -> bool:
        """True when task is complex enough to need WorldModel planning."""
        return self.cognitive_load > 0.6

    @property
    def generation_temperature(self) -> float:
        """
        Compute ideal generation temperature from cognitive state.
        High curiosity + low focus = more creative (higher temp).
        High focus + low curiosity = more deterministic (lower temp).
        """
        base = 0.7
        # Curiosity pushes temperature up
        base += self.curiosity * 0.25
        # High focus/confidence pushes temperature down (more deterministic)
        base -= self.focus * 0.15
        base -= (1.0 - self.uncertainty) * 0.1
        return round(max(0.2, min(1.0, base)), 2)

    @property
    def max_revision_loops(self) -> int:
        """
        How many revision loops to allow.
        More uncertainty = more passes = better accuracy.
        """
        if self.uncertainty > 0.7 or self.cognitive_load > 0.75:
            return 3
        if self.uncertainty > 0.4 or self.cognitive_load > 0.5:
            return 2
        return 1

    def format_for_prompt(self) -> str:
        """
        Format cognitive state as context for generation.
        This is injected into the prompt so the language model
        can write text that matches WISDOM's current state.
        """
        cues: list[str] = []

        if self.should_hedge:
            if self.uncertainty > 0.7:
                cues.append("Express uncertainty clearly. Do not overstate confidence.")
            elif self.uncertainty > 0.5:
                cues.append("Use measured language. Acknowledge where knowledge is incomplete.")

        if self.should_explore and not cues:
            cues.append("Feel free to explore connections and raise interesting angles.")

        if self.cognitive_load > 0.65:
            cues.append("Structure the response clearly. Use steps or sections if helpful.")

        if self.confidence < 0.4:
            cues.append("This is a domain with recent uncertainty. Be careful and thorough.")

        if not cues:
            return ""

        return "[COGNITIVE GUIDANCE]\n" + "\n".join(f"  • {c}" for c in cues)

    def summary(self) -> str:
        """One-line summary for logging."""
        return (
            f"uncertainty={self.uncertainty:.2f} "
            f"curiosity={self.curiosity:.2f} "
            f"confidence={self.confidence:.2f} "
            f"load={self.cognitive_load:.2f} "
            f"focus={self.focus:.2f} "
            f"temp={self.generation_temperature}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# COGNITIVE STATE ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class CognitiveStateEngine:
    """
    Computes a fresh CognitiveSnapshot for each incoming request.
    
    Inputs:
      - The user message (text analysis)
      - KB state (how much is known about this topic)
      - Self-model (how well WISDOM has performed in this domain)
      - Domain (coding, science, etc.)
      - Agent mode flag
    
    Output: CognitiveSnapshot that drives all downstream behavior
    """

    def __init__(self) -> None:
        # Question type patterns — used to compute curiosity and cognitive_load
        self._deep_patterns = re.compile(
            r'\b(why|how|explain|describe|compare|analyze|difference|relationship|'
            r'mechanism|principle|theory|design|architecture|implications?)\b',
            re.IGNORECASE,
        )
        self._factual_patterns = re.compile(
            r'\b(what is|who is|when|where|define|list|name|give me|tell me|'
            r'what are|how many|what year|which|show me)\b',
            re.IGNORECASE,
        )
        self._creative_patterns = re.compile(
            r'\b(imagine|create|design|invent|suggest|what if|hypothetically|'
            r'brainstorm|novel|new idea|alternative|creative)\b',
            re.IGNORECASE,
        )
        self._urgency_patterns = re.compile(
            r'\b(quickly|fast|brief|short|simple|just|only|quick|tldr|summarize)\b',
            re.IGNORECASE,
        )
        self._complexity_signals = re.compile(
            r'\b(step by step|walk me through|implement|build|create a|write code|'
            r'algorithm|function|class|analyze|full|complete|detailed|comprehensive)\b',
            re.IGNORECASE,
        )
        logger.info("CognitiveStateEngine initialized")

    def compute(
        self,
        message:      str,
        domain:       str,
        kb=None,
        self_model=None,
        agent_mode:   bool  = False,
        is_multimodal: bool = False,
    ) -> CognitiveSnapshot:
        """
        Compute the cognitive state for this request.
        This is called once at the start of each process() cycle.
        """
        msg_lower = message.lower()
        words     = message.split()
        word_count = len(words)

        # ── UNCERTAINTY ──────────────────────────────────────────────────────
        uncertainty = self._compute_uncertainty(
            message, domain, kb, self_model, msg_lower)

        # ── CURIOSITY ────────────────────────────────────────────────────────
        curiosity = self._compute_curiosity(
            message, domain, kb, msg_lower)

        # ── CONFIDENCE ───────────────────────────────────────────────────────
        confidence = self._compute_confidence(domain, self_model)

        # ── COGNITIVE LOAD ────────────────────────────────────────────────────
        cognitive_load = self._compute_cognitive_load(
            message, word_count, agent_mode, is_multimodal, msg_lower)

        # ── FOCUS ────────────────────────────────────────────────────────────
        focus = self._compute_focus(
            domain, agent_mode, msg_lower, curiosity)

        snapshot = CognitiveSnapshot(
            uncertainty    = uncertainty,
            curiosity      = curiosity,
            confidence     = confidence,
            cognitive_load = cognitive_load,
            focus          = focus,
        )
        logger.info(
            "Cognitive state computed",
            extra={"domain": domain, "state": snapshot.summary()}
        )
        return snapshot

    # ── Individual state computations ─────────────────────────────────────────

    def _compute_uncertainty(
        self, message: str, domain: str, kb, self_model, msg_lower: str
    ) -> float:
        """
        Uncertainty = how confident can WISDOM be about this topic?
        """
        base = 0.35  # Default moderate confidence

        # Domain capability from self-model
        if self_model:
            domain_confidence = self_model.get_domain_confidence(domain)
            # Low domain confidence → high uncertainty
            base += (1.0 - domain_confidence) * 0.3

        # KB depth — more facts = less uncertainty
        if kb:
            keywords = self._extract_keywords(message)
            total_facts = 0
            for kw in keywords[:3]:
                facts = kb.get_about(kw, min_confidence=0.5)
                total_facts += len(facts)
            if total_facts >= 10:
                base -= 0.20
            elif total_facts >= 5:
                base -= 0.10
            elif total_facts == 0:
                base += 0.25   # No KB facts → more uncertain

        # Hedging language in the question itself signals complexity
        hedge_words = {"maybe", "possibly", "might", "could", "unclear",
                       "confused", "not sure", "don't understand", "complex"}
        if any(w in msg_lower for w in hedge_words):
            base += 0.15

        # Novel/philosophical/open topics
        novel_words = {"consciousness", "meaning", "purpose", "feel", "experience",
                       "sentient", "aware", "emotion", "soul", "mind"}
        if any(w in msg_lower for w in novel_words):
            base += 0.30

        return round(max(0.05, min(0.95, base)), 3)

    def _compute_curiosity(
        self, message: str, domain: str, kb, msg_lower: str
    ) -> float:
        """
        Curiosity = how much should WISDOM explore and elaborate?
        """
        base = 0.3

        # Deep question types trigger curiosity
        if self._deep_patterns.search(message):
            base += 0.30
        if self._creative_patterns.search(message):
            base += 0.25

        # Factual lookups do not need exploration
        if self._factual_patterns.search(message):
            base -= 0.20

        # Cross-domain questions trigger curiosity
        cross_domain_words = {"compared", "similar", "different", "like", "analogy",
                               "relationship", "connection", "versus", "vs", "both"}
        if any(w in msg_lower for w in cross_domain_words):
            base += 0.20

        # Novel topic (no KB facts) = curious territory
        if kb:
            keywords = self._extract_keywords(message)
            if keywords:
                first_kw_facts = kb.get_about(keywords[0], min_confidence=0.4)
                if not first_kw_facts:
                    base += 0.15   # Unknown territory → explore

        # Urgency language kills curiosity
        if self._urgency_patterns.search(message):
            base -= 0.25

        return round(max(0.05, min(0.95, base)), 3)

    def _compute_confidence(self, domain: str, self_model) -> float:
        """
        Confidence = WISDOM's performance track record in this domain.
        Distinct from uncertainty (uncertainty is about the topic,
        confidence is about WISDOM's own history with it).
        """
        if not self_model:
            return 0.65   # Neutral default
        return round(
            max(0.1, min(0.95, self_model.get_domain_confidence(domain))),
            3
        )

    def _compute_cognitive_load(
        self,
        message:       str,
        word_count:    int,
        agent_mode:    bool,
        is_multimodal: bool,
        msg_lower:     str,
    ) -> float:
        """
        Cognitive load = how much mental effort does this task require?
        """
        base = 0.30

        # Agent tasks are inherently complex
        if agent_mode:
            base += 0.35

        # Multimodal adds processing complexity
        if is_multimodal:
            base += 0.20

        # Long messages usually mean complex tasks
        if word_count > 50:
            base += 0.15
        elif word_count > 25:
            base += 0.08

        # Explicit complexity signals
        if self._complexity_signals.search(message):
            base += 0.25

        # Multi-part questions (contains "and", numbered lists)
        multi_part = re.search(r'\b(and also|additionally|furthermore|plus|'
                                r'\d\)|\d\.|first.*second|both)\b', msg_lower)
        if multi_part:
            base += 0.15

        # Urgency requests reduce load (user wants simpler output)
        if self._urgency_patterns.search(message):
            base -= 0.15

        return round(max(0.1, min(0.95, base)), 3)

    def _compute_focus(
        self,
        domain:    str,
        agent_mode: bool,
        msg_lower: str,
        curiosity:  float,
    ) -> float:
        """
        Focus = should WISDOM stay narrow or explore broadly?
        High focus → execute, don't elaborate.
        Low focus  → explore, connect, elaborate.
        """
        base = 0.50

        # Agent mode demands high focus
        if agent_mode:
            base += 0.30

        # Domain-specific question = high focus
        if domain != "general":
            base += 0.10

        # Creative/exploratory questions = low focus
        if curiosity > 0.6:
            base -= curiosity * 0.25

        # Task-oriented language = high focus
        task_words = {"implement", "write", "build", "fix", "debug", "create",
                      "generate", "make", "produce", "execute"}
        if any(w in msg_lower for w in task_words):
            base += 0.15

        # Open-ended language = low focus
        open_words = {"think", "feel", "opinion", "thoughts", "perspective",
                      "interesting", "explore", "wonder", "curious about"}
        if any(w in msg_lower for w in open_words):
            base -= 0.15

        return round(max(0.1, min(0.95, base)), 3)

    def _extract_keywords(self, text: str) -> list[str]:
        stop = {"what","when","where","which","that","this","with","from","have",
                "does","about","tell","explain","how","can","you","the","is","are",
                "was","were","a","an","please","me","i","my"}
        return [
            w.strip("?.,!").lower()
            for w in text.split()
            if len(w) > 3 and w.lower() not in stop
        ][:5]
