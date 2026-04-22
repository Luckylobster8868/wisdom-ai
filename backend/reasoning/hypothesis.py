"""
SENTIENT AI v2 — Hypothesis Generator
=======================================
"The great tragedy of science — the slaying of a beautiful hypothesis
 by an ugly fact." — Thomas Huxley

PROBLEM THIS SOLVES:
  Classic Expert System: KB gap → "I don't know" → dead end
  This module:           KB gap → generate plausible hypothesis
                         → clearly labeled, falsifiable, evidence-based

THREE METHODS:

  1. GAP DETECTION
     A and B are similar → A has property P → B might too
     Example: Python has dynamic_typing, Ruby is similar to Python
     → Hypothesis: "Ruby may also have dynamic_typing"

  2. INDUCTIVE GENERALIZATION
     5+ instances share a property → generalize to category
     Example: python/ruby/bash/perl/js all are scripting_language + fast_for prototyping
     → Hypothesis: "Scripting languages are generally fast for prototyping"

  3. CAUSAL CHAIN EXTENSION
     A causes B, B causes C → maybe A indirectly causes C
     Example: poor_sleep causes fatigue, fatigue causes errors
     → Hypothesis: "poor_sleep may indirectly cause errors"

SAFETY: All hypotheses are ALWAYS labeled with:
  - Type (gap / inductive / causal)
  - Confidence (0.0–1.0)  
  - Falsification condition (how to test it)
  NEVER presented as established facts.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from monitoring.logger import get_logger

logger = get_logger("sentient.hypothesis")


@dataclass
class Hypothesis:
    statement:       str
    hypothesis_type: str      # gap | inductive | causal
    confidence:      float
    evidence_count:  int
    reasoning:       str
    falsification:   str
    domain:          str  = "general"
    created_at:      float = field(default_factory=time.time)

    @property
    def label(self) -> str:
        return f"[HYPOTHESIS — {self.hypothesis_type}, {self.confidence:.0%} plausibility]"

    def format_for_prompt(self) -> str:
        return (
            f"{self.label}\n"
            f"Hypothesis: {self.statement}\n"
            f"Reasoning:  {self.reasoning}\n"
            f"To verify:  {self.falsification}"
        )

    def format_brief(self) -> str:
        return f"? {self.statement} ({self.confidence:.0%} plausible)"


class HypothesisGenerator:
    """
    Generates novel, labeled hypotheses from KB patterns.
    Enables reasoning about things not explicitly in KB.
    All outputs clearly marked as hypotheses, never as facts.
    """

    def __init__(self) -> None:
        self._count = 0
        logger.info("HypothesisGenerator initialized")

    def generate_for_query(
        self, query: str, kb, domain: str = "general"
    ) -> list[Hypothesis]:
        """Generate up to 3 hypotheses relevant to this query."""
        stop = {"what","when","where","which","that","this","with","from",
                "have","does","about","tell","explain","help","how","can",
                "you","the","please","give","show","me","i","my","is","are"}
        concepts = [
            w.strip("?.,!").lower()
            for w in query.split()
            if len(w) > 3 and w.lower() not in stop
        ][:5]

        if not concepts:
            return []

        hyps: list[Hypothesis] = []
        hyps += self._gap(concepts, kb, domain)
        hyps += self._inductive(concepts, kb, domain)
        hyps += self._causal(concepts, kb, domain)

        # Sort by confidence, deduplicate by statement
        seen = set()
        unique = []
        for h in sorted(hyps, key=lambda x: x.confidence, reverse=True):
            key = h.statement[:60]
            if key not in seen:
                seen.add(key)
                unique.append(h)

        result = unique[:3]
        self._count += len(result)
        return result

    def format_for_prompt(self, hyps: list[Hypothesis]) -> str:
        if not hyps:
            return ""
        lines = ["BEYOND CURRENT KNOWLEDGE (hypotheses — not established facts):"]
        for h in hyps[:2]:
            lines.append(f"  {h.format_brief()}")
            lines.append(f"  Basis: {h.reasoning[:120]}")
        return "\n".join(lines)

    def stats(self) -> dict:
        return {"hypotheses_generated": self._count}

    # ── Method 1: Gap Detection ────────────────────────────────────────────────

    def _gap(self, concepts: list[str], kb, domain: str) -> list[Hypothesis]:
        hyps: list[Hypothesis] = []
        all_facts = list(kb._facts.values())

        for concept in concepts:
            c_facts = kb.get_about(concept, min_confidence=0.5)
            if not c_facts:
                continue
            known_preds = {f.predicate for f in c_facts}

            # Find similar subjects
            similar: set[str] = set()
            for cf in c_facts:
                for of in all_facts:
                    if (of.predicate == cf.predicate and
                            of.obj == cf.obj and
                            of.subject != concept):
                        similar.add(of.subject)

            for sim in list(similar)[:3]:
                sim_facts = kb.get_about(sim, min_confidence=0.5)
                for sf in sim_facts:
                    if sf.predicate not in known_preds:
                        hyps.append(Hypothesis(
                            statement      = f"{concept} may also {sf.predicate.replace('_',' ')} {sf.obj.replace('_',' ')}",
                            hypothesis_type= "gap",
                            confidence     = sf.confidence * 0.60,
                            evidence_count = len(c_facts),
                            reasoning      = (
                                f"{concept} and {sim} share {len(known_preds & {sf.predicate})+1} "
                                f"properties. {sim} {sf.predicate.replace('_',' ')} {sf.obj}, "
                                f"so {concept} might too."
                            ),
                            falsification  = f"Test whether {concept} actually {sf.predicate.replace('_',' ')} {sf.obj}",
                            domain         = domain,
                        ))
        return hyps[:3]

    # ── Method 2: Inductive Generalization ────────────────────────────────────

    def _inductive(self, concepts: list[str], kb, domain: str) -> list[Hypothesis]:
        hyps: list[Hypothesis] = []
        all_facts = list(kb._facts.values())

        # Count (predicate, obj) pairs
        pred_obj_subjects: dict[tuple, list] = defaultdict(list)
        for f in all_facts:
            pred_obj_subjects[(f.predicate, f.obj)].append(f.subject)

        for (pred, obj), subjects in pred_obj_subjects.items():
            if len(subjects) < 3:
                continue

            # What category do they share?
            cats: dict[str, int] = defaultdict(int)
            for s in subjects:
                for sf in kb.get_about(s, min_confidence=0.6):
                    if sf.predicate == "is_a":
                        cats[sf.obj] += 1

            if not cats:
                continue
            best_cat = max(cats, key=cats.get)
            cat_count = cats[best_cat]

            if cat_count >= 3:
                conf = min(0.82, (cat_count / len(subjects)) * 0.88)
                hyps.append(Hypothesis(
                    statement      = (
                        f"Things that are {best_cat.replace('_',' ')} "
                        f"generally {pred.replace('_',' ')} {obj.replace('_',' ')}"
                    ),
                    hypothesis_type= "inductive",
                    confidence     = conf,
                    evidence_count = len(subjects),
                    reasoning      = (
                        f"Observed {len(subjects)} instances of {best_cat} "
                        f"with this property: {', '.join(subjects[:4])}."
                    ),
                    falsification  = (
                        f"Find a {best_cat.replace('_',' ')} that does NOT "
                        f"{pred.replace('_',' ')} {obj.replace('_',' ')}"
                    ),
                    domain         = domain,
                ))
        return hyps[:2]

    # ── Method 3: Causal Chain ─────────────────────────────────────────────────

    def _causal(self, concepts: list[str], kb, domain: str) -> list[Hypothesis]:
        hyps: list[Hypothesis] = []
        causal_preds = {"causes","leads_to","results_in","produces","enables","prevents"}
        all_facts    = list(kb._facts.values())
        causal_facts = [f for f in all_facts if f.predicate in causal_preds]

        if len(causal_facts) < 2:
            return []

        # Build causal graph
        causes: dict[str, list[tuple]] = defaultdict(list)
        for f in causal_facts:
            causes[f.subject].append((f.predicate, f.obj, f.confidence))

        for concept in concepts:
            if concept not in causes:
                continue
            for pred1, intermediate, conf1 in causes[concept]:
                if intermediate not in causes:
                    continue
                for pred2, final, conf2 in causes[intermediate]:
                    if final != concept:
                        hyps.append(Hypothesis(
                            statement      = f"{concept} may indirectly {pred2.replace('_',' ')} {final.replace('_',' ')}",
                            hypothesis_type= "causal",
                            confidence     = conf1 * conf2 * 0.70,
                            evidence_count = 2,
                            reasoning      = (
                                f"Causal chain: {concept} {pred1.replace('_',' ')} {intermediate} "
                                f"→ {intermediate} {pred2.replace('_',' ')} {final}."
                            ),
                            falsification  = (
                                f"Test: does {concept} affect {final} "
                                f"only through {intermediate}, or also directly?"
                            ),
                            domain         = domain,
                        ))
        return hyps[:2]
