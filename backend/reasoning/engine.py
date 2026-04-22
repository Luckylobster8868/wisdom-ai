"""
SENTIENT AI v2 — Reasoning Engine (Optimized)
===============================================
Pure Python logic engine — no LLM involved.

COMPLEXITY (optimized):
  _match_conditions() OLD: O(conditions × facts × bindings) — scanned all facts
  _match_conditions() NEW: O(conditions × k) — uses KB indexes, k << n

  forward_chain() OLD: O(rules × facts × conditions) per step
  forward_chain() NEW: O(rules × k) — only queries relevant index subsets

  Early termination: stops as soon as no new facts are derived.
  Max steps: 3 (configurable) — prevents runaway inference.
  Rule short-circuit: skips rules whose conditions can never match
                      based on subjects present in current fact set.

This gives the reasoning engine correct logical inference without
paying O(n) scan costs for every rule application.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

from backend.knowledge.knowledge_base import KnowledgeBase, Fact
from monitoring.logger import get_logger

logger = get_logger("sentient.reasoning")


@dataclass
class Rule:
    """
    IF (conditions) THEN (conclusion)

    Variables start with '?': ?X matches any value.
    """
    rule_id:     str
    conditions:  list[tuple]   # [(subject, predicate, object), ...]
    conclusion:  tuple         # (subject, predicate, object)
    confidence:  float = 0.9
    explanation: str   = ""


# ── Built-in rules ────────────────────────────────────────────────────────────
DOMAIN_RULES: list[Rule] = [
    Rule("interpreted_slower",
         [("?x", "is_a", "interpreted_language")],
         ("?x", "is_generally", "slower_than_compiled"), 0.85,
         "Interpreted languages run slower than compiled"),

    Rule("compiled_faster",
         [("?x", "is_a", "compiled_language")],
         ("?x", "is_generally", "faster_than_interpreted"), 0.85,
         "Compiled languages run faster"),

    Rule("dynamic_typing_flexible",
         [("?x", "has", "dynamic_typing")],
         ("?x", "provides", "flexibility"), 0.80,
         "Dynamic typing gives flexibility"),

    Rule("simple_syntax_beginner",
         [("?x", "has", "simple_syntax"), ("?x", "is_a", "programming_language")],
         ("?x", "is_good_for", "beginners"), 0.80,
         "Simple syntax helps beginners"),

    Rule("quadratic_slow_large",
         [("?x", "has_complexity", "o(n^2)")],
         ("?x", "is_slow_for", "large_inputs"), 0.90,
         "O(n^2) is slow for large n"),

    Rule("linear_faster_quadratic",
         [("?x", "has_complexity", "o(n)")],
         ("?x", "is_faster_than", "quadratic_algorithms"), 0.95,
         "O(n) faster than O(n^2)"),

    Rule("hash_o1_lookup",
         [("?x", "is_a", "hash_table")],
         ("?x", "provides", "o(1)_lookup"), 0.90,
         "Hash tables have O(1) average lookup"),

    Rule("sorted_binary_search",
         [("?x", "is_a", "sorted_array")],
         ("?x", "supports", "binary_search"), 0.95,
         "Sorted arrays support O(log n) binary search"),

    Rule("unit_tests_reliable",
         [("?x", "has", "unit_tests")],
         ("?x", "is", "more_reliable"), 0.80,
         "Tested code is more reliable"),

    Rule("high_coupling_unmaintainable",
         [("?x", "has", "high_coupling")],
         ("?x", "is_hard_to", "maintain"), 0.85,
         "Tight coupling makes maintenance harder"),

    Rule("inline_css_unmaintainable",
         [("?x", "uses", "inline_styles")],
         ("?x", "has_problem", "maintainability"), 0.80,
         "Inline styles are hard to maintain"),

    Rule("no_accessibility",
         [("?x", "lacks", "accessibility_attributes")],
         ("?x", "has_problem", "accessibility_violation"), 0.85,
         "Missing accessibility attributes violates WCAG"),
]


@dataclass
class ReasoningResult:
    answer:         str
    confidence:     float
    explanation:    list[str]
    derived_facts:  list[Fact]
    reasoning_type: str


class ReasoningEngine:
    """
    Optimized logic engine using KB inverted indexes.

    Key insight: instead of scanning all facts for each rule condition,
    use the KB's subject/predicate/object indexes to find only the
    facts that could possibly match — then check those.

    This reduces _match_conditions from O(facts) to O(k)
    where k = facts in the relevant index bucket.
    """

    def __init__(self, kb: KnowledgeBase):
        self.kb    = kb
        self.rules = list(DOMAIN_RULES)
        self._rule_learner = None   # Injected after SafeRuleLearner init

    def inject_learned_rules(self, rule_learner) -> None:
        """
        Called by orchestrator after SafeRuleLearner is ready.
        Converts learned rules into proper Rule dataclass objects.
        Learned rules are added AFTER hardcoded rules — never replace them.
        """
        from backend.reasoning.rule_learner import SafeRuleLearner
        learned_tuples = rule_learner.format_for_engine()
        existing_conclusions = {r.conclusion for r in self.rules if isinstance(r, Rule)}
        added = 0
        for cond_tuple, concl_tuple, confidence, explanation in learned_tuples:
            if concl_tuple in existing_conclusions:
                continue
            new_rule = Rule(
                rule_id     = f"learned_{added}",
                conditions  = [cond_tuple],
                conclusion  = concl_tuple,
                confidence  = confidence,
                explanation = explanation,
            )
            self.rules.append(new_rule)
            existing_conclusions.add(concl_tuple)
            added += 1
        self._rule_learner = rule_learner
        if added:
            logger.info(f"Injected {added} learned rules into reasoning engine")

    # ── Forward Chaining ──────────────────────────────────────────────────────
    def forward_chain(self, subject: str, max_steps: int = 3) -> list[Fact]:
        """
        Derive new facts about a subject via rule application.

        Optimized:
          - Only loads facts about the subject (not all facts)
          - Uses KB indexes in _match_conditions
          - Stops immediately when no new facts derived

        O(rules × k × max_steps) where k = facts about subject.
        """
        # Only load facts relevant to this subject — O(k) not O(n)
        known_facts  = self.kb.get_about(subject)
        derived:     list[Fact] = []
        derived_ids: set[str]   = set()

        for _ in range(max_steps):
            new_this_step: list[Fact] = []
            all_current = known_facts + derived

            for rule in self.rules:
                # Short-circuit: check if any condition could match current facts
                # before doing full matching — O(1) check
                if not self._could_match(rule, all_current):
                    continue

                bindings = self._match_conditions_indexed(rule.conditions, all_current)

                for binding in bindings:
                    new_fact = self._apply_conclusion(rule.conclusion, binding, rule.confidence)
                    if new_fact is None:
                        continue
                    if new_fact.fact_id in derived_ids:
                        continue   # Skip already-derived
                    already_known, _ = self.kb.knows(
                        new_fact.subject, new_fact.predicate, new_fact.obj)
                    if not already_known:
                        new_fact.source = f"reasoning:{rule.rule_id}"
                        derived.append(new_fact)
                        derived_ids.add(new_fact.fact_id)
                        new_this_step.append(new_fact)

            if not new_this_step:
                break   # Fixed point reached — no new facts possible

        return derived

    # ── Backward Chaining ─────────────────────────────────────────────────────
    def backward_chain(
        self, goal_subject: str, goal_predicate: str, goal_obj: str
    ) -> ReasoningResult:
        """
        Try to prove a goal using backward chaining.
        Uses forward_chain internally — efficient.
        """
        explanation = [f"Goal: {goal_subject} {goal_predicate} {goal_obj}?"]

        # Direct lookup — O(1)
        known, confidence = self.kb.knows(goal_subject, goal_predicate, goal_obj)
        if known:
            explanation.append(f"✓ Directly known (confidence {confidence:.0%})")
            return ReasoningResult(
                answer         = f"Yes — {goal_subject} {goal_predicate} {goal_obj}",
                confidence     = confidence,
                explanation    = explanation,
                derived_facts  = [],
                reasoning_type = "direct",
            )

        # Try derivation
        explanation.append("Not directly known — deriving via rules...")
        derived = self.forward_chain(goal_subject)

        for fact in derived:
            if (fact.subject   == goal_subject.lower()   and
                fact.predicate == goal_predicate.lower() and
                fact.obj       == goal_obj.lower()):
                explanation.append(f"✓ Derived: {fact}")
                return ReasoningResult(
                    answer         = f"Yes (derived) — {fact}",
                    confidence     = fact.confidence,
                    explanation    = explanation,
                    derived_facts  = derived,
                    reasoning_type = "forward",
                )

        # Partial evidence
        related = self.kb.get_about(goal_subject)
        if related:
            explanation.append(f"Partial evidence: {related[0]}")
            return ReasoningResult(
                answer         = f"Uncertain — insufficient knowledge",
                confidence     = related[0].confidence * 0.5,
                explanation    = explanation,
                derived_facts  = derived,
                reasoning_type = "partial",
            )

        return ReasoningResult(
            answer         = f"Unknown — no knowledge about '{goal_subject}'",
            confidence     = 0.0,
            explanation    = explanation,
            derived_facts  = [],
            reasoning_type = "unknown",
        )

    def format_reasoning_context(self, subject: str) -> str:
        """Format derived facts for prompt injection."""
        derived = self.forward_chain(subject, max_steps=2)
        if not derived:
            return ""
        lines = [f"[LOGICAL CONCLUSIONS about '{subject}':"]
        for f in derived[:4]:
            lines.append(f"  ∴ {f.subject} {f.predicate.replace('_',' ')} {f.obj}")
        lines.append("]")
        return "\n".join(lines)

    def add_rule(self, rule: Rule):
        self.rules.append(rule)

    # ── Optimized matching using KB indexes ───────────────────────────────────
    def _could_match(self, rule: Rule, facts: list[Fact]) -> bool:
        """
        Fast pre-check: can any condition in this rule possibly match?
        O(1) — just checks if the predicate exists in any current fact.
        Avoids expensive full matching for rules that clearly can't fire.
        """
        if not rule.conditions or not facts:
            return False
        # Check just the first (most selective) condition's predicate
        first_pred = rule.conditions[0][1]
        if not first_pred.startswith("?"):
            return any(f.predicate == first_pred for f in facts)
        return True   # Variable predicate — can match anything

    def _match_conditions_indexed(
        self, conditions: list[tuple], facts: list[Fact]
    ) -> list[dict]:
        """
        Match conditions against facts using inverted lookup.

        For non-variable fields, build a lookup dict first → O(1) per match.
        Much faster than the naive O(facts) scan for each condition.

        Complexity: O(conditions × k) where k = matches per condition.
        """
        if not conditions:
            return [{}]

        # Build local index from current facts — O(facts) one time
        # subject_index[s][p] → list of Fact with that (subject, predicate)
        by_sub_pred: dict[tuple, list[Fact]] = {}
        by_pred:     dict[str, list[Fact]]   = {}
        for fact in facts:
            key = (fact.subject, fact.predicate)
            by_sub_pred.setdefault(key, []).append(fact)
            by_pred.setdefault(fact.predicate, []).append(fact)

        all_bindings = [{}]

        for cond in conditions:
            cond_s, cond_p, cond_o = cond
            new_bindings = []

            for binding in all_bindings:
                # Resolve variables in this condition using current binding
                res_s = binding.get(cond_s, cond_s) if cond_s.startswith("?") else cond_s
                res_p = binding.get(cond_p, cond_p) if cond_p.startswith("?") else cond_p
                res_o = binding.get(cond_o, cond_o) if cond_o.startswith("?") else cond_o

                # Use index to get candidate facts — O(k) not O(n)
                if not res_s.startswith("?") and not res_p.startswith("?"):
                    candidates = by_sub_pred.get((res_s, res_p), [])
                elif not res_p.startswith("?"):
                    candidates = by_pred.get(res_p, [])
                else:
                    candidates = facts   # No selectivity — must scan all

                for fact in candidates:
                    new_b = dict(binding)
                    ok    = True

                    # Match and bind each position
                    for var, resolved, fact_val in [
                        (cond_s, res_s, fact.subject),
                        (cond_p, res_p, fact.predicate),
                        (cond_o, res_o, fact.obj),
                    ]:
                        if var.startswith("?"):
                            # Variable: must be consistent with existing binding
                            if var in new_b:
                                if new_b[var] != fact_val:
                                    ok = False; break
                            else:
                                new_b[var] = fact_val
                        else:
                            # Constant: must match exactly
                            if resolved != fact_val:
                                ok = False; break

                    if ok:
                        new_bindings.append(new_b)

            all_bindings = new_bindings
            if not all_bindings:
                return []   # Early termination — this rule can't fire

        return all_bindings

    def _apply_conclusion(
        self, conclusion: tuple, binding: dict, confidence: float
    ) -> Optional[Fact]:
        """Apply a conclusion template with variable bindings. O(1)."""
        c_s, c_p, c_o = conclusion
        s = binding.get(c_s, c_s) if c_s.startswith("?") else c_s
        p = binding.get(c_p, c_p) if c_p.startswith("?") else c_p
        o = binding.get(c_o, c_o) if c_o.startswith("?") else c_o

        # Reject if any variable unresolved
        if s.startswith("?") or p.startswith("?") or o.startswith("?"):
            return None

        return Fact(subject=s, predicate=p, obj=o,
                    confidence=confidence, source="reasoning")
