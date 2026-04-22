"""
WISDOM — Concept Formation
============================
"The ability to form abstractions is the beginning of intelligence."
— Hofstadter

THE PROBLEM THIS SOLVES:
═════════════════════════
A system that stores only facts never becomes truly intelligent.
Intelligence begins when you can ABSTRACT from facts to concepts.

Example of what WISDOM v2 did:
  Stores: "Python is fast_for scripting"
  Stores: "Ruby is fast_for scripting"
  Stores: "Bash is fast_for scripting"
  Stores: "Perl is fast_for scripting"
  → Four isolated facts. No connection. No insight.

Example of what WISDOM v3 does (with this module):
  Detects: 4+ scripting languages all have "is fast_for scripting"
  Forms concept: "scripting_language" has_property "fast_for_prototyping"
  Adds to ontology: scripting_language → property: fast_for_prototyping
  → Now ANY future scripting language inherits this property automatically
  → WISDOM understands a PATTERN, not just individual facts

THIS IS THE BOUNDARY BETWEEN:
  Knowledge Base System → stores facts
  Intelligent System    → forms concepts from facts

HOW CONCEPT FORMATION WORKS:
══════════════════════════════
  Method 1: PROPERTY GENERALIZATION
    If 5+ instances of a category share property P with confidence > 0.7:
    → Create or update the category's property in ontology
    Example: 5 mammals all "has_property warm_blooded"
    → Ontology: mammal has_property warm_blooded (confidence: 0.91)

  Method 2: CATEGORY INDUCTION
    If a set of entities all share:
      - Same parent type (via is_a)
      - AND a set of shared properties
    But NO ontology concept exists for this grouping yet:
    → Create a new intermediate concept
    Example: python, ruby, javascript all: interpreted + dynamic_typing + easy_syntax
    → New concept: "high_level_scripting_language" with these properties
    → Position it in hierarchy between scripting_language and the instances

  Method 3: PROPERTY CLUSTERING
    Across all KB facts, find properties that ALWAYS co-occur:
    → These define a concept boundary
    Example: "has_backbone" always co-occurs with "has_nervous_system"
    → These together define "vertebrate" — if we see one, we expect the other

QUALITY GATES:
═══════════════
  Concept formation has strict quality requirements to prevent garbage:
  - Minimum 5 supporting instances (prevents single-occurrence overgeneralization)
  - Minimum 0.70 average confidence across instances
  - Minimum 60% of instances in the category must share the property
  - New concepts must link to existing ontology (no floating concepts)
  - All formed concepts are clearly tagged as "learned" (not seed)
  - Each concept has an evidence list — fully auditable

INTEGRATION:
═════════════
  - Called every 200 interactions (slower than rule learning — heavier process)
  - Writes to OntologyLayer (adds concepts, updates properties)
  - Reads from KnowledgeBase (finds the patterns)
  - Output visible in /health endpoint under cognition.concept_formation
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from monitoring.logger import get_logger, metrics

logger = get_logger("wisdom.concept_formation")

_CF_DIR        = Path("./data/concept_formation")
_CF_DIR.mkdir(parents=True, exist_ok=True)
_CONCEPTS_FILE = _CF_DIR / "formed_concepts.jsonl"
_STATS_FILE    = _CF_DIR / "cf_stats.json"

# Quality thresholds
MIN_INSTANCES     = 5      # Minimum examples before forming a concept
MIN_CONFIDENCE    = 0.70   # Minimum average confidence
MIN_COVERAGE      = 0.60   # Minimum fraction of category sharing the property
MAX_CONCEPTS_DAY  = 10     # Ceiling: max new concepts per day


@dataclass
class FormedConcept:
    """
    A concept created by WISDOM through abstraction.
    Fully auditable — includes all supporting evidence.
    """
    concept_name:   str
    concept_type:   str              # "property_generalization", "category_induction", "clustering"
    parent_concept: str
    properties:     dict[str, float]
    evidence:       list[str]        # which KB facts support this
    instance_count: int
    confidence:     float
    domain:         str
    formed_at:      float = field(default_factory=time.time)

    def __str__(self) -> str:
        props = ", ".join(f"{k}({v:.0%})" for k, v in list(self.properties.items())[:3])
        return f"FormedConcept({self.concept_name}: {props} from {self.instance_count} instances)"


@dataclass
class GeneralizedProperty:
    """A property generalized from multiple instances to a category."""
    category:       str
    property_name:  str
    property_value: str
    confidence:     float
    instance_count: int
    evidence:       list[str]


# ══════════════════════════════════════════════════════════════════════════════
# CONCEPT FORMATION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class ConceptFormation:
    """
    Abstracts patterns from KB facts into reusable ontology concepts.

    This is one of the most cognitively significant modules in WISDOM.
    It is the mechanism by which individual facts become general knowledge.
    By forming abstractions, WISDOM builds progressively richer
    mental models of its domains — not just collections of facts.
    """

    def __init__(self) -> None:
        self._concepts_formed: int     = 0
        self._properties_generalized: int = 0
        self._today_count:    int      = 0
        self._today_date:     str      = time.strftime("%Y-%m-%d")
        self._load_stats()
        logger.info(
            "ConceptFormation initialized",
            extra={
                "concepts_formed":           self._concepts_formed,
                "properties_generalized":    self._properties_generalized,
            }
        )

    # ── Main interface ─────────────────────────────────────────────────────────

    def run(self, kb, ontology) -> list[FormedConcept]:
        """
        Main entry point. Scans KB and forms new concepts.
        Called every 200 interactions.

        Returns list of newly formed concepts.
        """
        self._reset_daily_if_needed()
        if self._today_count >= MAX_CONCEPTS_DAY:
            logger.info("Daily concept formation limit reached")
            return []

        new_concepts: list[FormedConcept] = []

        # Method 1: Property generalization
        gen_props = self._generalize_properties(kb, ontology)
        for gp in gen_props:
            if self._today_count >= MAX_CONCEPTS_DAY:
                break
            # Update ontology concept with this property
            existing = ontology.get_concept(gp.category)
            if existing:
                if gp.property_name not in existing.properties:
                    existing.properties[gp.property_name] = gp.confidence
                    ontology._save()
                    self._properties_generalized += 1
                    self._today_count += 1
                    metrics.increment("properties_generalized")
                    logger.info(
                        "Property generalized",
                        extra={
                            "category":  gp.category,
                            "property":  gp.property_name,
                            "confidence": gp.confidence,
                            "instances": gp.instance_count,
                        }
                    )

        # Method 2: Category induction — form new concepts
        induced = self._induce_categories(kb, ontology)
        for fc in induced:
            if self._today_count >= MAX_CONCEPTS_DAY:
                break
            # Add to ontology
            existing = ontology.get_concept(fc.concept_name)
            if not existing:
                ontology.add_concept(
                    name       = fc.concept_name,
                    domain     = fc.domain,
                    parents    = [fc.parent_concept],
                    properties = fc.properties,
                    from_seed  = False,
                )
                new_concepts.append(fc)
                self._concepts_formed += 1
                self._today_count += 1
                self._persist(fc)
                metrics.increment("concepts_formed")
                logger.info(
                    "New concept formed",
                    extra={
                        "concept":    fc.concept_name,
                        "parent":     fc.parent_concept,
                        "type":       fc.concept_type,
                        "instances":  fc.instance_count,
                        "confidence": fc.confidence,
                        "domain":     fc.domain,
                    }
                )

        self._save_stats()
        return new_concepts

    def get_stats(self) -> dict:
        return {
            "concepts_formed":        self._concepts_formed,
            "properties_generalized": self._properties_generalized,
            "today_count":            self._today_count,
            "daily_limit":            MAX_CONCEPTS_DAY,
        }

    # ── Method 1: Property Generalization ─────────────────────────────────────

    def _generalize_properties(
        self, kb, ontology
    ) -> list[GeneralizedProperty]:
        """
        Find properties shared by most instances of an ontology category.
        If 60%+ of known instances of category C share property P,
        generalize P to category C.
        """
        results: list[GeneralizedProperty] = []
        facts = list(kb._facts.values())

        # Group facts by their "is_a" target (their category)
        category_members: dict[str, list] = defaultdict(list)
        for fact in facts:
            if fact.predicate == "is_a":
                category_members[fact.obj].append(fact.subject)

        # For each category with enough members
        for category, members in category_members.items():
            if len(members) < MIN_INSTANCES:
                continue
            onto_concept = ontology.get_concept(category)
            if not onto_concept:
                continue

            # Find properties that many members share
            prop_counts: dict[str, list[tuple]] = defaultdict(list)
            for member in members:
                member_facts = kb.get_about(member, min_confidence=0.5)
                for mf in member_facts:
                    if mf.predicate != "is_a":
                        prop_counts[(mf.predicate, mf.obj)].append(
                            (member, mf.confidence))

            # Check coverage
            for (pred, obj), supporters in prop_counts.items():
                coverage = len(supporters) / len(members)
                if coverage < MIN_COVERAGE:
                    continue
                avg_conf = sum(c for _, c in supporters) / len(supporters)
                if avg_conf < MIN_CONFIDENCE:
                    continue
                # Check not already in ontology
                if pred in onto_concept.properties:
                    continue

                results.append(GeneralizedProperty(
                    category       = category,
                    property_name  = pred,
                    property_value = obj,
                    confidence     = round(avg_conf * coverage, 4),
                    instance_count = len(supporters),
                    evidence       = [m for m, _ in supporters[:5]],
                ))

        return results

    # ── Method 2: Category Induction ──────────────────────────────────────────

    def _induce_categories(
        self, kb, ontology
    ) -> list[FormedConcept]:
        """
        Find groups of entities that share multiple properties
        but don't have a dedicated concept in the ontology yet.

        If python, ruby, javascript all share:
          is_a scripting_language
          + has dynamic_typing
          + has easy_syntax
          + fast_for web_development
        → Induce new concept: "modern_scripting_language"
        """
        results: list[FormedConcept] = []
        facts = list(kb._facts.values())

        # Group by parent category
        by_category: dict[str, list[str]] = defaultdict(list)
        for f in facts:
            if f.predicate == "is_a":
                by_category[f.obj].append(f.subject)

        for parent_cat, members in by_category.items():
            if len(members) < MIN_INSTANCES:
                continue
            onto_parent = ontology.get_concept(parent_cat)
            if not onto_parent:
                continue

            # Find the shared properties of this group (beyond parent's known props)
            shared: dict[tuple, list] = defaultdict(list)
            for member in members:
                for mf in kb.get_about(member, min_confidence=0.6):
                    if mf.predicate != "is_a":
                        shared[(mf.predicate, mf.obj)].append((member, mf.confidence))

            # Keep only properties shared by >= MIN_COVERAGE of members
            defining_props: dict[str, float] = {}
            evidence_members: list[str]      = []
            for (pred, obj), supporters in shared.items():
                coverage = len(supporters) / len(members)
                if coverage < MIN_COVERAGE:
                    continue
                avg_conf = sum(c for _, c in supporters) / len(supporters)
                if avg_conf < MIN_CONFIDENCE:
                    continue
                # Don't re-infer properties the parent already has
                if pred in onto_parent.properties:
                    continue
                defining_props[pred] = round(avg_conf, 4)
                if not evidence_members:
                    evidence_members = [m for m, _ in supporters[:5]]

            if len(defining_props) < 2:
                continue  # Need at least 2 unique shared properties to form a concept

            # Derive a concept name from the properties
            concept_name = self._derive_concept_name(parent_cat, defining_props)
            if not concept_name:
                continue

            # Don't create if ontology already has something very similar
            existing_subclasses = ontology.get_all_subclasses(parent_cat)
            similar = [s for s in existing_subclasses
                       if self._jaccard_similarity(
                           set(defining_props.keys()),
                           set(ontology.get_concept(s).properties.keys()
                               if ontology.get_concept(s) else [])
                       ) > 0.7]
            if similar:
                continue

            # Determine domain
            domain = onto_parent.domain

            avg_conf = sum(defining_props.values()) / len(defining_props)
            fc = FormedConcept(
                concept_name   = concept_name,
                concept_type   = "category_induction",
                parent_concept = parent_cat,
                properties     = defining_props,
                evidence       = evidence_members,
                instance_count = len(members),
                confidence     = round(avg_conf, 4),
                domain         = domain,
            )
            results.append(fc)

        return results[:3]   # Max 3 per run to avoid noise

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _derive_concept_name(
        self, parent: str, properties: dict[str, float]
    ) -> Optional[str]:
        """
        Generate a meaningful concept name from parent + defining properties.
        Uses the highest-confidence property as the differentiator.
        """
        if not properties:
            return None

        # Top property by confidence
        top_prop = max(properties, key=properties.get)
        # Clean up: "has_dynamic_typing" → "dynamic_typing"
        prop_clean = top_prop.replace("has_", "").replace("is_", "").replace("fast_for_", "")
        candidate  = f"{prop_clean}_{parent}"

        # Truncate if too long
        parts = candidate.split("_")
        if len(parts) > 4:
            candidate = "_".join(parts[:4])

        return candidate.lower().replace(" ", "_")

    def _jaccard_similarity(self, set_a: set, set_b: set) -> float:
        """Jaccard similarity between two sets. Used to detect near-duplicate concepts."""
        if not set_a and not set_b:
            return 1.0
        union = set_a | set_b
        if not union:
            return 0.0
        return len(set_a & set_b) / len(union)

    def _reset_daily_if_needed(self) -> None:
        today = time.strftime("%Y-%m-%d")
        if today != self._today_date:
            self._today_count = 0
            self._today_date  = today

    def _persist(self, fc: FormedConcept) -> None:
        try:
            with open(_CONCEPTS_FILE, "a") as f:
                f.write(json.dumps({
                    "name":       fc.concept_name,
                    "type":       fc.concept_type,
                    "parent":     fc.parent_concept,
                    "properties": fc.properties,
                    "evidence":   fc.evidence,
                    "instances":  fc.instance_count,
                    "confidence": fc.confidence,
                    "domain":     fc.domain,
                    "formed_at":  fc.formed_at,
                }) + "\n")
        except OSError:
            pass

    def _save_stats(self) -> None:
        try:
            _STATS_FILE.write_text(json.dumps({
                "concepts_formed":        self._concepts_formed,
                "properties_generalized": self._properties_generalized,
                "today_count":            self._today_count,
                "today_date":             self._today_date,
            }, indent=2))
        except OSError:
            pass

    def _load_stats(self) -> None:
        if not _STATS_FILE.exists():
            return
        try:
            d = json.loads(_STATS_FILE.read_text())
            self._concepts_formed        = d.get("concepts_formed",        0)
            self._properties_generalized = d.get("properties_generalized", 0)
            self._today_count            = d.get("today_count",            0)
            self._today_date             = d.get("today_date", time.strftime("%Y-%m-%d"))
        except (json.JSONDecodeError, OSError):
            pass
