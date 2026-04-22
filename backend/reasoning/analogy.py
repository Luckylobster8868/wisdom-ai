"""
SENTIENT AI v2 — Analogical Reasoning Engine
=============================================
"Analogy is the core of cognition." — Hofstadter & Sander (2013)
  Also: Russell & Norvig AIMA Ch.19 — Learning by Analogy

PROBLEM THIS SOLVES:
  Logic alone: derives only what rules explicitly allow.
  Analogy:     transfers knowledge across domains creatively.

HOW IT WORKS:
  1. Find structural similarity between two domains
     "Water flows from high to low pressure"
     "Electricity flows from high to low voltage"
     → Both follow the same STRUCTURE even though the substance differs

  2. Use that mapping to explain unknown concepts
     "How does current work?"
     → Analogy: current is like water flow
     → Explanation: "voltage pushes electrons like pressure pushes water"

  3. Generate creative hypotheses
     "Trees grow stronger with wind resistance"
     → Analogy: evolution ↔ machine learning
     → Hypothesis: "models may become more robust with adversarial training"

BUG THAT WAS FIXED:
  Previous version: _relevance_score normalized by mapping count
  → "neural_network" scored 0.18 < threshold 0.3 → not found
  
  Fix: relevance() checks DOMAIN NAMES too (not just mapping concepts)
  "neural_network" → contains "neural" → found in "biological_neuron" domain
  Also lowered threshold to 0.1 (score is per-mapping, not total)
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from monitoring.logger import get_logger

logger = get_logger("sentient.analogy")


@dataclass
class ConceptMapping:
    source_concept: str
    target_concept: str
    relation_type:  str    # "is_like", "behaves_like", "structured_like"
    confidence:     float


@dataclass
class Analogy:
    source_domain:  str
    target_domain:  str
    mappings:       list[ConceptMapping]
    strength:       float
    inferred_facts: list[str]
    created_at:     float = field(default_factory=time.time)

    @property
    def is_strong(self) -> bool:
        return self.strength >= 0.65

    def format_for_prompt(self) -> str:
        if not self.is_strong:
            return ""
        lines = [
            f"[ANALOGICAL INSIGHT — {self.strength:.0%} confidence]",
            f"Structural similarity: {self.source_domain} ↔ {self.target_domain}",
        ]
        for m in self.mappings[:3]:
            lines.append(f"  {m.source_concept} corresponds to {m.target_concept}")
        if self.inferred_facts:
            lines.append("Can infer (hypothesis, not confirmed fact):")
            for f in self.inferred_facts[:2]:
                lines.append(f"  → {f}")
        return "\n".join(lines)


# 10 seed analogies — structural mappings humans use to explain complex ideas
SEED_ANALOGIES = [
    {
        "source": "water_flow",
        "target": "electrical_current",
        "keywords": ["water", "electricity", "current", "voltage", "circuit", "wire", "resistance"],
        "mappings": [
            ("water",        "electric_charge",  "behaves_like"),
            ("pipe",         "wire",             "structured_like"),
            ("pressure",     "voltage",          "is_like"),
            ("flow_rate",    "current",          "is_like"),
            ("narrow_pipe",  "resistor",         "structured_like"),
        ],
        "strength": 0.92,
        "inferred": ["voltage drives current like pressure drives water flow"],
    },
    {
        "source": "solar_system",
        "target": "atom",
        "keywords": ["atom", "electron", "nucleus", "proton", "orbit", "solar", "planet", "star"],
        "mappings": [
            ("sun",          "nucleus",              "structured_like"),
            ("planet",       "electron",             "behaves_like"),
            ("gravity",      "electromagnetic_force","is_like"),
            ("orbit",        "electron_shell",       "structured_like"),
        ],
        "strength": 0.78,
        "inferred": ["electrons orbit nucleus like planets orbit the sun"],
    },
    {
        "source": "human_memory",
        "target": "computer_memory",
        "keywords": ["memory", "remember", "forget", "recall", "store", "RAM", "disk", "storage", "cache"],
        "mappings": [
            ("short_term_memory", "RAM",             "is_like"),
            ("long_term_memory",  "hard_drive",      "is_like"),
            ("forgetting",        "memory_deletion", "behaves_like"),
            ("recall",            "data_retrieval",  "behaves_like"),
            ("learning",          "writing_to_disk", "is_like"),
        ],
        "strength": 0.85,
        "inferred": ["RAM stores active data like short-term memory holds current thoughts"],
    },
    {
        "source": "biological_neuron",
        "target": "artificial_neuron",
        "keywords": [
            "neuron", "neural", "synapse", "dendrite", "axon", "brain", "network",
            "deep_learning", "activation", "weight", "perceptron", "biological",
        ],
        "mappings": [
            ("dendrite",           "input_weights",        "structured_like"),
            ("cell_body",          "activation_function",  "behaves_like"),
            ("axon",               "output",               "structured_like"),
            ("synapse_strength",   "weight",               "is_like"),
            ("firing_threshold",   "activation_threshold", "is_like"),
        ],
        "strength": 0.90,
        "inferred": [
            "artificial neural networks are inspired by biological neurons",
            "training adjusts weights like synaptic plasticity adjusts synapse strength",
        ],
    },
    {
        "source": "natural_language",
        "target": "programming_language",
        "keywords": [
            "language", "grammar", "syntax", "vocabulary", "sentence", "translation",
            "compiler", "interpreter", "code", "program", "semantic",
        ],
        "mappings": [
            ("grammar",     "syntax",      "is_like"),
            ("vocabulary",  "keywords",    "is_like"),
            ("sentence",    "statement",   "structured_like"),
            ("paragraph",   "function",    "structured_like"),
            ("meaning",     "semantics",   "is_like"),
            ("translation", "compilation", "behaves_like"),
        ],
        "strength": 0.88,
        "inferred": ["programming languages have grammar (syntax) like natural languages"],
    },
    {
        "source": "factory_assembly_line",
        "target": "software_pipeline",
        "keywords": [
            "pipeline", "factory", "assembly", "worker", "bottleneck", "throughput",
            "process", "workflow", "stage", "queue", "batch",
        ],
        "mappings": [
            ("raw_material",  "input_data",            "is_like"),
            ("worker",        "processing_function",   "behaves_like"),
            ("quality_check", "validation",            "behaves_like"),
            ("finished_good", "output",                "is_like"),
            ("bottleneck",    "performance_bottleneck","is_like"),
        ],
        "strength": 0.82,
        "inferred": ["software pipelines process data like assembly lines process materials"],
    },
    {
        "source": "tree_structure",
        "target": "file_system",
        "keywords": [
            "tree", "file", "folder", "directory", "root", "branch", "leaf",
            "hierarchy", "path", "node", "parent", "child",
        ],
        "mappings": [
            ("root",    "root_directory", "structured_like"),
            ("branch",  "subdirectory",  "structured_like"),
            ("leaf",    "file",          "structured_like"),
            ("pruning", "deletion",      "behaves_like"),
        ],
        "strength": 0.95,
        "inferred": ["directory hierarchy is a tree structure"],
    },
    {
        "source": "immune_system",
        "target": "cybersecurity",
        "keywords": [
            "security", "virus", "malware", "firewall", "attack", "defense",
            "antivirus", "threat", "patch", "vulnerability", "immune",
        ],
        "mappings": [
            ("antibody",      "firewall_rule",      "behaves_like"),
            ("pathogen",      "malware",            "is_like"),
            ("memory_cell",   "threat_signature",   "behaves_like"),
            ("inflammation",  "incident_response",  "is_like"),
            ("vaccination",   "security_patch",     "behaves_like"),
        ],
        "strength": 0.80,
        "inferred": ["antivirus software acts like antibodies — recognizes and neutralizes threats"],
    },
    {
        "source": "recipe",
        "target": "algorithm",
        "keywords": [
            "algorithm", "recipe", "step", "instruction", "input", "output",
            "procedure", "method", "process", "ingredient", "cooking",
        ],
        "mappings": [
            ("ingredients",  "inputs",       "is_like"),
            ("steps",        "instructions", "structured_like"),
            ("cooking_time", "time_complexity","is_like"),
            ("serving",      "output",       "is_like"),
        ],
        "strength": 0.87,
        "inferred": ["an algorithm is a recipe for solving a computational problem"],
    },
    {
        "source": "evolution",
        "target": "machine_learning",
        "keywords": [
            "evolution", "learning", "training", "fitness", "selection",
            "mutation", "generation", "epoch", "gradient", "optimization",
            "model", "species", "adapt",
        ],
        "mappings": [
            ("mutation",           "random_perturbation", "behaves_like"),
            ("natural_selection",  "gradient_descent",    "behaves_like"),
            ("fitness",            "loss_function",       "is_like"),
            ("generation",         "epoch",               "is_like"),
            ("species",            "model_architecture",  "is_like"),
            ("environment",        "training_data",       "is_like"),
        ],
        "strength": 0.83,
        "inferred": [
            "training a model is like evolution — bad variants die, good ones survive",
            "gradient descent selects better weights like natural selection favors fitness",
        ],
    },
]


class AnalogyEngine:
    """
    Finds and applies structural analogies for creative reasoning.

    Key fix from previous version:
    - find_analogy() now matches KEYWORDS and DOMAIN NAMES,
      not just exact concept substring matches.
    - Threshold lowered to 0.1 (score is normalized per-mapping).
    """

    def __init__(self) -> None:
        self._analogies: list[Analogy] = self._load_seeds()
        self._cache:     dict[str, Analogy] = {}
        logger.info("AnalogyEngine initialized",
                    extra={"seed_analogies": len(self._analogies)})

    # ── Public ─────────────────────────────────────────────────────────────────

    def find_analogy(self, concept: str, kb=None) -> Optional[Analogy]:
        """
        Find best analogy for a concept.
        Matches against: domain names, keywords list, and mapping concepts.
        """
        key = concept.lower().replace(" ", "_")

        if key in self._cache:
            return self._cache[key]

        best:       Optional[Analogy] = None
        best_score: float             = -1.0

        for analogy in self._analogies:
            score = self._score(key, analogy)
            if score > best_score:
                best_score = score
                best       = analogy

        # Threshold 0.1 — score is normalized per mapping count
        if best and best_score >= 0.1:
            self._cache[key] = best
            return best

        # Try KB-derived as fallback
        if kb:
            derived = self._from_kb(key, kb)
            if derived:
                self._cache[key] = derived
                return derived

        return None

    def format_creative_context(self, query: str, domain: str = "") -> str:
        """Format best relevant analogy for prompt injection."""
        query_lower = query.lower()
        best:       Optional[Analogy] = None
        best_score: float             = -1.0

        for analogy in self._analogies:
            # Score against query words
            for word in query_lower.replace("_", " ").split():
                if len(word) > 3:
                    s = self._score(word, analogy)
                    if s > best_score:
                        best_score = s
                        best       = analogy

        if best and best_score >= 0.1 and best.is_strong:
            return best.format_for_prompt()
        return ""

    def find_cross_domain_connection(
        self, concept_a: str, concept_b: str
    ) -> Optional[str]:
        """Return human-readable cross-domain connection if found."""
        a = concept_a.lower().replace(" ", "_")
        b = concept_b.lower().replace(" ", "_")
        for analogy in self._analogies:
            a_match = self._score(a, analogy) > 0.05
            b_match = self._score(b, analogy) > 0.05
            if a_match and b_match and analogy.strength >= 0.7:
                return (
                    f"{concept_a} and {concept_b} share structural similarity "
                    f"through the {analogy.source_domain}↔{analogy.target_domain} analogy"
                )
        return None

    def add_analogy_from_kb(self, kb) -> int:
        """Discover new analogies from KB co-occurrence patterns."""
        facts      = list(kb._facts.values())
        by_pred    = defaultdict(list)
        for f in facts:
            by_pred[f.predicate].append(f)

        new_count = 0
        for pred, pred_facts in by_pred.items():
            if len(pred_facts) < 4:
                continue
            clusters: dict[str, list] = defaultdict(list)
            for f in pred_facts:
                d = self._domain_from_name(f.subject)
                clusters[d].append(f)

            domains = [d for d, fs in clusters.items() if len(fs) >= 2]
            if len(domains) < 2:
                continue

            d1, d2 = domains[0], domains[1]
            mappings = []
            for f1 in clusters[d1][:3]:
                for f2 in clusters[d2][:3]:
                    if f1.obj == f2.obj:
                        mappings.append(ConceptMapping(
                            f1.subject, f2.subject, "is_like",
                            min(f1.confidence, f2.confidence)))

            if len(mappings) >= 2:
                strength = sum(m.confidence for m in mappings) / len(mappings)
                self._analogies.append(Analogy(
                    source_domain  = d1,
                    target_domain  = d2,
                    mappings       = mappings,
                    strength       = strength,
                    inferred_facts = [f"Things in {d1} and {d2} share {pred} patterns"],
                ))
                new_count += 1

        if new_count:
            logger.info(f"Discovered {new_count} new analogies from KB")
        return new_count

    # ── Private ────────────────────────────────────────────────────────────────

    def _score(self, concept: str, analogy: Analogy) -> float:
        """
        Score relevance of concept to this analogy.
        Checks (in order of priority):
          1. Exact match in domain names or keywords
          2. Partial word match in domain names
          3. Substring match in mapping concept names
        """
        # 1. Keyword list match (highest priority — explicit)
        kw_list = getattr(analogy, "_keywords", [])
        if concept in kw_list:
            return analogy.strength

        # Check individual words of concept against keywords
        concept_words = concept.split("_")
        for word in concept_words:
            if len(word) > 3 and word in kw_list:
                return analogy.strength * 0.9

        # 2. Domain name match
        src_words = analogy.source_domain.split("_")
        tgt_words = analogy.target_domain.split("_")
        for word in concept_words:
            if len(word) > 3 and (word in src_words or word in tgt_words):
                return analogy.strength * 0.8

        # 3. Mapping concept substring match
        score = 0.0
        for m in analogy.mappings:
            src_w = m.source_concept.split("_")
            tgt_w = m.target_concept.split("_")
            for cw in concept_words:
                if len(cw) > 3:
                    if cw in src_w or cw in tgt_w:
                        score += m.confidence
                    elif any(cw in sw for sw in src_w + tgt_w):
                        score += m.confidence * 0.5
        return score / max(len(analogy.mappings), 1)

    def _from_kb(self, concept: str, kb) -> Optional[Analogy]:
        """Try to build an analogy from KB facts about this concept."""
        facts = kb.get_about(concept, min_confidence=0.6)
        if len(facts) < 2:
            return None
        for analogy in self._analogies:
            matched = []
            for fact in facts:
                for m in analogy.mappings:
                    if fact.predicate in m.source_concept or fact.obj in m.source_concept:
                        matched.append(ConceptMapping(
                            fact.subject, m.target_concept,
                            "is_like", fact.confidence * m.confidence))
            if len(matched) >= 2:
                return Analogy(
                    source_domain  = concept,
                    target_domain  = analogy.target_domain,
                    mappings       = matched,
                    strength       = sum(m.confidence for m in matched) / len(matched),
                    inferred_facts = [f"{concept} may share properties with {analogy.target_domain}"],
                )
        return None

    def _domain_from_name(self, subject: str) -> str:
        lower = subject.lower()
        if any(k in lower for k in ["python","java","code","algorithm","function","class","loop"]):
            return "programming"
        if any(k in lower for k in ["neuron","synapse","brain","dendrite"]):
            return "neuroscience"
        if any(k in lower for k in ["atom","molecule","electron","element"]):
            return "chemistry"
        if any(k in lower for k in ["planet","star","orbit","solar"]):
            return "astronomy"
        if any(k in lower for k in ["network","layer","weight","training","model","gradient"]):
            return "machine_learning"
        if any(k in lower for k in ["water","flow","pressure","pipe","fluid"]):
            return "fluid_dynamics"
        return "general"

    def _load_seeds(self) -> list[Analogy]:
        analogies = []
        for seed in SEED_ANALOGIES:
            mappings = [
                ConceptMapping(m[0], m[1], m[2], seed["strength"])
                for m in seed["mappings"]
            ]
            a = Analogy(
                source_domain  = seed["source"],
                target_domain  = seed["target"],
                mappings       = mappings,
                strength       = seed["strength"],
                inferred_facts = seed.get("inferred", []),
            )
            # Attach keywords list directly to analogy object
            a._keywords = seed.get("keywords", [])
            analogies.append(a)
        return analogies
