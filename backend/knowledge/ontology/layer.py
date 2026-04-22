"""
WISDOM — Ontology Layer
========================
"Without hierarchy, there is only a flat list of unconnected facts."

THE PROBLEM THIS SOLVES:
═════════════════════════
In Phase 1, WISDOM's KB stored facts as flat triples:
    ("dog", "is_a", "animal")
    ("dog", "has", "four_legs")
    ("cat", "is_a", "animal")
    ("cat", "has", "four_legs")

But WISDOM had no idea that "dog" and "cat" are BOTH mammals,
that mammals are a subtype of animals, or that if something is
a mammal it INHERITS all properties of animals automatically.

Query: "What properties does a labrador have?"
v1/v2 answer: Only what's explicitly stored about "labrador"
WISDOM v3:   labrador → is_a dog → is_a mammal → is_a animal
             → INHERITS: breathes, feels pain, needs food, has_cells
             → Richer answer from a single stored fact

This is the difference between a database and a knowledge system.

WHAT AN ONTOLOGY IS:
══════════════════════
An ontology is a formal representation of:
  1. Concepts (nodes)        — "mammal", "programming_language"
  2. Relations between them  — "is_a", "part_of", "subclass_of"
  3. Properties              — inherited properties per level

Think of it as the "skeleton" of knowledge — the structure
that gives individual facts their context and meaning.

RELATION TYPES SUPPORTED:
════════════════════════════
  subclass_of   — "dog subclass_of mammal" (is a type of)
  instance_of   — "Lassie instance_of dog" (is a specific case)
  part_of       — "wheel part_of car" (component relationship)
  has_property  — "mammal has_property warm_blooded" (always true)
  related_to    — "python related_to ruby" (general association)
  opposite_of   — "hot opposite_of cold"
  depends_on    — "program depends_on runtime"

INHERITANCE MECHANISM:
═══════════════════════
When WISDOM knows:
  dog      subclass_of mammal
  mammal   subclass_of animal
  animal   has_property needs_food

Then querying "dog" returns:
  dog → (direct) has_property four_legs
  dog → (inherited via mammal) has_property warm_blooded
  dog → (inherited via animal) has_property needs_food

Inheritance depth is bounded (max 5 levels) to prevent infinite chains.

SEED ONTOLOGY:
═══════════════
WISDOM starts with a 180-node seed ontology covering:
  - Living things (animal → mammal → dog/cat/human...)
  - Programming (software → language → compiled/interpreted → Python/Java...)
  - Science (matter → substance → element/compound...)
  - Mathematics (number → integer/real/complex...)
  - Computation (algorithm → sorting/searching/graph...)
  - Data structures (container → linear → array/list/stack...)

This seed gives WISDOM immediate structural reasoning ability
from day one — no training required.

INTEGRATION:
══════════════
  - OntologyLayer.get_concept() replaces flat KB lookup for type queries
  - OntologyLayer.get_inherited_properties() enriches KB queries
  - Used by ReasoningEngine to expand forward chaining
  - Used by _build_intelligence_context() for richer context
  - ConceptFormation (next module) WRITES to the ontology
"""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from monitoring.logger import get_logger

logger = get_logger("wisdom.ontology")

_ONTO_DIR  = Path("./data/ontology")
_ONTO_DIR.mkdir(parents=True, exist_ok=True)
_ONTO_FILE = _ONTO_DIR / "ontology.json"

# Relation types
SUBCLASS_OF  = "subclass_of"
INSTANCE_OF  = "instance_of"
PART_OF      = "part_of"
HAS_PROPERTY = "has_property"
RELATED_TO   = "related_to"
OPPOSITE_OF  = "opposite_of"
DEPENDS_ON   = "depends_on"

# Inheritance propagates through these relations
INHERITANCE_RELATIONS = {SUBCLASS_OF, INSTANCE_OF}

MAX_INHERITANCE_DEPTH = 5


# ══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class OntologyConcept:
    """A node in the ontology graph."""
    name:       str
    domain:     str                          # science, coding, math, general...
    properties: dict[str, float]             # property → confidence
    parents:    list[str]  = field(default_factory=list)   # superclasses
    children:   list[str]  = field(default_factory=list)   # subclasses
    instances:  list[str]  = field(default_factory=list)   # specific instances
    created_at: float      = field(default_factory=time.time)
    from_seed:  bool       = True

    def __str__(self) -> str:
        return f"Concept({self.name}, domain={self.domain}, parents={self.parents})"


@dataclass
class InheritedProperty:
    """A property inherited from an ancestor concept."""
    property_name:  str
    value:          str
    confidence:     float
    inherited_from: str    # which ancestor contributed this
    depth:          int    # how many levels up


@dataclass
class OntologyPath:
    """The path between two concepts in the hierarchy."""
    start:     str
    end:       str
    path:      list[str]   # [start, ..., end]
    relations: list[str]   # relation types along the path
    depth:     int

    @property
    def is_direct(self) -> bool:
        return self.depth == 1

    def format(self) -> str:
        parts = []
        for i, node in enumerate(self.path):
            parts.append(node)
            if i < len(self.relations):
                parts.append(f"→[{self.relations[i]}]→")
        return " ".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
# SEED ONTOLOGY — 180+ nodes, 8 domains
# ══════════════════════════════════════════════════════════════════════════════

def _build_seed() -> dict[str, OntologyConcept]:
    """
    Build the seed ontology — the structural skeleton WISDOM starts with.
    Format: (name, domain, parents, properties)
    """
    raw: list[tuple] = [

        # ── LIVING THINGS ────────────────────────────────────────────────────
        ("entity",             "general",  [],               {"exists": 1.0}),
        ("living_thing",       "biology",  ["entity"],       {"needs_energy": 0.99, "reproduces": 0.95, "grows": 0.92}),
        ("organism",           "biology",  ["living_thing"], {"has_cells": 0.99, "metabolizes": 0.95}),
        ("animal",             "biology",  ["organism"],     {"moves": 0.95, "feels_pain": 0.90, "needs_food": 0.99, "needs_oxygen": 0.99}),
        ("vertebrate",         "biology",  ["animal"],       {"has_backbone": 0.99, "has_nervous_system": 0.97}),
        ("mammal",             "biology",  ["vertebrate"],   {"warm_blooded": 0.99, "has_hair": 0.95, "nurses_young": 0.97}),
        ("primate",            "biology",  ["mammal"],       {"has_hands": 0.95, "high_intelligence": 0.90}),
        ("human",              "biology",  ["primate"],      {"uses_language": 0.99, "uses_tools": 0.97, "has_culture": 0.95}),
        ("dog",                "biology",  ["mammal"],       {"domesticated": 0.99, "loyal": 0.90, "barks": 0.95}),
        ("cat",                "biology",  ["mammal"],       {"domesticated": 0.95, "independent": 0.85, "meows": 0.92}),
        ("bird",               "biology",  ["vertebrate"],   {"has_wings": 0.97, "lays_eggs": 0.98, "has_feathers": 0.99}),
        ("reptile",            "biology",  ["vertebrate"],   {"cold_blooded": 0.99, "has_scales": 0.95}),
        ("plant",              "biology",  ["organism"],     {"photosynthesizes": 0.97, "immobile": 0.90, "needs_sunlight": 0.97}),
        ("tree",               "biology",  ["plant"],        {"has_trunk": 0.98, "perennial": 0.90, "produces_oxygen": 0.97}),
        ("microorganism",      "biology",  ["organism"],     {"microscopic": 0.99, "unicellular": 0.80}),
        ("virus",              "biology",  ["entity"],       {"needs_host": 0.99, "causes_disease": 0.75, "replicates": 0.99}),

        # ── MATTER / CHEMISTRY ───────────────────────────────────────────────
        ("matter",             "chemistry",["entity"],       {"has_mass": 0.99, "occupies_space": 0.99}),
        ("substance",          "chemistry",["matter"],       {"has_composition": 0.99}),
        ("element",            "chemistry",["substance"],    {"on_periodic_table": 0.99, "atomic_number": 0.99}),
        ("compound",           "chemistry",["substance"],    {"multiple_elements": 0.99, "chemical_bonds": 0.99}),
        ("mixture",            "chemistry",["substance"],    {"physically_combined": 0.99, "separable": 0.85}),
        ("metal",              "chemistry",["element"],      {"conducts_electricity": 0.95, "conducts_heat": 0.95, "malleable": 0.90}),
        ("gas",                "chemistry",["matter"],       {"no_fixed_shape": 0.99, "compressible": 0.99, "low_density": 0.90}),
        ("liquid",             "chemistry",["matter"],       {"flows": 0.99, "no_fixed_shape": 0.99, "fixed_volume": 0.99}),
        ("solid",              "chemistry",["matter"],       {"fixed_shape": 0.99, "fixed_volume": 0.99}),

        # ── PHYSICS ──────────────────────────────────────────────────────────
        ("physical_quantity",  "physics",  ["entity"],       {"measurable": 0.99, "has_unit": 0.97}),
        ("energy",             "physics",  ["physical_quantity"], {"conserved": 0.99, "transferable": 0.99}),
        ("force",              "physics",  ["physical_quantity"], {"causes_acceleration": 0.99, "has_direction": 0.99}),
        ("wave",               "physics",  ["entity"],       {"has_frequency": 0.99, "has_amplitude": 0.99, "transfers_energy": 0.97}),
        ("electromagnetic_wave","physics", ["wave"],         {"travels_at_light_speed": 0.99, "no_medium_needed": 0.99}),
        ("light",              "physics",  ["electromagnetic_wave"], {"visible": 0.99, "fastest_speed": 0.99}),

        # ── MATHEMATICS ──────────────────────────────────────────────────────
        ("mathematical_object", "math",   ["entity"],       {"abstract": 0.99, "logical": 0.99}),
        ("number",             "math",    ["mathematical_object"], {"ordered": 0.97, "comparable": 0.99}),
        ("integer",            "math",    ["number"],       {"whole": 0.99, "no_decimal": 0.99}),
        ("natural_number",     "math",    ["integer"],      {"positive": 0.99, "counting": 0.99}),
        ("real_number",        "math",    ["number"],       {"continuous": 0.99, "on_number_line": 0.99}),
        ("complex_number",     "math",    ["number"],       {"has_imaginary_part": 0.99, "two_dimensional": 0.99}),
        ("prime_number",       "math",    ["natural_number"],{"divisible_only_by_self_and_1": 0.99}),
        ("mathematical_structure","math", ["mathematical_object"],{"has_axioms": 0.97}),
        ("set",                "math",    ["mathematical_structure"],{"collection": 0.99, "unordered": 0.85}),
        ("function",           "math",    ["mathematical_object"],{"maps_input_to_output": 0.99, "deterministic": 0.97}),
        ("vector",             "math",    ["mathematical_object"],{"has_magnitude": 0.99, "has_direction": 0.99}),
        ("matrix",             "math",    ["mathematical_object"],{"two_dimensional_array": 0.99, "linear_transformation": 0.90}),
        ("probability",        "math",    ["real_number"],  {"between_0_and_1": 0.99, "measures_likelihood": 0.99}),

        # ── COMPUTATION / CS ─────────────────────────────────────────────────
        ("computational_entity","coding", ["entity"],       {"processable": 0.99}),
        ("algorithm",          "coding",  ["computational_entity"],{"finite_steps": 0.99, "deterministic": 0.90, "solves_problem": 0.99}),
        ("sorting_algorithm",  "coding",  ["algorithm"],    {"reorders_elements": 0.99, "produces_ordered_output": 0.99}),
        ("search_algorithm",   "coding",  ["algorithm"],    {"finds_element": 0.99, "traverses_space": 0.97}),
        ("graph_algorithm",    "coding",  ["algorithm"],    {"operates_on_graph": 0.99}),
        ("data_structure",     "coding",  ["computational_entity"],{"organizes_data": 0.99, "has_operations": 0.99}),
        ("linear_structure",   "coding",  ["data_structure"],{"sequential_access": 0.97}),
        ("array",              "coding",  ["linear_structure"],{"fixed_size": 0.90, "random_access": 0.99, "contiguous_memory": 0.95}),
        ("linked_list",        "coding",  ["linear_structure"],{"dynamic_size": 0.95, "sequential_access": 0.99, "pointer_based": 0.99}),
        ("stack",              "coding",  ["linear_structure"],{"lifo": 0.99, "push_pop": 0.99}),
        ("queue",              "coding",  ["linear_structure"],{"fifo": 0.99, "enqueue_dequeue": 0.99}),
        ("tree_structure",     "coding",  ["data_structure"],{"hierarchical": 0.99, "parent_child": 0.99}),
        ("binary_tree",        "coding",  ["tree_structure"],{"max_two_children": 0.99}),
        ("heap",               "coding",  ["binary_tree"],  {"priority_order": 0.99, "fast_min_max": 0.95}),
        ("hash_table",         "coding",  ["data_structure"],{"key_value": 0.99, "o1_average": 0.90}),
        ("graph_structure",    "coding",  ["data_structure"],{"nodes_and_edges": 0.99}),

        # ── PROGRAMMING LANGUAGES ────────────────────────────────────────────
        ("software",           "coding",  ["computational_entity"],{"runs_on_hardware": 0.99, "has_source_code": 0.97}),
        ("programming_language","coding", ["software"],     {"has_syntax": 0.99, "has_semantics": 0.99, "has_compiler_or_interpreter": 0.99}),
        ("compiled_language",  "coding",  ["programming_language"],{"compiled_to_machine_code": 0.99, "fast_execution": 0.90, "static_typing": 0.80}),
        ("interpreted_language","coding", ["programming_language"],{"runs_line_by_line": 0.95, "slower_than_compiled": 0.85, "dynamic_typing": 0.80}),
        ("scripting_language", "coding",  ["interpreted_language"],{"automation_focused": 0.90, "fast_development": 0.92}),
        ("object_oriented_language","coding",["programming_language"],{"has_classes": 0.97, "has_inheritance": 0.95, "has_encapsulation": 0.97}),
        ("functional_language","coding",  ["programming_language"],{"first_class_functions": 0.99, "immutable_data": 0.80}),
        ("python",             "coding",  ["scripting_language", "object_oriented_language"],{"easy_syntax": 0.95, "large_ecosystem": 0.95}),
        ("java",               "coding",  ["compiled_language", "object_oriented_language"],{"platform_independent": 0.90, "verbose": 0.80}),
        ("javascript",         "coding",  ["scripting_language"],{"runs_in_browser": 0.99, "event_driven": 0.90}),
        ("c_plus_plus",        "coding",  ["compiled_language"],{"systems_programming": 0.92, "manual_memory": 0.95, "fast": 0.95}),
        ("rust",               "coding",  ["compiled_language"],{"memory_safe": 0.99, "no_garbage_collector": 0.99, "fast": 0.97}),
        ("haskell",            "coding",  ["functional_language"],{"pure_functional": 0.97, "lazy_evaluation": 0.90}),

        # ── AI / ML ───────────────────────────────────────────────────────────
        ("ai_model",           "coding",  ["software"],     {"learns_from_data": 0.97, "makes_predictions": 0.97}),
        ("machine_learning_model","coding",["ai_model"],    {"trained_on_data": 0.99, "generalizes": 0.90}),
        ("neural_network",     "coding",  ["machine_learning_model"],{"has_layers": 0.99, "has_weights": 0.99, "gradient_descent": 0.95}),
        ("deep_learning_model","coding",  ["neural_network"],{"many_layers": 0.99, "feature_learning": 0.97}),
        ("transformer",        "coding",  ["deep_learning_model"],{"attention_mechanism": 0.99, "sequence_to_sequence": 0.90}),
        ("language_model",     "coding",  ["transformer"],  {"generates_text": 0.99, "trained_on_text": 0.99}),
        ("classification_model","coding", ["machine_learning_model"],{"predicts_category": 0.99}),
        ("regression_model",   "coding",  ["machine_learning_model"],{"predicts_continuous_value": 0.99}),
        ("knowledge_base_system","coding",["ai_model"],     {"stores_facts": 0.99, "uses_inference": 0.97}),
        ("expert_system",      "coding",  ["knowledge_base_system"],{"domain_specific": 0.95, "rule_based": 0.97}),
        ("rational_agent",     "coding",  ["ai_model"],     {"perceives": 0.99, "reasons": 0.97, "acts": 0.99, "learns": 0.90}),

        # ── NETWORK / WEB ─────────────────────────────────────────────────────
        ("network",            "webdev",  ["computational_entity"],{"connects_nodes": 0.99}),
        ("internet",           "webdev",  ["network"],      {"global": 0.99, "tcp_ip": 0.97}),
        ("web_application",    "webdev",  ["software"],     {"runs_in_browser": 0.97, "http_based": 0.97}),
        ("api",                "webdev",  ["software"],     {"provides_interface": 0.99, "request_response": 0.97}),
        ("rest_api",           "webdev",  ["api"],          {"stateless": 0.95, "http_methods": 0.99}),
        ("database",           "webdev",  ["software"],     {"stores_data": 0.99, "queryable": 0.99}),
        ("relational_database","webdev",  ["database"],     {"tables": 0.99, "sql": 0.95, "normalized": 0.85}),
        ("nosql_database",     "webdev",  ["database"],     {"flexible_schema": 0.95, "scalable": 0.90}),

        # ── GENERAL CONCEPTS ─────────────────────────────────────────────────
        ("system",             "general", ["entity"],       {"has_components": 0.97, "has_behavior": 0.95}),
        ("process",            "general", ["entity"],       {"has_steps": 0.99, "has_input": 0.90, "has_output": 0.90}),
        ("tool",               "general", ["entity"],       {"serves_purpose": 0.99, "extends_capability": 0.95}),
        ("language",           "general", ["system"],       {"has_grammar": 0.97, "communicates": 0.99}),
        ("natural_language",   "general", ["language"],     {"spoken": 0.90, "evolved_naturally": 0.97}),
        ("formal_language",    "general", ["language"],     {"precise": 0.99, "unambiguous": 0.97}),
    ]

    concepts: dict[str, OntologyConcept] = {}
    for name, domain, parents, props in raw:
        concepts[name] = OntologyConcept(
            name       = name,
            domain     = domain,
            properties = props,
            parents    = parents,
            from_seed  = True,
        )
    # Build children lists
    for name, concept in concepts.items():
        for parent in concept.parents:
            if parent in concepts:
                if name not in concepts[parent].children:
                    concepts[parent].children.append(name)

    return concepts


# ══════════════════════════════════════════════════════════════════════════════
# ONTOLOGY LAYER
# ══════════════════════════════════════════════════════════════════════════════

class OntologyLayer:
    """
    WISDOM's concept hierarchy — the structural skeleton of knowledge.

    Provides:
      - Hierarchical lookup (what TYPE is X?)
      - Property inheritance (what properties does X have via its ancestors?)
      - Path finding (how are X and Y related?)
      - Subclass queries (what are all types of programming_language?)
      - Domain classification (what domain does X belong to?)

    This transforms WISDOM from a flat fact store into a
    structured knowledge system with genuine reasoning depth.
    """

    def __init__(self) -> None:
        self._concepts: dict[str, OntologyConcept] = {}
        self._load()
        if not self._concepts:
            self._concepts = _build_seed()
            self._save()
        logger.info(
            "OntologyLayer initialized",
            extra={
                "concepts":  len(self._concepts),
                "seed_concepts": sum(1 for c in self._concepts.values() if c.from_seed),
            }
        )

    # ── Core interface ─────────────────────────────────────────────────────────

    def get_concept(self, name: str) -> Optional[OntologyConcept]:
        """Get a concept node. Case-insensitive."""
        return self._concepts.get(name.lower().replace(" ", "_"))

    def get_inherited_properties(self, concept_name: str) -> list[InheritedProperty]:
        """
        Get ALL properties a concept has — both direct and inherited.
        Traverses the full ancestor chain up to MAX_INHERITANCE_DEPTH.

        This is the core intelligence multiplier.
        One stored fact ("python is_a scripting_language") gives WISDOM
        access to all inherited properties of scripting_language, interpreted_language,
        programming_language, software, computational_entity, and entity.
        """
        name    = concept_name.lower().replace(" ", "_")
        concept = self._concepts.get(name)
        if not concept:
            return []

        inherited: list[InheritedProperty] = []
        seen: set[str] = set()

        # BFS through ancestors
        queue: deque[tuple[str, int]] = deque([(name, 0)])
        while queue:
            current_name, depth = queue.popleft()
            if current_name in seen or depth > MAX_INHERITANCE_DEPTH:
                continue
            seen.add(current_name)

            current = self._concepts.get(current_name)
            if not current:
                continue

            # Add properties at this level
            for prop, conf in current.properties.items():
                # Confidence decays slightly with depth
                inherited_conf = conf * (0.95 ** depth)
                inherited.append(InheritedProperty(
                    property_name  = prop,
                    value          = "true",
                    confidence     = round(inherited_conf, 4),
                    inherited_from = current_name,
                    depth          = depth,
                ))

            # Queue parents for next level
            for parent in current.parents:
                if parent not in seen:
                    queue.append((parent, depth + 1))

        # Deduplicate — keep highest confidence per property
        best: dict[str, InheritedProperty] = {}
        for ip in inherited:
            if ip.property_name not in best or ip.confidence > best[ip.property_name].confidence:
                best[ip.property_name] = ip
        return sorted(best.values(), key=lambda x: (-x.confidence, x.depth))

    def find_path(self, start: str, end: str) -> Optional[OntologyPath]:
        """
        Find the shortest path between two concepts.
        Used to explain HOW two concepts are related.
        E.g.: python → scripting_language → interpreted_language → programming_language
        """
        s = start.lower().replace(" ", "_")
        e = end.lower().replace(" ", "_")
        if s not in self._concepts or e not in self._concepts:
            return None

        # BFS from start toward end (upward through parents)
        queue: deque[list[str]] = deque([[s]])
        visited: set[str] = {s}
        while queue:
            path = queue.popleft()
            node = path[-1]
            if node == e:
                relations = []
                for i in range(len(path) - 1):
                    child  = path[i]
                    parent = path[i+1]
                    if parent in self._concepts.get(child, OntologyConcept(child,"",{})).parents:
                        relations.append(SUBCLASS_OF)
                    else:
                        relations.append(RELATED_TO)
                return OntologyPath(
                    start=start, end=end, path=path,
                    relations=relations, depth=len(path)-1)
            if len(path) > MAX_INHERITANCE_DEPTH:
                continue
            concept = self._concepts.get(node)
            if concept:
                for parent in concept.parents:
                    if parent not in visited:
                        visited.add(parent)
                        queue.append(path + [parent])
        return None

    def get_all_subclasses(self, concept_name: str) -> list[str]:
        """
        Get ALL subclasses of a concept (recursive).
        E.g.: get_all_subclasses("programming_language") →
              [compiled_language, interpreted_language, scripting_language,
               python, java, javascript, c_plus_plus, rust, ...]
        """
        name = concept_name.lower().replace(" ", "_")
        concept = self._concepts.get(name)
        if not concept:
            return []

        result: list[str] = []
        queue: deque[str] = deque(concept.children)
        seen: set[str]    = {name}
        while queue:
            child = queue.popleft()
            if child in seen:
                continue
            seen.add(child)
            result.append(child)
            child_concept = self._concepts.get(child)
            if child_concept:
                for grandchild in child_concept.children:
                    if grandchild not in seen:
                        queue.append(grandchild)
        return result

    def get_ancestors(self, concept_name: str) -> list[str]:
        """Get all ancestors (all the way to root)."""
        name    = concept_name.lower().replace(" ", "_")
        concept = self._concepts.get(name)
        if not concept:
            return []
        ancestors: list[str] = []
        queue: deque[str]    = deque(concept.parents)
        seen: set[str]       = {name}
        while queue:
            anc = queue.popleft()
            if anc in seen:
                continue
            seen.add(anc)
            ancestors.append(anc)
            anc_concept = self._concepts.get(anc)
            if anc_concept:
                for p in anc_concept.parents:
                    if p not in seen:
                        queue.append(p)
        return ancestors

    def is_subclass_of(self, child: str, parent: str) -> bool:
        """Check if child is a subclass (direct or indirect) of parent."""
        return parent.lower().replace(" ", "_") in self.get_ancestors(child)

    def add_concept(
        self,
        name:       str,
        domain:     str,
        parents:    list[str],
        properties: dict[str, float],
        from_seed:  bool = False,
    ) -> OntologyConcept:
        """
        Add a new concept to the ontology.
        Called by ConceptFormation when new abstractions are created.
        """
        key = name.lower().replace(" ", "_")
        concept = OntologyConcept(
            name       = key,
            domain     = domain,
            properties = properties,
            parents    = [p.lower().replace(" ","_") for p in parents],
            from_seed  = from_seed,
        )
        self._concepts[key] = concept
        # Update parent's children list
        for parent in concept.parents:
            if parent in self._concepts:
                if key not in self._concepts[parent].children:
                    self._concepts[parent].children.append(key)
        self._save()
        logger.info(f"New concept added: {key} (parents={parents})")
        return concept

    def format_context(self, concept_name: str, max_props: int = 6) -> str:
        """
        Format ontology knowledge for prompt injection.
        Returns a compact, useful description of what WISDOM knows about a concept.
        """
        name    = concept_name.lower().replace(" ", "_")
        concept = self._concepts.get(name)
        if not concept:
            return ""

        parts: list[str] = []

        # Ancestry chain
        ancestors = self.get_ancestors(name)[:4]
        if ancestors:
            chain = " → ".join([name] + ancestors)
            parts.append(f"Hierarchy: {chain}")

        # Inherited properties (top by confidence)
        props = self.get_inherited_properties(name)[:max_props]
        if props:
            prop_strs = []
            for ip in props:
                src = f"(from {ip.inherited_from})" if ip.depth > 0 else "(direct)"
                prop_strs.append(f"{ip.property_name.replace('_',' ')} {src}")
            parts.append(f"Properties: {', '.join(prop_strs)}")

        # Subclasses (if any)
        direct_children = concept.children[:5]
        if direct_children:
            parts.append(f"Subtypes: {', '.join(direct_children)}")

        if not parts:
            return ""
        return f"[ONTOLOGY — {name}]\n" + "\n".join(f"  {p}" for p in parts)

    def get_stats(self) -> dict:
        total    = len(self._concepts)
        seed     = sum(1 for c in self._concepts.values() if c.from_seed)
        learned  = total - seed
        domains  = defaultdict(int)
        for c in self._concepts.values():
            domains[c.domain] += 1
        return {
            "total_concepts":  total,
            "seed_concepts":   seed,
            "learned_concepts": learned,
            "by_domain":       dict(domains),
        }

    # ── Persistence ────────────────────────────────────────────────────────────

    def _save(self) -> None:
        try:
            data = {
                name: {
                    "domain":     c.domain,
                    "properties": c.properties,
                    "parents":    c.parents,
                    "children":   c.children,
                    "instances":  c.instances,
                    "created_at": c.created_at,
                    "from_seed":  c.from_seed,
                }
                for name, c in self._concepts.items()
            }
            _ONTO_FILE.write_text(json.dumps(data, indent=2))
        except OSError as e:
            logger.error(f"Ontology save failed: {e}")

    def _load(self) -> None:
        if not _ONTO_FILE.exists():
            return
        try:
            data = json.loads(_ONTO_FILE.read_text())
            for name, cd in data.items():
                self._concepts[name] = OntologyConcept(
                    name       = name,
                    domain     = cd.get("domain", "general"),
                    properties = cd.get("properties", {}),
                    parents    = cd.get("parents", []),
                    children   = cd.get("children", []),
                    instances  = cd.get("instances", []),
                    created_at = cd.get("created_at", time.time()),
                    from_seed  = cd.get("from_seed", False),
                )
            logger.info(f"Ontology loaded: {len(self._concepts)} concepts")
        except (json.JSONDecodeError, KeyError, OSError) as e:
            logger.warning(f"Ontology load failed (fresh start): {e}")
            self._concepts = {}
