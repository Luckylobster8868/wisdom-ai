"""
SENTIENT AI v2 — Common Sense Knowledge Base
=============================================
"Common sense is not so common." — Voltaire

PROBLEM THIS SOLVES:
  Expert systems (and LLMs) fail on "obvious" things:
    "Fire is hot"              → needs to be stated explicitly
    "Dropped things fall"      → needs physics grounding
    "Backups prevent data loss"→ needs CS intuition

  Humans learn this in childhood. AI needs it explicitly stored.

DESIGN:
  105 seed facts across 8 domains.
  Highest confidence (0.80–0.99) — near-universal human knowledge.
  Source tagged "common_sense_seed" — never overwritten by learned facts.
  Injected ONCE at startup via inject_into_kb().
  Enables reasoning like:
    "Should I save before closing?" → unsaved_work has_risk_of data_loss → YES
    "Can I touch the stove?"        → fire causes burns → NO
"""

from __future__ import annotations

from monitoring.logger import get_logger

logger = get_logger("sentient.commonsense")

# (subject, predicate, object, confidence)
COMMON_SENSE_FACTS = [
    # Physics / everyday world
    ("fire",              "has_property",  "hot",                0.99),
    ("ice",               "has_property",  "cold",               0.99),
    ("fire",              "causes",        "burns",              0.99),
    ("water",             "flows",         "downhill",           0.98),
    ("dropped_objects",   "fall",          "due_to_gravity",     0.99),
    ("glass",             "breaks_when",   "dropped",            0.90),
    ("metal",             "conducts",      "electricity",        0.95),
    ("rubber",            "insulates",     "electricity",        0.95),
    ("light",             "travels_at",    "fastest_speed",      0.99),
    ("sound",             "requires",      "medium_to_travel",   0.99),
    ("hot_objects",       "cool_down",     "over_time",          0.97),
    ("sharp_objects",     "can_cause",     "cuts",               0.99),
    ("heavy_objects",     "harder_to",     "move",               0.95),
    ("electricity",       "can_cause",     "death",              0.99),
    ("water",             "conducts",      "electricity",        0.93),
    ("magnets",           "attract",       "iron",               0.98),
    ("shadow",            "forms_when",    "light_is_blocked",   0.98),
    ("darkness",          "is_absence_of", "light",              0.99),
    ("vacuum",            "has_no",        "air",                0.99),
    # Biology / human needs
    ("humans",            "need",          "food_to_survive",    0.99),
    ("humans",            "need",          "water_to_survive",   0.99),
    ("humans",            "need",          "sleep",              0.99),
    ("humans",            "need",          "oxygen",             0.99),
    ("pain",              "signals",       "potential_damage",   0.95),
    ("sleep",             "restores",      "energy",             0.95),
    ("exercise",          "improves",      "health",             0.93),
    ("stress",            "harms",         "health_long_term",   0.90),
    ("wounds",            "heal_with",     "time",               0.90),
    ("plants",            "need",          "sunlight",           0.97),
    ("plants",            "need",          "water",              0.97),
    ("fire",              "needs",         "oxygen_to_burn",     0.99),
    ("animals",           "feel",          "pain",               0.90),
    # Social / human behavior
    ("lying",             "damages",       "trust",              0.93),
    ("helping_others",    "builds",        "relationships",      0.88),
    ("communication",     "prevents",      "misunderstandings",  0.87),
    ("rudeness",          "offends",       "people",             0.92),
    ("money",             "is_needed_for", "buying_things",      0.97),
    ("promises",          "create",        "expectations",       0.92),
    ("trust",             "builds_with",   "consistency",        0.88),
    ("apology",           "can_repair",    "relationships",      0.83),
    ("loud_noise",        "disturbs",      "people",             0.92),
    ("patience",          "is_required_for","learning",          0.88),
    # Time / causation
    ("past_events",       "cannot_be",     "changed",            0.99),
    ("cause",             "precedes",      "effect",             0.99),
    ("practice",          "improves",      "skills",             0.93),
    ("complex_problems",  "take_longer",   "to_solve",           0.88),
    ("rushed_work",       "more_likely",   "has_errors",         0.87),
    ("older_things",      "more_likely",   "to_break",           0.82),
    # Computing / technology
    ("unsaved_work",      "has_risk_of",   "data_loss",          0.98),
    ("computers",         "need",          "electricity",        0.99),
    ("software",          "has",           "bugs",               0.92),
    ("backup",            "prevents",      "data_loss",          0.97),
    ("encryption",        "protects",      "data",               0.95),
    ("passwords",         "should_be",     "kept_secret",        0.99),
    ("internet",          "enables",       "information_sharing",0.98),
    ("code",              "must_be",       "tested",             0.93),
    ("comments_in_code",  "help",          "readability",        0.90),
    ("large_codebase",    "harder_to",     "maintain",           0.88),
    ("version_control",   "prevents",      "code_loss",          0.95),
    ("memory_leak",       "causes",        "slowdown",           0.93),
    ("infinite_loop",     "causes",        "program_freeze",     0.97),
    ("null_pointer",      "causes",        "crash",              0.95),
    ("off_by_one",        "is_common",     "programming_error",  0.90),
    ("documentation",     "helps",         "future_developers",  0.90),
    ("duplicate_code",    "makes",         "maintenance_harder", 0.88),
    ("simple_solution",   "better_than",   "complex_solution",   0.83),
    ("optimization",      "should_happen", "after_correctness",  0.87),
    # Mathematics
    ("dividing_by_zero",  "is",            "undefined",          0.99),
    ("pi",                "is",            "irrational",         0.99),
    ("infinity",          "is_not",        "a_number",           0.97),
    ("correlation",       "is_not",        "causation",          0.97),
    ("sample_size",       "affects",       "statistical_validity",0.93),
    ("probability",       "ranges",        "from_0_to_1",        0.99),
    ("average",           "can_be",        "misleading",         0.85),
    # Language
    ("words",             "have",          "multiple_meanings",  0.93),
    ("context",           "determines",    "meaning",            0.95),
    ("tone",              "affects",       "message_reception",  0.90),
    ("sarcasm",           "can_be",        "misunderstood",      0.88),
    ("clear_writing",     "communicates",  "better",             0.90),
    ("ambiguous_message", "causes",        "confusion",          0.92),
    ("listening",         "is_part_of",    "communication",      0.93),
    # Safety / risk
    ("wet_floor",         "causes",        "slipping_risk",      0.95),
    ("speeding",          "increases",     "accident_risk",      0.97),
    ("helmet",            "protects",      "head",               0.98),
    ("seatbelt",          "reduces",       "injury_in_crash",    0.98),
    ("fire",              "spreads",       "quickly",            0.95),
    ("smoke",             "signals",       "possible_fire",      0.93),
    ("height",            "has_risk_of",   "falling",            0.95),
    ("darkness",          "increases",     "accident_risk",      0.83),
    ("regular_maintenance","prevents",     "equipment_failure",  0.88),
    # General knowledge
    ("maps",              "help",          "navigation",         0.95),
    ("reading",           "expands",       "knowledge",          0.93),
    ("teaching",          "reinforces",    "own_understanding",  0.88),
    ("mistakes",          "are",           "learning_opportunities",0.85),
    ("tools",             "extend",        "human_capability",   0.90),
    ("specialization",    "increases",     "efficiency",         0.85),
    ("cooperation",       "achieves",      "more_than_individuals",0.88),
    ("questions",         "are_used_for",  "getting_information", 0.95),
    ("simple_explanation","better_than",   "complex_one",        0.82),
    ("feedback",          "improves",      "performance",        0.88),
    ("habit",             "is",            "repeated_behavior",  0.93),
    ("incentives",        "shape",         "behavior",           0.88),
    ("scarcity",          "increases",     "value",              0.85),
    ("first_impressions", "are",           "important",          0.82),
    ("humor",             "reduces",       "tension",            0.82),
]


class CommonSenseKB:
    """
    Injects common-sense knowledge into the main KB at startup.
    Source = "common_sense_seed" so these are never overwritten.
    """

    SOURCE = "common_sense_seed"

    def __init__(self) -> None:
        self._injected = False

    def inject_into_kb(self, kb) -> int:
        """Inject all facts. Returns count added. Safe to call multiple times."""
        if self._injected:
            return 0
        from backend.knowledge.knowledge_base import Fact
        added = 0
        for subject, predicate, obj, confidence in COMMON_SENSE_FACTS:
            known, _ = kb.knows(subject, predicate, obj)
            if not known:
                kb.store(Fact(subject, predicate, obj,
                              confidence=confidence, source=self.SOURCE))
                added += 1
        self._injected = True
        logger.info("Common sense knowledge injected",
                    extra={"facts_injected": added, "source": self.SOURCE})
        return added

    def query(self, subject: str, kb) -> list[str]:
        """Human-readable CS facts about a subject."""
        facts = kb.get_about(subject.lower().replace(" ", "_"),
                             min_confidence=0.8)
        return [
            f"{f.subject.replace('_',' ')} {f.predicate.replace('_',' ')} {f.obj.replace('_',' ')}"
            for f in facts if f.source == self.SOURCE
        ][:5]

    @property
    def total_facts(self) -> int:
        return len(COMMON_SENSE_FACTS)
