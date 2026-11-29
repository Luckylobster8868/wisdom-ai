"""
SENTIENT AI v2 — Real-Time Learning Engine
============================================
YE HAI ASLI REAL-TIME LEARNING.

Normal AI:
  Train → Deploy → Static forever
  Ya batch train every N examples

SENTIENT AI v2:
  Har interaction ke baad IMMEDIATELY seekhta hai
  
  User: "Python mein list comprehension kya hota hai?"
  AI answers...
  
  IMMEDIATELY AFTER:
    → Extract: (Python, has_feature, list_comprehension)
    → Extract: (list_comprehension, is_part_of, Python)
    → Extract: (User, asked_about, list_comprehension)
    → Extract: (User, knows, Python_basics) [inferred]
    → Store in Knowledge Base
    → Update Belief System
    
  Next conversation:
    AI already knows user asked about list comprehension
    AI already knows Python has this feature
    AI can reason: "User is learning Python → suggest related topics"

Textbook mein likha hai:
  "Learning agents improve their performance
   through experience." — Russell & Norvig

Experience = every single interaction.
Not every 5000 interactions. EVERY ONE.
"""

import re
from dataclasses import dataclass
from typing import Optional

from backend.knowledge.knowledge_base import KnowledgeBase, Fact
from backend.knowledge.world_model import TemporalWorldModel
from backend.knowledge.belief_system  import BeliefSystem, Belief
from backend.reasoning.engine         import ReasoningEngine
from monitoring.logger                import get_logger, metrics

logger = get_logger("sentient.learning")


@dataclass
class LearningResult:
    """What was learned from one interaction."""
    facts_extracted:  int
    facts_stored:     int
    beliefs_updated:  int
    derived_facts:    int
    summary:          str


class RealTimeLearner:
    """
    Har interaction ke baad automatically seekhta hai.
    
    3 sources se learning:
    
    1. USER MESSAGE MEIN SE:
       "Python mein dictionary kaafi fast hoti hai"
       → Extract: (Python_dictionary, is, fast)
       → Extract: (User, stated, Python_dictionary_is_fast)
    
    2. AI RESPONSE MEIN SE:
       AI ne kya bola — facts wahan bhi hote hain
       → Extract domain-specific facts
    
    3. REASONING SE:
       Forward chaining se jo nayi facts derive hui
       → Automatically store karein
    
    YE CONTINUOUS LEARNING HAI —
    LLM weights nahi badte, lekin KNOWLEDGE badhti hai.
    Aur knowledge badhi → reasoning better → response better.
    """

    def __init__(self, kb: KnowledgeBase, beliefs: BeliefSystem, reasoner: ReasoningEngine,
                 world_model: Optional[TemporalWorldModel] = None):
        self.kb          = kb
        self.beliefs     = beliefs
        self.reasoner    = reasoner
        self.world_model = world_model or TemporalWorldModel()

        # Predicate patterns — common relationships to extract
        self.PREDICATE_PATTERNS = [
            # Explicit causal statements (kept separate from mere temporal order)
            (r'\b([\w -]{2,40}?)\s+(?:causes?|caused)\s+([\w -]{2,40}?)(?:[.,;]|$)',
             lambda m: (m.group(1).strip(), "causes", m.group(2).strip())),
            (r'\b([\w -]{2,40}?)\s+leads?\s+to\s+([\w -]{2,40}?)(?:[.,;]|$)',
             lambda m: (m.group(1).strip(), "leads_to", m.group(2).strip())),
            (r'\b([\w -]{2,40}?)\s+results?\s+in\s+([\w -]{2,40}?)(?:[.,;]|$)',
             lambda m: (m.group(1).strip(), "results_in", m.group(2).strip())),
            # "X is a Y" / "X is Y"
            (r'\b(\w+)\s+is\s+(?:a\s+|an\s+)?(\w+(?:\s+\w+)?)\b',
             lambda m: (m.group(1), "is_a", m.group(2))),

            # "X has Y" / "X have Y"
            (r'\b(\w[\w\s]+?)\s+ha(?:s|ve)\s+([\w\s]+?)(?:\s+and|\s+but|[.,]|$)',
             lambda m: (m.group(1).strip(), "has", m.group(2).strip())),

            # "X is faster/slower/better/worse than Y"
            (r'\b(\w+)\s+is\s+(faster|slower|better|worse|easier|harder)\s+than\s+(\w+)',
             lambda m: (m.group(1), f"is_{m.group(2)}_than", m.group(3))),

            # "X uses Y" / "X uses Y for Z"
            (r'\b(\w+)\s+uses?\s+(\w+(?:\s+\w+)?)',
             lambda m: (m.group(1), "uses", m.group(2))),

            # "X was created by Y" / "X was invented by Y"
            (r'\b(\w+)\s+was\s+(?:created|invented|made|built|developed)\s+by\s+(\w+(?:\s+\w+)?)',
             lambda m: (m.group(1), "created_by", m.group(2))),

            # "X was released/launched in YEAR"
            (r'\b(\w+)\s+was\s+(?:released|launched|introduced)\s+in\s+(\d{4})',
             lambda m: (m.group(1), "released_in", m.group(2))),

            # "X supports Y"
            (r'\b(\w+)\s+supports?\s+([\w\s]+?)(?:\s+and|\s+but|[.,]|$)',
             lambda m: (m.group(1), "supports", m.group(2).strip())),

            # "X requires Y" / "X needs Y"
            (r'\b(\w+)\s+(?:requires?|needs?)\s+([\w\s]+?)(?:\s+and|\s+but|[.,]|$)',
             lambda m: (m.group(1), "requires", m.group(2).strip())),
        ]

    # ── Main learning call — happens after every interaction ─────────────────
    def learn_from_interaction(
        self,
        user_message:    str,
        ai_response:     str,
        domain:          str,
        user_id:         str = "anonymous",
        session_id:      str = "",
        verified:        bool = True,
    ) -> LearningResult:
        """
        Ek interaction ke baad yeh sab automatically hota hai:
        
        1. User message se facts extract karo
        2. AI response se facts extract karo
        3. User preferences/patterns note karo
        4. Forward chaining se nayi facts derive karo
        5. Sab store karo Knowledge Base mein
        6. Beliefs update karo
        
        Time: ~10-50ms — user ko feel nahi hoga
        """
        facts_extracted = []
        facts_stored    = 0
        beliefs_updated = 0

        # ── Extract from user message ─────────────────────────────────────
        user_facts = self._extract_facts(user_message, source="user_message", confidence=0.70)
        facts_extracted.extend(user_facts)

        # ── Note user behavior ─────────────────────────────────────────────
        user_behavior_facts = self._extract_user_behavior(
            user_message, domain, user_id, session_id
        )
        facts_extracted.extend(user_behavior_facts)

        # ── Extract from AI response (only if verified) ────────────────────
        if verified:
            ai_facts = self._extract_facts(ai_response, source="ai_response", confidence=0.80)
            facts_extracted.extend(ai_facts)

        # ── Record a user-scoped temporal view before shared KB learning ────
        try:
            self.world_model.record_facts(facts_extracted, user_id, session_id)
        except Exception as e:
            logger.warning(f"Temporal world-model update skipped: {e}")

        # ── Store all extracted facts ──────────────────────────────────────
        for fact in facts_extracted:
            try:
                self.kb.store(fact)
                facts_stored += 1
            except Exception as e:
                logger.warning(f"Could not store fact: {e}")

        # ── Forward chain to derive new facts ──────────────────────────────
        derived = []
        subjects_seen = set()
        for fact in facts_extracted[:5]:  # Top 5 most important
            if fact.subject not in subjects_seen:
                subjects_seen.add(fact.subject)
                new_facts = self.reasoner.forward_chain(fact.subject, max_steps=2)
                for nf in new_facts:
                    self.kb.store(nf)
                    derived.append(nf)

        # ── Update beliefs ─────────────────────────────────────────────────
        beliefs_updated = self._update_beliefs(facts_extracted, domain)

        # ── Metrics ────────────────────────────────────────────────────────
        metrics.increment("facts_learned_total", facts_stored)
        metrics.increment("interactions_learned_from")

        result = LearningResult(
            facts_extracted = len(facts_extracted),
            facts_stored    = facts_stored,
            beliefs_updated = beliefs_updated,
            derived_facts   = len(derived),
            summary         = (
                f"Learned {facts_stored} facts, "
                f"derived {len(derived)} new facts, "
                f"updated {beliefs_updated} beliefs"
            )
        )

        logger.info(f"Real-time learning: {result.summary}")
        return result

    # ── Extract facts from text ────────────────────────────────────────────────
    def _extract_facts(self, text: str, source: str, confidence: float) -> list[Fact]:
        """
        Text se (subject, predicate, object) triples extract karo.
        Pattern matching use karta hai — fast, deterministic.
        """
        facts = []
        text_lower = text.lower()

        for pattern, extractor in self.PREDICATE_PATTERNS:
            try:
                for match in re.finditer(pattern, text_lower, re.IGNORECASE):
                    triple = extractor(match)
                    if triple:
                        s, p, o = triple
                        s = s.strip()[:50]
                        p = p.strip().replace(" ", "_")[:30]
                        o = o.strip()[:50]

                        # Quality filter
                        if (len(s) >= 2 and len(o) >= 2 and
                            not any(word in s for word in ["the", "a", "an", "it", "this", "that"])):
                            facts.append(Fact(
                                subject    = s,
                                predicate  = p,
                                obj        = o,
                                confidence = confidence,
                                source     = source,
                            ))
            except Exception:
                continue

        return facts[:15]  # Max 15 facts per text

    # ── Extract user behavior patterns ────────────────────────────────────────
    def _extract_user_behavior(
        self, message: str, domain: str, user_id: str, session_id: str
    ) -> list[Fact]:
        """
        Track user behavior: what they ask, how they ask it, emotional state,
        expertise signals — everything needed for adaptive responses over time.
        """
        facts   = []
        msg_low = message.lower()
        uid     = f"user_{user_id[:8]}"

        # What is the user learning / asking about
        question_words = ["what is", "what are", "how to", "how do", "explain", "tell me about"]
        for qw in question_words:
            if qw in msg_low:
                after = msg_low[msg_low.index(qw) + len(qw):].strip()
                topic = after.split("?")[0].split(".")[0][:40].strip()
                if len(topic) > 2:
                    facts.append(Fact(
                        subject    = uid,
                        predicate  = "is_learning",
                        obj        = topic,
                        confidence = 0.70,
                        source     = "user_behavior",
                        session_id = session_id,
                    ))

        # Domain preference
        if domain != "general":
            facts.append(Fact(
                subject    = uid,
                predicate  = "uses_domain",
                obj        = domain,
                confidence = 0.65,
                source     = "user_behavior",
                session_id = session_id,
            ))

        # Expertise inference from message complexity
        word_count = len(message.split())
        tech_terms = sum(1 for w in message.lower().split() if len(w) > 8 and w.isalpha())
        tech_ratio = tech_terms / max(word_count, 1)

        if tech_ratio > 0.15 or word_count > 30:
            expertise = "intermediate_to_advanced"
        elif tech_ratio > 0.05 or word_count > 15:
            expertise = "beginner_to_intermediate"
        else:
            expertise = "beginner"

        facts.append(Fact(
            subject    = uid,
            predicate  = "expertise_level",
            obj        = expertise,
            confidence = 0.55,
            source     = "behavior_inference",
            session_id = session_id,
        ))

        # Emotional state tracking — feeds into tone adaptation
        if any(w in msg_low for w in ["not working","broken","hate","wtf","ugh","terrible","awful"]):
            facts.append(Fact(
                subject    = uid,
                predicate  = "expressed_frustration_in",
                obj        = domain,
                confidence = 0.80,
                source     = "emotion_detection",
                session_id = session_id,
            ))
        if any(w in msg_low for w in ["confused","don't understand","lost","unclear","stuck"]):
            facts.append(Fact(
                subject    = uid,
                predicate  = "expressed_confusion_about",
                obj        = msg_low[:40],
                confidence = 0.75,
                source     = "emotion_detection",
                session_id = session_id,
            ))

        # Response depth preference — did user ask for detail?
        if any(w in msg_low for w in ["in detail","in depth","step by step","thoroughly"]):
            facts.append(Fact(
                subject    = uid,
                predicate  = "prefers",
                obj        = "detailed_responses",
                confidence = 0.70,
                source     = "preference_detection",
                session_id = session_id,
            ))
        elif word_count <= 5:
            facts.append(Fact(
                subject    = uid,
                predicate  = "prefers",
                obj        = "concise_responses",
                confidence = 0.50,
                source     = "preference_detection",
                session_id = session_id,
            ))

        # Language style — formal vs casual
        casual_words = ["gonna","wanna","yeah","nah","btw","lol","idk","tbh","imo"]
        if any(w in msg_low for w in casual_words):
            facts.append(Fact(
                subject    = uid,
                predicate  = "communication_style",
                obj        = "casual",
                confidence = 0.65,
                source     = "style_detection",
                session_id = session_id,
            ))

        return facts

    # ── Update belief system ───────────────────────────────────────────────────
    def _update_beliefs(self, new_facts: list[Fact], domain: str) -> int:
        """
        Nayi facts ke basis pe beliefs update karo.
        """
        updated = 0
        subjects = set(f.subject for f in new_facts)

        for subject in list(subjects)[:5]:
            all_facts = self.kb.get_about(subject)
            if len(all_facts) >= 2:
                avg_conf = sum(f.confidence for f in all_facts) / len(all_facts)
                import hashlib
                belief_id = hashlib.md5(f"{subject}_{domain}".encode()).hexdigest()[:10]
                self.beliefs.add_belief(Belief(
                    belief_id   = belief_id,
                    statement   = f"I have knowledge about '{subject}' ({len(all_facts)} facts, avg confidence {avg_conf:.0%})",
                    confidence  = avg_conf,
                    domain      = domain,
                    derivation  = [str(f) for f in all_facts[:3]],
                    source      = "auto_updated",
                ))
                updated += 1

        return updated
