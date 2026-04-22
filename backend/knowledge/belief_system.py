"""
SENTIENT AI v2 — Belief System
================================
Textbook mein likha hai:
  "A rational agent should maintain beliefs about
   the world and update them as new evidence arrives."
   — Russell & Norvig

Ye METACOGNITION hai — apne knowledge ke baare mein jaanna.

Normal LLM:
  User: "Kya Python fast hai?"
  LLM: "Haan Python fast hai" (ya "nahi" — confidence? zero)

SENTIENT AI v2:
  Belief system check karta hai:
    "Python ke baare mein mujhe kya pata?"
    → Fact: Python is interpreted (confidence: 0.95)
    → Fact: Python is slower than C++ (confidence: 0.90)
    → Belief: Python speed is context-dependent (confidence: 0.85)
  
  Response: "Python ki speed context pe depend karti hai.
             Scripting ke liye fast hai, numerical ke liye
             NumPy use karo. C++ se slower hai — ye mujhe
             pata hai 90% confidence se."

YE DIFFERENCE HAI — AI jaanta hai ki use kya pata hai
aur kya nahi pata. Ye hallucination rokta hai.
"""

import json
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Optional

from backend.knowledge.knowledge_base import KnowledgeBase, Fact
from monitoring.logger import get_logger

logger = get_logger("sentient.beliefs")

BELIEFS_FILE = Path("./data/beliefs/beliefs.jsonl")
# Directory created lazily on first write


@dataclass
class Belief:
    """
    Ek higher-level belief — multiple facts se derived.
    
    Facts are raw data.
    Beliefs are interpretations.
    
    Example:
      Facts:
        (Python, is_a, interpreted_language, conf=0.95)
        (interpreted_language, is, slower_than_compiled, conf=0.90)
      
      Belief:
        "Python is slower than compiled languages"
        confidence = 0.85 (slightly lower — inference chain)
        derivation = ["Python is_a interpreted", "interpreted is slower"]
    """
    belief_id:   str
    statement:   str              # Natural language belief
    confidence:  float            # 0.0 to 1.0
    domain:      str              # "general", "coding", "science", etc.
    derivation:  list[str]        # What facts led to this belief
    source:      str = "inferred" # "inferred", "user_stated", "observed"
    timestamp:   str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict:
        return asdict(self)


class BeliefSystem:
    """
    Manages AI's beliefs — what it thinks is true and with what confidence.
    
    Ye 3 kaam karta hai:
    
    1. METACOGNITION:
       "Main jaanta hoon ki mujhe Python ke baare mein bahut pata hai"
       "Main nahi jaanta ki user ka naam kya hai"
       
    2. UNCERTAINTY TRACKING:
       Confidence scores maintain karna
       Low confidence pe → "I'm not sure, but..."
       High confidence pe → Direct answer
       
    3. CONTRADICTION DETECTION:
       Agar naya fact purane fact se contradict kare →
       Dono ki confidence ghata do
       User ko batao ki conflicting information hai
    """

    def __init__(self, kb: KnowledgeBase):
        self.kb       = kb
        self._beliefs: dict[str, Belief] = {}
        self._load()

    # ── What does AI know about a topic? ─────────────────────────────────────
    def what_i_know(self, topic: str) -> dict:
        """
        Ye AI ka self-awareness hai.
        Batata hai: kya jaanta hai, kitna confident hai, kya nahi jaanta.
        """
        facts   = self.kb.get_about(topic)
        beliefs = [b for b in self._beliefs.values()
                   if topic.lower() in b.statement.lower()]

        high_conf = [f for f in facts if f.confidence >= 0.7]
        low_conf  = [f for f in facts if f.confidence < 0.7]

        return {
            "topic":          topic,
            "facts_known":    len(facts),
            "high_confidence": [str(f) for f in high_conf[:5]],
            "uncertain":      [str(f) for f in low_conf[:3]],
            "beliefs":        [b.statement for b in beliefs[:3]],
            "knowledge_level": self._knowledge_level(len(facts)),
        }

    def _knowledge_level(self, fact_count: int) -> str:
        if fact_count == 0:   return "unknown"
        elif fact_count < 3:  return "minimal"
        elif fact_count < 8:  return "moderate"
        elif fact_count < 20: return "good"
        else:                 return "expert"

    # ── Add a new belief ──────────────────────────────────────────────────────
    def add_belief(self, belief: Belief):
        """Add ya update a belief."""
        self._beliefs[belief.belief_id] = belief
        self._persist(belief)

    # ── Check for contradictions ──────────────────────────────────────────────
    def check_contradiction(self, subject: str, predicate: str, obj: str) -> Optional[str]:
        """
        Agar naya fact purane se contradict kare toh warn karo.
        
        Example:
          Stored: (Python, is, slow)
          New:    (Python, is, fast)
          → Contradiction detected!
        """
        # Find facts with same subject+predicate but different object
        existing = self.kb.query(subject=subject, predicate=predicate)
        for fact in existing:
            if fact.obj.lower() != obj.lower():
                return (f"Contradiction: I know '{subject} {predicate} {fact.obj}' "
                        f"(conf={fact.confidence:.1f}), but now seeing "
                        f"'{subject} {predicate} {obj}'")
        return None

    # ── Format belief context for prompt ─────────────────────────────────────
    def format_self_awareness(self, topic: str) -> str:
        """
        Prompt mein inject karne ke liye AI ki self-awareness.
        Ye hallucination rokta hai.
        """
        knowledge = self.what_i_know(topic)
        level     = knowledge["knowledge_level"]

        if level == "unknown":
            return f"[SELF-AWARENESS: I have no stored knowledge about '{topic}'. I should be careful not to fabricate facts.]"
        elif level == "minimal":
            return f"[SELF-AWARENESS: I have minimal knowledge about '{topic}'. I should acknowledge uncertainty.]"
        else:
            high = knowledge["high_confidence"]
            if high:
                facts_str = "; ".join(high[:3])
                return f"[SELF-AWARENESS: I know these facts about '{topic}' with high confidence: {facts_str}]"
        return ""

    # ── Persistence ───────────────────────────────────────────────────────────
    def _persist(self, belief: Belief):
        try:
            BELIEFS_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(BELIEFS_FILE, "a") as f:
                f.write(json.dumps(belief.to_dict()) + "\n")
        except Exception as e:
            logger.error(f"Belief persist error: {e}")

    def _load(self):
        if not BELIEFS_FILE.exists():
            return
        try:
            with open(BELIEFS_FILE) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data    = json.loads(line)
                        belief  = Belief(**data)
                        self._beliefs[belief.belief_id] = belief
                    except Exception:
                        continue
        except Exception as e:
            logger.error(f"Beliefs load error: {e}")

    def stats(self) -> dict:
        return {
            "total_beliefs":    len(self._beliefs),
            "high_confidence":  sum(1 for b in self._beliefs.values() if b.confidence >= 0.7),
        }
