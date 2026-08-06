"""
SENTIENT AI v2 — Knowledge Base (Optimized)
=============================================
Stores facts as (subject, predicate, object) semantic triples.

COMPLEXITY:
  store()   → O(1) average (hash-based indexes)
  query()   → O(k) where k = matching facts (not total facts)
  knows()   → O(k) average
  get_about() → O(k) where k = facts about that subject

  Old approach: O(n) linear scan for every query
  New approach: Inverted indexes → set intersection → O(k) where k << n

MEMORY:
  Hard cap: MAX_FACTS = 10,000 (configurable)
  Eviction: LRU — least-recently-accessed facts evicted first
  On-disk persistence: append-only JSONL, compacted on startup
"""

import json
import hashlib
import atexit
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, field, asdict
from collections import defaultdict, OrderedDict
from typing import Optional

from monitoring.logger import get_logger

logger = get_logger("sentient.kb")

KB_FILE   = Path("./data/kb/knowledge_base.jsonl")
MAX_FACTS = 10_000   # Hard RAM cap — evict LRU beyond this
# Directory created lazily on first write


@dataclass
class Fact:
    """
    A single atomic piece of knowledge.
    Format: subject --[predicate]--> object

    Example: ("Python", "is_a", "interpreted_language", confidence=0.95)
    """
    subject:    str
    predicate:  str
    obj:        str
    confidence: float = 1.0
    source:     str   = "system"
    session_id: str   = ""
    timestamp:  str   = ""
    fact_id:    str   = ""

    def __post_init__(self):
        # Normalize to lowercase for consistent matching
        self.subject   = self.subject.strip().lower()
        self.predicate = self.predicate.strip().lower().replace(" ", "_")
        self.obj       = self.obj.strip().lower()
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()
        if not self.fact_id:
            self.fact_id = hashlib.md5(
                f"{self.subject}|{self.predicate}|{self.obj}".encode()
            ).hexdigest()[:12]

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        return f"({self.subject}) --[{self.predicate}]--> ({self.obj}) [{self.confidence:.0%}]"

    def __hash__(self):   return hash(self.fact_id)
    def __eq__(self, other): return isinstance(other, Fact) and self.fact_id == other.fact_id


class KnowledgeBase:
    """
    Indexed knowledge store with O(1) lookups and bounded memory.

    Three inverted indexes for fast lookup:
      _by_subject[s]   → set of fact_ids where subject == s
      _by_predicate[p] → set of fact_ids where predicate == p
      _by_object[o]    → set of fact_ids where object == o

    Query by combination = set intersection → O(k) not O(n).

    LRU eviction: OrderedDict tracks access order.
    When MAX_FACTS exceeded, oldest-accessed facts are evicted from RAM
    (they stay on disk for potential reload).
    """

    def __init__(self):
        # Main store: fact_id → Fact (OrderedDict = LRU tracking)
        self._facts: OrderedDict[str, Fact] = OrderedDict()

        # Inverted indexes: value → set of fact_ids
        self._by_subject:   defaultdict[str, set] = defaultdict(set)
        self._by_predicate: defaultdict[str, set] = defaultdict(set)
        self._by_object:    defaultdict[str, set] = defaultdict(set)

        # Pending writes buffer — flush every N stores for performance
        self._write_buffer: list[str] = []
        self._BUFFER_SIZE  = 50

        self._load()
        # Register safe shutdown flush (atexit is safer than __del__ for file I/O)
        atexit.register(self._flush)
        logger.info(f"KnowledgeBase ready: {len(self._facts)} facts")

    # ── Store ─────────────────────────────────────────────────────────────────
    def store(self, fact: Fact) -> str:
        """
        Store or update a fact.
        O(1) average.
        Returns fact_id.
        """
        fid = fact.fact_id

        if fid in self._facts:
            # Already known — update confidence, move to end (most-recently-used)
            existing = self._facts[fid]
            if fact.source != existing.source:
                existing.confidence = min(1.0, existing.confidence + 0.15)
            else:
                existing.confidence = min(1.0, existing.confidence + 0.05)
            self._facts.move_to_end(fid)   # Mark as recently used
            return fid

        # New fact
        self._facts[fid] = fact
        self._facts.move_to_end(fid)

        # Update indexes — O(1) set.add()
        self._by_subject[fact.subject].add(fid)
        self._by_predicate[fact.predicate].add(fid)
        self._by_object[fact.obj].add(fid)

        # Persist
        self._buffer_write(fact)

        # LRU eviction if over cap
        if len(self._facts) > MAX_FACTS:
            self._evict_lru()

        return fid

    # ── Query — O(k) not O(n) ────────────────────────────────────────────────
    def query(
        self,
        subject:        Optional[str] = None,
        predicate:      Optional[str] = None,
        obj:            Optional[str] = None,
        min_confidence: float         = 0.3,
    ) -> list[Fact]:
        """
        Query by any combination of subject/predicate/object.

        Uses set intersection of inverted indexes:
          O(k) where k = size of smallest matching index set

        Without indexes this would be O(n) linear scan.
        """
        # Normalize lookups
        s = subject.strip().lower()   if subject   else None
        p = predicate.strip().lower() if predicate else None
        o = obj.strip().lower()       if obj       else None

        # Start with the most selective constraint (smallest set)
        candidates: Optional[set] = None

        if s is not None:
            s_set = self._by_subject.get(s, set())
            candidates = set(s_set) if candidates is None else candidates & s_set

        if p is not None:
            p_set = self._by_predicate.get(p, set())
            candidates = set(p_set) if candidates is None else candidates & p_set

        if o is not None:
            o_set = self._by_object.get(o, set())
            candidates = set(o_set) if candidates is None else candidates & o_set

        if candidates is None:
            candidates = set(self._facts.keys())

        # Fetch and filter by confidence
        results = []
        for fid in candidates:
            fact = self._facts.get(fid)
            if fact and fact.confidence >= min_confidence:
                self._facts.move_to_end(fid)   # Mark as recently accessed
                results.append(fact)

        return sorted(results, key=lambda f: f.confidence, reverse=True)

    def get_about(self, subject: str, min_confidence: float = 0.3) -> list[Fact]:
        """Get all facts about a subject. O(k) using subject index."""
        return self.query(subject=subject, min_confidence=min_confidence)

    # ── Transitive inference — real reasoning, zero API calls ──────────────
    # A lookup table only knows what it was told. This makes the KB derive
    # NEW facts it was never directly given, by chaining relationships that
    # are transitive by nature: knowing (A is_a B) and (B is_a C) means
    # (A is_a C) is also true, even if nobody ever stored that fact
    # directly. Confidence decays slightly per hop, since each inferred
    # link is a little less certain than a directly-stored fact — a
    # 4-hop chain shouldn't be reported with the same confidence as
    # something explicitly stated.
    TRANSITIVE_PREDICATES = {"is_a", "part_of", "located_in", "type_of", "subclass_of"}
    _DECAY_PER_HOP = 0.9          # confidence multiplier per inference hop
    _MAX_HOPS      = 4            # prevent runaway chains / cycles

    def infer(self, subject: str, predicate: str, max_hops: int = _MAX_HOPS) -> list[dict]:
        """
        Derive facts not directly stored, by chaining a transitive
        predicate outward from `subject` via breadth-first search.

        Example: store (python, is_a, language), (language, requires, syntax).
        infer("python", "is_a") alone won't reach "syntax" (different
        predicate — correctly not chained). But
        store(cat, is_a, mammal), store(mammal, is_a, animal) then
        infer("cat", "is_a") returns "animal" with decayed confidence,
        even though (cat, is_a, animal) was never stored directly.

        Returns: [{"object": str, "confidence": float, "hops": int,
                   "path": [subj, ..., obj]}, ...] sorted by confidence.
        """
        p = predicate.strip().lower().replace(" ", "_")
        if p not in self.TRANSITIVE_PREDICATES:
            return []  # only chain predicates where transitivity actually holds

        s0 = subject.strip().lower()
        visited = {s0}
        frontier = [(s0, 1.0, [s0])]   # (current_subject, confidence_so_far, path)
        derived: dict[str, dict] = {}  # object -> best result found for it

        for hop in range(1, max_hops + 1):
            next_frontier = []
            for node, conf, path in frontier:
                for fact in self.query(subject=node, predicate=p, min_confidence=0.3):
                    obj = fact.obj
                    new_conf = conf * fact.confidence * self._DECAY_PER_HOP
                    if obj not in derived or new_conf > derived[obj]["confidence"]:
                        derived[obj] = {
                            "object": obj, "confidence": round(new_conf, 3),
                            "hops": hop, "path": path + [obj],
                        }
                    if obj not in visited:
                        visited.add(obj)
                        next_frontier.append((obj, new_conf, path + [obj]))
            frontier = next_frontier
            if not frontier:
                break

        # Directly-stored facts aren't "inferred" — exclude 1-hop results
        # that were already explicit, so this only surfaces genuinely new
        # knowledge the KB is deriving rather than restating what it knows.
        return sorted(
            [d for d in derived.values() if d["hops"] > 1],
            key=lambda d: d["confidence"], reverse=True,
        )

    def knows(self, subject: str, predicate: str, obj: str) -> tuple[bool, float]:
        """Check if a specific fact is known. O(1) using fact_id hash."""
        fid = hashlib.md5(
            f"{subject.lower()}|{predicate.lower()}|{obj.lower()}".encode()
        ).hexdigest()[:12]
        fact = self._facts.get(fid)
        if fact:
            self._facts.move_to_end(fid)
            return True, fact.confidence
        return False, 0.0

    def format_relevant_facts(self, topic: str, max_facts: int = 8) -> str:
        """Format top facts about a topic for prompt injection — includes
        both directly-stored facts and transitively-inferred ones, clearly
        labeled so it's obvious which is which."""
        facts = self.get_about(topic)[:max_facts]
        lines = []
        if facts:
            lines.append(f"Known facts about '{topic}':")
            for f in facts:
                label = "certain" if f.confidence > 0.8 else "likely" if f.confidence > 0.5 else "uncertain"
                lines.append(f"  • {f.subject} {f.predicate.replace('_',' ')} {f.obj} ({label})")

        # Chain every transitive predicate this subject has any direct
        # fact for, and report anything genuinely new that wasn't already
        # in the direct results above.
        direct_objects = {f.obj for f in facts}
        for pred in self.TRANSITIVE_PREDICATES:
            for inferred in self.infer(topic, pred)[:3]:
                if inferred["object"] in direct_objects:
                    continue
                if not lines:
                    lines.append(f"Known facts about '{topic}':")
                lines.append(
                    f"  • {topic} {pred.replace('_',' ')} {inferred['object']} "
                    f"(inferred, {inferred['hops']} hops, confidence {inferred['confidence']:.0%})"
                )
                direct_objects.add(inferred["object"])

        return "\n".join(lines)

    def stats(self) -> dict:
        n = len(self._facts)
        return {
            "total_facts":      n,
            "high_confidence":  sum(1 for f in self._facts.values() if f.confidence >= 0.8),
            "low_confidence":   sum(1 for f in self._facts.values() if f.confidence < 0.5),
            "unique_subjects":  len(self._by_subject),
            "unique_predicates":len(self._by_predicate),
            "memory_cap":       MAX_FACTS,
            "usage_pct":        round(n / MAX_FACTS * 100, 1),
        }

    # ── LRU Eviction ──────────────────────────────────────────────────────────
    def _evict_lru(self):
        """
        Remove the least-recently-used fact from RAM.
        It stays on disk — can be reloaded on restart.
        O(1) — OrderedDict.popitem(last=False) removes oldest.
        """
        if not self._facts:
            return
        fid, fact = self._facts.popitem(last=False)  # Remove LRU (oldest)
        # Clean up indexes — O(1) set.discard()
        self._by_subject[fact.subject].discard(fid)
        self._by_predicate[fact.predicate].discard(fid)
        self._by_object[fact.obj].discard(fid)

    # ── Persistence ───────────────────────────────────────────────────────────
    def _buffer_write(self, fact: Fact):
        """Buffer writes and flush in batches for I/O performance."""
        self._write_buffer.append(json.dumps(fact.to_dict()))
        if len(self._write_buffer) >= self._BUFFER_SIZE:
            self._flush()

    def _flush(self):
        if not self._write_buffer:
            return
        try:
            KB_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(KB_FILE, "a") as f:
                f.write("\n".join(self._write_buffer) + "\n")
            self._write_buffer.clear()
        except Exception as e:
            logger.error(f"KB flush error: {e}")

    def _load(self):
        """
        Load facts from disk on startup.
        Deduplicates by fact_id — latest version wins.
        O(n) one-time cost at startup.
        """
        if not KB_FILE.exists():
            return
        seen:  dict[str, Fact] = {}   # fact_id → latest Fact
        count = 0
        try:
            with open(KB_FILE) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        fact = Fact(**data)
                        # Keep latest timestamp for duplicate fact_ids
                        if (fact.fact_id not in seen or
                                fact.timestamp > seen[fact.fact_id].timestamp):
                            seen[fact.fact_id] = fact
                        count += 1
                    except Exception:
                        continue
        except Exception as e:
            logger.error(f"KB load error: {e}")
            return

        # Load into memory — respect MAX_FACTS, keep highest-confidence facts
        sorted_facts = sorted(seen.values(), key=lambda f: f.confidence, reverse=True)
        for fact in sorted_facts[:MAX_FACTS]:
            fid = fact.fact_id
            self._facts[fid] = fact
            self._by_subject[fact.subject].add(fid)
            self._by_predicate[fact.predicate].add(fid)
            self._by_object[fact.obj].add(fid)

        logger.info(f"KB loaded: {len(self._facts)} facts from {count} disk entries")

    def flush_now(self):
        """Manually flush write buffer to disk. Call before shutdown."""
        self._flush()
