"""
WISDOM Smart Semantic Cache
============================
Stops WISDOM from burning API quota on near-duplicate questions.

The problem with a simple key-value cache:
  "what is python" and "What Is Python?" and "explain python to me"
  are semantically identical but don't match as strings.

This cache uses TF-IDF cosine similarity to find near-matches.
A hit at similarity >= 0.82 returns the cached response instantly —
zero API calls, zero latency, zero quota burned.

Integration (already wired into orchestrator.py via _check_smart_cache):
  - Check BEFORE any API call
  - Store AFTER every successful response
  - Invalidates entries older than CACHE_TTL_HOURS
  - Cap at MAX_ENTRIES to avoid memory growth

Performance:
  - Lookup: O(n) cosine similarity over cached vectors, ~1ms for 500 entries
  - Storage: ~2KB per entry (TF-IDF vector + response text)
  - Memory cap: 500 entries × ~2KB = ~1MB max

Config (all via env vars):
  SMART_CACHE_ENABLED=true          (default: true)
  SMART_CACHE_THRESHOLD=0.82        (similarity cutoff, 0-1)
  SMART_CACHE_TTL_HOURS=48          (how long entries live)
  SMART_CACHE_MAX_ENTRIES=500       (max stored responses)
"""
from __future__ import annotations

import os
import re
import time
import math
import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

# ── Config ────────────────────────────────────────────────────────────────────
_ENABLED   = os.getenv("SMART_CACHE_ENABLED", "true").lower() != "false"
_THRESHOLD = float(os.getenv("SMART_CACHE_THRESHOLD", "0.55"))
_TTL_S     = float(os.getenv("SMART_CACHE_TTL_HOURS", "48")) * 3600
_MAX       = int(os.getenv("SMART_CACHE_MAX_ENTRIES", "500"))

# Questions that should never be cached (real-time sensitive)
_NOCACHE_PATTERNS = [
    r'\b(today|now|current|latest|right now|this week|this month|live|real.?time)\b',
    r'\b(price|stock|weather|news|score|status)\b',
    r'\b(my name|who am i|remember me)\b',
]
_NOCACHE_RE = re.compile("|".join(_NOCACHE_PATTERNS), re.IGNORECASE)


@dataclass
class CacheEntry:
    query:      str
    response:   str
    vector:     dict       # TF-IDF sparse vector {token: weight}
    domain:     str
    stored_at:  float = field(default_factory=time.time)
    hits:       int   = 0


class SmartSemanticCache:
    """
    TF-IDF cosine similarity cache for WISDOM responses.

    Usage:
        cache = SmartSemanticCache()

        # Check before API call
        hit = cache.get("what is python")
        if hit:
            return hit  # instant, zero API cost

        # ... call API ...

        # Store after successful response
        cache.set("what is python", response_text, domain="coding")
    """

    def __init__(self) -> None:
        self._entries: list[CacheEntry] = []
        self._enabled = _ENABLED

    # ── Public API ────────────────────────────────────────────────────────────

    def get(self, query: str, domain: str = "") -> Optional[str]:
        """
        Return cached response if a semantically similar query was seen before.
        Returns None on miss or if caching is disabled/inappropriate.
        """
        if not self._enabled or not query:
            return None
        if _NOCACHE_RE.search(query):
            return None

        self._evict_expired()
        if not self._entries:
            return None

        q_vec = self._vectorise(query)
        best_score = 0.0
        best_entry = None

        for entry in self._entries:
            # Domain filter — don't cross-contaminate (coding vs science)
            if domain and entry.domain and entry.domain != domain:
                continue
            score = self._cosine(q_vec, entry.vector)
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_score >= _THRESHOLD and best_entry:
            best_entry.hits += 1
            return best_entry.response

        return None

    def set(self, query: str, response: str, domain: str = "") -> None:
        """Store a query-response pair in the cache."""
        if not self._enabled or not query or not response:
            return
        if _NOCACHE_RE.search(query):
            return
        if len(response.split()) < 10:
            return   # Don't cache trivially short responses

        # Enforce max size — evict oldest
        if len(self._entries) >= _MAX:
            self._entries.sort(key=lambda e: e.stored_at)
            self._entries = self._entries[_MAX // 5:]   # Remove oldest 20%

        self._entries.append(CacheEntry(
            query    = query,
            response = response,
            vector   = self._vectorise(query),
            domain   = domain,
        ))

    def stats(self) -> dict:
        """Cache health stats — exposed via /health endpoint."""
        total_hits = sum(e.hits for e in self._entries)
        return {
            "enabled":     self._enabled,
            "entries":     len(self._entries),
            "total_hits":  total_hits,
            "threshold":   _THRESHOLD,
            "ttl_hours":   _TTL_S / 3600,
        }

    def clear(self) -> None:
        self._entries.clear()

    # ── Internal ──────────────────────────────────────────────────────────────

    def _evict_expired(self) -> None:
        now = time.time()
        self._entries = [e for e in self._entries if now - e.stored_at < _TTL_S]

    # Common synonyms in tech/AI domain — normalised to canonical form
    _SYNONYMS = {
        "transformers": "transformer", "nets": "network", "networks": "network",
        "ml": "machinelearn", "ai": "artificialintelligence",
        "llms": "llm", "llm": "languagemodel", "gpt": "languagemodel",
        "dl": "deeplearn", "nn": "neuralnetwork", "nns": "neuralnetwork",
        "js": "javascript", "ts": "typescript", "py": "python",
        "algo": "algorithm", "algos": "algorithm",
        "db": "database", "dbs": "database",
        "api": "interface", "apis": "interface",
        "repo": "repository", "repos": "repository",
        "auth": "authentication", "config": "configuration",
        "async": "asynchronous", "sync": "synchronous",
        "func": "function", "funcs": "function",
        "ops": "operation", "op": "operation",
        "params": "parameter", "param": "parameter",
        "var": "variable", "vars": "variable",
    }

    @staticmethod
    def _tokenise(text: str) -> list[str]:
        """Lowercase, strip punctuation, remove stopwords, apply light stemming + synonyms."""
        _STOP = {
            "a","an","the","is","are","was","were","be","been","being",
            "have","has","had","do","does","did","will","would","could",
            "should","may","might","shall","can","to","of","in","for",
            "on","with","at","by","from","as","into","through","about",
            "what","how","why","when","where","which","who","please","me",
            "my","i","you","your","we","it","this","that","these","those",
            "work","works","working","use","used","using","make","made",
        }

        def _stem(w: str) -> str:
            # Apply synonym map first (handles irregular forms)
            if w in SmartSemanticCache._SYNONYMS:
                return SmartSemanticCache._SYNONYMS[w]
            # Light suffix strip — shorter suffixes LAST to avoid over-stemming
            for suffix in ("tion","ness","ment","ing","ers","ed","es","s"):
                if len(w) > len(suffix) + 4 and w.endswith(suffix):
                    stemmed = w[:-len(suffix)]
                    # Don't over-stem — apply synonym map again on result
                    return SmartSemanticCache._SYNONYMS.get(stemmed, stemmed)
            return w

        tokens = re.findall(r"[a-z0-9]+", text.lower())
        stemmed = []
        for t in tokens:
            if len(t) > 1 and t not in _STOP:
                s = _stem(t)
                if s and len(s) > 1 and s not in _STOP:
                    stemmed.append(s)
        return stemmed

    def _vectorise(self, text: str) -> dict:
        """Build a TF-IDF-weighted sparse vector with Laplace smoothing."""
        tokens = self._tokenise(text)
        if not tokens:
            return {}
        tf = Counter(tokens)
        total  = len(tokens)
        n_docs = len(self._entries) + 1   # +1 for the current doc

        vec = {}
        for token, count in tf.items():
            tf_score = count / total
            # Smoothed IDF: log((N+1) / (df+1)) + 1
            # The +1 outside ensures non-zero even when df==N (word in every doc)
            df  = sum(1 for e in self._entries if token in e.vector) + 1
            idf = math.log((n_docs + 1) / df) + 1.0
            vec[token] = tf_score * idf
        return vec

    @staticmethod
    def _cosine(a: dict, b: dict) -> float:
        """Cosine similarity between two sparse TF-IDF vectors."""
        if not a or not b:
            return 0.0
        common = set(a) & set(b)
        if not common:
            return 0.0
        dot  = sum(a[k] * b[k] for k in common)
        mag_a = math.sqrt(sum(v*v for v in a.values()))
        mag_b = math.sqrt(sum(v*v for v in b.values()))
        if mag_a < 1e-9 or mag_b < 1e-9:
            return 0.0
        return dot / (mag_a * mag_b)
