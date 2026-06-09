"""
WISDOM — Response Quality Scorer
==================================
Scores every AI response 0-10 before it's returned to the user.

Used for three things:
  1. Quality gate  — if score < 3.5 on 8b, escalate to 70b automatically
  2. Teacher gate  — only save responses scoring >= 7.0 as training data
  3. Own model     — track if WISDOM's own model is improving over time

Scoring factors:
  - Length appropriateness (too short = bad, padded = bad, right = good)
  - Content signals (has structure, examples, specific claims)
  - Anti-patterns (filler phrases, repetition, bot-speak)
  - Question coverage (does the response address what was asked)
"""

from __future__ import annotations
import re


# Phrases that always lower quality — bot-speak, filler, AI tells
_BAD_PHRASES = [
    "great question", "excellent question", "certainly!", "absolutely!",
    "of course!", "i'd be happy to", "i'd be glad to", "sure thing",
    "as an ai", "as a language model", "i cannot provide",
    "i'm unable to", "let me know if you need", "feel free to ask",
    "hope this helps", "in conclusion,", "to summarize,",
    "it's worth noting that", "it is important to note",
    "straightforward", "utilize", "leverage", "delve into",
    "dive into", "in the realm of", "in today's world",
    "at the end of the day", "touch base", "moving forward",
]

# Signals of a good, substantive response
_GOOD_SIGNALS = [
    r'\*\*[^*]+\*\*',           # bold text → structured
    r'```[\s\S]+?```',          # code block → technical
    r'^\d+\.',                  # numbered list → organized
    r'^[-•]\s',                 # bullet list → organized
    r'##\s',                    # headers → structured
    r'for example',             # concrete example
    r'such as',                 # specific instance
    r'because',                 # reasoning present
    r'\d{4}',                   # year → factual claim
    r'\d+(\.\d+)?%',            # percentage → specific
]


class ResponseQualityScorer:
    """
    Score a response 0-10 based on quality signals.
    Fast — no API calls, pure heuristics.
    """

    def score(self, prompt: str, response: str) -> float:
        if not response or not response.strip():
            return 0.0

        score = 5.0  # Start neutral
        text  = response.strip()
        lower = text.lower()
        words = text.split()
        word_count = len(words)
        prompt_lower = prompt.lower()

        # ── LENGTH SCORING ─────────────────────────────────────────────────
        # Detect what response length is appropriate for this prompt
        is_casual = (
            len(prompt.split()) <= 6 or
            any(w in prompt_lower for w in ["hi", "hello", "hey", "thanks", "ok", "bye"])
        )
        is_detailed = any(w in prompt_lower for w in [
            "explain", "in detail", "in depth", "how does", "what is",
            "step by step", "comprehensive", "teach me",
        ])

        if is_casual:
            # Casual prompt → short response is correct
            if word_count <= 30:
                score += 2.0
            elif word_count <= 60:
                score += 0.5
            else:
                score -= 2.0   # Way too long for a greeting
        elif is_detailed:
            # Detailed prompt → longer is better
            if word_count >= 300:
                score += 2.5
            elif word_count >= 150:
                score += 1.5
            elif word_count >= 80:
                score += 0.5
            else:
                score -= 2.0   # Too short for a detailed question
        else:
            # Balanced prompt → moderate length
            if 40 <= word_count <= 250:
                score += 1.5
            elif word_count < 20:
                score -= 1.5
            elif word_count > 500:
                score -= 0.5   # Getting long

        # ── ANTI-PATTERN DETECTION ──────────────────────────────────────────
        bad_count = sum(1 for phrase in _BAD_PHRASES if phrase in lower)
        score -= bad_count * 1.2

        # Starts with "I" — penalize
        if text.startswith("I ") or text.startswith("I'"):
            score -= 0.8

        # Repetition — same sentence appears twice
        sentences = [s.strip() for s in re.split(r'[.!?]', text) if len(s.strip()) > 20]
        if len(sentences) != len(set(sentences)):
            score -= 1.5

        # Response is just the error message
        if "all ai providers are unavailable" in lower:
            return 0.5
        if "rate-limited or unreachable" in lower:
            return 0.5

        # ── QUALITY SIGNALS ─────────────────────────────────────────────────
        good_hits = 0
        for pattern in _GOOD_SIGNALS:
            if re.search(pattern, text, re.MULTILINE | re.IGNORECASE):
                good_hits += 1

        score += min(good_hits * 0.4, 2.0)  # Cap at +2.0

        # ── QUESTION COVERAGE ───────────────────────────────────────────────
        # Check if key words from the prompt appear in the response
        prompt_words = set(w.lower() for w in prompt.split() if len(w) > 4)
        response_words = set(w.lower() for w in words)
        coverage = len(prompt_words & response_words) / max(len(prompt_words), 1)
        score += coverage * 1.5

        # ── FINAL CLAMP ─────────────────────────────────────────────────────
        return round(max(0.0, min(10.0, score)), 2)

    def is_training_worthy(self, score: float) -> bool:
        """True if response is good enough to train WISDOM's own model on."""
        return score >= 7.0

    def needs_escalation(self, score: float, model: str) -> bool:
        """True if a small/fast model gave a bad response and we should retry with 70b."""
        return score < 3.5 and "8b" in model
