"""
WISDOM Auto-Titler
===================
Generates a clean, short chat title from the first message of a conversation.

The problem: every chat in the sidebar shows as "New Conversation" forever
because WISDOM never generates a title. Users can't find old conversations.

This module:
  1. Takes the first user message in a session
  2. Applies fast heuristic title extraction (no API call needed for most cases)
  3. Falls back to the AI router for ambiguous/complex messages
  4. Returns a 3-6 word title, clean and human-readable

Rules for a good title:
  - Max 6 words, never truncated mid-word
  - No punctuation at the end
  - Title case
  - Remove filler words ("please", "can you", "i want to", "help me")
  - Preserve the core topic

Examples:
  "explain how transformer architecture works"  → "Transformer Architecture Explained"
  "fix the bug in my python code"               → "Python Bug Fix"
  "what's the difference between TCP and UDP"   → "TCP vs UDP Difference"
  "write a poem about the moon"                 → "Moon Poem"
  "help me build a REST API with FastAPI"       → "FastAPI REST API Build"
  "hi"                                          → "New Chat"

Integration:
  Called from orchestrator.py when turn_count == 1 (first message).
  Returned in ChatResponse.chat_title field.
  Frontend stores it and shows it in sidebar.
"""
from __future__ import annotations

import re
from typing import Optional

# Words to strip from the start of messages before making a title
_STRIP_PREFIXES = [
    r"^(please\s+|can you\s+|could you\s+|would you\s+|i want you to\s+|"
    r"i need you to\s+|help me\s+|i need\s+|i want\s+|i'd like\s+|"
    r"can you please\s+|could you please\s+|tell me\s+(about\s+|how\s+)?"
    r"write me\s+(a\s+|an\s+)?|create\s+(a\s+|an\s+|me\s+(a\s+|an\s+)?)?|"
    r"make\s+(a\s+|an\s+|me\s+(a\s+|an\s+)?)?|build\s+(a\s+|an\s+|me\s+(a\s+|an\s+)?)?|"
    r"show me\s+(how\s+to\s+)?|explain\s+(to me\s+)?(how\s+|what\s+|why\s+)?|"
    r"what\s+is\s+(a\s+|an\s+|the\s+)?|what\s+are\s+(the\s+)?|"
    r"how\s+do\s+i\s+|how\s+does\s+(a\s+|an\s+|the\s+)?|how\s+to\s+|"
    r"why\s+(is\s+|are\s+|does\s+|do\s+)?|"
    r"fix\s+(the\s+|my\s+|this\s+)?|debug\s+(the\s+|my\s+|this\s+)?|"
    r"write\s+(a\s+|an\s+|the\s+)?|generate\s+(a\s+|an\s+)?|"
    r"give me\s+(a\s+|an\s+)?|provide\s+(a\s+|an\s+)?)",
]
_PREFIX_RE = re.compile("|".join(_STRIP_PREFIXES), re.IGNORECASE)

# Topic → short title pattern replacements
_KNOWN_PATTERNS = [
    (r'\bvs\.?\s+|\bversus\b',                         " vs "),
    (r'\bdifference between (.+?) and (.+)',            r"\1 vs \2"),
    (r'\bcompare (.+?) (?:with|to|and) (.+)',           r"\1 vs \2"),
    (r'\bhow (to|do|does|did)\b',                       ""),
    (r'\b(a|an|the)\b',                                 ""),
]


def generate_title(message: str, router=None) -> str:
    """
    Generate a short, clean title for a chat from the first user message.

    Args:
        message: The first user message
        router:  Optional AI router for fallback (pass pipeline.router)

    Returns:
        3-6 word title in Title Case, or "New Chat" for very short/unclear messages.
    """
    if not message or not message.strip():
        return "New Chat"

    text = message.strip()

    # Very short messages
    if len(text.split()) <= 2:
        short_map = {
            "hi": "New Chat", "hello": "New Chat", "hey": "New Chat",
            "test": "Test Message", "help": "Help Request",
        }
        return short_map.get(text.lower(), _title_case(text))

    # ── Heuristic extraction ──────────────────────────────────────────────────
    title = _heuristic_title(text)

    # If heuristic gave something good, use it
    if title and len(title.split()) >= 2:
        return title

    # ── AI fallback for complex/ambiguous messages ────────────────────────────
    if router:
        try:
            ai_title = router.generate(
                prompt=(
                    f'Generate a SHORT, CLEAN chat title (3-5 words max) for this message:\n"{text}"\n\n'
                    "Rules:\n"
                    "- 3 to 5 words only\n"
                    "- Title Case\n"
                    "- No punctuation at end\n"
                    "- No quotes\n"
                    "- Capture the core topic\n"
                    "Output ONLY the title, nothing else."
                ),
                task_type="fast",
                system="Generate a short chat title. Output ONLY the title, no explanation.",
                max_tokens=20,
            )
            cleaned = ai_title.strip().strip('"').strip("'").rstrip(".")
            words   = cleaned.split()[:6]
            if words:
                return " ".join(words)
        except Exception:
            pass

    # Final fallback
    return title or "New Chat"


def _heuristic_title(text: str) -> str:
    """Fast heuristic title extraction — no API call."""
    # Remove common prefixes
    cleaned = _PREFIX_RE.sub("", text, count=1).strip()

    if not cleaned:
        cleaned = text

    # Apply known pattern transformations
    for pattern, replacement in _KNOWN_PATTERNS:
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)

    # Remove special chars, collapse spaces
    cleaned = re.sub(r"[\"'`*#<>{}|]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.rstrip("?.!")

    # Take first 6 meaningful words
    words = [w for w in cleaned.split() if w][:6]

    # Remove trailing small words
    while words and words[-1].lower() in {"a","an","the","in","of","to","for","and","or","my","i"}:
        words.pop()

    if not words:
        return ""

    return _title_case(" ".join(words))


def _title_case(text: str) -> str:
    """Smart title case — don't capitalise connector words unless first word."""
    lower_words = {"a","an","the","and","but","or","for","nor","on","at","to","by","in","of","vs"}
    words = text.split()
    result = []
    for i, w in enumerate(words):
        if i == 0 or w.lower() not in lower_words:
            result.append(w.capitalize())
        else:
            result.append(w.lower())
    return " ".join(result)
