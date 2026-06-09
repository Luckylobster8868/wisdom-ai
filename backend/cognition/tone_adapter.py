"""
WISDOM — Tone Adapter
======================
Reads what we've learned about the user and generates a tone/style
instruction block that gets injected into every generation prompt.

This is how WISDOM adapts to each user over time — not just in one session,
but across all sessions. The KB learns:
  - Their expertise level (beginner/intermediate/advanced)
  - Their preferred response depth (concise vs detailed)
  - Their communication style (formal vs casual)
  - Their emotional patterns (frustrated when stuck, excited by new things)
  - What they're actively learning

And each response is shaped accordingly — automatically, without the user
needing to say "explain it simply" or "be technical".

This is the Jarvis effect: it just knows how to talk to you.
"""

from __future__ import annotations

from backend.knowledge.knowledge_base import KnowledgeBase
from monitoring.logger import get_logger

logger = get_logger("wisdom.tone_adapter")


# Maps expertise_level KB value → prompt instruction
_EXPERTISE_INSTRUCTIONS = {
    "beginner": (
        "User is a beginner. "
        "Use plain language. No jargon without explanation. "
        "Give analogies to everyday things. "
        "Be encouraging, not condescending."
    ),
    "beginner_to_intermediate": (
        "User has some background but is still learning. "
        "Introduce technical terms with brief definitions. "
        "Examples help — use them. "
        "Don't oversimplify, but don't assume knowledge."
    ),
    "intermediate_to_advanced": (
        "User is technically capable. "
        "Use precise language and correct terminology. "
        "Skip basic explanations. "
        "They want depth, not hand-holding."
    ),
    "advanced": (
        "User is an expert. "
        "Be peer-level. Use technical terms freely. "
        "Skip all introductory content. "
        "Go straight to the interesting parts."
    ),
}

# Maps communication_style KB value → style note
_STYLE_NOTES = {
    "casual": "User communicates casually — match that register. Conversational, not formal.",
    "formal": "User communicates formally — be precise and professional.",
}

# Maps expressed_frustration_in → extra instruction
_FRUSTRATION_NOTE = (
    "User has expressed frustration with this domain before. "
    "Be extra patient and clear. Lead with the solution, skip preamble."
)

_CONFUSION_NOTE = (
    "User has expressed confusion about related topics. "
    "Start from fundamentals. Use a concrete analogy first."
)


class ToneAdapter:
    """
    Builds a user-profile context block for the generation prompt.
    Called once per request — reads from KB, returns formatted string.
    """

    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb

    def build_profile_context(self, user_id: str, domain: str = "general") -> str:
        """
        Returns a formatted string to inject into the generation prompt.
        Empty string if no profile data available yet.
        """
        if not user_id:
            return ""

        uid = f"user_{user_id[:8]}" if not user_id.startswith("user_") else user_id

        # Pull all facts we know about this user
        all_facts = self.kb.get_about(uid, min_confidence=0.4)
        if not all_facts:
            return ""

        # Organize by predicate
        profile: dict[str, list[str]] = {}
        for fact in all_facts:
            p = fact.predicate
            if p not in profile:
                profile[p] = []
            profile[p].append(fact.obj)

        lines: list[str] = []

        # Expertise
        expertise_vals = profile.get("expertise_level", [])
        if expertise_vals:
            # Take the most recent / most confident value
            expertise = expertise_vals[-1]
            instruction = _EXPERTISE_INSTRUCTIONS.get(expertise)
            if instruction:
                lines.append(f"• {instruction}")

        # Communication style
        style_vals = profile.get("communication_style", [])
        if style_vals:
            style = style_vals[-1]
            note = _STYLE_NOTES.get(style)
            if note:
                lines.append(f"• {note}")

        # Response depth preference
        prefs = profile.get("prefers", [])
        if "detailed_responses" in prefs:
            lines.append("• User prefers detailed, thorough responses.")
        elif "concise_responses" in prefs:
            lines.append("• User prefers concise, direct responses.")

        # Frustration / confusion in this domain
        frustrated_domains = profile.get("expressed_frustration_in", [])
        if domain in frustrated_domains:
            lines.append(f"• {_FRUSTRATION_NOTE}")

        confused_about = profile.get("expressed_confusion_about", [])
        if confused_about:
            lines.append(f"• {_CONFUSION_NOTE}")

        # What they've been learning recently (last 5 topics)
        learning = profile.get("is_learning", [])
        if learning:
            recent = list(dict.fromkeys(learning))[-5:]  # deduplicated, recent
            lines.append(f"• User has recently asked about: {', '.join(recent)}.")

        # Domains they use
        domains = list(dict.fromkeys(profile.get("uses_domain", [])))
        if len(domains) >= 2:
            lines.append(f"• User primarily works in: {', '.join(domains[-3:])}.")

        if not lines:
            return ""

        return (
            "USER PROFILE — adapt this response specifically to this person:\n"
            + "\n".join(lines)
        )

    def get_expertise_level(self, user_id: str) -> str:
        """Quick lookup of just the expertise level. Returns 'unknown' if not set."""
        uid = f"user_{user_id[:8]}" if not user_id.startswith("user_") else user_id
        facts = self.kb.get_about(uid, min_confidence=0.4)
        for fact in reversed(facts):  # Most recent first
            if fact.predicate == "expertise_level":
                return fact.obj
        return "unknown"
