"""
WISDOM — Conversation Context Tracker
======================================
Tracks what's happening within an active conversation session.

Separate from HippoRAG (long-term memory) — this is short-term working memory
for a single conversation. Solves the problem of the model forgetting what
it said 3 messages ago even though history is provided.

What it tracks per session:
  - Topic thread: what topics have come up
  - Code context: what code was written / what files exist
  - User corrections: if user said "no, I meant X" — remember that
  - Pending questions: questions user asked that weren't fully answered
  - Tone that's been working: if user engaged positively with casual tone, keep it
  - What was explained: don't re-explain something from 2 messages ago

This is injected as a compact context block into the prompt — not the full
history (which the router already gets), but a distilled "what matters right now."
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SessionContext:
    """Live context for one conversation session."""
    session_id:    str
    started_at:    float = field(default_factory=time.time)
    turn_count:    int   = 0

    # What topics have come up in this session
    topics:        list[str] = field(default_factory=list)

    # Files/code created in this session
    code_files:    list[str] = field(default_factory=list)
    code_language: Optional[str] = None

    # Corrections user made ("no, I meant X")
    corrections:   list[str] = field(default_factory=list)

    # Tone that's been working: "casual", "technical", "structured"
    tone_working:  Optional[str] = None

    # Things already explained — don't repeat
    explained:     list[str] = field(default_factory=list)

    # Whether user has been positive / negative
    positive_turns: int = 0
    negative_turns: int = 0


class ConversationTracker:
    """
    Lightweight session tracker — no disk persistence.
    Lives in memory for the duration of a Render instance.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, SessionContext] = {}
        self._max_sessions = 500   # Cap to prevent memory growth

    def get_or_create(self, session_id: str) -> SessionContext:
        if session_id not in self._sessions:
            # Evict oldest if at cap
            if len(self._sessions) >= self._max_sessions:
                oldest = min(self._sessions, key=lambda k: self._sessions[k].started_at)
                del self._sessions[oldest]
            self._sessions[session_id] = SessionContext(session_id=session_id)
        return self._sessions[session_id]

    def update(
        self,
        session_id:  str,
        user_message: str,
        ai_response:  str,
        domain:       str,
        quality:      float = 5.0,
    ) -> None:
        """Update session context after each turn."""
        ctx = self.get_or_create(session_id)
        ctx.turn_count += 1

        msg_lower = user_message.lower()

        # Topic tracking
        # Simple heuristic: nouns after question words are topics
        for qw in ["what is", "explain", "how does", "tell me about"]:
            if qw in msg_lower:
                after = msg_lower[msg_lower.index(qw) + len(qw):].strip()
                topic = after.split("?")[0].split(".")[0][:40].strip()
                if topic and topic not in ctx.topics:
                    ctx.topics.append(topic)
                    ctx.topics = ctx.topics[-10:]  # Keep last 10

        # Code file tracking
        import re
        file_matches = re.findall(r'##\s*📄\s*([^\n`]+\.[a-zA-Z0-9]+)', ai_response)
        for fname in file_matches:
            fname = fname.strip()
            if fname not in ctx.code_files:
                ctx.code_files.append(fname)

        # Detect code language
        lang_match = re.search(r'```(python|javascript|typescript|java|go|rust|cpp|c)\b', ai_response)
        if lang_match:
            ctx.code_language = lang_match.group(1)

        # Detect corrections
        correction_signals = ["no,", "wait,", "actually,", "i meant", "not that", "wrong,"]
        if any(s in msg_lower for s in correction_signals):
            ctx.corrections.append(user_message[:100])
            ctx.corrections = ctx.corrections[-5:]

        # Track explained topics
        header_matches = re.findall(r'^##\s+(.+)$', ai_response, re.MULTILINE)
        for h in header_matches:
            if h not in ctx.explained:
                ctx.explained.append(h.strip())
                ctx.explained = ctx.explained[-10:]

        # Tone feedback from quality and user behavior
        if quality >= 7.0:
            ctx.positive_turns += 1
        elif quality <= 3.0:
            ctx.negative_turns += 1

    def build_context_block(self, session_id: str) -> str:
        """
        Returns a compact string to inject into the prompt.
        Only includes things that actually matter for the next response.
        """
        if session_id not in self._sessions:
            return ""

        ctx = self._sessions[session_id]

        if ctx.turn_count == 0:
            return ""

        lines: list[str] = []

        # Topics in this conversation
        if ctx.topics:
            recent = ctx.topics[-4:]
            lines.append(f"Topics this session: {', '.join(recent)}")

        # Code context — don't re-create files that already exist
        if ctx.code_files:
            lines.append(f"Code already created: {', '.join(ctx.code_files[-5:])}")
            if ctx.code_language:
                lines.append(f"Language context: {ctx.code_language}")

        # User corrections — very important to not repeat the mistake
        if ctx.corrections:
            lines.append(f"User corrected: {ctx.corrections[-1]}")

        # Don't re-explain things already covered
        if len(ctx.explained) >= 2:
            lines.append(f"Already explained: {', '.join(ctx.explained[-3:])} — don't repeat.")

        if not lines:
            return ""

        return "THIS SESSION:\n" + "\n".join(f"  • {l}" for l in lines)

    def clear(self, session_id: str) -> None:
        """Remove a session from memory."""
        self._sessions.pop(session_id, None)
