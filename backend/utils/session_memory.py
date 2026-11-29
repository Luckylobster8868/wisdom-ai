"""
WISDOM Persistent Session Memory
==================================
Solves the #1 Render deployment problem: every redeploy wipes RAM,
which means WISDOM forgets all user context, preferences, and ongoing
conversations.

This module writes compact per-user memory files to configurable local storage.
For cloud restarts, mount a persistent volume and point SESSION_MEMORY_DIR to it.

What it remembers per user:
  - Name, language preference, expertise level
  - Last 5 topics they asked about
  - Preferred response style (casual/technical/detailed)
  - Projects they're working on (auto-detected from messages)
  - Corrections they made ("I meant X not Y") — so we don't repeat mistakes
  - Code language preference
  - Whether they like short or long responses

Auto-detected (no user action needed):
  - Language/dialect (English, Hinglish, Hindi keywords detected)
  - Expertise signals ("I'm a beginner" vs "in production" vs "PhD")
  - Project names (GitHub repos, folder names, project descriptions)

Integration:
  Called from orchestrator.py at the start of each request to inject
  a personalisation block into the prompt. Updates after each response.

Storage:
  JSON files at SESSION_MEMORY_DIR (default ./data/sessions).
  Each user_id gets one file. Total size per user: ~4KB.
  Safe to lose — degrades gracefully to no personalisation.
"""
from __future__ import annotations

import os
import re
import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

_DIR = os.getenv("SESSION_MEMORY_DIR", "./data/sessions")
_MAX_AGE_DAYS = float(os.getenv("SESSION_MEMORY_MAX_AGE_DAYS", "30"))
_MAX_AGE_S    = _MAX_AGE_DAYS * 86400


@dataclass
class UserMemory:
    user_id:         str
    name:            Optional[str]  = None
    language_pref:   str            = "english"     # "english" | "hinglish" | "hindi"
    expertise:       str            = "unknown"     # "beginner" | "intermediate" | "expert"
    response_style:  str            = "balanced"    # "short" | "balanced" | "detailed"
    code_language:   Optional[str]  = None
    recent_topics:   list           = field(default_factory=list)   # last 8
    active_projects: list           = field(default_factory=list)   # detected project names
    corrections:     list           = field(default_factory=list)   # last 5
    positive_count:  int            = 0
    negative_count:  int            = 0
    total_turns:     int            = 0
    last_seen:       float          = field(default_factory=time.time)
    created_at:      float          = field(default_factory=time.time)


class SessionMemoryStore:
    """
    Persistent per-user memory that survives Render restarts.

    Usage:
        store = SessionMemoryStore()

        # At start of each request — get personalisation context
        mem    = store.load(user_id)
        prompt_block = store.build_prompt_block(mem)

        # After response — update memory
        store.update(user_id, user_message, ai_response, domain, quality)
    """

    def __init__(self) -> None:
        os.makedirs(_DIR, exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────────────

    def load(self, user_id: str) -> UserMemory:
        """Load user memory from disk. Returns empty memory if not found."""
        path = self._path(user_id)
        try:
            if os.path.exists(path):
                with open(path) as f:
                    data = json.load(f)
                # Evict stale memory
                if time.time() - data.get("last_seen", 0) > _MAX_AGE_S:
                    os.remove(path)
                    return UserMemory(user_id=user_id)
                return UserMemory(**{k: v for k, v in data.items() if k in UserMemory.__dataclass_fields__})
        except Exception:
            pass
        return UserMemory(user_id=user_id)

    def save(self, mem: UserMemory) -> None:
        """Write memory to disk."""
        try:
            mem.last_seen = time.time()
            with open(self._path(mem.user_id), "w") as f:
                json.dump(asdict(mem), f, indent=2)
        except Exception:
            pass   # Never crash because of memory I/O

    def update(
        self,
        user_id:      str,
        user_message: str,
        ai_response:  str,
        domain:       str  = "general",
        quality:      float = 5.0,
    ) -> UserMemory:
        """Update memory from one interaction. Call after each response."""
        mem = self.load(user_id)
        mem.total_turns += 1

        msg_lower = user_message.lower()

        # ── Name detection ────────────────────────────────────────────────
        name_match = re.search(
            r"(?:my name is|i am|i'm|call me)\s+([A-Z][a-z]{1,20})\b", user_message
        )
        if name_match:
            mem.name = name_match.group(1)

        # ── Language detection ────────────────────────────────────────────
        hinglish_words = ["bhai","yaar","kya","matlab","toh","nahi","hai","aur","tha","karo","karo","bolo"]
        hindi_count = sum(1 for w in hinglish_words if f" {w} " in f" {msg_lower} " or msg_lower.startswith(w))
        if hindi_count >= 2:
            mem.language_pref = "hinglish"

        # ── Expertise detection ───────────────────────────────────────────
        if any(w in msg_lower for w in ["i'm a beginner","im a beginner","just started","new to","learning"]):
            mem.expertise = "beginner"
        elif any(w in msg_lower for w in ["in production","my company","my team","we use","our system"]):
            mem.expertise = "expert"
        elif any(w in msg_lower for w in ["i know","i've used","i understand","familiar with"]):
            mem.expertise = "intermediate"

        # ── Response style preference ─────────────────────────────────────
        if any(w in msg_lower for w in ["keep it short","brief","tldr","summarize","quick"]):
            mem.response_style = "short"
        elif any(w in msg_lower for w in ["in detail","in depth","everything","comprehensive","thorough"]):
            mem.response_style = "detailed"

        # ── Code language ─────────────────────────────────────────────────
        lang_match = re.search(r'```(python|javascript|typescript|java|go|rust|cpp|c)\b', ai_response)
        if lang_match:
            mem.code_language = lang_match.group(1)
        for lang in ["python","javascript","typescript","java","golang","rust","flutter","dart","react","vue"]:
            if lang in msg_lower:
                mem.code_language = lang
                break

        # ── Topic tracking ────────────────────────────────────────────────
        for qw in ["what is","explain","how does","tell me about","help me with","build"]:
            if qw in msg_lower:
                after = msg_lower[msg_lower.index(qw) + len(qw):].strip()
                topic = after.split("?")[0].split(".")[0][:50].strip()
                if topic and len(topic) > 3 and topic not in mem.recent_topics:
                    mem.recent_topics.append(topic)
                    mem.recent_topics = mem.recent_topics[-8:]
                break

        # ── Project detection ─────────────────────────────────────────────
        project_match = re.search(
            r"(?:my project|my app|my system|working on|building)\s+(?:called\s+)?['\"]?([A-Za-z][A-Za-z0-9_\- ]{2,25})['\"]?",
            user_message, re.IGNORECASE
        )
        if project_match:
            proj = project_match.group(1).strip()
            if proj not in mem.active_projects:
                mem.active_projects.append(proj)
                mem.active_projects = mem.active_projects[-5:]

        # Detect WISDOM/Jarvis project specifically
        if any(w in msg_lower for w in ["wisdom","jarvis","my model","my ai","my assistant"]):
            if "WISDOM" not in mem.active_projects:
                mem.active_projects.append("WISDOM")

        # ── Corrections ───────────────────────────────────────────────────
        if any(s in msg_lower for s in ["no,","wait,","actually,","i meant","not that","wrong,"]):
            mem.corrections.append(user_message[:100])
            mem.corrections = mem.corrections[-5:]

        # ── Quality tracking ──────────────────────────────────────────────
        if quality >= 7.0:
            mem.positive_count += 1
        elif quality <= 3.0:
            mem.negative_count += 1

        self.save(mem)
        return mem

    def build_prompt_block(self, mem: UserMemory) -> str:
        """
        Build a compact personalisation block to inject into the prompt.
        Only includes what's actually known and relevant.
        """
        if mem.total_turns == 0:
            return ""

        lines = []

        if mem.name:
            lines.append(f"User's name: {mem.name}")

        if mem.language_pref == "hinglish":
            lines.append("User prefers Hinglish — mix English explanations with casual Hindi/Hinglish where natural.")

        if mem.expertise != "unknown":
            level_note = {
                "beginner":     "User is a beginner — use simple language, avoid jargon, explain basics.",
                "intermediate": "User has intermediate knowledge — skip basics, explain moderately.",
                "expert":       "User is an expert — be technical and precise, skip beginner explanations.",
            }
            lines.append(level_note[mem.expertise])

        if mem.response_style == "short":
            lines.append("User prefers SHORT responses — be concise.")
        elif mem.response_style == "detailed":
            lines.append("User prefers DETAILED responses — go deep.")

        if mem.code_language:
            lines.append(f"User's preferred language: {mem.code_language} — use it in code examples unless asked otherwise.")

        if mem.active_projects:
            lines.append(f"Active projects: {', '.join(mem.active_projects[-3:])}.")

        if mem.recent_topics:
            lines.append(f"Recent topics this user asked about: {', '.join(mem.recent_topics[-4:])}.")

        if mem.corrections:
            lines.append(f"User once corrected: \"{mem.corrections[-1]}\" — don't make the same mistake.")

        if not lines:
            return ""

        return "USER PROFILE (personalise response accordingly):\n" + "\n".join(f"  • {l}" for l in lines)

    def get_stats(self, user_id: str) -> dict:
        """Stats for the admin panel."""
        mem = self.load(user_id)
        return {
            "user_id":        user_id,
            "name":           mem.name,
            "turns":          mem.total_turns,
            "expertise":      mem.expertise,
            "style":          mem.response_style,
            "projects":       mem.active_projects,
            "language":       mem.language_pref,
            "positive_turns": mem.positive_count,
            "negative_turns": mem.negative_count,
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    def _path(self, user_id: str) -> str:
        identity = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:24]
        return os.path.join(_DIR, f"{identity}.json")
