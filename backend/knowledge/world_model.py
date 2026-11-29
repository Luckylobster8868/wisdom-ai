"""Per-user temporal world model backed by SQLite.

Stores observations as timestamped subject-predicate-object events. This is
deliberately small and dependency-free; it complements, rather than replaces,
the semantic KnowledgeBase and HippoRAG vector memory.
"""
from __future__ import annotations

import os
import re
import sqlite3
import hashlib
from pathlib import Path
from typing import Iterable


class TemporalWorldModel:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(
            db_path or os.getenv("WISDOM_WORLD_MODEL_DB", "./data/world_model/events.sqlite3")
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL DEFAULT '',
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    source TEXT NOT NULL,
                    occurred_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_user_subject_time "
                "ON events(user_id, subject, occurred_at DESC)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_user_object_time "
                "ON events(user_id, object, occurred_at DESC)"
            )

    def record_facts(
        self,
        facts: Iterable[object],
        user_id: str,
        session_id: str = "",
    ) -> int:
        """Persist extracted facts as observations owned by one user."""
        if not user_id or user_id == "anonymous":
            return 0

        rows = []
        for fact in facts:
            subject = str(getattr(fact, "subject", "")).strip().lower()
            predicate = str(getattr(fact, "predicate", "")).strip().lower()
            obj = str(getattr(fact, "obj", "")).strip().lower()
            occurred_at = str(getattr(fact, "timestamp", "")).strip()
            if not (subject and predicate and obj and occurred_at):
                continue
            source = str(getattr(fact, "source", "unknown"))
            confidence = float(getattr(fact, "confidence", 0.5))
            fact_id = str(getattr(fact, "fact_id", ""))
            event_id = hashlib.sha256(
                f"{user_id}|{session_id}|{fact_id}|{occurred_at}".encode("utf-8")
            ).hexdigest()
            rows.append((
                event_id, user_id, session_id, subject, predicate, obj,
                max(0.0, min(1.0, confidence)), source, occurred_at,
            ))

        if not rows:
            return 0
        with self._connect() as db:
            before = db.total_changes
            db.executemany(
                """
                INSERT OR IGNORE INTO events
                (event_id, user_id, session_id, subject, predicate, object,
                 confidence, source, occurred_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            return db.total_changes - before

    def timeline(self, entity: str, user_id: str, limit: int = 20) -> list[dict]:
        """Return an entity's observations, newest first, for one user only."""
        normalized = entity.strip().lower()
        if not normalized or not user_id:
            return []
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT subject, predicate, object, confidence, source,
                       session_id, occurred_at
                FROM events
                WHERE user_id = ? AND (
                    subject = ? OR object = ?
                    OR subject LIKE ? OR object LIKE ?
                )
                ORDER BY occurred_at DESC
                LIMIT ?
                """,
                (
                    user_id, normalized, normalized,
                    f"%{normalized}%", f"%{normalized}%",
                    max(1, min(limit, 100)),
                ),
            ).fetchall()
        return [dict(row) for row in rows]

    def context_for_text(self, text: str, user_id: str, limit: int = 8) -> str:
        """Build a compact, user-scoped temporal context for prompt enrichment."""
        if not user_id:
            return ""
        tokens = list(dict.fromkeys(
            token.lower() for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", text)
        ))
        events: list[dict] = []
        seen: set[tuple[str, str, str, str]] = set()
        for token in tokens[:12]:
            for event in self.timeline(token, user_id, limit=limit):
                key = (event["subject"], event["predicate"], event["object"], event["occurred_at"])
                if key not in seen:
                    seen.add(key)
                    events.append(event)
        events.sort(key=lambda event: event["occurred_at"], reverse=True)
        if not events:
            return ""
        lines = [
            f"- {event['subject']} --[{event['predicate']}]--> {event['object']} "
            f"(observed {event['occurred_at']}, confidence {event['confidence']:.2f})"
            for event in events[:limit]
        ]
        return "TEMPORAL WORLD MODEL (user-scoped observations):\n" + "\n".join(lines)

    def reasoning_context_for_text(self, text: str, user_id: str, limit: int = 8) -> str:
        """Summarize observed state changes and explicit causal links only."""
        if not user_id:
            return ""
        tokens = list(dict.fromkeys(
            token.lower() for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", text)
        ))[:12]
        events: list[dict] = []
        seen: set[tuple[str, str, str, str]] = set()
        for token in tokens:
            for event in self.timeline(token, user_id, limit=20):
                key = (event["subject"], event["predicate"], event["object"], event["occurred_at"])
                if key not in seen:
                    seen.add(key)
                    events.append(event)

        events.sort(key=lambda event: event["occurred_at"])
        by_relation: dict[tuple[str, str], list[dict]] = {}
        for event in events:
            by_relation.setdefault((event["subject"], event["predicate"]), []).append(event)

        changes = []
        for (subject, predicate), history in by_relation.items():
            values = list(dict.fromkeys(event["object"] for event in history))
            if len(values) > 1:
                changes.append(
                    f"- {subject} [{predicate}]: " + " -> ".join(values[-4:])
                    + " (observed values; not proof of causation)"
                )

        causal_predicates = {
            "causes", "cause", "caused", "leads_to", "lead_to",
            "resulted_in", "results_in", "triggered", "because_of",
        }
        causal = [
            event for event in events
            if event["predicate"] in causal_predicates
            or event["predicate"].startswith("causes_")
        ]

        sections = []
        if changes:
            sections.append("OBSERVED STATE CHANGES (chronological; causality not inferred):\n"
                            + "\n".join(changes[-limit:]))
        if causal:
            sections.append("EXPLICIT CAUSAL RELATIONSHIPS (from stored statements):\n" + "\n".join(
                f"- {event['subject']} --[{event['predicate']}]--> {event['object']} "
                f"(source: {event['source']}, confidence: {event['confidence']:.2f})"
                for event in causal[-limit:]
            ))
        if not sections:
            return ""
        return "WORLD-MODEL REASONING:\n" + "\n".join(sections)
