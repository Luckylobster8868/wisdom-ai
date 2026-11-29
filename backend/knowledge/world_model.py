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

    
            db.execute("""CREATE TABLE IF NOT EXISTS predictions (
                prediction_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, subject TEXT NOT NULL,
                predicate TEXT NOT NULL, expected_object TEXT NOT NULL, rationale TEXT NOT NULL,
                confidence REAL NOT NULL, evidence TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'pending',
                observed_object TEXT NOT NULL DEFAULT '', observed_at TEXT NOT NULL DEFAULT '')""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_predictions_user_status ON predictions(user_id, status, subject, predicate)")
    def record_facts(
        self,
        facts: Iterable[object],
        user_id: str,
        session_id: str = "",
    ) -> int:
        """Persist extracted facts as observations owned by one user."""
        if not user_id or user_id == "anonymous":
            return 0

        facts = list(facts)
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
            inserted = db.total_changes - before
        self.evaluate_predictions(facts, user_id)
        return inserted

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
                ),            ).fetchall()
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


    def create_prediction(self, user_id: str, subject: str, predicate: str,
                          expected_object: str, rationale: str, confidence: float,
                          expires_at: str = "", evidence: str = "") -> str:
        """Persist a falsifiable hypothesis; callers must provide its evidence."""
        subject, predicate, expected_object = (subject.strip().lower(),
            predicate.strip().lower(), expected_object.strip().lower())
        if not user_id or user_id == "anonymous":
            raise ValueError("A persistent prediction requires an authenticated user")
        if not (subject and predicate and expected_object and rationale.strip()):
            raise ValueError("subject, predicate, expected_object and rationale are required")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        from datetime import datetime, timezone
        created_at = datetime.now(timezone.utc).isoformat()
        prediction_id = hashlib.sha256(
            f"{user_id}|{subject}|{predicate}|{expected_object}|{created_at}|{os.urandom(8).hex()}".encode()
        ).hexdigest()
        with self._connect() as db:
            db.execute("""INSERT INTO predictions
                (prediction_id,user_id,subject,predicate,expected_object,rationale,confidence,
                 evidence,created_at,expires_at,status)
                VALUES (?,?,?,?,?,?,?,?,?,?,'pending')""",
                (prediction_id,user_id,subject,predicate,expected_object,rationale.strip(),
                 confidence,evidence.strip(),created_at,expires_at))
        return prediction_id

    def pending_predictions(self, user_id: str, limit: int = 50) -> list[dict]:
        if not user_id:
            return []
        with self._connect() as db:
            rows = db.execute("""SELECT prediction_id,subject,predicate,expected_object,rationale,
                confidence,evidence,created_at,expires_at FROM predictions
                WHERE user_id=? AND status='pending' ORDER BY created_at ASC LIMIT ?""",
                (user_id,max(1,min(limit,200)))).fetchall()
        return [dict(row) for row in rows]

    def evaluate_predictions(self, facts: Iterable[object], user_id: str) -> int:
        """Resolve predictions against later observations of the same relation."""
        if not user_id or user_id == "anonymous":
            return 0
        observations = []
        for fact in facts:
            values = (str(getattr(fact,"subject","")).strip().lower(),
                str(getattr(fact,"predicate","")).strip().lower(),
                str(getattr(fact,"obj","")).strip().lower(),
                str(getattr(fact,"timestamp","")).strip())
            if all(values):
                observations.append(values)
        resolved = 0
        with self._connect() as db:
            for subject,predicate,obj,observed_at in observations:
                pending = db.execute("""SELECT prediction_id,expected_object,expires_at
                    FROM predictions WHERE user_id=? AND subject=? AND predicate=?
                    AND status='pending' AND created_at<=?""",
                    (user_id,subject,predicate,observed_at)).fetchall()
                for prediction in pending:
                    status = ("expired" if prediction["expires_at"] and observed_at > prediction["expires_at"]
                        else "correct" if obj == prediction["expected_object"] else "incorrect")
                    db.execute("""UPDATE predictions SET status=?,observed_object=?,observed_at=?
                        WHERE prediction_id=? AND user_id=? AND status='pending'""",
                        (status,obj,observed_at,prediction["prediction_id"],user_id))
                    resolved += db.execute("SELECT changes()").fetchone()[0]
        return resolved


    def simulate_scenario(
        self,
        initiators: Iterable[str],
        user_id: str,
        max_depth: int = 3,
        limit: int = 30,
    ) -> dict:
        """Trace hypothetical consequences through explicitly stored causal links.

        This is a transparent graph traversal, not a learned physical simulator.
        It never treats ordinary temporal co-occurrence as a causal edge.
        """
        starts = list(dict.fromkeys(
            value.strip().lower() for value in initiators if value and value.strip()
        ))
        if not user_id or not starts:
            return {"initiators": starts, "consequences": [], "assumptions": []}
        depth_limit = max(1, min(int(max_depth), 5))
        result_limit = max(1, min(int(limit), 100))
        causal_predicates = (
            "causes", "cause", "caused", "leads_to", "lead_to",
            "resulted_in", "results_in", "triggered", "because_of",
        )
        placeholders = ",".join("?" for _ in causal_predicates)
        with self._connect() as db:
            rows = db.execute(
                f"""SELECT subject, predicate, object, confidence, source, occurred_at
                    FROM events
                    WHERE user_id = ? AND
                    (predicate IN ({placeholders}) OR predicate LIKE 'causes_%')
                    ORDER BY occurred_at ASC""",
                (user_id, *causal_predicates),
            ).fetchall()

        graph: dict[str, list[dict]] = {}
        for row in rows:
            edge = dict(row)
            graph.setdefault(edge["subject"], []).append(edge)

        # Each path is kept independently so alternative causal routes remain visible.
        queue = [(start, [start], 1.0, []) for start in starts]
        consequences = []
        while queue and len(consequences) < result_limit:
            node, path, confidence, evidence = queue.pop(0)
            if len(evidence) >= depth_limit:
                continue
            for edge in graph.get(node, []):
                target = edge["object"]
                if target in path:
                    continue
                next_path = path + [target]
                next_confidence = confidence * max(0.0, min(1.0, float(edge["confidence"])))
                next_evidence = evidence + [{
                    "subject": edge["subject"],
                    "predicate": edge["predicate"],
                    "object": target,
                    "source": edge["source"],
                    "observed_at": edge["occurred_at"],
                    "confidence": edge["confidence"],
                }]
                consequences.append({
                    "consequence": target,
                    "path": next_path,
                    "depth": len(next_evidence),
                    "confidence": round(next_confidence, 4),
                    "evidence": next_evidence,
                    "interpretation": "hypothetical consequence if the initiating condition holds",
                })
                queue.append((target, next_path, next_confidence, next_evidence))
                if len(consequences) >= result_limit:
                    break

        return {
            "initiators": starts,
            "consequences": consequences,
            "assumptions": [
                "Initiating conditions are hypothetical, not confirmed events.",
                "Only explicitly stored causal predicates are traversed.",
                "Edge confidence values are multiplied as a heuristic, not a calibrated probability.",
                "Missing causal links mean unknown consequences, not proof of no effect.",
            ],
        }

    def prediction_metrics(self, user_id: str) -> dict:
        if not user_id:
            return {"correct":0,"incorrect":0,"expired":0,"pending":0,"accuracy":None}
        with self._connect() as db:
            rows=db.execute("SELECT status,COUNT(*) AS n FROM predictions WHERE user_id=? GROUP BY status",
                (user_id,)).fetchall()
        counts={row["status"]:row["n"] for row in rows}
        correct,incorrect=counts.get("correct",0),counts.get("incorrect",0)
        scored=correct+incorrect
        return {"correct":correct,"incorrect":incorrect,"expired":counts.get("expired",0),
            "pending":counts.get("pending",0),"accuracy":round(correct/scored,4) if scored else None}
