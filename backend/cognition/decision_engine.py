"""Transparent, user-scoped action ranking for Wisdom.

This engine ranks proposed actions; it does not execute them. Scores are
decision heuristics, not probabilities or guarantees of success.
"""
from __future__ import annotations

import json
import os
import sqlite3
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping


class DecisionEngine:
    """Rank candidate actions against benefits, goals, costs, and risk."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(
            db_path or os.getenv("WISDOM_DECISIONS_DB", "./data/decisions/decisions.sqlite3")
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS decisions (
                    decision_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    chosen_action TEXT NOT NULL,
                    score REAL NOT NULL,
                    rationale TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    outcome REAL,
                    outcome_notes TEXT NOT NULL DEFAULT ''
                )"""
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_decisions_user_time "
                "ON decisions(user_id, created_at DESC)"
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _unit(value: object, field: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be a number between 0 and 1") from exc
        if not 0.0 <= number <= 1.0:
            raise ValueError(f"{field} must be between 0 and 1")
        return number

    @staticmethod
    def _goal_alignment(action: Mapping, goals: Iterable[object]) -> float:
        if "goal_alignment" in action:
            return DecisionEngine._unit(action["goal_alignment"], "goal_alignment")
        action_words = set(str(action.get("description", "")).lower().split())
        goal_words: set[str] = set()
        for goal in goals:
            if isinstance(goal, Mapping):
                description = goal.get("description", "")
                active = goal.get("status", "active") == "active"
            else:
                description = getattr(goal, "description", "")
                active = getattr(goal, "is_active", True)
            if active:
                goal_words.update(str(description).lower().split())
        if not action_words or not goal_words:
            return 0.5
        overlap = len(action_words & goal_words)
        return min(1.0, overlap / max(1, min(len(action_words), 8)))

    def decide(
        self,
        actions: Iterable[Mapping],
        user_id: str,
        goals: Iterable[object] = (),
        max_risk: float = 0.75,
        max_cost: float = 1.0,
    ) -> dict:
        """Rank alternatives, persist the selected option, and explain exclusions.

        Each action needs id, description, expected_benefit, cost, and risk.
        reversibility and goal_alignment are optional values in [0, 1].
        """
        if not user_id or user_id == "anonymous":
            raise ValueError("Decision records require a user-scoped identity")
        risk_limit = self._unit(max_risk, "max_risk")
        cost_limit = self._unit(max_cost, "max_cost")
        goal_list = list(goals)
        ranked, rejected, seen = [], [], set()

        for action in actions:
            action_id = str(action.get("id", "")).strip()
            description = str(action.get("description", "")).strip()
            if not action_id or not description or action_id in seen:
                rejected.append({"id": action_id, "reason": "missing or duplicate id/description"})
                continue
            seen.add(action_id)
            benefit = self._unit(action.get("expected_benefit"), "expected_benefit")
            cost = self._unit(action.get("cost"), "cost")
            risk = self._unit(action.get("risk"), "risk")
            reversible = self._unit(action.get("reversibility", 0.5), "reversibility")
            alignment = self._goal_alignment(action, goal_list)

            if risk > risk_limit or cost > cost_limit:
                reasons = []
                if risk > risk_limit:
                    reasons.append("risk exceeds configured limit")
                if cost > cost_limit:
                    reasons.append("cost exceeds configured limit")
                rejected.append({"id": action_id, "reason": "; ".join(reasons)})
                continue

            # A transparent heuristic: goals and benefit matter most; risk is
            # penalized more heavily than cost; reversibility rewards options.
            score = (
                0.35 * benefit + 0.30 * alignment + 0.15 * reversible
                - 0.10 * cost - 0.25 * risk
            )
            ranked.append({
                "id": action_id,
                "description": description,
                "score": round(score, 4),
                "expected_benefit": benefit,
                "goal_alignment": round(alignment, 4),
                "cost": cost,
                "risk": risk,
                "reversibility": reversible,
                "rationale": (
                    "Weighted heuristic: 0.35 benefit + 0.30 goal alignment "
                    "+ 0.15 reversibility - 0.10 cost - 0.25 risk."
                ),
            })

        ranked.sort(key=lambda item: (-item["score"], item["id"]))
        if not ranked:
            return {"selected": None, "alternatives": [], "rejected": rejected,
                    "decision_id": None, "warning": "No candidate met the supplied constraints."}

        selected = ranked[0]
        created_at = datetime.now(timezone.utc).isoformat()
        decision_id = hashlib.sha256(
            f"{user_id}|{selected['id']}|{created_at}|{os.urandom(8).hex()}".encode()
        ).hexdigest()
        rationale = json.dumps({
            "selected": selected,
            "alternatives": ranked[1:],
            "rejected": rejected,
        }, sort_keys=True)
        with self._connect() as db:
            db.execute(
                """INSERT INTO decisions
                (decision_id,user_id,chosen_action,score,rationale,created_at)
                VALUES (?,?,?,?,?,?)""",
                (decision_id, user_id, selected["id"], selected["score"], rationale, created_at),
            )
        return {
            "decision_id": decision_id,
            "selected": selected,
            "alternatives": ranked[1:],
            "rejected": rejected,
            "warning": "Ranking is a heuristic, not a probability. No action was executed.",
        }

    def record_outcome(
        self, decision_id: str, user_id: str, outcome: float, notes: str = ""
    ) -> bool:
        """Attach an observed 0..1 outcome to a decision owned by this user."""
        value = self._unit(outcome, "outcome")
        if not decision_id or not user_id:
            return False
        with self._connect() as db:
            cursor = db.execute(
                """UPDATE decisions SET outcome=?, outcome_notes=?
                   WHERE decision_id=? AND user_id=? AND outcome IS NULL""",
                (value, notes.strip(), decision_id, user_id),
            )
            return cursor.rowcount == 1

    def performance(self, user_id: str) -> dict:
        """Summarize observed outcomes; unscored decisions are not failures."""
        if not user_id:
            return {"decisions": 0, "scored": 0, "pending": 0, "mean_outcome": None}
        with self._connect() as db:
            row = db.execute(
                """SELECT COUNT(*) AS total, COUNT(outcome) AS scored,
                          AVG(outcome) AS mean_outcome
                   FROM decisions WHERE user_id=?""",
                (user_id,),
            ).fetchone()
        total, scored = int(row["total"]), int(row["scored"])
        mean = row["mean_outcome"]
        return {
            "decisions": total,
            "scored": scored,
            "pending": total - scored,
            "mean_outcome": round(float(mean), 4) if mean is not None else None,
        }
