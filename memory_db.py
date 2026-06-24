"""
Wisdom AI — Persistent Memory & Learning Database
===================================================
SQLite-based local database that makes Wisdom genuinely adaptive over time.

What it stores:
  - Every command given, how it was interpreted, whether it succeeded
  - User corrections ("no I meant...") mapped to correct interpretations
  - Preferences learned from behaviour (volume level, response style, apps used)
  - Activity patterns (when you work, how long, what you do)
  - Unknown commands and how they were resolved
  - Task execution history with success/failure outcomes

What it enables:
  - "thodi aur" works because it remembers last action
  - Volume defaults to YOUR preferred level, not 50%
  - Unknown commands get handled better because similar past attempts are referenced
  - Corrections are never forgotten
  - Weekly fine-tuning data export

File location: wisdom_memory.db (same directory as wisdom_agent.py)
"""

from __future__ import annotations

import os
import json
import time
import sqlite3
import threading
from datetime import datetime, timedelta
from typing import Optional, Any
from monitoring.logger import get_logger

logger     = get_logger("sentient.memory_db")
_DB_PATH   = os.path.join(os.path.dirname(__file__), "wisdom_memory.db")
_DB_LOCK   = threading.Lock()


# ─────────────────────────────────────────────────────────────────────────────
# Schema
# ─────────────────────────────────────────────────────────────────────────────

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS commands (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL    NOT NULL DEFAULT (unixepoch('now', 'subsec')),
    raw_text        TEXT    NOT NULL,
    interpreted_as  TEXT,               -- what Wisdom understood
    action_taken    TEXT,               -- the agent action or LLM route
    action_params   TEXT,               -- JSON params
    success         INTEGER DEFAULT 1,  -- 1=success 0=fail NULL=unknown
    failure_reason  TEXT,
    user_corrected  INTEGER DEFAULT 0,  -- 1 if user said "not yet"/"wrong" etc
    correction_text TEXT,               -- what user said as correction
    retry_count     INTEGER DEFAULT 0,
    duration_ms     INTEGER,
    session_id      TEXT
);

CREATE TABLE IF NOT EXISTS command_mappings (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    pattern         TEXT    NOT NULL,   -- normalised input pattern
    correct_action  TEXT    NOT NULL,   -- what ACTUALLY works
    params_template TEXT,               -- JSON template for params
    success_count   INTEGER DEFAULT 0,
    fail_count      INTEGER DEFAULT 0,
    last_used       REAL,
    confidence      REAL    DEFAULT 1.0,
    notes           TEXT,
    UNIQUE(pattern)
);

CREATE TABLE IF NOT EXISTS preferences (
    key             TEXT    PRIMARY KEY,
    value           TEXT    NOT NULL,
    updated         REAL    NOT NULL DEFAULT (unixepoch('now', 'subsec')),
    source          TEXT    DEFAULT 'observed'   -- 'observed' | 'explicit'
);

CREATE TABLE IF NOT EXISTS activity_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL    NOT NULL DEFAULT (unixepoch('now', 'subsec')),
    event_type      TEXT    NOT NULL,   -- 'session_start' 'command' 'break' 'app_open' etc
    detail          TEXT,
    duration_sec    REAL,
    metadata        TEXT                -- JSON
);

CREATE TABLE IF NOT EXISTS task_attempts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL    NOT NULL DEFAULT (unixepoch('now', 'subsec')),
    task_desc       TEXT    NOT NULL,
    screenshot_before TEXT,             -- base64 or file path
    screenshot_after  TEXT,
    action_sequence TEXT,               -- JSON list of steps taken
    outcome         TEXT    NOT NULL,   -- 'success' 'fail' 'partial'
    verified        INTEGER DEFAULT 0,  -- 1 if vision-verified
    user_feedback   TEXT,
    correct_coords  TEXT,               -- JSON {x, y} if click was wrong
    notes           TEXT
);

CREATE TABLE IF NOT EXISTS unknown_commands (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL    NOT NULL DEFAULT (unixepoch('now', 'subsec')),
    raw_text        TEXT    NOT NULL,
    attempted_action TEXT,
    outcome         TEXT,               -- 'resolved' 'failed' 'clarified'
    clarification   TEXT,               -- what user said to clarify
    resolution      TEXT                -- final correct interpretation
);

CREATE TABLE IF NOT EXISTS voice_profiles (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT    NOT NULL UNIQUE,
    embedding       TEXT    NOT NULL,   -- JSON float list
    role            TEXT    DEFAULT 'authorized',  -- 'owner' 'family' 'friend' 'blocked'
    enrolled        REAL    NOT NULL DEFAULT (unixepoch('now', 'subsec')),
    last_seen       REAL,
    total_commands  INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS fine_tune_data (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL    NOT NULL DEFAULT (unixepoch('now', 'subsec')),
    prompt          TEXT    NOT NULL,
    completion      TEXT    NOT NULL,
    quality_score   REAL    DEFAULT 1.0,
    exported        INTEGER DEFAULT 0   -- 1 after weekly export
);

-- Indexes for fast lookup
CREATE INDEX IF NOT EXISTS idx_commands_ts       ON commands(ts DESC);
CREATE INDEX IF NOT EXISTS idx_commands_action   ON commands(action_taken);
CREATE INDEX IF NOT EXISTS idx_mapping_pattern   ON command_mappings(pattern);
CREATE INDEX IF NOT EXISTS idx_activity_ts       ON activity_log(ts DESC);
CREATE INDEX IF NOT EXISTS idx_task_outcome      ON task_attempts(outcome);
"""


# ─────────────────────────────────────────────────────────────────────────────
# Connection
# ─────────────────────────────────────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create all tables if they don't exist. Safe to call multiple times."""
    with _DB_LOCK:
        conn = _get_conn()
        try:
            conn.executescript(_SCHEMA)
            conn.commit()
            logger.info(f"Memory DB initialised at {_DB_PATH}")
        finally:
            conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Command logging
# ─────────────────────────────────────────────────────────────────────────────

def log_command(
    raw_text:       str,
    interpreted_as: Optional[str] = None,
    action_taken:   Optional[str] = None,
    action_params:  Optional[dict] = None,
    success:        Optional[bool] = None,
    failure_reason: Optional[str] = None,
    duration_ms:    Optional[int] = None,
    session_id:     Optional[str] = None,
) -> int:
    """
    Log every command Wisdom receives.
    Returns the row ID so it can be updated later with outcome.
    """
    with _DB_LOCK:
        conn = _get_conn()
        try:
            cur = conn.execute(
                """INSERT INTO commands
                   (raw_text, interpreted_as, action_taken, action_params,
                    success, failure_reason, duration_ms, session_id)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (raw_text, interpreted_as, action_taken,
                 json.dumps(action_params) if action_params else None,
                 (1 if success else 0) if success is not None else None,
                 failure_reason, duration_ms, session_id)
            )
            conn.commit()
            return cur.lastrowid
        finally:
            conn.close()


def update_command_outcome(
    row_id:         int,
    success:        bool,
    failure_reason: Optional[str] = None,
    user_corrected: bool = False,
    correction_text: Optional[str] = None,
    retry_count:    int = 0,
) -> None:
    """Update a previously logged command with its final outcome."""
    with _DB_LOCK:
        conn = _get_conn()
        try:
            conn.execute(
                """UPDATE commands SET
                   success=?, failure_reason=?, user_corrected=?,
                   correction_text=?, retry_count=?
                   WHERE id=?""",
                (1 if success else 0, failure_reason,
                 1 if user_corrected else 0, correction_text,
                 retry_count, row_id)
            )
            conn.commit()
        finally:
            conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Command mapping / learning
# ─────────────────────────────────────────────────────────────────────────────

def _normalise(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    import re
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def learn_command_mapping(
    raw_text:       str,
    correct_action: str,
    params_template: Optional[dict] = None,
    success:        bool = True,
    notes:          Optional[str] = None,
) -> None:
    """
    Record that a particular phrasing maps to a correct action.
    Called when:
      - A command succeeds (reinforce)
      - User corrects Wisdom ("no I meant...") — store the correction
      - An unknown command gets resolved
    """
    pattern = _normalise(raw_text)
    with _DB_LOCK:
        conn = _get_conn()
        try:
            conn.execute(
                """INSERT INTO command_mappings
                   (pattern, correct_action, params_template,
                    success_count, fail_count, last_used, notes)
                   VALUES (?,?,?,?,?,?,?)
                   ON CONFLICT(pattern) DO UPDATE SET
                     correct_action  = excluded.correct_action,
                     params_template = COALESCE(excluded.params_template, params_template),
                     success_count   = success_count + excluded.success_count,
                     fail_count      = fail_count    + excluded.fail_count,
                     last_used       = excluded.last_used,
                     confidence      = CAST(success_count+1 AS REAL) /
                                       CAST(success_count+fail_count+1 AS REAL),
                     notes           = COALESCE(excluded.notes, notes)""",
                (pattern, correct_action,
                 json.dumps(params_template) if params_template else None,
                 1 if success else 0,
                 0 if success else 1,
                 time.time(), notes)
            )
            conn.commit()
        finally:
            conn.close()


def lookup_learned_command(raw_text: str) -> Optional[dict]:
    """
    Check if this exact phrasing has been learned before.
    Returns the best mapping or None.
    Also does fuzzy lookup for close matches.
    """
    pattern = _normalise(raw_text)
    with _DB_LOCK:
        conn = _get_conn()
        try:
            # Exact match first
            row = conn.execute(
                """SELECT * FROM command_mappings
                   WHERE pattern=? AND confidence > 0.6
                   ORDER BY success_count DESC LIMIT 1""",
                (pattern,)
            ).fetchone()
            if row:
                return dict(row)

            # Fuzzy: check if any stored pattern is a substring or shares key words
            words = set(pattern.split())
            if len(words) < 2:
                return None

            rows = conn.execute(
                """SELECT *, length(pattern) as plen FROM command_mappings
                   WHERE confidence > 0.6
                   ORDER BY success_count DESC LIMIT 50"""
            ).fetchall()

            best_score = 0.0
            best_row   = None
            for r in rows:
                stored_words = set(r["pattern"].split())
                overlap = len(words & stored_words)
                score   = overlap / max(len(words), len(stored_words))
                if score > best_score and score >= 0.6:
                    best_score = score
                    best_row   = r

            return dict(best_row) if best_row else None
        finally:
            conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Preferences
# ─────────────────────────────────────────────────────────────────────────────

def set_preference(key: str, value: Any, source: str = "observed") -> None:
    """Store a user preference. Value is JSON-serialised."""
    with _DB_LOCK:
        conn = _get_conn()
        try:
            conn.execute(
                """INSERT INTO preferences (key, value, updated, source)
                   VALUES (?,?,?,?)
                   ON CONFLICT(key) DO UPDATE SET
                     value=excluded.value, updated=excluded.updated,
                     source=excluded.source""",
                (key, json.dumps(value), time.time(), source)
            )
            conn.commit()
        finally:
            conn.close()


def get_preference(key: str, default: Any = None) -> Any:
    """Retrieve a preference. Returns default if not set."""
    with _DB_LOCK:
        conn = _get_conn()
        try:
            row = conn.execute(
                "SELECT value FROM preferences WHERE key=?", (key,)
            ).fetchone()
            if row:
                return json.loads(row["value"])
            return default
        finally:
            conn.close()


def observe_volume_change(new_volume: int) -> None:
    """
    Called every time volume is changed.
    After 5+ changes, calculates preferred volume and stores it.
    """
    history = get_preference("volume_history", [])
    history.append(new_volume)
    history = history[-20:]          # keep last 20 changes
    set_preference("volume_history", history)

    if len(history) >= 5:
        avg = int(sum(history) / len(history))
        set_preference("preferred_volume", avg)
        logger.debug(f"Learned preferred volume: {avg}%")


def get_context_block() -> str:
    """
    Build a context string injected into every LLM prompt.
    Tells the model what Wisdom knows about the user.
    """
    prefs = {}
    with _DB_LOCK:
        conn = _get_conn()
        try:
            rows = conn.execute("SELECT key, value FROM preferences").fetchall()
            for r in rows:
                try:
                    prefs[r["key"]] = json.loads(r["value"])
                except Exception:
                    prefs[r["key"]] = r["value"]
        finally:
            conn.close()

    parts = ["[USER CONTEXT — learned from behaviour]"]
    if "preferred_volume" in prefs:
        parts.append(f"• Preferred volume: {prefs['preferred_volume']}%")
    if "preferred_response_style" in prefs:
        parts.append(f"• Response style: {prefs['preferred_response_style']}")
    if "frequent_apps" in prefs:
        parts.append(f"• Frequently used apps: {', '.join(prefs['frequent_apps'][:5])}")
    if "primary_language" in prefs:
        parts.append(f"• Language preference: {prefs['primary_language']}")
    if "work_start_hour" in prefs:
        parts.append(f"• Typical work hours: {prefs['work_start_hour']}:00 – {prefs.get('work_end_hour','?')}:00")

    return "\n".join(parts) if len(parts) > 1 else ""


# ─────────────────────────────────────────────────────────────────────────────
# Task attempt logging
# ─────────────────────────────────────────────────────────────────────────────

def log_task_attempt(
    task_desc:         str,
    action_sequence:   list,
    outcome:           str,              # 'success' | 'fail' | 'partial'
    screenshot_before: Optional[str] = None,
    screenshot_after:  Optional[str] = None,
    verified:          bool = False,
    user_feedback:     Optional[str] = None,
    correct_coords:    Optional[dict] = None,
    notes:             Optional[str] = None,
) -> int:
    with _DB_LOCK:
        conn = _get_conn()
        try:
            cur = conn.execute(
                """INSERT INTO task_attempts
                   (task_desc, screenshot_before, screenshot_after,
                    action_sequence, outcome, verified, user_feedback,
                    correct_coords, notes)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (task_desc, screenshot_before, screenshot_after,
                 json.dumps(action_sequence),
                 outcome, 1 if verified else 0, user_feedback,
                 json.dumps(correct_coords) if correct_coords else None,
                 notes)
            )
            conn.commit()
            return cur.lastrowid
        finally:
            conn.close()


def get_task_history(task_desc_keywords: str, limit: int = 5) -> list[dict]:
    """
    Retrieve past attempts at similar tasks.
    Used by the self-correction engine to learn from previous failures.
    """
    words = task_desc_keywords.lower().split()
    like_clause = " OR ".join(["LOWER(task_desc) LIKE ?" for _ in words])
    params = [f"%{w}%" for w in words] + [limit]
    with _DB_LOCK:
        conn = _get_conn()
        try:
            rows = conn.execute(
                f"""SELECT * FROM task_attempts
                    WHERE {like_clause}
                    ORDER BY ts DESC LIMIT ?""",
                params
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Unknown command handling
# ─────────────────────────────────────────────────────────────────────────────

def log_unknown_command(
    raw_text:        str,
    attempted_action: Optional[str] = None,
    outcome:         str = "failed",
) -> int:
    with _DB_LOCK:
        conn = _get_conn()
        try:
            cur = conn.execute(
                """INSERT INTO unknown_commands
                   (raw_text, attempted_action, outcome)
                   VALUES (?,?,?)""",
                (raw_text, attempted_action, outcome)
            )
            conn.commit()
            return cur.lastrowid
        finally:
            conn.close()


def resolve_unknown_command(
    row_id:       int,
    clarification: str,
    resolution:   str,
) -> None:
    """Mark an unknown command as resolved and learn the mapping."""
    with _DB_LOCK:
        conn = _get_conn()
        try:
            conn.execute(
                """UPDATE unknown_commands SET
                   outcome='resolved', clarification=?, resolution=?
                   WHERE id=?""",
                (clarification, resolution, row_id)
            )
            conn.commit()
        finally:
            conn.close()
    # Learn this for next time
    raw = ""
    with _DB_LOCK:
        conn = _get_conn()
        try:
            row = conn.execute(
                "SELECT raw_text FROM unknown_commands WHERE id=?", (row_id,)
            ).fetchone()
            if row:
                raw = row["raw_text"]
        finally:
            conn.close()
    if raw:
        learn_command_mapping(raw, resolution, notes=f"Resolved from clarification: {clarification}")


# ─────────────────────────────────────────────────────────────────────────────
# Activity logging
# ─────────────────────────────────────────────────────────────────────────────

def log_activity(event_type: str, detail: str = "", duration_sec: float = 0.0,
                 metadata: Optional[dict] = None) -> None:
    with _DB_LOCK:
        conn = _get_conn()
        try:
            conn.execute(
                """INSERT INTO activity_log
                   (event_type, detail, duration_sec, metadata)
                   VALUES (?,?,?,?)""",
                (event_type, detail, duration_sec,
                 json.dumps(metadata) if metadata else None)
            )
            conn.commit()
        finally:
            conn.close()


def get_activity_summary(days: int = 1) -> dict:
    """Summarise recent activity for context injection."""
    since = time.time() - (days * 86400)
    with _DB_LOCK:
        conn = _get_conn()
        try:
            rows = conn.execute(
                """SELECT event_type, COUNT(*) as cnt,
                          SUM(duration_sec) as total_sec
                   FROM activity_log WHERE ts > ?
                   GROUP BY event_type ORDER BY cnt DESC""",
                (since,)
            ).fetchall()
            return {r["event_type"]: {"count": r["cnt"],
                                       "total_min": round((r["total_sec"] or 0)/60, 1)}
                    for r in rows}
        finally:
            conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Fine-tuning data export
# ─────────────────────────────────────────────────────────────────────────────

def add_fine_tune_pair(prompt: str, completion: str, quality: float = 1.0) -> None:
    """Add a prompt/completion pair to the fine-tuning queue."""
    with _DB_LOCK:
        conn = _get_conn()
        try:
            conn.execute(
                """INSERT INTO fine_tune_data (prompt, completion, quality_score)
                   VALUES (?,?,?)""",
                (prompt, completion, quality)
            )
            conn.commit()
        finally:
            conn.close()


def export_fine_tune_data(output_path: str, min_quality: float = 0.8) -> int:
    """
    Export un-exported fine-tuning pairs to a JSONL file.
    Returns number of examples exported.
    Format: {"messages": [{"role":"user","content":"..."}, {"role":"assistant","content":"..."}]}
    """
    with _DB_LOCK:
        conn = _get_conn()
        try:
            rows = conn.execute(
                """SELECT id, prompt, completion FROM fine_tune_data
                   WHERE exported=0 AND quality_score >= ?
                   ORDER BY ts ASC""",
                (min_quality,)
            ).fetchall()

            if not rows:
                return 0

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "a", encoding="utf-8") as f:
                for row in rows:
                    record = {
                        "messages": [
                            {"role": "user",      "content": row["prompt"]},
                            {"role": "assistant", "content": row["completion"]},
                        ]
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

            # Mark as exported
            ids = [r["id"] for r in rows]
            conn.execute(
                f"UPDATE fine_tune_data SET exported=1 WHERE id IN ({','.join('?'*len(ids))})",
                ids
            )
            conn.commit()
            logger.info(f"Exported {len(rows)} fine-tuning pairs to {output_path}")
            return len(rows)
        finally:
            conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Statistics / insights
# ─────────────────────────────────────────────────────────────────────────────

def get_stats() -> dict:
    """Quick stats for debugging / admin panel."""
    with _DB_LOCK:
        conn = _get_conn()
        try:
            total_cmds  = conn.execute("SELECT COUNT(*) FROM commands").fetchone()[0]
            success_pct = conn.execute(
                "SELECT AVG(success)*100 FROM commands WHERE success IS NOT NULL"
            ).fetchone()[0] or 0
            learned     = conn.execute("SELECT COUNT(*) FROM command_mappings").fetchone()[0]
            task_ok     = conn.execute(
                "SELECT COUNT(*) FROM task_attempts WHERE outcome='success'"
            ).fetchone()[0]
            task_fail   = conn.execute(
                "SELECT COUNT(*) FROM task_attempts WHERE outcome='fail'"
            ).fetchone()[0]
            prefs_count = conn.execute("SELECT COUNT(*) FROM preferences").fetchone()[0]
            ft_pending  = conn.execute(
                "SELECT COUNT(*) FROM fine_tune_data WHERE exported=0"
            ).fetchone()[0]

            return {
                "total_commands":       total_cmds,
                "success_rate_pct":     round(success_pct, 1),
                "learned_mappings":     learned,
                "task_successes":       task_ok,
                "task_failures":        task_fail,
                "preferences_stored":   prefs_count,
                "fine_tune_pending":    ft_pending,
            }
        finally:
            conn.close()


# Initialise on import
init_db()
