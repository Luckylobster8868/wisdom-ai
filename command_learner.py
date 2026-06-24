"""
Wisdom AI — Command Learner
============================
Learns from every command given and gets better over time.

What it does:
  - Checks learned mappings BEFORE sending to LLM (fast, free)
  - When LLM executes an unknown command successfully → learns it for next time
  - When user corrects Wisdom → learns the correction, never repeats mistake
  - Unknown commands: reasons about what user probably means, attempts best action
  - Exports weekly fine-tuning data so the base model also improves

Adaptive execution:
  - Tracks which approach worked for each task type on this specific machine
  - Builds a "what works here" profile (your apps, your screen resolution, your shortcuts)
  - Detects patterns: "Mukesh always does X after Y → anticipate and suggest"
"""

from __future__ import annotations

import os
import re
import time
import json
import threading
from typing import Optional, Callable
from monitoring.logger import get_logger

logger = get_logger("sentient.command_learner")

_GROQ_KEY  = os.getenv("GROQ_API_KEY", "")
_GROQ_URL  = "https://api.groq.com/openai/v1/chat/completions"
_MODEL     = "llama-3.3-70b-versatile"


# ─────────────────────────────────────────────────────────────────────────────
# Core: intercept → lookup → learn
# ─────────────────────────────────────────────────────────────────────────────

def process_command(
    raw_text:     str,
    execute_fn:   Callable[[str, dict], dict],   # (action, params) → {success, output}
    speak_fn:     Optional[Callable[[str], None]] = None,
    session_id:   str = "default",
) -> dict:
    """
    Main entry point. Given a raw voice/text command:

    1. Check learned mappings first (instant, free)
    2. If found and high confidence → execute directly
    3. If not found → classify with LLM → execute
    4. On success → reinforce / learn the mapping
    5. On failure → try alternative, log, ask for clarification if needed
    6. Unknown commands → reason about intent → attempt → learn from result

    Returns: {"success": bool, "output": str, "learned": bool, "source": str}
    """
    from memory_db import (
        log_command, update_command_outcome, lookup_learned_command,
        learn_command_mapping, log_unknown_command, add_fine_tune_pair,
        get_context_block,
    )

    t_start = time.time()

    # ── 1. Check learned mappings ──────────────────────────────────────────
    learned = lookup_learned_command(raw_text)
    if learned and learned.get("confidence", 0) >= 0.75:
        action      = learned["correct_action"]
        params_raw  = learned.get("params_template")
        params      = json.loads(params_raw) if params_raw else {}

        logger.info(f"Learned mapping found: '{raw_text}' → {action} (conf {learned['confidence']:.2f})")

        cmd_id = log_command(
            raw_text       = raw_text,
            interpreted_as = f"learned:{action}",
            action_taken   = action,
            action_params  = params,
            session_id     = session_id,
        )

        result = execute_fn(action, params)
        ms     = int((time.time() - t_start) * 1000)

        update_command_outcome(
            cmd_id,
            success        = result.get("success", False),
            failure_reason = result.get("error"),
        )

        if result.get("success"):
            # Reinforce this mapping
            learn_command_mapping(raw_text, action, params, success=True)
            return {
                "success": True,
                "output":  result.get("output", "Done."),
                "learned": True,
                "source":  "learned_mapping",
                "ms":      ms,
            }
        else:
            # Learned mapping failed — mark and fall through to LLM
            learn_command_mapping(raw_text, action, params, success=False,
                                  notes="learned mapping failed — retrying with LLM")
            logger.warning(f"Learned mapping failed for '{raw_text}' — escalating to LLM")

    # ── 2. LLM classification ──────────────────────────────────────────────
    context = get_context_block()
    classification = _classify_command(raw_text, context)

    if not classification:
        # Classification failed — treat as unknown
        return _handle_unknown(raw_text, execute_fn, speak_fn, session_id, t_start)

    action = classification.get("action", "")
    params = classification.get("params", {})
    reasoning = classification.get("reasoning", "")
    is_unknown = classification.get("is_unknown", False)

    if is_unknown:
        return _handle_unknown(raw_text, execute_fn, speak_fn, session_id, t_start,
                               attempted_action=action, params=params)

    # ── 3. Execute LLM-classified command ─────────────────────────────────
    cmd_id = log_command(
        raw_text       = raw_text,
        interpreted_as = reasoning,
        action_taken   = action,
        action_params  = params,
        session_id     = session_id,
    )

    result = execute_fn(action, params)
    ms     = int((time.time() - t_start) * 1000)

    update_command_outcome(
        cmd_id,
        success        = result.get("success", False),
        failure_reason = result.get("error"),
    )

    if result.get("success"):
        # ── 4. Learn successful mapping ────────────────────────────────
        learn_command_mapping(raw_text, action, params, success=True,
                              notes=f"LLM classified: {reasoning}")

        # Add to fine-tuning data
        add_fine_tune_pair(
            prompt     = f"User command: {raw_text}\nContext: {context}",
            completion = f"Action: {action}\nParams: {json.dumps(params)}\nResult: success",
            quality    = 1.0,
        )

        return {
            "success": True,
            "output":  result.get("output", "Done."),
            "learned": True,
            "source":  "llm_classified",
            "ms":      ms,
        }
    else:
        # ── 5. LLM classification also failed — try alternative ────────
        alt = _get_alternative_approach(raw_text, action, result.get("error", ""))
        if alt:
            alt_result = execute_fn(alt["action"], alt.get("params", {}))
            if alt_result.get("success"):
                learn_command_mapping(raw_text, alt["action"], alt.get("params", {}),
                                      success=True, notes="alternative approach succeeded")
                update_command_outcome(cmd_id, success=True)
                return {
                    "success": True,
                    "output":  alt_result.get("output", "Done via alternative."),
                    "learned": True,
                    "source":  "alternative_approach",
                    "ms":      int((time.time() - t_start) * 1000),
                }

        learn_command_mapping(raw_text, action, params, success=False)
        return {
            "success": False,
            "output":  result.get("error", "Could not complete the task."),
            "learned": False,
            "source":  "llm_classified_failed",
            "ms":      ms,
        }


# ─────────────────────────────────────────────────────────────────────────────
# LLM command classification
# ─────────────────────────────────────────────────────────────────────────────

def _classify_command(raw_text: str, context: str = "") -> Optional[dict]:
    """
    Ask the LLM to classify a command into a structured action.
    Returns {action, params, reasoning, is_unknown} or None.
    """
    if not _GROQ_KEY:
        return None

    system = """You are a command classifier for a Windows AI assistant.
Convert natural language commands (English, Hindi, Hinglish) into structured actions.

Available actions:
  set_volume         {delta: int (relative), value: int (absolute)}
  set_brightness     {delta: int (relative), value: int (absolute)}
  open_app           {app_name: str}
  close_app          {app_name: str}
  open_url           {url: str}
  media_play/pause/next/prev/stop  {}
  keyboard_shortcut  {keys: str}  e.g. "ctrl+c", "alt+f4", "win+d"
  click              {double: bool}
  right_click        {}
  scroll_page        {direction: "up"/"down", amount: int}
  type_text          {text: str}
  screenshot         {}
  move_mouse         {x: int, y: int}
  minimize_window    {}
  maximize_window    {}
  lock_screen        {}
  shutdown           {}
  restart            {}
  sleep              {}
  chat               {message: str}   -- for questions/conversation, not device control

Respond ONLY in JSON:
{
  "action": "action_name",
  "params": {},
  "reasoning": "brief explanation",
  "is_unknown": false
}

If the command is completely unrecognisable, set is_unknown=true and action="chat"."""

    user_msg = f"Command: {raw_text}"
    if context:
        user_msg += f"\n\n{context}"

    try:
        import httpx as _hx
        resp = _hx.post(
            _GROQ_URL,
            headers={"Authorization": f"Bearer {_GROQ_KEY}",
                     "Content-Type": "application/json"},
            json={
                "model": _MODEL,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user_msg},
                ],
                "max_tokens":  200,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
            },
            timeout=10,
        )
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            data    = json.loads(content)
            return data
    except Exception as e:
        logger.debug(f"Classification API error: {e}")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Unknown command handling
# ─────────────────────────────────────────────────────────────────────────────

def _handle_unknown(
    raw_text:         str,
    execute_fn:       Callable,
    speak_fn:         Optional[Callable],
    session_id:       str,
    t_start:          float,
    attempted_action: str = "",
    params:           dict = None,
) -> dict:
    """
    Handle a command Wisdom doesn't recognise.
    Reasons about intent, attempts best-guess action, learns from result.
    """
    from memory_db import log_unknown_command, learn_command_mapping, add_fine_tune_pair

    unk_id = log_unknown_command(raw_text, attempted_action, outcome="attempted")

    logger.info(f"Unknown command: '{raw_text}' — reasoning about intent")

    # Ask LLM to reason about what the user PROBABLY means
    intent = _reason_about_unknown(raw_text)

    if not intent:
        if speak_fn:
            speak_fn("I'm not sure what you mean. Can you rephrase that?")
        return {"success": False, "output": "Unknown command — could not determine intent",
                "learned": False, "source": "unknown", "ms": 0}

    action_to_try = intent.get("best_action", "chat")
    try_params    = intent.get("params", {})
    explanation   = intent.get("explanation", "")
    confidence    = intent.get("confidence", 0.5)

    logger.info(f"Best guess: {action_to_try} (confidence {confidence:.2f}) — {explanation}")

    if speak_fn and confidence < 0.6:
        speak_fn(f"I think you want me to {explanation}. Let me try.")

    result = execute_fn(action_to_try, try_params)
    ms     = int((time.time() - t_start) * 1000)

    if result.get("success"):
        # Learned — add to mappings
        learn_command_mapping(
            raw_text, action_to_try, try_params, success=True,
            notes=f"Unknown command resolved. Confidence was {confidence:.2f}. {explanation}"
        )
        add_fine_tune_pair(
            prompt     = f"Unknown command: {raw_text}",
            completion = f"Resolved as: {action_to_try} {json.dumps(try_params)}. Succeeded.",
            quality    = confidence,
        )
        from memory_db import resolve_unknown_command
        resolve_unknown_command(unk_id, clarification=explanation, resolution=action_to_try)

        return {
            "success": True,
            "output":  result.get("output", "Done."),
            "learned": True,
            "source":  "unknown_resolved",
            "ms":      ms,
        }

    # Failed — ask for clarification
    if speak_fn:
        speak_fn("I couldn't figure that out. What exactly would you like me to do?")

    return {
        "success": False,
        "output":  "Unknown command — could not resolve.",
        "learned": False,
        "source":  "unknown_failed",
        "ms":      ms,
    }


def _reason_about_unknown(raw_text: str) -> Optional[dict]:
    """
    Ask LLM to reason about what an unknown command probably means.
    Returns {best_action, params, explanation, confidence}.
    """
    if not _GROQ_KEY:
        return None

    system = """You are helping an AI assistant understand an unusual command.
The user said something that wasn't recognised. Reason about what they probably want.

Think about: Hindi/Hinglish phrasing, abbreviations, context, common tasks.
Pick the most likely action from: set_volume, set_brightness, open_app, open_url,
media_play, media_pause, media_next, keyboard_shortcut, type_text, screenshot,
click, scroll_page, minimize_window, maximize_window, chat.

Respond ONLY in JSON:
{
  "best_action": "action_name",
  "params": {},
  "explanation": "what the user probably wants in simple English",
  "confidence": 0.0-1.0
}"""

    try:
        import httpx as _hx
        resp = _hx.post(
            _GROQ_URL,
            headers={"Authorization": f"Bearer {_GROQ_KEY}",
                     "Content-Type": "application/json"},
            json={
                "model": _MODEL,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": f"Unknown command: {raw_text}"},
                ],
                "max_tokens":  150,
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
            },
            timeout=10,
        )
        if resp.status_code == 200:
            return json.loads(resp.json()["choices"][0]["message"]["content"])
    except Exception as e:
        logger.debug(f"Unknown reasoning error: {e}")
    return None


def _get_alternative_approach(
    raw_text: str,
    failed_action: str,
    error_msg: str,
) -> Optional[dict]:
    """
    When the first attempt fails, ask LLM for a different approach.
    """
    if not _GROQ_KEY:
        return None
    try:
        import httpx as _hx
        resp = _hx.post(
            _GROQ_URL,
            headers={"Authorization": f"Bearer {_GROQ_KEY}",
                     "Content-Type": "application/json"},
            json={
                "model": _MODEL,
                "messages": [{
                    "role": "user",
                    "content": (
                        f"Command: '{raw_text}'\n"
                        f"Tried: {failed_action} → Error: {error_msg}\n"
                        "Suggest a different action to achieve the same goal.\n"
                        "Respond ONLY in JSON: "
                        '{"action": "...", "params": {}, "reasoning": "..."}'
                    ),
                }],
                "max_tokens":  120,
                "temperature": 0.3,
                "response_format": {"type": "json_object"},
            },
            timeout=8,
        )
        if resp.status_code == 200:
            data = json.loads(resp.json()["choices"][0]["message"]["content"])
            if data.get("action") and data["action"] != failed_action:
                return data
    except Exception:
        pass
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Pattern detection (anticipation)
# ─────────────────────────────────────────────────────────────────────────────

def detect_sequence_pattern(session_id: str, limit: int = 10) -> Optional[str]:
    """
    Look at the last N commands in this session.
    If a known pattern is detected, suggest the next likely command.

    Example: user always opens Chrome then VS Code → after Chrome opens, suggest VS Code.
    """
    try:
        from memory_db import _get_conn, _DB_LOCK
        with _DB_LOCK:
            conn = _get_conn()
            try:
                rows = conn.execute(
                    """SELECT action_taken FROM commands
                       WHERE session_id=? AND success=1
                       ORDER BY ts DESC LIMIT ?""",
                    (session_id, limit)
                ).fetchall()
            finally:
                conn.close()

        if len(rows) < 3:
            return None

        recent = [r["action_taken"] for r in rows if r["action_taken"]]
        recent.reverse()   # chronological

        # Check for known sequences
        known_sequences = {
            ("open_app:Google Chrome", "open_app:Code"): "Would you like me to open VS Code?",
            ("open_app:Spotify", "set_volume"): "Playing music — want me to set your preferred volume?",
            ("screenshot", "type_text"): "Screenshot taken — should I paste it somewhere?",
        }

        for sequence, suggestion in known_sequences.items():
            seq_actions = list(sequence)
            if len(recent) >= len(seq_actions):
                if recent[-len(seq_actions):] == seq_actions:
                    return suggestion

        return None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Weekly fine-tuning export
# ─────────────────────────────────────────────────────────────────────────────

def run_weekly_export(output_dir: str = "./fine_tune_exports") -> int:
    """
    Export all un-exported fine-tuning pairs to a JSONL file.
    Run this weekly via a scheduled task or manually.
    Returns number of examples exported.
    """
    try:
        from memory_db import export_fine_tune_data, get_stats
        import datetime

        stats = get_stats()
        pending = stats.get("fine_tune_pending", 0)
        if pending == 0:
            logger.info("No new fine-tuning data to export")
            return 0

        ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        path = os.path.join(output_dir, f"wisdom_finetune_{ts}.jsonl")
        n    = export_fine_tune_data(path, min_quality=0.75)
        logger.info(f"Weekly export: {n} examples → {path}")
        return n
    except Exception as e:
        logger.error(f"Weekly export failed: {e}")
        return 0
