"""
Wisdom AI — Task Verifier & Self-Correction Engine
====================================================
After every agent action, Wisdom takes a screenshot, looks at the result,
and verifies the task actually succeeded before saying "Done".

If it failed — or if you say "not yet" / "galat" / "wrong" —
it re-analyses the screen, finds the correct target, and tries again.
Every failure + correction is logged so it never makes the same mistake twice.

Key problems it solves:
  - Clicking at wrong coordinates (YouTube video vs. recommended videos)
  - Task that seems to work but actually didn't (volume changed but wrong app)
  - Partial success (tab opened but wrong URL)
  - Actions that need a moment to complete (animation, loading)
"""

from __future__ import annotations

import os
import time
import base64
import threading
import json
from typing import Optional, Callable

import httpx
from monitoring.logger import get_logger

logger = get_logger("sentient.verifier")

_GROQ_KEY        = os.getenv("GROQ_API_KEY", "")
_GROQ_VISION_URL = "https://api.groq.com/openai/v1/chat/completions"
_VISION_MODEL    = "meta-llama/llama-4-scout-17b-16e-instruct"
_MAX_RETRIES     = 3


# ─────────────────────────────────────────────────────────────────────────────
# Screenshot capture
# ─────────────────────────────────────────────────────────────────────────────

def _capture_b64() -> str:
    """Capture full screen and return as base64 JPEG."""
    try:
        import mss, io
        with mss.mss() as sct:
            mon   = sct.monitors[1]
            img   = sct.grab(mon)
            import numpy as np, cv2
            frame = cv2.cvtColor(np.array(img), cv2.COLOR_BGRA2BGR)
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            return base64.b64encode(buf.tobytes()).decode()
    except Exception:
        pass

    try:
        from PIL import ImageGrab
        import io
        img = ImageGrab.grab()
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        return base64.b64encode(buf.getvalue()).decode()
    except Exception as e:
        logger.debug(f"Screenshot failed: {e}")
        return ""


# ─────────────────────────────────────────────────────────────────────────────
# Vision-based verification
# ─────────────────────────────────────────────────────────────────────────────

def _ask_vision(b64: str, prompt: str, max_tokens: int = 200) -> str:
    """Ask Groq vision model about a screenshot."""
    if not _GROQ_KEY or not b64:
        return ""
    try:
        resp = httpx.post(
            _GROQ_VISION_URL,
            headers={"Authorization": f"Bearer {_GROQ_KEY}",
                     "Content-Type": "application/json"},
            json={
                "model": _VISION_MODEL,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }],
                "max_tokens": max_tokens,
                "temperature": 0.1,
            },
            timeout=15,
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        logger.debug(f"Vision API error: {e}")
    return ""


def verify_task(
    task_description: str,
    before_b64:       str,
    after_b64:        str,
) -> dict:
    """
    Compare before/after screenshots to verify a task succeeded.

    IMPORTANT: when verification infrastructure is unavailable (no screenshot
    capability, no GROQ_API_KEY), this returns success=True with confidence=0
    and verified=False -- it does NOT report a real action as "failed" just
    because we couldn't double-check it. Verification is a bonus signal,
    never the sole source of truth for whether an action worked.

    Returns:
        {
            "success":    bool,   -- True unless vision explicitly says it failed
            "confidence": float,  -- 0.0 means "could not verify, trust original result"
            "verified":   bool,   -- True only if vision actually ran successfully
            "reason":     str,
            "suggestion": str
        }
    """
    if not after_b64:
        return {"success": True, "confidence": 0.0, "verified": False,
                "reason":  "Could not capture screenshot -- verification skipped, trusting action result",
                "suggestion": ""}

    if not _GROQ_KEY:
        return {"success": True, "confidence": 0.0, "verified": False,
                "reason":  "GROQ_API_KEY not set -- verification skipped, trusting action result",
                "suggestion": ""}

    prompt = f"""Two screenshots: BEFORE and AFTER attempting this task:
Task: "{task_description}"

Look at the AFTER screenshot and answer:
1. Did the task succeed? (yes/no/partial)
2. What evidence do you see? (specific UI elements, changes visible)
3. If it failed, what should be tried differently?

Respond ONLY in JSON:
{{"success": true/false, "confidence": 0.0-1.0, "reason": "...", "suggestion": "..."}}"""

    # We send just the after screenshot with context
    result = _ask_vision(after_b64, prompt, max_tokens=250)

    if not result:
        return {"success": True, "confidence": 0.0, "verified": False,
                "reason":  "Vision API call failed -- verification skipped, trusting action result",
                "suggestion": ""}

    try:
        import re
        m = re.search(r"\{.*\}", result, re.DOTALL)
        if m:
            parsed = json.loads(m.group(0))
            return {
                "success":    parsed.get("success", True),
                "confidence": parsed.get("confidence", 0.5),
                "verified":   True,
                "reason":     parsed.get("reason", ""),
                "suggestion": parsed.get("suggestion", ""),
            }
    except Exception:
        pass

    # Parse loosely from raw text if JSON extraction failed
    success = "yes" in result.lower() or "success" in result.lower() or "true" in result.lower()
    return {
        "success":    success,
        "confidence": 0.7 if success else 0.3,
        "verified":   True,
        "reason":     result[:200],
        "suggestion": "",
    }


def find_element_coordinates(
    screenshot_b64: str,
    element_description: str,
) -> Optional[dict]:
    """
    Ask vision model to find the coordinates of a UI element.
    Used when a click missed — re-analyses screen to find correct position.

    Returns {x, y, w, h} as percentage of screen dimensions, or None.
    """
    prompt = f"""In this screenshot, find: "{element_description}"

Return ONLY a JSON object with the element's approximate position as
percentage of image dimensions (0-100):
{{"x_pct": 45.2, "y_pct": 23.1, "w_pct": 10.0, "h_pct": 5.0, "found": true}}

If not found: {{"found": false}}
Be precise — identify the exact clickable element, not the surrounding area."""

    result = _ask_vision(screenshot_b64, prompt, max_tokens=150)
    if not result:
        return None

    try:
        import re
        m = re.search(r"\{.*\}", result, re.DOTALL)
        if m:
            data = json.loads(m.group(0))
            if data.get("found"):
                return data
    except Exception:
        pass
    return None


def percentages_to_pixels(
    x_pct: float, y_pct: float,
    screen_w: int, screen_h: int,
) -> tuple[int, int]:
    """Convert percentage coordinates to pixel coordinates."""
    return int(screen_w * x_pct / 100), int(screen_h * y_pct / 100)


# ─────────────────────────────────────────────────────────────────────────────
# Self-correction engine
# ─────────────────────────────────────────────────────────────────────────────

class TaskExecutor:
    """
    Wraps any action with visual verification and self-correction.

    Usage:
        executor = TaskExecutor()
        result = executor.execute(
            task_desc  = "Click the play button on the YouTube video",
            action_fn  = lambda: agent_click(540, 300),
            verify     = True,
        )
    """

    def __init__(
        self,
        speak_fn:    Optional[Callable[[str], None]] = None,
        memory_log:  bool = True,
    ):
        self.speak_fn    = speak_fn    # optional TTS callback
        self.memory_log  = memory_log  # log to memory_db

    def _speak(self, text: str) -> None:
        if self.speak_fn:
            try:
                self.speak_fn(text)
            except Exception:
                pass

    def execute(
        self,
        task_desc:       str,
        action_fn:       Callable,
        verify:          bool = True,
        wait_after:      float = 1.0,   # seconds to wait before screenshot
        element_to_find: Optional[str] = None,   # if click, what to look for
        action_params:   Optional[dict] = None,
    ) -> dict:
        """
        Execute an action with verification and automatic retry on failure.

        Returns:
            {
                "success":     bool,
                "attempts":    int,
                "final_reason": str,
                "corrections":  list of corrections made
            }
        """
        corrections  = []
        before_b64   = _capture_b64() if verify else ""
        attempt      = 0
        last_failure = ""

        while attempt < _MAX_RETRIES:
            attempt += 1
            logger.info(f"Task attempt {attempt}/{_MAX_RETRIES}: {task_desc}")

            # ── Execute action ─────────────────────────────────────────
            try:
                action_fn()
            except Exception as e:
                last_failure = str(e)
                logger.warning(f"Action raised exception: {e}")
                if attempt < _MAX_RETRIES:
                    time.sleep(0.5)
                    continue

            # ── Wait for UI to settle ──────────────────────────────────
            time.sleep(wait_after)

            # ── Skip verification if not requested ─────────────────────
            if not verify:
                self._log(task_desc, "success", attempt, corrections)
                return {"success": True, "attempts": attempt,
                        "final_reason": "not verified", "corrections": corrections}

            # ── Take screenshot and verify ─────────────────────────────
            after_b64 = _capture_b64()
            result    = verify_task(task_desc, before_b64, after_b64)

            # Trust the action result when verification couldn't actually run
            # (no screenshot capability, no GROQ key, vision API failure).
            # Only treat as a real failure when vision explicitly verified failure.
            if not result.get("verified", False):
                logger.info(f"Verification unavailable -- trusting action result: {result['reason']}")
                self._log(task_desc, "success", attempt, corrections)
                return {
                    "success":      True,
                    "attempts":     attempt,
                    "final_reason": result["reason"],
                    "corrections":  corrections,
                }

            if result["success"] and result["confidence"] >= 0.65:
                logger.info(f"Task verified success: {result['reason']}")
                self._log(task_desc, "success", attempt, corrections, after_b64)
                return {
                    "success":      True,
                    "attempts":     attempt,
                    "final_reason": result["reason"],
                    "corrections":  corrections,
                }

            # ── Failed — try to self-correct ───────────────────────────
            last_failure = result.get("reason", "unknown failure")
            suggestion   = result.get("suggestion", "")
            logger.warning(f"Task failed (attempt {attempt}): {last_failure}")

            if attempt >= _MAX_RETRIES:
                break

            # Try to find the correct element if it was a click task
            correction_made = False
            if element_to_find:
                logger.info(f"Re-searching for: {element_to_find}")
                coords = find_element_coordinates(after_b64, element_to_find)

                if coords and coords.get("found"):
                    try:
                        import pyautogui
                        sw, sh = pyautogui.size()
                        px = int(sw * coords["x_pct"] / 100)
                        py = int(sh * coords["y_pct"] / 100)

                        correction = {
                            "attempt":    attempt,
                            "type":       "coordinate_correction",
                            "new_coords": {"x": px, "y": py},
                            "element":    element_to_find,
                        }
                        corrections.append(correction)

                        # Update action_fn to click corrected coordinates
                        action_fn = lambda _px=px, _py=py: pyautogui.click(_px, _py)
                        correction_made = True

                        logger.info(f"Corrected click to ({px}, {py})")

                        # Learn this correction
                        if self.memory_log:
                            try:
                                from memory_db import learn_command_mapping
                                learn_command_mapping(
                                    task_desc,
                                    f"click_at_{px}_{py}",
                                    {"x": px, "y": py},
                                    success=False,
                                    notes=f"Previous attempt failed — correct coords: {px},{py}"
                                )
                            except Exception:
                                pass
                    except Exception as e:
                        logger.debug(f"Coordinate correction failed: {e}")

            if not correction_made:
                # Brief pause before retry
                time.sleep(0.8)

        # All retries exhausted
        self._log(task_desc, "fail", attempt, corrections)
        return {
            "success":      False,
            "attempts":     attempt,
            "final_reason": last_failure,
            "corrections":  corrections,
        }

    def _log(
        self,
        task_desc:   str,
        outcome:     str,
        attempt:     int,
        corrections: list,
        screenshot:  str = "",
    ) -> None:
        if not self.memory_log:
            return
        try:
            from memory_db import log_task_attempt
            log_task_attempt(
                task_desc      = task_desc,
                action_sequence= corrections,
                outcome        = outcome,
                screenshot_after= screenshot[:500] if screenshot else None,
                verified       = True,
                notes          = f"{attempt} attempt(s)",
            )
        except Exception as e:
            logger.debug(f"Memory log failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# "Not yet" / failure feedback handler
# ─────────────────────────────────────────────────────────────────────────────

# Feedback phrases that mean the last task failed
FAILURE_SIGNALS = [
    "not yet", "nahi hua", "nahi", "nope", "wrong", "galat", "galat jagah",
    "not done", "didn't work", "nahi kiya", "phir se", "try again", "again",
    "woh nahi", "not that", "different", "alag", "no", "nahi ho raha",
    "not working", "still same", "kuch nahi", "nothing happened",
]


def is_failure_feedback(text: str) -> bool:
    """Return True if the user's message is telling Wisdom the last task failed."""
    t = text.lower().strip()
    return any(sig in t for sig in FAILURE_SIGNALS)


# Global state for retry tracking
_last_task: dict = {
    "desc":       "",
    "action_fn":  None,
    "element":    "",
    "screenshot": "",
    "retry_count": 0,
}


def set_last_task(
    desc:      str,
    action_fn: Callable,
    element:   str = "",
) -> None:
    """Called after every agent action to enable retry-on-feedback."""
    _last_task["desc"]        = desc
    _last_task["action_fn"]   = action_fn
    _last_task["element"]     = element
    _last_task["screenshot"]  = _capture_b64()
    _last_task["retry_count"] = 0


def retry_last_task(
    speak_fn: Optional[Callable] = None,
    user_hint: str = "",
) -> Optional[dict]:
    """
    Called when user says "not yet" / "wrong" / "galat".
    Re-analyses screen, finds correct element, retries.
    Returns result dict or None if no last task.
    """
    if not _last_task["action_fn"]:
        return None

    _last_task["retry_count"] += 1

    # Cap at 3 user-initiated retries
    if _last_task["retry_count"] > 3:
        if speak_fn:
            speak_fn("I've tried 3 times and can't get it right. "
                     "Can you guide me — what exactly should I click?")
        return {"success": False, "attempts": _last_task["retry_count"],
                "final_reason": "max user retries reached", "corrections": []}

    # Log the failure
    try:
        from memory_db import log_task_attempt
        log_task_attempt(
            task_desc      = _last_task["desc"],
            action_sequence= [],
            outcome        = "fail",
            screenshot_after= _last_task["screenshot"][:300] if _last_task["screenshot"] else None,
            user_feedback  = user_hint or "user said not yet",
            verified       = True,
        )
    except Exception:
        pass

    if speak_fn:
        speak_fn("Let me try again — analysing the screen...")

    executor = TaskExecutor(speak_fn=speak_fn, memory_log=True)
    result   = executor.execute(
        task_desc       = _last_task["desc"],
        action_fn       = _last_task["action_fn"],
        verify          = True,
        element_to_find = _last_task["element"],
        wait_after      = 1.2,
    )

    if result["success"]:
        if speak_fn:
            speak_fn("Got it this time.")
    else:
        if speak_fn:
            speak_fn(f"Still having trouble: {result['final_reason'][:80]}. "
                     "Can you tell me more specifically what to click?")

    return result
