"""
Wisdom AI — Vision Module
==========================
Dual-awareness system: camera + screen, running together.

Camera pipeline:
  OpenCV captures webcam frames continuously.
  YOLOv8 runs object detection locally (no API, ~15fps).
  Every 5 seconds: sends a frame to Groq vision for activity/scene description.
  Face detection runs in parallel to check who is present.

Screen pipeline:
  Every 10 seconds: screenshot → Groq vision → what app, what content, what you're doing.
  On-demand: "Hey Wisdom, what am I doing?" → full combined analysis.

Activity logger:
  Writes timestamped observations to memory_db.py.
  After a week: knows your patterns, your typical setup, what normal looks like.
  Anomalies (unknown face, phone moved, left desk) can trigger alerts.

Object watch:
  "Hey Wisdom, watch for my phone" → alerts if phone disappears from frame.
  "Tell me if someone enters the room" → face detection alert.

All heavy processing runs in background threads.
Results are accessed via get_current_context() for injection into prompts.
"""

from __future__ import annotations

import os
import io
import time
import base64
import threading
import queue
import json
from datetime import datetime
from typing import Optional

from monitoring.logger import get_logger

logger = get_logger("sentient.vision")

# ── Optional imports (graceful fallback if not installed) ─────────────────────
try:
    import cv2
    CV2_OK = True
except ImportError:
    CV2_OK = False
    logger.warning("opencv-python not installed — camera disabled. pip install opencv-python")

try:
    from ultralytics import YOLO as _YOLO
    YOLO_OK = True
except ImportError:
    YOLO_OK = False
    logger.warning("ultralytics not installed — object detection disabled. pip install ultralytics")

try:
    import numpy as np
    NP_OK = True
except ImportError:
    NP_OK = False

try:
    import httpx
    HTTPX_OK = True
except ImportError:
    HTTPX_OK = False

try:
    import mss
    MSS_OK = True
except ImportError:
    MSS_OK = False
    logger.warning("mss not installed — screen capture disabled. pip install mss")


# ─────────────────────────────────────────────────────────────────────────────
# State shared across threads
# ─────────────────────────────────────────────────────────────────────────────

_state = {
    # Current observations (updated by background threads)
    "camera_active":    False,
    "screen_active":    False,
    "last_objects":     [],        # list of {label, confidence, bbox}
    "last_activity":    "",        # Groq vision description of camera scene
    "last_screen":      "",        # Groq vision description of screen
    "faces_present":    [],        # list of names (or "unknown")
    "user_at_desk":     None,      # True/False/None
    "last_cam_frame":   None,      # latest raw frame (numpy array)
    "last_cam_time":    0.0,
    "last_screen_time": 0.0,
    "last_activity_time": 0.0,
    "watch_objects":    set(),     # objects user wants to be alerted about
    "watch_faces":      False,     # alert on unknown face
    "alert_queue":      queue.Queue(),
    "running":          False,
}

_yolo_model      = None    # loaded lazily
_groq_key        = os.getenv("GROQ_API_KEY", "")
_GROQ_VISION_URL = "https://api.groq.com/openai/v1/chat/completions"
_VISION_MODEL    = "meta-llama/llama-4-scout-17b-16e-instruct"


# ─────────────────────────────────────────────────────────────────────────────
# YOLOv8 object detection
# ─────────────────────────────────────────────────────────────────────────────

def _load_yolo():
    global _yolo_model
    if _yolo_model is not None:
        return _yolo_model
    if not YOLO_OK:
        return None
    try:
        # Downloads yolov8n.pt (~6MB) on first run, caches locally
        _yolo_model = _YOLO("yolov8n.pt")
        logger.info("YOLOv8n model loaded")
        return _yolo_model
    except Exception as e:
        logger.warning(f"YOLOv8 load failed: {e}")
        return None


def detect_objects(frame) -> list[dict]:
    """
    Run YOLOv8 on a single frame.
    Returns list of {label, confidence, x, y, w, h}.
    """
    model = _load_yolo()
    if model is None or not NP_OK:
        return []
    try:
        results = model(frame, verbose=False)[0]
        detections = []
        for box in results.boxes:
            label = results.names[int(box.cls)]
            conf  = float(box.conf)
            if conf < 0.40:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
            detections.append({
                "label":      label,
                "confidence": round(conf, 2),
                "x": x1, "y": y1,
                "w": x2 - x1, "h": y2 - y1,
            })
        return detections
    except Exception as e:
        logger.debug(f"YOLO detection error: {e}")
        return []


def objects_summary(detections: list[dict]) -> str:
    """Turn detection list into a readable string."""
    if not detections:
        return "nothing detected"
    counts: dict[str, int] = {}
    for d in detections:
        counts[d["label"]] = counts.get(d["label"], 0) + 1
    parts = []
    for label, count in sorted(counts.items(), key=lambda x: -x[1]):
        parts.append(f"{count}× {label}" if count > 1 else label)
    return ", ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# Groq vision API (scene understanding, activity recognition)
# ─────────────────────────────────────────────────────────────────────────────

def _frame_to_b64(frame) -> str:
    """Encode a numpy frame to base64 JPEG."""
    if not CV2_OK or not NP_OK:
        return ""
    try:
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return base64.b64encode(buf.tobytes()).decode()
    except Exception:
        return ""


def _ask_vision(b64_image: str, prompt: str, max_tokens: int = 256) -> str:
    """Send a base64 image + prompt to Groq vision model."""
    if not _groq_key or not HTTPX_OK or not b64_image:
        return ""
    try:
        resp = httpx.post(
            _GROQ_VISION_URL,
            headers={
                "Authorization": f"Bearer {_groq_key}",
                "Content-Type":  "application/json",
            },
            json={
                "model": _VISION_MODEL,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}},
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
        logger.warning(f"Groq vision {resp.status_code}: {resp.text[:100]}")
        return ""
    except Exception as e:
        logger.debug(f"Vision API error: {e}")
        return ""


def describe_camera_scene(frame) -> str:
    """
    Full activity/scene description from camera frame.
    Example: "Person typing on laptop, coffee cup on desk, phone face-down beside keyboard."
    """
    b64 = _frame_to_b64(frame)
    return _ask_vision(
        b64,
        "Describe what you see in 1-2 sentences. Focus on: "
        "what the person is doing, objects visible, their posture/state. "
        "Be specific and factual. No greetings or preamble.",
        max_tokens=150,
    )


def describe_screen(screenshot_b64: str) -> str:
    """
    Describe what's on screen.
    Example: "VS Code open with Python file. Chrome tab in background with YouTube."
    """
    return _ask_vision(
        screenshot_b64,
        "What is on this computer screen? Describe: "
        "which app is in focus, what content is visible, what the user appears to be working on. "
        "1-2 sentences, factual, no preamble.",
        max_tokens=150,
    )


def full_scene_analysis(cam_frame=None, screen_b64: str = "") -> str:
    """
    Deep combined analysis — camera + screen.
    Used for on-demand queries: 'Hey Wisdom, what am I doing?'
    """
    parts = []

    if cam_frame is not None:
        objects = detect_objects(cam_frame)
        obj_str = objects_summary(objects)
        scene   = _ask_vision(
            _frame_to_b64(cam_frame),
            f"Visible objects: {obj_str}. "
            "Describe in detail: what is the person doing, their environment, "
            "anything notable. Be specific about body posture, hand positions, "
            "facial expression if visible. 2-3 sentences.",
            max_tokens=200,
        )
        if scene:
            parts.append(f"Camera: {scene}")

    if screen_b64:
        screen_desc = _ask_vision(
            screen_b64,
            "Describe everything visible on this screen in detail. "
            "List apps open, content visible, any text you can read, "
            "what the user appears to be working on. 2-3 sentences.",
            max_tokens=250,
        )
        if screen_desc:
            parts.append(f"Screen: {screen_desc}")

    return "\n".join(parts) if parts else "Unable to analyse scene."


# ─────────────────────────────────────────────────────────────────────────────
# Screen capture
# ─────────────────────────────────────────────────────────────────────────────

def capture_screen_b64(monitor_index: int = 1) -> str:
    """Capture the primary monitor and return as base64 JPEG."""
    if MSS_OK:
        try:
            with mss.mss() as sct:
                mon = sct.monitors[monitor_index] if monitor_index < len(sct.monitors) else sct.monitors[0]
                img = sct.grab(mon)
                if NP_OK:
                    frame = np.array(img)
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR) if CV2_OK else frame
                    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                    return base64.b64encode(buf.tobytes()).decode()
        except Exception as e:
            logger.debug(f"mss capture failed: {e}")

    # Fallback: PIL
    try:
        from PIL import ImageGrab
        img = ImageGrab.grab()
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=60)
        return base64.b64encode(buf.getvalue()).decode()
    except Exception as e:
        logger.debug(f"PIL screen capture failed: {e}")
        return ""


# ─────────────────────────────────────────────────────────────────────────────
# Face detection (basic presence check)
# ─────────────────────────────────────────────────────────────────────────────

_face_cascade = None

def _get_face_cascade():
    global _face_cascade
    if _face_cascade is not None:
        return _face_cascade
    if not CV2_OK:
        return None
    try:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _face_cascade = cv2.CascadeClassifier(path)
        return _face_cascade
    except Exception:
        return None


def count_faces(frame) -> int:
    """Return number of faces detected in frame using Haar cascade (fast, local)."""
    cascade = _get_face_cascade()
    if cascade is None or not CV2_OK or not NP_OK:
        return 0
    try:
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        return len(faces) if hasattr(faces, "__len__") else 0
    except Exception:
        return 0


# ─────────────────────────────────────────────────────────────────────────────
# Background camera loop
# ─────────────────────────────────────────────────────────────────────────────

def _camera_loop(cam_index: int = 0):
    """
    Continuous camera capture loop.
    - Object detection every frame (YOLO, ~15fps)
    - Face count every 2 seconds
    - Activity description (Groq) every 6 seconds
    - Watch-object alerting
    """
    if not CV2_OK:
        return

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        logger.warning(f"Camera {cam_index} not available")
        _state["camera_active"] = False
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)

    _state["camera_active"] = True
    logger.info(f"Camera {cam_index} opened")

    last_face_check    = 0.0
    last_activity_call = 0.0
    prev_object_labels: set = set()

    FACE_INTERVAL     = 2.0   # seconds between face counts
    ACTIVITY_INTERVAL = 6.0   # seconds between Groq descriptions

    while _state["running"]:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.1)
            continue

        now = time.time()
        _state["last_cam_frame"] = frame
        _state["last_cam_time"]  = now

        # ── Object detection (every frame) ──────────────────────────────
        detections = detect_objects(frame)
        _state["last_objects"] = detections
        current_labels = {d["label"] for d in detections}

        # ── Watch-object alert ───────────────────────────────────────────
        for watched in _state["watch_objects"]:
            was_there = watched in prev_object_labels
            is_there  = watched in current_labels
            if was_there and not is_there:
                _state["alert_queue"].put({
                    "type":    "object_gone",
                    "object":  watched,
                    "message": f"⚠ {watched.title()} disappeared from camera view!",
                })
            elif not was_there and is_there:
                _state["alert_queue"].put({
                    "type":    "object_appeared",
                    "object":  watched,
                    "message": f"✓ {watched.title()} is now visible.",
                })
        prev_object_labels = current_labels

        # ── Face detection ───────────────────────────────────────────────
        if now - last_face_check >= FACE_INTERVAL:
            n_faces = count_faces(frame)
            _state["user_at_desk"] = n_faces > 0

            if _state["watch_faces"] and n_faces > 1:
                _state["alert_queue"].put({
                    "type":    "unknown_face",
                    "message": f"⚠ {n_faces} people detected — someone else is in view.",
                })
            last_face_check = now

        # ── Activity description (Groq, every 6s) ───────────────────────
        if now - last_activity_call >= ACTIVITY_INTERVAL:
            def _do_activity():
                desc = describe_camera_scene(frame)
                if desc:
                    _state["last_activity"]      = desc
                    _state["last_activity_time"] = time.time()
                    # Log to memory DB
                    try:
                        from memory_db import log_activity
                        log_activity("camera_observation", desc, duration_sec=ACTIVITY_INTERVAL)
                    except Exception:
                        pass
            threading.Thread(target=_do_activity, daemon=True).start()
            last_activity_call = now

        time.sleep(0.04)   # ~25 fps cap

    cap.release()
    _state["camera_active"] = False
    logger.info("Camera loop stopped")


# ─────────────────────────────────────────────────────────────────────────────
# Background screen loop
# ─────────────────────────────────────────────────────────────────────────────

def _screen_loop():
    """
    Periodic screen capture and description.
    Runs every 10 seconds in background.
    """
    _state["screen_active"] = True
    SCREEN_INTERVAL = 10.0

    while _state["running"]:
        time.sleep(SCREEN_INTERVAL)
        if not _state["running"]:
            break
        try:
            b64 = capture_screen_b64()
            if b64:
                desc = describe_screen(b64)
                if desc:
                    _state["last_screen"]      = desc
                    _state["last_screen_time"] = time.time()
                    try:
                        from memory_db import log_activity
                        log_activity("screen_observation", desc, duration_sec=SCREEN_INTERVAL)
                    except Exception:
                        pass
        except Exception as e:
            logger.debug(f"Screen loop error: {e}")

    _state["screen_active"] = False


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def start(cam_index: int = 0, enable_screen: bool = True) -> None:
    """Start camera and screen loops in background threads."""
    if _state["running"]:
        return
    _state["running"] = True

    if CV2_OK:
        threading.Thread(
            target=_camera_loop,
            args=(cam_index,),
            daemon=True,
            name="vision-camera",
        ).start()
    else:
        logger.warning("Camera disabled — install opencv-python")

    if enable_screen:
        threading.Thread(
            target=_screen_loop,
            daemon=True,
            name="vision-screen",
        ).start()

    logger.info("Vision module started")


def stop() -> None:
    """Stop all vision loops."""
    _state["running"] = False
    logger.info("Vision module stopped")


def get_current_context() -> str:
    """
    Returns a compact context string for injection into LLM prompts.
    Called by the orb / orchestrator before every response.
    """
    parts = []
    now   = time.time()

    # Camera observations
    if _state["camera_active"] and _state["last_objects"]:
        obj_str = objects_summary(_state["last_objects"])
        parts.append(f"Camera sees: {obj_str}")

    if _state["last_activity"] and (now - _state["last_activity_time"]) < 30:
        parts.append(f"Activity: {_state['last_activity']}")

    if _state["user_at_desk"] is False:
        parts.append("User appears to be away from desk")

    # Screen observations
    if _state["last_screen"] and (now - _state["last_screen_time"]) < 30:
        parts.append(f"Screen: {_state['last_screen']}")

    if not parts:
        return ""

    return "[VISION CONTEXT]\n" + "\n".join(parts)


def get_pending_alerts() -> list[dict]:
    """Drain and return any pending alerts."""
    alerts = []
    while not _state["alert_queue"].empty():
        try:
            alerts.append(_state["alert_queue"].get_nowait())
        except Exception:
            break
    return alerts


def on_demand_analysis(question: str = "") -> str:
    """
    Full combined analysis for voice queries like:
    'Hey Wisdom, what am I doing?' / 'describe my desk' / 'what's on my screen?'
    """
    frame  = _state.get("last_cam_frame")
    screen = capture_screen_b64()

    if not question:
        return full_scene_analysis(frame, screen)

    # Build a targeted prompt based on the question
    q_lower = question.lower()
    if any(w in q_lower for w in ["screen","app","working on","doing on computer"]):
        return f"Screen: {describe_screen(screen)}" if screen else "Screen capture unavailable."

    if any(w in q_lower for w in ["desk","room","around","objects","see"]):
        if frame is not None:
            objs = objects_summary(detect_objects(frame))
            return f"I can see: {objs}."
        return "Camera unavailable."

    if any(w in q_lower for w in ["doing","activity","what am i"]):
        return full_scene_analysis(frame, screen)

    # General
    return full_scene_analysis(frame, screen)


def watch_for(obj_name: str) -> str:
    """Start watching for a specific object. Alert if it disappears."""
    _state["watch_objects"].add(obj_name.lower())
    return f"Watching for {obj_name}. I'll alert you if it disappears."


def stop_watching(obj_name: str = "") -> str:
    """Stop watching for an object (or all objects)."""
    if obj_name:
        _state["watch_objects"].discard(obj_name.lower())
        return f"Stopped watching {obj_name}."
    _state["watch_objects"].clear()
    return "Stopped all object watching."


def enable_face_alerts(enable: bool = True) -> None:
    """Alert when unexpected faces appear in view."""
    _state["watch_faces"] = enable
