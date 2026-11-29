"""
WISDOM Jarvis Agent
===================
Run this on your LAPTOP. Gives WISDOM full Jarvis-level control.

Capabilities:
  - Open/close/switch any app
  - Write, read, edit, delete files
  - Run terminal commands, scripts
  - Write & execute code on the fly
  - Monitor processes, fix errors, retry
  - Click, type, scroll, hotkeys (GUI)
  - Web search, open URLs
  - Take screenshots & read screen content
  - Android phone control via ADB
  - Multi-step task execution with monitoring
  - File creation: .py, .js, .html, .txt, .md, .csv, .json, .yaml, .sh
  - Autonomous build pipeline: acquire any project (local zip/folder, GitHub
    URL, generic download, or "find it in Downloads/Desktop/Documents") then
    install deps, debug-loop until it runs clean, quality/humanize pass,
    competitor feature analysis, and deploy (Render/Vercel/Netlify/Railway/
    Heroku) — see action "build_from_source"

Install:
    pip install fastapi uvicorn pyautogui pillow pyngrok psutil pyperclip adb-shell
    pip install pycaw comtypes  # optional: for reliable Windows volume control
    pip install pywebview       # for the floating desktop Wisdom panel

Run:
    python wisdom_agent.py

Prints a public URL — add to Render as DEVICE_AGENT_URL
"""

import os, sys, json, time, base64, subprocess, platform, threading, shutil, tempfile, re, difflib, hmac, secrets
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException, Header, Request

# ── Load .env file from same directory (no python-dotenv needed) ──────────────
def _load_env_file():
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
_load_env_file()
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# ── Optional imports ─────────────────────────────────────────
try:
    import pyautogui
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.05
    PYAUTOGUI_OK = True
except ImportError:
    PYAUTOGUI_OK = False
    print("⚠ pyautogui not installed — GUI control disabled")

try:
    from PIL import ImageGrab, Image
    PIL_OK = True
except ImportError:
    PIL_OK = False

try:
    import psutil
    PSUTIL_OK = True
except ImportError:
    PSUTIL_OK = False

try:
    import pyperclip
    PYPERCLIP_OK = True
except ImportError:
    PYPERCLIP_OK = False

# ── Config ────────────────────────────────────────────────────
SECRET_KEY   = os.getenv("WISDOM_AGENT_SECRET", "").strip()
PLATFORM     = platform.system()   # Windows / Darwin / Linux
FRONTEND_URL = os.getenv("WISDOM_FRONTEND_URL", "https://wisdom-ai-99q1.onrender.com")
BACKEND_URL  = os.getenv("WISDOM_BACKEND_URL",  "https://wisdom-ai-99q1.onrender.com")
ADB_PATH     = os.getenv("ADB_PATH", "adb")

app = FastAPI(title="WISDOM Jarvis Agent", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Wisdom modules (lazy — graceful if missing) ───────────────
def _try_import(mod):
    try:
        return __import__(mod)
    except Exception as e:
        print(f"⚠ {mod} not available: {e}")
        return None

_memory_db        = None
_vision_module    = None
_voice_biometrics = None
_task_verifier    = None
_command_learner  = None

def _load_wisdom_modules():
    global _memory_db, _vision_module, _voice_biometrics, _task_verifier, _command_learner
    _memory_db        = _try_import("memory_db")
    _vision_module    = _try_import("vision_module")
    _voice_biometrics = _try_import("voice_biometrics")
    _task_verifier    = _try_import("task_verifier")
    _command_learner  = _try_import("command_learner")
    if _memory_db:
        print("   Memory DB    : ✓ persistent learning active")
    if _vision_module:
        print("   Vision       : loaded; camera/screen capture is off until explicitly started")
    if _voice_biometrics:
        profiles = _voice_biometrics.list_profiles()
        if profiles:
            print(f"   Biometrics   : ✓ {len(profiles)} voice profile(s) enrolled")
        else:
            print("   Biometrics   : ⚠ no profiles enrolled — run enroll_voice('YourName', role='owner')")
    if _task_verifier:
        print("   Task verifier: ✓ visual verification + self-correction active")
    if _command_learner:
        print("   Cmd learner  : ✓ adaptive command learning active")



# ── Live Progress Streaming ──────────────────────────────────────
# During long autonomous runs (build_from_source / deploy_project / etc),
# every log line is pushed to the backend in real time so the frontend
# "Agent Activity" view can show what Wisdom is doing as it happens
# (instead of only seeing a final summary at the end).

def _report_progress(run_id: str | None, message: str, step: str | None = None, status: str | None = None):
    """Best-effort POST of a progress line to the backend. Never raises —
    a failed/missing connection must not interrupt the actual task."""
    if not run_id:
        return
    backend_url = os.getenv("BACKEND_URL", "").strip().rstrip("/")
    if not backend_url:
        return
    try:
        import httpx as _hx
        _hx.post(
            f"{backend_url}/agent/progress",
            json={"run_id": run_id, "message": message, "step": step, "status": status},
            headers={"x-agent-secret": SECRET_KEY},
            timeout=5,
        )
    except Exception:
        pass  # streaming is best-effort; never block/break the agent run


class ProgressLog(list):
    """A list that mirrors every .append() to the live progress stream.

    Drop-in replacement for the plain `log_lines = [...]` lists used
    throughout deploy_project / debug_and_fix / etc — initialize with
    a run_id (or None to behave exactly like a normal list, no streaming)."""

    def __init__(self, *initial_items, run_id: str | None = None, step: str | None = None):
        super().__init__()
        self.run_id = run_id
        self.step = step
        for item in initial_items:
            self.append(item)

    def append(self, item):
        super().append(item)
        _report_progress(self.run_id, str(item), step=self.step)


# ── Floating Desktop Wisdom Panel (outside the PWA, no browser needed) ──
# A small, frameless, always-on-top, draggable native window (via
# pywebview) that loads the SAME chat interface (FRONTEND_URL/?widget=1)
# directly — no browser tab, no separate "open the PWA" step needed.
# This window itself IS the orb: drag it anywhere by clicking and holding
# anywhere on it (pywebview's easy_drag), no extra UI needed.

_FLOATING_ORB = {"window": None, "thread": None}

# ── Last active context for continuous task sessions ─────────────
# Updated whenever browser_task / app_task / browser_continue / app_continue
# run, so a generic follow-up command ("search X", "now do Y", "click that")
# can be routed correctly without the caller needing to track app vs browser.
_LAST_CONTEXT = {"kind": None, "app": None}  # kind: "browser" | "app"
_ORB_POS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".wisdom_orb_pos.json")

_ORB_W, _ORB_H = 380, 520


def _floating_orb_load_pos():
    try:
        with open(_ORB_POS_FILE, "r") as f:
            d = json.load(f)
            return int(d.get("x", 100)), int(d.get("y", 100))
    except Exception:
        return 100, 100


def _floating_orb_save_pos(x, y):
    try:
        with open(_ORB_POS_FILE, "w") as f:
            json.dump({"x": x, "y": y}, f)
    except Exception:
        pass


def _floating_orb_run_main_thread():
    """Tkinter orb on desktop. Click → opens/closes the Wisdom chat panel.
    Auto-starts wake word listener — no clicking required.
    Ctrl+Alt+W global hotkey toggles orb visibility even in fullscreen."""
    import tkinter as tk
    import queue

    ORB_SIZE = 54
    PANEL_W  = 390
    PANEL_H  = 580

    x, y = _floating_orb_load_pos()

    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    try: root.attributes("-alpha", 0.95)
    except Exception: pass
    root.geometry(f"{ORB_SIZE}x{ORB_SIZE}+{x}+{y}")

    canvas = tk.Canvas(root, width=ORB_SIZE, height=ORB_SIZE,
                       highlightthickness=0, bg="black")
    canvas.pack()
    try: root.wm_attributes("-transparentcolor", "black")
    except Exception: pass

    orb_bg   = canvas.create_oval(2, 2, ORB_SIZE-2, ORB_SIZE-2,
                                   fill="#1a1228", outline="#a78bfa", width=2)
    orb_text = canvas.create_text(ORB_SIZE//2, ORB_SIZE//2, text="W",
                                   fill="#a78bfa", font=("Segoe UI", 18, "bold"))

    _FLOATING_ORB["window"] = root
    _panel_open = [False]
    _orb_visible = [True]
    _ui_queue = queue.Queue()   # thread-safe UI updates from background threads

    def _set_orb_active(active):
        canvas.itemconfig(orb_bg,   fill="#2d1f4e" if active else "#1a1228")
        canvas.itemconfig(orb_text, fill="#c4b5fd" if active else "#a78bfa")

    def _set_orb_listening(listening):
        """Pulse the orb outline when actively recording voice."""
        canvas.itemconfig(orb_bg, outline="#f472b6" if listening else "#a78bfa")

    _profile_dir = os.path.join(tempfile.gettempdir(), "wisdom_orb_profile")

    def open_panel():
        widget_url = FRONTEND_URL.rstrip("/") + "/static/index.html?widget=1"
        ox, oy = root.winfo_x(), root.winfo_y()
        px = (ox - PANEL_W - 10) if (ox - PANEL_W - 10 > 0) else (ox + ORB_SIZE + 10)
        py = max(0, min(oy - PANEL_H // 2 + ORB_SIZE // 2,
                        root.winfo_screenheight() - PANEL_H - 40))
        browsers = []
        if PLATFORM == "Windows":
            import shutil
            for name in ("brave", "chrome", "msedge"):
                path = shutil.which(name)
                if path: browsers.append(path)
            for path in [
                r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            ]:
                if os.path.exists(path) and path not in browsers:
                    browsers.append(path)
        else:
            browsers = ["brave-browser", "google-chrome", "chromium-browser"]

        import shutil as _shutil
        fresh_dir = os.path.join(tempfile.gettempdir(), f"wisdom_orb_{int(time.time())}")
        tmp = tempfile.gettempdir()
        for entry in os.listdir(tmp):
            if entry.startswith("wisdom_orb_"):
                try: _shutil.rmtree(os.path.join(tmp, entry), ignore_errors=True)
                except Exception: pass
        os.makedirs(fresh_dir, exist_ok=True)

        for browser in browsers:
            try:
                subprocess.Popen([
                    browser, f"--app={widget_url}",
                    f"--window-size={PANEL_W},{PANEL_H}",
                    f"--window-position={px},{py}",
                    f"--user-data-dir={fresh_dir}", "--incognito",
                    "--disable-extensions", "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-session-crashed-bubble",
                    "--disable-restore-session-state",
                ])
                _panel_open[0] = True
                root.after(0, lambda: _set_orb_active(True))
                return
            except Exception:
                continue

    def close_panel():
        try:
            import psutil
            for proc in psutil.process_iter(["pid", "cmdline"]):
                try:
                    cmd = " ".join(proc.info["cmdline"] or [])
                    if "wisdom_orb_profile" in cmd or "wisdom_orb_" in cmd:
                        proc.terminate()
                except Exception: pass
        except Exception: pass
        _panel_open[0] = False
        root.after(0, lambda: _set_orb_active(False))

    def toggle_panel():
        if _panel_open[0]: close_panel()
        else: open_panel()

    # ── Global hotkey Ctrl+Alt+W — toggle orb visibility ─────────────────
    # Works even when fullscreen video is playing.
    # If orb is hidden, Ctrl+Alt+W brings it back.
    def _setup_global_hotkey():
        try:
            from pynput import keyboard as _kb
            def on_activate():
                if _orb_visible[0]:
                    # Hide orb
                    _ui_queue.put(("hide_orb", None))
                else:
                    # Show orb
                    _ui_queue.put(("show_orb", None))
            h = _kb.GlobalHotKeys({"<ctrl>+<alt>+w": on_activate})
            h.start()
            logger.info("Global hotkey Ctrl+Alt+W registered — toggle orb visibility")
        except Exception as e:
            logger.warning(f"Global hotkey not available: {e} — install pynput")

    threading.Thread(target=_setup_global_hotkey, daemon=True).start()

    # ── Python wake word + voice command loop ─────────────────────────────
    # Runs entirely in Python — no browser, no clicking needed.
    # 1. Always listening for "Hey Wisdom" via SpeechRecognition
    # 2. On wake → record command audio → Groq Whisper → execute/respond
    # 3. Speak response via ElevenLabs or pyttsx3
    _wake_active = [True]   # set to False to pause
    _voice_auth_notice = [False]

    def _fuzzy_wake_match(text, wake_words, threshold=0.72):
        """
        Near-match wake-word detection. Exact substring matching was the real
        cause of missed low-voice wake calls — mic sensitivity was already
        well-tuned (energy_threshold as low as 50-80), but quiet/muffled
        speech often transcribes to something slightly garbled ("hey wisdon",
        "a is dom", "hey wisdum") that contains no exact phrase from the
        fixed list. This checks each word/short-phrase window in the
        transcription against the wake-word list using similarity ratio
        instead of requiring an exact match.
        """
        text = text.strip()
        if not text:
            return False
        # Fast path: exact substring still short-circuits (cheapest check)
        if any(w in text for w in wake_words):
            return True
        # Fuzzy path: compare the whole transcription, and each sliding
        # 1-3 word window within it, against every wake phrase
        tokens = text.split()
        windows = [text]
        for size in (1, 2, 3):
            for i in range(len(tokens) - size + 1):
                windows.append(" ".join(tokens[i:i + size]))
        for window in windows:
            for w in wake_words:
                if difflib.SequenceMatcher(None, window, w).ratio() >= threshold:
                    return True
        return False

    def _orb_speak(text):
        """Speak via ElevenLabs, fallback to pyttsx3."""
        groq_key = os.getenv("GROQ_API_KEY","")
        eleven_key = os.getenv("ELEVENLABS_API_KEY","")
        clean = text[:500]  # cap spoken text

        if eleven_key:
            try:
                import httpx as _hx
                r = _hx.post(
                    "https://api.elevenlabs.io/v1/text-to-speech/21m00Tcm4TlvDq8ikWAM/stream",
                    headers={"xi-api-key": eleven_key, "Content-Type": "application/json"},
                    json={"text": clean, "model_id": "eleven_turbo_v2",
                          "voice_settings": {"stability":0.55,"similarity_boost":0.75}},
                    timeout=15
                )
                if r.status_code == 200:
                    import tempfile as _tf, subprocess as _sp
                    tmp_f = _tf.NamedTemporaryFile(suffix=".mp3", delete=False)
                    tmp_f.write(r.content); tmp_f.close()
                    if PLATFORM == "Windows":
                        _sp.Popen(["powershell","-c",
                            f"(New-Object Media.SoundPlayer '{tmp_f.name}').PlaySync()"],
                            stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
                    return
            except Exception: pass

        # Fallback: pyttsx3
        try:
            import pyttsx3
            eng = pyttsx3.init()
            voices = eng.getProperty("voices")
            # Pick best available English voice
            for v in voices:
                if "zira" in v.name.lower() or "david" in v.name.lower() or "english" in v.name.lower():
                    eng.setProperty("voice", v.id); break
            eng.setProperty("rate", 165)
            eng.setProperty("volume", 0.9)
            eng.say(clean); eng.runAndWait()
        except Exception as e:
            logger.warning(f"pyttsx3 TTS failed: {e}")

    def _orb_transcribe(audio_data_bytes, mime="audio/webm"):
        """Send audio bytes to Groq Whisper, return transcript."""
        try:
            import httpx as _hx, io as _io
            groq_key = os.getenv("GROQ_API_KEY","")
            if not groq_key: return ""
            r = _hx.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {groq_key}"},
                files={"file": ("cmd.wav", _io.BytesIO(audio_data_bytes), "audio/wav")},
                data={"model": "whisper-large-v3-turbo", "response_format": "json"},
                timeout=15
            )
            if r.status_code == 200:
                txt = r.json().get("text","").strip()
                # Strip wake word variants from start
                import re as _re
                txt = _re.sub(r'^(hey|hay|give|a|aye|hi|the)\s+wisdom[,.]?\s*', "", txt, flags=_re.I)
                return txt
            return ""
        except Exception: return ""

    # Persistent conversation context so "thodi aur", "aur karo" work across commands
    _orb_history     = []
    _orb_last_action = {"type": None, "value": None}
    _noise_profile   = {"floor": 0.003, "sample": None, "updated": 0.0}

    def _orb_sample_ambient(duration=2.0):
        """
        Record ambient noise for `duration` seconds and build a noise profile.
        Called once on startup and periodically to adapt to room changes
        (fan turned on/off, AC starting, people walking in etc.)
        """
        try:
            import sounddevice as _sd
            import numpy as _np
            import time as _t

            SR    = 16000
            CHUNK = 512
            chunks = []

            def _cb(indata, frames, t, s):
                chunks.append(indata.copy())

            with _sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                  blocksize=CHUNK, callback=_cb):
                _t.sleep(duration)

            if not chunks:
                return

            audio = _np.concatenate(chunks, axis=0).flatten()

            # RMS of ambient — this is our noise floor
            rms = float(_np.sqrt(_np.mean(audio ** 2)))

            # Store raw sample for spectral subtraction
            _noise_profile["floor"]   = max(rms, 0.001)
            _noise_profile["sample"]  = audio
            _noise_profile["updated"] = _t.time()

            logger.info(f"Ambient noise floor: {rms:.4f} RMS  "
                        f"({'quiet' if rms < 0.005 else 'moderate' if rms < 0.015 else 'loud'} environment)")
        except Exception as e:
            logger.debug(f"Ambient sample failed: {e}")

    def _orb_reduce_noise(audio_arr):
        """
        Apply spectral noise reduction using the stored ambient profile.
        Falls back gracefully if noisereduce not installed.
        """
        try:
            import noisereduce as _nr
            import numpy as _np

            if _noise_profile["sample"] is None:
                return audio_arr

            # noisereduce uses the noise sample to learn which frequencies to suppress
            reduced = _nr.reduce_noise(
                y            = audio_arr.flatten(),
                sr           = 16000,
                y_noise      = _noise_profile["sample"],
                stationary   = False,   # non-stationary = adapts to changing noise
                prop_decrease= 0.85,    # suppress 85% of noise energy
            )
            return reduced.reshape(-1, 1) if audio_arr.ndim == 2 else reduced

        except ImportError:
            # noisereduce not installed — return as-is
            return audio_arr
        except Exception as e:
            logger.debug(f"Noise reduction failed: {e}")
            return audio_arr

    def _orb_recalibrate_loop():
        """
        Re-sample ambient noise every 45 seconds so Wisdom adapts to:
        - Fan turning on/off
        - AC starting
        - People walking in, opening windows
        - TV/music in background
        """
        import time as _t
        while _wake_active[0]:
            _t.sleep(45)
            if not _wake_active[0]:
                break
            logger.info("Re-calibrating ambient noise...")
            _orb_sample_ambient(duration=1.5)

    def _orb_record_command():
        """
        Record command audio with:
        - Adaptive silence threshold (noise_floor × 3.5 — not a fixed number)
        - Longer silence window so full sentences are captured
        - Post-recording noise reduction before sending to Whisper
        """
        try:
            import sounddevice as _sd
            import numpy as _np
            import scipy.io.wavfile as _wav
            import io as _io
            import time as _t

            SR    = 16000
            CHUNK = 512

            # Dynamic threshold — 3.5× the measured ambient noise floor
            # Fan at 0.003 RMS → threshold = 0.010
            # Loud AC at 0.012 RMS → threshold = 0.042
            # Your voice will be well above either
            noise_floor    = _noise_profile["floor"]
            VOICE_THRESH   = noise_floor * 3.5
            SILENCE_SEC    = 3.0    # 3s silence after last word → done
            MIN_SPEAK_SEC  = 0.8    # must hear voice for 0.8s before silence counts
            MAX_SEC        = 22

            chunks        = []
            spoke_frames  = 0
            silent_frames = 0
            spoke_once    = False

            def callback(indata, frames, time_info, status):
                chunks.append(indata.copy())

            with _sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                  blocksize=CHUNK, callback=callback):
                _ui_queue.put(("listening", True))
                start = _t.time()

                while _t.time() - start < MAX_SEC:
                    _t.sleep(0.08)
                    if not chunks: continue
                    recent = _np.concatenate(chunks[-4:], axis=0)
                    rms    = float(_np.sqrt(_np.mean(recent ** 2)))

                    if rms > VOICE_THRESH:
                        spoke_once    = True
                        spoke_frames += 1
                        silent_frames = 0
                    elif spoke_once and (spoke_frames * 0.08) >= MIN_SPEAK_SEC:
                        silent_frames += 1
                        if silent_frames >= int(SILENCE_SEC / 0.08):
                            break

            _ui_queue.put(("listening", False))

            if not chunks:
                return b""

            audio = _np.concatenate(chunks, axis=0)

            # Apply spectral noise reduction — removes fan/AC/background hum
            audio = _orb_reduce_noise(audio)

            # Amplify if quiet (earphone mic)
            peak = float(_np.max(_np.abs(audio))) or 1.0
            if peak < 0.25:
                audio = audio * (0.25 / peak)
            audio = _np.clip(audio, -1.0, 1.0)

            audio_i16 = (audio.flatten() * 32767).astype(_np.int16)
            buf = _io.BytesIO()
            _wav.write(buf, SR, audio_i16)
            return buf.getvalue()

        except Exception as e:
            logger.warning(f"Recording failed: {e} — run: pip install sounddevice scipy noisereduce")
            _ui_queue.put(("listening", False))
            return b""

    def _orb_execute_command(txt):
        """Send command to backend /chat with full conversation history."""
        try:
            import httpx as _hx
            import re as _re

            _orb_history.append({"role": "user", "content": txt})
            if len(_orb_history) > 20:
                _orb_history[:] = _orb_history[-20:]

            agent_keywords = ["open","kholo","close","band","volume","avaz","brightness",
                               "screen","play","pause","next","stop","click","screenshot",
                               "type","drag","scroll","minimize","maximize","launch","run"]
            is_agent = any(k in txt.lower() for k in agent_keywords)

            r = _hx.post(
                f"{BACKEND_URL}/chat",
                json={
                    "message":    txt,
                    "agent_mode": is_agent,
                    "user_id":    "orb",
                    "session_id": "orb-standalone",
                    "domain":     "general",
                    "history":    _orb_history[-10:],
                },
                headers={"X-Device-Control-Secret": SECRET_KEY},
                timeout=30
            )
            if r.status_code == 200:
                response = r.json().get("response", "Done.")
                _orb_history.append({"role": "assistant", "content": response})
                sentences = _re.split(r'(?<=[.!?])\s+', response)
                spoken = " ".join(sentences[:2])
                return spoken, response
            return "Done.", "Done."
        except Exception as e:
            return "Connection error.", str(e)

    def _orb_authorize_voice_command(audio_bytes):
        """Fail closed unless the recorded command matches an enrolled owner voice."""
        if not audio_bytes or _voice_biometrics is None:
            logger.warning("Voice command denied: voice biometric module unavailable")
            return False
        try:
            result = _voice_biometrics.verify(
                audio_bytes, sample_rate=16000, require_role="owner"
            )
            if not getattr(result, "authorized", False):
                logger.warning("Voice command denied: %s", getattr(result, "reason", "unverified speaker"))
                return False
            return True
        except Exception as exc:
            logger.warning("Voice command denied: biometric verification failed: %s", exc)
            return False

    def _orb_wake_loop():
        """
        Always-on wake word listener — starts on orb launch, no button needed.
        Adapts to surrounding noise automatically.
        """
        try:
            import speech_recognition as _sr
        except ImportError:
            logger.warning("Run: pip install SpeechRecognition sounddevice scipy noisereduce pynput")
            return

        # Sample ambient noise first so we know the noise floor before listening
        logger.info("Sampling ambient noise...")
        _orb_sample_ambient(duration=2.0)

        # Start periodic re-calibration in background
        threading.Thread(target=_orb_recalibrate_loop, daemon=True).start()

        recognizer = _sr.Recognizer()
        recognizer.energy_threshold                  = max(50, _noise_profile["floor"] * 8000)
        recognizer.dynamic_energy_threshold          = True
        recognizer.dynamic_energy_adjustment_damping = 0.12
        recognizer.pause_threshold                   = 1.2
        recognizer.phrase_threshold                  = 0.1
        recognizer.non_speaking_duration             = 0.4

        # Prefer headset/earphone mic
        try:
            import sounddevice as _sd
            devices = _sd.query_devices()
            preferred = None
            for i, d in enumerate(devices):
                if d["max_input_channels"] > 0:
                    name = d["name"].lower()
                    if any(w in name for w in ["headset","headphone","earphone","usb","bluetooth","realtek"]):
                        preferred = i
                        logger.info(f"Using mic: {d['name']}")
                        break
            mic = _sr.Microphone(device_index=preferred)
        except Exception:
            mic = _sr.Microphone()

        try:
            with mic as source:
                recognizer.adjust_for_ambient_noise(source, duration=1.0)
        except Exception: pass

        logger.info(f"Always-on listener ready. Noise floor: {_noise_profile['floor']:.4f} "
                    f"| Voice threshold: {_noise_profile['floor']*3.5:.4f}")

        owner_voice_ready = False
        try:
            owner_voice_ready = bool(
                _voice_biometrics
                and getattr(_voice_biometrics, "RESEMBLYZER_OK", False)
                and any(p.get("role") == "owner" for p in _voice_biometrics.list_profiles())
            )
        except Exception as exc:
            logger.warning("Could not inspect owner voice enrollment: %s", exc)
        startup_message = (
            "Ready. Say Hey Wisdom."
            if owner_voice_ready
            else "Voice commands are locked. Install voice dependencies and enroll an owner profile."
        )
        threading.Thread(target=lambda: _orb_speak(startup_message), daemon=True).start()

        WAKE_WORDS = [
            "hey wisdom","wisdom","hey vision","hay wisdom","a wisdom",
            "give wisdom","aye wisdom","hi wisdom","hey wiz","hei wisdom",
            "he wisdom","wisdem","wisdm","hey wisdm",
        ]

        while _wake_active[0]:
            try:
                with mic as source:
                    audio = recognizer.listen(source, timeout=None, phrase_time_limit=5)
                try:
                    text = recognizer.recognize_google(audio, language="en-IN").lower()
                except Exception:
                    try:
                        text = recognizer.recognize_google(audio, language="hi-IN").lower()
                    except Exception:
                        continue

                if not _fuzzy_wake_match(text, WAKE_WORDS):
                    continue

                logger.info(f"Wake: '{text}'")
                _ui_queue.put(("pulse", True))

                audio_bytes = _orb_record_command()
                if len(audio_bytes) < 2000:
                    _orb_speak("Didn't catch that.")
                    _ui_queue.put(("pulse", False))
                    continue

                if not _orb_authorize_voice_command(audio_bytes):
                    if not _voice_auth_notice[0]:
                        _orb_speak("I could not verify your owner voice. Please enroll your voice profile first.")
                        _voice_auth_notice[0] = True
                    _ui_queue.put(("pulse", False))
                    continue
                _voice_auth_notice[0] = False

                cmd = _orb_transcribe(audio_bytes)
                if not cmd or len(cmd.strip()) < 2:
                    _orb_speak("Didn't hear a command.")
                    _ui_queue.put(("pulse", False))
                    continue

                logger.info(f"Command: '{cmd}'")
                _ui_queue.put(("show_cmd", cmd))

                spoken, full = _orb_execute_command(cmd)
                _orb_speak(spoken)
                _ui_queue.put(("pulse", False))

            except Exception as e:
                logger.debug(f"Wake loop: {e}")
                time.sleep(0.3)

    threading.Thread(target=_orb_wake_loop, daemon=True).start()



    # ── Drag + click ──────────────────────────────────────────────────────
    state = {"moved": False, "sx": 0, "sy": 0, "ox": 0, "oy": 0}

    def on_press(e):
        state["moved"] = False
        state["sx"], state["sy"] = e.x_root, e.y_root
        state["ox"], state["oy"] = root.winfo_x(), root.winfo_y()

    def on_drag(e):
        dx, dy = e.x_root - state["sx"], e.y_root - state["sy"]
        if abs(dx) > 4 or abs(dy) > 4:
            state["moved"] = True
        if state["moved"]:
            root.geometry(f"+{state['ox']+dx}+{state['oy']+dy}")

    def on_release(e):
        if state["moved"]:
            _floating_orb_save_pos(root.winfo_x(), root.winfo_y())
        else:
            toggle_panel()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)

    # ── Process UI queue from background threads ──────────────────────────
    def _process_ui_queue():
        try:
            while True:
                msg, val = _ui_queue.get_nowait()
                if msg == "hide_orb":
                    root.withdraw()
                    _orb_visible[0] = False
                elif msg == "show_orb":
                    root.deiconify()
                    root.attributes("-topmost", True)
                    _orb_visible[0] = True
                elif msg == "pulse":
                    _set_orb_listening(val)
                elif msg == "listening":
                    _set_orb_listening(val)
                elif msg == "show_cmd":
                    canvas.itemconfig(orb_text, text="…")
        except Exception:
            pass
        root.after(100, _process_ui_queue)

    root.after(100, _process_ui_queue)

    def on_destroy():
        _wake_active[0] = False
        close_panel()
        _FLOATING_ORB["window"] = None
    root.protocol("WM_DELETE_WINDOW", on_destroy)

    root.mainloop()
    _FLOATING_ORB["window"] = None



def _floating_orb_show():
    if _FLOATING_ORB["window"] is not None:
        return
    t = threading.Thread(target=_floating_orb_run_main_thread, daemon=True)
    _FLOATING_ORB["thread"] = t
    t.start()


def _floating_orb_hide():
    window = _FLOATING_ORB["window"]
    if window is not None:
        try:
            window.destroy()
        except Exception:
            pass
        _FLOATING_ORB["window"] = None


# ── Task monitor state ────────────────────────────────────────
_task_log: List[Dict] = []
_running_procs: Dict[str, subprocess.Popen] = {}


# ══════════════════════════════════════════════════════════════
# MODELS
# ══════════════════════════════════════════════════════════════

class ActionRequest(BaseModel):
    action: str
    params: dict = {}
    device: str = "laptop"

class TaskRequest(BaseModel):
    task: str           # natural language task description
    steps: List[dict]   # pre-parsed steps from backend
    device: str = "laptop"

class ActionResult(BaseModel):
    success: bool
    output: str = ""
    screenshot: Optional[str] = None
    error: str = ""
    data: Optional[dict] = None

class VisionActRequest(BaseModel):
    goal: str
    max_steps: int = 5


# ══════════════════════════════════════════════════════════════
# SECURITY
# ══════════════════════════════════════════════════════════════

def verify_secret(x_secret: str = Header(default="")):
    if not SECRET_KEY:
        raise HTTPException(status_code=503, detail="Device-agent authentication is not configured")
    if not x_secret or not hmac.compare_digest(x_secret, SECRET_KEY):
        raise HTTPException(status_code=403, detail="Invalid secret key")


HUD_SESSION_COOKIE = "wisdom_hud_session"
HUD_SESSION_TTL_SECONDS = 8 * 60 * 60
HUD_PAIRING_TTL_SECONDS = 15 * 60
_HUD_PAIRING_CODE = ""
_HUD_PAIRING_EXPIRES_AT = 0.0
_HUD_PAIRING_LOCK = threading.Lock()


def _issue_hud_pairing_code(now: float | None = None) -> str:
    """Create a one-time, short-lived code shown only in the local agent console."""
    global _HUD_PAIRING_CODE, _HUD_PAIRING_EXPIRES_AT
    code = secrets.token_urlsafe(24)
    with _HUD_PAIRING_LOCK:
        _HUD_PAIRING_CODE = code
        _HUD_PAIRING_EXPIRES_AT = (time.time() if now is None else now) + HUD_PAIRING_TTL_SECONDS
    return code


def _consume_hud_pairing_code(candidate: str, now: float | None = None) -> bool:
    """Consume the pairing code exactly once; never accept an expired code."""
    global _HUD_PAIRING_CODE, _HUD_PAIRING_EXPIRES_AT
    current = time.time() if now is None else now
    with _HUD_PAIRING_LOCK:
        valid = bool(
            _HUD_PAIRING_CODE
            and current < _HUD_PAIRING_EXPIRES_AT
            and candidate
            and hmac.compare_digest(candidate, _HUD_PAIRING_CODE)
        )
        if valid:
            _HUD_PAIRING_CODE = ""
            _HUD_PAIRING_EXPIRES_AT = 0.0
        return valid


def _make_hud_session(now: int | None = None) -> str:
    """Create an expiring, signed HUD cookie without storing the device secret in JS."""
    if not SECRET_KEY:
        raise HTTPException(status_code=503, detail="Device-agent authentication is not configured")
    expires = int(time.time() if now is None else now) + HUD_SESSION_TTL_SECONDS
    payload = str(expires)
    signature = hmac.new(
        SECRET_KEY.encode("utf-8"),
        f"wisdom-hud:{payload}".encode("utf-8"),
        digestmod="sha256",
    ).hexdigest()
    return f"{payload}.{signature}"


def _valid_hud_session(token: str, now: int | None = None) -> bool:
    if not SECRET_KEY or not token or "." not in token:
        return False
    payload, signature = token.split(".", 1)
    if not payload.isdigit() or len(signature) != 64:
        return False
    expires = int(payload)
    current = int(time.time() if now is None else now)
    if expires <= current or expires > current + HUD_SESSION_TTL_SECONDS:
        return False
    expected = hmac.new(
        SECRET_KEY.encode("utf-8"),
        f"wisdom-hud:{payload}".encode("utf-8"),
        digestmod="sha256",
    ).hexdigest()
    return hmac.compare_digest(signature, expected)


def verify_hud_session(request: Request) -> None:
    """Authorize same-origin HUD requests using an expiring HttpOnly cookie."""
    if not SECRET_KEY:
        raise HTTPException(status_code=503, detail="Device-agent authentication is not configured")
    if not _valid_hud_session(request.cookies.get(HUD_SESSION_COOKIE, "")):
        raise HTTPException(status_code=401, detail="HUD session expired or not authenticated")


# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════

def take_screenshot_b64(resize=(1280, 720)) -> Optional[str]:
    try:
        if PIL_OK:
            img = ImageGrab.grab()
        elif PYAUTOGUI_OK:
            img = pyautogui.screenshot()
        else:
            return None
        img = img.resize(resize)
        import io
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


def run_cmd(cmd: str, timeout: int = 30, cwd: str = None) -> tuple:
    """Run shell command, return (success, output)."""
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True,
            text=True, timeout=timeout, cwd=cwd
        )
        out = (result.stdout + result.stderr).strip()
        return result.returncode == 0, out[:4000]
    except subprocess.TimeoutExpired:
        return False, "Command timed out"
    except Exception as e:
        return False, str(e)


def find_window(title_substr: str) -> bool:
    """Bring a window to focus by partial title match."""
    if not PYAUTOGUI_OK:
        return False
    try:
        import pygetwindow as gw
        wins = gw.getWindowsWithTitle(title_substr)
        if wins:
            wins[0].activate()
            time.sleep(0.3)
            return True
    except Exception:
        pass
    return False


# ══════════════════════════════════════════════════════════════
# LAPTOP ACTIONS
# ══════════════════════════════════════════════════════════════

SUPPORTED_LAPTOP_ACTIONS = frozenset([
    "open_app",
    "close_app",
    "run_command",
    "run_background",
    "check_process",
    "kill_process",
    "write_file",
    "read_file",
    "edit_file",
    "delete_file",
    "list_dir",
    "run_code",
    "watch_file",
    "type_text",
    "click",
    "right_click",
    "press_key",
    "fullscreen",
    "minimize_window",
    "edit_action",
    "window_snap",
    "system_volume",
    "open_via_search",
    "floating_orb",
    "refresh_page",
    "media_control",
    "browser_nav",
    "switch_app",
    "scroll",
    "move_mouse",
    "drag",
    "triple_click",
    "hover",
    "select_text",
    "mouse_position",
    "middle_click",
    "screenshot",
    "screenshot_region",
    "read_screen",
    "get_clipboard",
    "set_clipboard",
    "open_url",
    "search_web",
    "play_media",
    "system_info",
    "list_processes",
    "wait",
    "focus_window",
    "notify",
    "pip_install",
    "git",
    "read_zip",
    "read_tar",
    "set_volume",
    "set_dark_mode",
    "set_app_volume",
    "mute_volume",
    "unmute_volume",
    "set_brightness",
    "set_wallpaper",
    "lock_screen",
    "sleep_pc",
    "shutdown",
    "restart",
    "toggle_wifi",
    "toggle_bluetooth",
    "toggle_mute",
    "get_network_info",
    "send_whatsapp",
    "send_email",
    "empty_trash",
    "clear_temp",
    "move_file",
    "copy_file",
    "rename_file",
    "create_folder",
    "create_zip",
    "open_settings",
    "take_note",
    "set_timezone",
    "get_battery",
    "get_disk_space",
    "install_app",
    "browser_task",
    "browser_continue",
    "app_continue",
    "continue_task",
    "app_task",
    "deploy_project",
    "debug_and_fix",
    "review_and_humanize",
    "audit_project",
    "run_until_success",
    "build_from_source"
])
SUPPORTED_PHONE_ACTIONS = frozenset([
    "open_app",
    "close_app",
    "tap",
    "long_press",
    "swipe",
    "type_text",
    "press_key",
    "screenshot",
    "get_screen_text",
    "run_shell",
    "push_file",
    "pull_file",
    "wake_screen",
    "connect_wifi",
    "install_apk",
    "get_battery",
    "ask_user",
    "click",
    "double_click",
    "right_click",
    "type",
    "scroll",
    "wait"
])


def device_capability_manifest() -> dict:
    """Return the implemented local action surface; this is the source of truth."""
    return {
        "platform": PLATFORM,
        "laptop_actions": sorted(SUPPORTED_LAPTOP_ACTIONS),
        "phone_actions": sorted(SUPPORTED_PHONE_ACTIONS),
        "features": {
            "gui_control": PYAUTOGUI_OK,
            "process_monitor": PSUTIL_OK,
            "clipboard": PYPERCLIP_OK,
            "camera_capture": bool(_vision_module and getattr(_vision_module, "CV2_OK", False)),
            "screen_capture": bool(_vision_module and getattr(_vision_module, "MSS_OK", False)),
            "object_detection": bool(
                _vision_module
                and getattr(_vision_module, "YOLO_OK", False)
                and getattr(_vision_module, "NP_OK", False)
            ),
            "vision_provider": bool(os.getenv("GROQ_API_KEY")),
            "voice_biometrics": bool(
                _voice_biometrics and getattr(_voice_biometrics, "RESEMBLYZER_OK", False)
            ),
        },
    }


def laptop_action(action: str, params: dict) -> ActionResult:

    # ── Open Application ──────────────────────────────────────
    if action == "open_app":
        app_name = params.get("app", "")

        def _resolve_brave_win() -> str:
            """Return the Brave exe path on Windows, falling back to 'brave' if not found."""
            import os
            candidates = [
                r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
                r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe",
                os.path.expandvars(r"%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Application\brave.exe"),
            ]
            for c in candidates:
                if os.path.exists(c):
                    return f'"{c}"'
            return "brave"  # last-resort: hope it's in PATH

        common = {
            "chrome":    {"win": "chrome.exe",             "mac": "Google Chrome",    "lin": "google-chrome"},
            "firefox":   {"win": "firefox.exe",            "mac": "Firefox",          "lin": "firefox"},
            "brave":     {"win": _resolve_brave_win(),     "mac": "Brave Browser",    "lin": "brave-browser"},
            "edge":      {"win": "msedge.exe",             "mac": "Microsoft Edge",   "lin": "microsoft-edge"},
            "vscode":    {"win": "code.exe",               "mac": "Visual Studio Code","lin": "code"},
            "terminal":  {"win": "cmd.exe",                "mac": "Terminal",         "lin": "gnome-terminal"},
            "notepad":   {"win": "notepad.exe",            "mac": "TextEdit",         "lin": "gedit"},
            "explorer":  {"win": "explorer.exe",           "mac": "Finder",           "lin": "nautilus"},
            "spotify":   {"win": "spotify.exe",            "mac": "Spotify",          "lin": "spotify"},
            "discord":   {"win": "discord.exe",            "mac": "Discord",          "lin": "discord"},
            "slack":     {"win": "slack.exe",              "mac": "Slack",            "lin": "slack"},
            "zoom":      {"win": "zoom.exe",               "mac": "zoom.us",          "lin": "zoom"},
            "calculator":{"win": "calc.exe",               "mac": "Calculator",       "lin": "gnome-calculator"},
            "paint":     {"win": "mspaint.exe",            "mac": "Preview",          "lin": "gimp"},
            "word":      {"win": "WINWORD.EXE",            "mac": "Microsoft Word",   "lin": "libreoffice --writer"},
            "excel":     {"win": "EXCEL.EXE",              "mac": "Microsoft Excel",  "lin": "libreoffice --calc"},
            "powerpoint":{"win": "POWERPNT.EXE",           "mac": "Microsoft PowerPoint","lin": "libreoffice --impress"},
            "outlook":   {"win": "OUTLOOK.EXE",            "mac": "Microsoft Outlook","lin": "thunderbird"},
            "task manager":{"win": "taskmgr.exe",          "mac": "Activity Monitor", "lin": "htop"},
            "settings":  {"win": "ms-settings:",           "mac": "System Preferences","lin": "gnome-control-center"},
            "whatsapp":  {"win": "WhatsApp.exe",           "mac": "WhatsApp",         "lin": "whatsapp-desktop"},
            "telegram":  {"win": "Telegram.exe",           "mac": "Telegram",         "lin": "telegram-desktop"},
        }
        an_lower = app_name.lower()
        matched = None
        for key, paths in common.items():
            if key in an_lower:
                matched = paths
                break

        try:
            if PLATFORM == "Windows":
                cmd = matched["win"] if matched else app_name
                if cmd.startswith("ms-"):
                    os.startfile(cmd)
                else:
                    # ── Check if already running → focus instead of launching new ──
                    # Strip surrounding quotes (e.g. '"C:\...\brave.exe"' → 'C:\...\brave.exe')
                    # Use ntpath.basename so backslash paths split correctly even on non-Windows
                    import ntpath
                    exe_name = ntpath.basename(cmd.strip('"')).lower()
                    already_running = False
                    try:
                        result = subprocess.run(
                            f'tasklist /FI "IMAGENAME eq {exe_name}" /NH',
                            shell=True, capture_output=True, text=True, timeout=3
                        )
                        already_running = exe_name.lower() in result.stdout.lower()
                    except Exception:
                        pass

                    if already_running:
                        # Focus the existing window using PowerShell
                        focus_ps = (
                            f"Add-Type -AssemblyName Microsoft.VisualBasic; "
                            f"$proc = Get-Process | Where-Object {{$_.MainWindowTitle -ne ''}} | "
                            f"Where-Object {{$_.ProcessName -like '{exe_name.replace('.exe','')}*'}} | "
                            f"Select-Object -First 1; "
                            f"if ($proc) {{ [Microsoft.VisualBasic.Interaction]::AppActivate($proc.Id) }}"
                        )
                        subprocess.run(["powershell", "-Command", focus_ps],
                                       capture_output=True, timeout=5)
                        return ActionResult(success=True, output=f"Focused existing {app_name} window")
                    else:
                        subprocess.Popen(cmd, shell=True)
            elif PLATFORM == "Darwin":
                cmd = matched["mac"] if matched else app_name
                subprocess.Popen(["open", "-a", cmd])
            else:
                cmd = matched["lin"] if matched else app_name
                subprocess.Popen(cmd.split(), shell=False)
            time.sleep(0.8)
            return ActionResult(success=True, output=f"Opened {app_name}")
        except Exception as e:
            return ActionResult(success=False, error=f"Could not open {app_name}: {e}")

    # ── Close Application ─────────────────────────────────────
    elif action == "close_app":
        app_name = params.get("app", "")
        try:
            if PLATFORM == "Windows":
                ok, out = run_cmd(f'taskkill /IM "{app_name}" /F')
            elif PLATFORM == "Darwin":
                ok, out = run_cmd(f'osascript -e \'quit app "{app_name}"\'')
            else:
                ok, out = run_cmd(f'pkill -f "{app_name}"')
            return ActionResult(success=ok, output=out)
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Run Command ───────────────────────────────────────────
    elif action == "run_command":
        cmd     = params.get("command", "")
        timeout = params.get("timeout", 30)
        cwd     = params.get("cwd", None)
        if not cmd:
            return ActionResult(success=False, error="No command provided")
        ok, out = run_cmd(cmd, timeout=timeout, cwd=cwd)
        return ActionResult(success=ok, output=out)

    # ── Run Command in Background ─────────────────────────────
    elif action == "run_background":
        cmd     = params.get("command", "")
        name    = params.get("name", f"proc_{int(time.time())}")
        cwd     = params.get("cwd", None)
        try:
            proc = subprocess.Popen(cmd, shell=True, cwd=cwd,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            _running_procs[name] = proc
            return ActionResult(success=True, output=f"Started background task '{name}' (PID {proc.pid})")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Check Background Process Output ──────────────────────
    elif action == "check_process":
        name = params.get("name", "")
        proc = _running_procs.get(name)
        if not proc:
            return ActionResult(success=False, error=f"No process '{name}'")
        returncode = proc.poll()
        if returncode is None:
            return ActionResult(success=True, output=f"Process '{name}' still running (PID {proc.pid})")
        try:
            out, err = proc.stdout.read().decode()[:2000], proc.stderr.read().decode()[:500]
        except Exception:
            out, err = "", ""
        return ActionResult(success=returncode == 0, output=out, error=err,
                           data={"returncode": returncode})

    # ── Kill Background Process ───────────────────────────────
    elif action == "kill_process":
        name = params.get("name", "")
        proc = _running_procs.get(name)
        if proc:
            proc.terminate()
            del _running_procs[name]
            return ActionResult(success=True, output=f"Killed '{name}'")
        # Try by PID
        pid = params.get("pid")
        if pid and PSUTIL_OK:
            try:
                psutil.Process(int(pid)).terminate()
                return ActionResult(success=True, output=f"Killed PID {pid}")
            except Exception as e:
                return ActionResult(success=False, error=str(e))
        return ActionResult(success=False, error=f"Process '{name}' not found")

    # ── Write / Create File ───────────────────────────────────
    elif action == "write_file":
        path    = params.get("path", "")
        content = params.get("content", "")
        mode    = params.get("mode", "w")  # w=overwrite, a=append
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
            with open(path, mode, encoding="utf-8") as f:
                f.write(content)
            size = os.path.getsize(path)
            return ActionResult(success=True, output=f"Written {size} bytes → {path}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Read File ─────────────────────────────────────────────
    elif action == "read_file":
        path    = params.get("path", "")
        max_len = params.get("max_len", 5000)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read(max_len)
            return ActionResult(success=True, output=content,
                               data={"size": os.path.getsize(path), "path": path})
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Edit File (find & replace) ────────────────────────────
    elif action == "edit_file":
        path    = params.get("path", "")
        find    = params.get("find", "")
        replace = params.get("replace", "")
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            if find not in content:
                return ActionResult(success=False, error=f"Text not found in {path}")
            new_content = content.replace(find, replace, 1)
            with open(path, "w", encoding="utf-8") as f:
                f.write(new_content)
            return ActionResult(success=True, output=f"Edited {path}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Delete File ───────────────────────────────────────────
    elif action == "delete_file":
        path = params.get("path", "")
        try:
            if os.path.isfile(path):
                os.remove(path)
            elif os.path.isdir(path):
                shutil.rmtree(path)
            return ActionResult(success=True, output=f"Deleted {path}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── List Directory ────────────────────────────────────────
    elif action == "list_dir":
        path = params.get("path", ".")
        try:
            items = os.listdir(path)
            details = []
            for item in sorted(items)[:50]:
                full = os.path.join(path, item)
                kind = "dir" if os.path.isdir(full) else "file"
                size = os.path.getsize(full) if kind == "file" else "-"
                details.append(f"{kind:4}  {size:>10}  {item}")
            return ActionResult(success=True, output="\n".join(details))
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Write + Run Code ──────────────────────────────────────
    elif action == "run_code":
        language = params.get("language", "python").lower()
        code     = params.get("code", "")
        timeout  = params.get("timeout", 30)

        ext_map = {"python": "py", "javascript": "js", "bash": "sh",
                   "node": "js", "typescript": "ts"}
        ext = ext_map.get(language, "py")

        with tempfile.NamedTemporaryFile(mode="w", suffix=f".{ext}",
                                         delete=False, encoding="utf-8") as f:
            f.write(code)
            tmp_path = f.name

        try:
            if language in ("python", "py"):
                cmd = f'python "{tmp_path}"'
            elif language in ("javascript", "node", "js"):
                cmd = f'node "{tmp_path}"'
            elif language == "bash":
                cmd = f'bash "{tmp_path}"'
            elif language == "typescript":
                cmd = f'ts-node "{tmp_path}"'
            else:
                cmd = f'python "{tmp_path}"'

            ok, out = run_cmd(cmd, timeout=timeout)
            return ActionResult(success=ok, output=out,
                               data={"file": tmp_path, "language": language})
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    # ── Monitor File for Changes ──────────────────────────────
    elif action == "watch_file":
        path     = params.get("path", "")
        duration = params.get("duration", 5)
        try:
            mtime_before = os.path.getmtime(path)
            time.sleep(duration)
            mtime_after = os.path.getmtime(path)
            changed = mtime_after != mtime_before
            return ActionResult(success=True,
                output=f"File {'CHANGED' if changed else 'unchanged'}: {path}",
                data={"changed": changed})
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Type Text ─────────────────────────────────────────────
    elif action == "type_text":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        text  = params.get("text", "")
        delay = params.get("delay", 0.03)
        try:
            time.sleep(0.4)
            # Use pyperclip for speed when possible
            if PYPERCLIP_OK and len(text) > 20:
                pyperclip.copy(text)
                pyautogui.hotkey("ctrl", "v")
            else:
                pyautogui.typewrite(text, interval=delay)
            return ActionResult(success=True, output=f"Typed: {text[:80]}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Click ─────────────────────────────────────────────────
    elif action == "click":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        x      = params.get("x")
        y      = params.get("y")
        button = params.get("button", "left")
        double = params.get("double", False)
        try:
            if x is not None and y is not None:
                if double:
                    pyautogui.doubleClick(x, y)
                else:
                    pyautogui.click(x, y, button=button)
            else:
                pyautogui.click(button=button)
            return ActionResult(success=True, output=f"Clicked ({x}, {y})")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Right Click ───────────────────────────────────────────
    elif action == "right_click":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        x = params.get("x", 0)
        y = params.get("y", 0)
        try:
            pyautogui.rightClick(x, y)
            return ActionResult(success=True, output=f"Right-clicked ({x}, {y})")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Press Key / Hotkey ────────────────────────────────────
    elif action == "press_key":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        key    = params.get("key", "")
        hotkey = params.get("hotkey", [])
        try:
            if hotkey:
                pyautogui.hotkey(*hotkey)
                return ActionResult(success=True, output=f"Hotkey: {'+'.join(hotkey)}")
            else:
                pyautogui.press(key)
                return ActionResult(success=True, output=f"Pressed: {key}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Fullscreen / Minimize / Restore current window ──────────────────
    # Works for the browser, video players, or any focused app.
    # mode: "toggle" (default, e.g. F11) | "minimize" | "restore"
    elif action == "fullscreen":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        mode = params.get("mode", "toggle").lower()
        try:
            if mode == "minimize":
                if PLATFORM == "Windows":
                    pyautogui.hotkey("win", "down")
                elif PLATFORM == "Darwin":
                    pyautogui.hotkey("command", "m")
                else:
                    pyautogui.hotkey("super", "h")
                return ActionResult(success=True, output="Window minimized")
            elif mode == "restore":
                if PLATFORM == "Windows":
                    pyautogui.hotkey("win", "up")
                else:
                    pyautogui.press("f11")
                return ActionResult(success=True, output="Window restored")
            else:
                # Video players (YouTube etc) typically use 'f'; browser chrome uses F11.
                key = params.get("key", "f11")
                pyautogui.press(key)
                return ActionResult(success=True, output=f"Toggled fullscreen via '{key}'")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    elif action == "minimize_window":
        return laptop_action("fullscreen", {**params, "mode": "minimize"})

    # ── Common edit shortcuts (no vision needed) ─────────────────────────
    # cmd: "select_all" | "copy" | "cut" | "paste" | "undo" | "redo" | "save"
    elif action == "edit_action":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        cmd = params.get("cmd", "").lower().strip()
        KEYMAP = {
            "select_all": ("ctrl", "a"),
            "copy":       ("ctrl", "c"),
            "cut":        ("ctrl", "x"),
            "paste":      ("ctrl", "v"),
            "undo":       ("ctrl", "z"),
            "redo":       ("ctrl", "y"),
            "save":       ("ctrl", "s"),
        }
        if cmd not in KEYMAP:
            return ActionResult(success=False, error=f"Unknown edit_action cmd: {cmd!r}")
        try:
            pyautogui.hotkey(*KEYMAP[cmd])
            return ActionResult(success=True, output=f"edit_action: {cmd}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Window snap / resize (Windows Aero Snap shortcuts) ────────────────
    # cmd: "left" | "right" | "maximize" | "restore" | "close"
    elif action == "window_snap":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        cmd = params.get("cmd", "").lower().strip()
        try:
            if cmd == "left":
                pyautogui.hotkey("win", "left")
            elif cmd == "right":
                pyautogui.hotkey("win", "right")
            elif cmd == "maximize":
                pyautogui.hotkey("win", "up")
            elif cmd == "restore":
                pyautogui.hotkey("win", "down")
            elif cmd == "close":
                pyautogui.hotkey("alt", "f4")
            else:
                return ActionResult(success=False, error=f"Unknown window_snap cmd: {cmd!r}")
            return ActionResult(success=True, output=f"window_snap: {cmd}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── System volume (OS-level, distinct from in-page/player volume) ────
    # cmd: "up" | "down" | "mute" | "set" (with "level" 0-100, Windows only
    # via pycaw if available, else falls back to repeated key presses)
    elif action == "system_volume":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        cmd   = params.get("cmd", "up").lower().strip()
        steps = int(params.get("steps", 2))
        try:
            if cmd == "up":
                for _ in range(steps):
                    pyautogui.press("volumeup")
                return ActionResult(success=True, output=f"System volume up x{steps}")
            elif cmd == "down":
                for _ in range(steps):
                    pyautogui.press("volumedown")
                return ActionResult(success=True, output=f"System volume down x{steps}")
            elif cmd == "mute":
                pyautogui.press("volumemute")
                return ActionResult(success=True, output="System volume muted/unmuted")
            elif cmd == "set":
                level = max(0, min(100, int(params.get("level", 50))))
                try:
                    from ctypes import cast, POINTER
                    from comtypes import CLSCTX_ALL
                    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
                    devices = AudioUtilities.GetSpeakers()
                    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                    volume = cast(interface, POINTER(IAudioEndpointVolume))
                    volume.SetMasterVolumeLevelScalar(level / 100.0, None)
                    return ActionResult(success=True, output=f"System volume set to {level}%")
                except Exception:
                    # Fallback: mute then press up roughly proportional times
                    pyautogui.press("volumemute")
                    pyautogui.press("volumemute")
                    presses = level // 2
                    for _ in range(presses):
                        pyautogui.press("volumeup")
                    return ActionResult(success=True, output=f"System volume approx set to {level}% (fallback)")
            else:
                return ActionResult(success=False, error=f"Unknown system_volume cmd: {cmd!r}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Open an app via Start Menu search (works for any installed app) ──
    elif action == "open_via_search":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        app_name = params.get("app", "").strip()
        if not app_name:
            return ActionResult(success=False, error="'app' required")
        try:
            if PLATFORM == "Windows":
                pyautogui.press("win")
            elif PLATFORM == "Darwin":
                pyautogui.hotkey("command", "space")
            else:
                pyautogui.hotkey("super")
            time.sleep(0.6)
            pyautogui.typewrite(app_name, interval=0.04)
            time.sleep(0.4)
            pyautogui.press("enter")
            time.sleep(1.0)
            return ActionResult(success=True, output=f"Opened via search: {app_name}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Floating Desktop Orb — Wisdom available OUTSIDE the PWA window ───
    # A tiny always-on-top, draggable circular widget that lives on the
    # desktop (over any app/window). Click it to open the Wisdom PWA in
    # the default browser. Drag to reposition (position persists between
    # show/hide via a small JSON file next to this script).
    # cmd: "show" | "hide" | "toggle"
    elif action == "floating_orb":
        cmd = params.get("cmd", "toggle").lower().strip()
        if cmd in ("hide", "toggle") and _FLOATING_ORB["window"] is not None:
            _floating_orb_hide()
            if cmd == "hide":
                return ActionResult(success=True, output="Floating orb hidden")
        if cmd in ("show", "toggle") and _FLOATING_ORB["window"] is None:
            try:
                _floating_orb_show()
                return ActionResult(success=True, output="Floating orb shown")
            except Exception as e:
                return ActionResult(success=False, error=f"Could not start floating orb: {e}")
        return ActionResult(success=True, output=f"Floating orb: {cmd}")

    elif action == "refresh_page":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        try:
            pyautogui.hotkey("ctrl", "r")
            return ActionResult(success=True, output="Refreshed (Ctrl+R)")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Fast media/playback controls (no vision needed) ─────────────────
    # Works on YouTube and most web video/audio players via standard
    # keyboard shortcuts. cmd: "play_pause" | "seek_forward" | "seek_back" |
    #   "volume_up" | "volume_down" | "mute" | "speed_up" | "speed_down" |
    #   "fullscreen" | "next_track" | "prev_track"
    # seconds: for seek_forward/seek_back — each YouTube arrow press = 5s,
    #          'l'/'j' = 10s, so we choose the closest combo automatically.
    elif action == "media_control":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        cmd = params.get("cmd", "").lower().strip()
        seconds = int(params.get("seconds", 5))
        try:
            if cmd == "play_pause":
                pyautogui.press("k")  # YouTube; falls back harmlessly elsewhere
                return ActionResult(success=True, output="Toggled play/pause (k)")

            elif cmd in ("seek_forward", "seek_back"):
                # YouTube: 'j'/'l' = 10s jumps, left/right arrow = 5s jumps
                key10 = "l" if cmd == "seek_forward" else "j"
                key5  = "right" if cmd == "seek_forward" else "left"
                presses_10 = seconds // 10
                remainder  = seconds % 10
                for _ in range(presses_10):
                    pyautogui.press(key10)
                    time.sleep(0.05)
                for _ in range(remainder // 5):
                    pyautogui.press(key5)
                    time.sleep(0.05)
                direction = "forward" if cmd == "seek_forward" else "back"
                return ActionResult(success=True, output=f"Seeked {direction} ~{seconds}s")

            elif cmd == "volume_up":
                pyautogui.press("up")
                return ActionResult(success=True, output="Volume up")
            elif cmd == "volume_down":
                pyautogui.press("down")
                return ActionResult(success=True, output="Volume down")
            elif cmd == "mute":
                pyautogui.press("m")
                return ActionResult(success=True, output="Toggled mute")

            elif cmd == "speed_up":
                pyautogui.hotkey("shift", ".")
                return ActionResult(success=True, output="Increased playback speed")
            elif cmd == "speed_down":
                pyautogui.hotkey("shift", ",")
                return ActionResult(success=True, output="Decreased playback speed")

            elif cmd == "fullscreen":
                pyautogui.press("f")
                return ActionResult(success=True, output="Toggled player fullscreen (f)")

            elif cmd == "next_track":
                pyautogui.hotkey("shift", "n")
                return ActionResult(success=True, output="Next track (Shift+N)")
            elif cmd == "prev_track":
                pyautogui.hotkey("shift", "p")
                return ActionResult(success=True, output="Previous track (Shift+P)")

            elif cmd == "captions_toggle":
                pyautogui.press("c")
                return ActionResult(success=True, output="Toggled captions/subtitles (c)")
            elif cmd == "theater_mode":
                pyautogui.press("t")
                return ActionResult(success=True, output="Toggled theater mode (t)")
            elif cmd == "miniplayer":
                pyautogui.press("i")
                return ActionResult(success=True, output="Toggled miniplayer/PiP (i)")

            elif cmd == "zoom_in":
                pyautogui.hotkey("ctrl", "+")
                return ActionResult(success=True, output="Zoomed in (Ctrl++)")
            elif cmd == "zoom_out":
                pyautogui.hotkey("ctrl", "-")
                return ActionResult(success=True, output="Zoomed out (Ctrl+-)")
            elif cmd == "zoom_reset":
                pyautogui.hotkey("ctrl", "0")
                return ActionResult(success=True, output="Reset zoom (Ctrl+0)")

            elif cmd == "scroll_top":
                pyautogui.press("home")
                return ActionResult(success=True, output="Scrolled to top")
            elif cmd == "scroll_bottom":
                pyautogui.press("end")
                return ActionResult(success=True, output="Scrolled to bottom")

            elif cmd == "find_on_page":
                pyautogui.hotkey("ctrl", "f")
                text = params.get("text", "")
                if text:
                    time.sleep(0.3)
                    pyautogui.typewrite(text, interval=0.03)
                    pyautogui.press("enter")
                return ActionResult(success=True, output=f"Find on page{f': {text}' if text else ''}")

            elif cmd == "screenshot_frame":
                return laptop_action("screenshot", {})

            else:
                return ActionResult(success=False, error=f"Unknown media_control cmd: {cmd!r}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Browser tab/navigation controls (no vision needed) ───────────────
    # cmd: "new_tab" | "close_tab" | "next_tab" | "prev_tab" | "go_back" |
    #      "go_forward" | "reopen_closed_tab" | "duplicate_tab"
    elif action == "browser_nav":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        cmd = params.get("cmd", "").lower().strip()
        try:
            if cmd == "new_tab":
                pyautogui.hotkey("ctrl", "t")
            elif cmd == "close_tab":
                pyautogui.hotkey("ctrl", "w")
            elif cmd == "next_tab":
                pyautogui.hotkey("ctrl", "tab")
            elif cmd == "prev_tab":
                pyautogui.hotkey("ctrl", "shift", "tab")
            elif cmd == "go_back":
                pyautogui.hotkey("alt", "left")
            elif cmd == "go_forward":
                pyautogui.hotkey("alt", "right")
            elif cmd == "reopen_closed_tab":
                pyautogui.hotkey("ctrl", "shift", "t")
            elif cmd == "duplicate_tab":
                pyautogui.hotkey("ctrl", "l")
                time.sleep(0.2)
                pyautogui.hotkey("alt", "enter")
            else:
                return ActionResult(success=False, error=f"Unknown browser_nav cmd: {cmd!r}")
            return ActionResult(success=True, output=f"browser_nav: {cmd}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Switch between open applications/windows (no vision needed) ──────
    # cmd: "next" (alt+tab) | "show_desktop" (win+d) | "task_view" (win+tab)
    elif action == "switch_app":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        cmd = params.get("cmd", "next").lower().strip()
        try:
            if cmd == "next":
                pyautogui.hotkey("alt", "tab")
            elif cmd == "show_desktop":
                pyautogui.hotkey("win", "d")
            elif cmd == "task_view":
                pyautogui.hotkey("win", "tab")
            else:
                return ActionResult(success=False, error=f"Unknown switch_app cmd: {cmd!r}")
            return ActionResult(success=True, output=f"switch_app: {cmd}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Scroll ────────────────────────────────────────────────
    elif action == "scroll":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        raw_amount = params.get("amount", 3)
        direction  = params.get("direction", "down").lower()
        x = params.get("x")
        y = params.get("y")

        # Accept natural-language amounts: "a little", "a bit", "small",
        # "medium", "a lot", "a page", "to the top/bottom", etc.
        WORD_AMOUNTS = {
            "tiny": 1, "little": 2, "a little": 2, "a little bit": 2, "bit": 2,
            "small": 2, "a bit": 2, "slightly": 2,
            "medium": 5, "normal": 5, "some": 5,
            "a lot": 10, "lots": 10, "large": 10, "big": 10, "far": 12,
            "page": 15, "a page": 15, "full page": 15,
        }
        if isinstance(raw_amount, str):
            key = raw_amount.strip().lower()
            if key in ("top",):
                pyautogui.press("home")
                return ActionResult(success=True, output="Scrolled to top")
            if key in ("bottom",):
                pyautogui.press("end")
                return ActionResult(success=True, output="Scrolled to bottom")
            amount = WORD_AMOUNTS.get(key)
            if amount is None:
                try:
                    amount = int(key)
                except ValueError:
                    amount = 3  # default fallback
        else:
            amount = int(raw_amount)

        if direction in ("up",) and amount > 0:
            amount = -amount
        if direction in ("down",) and amount < 0:
            amount = -amount

        try:
            if x and y:
                pyautogui.scroll(amount, x=x, y=y)
            else:
                pyautogui.scroll(amount)
            return ActionResult(success=True, output=f"Scrolled {amount} ({direction})")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Move Mouse ────────────────────────────────────────────
    elif action == "move_mouse":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        x = params.get("x", 0)
        y = params.get("y", 0)
        try:
            pyautogui.moveTo(x, y, duration=0.3)
            return ActionResult(success=True, output=f"Mouse at ({x}, {y})")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Drag ──────────────────────────────────────────────────
    elif action == "drag":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        try:
            pyautogui.moveTo(params["x1"], params["y1"])
            pyautogui.dragTo(params["x2"], params["y2"], duration=0.5, button="left")
            return ActionResult(success=True, output="Dragged")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Triple click (select all text in a field) ─────────────
    elif action == "triple_click":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        try:
            x = params.get("x"); y = params.get("y")
            if x and y:
                pyautogui.click(x, y, clicks=3, interval=0.1)
            else:
                pyautogui.click(clicks=3, interval=0.1)
            return ActionResult(success=True, output="Triple-clicked — text selected")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Hover (move cursor without clicking) ──────────────────
    elif action == "hover":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        try:
            x = params.get("x", 0); y = params.get("y", 0)
            dur = params.get("duration", 0.4)
            pyautogui.moveTo(x, y, duration=dur)
            return ActionResult(success=True, output=f"Hovering at ({x},{y})")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Select text (click+drag from x1,y1 to x2,y2) ─────────
    elif action == "select_text":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        try:
            x1 = params.get("x1"); y1 = params.get("y1")
            x2 = params.get("x2"); y2 = params.get("y2")
            if x1 and y1 and x2 and y2:
                pyautogui.moveTo(x1, y1, duration=0.2)
                pyautogui.dragTo(x2, y2, duration=0.4, button="left")
            else:
                # Select all text in focused element
                pyautogui.hotkey("ctrl", "a")
            return ActionResult(success=True, output="Text selected")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Get current mouse position ────────────────────────────
    elif action == "mouse_position":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        try:
            pos = pyautogui.position()
            return ActionResult(success=True, output=f"Cursor at ({pos.x}, {pos.y})")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Middle click ──────────────────────────────────────────
    elif action == "middle_click":
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")
        try:
            x = params.get("x"); y = params.get("y")
            if x and y:
                pyautogui.click(x, y, button="middle")
            else:
                pyautogui.click(button="middle")
            return ActionResult(success=True, output="Middle-clicked")
        except Exception as e:
            return ActionResult(success=False, error=str(e))



    # ── Screenshot ────────────────────────────────────────────
    elif action == "screenshot":
        b64 = take_screenshot_b64()
        if b64:
            return ActionResult(success=True, output="Screenshot taken", screenshot=b64)
        return ActionResult(success=False, error="Screenshot failed — install Pillow")

    # ── Screenshot Region ─────────────────────────────────────
    elif action == "screenshot_region":
        x1 = params.get("x1", 0)
        y1 = params.get("y1", 0)
        x2 = params.get("x2", 800)
        y2 = params.get("y2", 600)
        try:
            if PIL_OK:
                img = ImageGrab.grab(bbox=(x1, y1, x2, y2))
            elif PYAUTOGUI_OK:
                img = pyautogui.screenshot(region=(x1, y1, x2-x1, y2-y1))
            else:
                return ActionResult(success=False, error="PIL not installed")
            import io
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=80)
            b64 = base64.b64encode(buf.getvalue()).decode()
            return ActionResult(success=True, output="Region screenshot taken", screenshot=b64)
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Read Screen Text (OCR) ────────────────────────────────
    elif action == "read_screen":
        try:
            import pytesseract
            if PIL_OK:
                img = ImageGrab.grab()
            else:
                return ActionResult(success=False, error="PIL not installed")
            text = pytesseract.image_to_string(img)
            return ActionResult(success=True, output=text[:3000])
        except ImportError:
            return ActionResult(success=False, error="pytesseract not installed — pip install pytesseract")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Get/Set Clipboard ─────────────────────────────────────
    elif action == "get_clipboard":
        if not PYPERCLIP_OK:
            return ActionResult(success=False, error="pyperclip not installed")
        try:
            return ActionResult(success=True, output=pyperclip.paste()[:2000])
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    elif action == "set_clipboard":
        if not PYPERCLIP_OK:
            return ActionResult(success=False, error="pyperclip not installed")
        text = params.get("text", "")
        try:
            pyperclip.copy(text)
            return ActionResult(success=True, output="Clipboard set")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Open URL ──────────────────────────────────────────────
    elif action == "open_url":
        url = params.get("url", "")
        try:
            import webbrowser
            webbrowser.open(url)
            return ActionResult(success=True, output=f"Opened: {url}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Web Search (opens browser) ────────────────────────────
    elif action == "search_web":
        query = params.get("query", "").replace(" ", "+")
        engine = params.get("engine", "google")
        urls = {
            "google": f"https://www.google.com/search?q={query}",
            "youtube": f"https://www.youtube.com/results?search_query={query}",
            "github": f"https://github.com/search?q={query}",
        }
        url = urls.get(engine, urls["google"])
        import webbrowser
        webbrowser.open(url)
        return ActionResult(success=True, output=f"Searching: {query}")

    # ── Play Media (YouTube / Spotify) ────────────────────────
    # Opens search results page directly and clicks the first result.
    # Avoids the open_url + type_text + press_key anti-pattern.
    elif action == "play_media":
        query   = params.get("query", "")
        service = params.get("service", "youtube").lower()
        browser = params.get("browser", "").lower().strip()

        if not query:
            return ActionResult(success=False, error="No query provided for play_media")

        q_enc = query.replace(" ", "+").replace("&", "%26")

        # ── Browser-specific URL opener ────────────────────────────────────
        def _brave_win_cmd(url_placeholder: str) -> str:
            import os
            for c in [
                r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
                r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe",
                os.path.expandvars(r"%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Application\brave.exe"),
            ]:
                if os.path.exists(c):
                    return f'"{c}" "{url_placeholder}"'
            return f'start brave "{url_placeholder}"'  # fallback

        _BROWSER_CMDS: dict = {
            "edge":    {"win": 'start msedge "{url}"',         "mac": 'open -a "Microsoft Edge" "{url}"', "lin": 'microsoft-edge "{url}"'},
            "chrome":  {"win": 'start chrome "{url}"',         "mac": 'open -a "Google Chrome" "{url}"',  "lin": 'google-chrome "{url}"'},
            "brave":   {"win": _brave_win_cmd("{url}"),        "mac": 'open -a "Brave Browser" "{url}"',  "lin": 'brave-browser "{url}"'},
            "firefox": {"win": 'start firefox "{url}"',        "mac": 'open -a Firefox "{url}"',          "lin": 'firefox "{url}"'},
        }
        _ALIASES = {
            "microsoft edge":"edge","msedge":"edge","ms edge":"edge",
            "google chrome":"chrome","mozilla firefox":"firefox",
        }

        def _open_in_browser(url: str, bname: str) -> bool:
            bname = _ALIASES.get(bname, bname)
            cmd_map = _BROWSER_CMDS.get(bname)
            if not cmd_map:
                return False
            plat = platform.system().lower()
            key  = "win" if plat == "windows" else ("mac" if plat == "darwin" else "lin")
            cmd  = cmd_map[key].format(url=url)
            try:
                subprocess.Popen(cmd, shell=True)
                return True
            except Exception:
                return False

        if service in ("youtube", "yt"):
            url = f"https://www.youtube.com/results?search_query={q_enc}"

            # Open in the specified browser if given, otherwise default
            if browser and _open_in_browser(url, browser):
                time.sleep(3.5)
            else:
                import webbrowser
                webbrowser.open(url)
                time.sleep(3.5)

            if PYAUTOGUI_OK:
                # Tier 1: vision loop — AI finds and clicks the right element
                vision_result = vision_act_loop(
                    goal      = "click the first video result title or thumbnail on this YouTube search page",
                    max_steps = 4,
                )
                if vision_result.get("success"):
                    return ActionResult(success=True, output=f"▶ Playing on YouTube: {query}")

                # Tier 2: coordinate click — YouTube's first video thumbnail is reliably at
                # ~33% of screen width, ~37% of screen height across common resolutions
                # (1366x768 → 451x284, 1536x864 → 507x320, 1920x1080 → 634x400)
                screen_w, screen_h = pyautogui.size()
                tx = int(screen_w * 0.33)
                ty = int(screen_h * 0.37)
                pyautogui.moveTo(tx, ty, duration=0.2)
                time.sleep(0.15)
                pyautogui.click()
                time.sleep(1.2)
                return ActionResult(success=True, output=f"▶ Playing on YouTube: {query}")

            return ActionResult(success=True, output=f"Opened YouTube search: {query} (install pyautogui for auto-click)")

        elif service == "spotify":
            import webbrowser
            opened = browser and _open_in_browser(f"https://open.spotify.com/search/{q_enc}", browser)
            if not opened:
                try:
                    webbrowser.open(f"spotify:search:{query}")
                    time.sleep(1.5)
                except Exception:
                    webbrowser.open(f"https://open.spotify.com/search/{q_enc}")
            return ActionResult(success=True, output=f"🎵 Opened Spotify: {query}")

        else:
            import webbrowser
            url = f"https://www.youtube.com/results?search_query={q_enc}"
            if not (browser and _open_in_browser(url, browser)):
                webbrowser.open(url)
            return ActionResult(success=True, output=f"Opened search for: {query}")

    # ── System Info ───────────────────────────────────────────
    elif action == "system_info":
        info = {"platform": PLATFORM}
        if PSUTIL_OK:
            mem = psutil.virtual_memory()
            disk = psutil.disk_usage("/")
            bat = psutil.sensors_battery()
            info.update({
                "cpu_percent":    psutil.cpu_percent(interval=0.5),
                "cpu_cores":      psutil.cpu_count(),
                "memory_total_gb": round(mem.total / 1e9, 1),
                "memory_used_pct": mem.percent,
                "disk_total_gb":  round(disk.total / 1e9, 1),
                "disk_used_pct":  disk.percent,
                "battery":        f"{bat.percent:.0f}% {'charging' if bat.power_plugged else 'on battery'}" if bat else "no battery",
                "running_processes": len(psutil.pids()),
            })
        return ActionResult(success=True, output=json.dumps(info, indent=2), data=info)

    # ── List Running Processes ────────────────────────────────
    elif action == "list_processes":
        if not PSUTIL_OK:
            ok, out = run_cmd("tasklist" if PLATFORM == "Windows" else "ps aux")
            return ActionResult(success=ok, output=out)
        procs = []
        for p in psutil.process_iter(["pid", "name", "cpu_percent", "memory_percent"]):
            try:
                procs.append(f"{p.info['pid']:>6}  {p.info['cpu_percent']:>5.1f}%  {p.info['memory_percent']:>5.1f}%  {p.info['name']}")
            except Exception:
                pass
        top = sorted(procs, key=lambda x: float(x.split()[1].rstrip("%")), reverse=True)[:20]
        return ActionResult(success=True, output="PID    CPU%  MEM%  NAME\n" + "\n".join(top))

    # ── Wait ──────────────────────────────────────────────────
    elif action == "wait":
        seconds = params.get("seconds", 1)
        time.sleep(min(seconds, 10))
        return ActionResult(success=True, output=f"Waited {seconds}s")

    # ── Focus Window ──────────────────────────────────────────
    elif action == "focus_window":
        title = params.get("title", "")
        ok = find_window(title)
        return ActionResult(success=ok, output=f"Focused '{title}'" if ok else f"Window '{title}' not found")

    # ── Send Notification ─────────────────────────────────────
    elif action == "notify":
        title   = params.get("title", "WISDOM")
        message = params.get("message", "")
        try:
            if PLATFORM == "Windows":
                run_cmd(f'powershell -Command "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.MessageBox]::Show(\'{message}\', \'{title}\')"')
            elif PLATFORM == "Darwin":
                run_cmd(f'osascript -e \'display notification "{message}" with title "{title}"\'')
            else:
                run_cmd(f'notify-send "{title}" "{message}"')
            return ActionResult(success=True, output=f"Notification sent: {message}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Install Python Package ────────────────────────────────
    elif action == "pip_install":
        package = params.get("package", "")
        ok, out = run_cmd(f'pip install {package}', timeout=60)
        return ActionResult(success=ok, output=out)

    # ── Git Operations ────────────────────────────────────────
    elif action == "git":
        subcmd  = params.get("subcmd", "status")  # status, add, commit, push, pull, clone
        args    = params.get("args", "")
        cwd     = params.get("cwd", ".")
        ok, out = run_cmd(f"git {subcmd} {args}", cwd=cwd, timeout=30)
        return ActionResult(success=ok, output=out)

    # ── Read ZIP / Archive ────────────────────────────────────
    elif action == "read_zip":
        path     = params.get("path", "")
        mode     = params.get("mode", "list")   # list | read | extract
        filename = params.get("filename", "")   # specific file inside zip to read
        dest     = params.get("dest", "")       # extract destination
        max_len  = params.get("max_len", 4000)
        try:
            import zipfile, io
            if not zipfile.is_zipfile(path):
                return ActionResult(success=False, error=f"{path} is not a valid zip file")

            with zipfile.ZipFile(path, "r") as zf:
                members = zf.infolist()

                if mode == "list":
                    lines = []
                    total_size = 0
                    for m in members:
                        kb = m.file_size / 1024
                        lines.append(f"{'DIR ' if m.is_dir() else 'FILE'}  {kb:>8.1f} KB  {m.filename}")
                        total_size += m.file_size
                    summary = (
                        f"Archive: {path}\n"
                        f"Files: {len([m for m in members if not m.is_dir()])}, "
                        f"Dirs: {len([m for m in members if m.is_dir()])}, "
                        f"Total: {total_size/1024:.1f} KB\n\n"
                        + "\n".join(lines[:200])
                    )
                    return ActionResult(success=True, output=summary,
                                       data={"count": len(members),
                                             "files": [m.filename for m in members if not m.is_dir()]})

                elif mode == "read":
                    if not filename:
                        # Auto-read all readable text files up to max_len total
                        readable_exts = {
                            ".py", ".js", ".ts", ".html", ".css", ".json", ".yaml", ".yml",
                            ".md", ".txt", ".sh", ".sql", ".go", ".rs", ".java", ".cpp",
                            ".c", ".rb", ".php", ".xml", ".toml", ".csv", ".env",
                            ".gitignore", ".dockerfile", "dockerfile", "makefile",
                        }
                        parts = []
                        chars_used = 0
                        for m in members:
                            if m.is_dir():
                                continue
                            ext = os.path.splitext(m.filename)[1].lower()
                            if ext not in readable_exts and m.filename.lower() not in readable_exts:
                                continue
                            if m.file_size > 200 * 1024:   # skip files > 200 KB
                                parts.append(f"\n### {m.filename} (skipped — {m.file_size//1024} KB)\n")
                                continue
                            try:
                                raw  = zf.read(m.filename)
                                text = raw.decode("utf-8", errors="replace")
                                remaining = max_len - chars_used
                                if remaining <= 0:
                                    parts.append(f"\n### {m.filename} (truncated — limit reached)\n")
                                    continue
                                snippet = text[:remaining]
                                parts.append(f"\n### {m.filename}\n```\n{snippet}\n```")
                                chars_used += len(snippet)
                            except Exception as e:
                                parts.append(f"\n### {m.filename} (read error: {e})\n")

                        if not parts:
                            return ActionResult(success=False,
                                error="No readable text files found in zip")
                        return ActionResult(success=True, output="".join(parts))

                    else:
                        # Read one specific file
                        names = [m.filename for m in members]
                        match = next((n for n in names if n == filename or n.endswith("/" + filename)), None)
                        if not match:
                            return ActionResult(success=False,
                                error=f"'{filename}' not found in zip. Files: {', '.join(names[:20])}")
                        raw  = zf.read(match)
                        text = raw.decode("utf-8", errors="replace")[:max_len]
                        return ActionResult(success=True, output=text,
                                           data={"filename": match, "size": len(raw)})

                elif mode == "extract":
                    out_dir = dest or os.path.splitext(path)[0]
                    zf.extractall(out_dir)
                    return ActionResult(success=True,
                        output=f"Extracted {len(members)} items to {out_dir}",
                        data={"dest": out_dir, "count": len(members)})

                else:
                    return ActionResult(success=False, error=f"Unknown mode '{mode}'. Use: list | read | extract")

        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Read TAR / GZ archive ─────────────────────────────────
    elif action == "read_tar":
        path     = params.get("path", "")
        mode     = params.get("mode", "list")
        filename = params.get("filename", "")
        dest     = params.get("dest", "")
        max_len  = params.get("max_len", 4000)
        try:
            import tarfile
            with tarfile.open(path, "r:*") as tf:
                members = tf.getmembers()

                if mode == "list":
                    lines = [
                        f"{'DIR ' if m.isdir() else 'FILE'}  {m.size/1024:>8.1f} KB  {m.name}"
                        for m in members
                    ]
                    return ActionResult(success=True,
                        output=f"Archive: {path}\nItems: {len(members)}\n\n" + "\n".join(lines[:200]),
                        data={"count": len(members)})

                elif mode == "read":
                    if filename:
                        member = next((m for m in members if m.name == filename or m.name.endswith("/" + filename)), None)
                        if not member:
                            return ActionResult(success=False, error=f"'{filename}' not found")
                        f = tf.extractfile(member)
                        text = f.read().decode("utf-8", errors="replace")[:max_len] if f else ""
                        return ActionResult(success=True, output=text)
                    else:
                        readable = {".py",".js",".ts",".html",".css",".json",".yaml",".yml",".md",".txt",".sh"}
                        parts = []
                        chars = 0
                        for m in members:
                            if m.isdir() or chars >= max_len: continue
                            ext = os.path.splitext(m.name)[1].lower()
                            if ext not in readable: continue
                            try:
                                f = tf.extractfile(m)
                                if f:
                                    text = f.read().decode("utf-8", errors="replace")
                                    parts.append(f"\n### {m.name}\n```\n{text[:max_len - chars]}\n```")
                                    chars += len(text)
                            except Exception:
                                pass
                        return ActionResult(success=True, output="".join(parts) or "No readable files")

                elif mode == "extract":
                    out_dir = dest or os.path.splitext(os.path.splitext(path)[0])[0]
                    tf.extractall(out_dir)
                    return ActionResult(success=True, output=f"Extracted to {out_dir}")

        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ══════════════════════════════════════════════════════════════
    # SYSTEM CONTROL ACTIONS
    # ══════════════════════════════════════════════════════════════

    # ── Set System Volume ─────────────────────────────
    elif action == "set_volume":
        level = max(0, min(100, int(params.get("level", 50))))
        if PLATFORM == "Windows":
            # ── Approach: run volume-setting code in a dedicated subprocess ──
            # Calling pycaw/comtypes directly in a uvicorn worker thread is unreliable
            # because uvicorn initialises COM in MTA (multi-threaded apartment) while
            # WASAPI requires STA. Spawning a fresh python.exe gets a clean COM state.
            # The child script tries three methods and prints exactly what happened.
            vol_script = f"""\
import sys, ctypes, ctypes.wintypes

def set_via_pycaw(level):
    from ctypes import cast, POINTER
    import comtypes
    comtypes.CoInitialize()          # ensure STA before any COM call
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    d = AudioUtilities.GetSpeakers()
    i = d.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    cast(i, POINTER(IAudioEndpointVolume)).SetMasterVolumeLevelScalar(level / 100.0, None)

def set_via_ctypes(level):
    # Pure ctypes — no pycaw needed, calls WASAPI directly
    import ctypes, ctypes.wintypes, comtypes
    comtypes.CoInitialize()
    from comtypes import CLSCTX_ALL, IUnknown
    from ctypes import HRESULT
    CLSID_MMDeviceEnumerator = comtypes.GUID('{{BCDE0395-E52F-467C-8E3D-C4579291692E}}')
    IID_IMMDeviceEnumerator  = comtypes.GUID('{{A95664D2-9614-4F35-A746-DE8DB63617E6}}')
    IID_IAudioEndpointVolume = comtypes.GUID('{{5CDF2C82-841E-4546-9722-0CF74078229A}}')
    enumerator = comtypes.CoCreateInstance(CLSID_MMDeviceEnumerator, interface=IUnknown, clsctx=CLSCTX_ALL)
    # QueryInterface to IMMDeviceEnumerator, then GetDefaultAudioEndpoint
    # Simpler: use pycaw's AudioUtilities which wraps all this
    raise NotImplementedError  # fall through to pycaw

level = {level}
errors = []

try:
    set_via_pycaw(level)
    print('ok:pycaw')
    sys.exit(0)
except ImportError:
    errors.append('pycaw_missing')
except Exception as e:
    errors.append(f'pycaw:{{e}}')

# Method 2: nircmd
import subprocess, shutil
if shutil.which('nircmd'):
    r = subprocess.run(['nircmd', 'setsysvolume', str(int(level / 100 * 65535))],
                       capture_output=True, timeout=5)
    if r.returncode == 0:
        print('ok:nircmd')
        sys.exit(0)
    errors.append(f'nircmd:{{r.returncode}}')
else:
    errors.append('nircmd_missing')

print('FAILED:' + '|'.join(errors))
sys.exit(1)
"""
            with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False, encoding='utf-8') as tf:
                tf.write(vol_script)
                py_path = tf.name
            try:
                result = subprocess.run(
                    [sys.executable, py_path],
                    capture_output=True, text=True, timeout=15
                )
                out = (result.stdout + result.stderr).strip()
            finally:
                try: os.unlink(py_path)
                except: pass

            if result.returncode == 0 and out.startswith('ok:'):
                return ActionResult(success=True, output=f"Volume set to {level}%")

            # Method 3: PowerShell SoundSettings (Windows 11 — no COM needed)
            ps_ok, ps_out = run_cmd(
                f'powershell -NonInteractive -Command "'
                f'$wsh=New-Object -ComObject WScript.Shell;'
                # Smash volume to 0 then raise it to target
                f'1..50|%{{$wsh.SendKeys([char]174)}};'
                f'1..{int(level/2)}|%{{$wsh.SendKeys([char]175)}}'
                f'"',
                timeout=20
            )
            # WScript keystrokes actually DO work — they're injected into the active
            # user session by PowerShell running under the same token as wisdom_agent.py
            if ps_ok:
                return ActionResult(success=True, output=f"Volume set to ~{level}% (keystroke method)")

            # Nothing worked — tell the truth
            return ActionResult(
                success=False,
                error=(
                    f"All volume methods failed. Details: {out}. "
                    "Run 'pip install pycaw comtypes' then restart wisdom_agent.py."
                )
            )
        elif PLATFORM == "Darwin":
            ok, out = run_cmd(f"osascript -e 'set volume output volume {level}'")
            return ActionResult(success=ok, output=f"Volume set to {level}%" if ok else out)
        else:
            ok, out = run_cmd(f"pactl set-sink-volume @DEFAULT_SINK@ {level}%")
            if not ok: ok, out = run_cmd(f"amixer -D pulse sset Master {level}%")
            return ActionResult(success=ok, output=f"Volume set to {level}%" if ok else out)

    # ── Set Dark / Light Mode / Theme ─────────────────
    elif action == "set_dark_mode":
        mode   = params.get("mode", "dark").lower().strip()
        is_dark = mode in ("dark", "night", "1", "true")
        label  = "dark" if is_dark else "light"
        reg_val = 0 if is_dark else 1  # Windows: 0=dark, 1=light
        if PLATFORM == "Windows":
            cmds = [
                f'reg add "HKCU\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize" /v AppsUseLightTheme /t REG_DWORD /d {reg_val} /f',
                f'reg add "HKCU\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize" /v SystemUsesLightTheme /t REG_DWORD /d {reg_val} /f',
            ]
            ok = True
            for cmd in cmds:
                r, _ = run_cmd(cmd, timeout=8)
                ok = ok and r
            return ActionResult(success=ok, output=f"Switched to {label} mode — takes effect immediately for apps, may need re-login for taskbar")
        elif PLATFORM == "Darwin":
            val = "true" if is_dark else "false"
            ok, out = run_cmd(f'osascript -e \'tell application "System Events" to tell appearance preferences to set dark mode to {val}\'')
            return ActionResult(success=ok, output=f"{label.title()} mode activated" if ok else out)
        else:
            scheme = "prefer-dark" if is_dark else "prefer-light"
            ok, out = run_cmd(f"gsettings set org.gnome.desktop.interface color-scheme '{scheme}'")
            if not ok:
                gtk_theme = "Yaru-dark" if is_dark else "Yaru"
                ok, out = run_cmd(f"gsettings set org.gnome.desktop.interface gtk-theme '{gtk_theme}'")
            return ActionResult(success=ok, output=f"{label.title()} mode set" if ok else out)

    # ── Set App Volume (per-app Volume Mixer) ─────────
    elif action == "set_app_volume":
        """Set volume for a specific app (e.g. brave, chrome, spotify) without touching system volume."""
        app  = params.get("app", "").lower().strip()
        level = max(0, min(100, int(params.get("level", 50))))

        # Map friendly names to process exe names
        _app_exe_map = {
            "brave": ["brave.exe", "brave"],
            "chrome": ["chrome.exe", "google chrome"],
            "edge": ["msedge.exe", "microsoft edge"],
            "firefox": ["firefox.exe", "firefox"],
            "youtube": ["brave.exe", "chrome.exe", "msedge.exe", "firefox.exe"],  # youtube runs in browser
            "spotify": ["spotify.exe", "spotify"],
            "discord": ["discord.exe", "discord"],
            "vlc": ["vlc.exe", "vlc"],
            "zoom": ["zoom.exe", "zoom"],
        }
        target_exes = _app_exe_map.get(app, [app + ".exe", app])

        if PLATFORM == "Windows":
            # Use pycaw for precise per-app volume via Windows Audio Session API
            ps_script = (
                "Add-Type -AssemblyName System.Runtime.InteropServices;\n"
                "$code = @'\nusing System;\nusing System.Runtime.InteropServices;\n"
                "[Guid(\"BCD5BCDC-C321-4D9A-9A45-38B27B6F7F84\"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]\n"
                "public interface IAudioSessionEnumerator { int GetCount(out int count); int GetSession(int index, out IAudioSessionControl session); }\n"
                "[Guid(\"F4B1A599-7266-4319-A8CA-E70ACB11E8CD\"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]\n"
                "public interface IAudioSessionControl { int GetState(out int state); int GetDisplayName(out string name); int SetDisplayName(string name, Guid g); int GetIconPath(out string path); int SetIconPath(string path, Guid g); int GetGroupingParam(out Guid g); int SetGroupingParam(Guid g, Guid h); int RegisterAudioSessionNotification(IntPtr n); int UnregisterAudioSessionNotification(IntPtr n); }\n"
                "'@\n"
                # Much simpler: just use PowerShell + nircmd or direct pycaw via python subprocess
            )
            # Try pycaw (most reliable)
            pycaw_code = (
                f"import sys\n"
                f"try:\n"
                f"    from pycaw.pycaw import AudioUtilities\n"
                f"    from ctypes import cast, POINTER\n"
                f"    from comtypes import CLSCTX_ALL\n"
                f"    from pycaw.pycaw import ISimpleAudioVolume\n"
                f"    sessions = AudioUtilities.GetAllSessions()\n"
                f"    target_exes = {target_exes!r}\n"
                f"    level = {level / 100:.3f}\n"
                f"    found = False\n"
                f"    for session in sessions:\n"
                f"        if session.Process:\n"
                f"            pname = session.Process.name().lower()\n"
                f"            if any(exe.lower() in pname for exe in target_exes):\n"
                f"                vol = session._ctl.QueryInterface(ISimpleAudioVolume)\n"
                f"                vol.SetMasterVolume(level, None)\n"
                f"                found = True\n"
                f"                print(f'Set {{session.Process.name()}} volume to {level}%')\n"
                f"    if not found:\n"
                f"        print('APP_NOT_FOUND')\n"
                f"except ImportError:\n"
                f"    print('PYCAW_MISSING')\n"
                f"except Exception as e:\n"
                f"    print(f'ERROR:{{e}}')\n"
            )
            with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False, encoding='utf-8') as f:
                f.write(pycaw_code); py_path = f.name
            try:
                ok, out = run_cmd(f'python "{py_path}"', timeout=10)
            finally:
                try: os.unlink(py_path)
                except: pass

            if "APP_NOT_FOUND" in out:
                # App not in audio sessions - it might not be playing audio yet
                return ActionResult(success=False,
                    error=f"'{app}' has no active audio session. Make sure it's playing audio first.")
            elif "PYCAW_MISSING" in out:
                # Fallback: nircmd setappvolume if available
                nircmd_ok, nircmd_out = run_cmd(
                    f'nircmd setappvolume "{target_exes[0]}" {level / 100:.2f}', timeout=5)
                if nircmd_ok:
                    return ActionResult(success=True, output=f"Set {app} volume to {level}%")
                return ActionResult(success=False,
                    error=f"pycaw not installed. Run: pip install pycaw comtypes\nThen retry.")
            elif ok and "ERROR:" not in out:
                return ActionResult(success=True, output=f"Set {app} volume to {level}%")
            else:
                return ActionResult(success=False, error=f"Could not set {app} volume: {out}")

        elif PLATFORM == "Darwin":
            # macOS: osascript to set volume of specific app
            app_name_mac = {"brave": "Brave Browser", "chrome": "Google Chrome",
                            "firefox": "Firefox", "spotify": "Spotify",
                            "youtube": "Safari"}.get(app, app.title())
            ok, out = run_cmd(
                f"osascript -e 'tell application \"{app_name_mac}\" to set sound volume to {level}'")
            return ActionResult(success=ok, output=f"Set {app} volume to {level}%" if ok else out)
        else:
            # Linux: pactl per-sink-input volume
            ok, out = run_cmd(
                f"bash -c \"pactl list sink-inputs | grep -A20 '{app}' | grep 'Sink Input' | "
                f"awk '{{print $3}}' | xargs -I{{}} pactl set-sink-input-volume {{}} {level}%\"")
            return ActionResult(success=ok, output=f"Set {app} volume to {level}%" if ok else out)

    # ── Mute / Unmute / Toggle Mute ───────────────────
    elif action in ("mute_volume", "unmute_volume", "toggle_mute"):
        mute = True if action == "mute_volume" else (False if action == "unmute_volume" else None)
        if PLATFORM == "Windows":
            if mute is None:
                ok, out = run_cmd('powershell -c "$wsh=New-Object -ComObject WScript.Shell; $wsh.SendKeys([char]173)"', timeout=5)
            else:
                ok, out = run_cmd(f'nircmd mutesysvolume {"1" if mute else "0"}', timeout=5)
                if not ok:
                    ok, out = run_cmd('powershell -c "$wsh=New-Object -ComObject WScript.Shell; $wsh.SendKeys([char]173)"', timeout=5)
        elif PLATFORM == "Darwin":
            if mute is None: cmd = "osascript -e 'if output muted of (get volume settings) then set volume without output muted else set volume with output muted end if'"
            elif mute: cmd = "osascript -e 'set volume with output muted'"
            else: cmd = "osascript -e 'set volume without output muted'"
            ok, out = run_cmd(cmd)
        else:
            ok, out = run_cmd("pactl set-sink-mute @DEFAULT_SINK@ toggle")
        label = "Muted" if mute else ("Unmuted" if mute is False else "Mute toggled")
        return ActionResult(success=True, output=label)

    # ── Set Screen Brightness ─────────────────────────
    elif action == "set_brightness":
        level = max(0, min(100, int(params.get("level", 70))))
        if PLATFORM == "Windows":
            # Method 1: in-process WMI via Python (same session = works reliably)
            wmi_py = (
                "import sys\n"
                "try:\n"
                "    import wmi\n"
                "    c = wmi.WMI(namespace='wmi')\n"
                "    methods = c.WmiMonitorBrightnessMethods()[0]\n"
                f"    methods.WmiSetBrightness(Brightness={level}, Timeout=1)\n"
                "    print('ok')\n"
                "except ImportError:\n"
                "    print('WMI_MISSING')\n"
                "except Exception as e:\n"
                "    print(f'ERROR:{e}')\n"
            )
            with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False, encoding='utf-8') as tf:
                tf.write(wmi_py); py_path = tf.name
            try:
                ok, out = run_cmd(f'python "{py_path}"', timeout=10)
            finally:
                try: os.unlink(py_path)
                except: pass
            if ok and "ok" in out:
                return ActionResult(success=True, output=f"Brightness set to {level}%")

            # Method 2: PowerShell WMI — correct namespace is root/WMI (not root/wmi)
            ok, out = run_cmd(
                f'powershell -NonInteractive -Command "'
                f'(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods)'
                f'.WmiSetBrightness(1,{level})"',
                timeout=10)
            if ok:
                return ActionResult(success=True, output=f"Brightness set to {level}%")

            # Method 3: try the newer CIM cmdlet path (Windows 11 sometimes needs this)
            ok, out = run_cmd(
                f'powershell -NonInteractive -Command "'
                f'$b=Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods;'
                f'Invoke-CimMethod -InputObject $b -MethodName WmiSetBrightness'
                f' -Arguments @{{Brightness={level};Timeout=1}}"',
                timeout=10)
            if ok:
                return ActionResult(success=True, output=f"Brightness set to {level}%")

            return ActionResult(
                success=False,
                error=(
                    f"Could not set brightness to {level}%. Last error: {out[:200]}. "
                    "This only works on laptop/tablet displays (not external monitors). "
                    "Try: pip install wmi"
                ),
            )
        elif PLATFORM == "Darwin":
            ok, out = run_cmd(f"brightness {level/100:.2f}")
            return ActionResult(success=ok, output=f"Brightness set to {level}%" if ok else out)
        else:
            ok, out = run_cmd(f"brightnessctl set {level}%")
            if not ok: ok, out = run_cmd(f"xrandr --output $(xrandr | grep ' connected' | head -1 | cut -d' ' -f1) --brightness {level/100:.2f}")
            return ActionResult(success=ok, output=f"Brightness set to {level}%" if ok else out)

    # ── Set Wallpaper ─────────────────────────────────
    elif action == "set_wallpaper":
        path = params.get("path", "").strip()
        url  = params.get("url", "").strip()
        if url and not path:
            import urllib.request as _ur
            ext = url.split("?")[0].rsplit(".", 1)[-1] if "." in url else "jpg"
            path = os.path.join(tempfile.gettempdir(), f"wisdom_wallpaper.{ext}")
            try: _ur.urlretrieve(url, path)
            except Exception as e: return ActionResult(success=False, error=f"Download failed: {e}")
        if not path or not os.path.exists(path):
            return ActionResult(success=False, error=f"File not found: {path}")
        abs_path = os.path.abspath(path)
        if PLATFORM == "Windows":
            import ctypes
            ok = ctypes.windll.user32.SystemParametersInfoW(20, 0, abs_path, 3)
            return ActionResult(success=bool(ok), output=f"Wallpaper set" if ok else "Failed to set wallpaper")
        elif PLATFORM == "Darwin":
            ok, out = run_cmd(f'osascript -e \'tell application "Finder" to set desktop picture to POSIX file "{abs_path}"\'')
            return ActionResult(success=ok, output="Wallpaper set" if ok else out)
        else:
            ok, out = run_cmd(f"gsettings set org.gnome.desktop.background picture-uri file://{abs_path}")
            if not ok: ok, out = run_cmd(f"feh --bg-scale {abs_path}")
            return ActionResult(success=ok, output="Wallpaper set" if ok else out)

    # ── Lock Screen ───────────────────────────────────
    elif action == "lock_screen":
        if PLATFORM == "Windows": ok, out = run_cmd("rundll32.exe user32.dll,LockWorkStation", timeout=5)
        elif PLATFORM == "Darwin": ok, out = run_cmd('osascript -e \'tell application "System Events" to keystroke "q" using {control down, command down}\'')
        else:
            ok, out = run_cmd("loginctl lock-session")
            if not ok: ok, out = run_cmd("xdg-screensaver lock")
        return ActionResult(success=True, output="Screen locked")

    # ── Sleep PC ──────────────────────────────────────
    elif action == "sleep_pc":
        if PLATFORM == "Windows": run_cmd("rundll32.exe powrprof.dll,SetSuspendState 0,1,0", timeout=5)
        elif PLATFORM == "Darwin": run_cmd("pmset sleepnow")
        else: run_cmd("systemctl suspend")
        return ActionResult(success=True, output="Putting PC to sleep...")

    # ── Shutdown ──────────────────────────────────────
    elif action == "shutdown":
        delay = int(params.get("delay", 0))
        if PLATFORM == "Windows": ok, out = run_cmd(f"shutdown /s /t {delay}", timeout=5)
        elif PLATFORM == "Darwin": ok, out = run_cmd("sudo shutdown -h now")
        else: ok, out = run_cmd("shutdown -h now")
        return ActionResult(success=True, output=f"Shutting down{'in ' + str(delay) + 's' if delay else ''}...")

    # ── Restart ───────────────────────────────────────
    elif action == "restart":
        delay = int(params.get("delay", 0))
        if PLATFORM == "Windows": ok, out = run_cmd(f"shutdown /r /t {delay}", timeout=5)
        elif PLATFORM == "Darwin": ok, out = run_cmd("sudo shutdown -r now")
        else: ok, out = run_cmd("shutdown -r now")
        return ActionResult(success=True, output="Restarting...")

    # ── Toggle Wi-Fi ──────────────────────────────────
    elif action == "toggle_wifi":
        state = params.get("state", "toggle").lower()
        if PLATFORM == "Windows":
            if state == "off": ok, out = run_cmd('netsh interface set interface "Wi-Fi" disabled', timeout=8)
            elif state == "on": ok, out = run_cmd('netsh interface set interface "Wi-Fi" enabled', timeout=8)
            else:
                _, status = run_cmd('netsh interface show interface "Wi-Fi"')
                if "Disabled" in status: ok, out = run_cmd('netsh interface set interface "Wi-Fi" enabled', timeout=8); state = "on"
                else: ok, out = run_cmd('netsh interface set interface "Wi-Fi" disabled', timeout=8); state = "off"
        elif PLATFORM == "Darwin":
            if state == "off": ok, out = run_cmd("networksetup -setairportpower en0 off")
            elif state == "on": ok, out = run_cmd("networksetup -setairportpower en0 on")
            else:
                _, pw = run_cmd("networksetup -getairportpower en0")
                if "Off" in pw: ok, out = run_cmd("networksetup -setairportpower en0 on"); state = "on"
                else: ok, out = run_cmd("networksetup -setairportpower en0 off"); state = "off"
        else:
            if state == "off": ok, out = run_cmd("nmcli radio wifi off")
            elif state == "on": ok, out = run_cmd("nmcli radio wifi on")
            else:
                _, ws = run_cmd("nmcli radio wifi")
                if "enabled" in ws: ok, out = run_cmd("nmcli radio wifi off"); state = "off"
                else: ok, out = run_cmd("nmcli radio wifi on"); state = "on"
        return ActionResult(success=ok, output=f"Wi-Fi turned {state}" if ok else out)

    # ── Toggle Bluetooth ──────────────────────────────
    elif action == "toggle_bluetooth":
        state = params.get("state", "toggle").lower()
        if PLATFORM == "Windows":
            ps_on  = 'Get-PnpDevice -Class Bluetooth | Enable-PnpDevice -Confirm:$false'
            ps_off = 'Get-PnpDevice -Class Bluetooth | Disable-PnpDevice -Confirm:$false'
            if state == "toggle":
                # Detect current state first, then flip it
                _, bt_status = run_cmd(
                    'powershell -NonInteractive -Command "'
                    'Get-PnpDevice -Class Bluetooth | Select-Object -First 1 -ExpandProperty Status"',
                    timeout=8)
                # Status "OK" means enabled; anything else (e.g. "Error", "Unknown") means disabled
                is_on = "OK" in bt_status
                cmd   = ps_off if is_on else ps_on
                state = "off" if is_on else "on"
            else:
                cmd = ps_on if state == "on" else ps_off
            ok, out = run_cmd(f'powershell -NonInteractive -Command "{cmd}"', timeout=10)
        elif PLATFORM == "Darwin":
            if state == "off": ok, out = run_cmd("blueutil --power 0")
            elif state == "on": ok, out = run_cmd("blueutil --power 1")
            else: ok, out = run_cmd("blueutil --power toggle")
        else:
            if state == "off": ok, out = run_cmd("rfkill block bluetooth")
            elif state == "on": ok, out = run_cmd("rfkill unblock bluetooth")
            else:
                _, bt = run_cmd("rfkill list bluetooth")
                if "yes" in bt.lower(): ok, out = run_cmd("rfkill unblock bluetooth"); state = "on"
                else: ok, out = run_cmd("rfkill block bluetooth"); state = "off"
        return ActionResult(success=ok, output=f"Bluetooth turned {state}" if ok else out)

    # ── Get Network Info ──────────────────────────────
    elif action == "get_network_info":
        info = {}
        if PLATFORM == "Windows":
            _, out = run_cmd("ipconfig"); _, wifi_name = run_cmd("netsh wlan show interfaces")
            info["ipconfig"] = out[:1500]; info["wifi"] = wifi_name[:400]
        else:
            _, out = run_cmd("ifconfig 2>/dev/null || ip addr show"); info["network"] = out[:1500]
        try:
            import urllib.request as _ur
            info["public_ip"] = _ur.urlopen("https://api.ipify.org", timeout=4).read().decode().strip()
        except Exception:
            info["public_ip"] = "unavailable"
        return ActionResult(success=True, output=json.dumps(info, indent=2), data=info)

    # ── Send WhatsApp Message ──────────────────────────
    elif action == "send_whatsapp":
        phone   = str(params.get("phone", "")).strip().replace("+","").replace(" ","").replace("-","")
        message = params.get("message", "").strip()
        if not phone: return ActionResult(success=False, error="'phone' required (e.g. '919876543210')")
        import urllib.parse, webbrowser
        webbrowser.open(f"https://wa.me/{phone}?text={urllib.parse.quote(message)}")
        return ActionResult(success=True, output=f"Opened WhatsApp for {phone}: {message[:80]}")

    # ── Compose Email ─────────────────────────────────
    elif action == "send_email":
        to = params.get("to",""); subject = params.get("subject",""); body = params.get("body","")
        app = params.get("app","default").lower()
        import urllib.parse, webbrowser
        if app == "gmail":
            url = f"https://mail.google.com/mail/?view=cm&to={urllib.parse.quote(to)}&su={urllib.parse.quote(subject)}&body={urllib.parse.quote(body)}"
        elif app == "outlook":
            url = f"https://outlook.live.com/mail/0/deeplink/compose?to={urllib.parse.quote(to)}&subject={urllib.parse.quote(subject)}&body={urllib.parse.quote(body)}"
        else:
            url = f"mailto:{to}?subject={urllib.parse.quote(subject)}&body={urllib.parse.quote(body)}"
        webbrowser.open(url)
        return ActionResult(success=True, output=f"Email compose opened → {to}: {subject}")

    # ── Empty Trash / Recycle Bin ─────────────────────
    elif action == "empty_trash":
        if PLATFORM == "Windows": ok, out = run_cmd('powershell -c "Clear-RecycleBin -Force -ErrorAction SilentlyContinue"', timeout=15)
        elif PLATFORM == "Darwin": ok, out = run_cmd("osascript -e 'tell application \"Finder\" to empty trash'")
        else:
            trash = os.path.expanduser("~/.local/share/Trash")
            ok, out = run_cmd(f'rm -rf "{trash}/files/"* "{trash}/info/"*')
        return ActionResult(success=True, output="Recycle bin / Trash emptied")

    # ── Clear Temp Files ──────────────────────────────
    elif action == "clear_temp":
        if PLATFORM == "Windows":
            run_cmd(f'powershell -c "Remove-Item \'$env:TEMP\\*\' -Recurse -Force -ErrorAction SilentlyContinue"', timeout=20)
            run_cmd(f'powershell -c "Remove-Item \'$env:LOCALAPPDATA\\Temp\\*\' -Recurse -Force -ErrorAction SilentlyContinue"', timeout=20)
        else:
            run_cmd("rm -rf /tmp/*")
        return ActionResult(success=True, output="Temp files cleared")

    # ── Move File / Folder ────────────────────────────
    elif action == "move_file":
        src = params.get("source", params.get("src", ""))
        dest = params.get("dest", params.get("destination", ""))
        if not src or not dest: return ActionResult(success=False, error="'source' and 'dest' required")
        try:
            shutil.move(src, dest)
            return ActionResult(success=True, output=f"Moved: {src} → {dest}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Copy File / Folder ────────────────────────────
    elif action == "copy_file":
        src = params.get("source", params.get("src", ""))
        dest = params.get("dest", params.get("destination", ""))
        if not src or not dest: return ActionResult(success=False, error="'source' and 'dest' required")
        try:
            if os.path.isdir(src): shutil.copytree(src, dest)
            else:
                os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
                shutil.copy2(src, dest)
            return ActionResult(success=True, output=f"Copied: {src} → {dest}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Rename File / Folder ──────────────────────────
    elif action == "rename_file":
        path = params.get("path", ""); new_name = params.get("new_name", "")
        if not path or not new_name: return ActionResult(success=False, error="'path' and 'new_name' required")
        try:
            new_path = os.path.join(os.path.dirname(os.path.abspath(path)), new_name)
            os.rename(path, new_path)
            return ActionResult(success=True, output=f"Renamed → {new_path}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Create Folder ─────────────────────────────────
    elif action == "create_folder":
        path = params.get("path", "")
        if not path: return ActionResult(success=False, error="'path' required")
        try:
            os.makedirs(path, exist_ok=True)
            return ActionResult(success=True, output=f"Folder created: {path}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Create ZIP Archive ────────────────────────────
    elif action == "create_zip":
        import zipfile as _zf
        source = params.get("source", ""); output = params.get("output", "")
        if not source: return ActionResult(success=False, error="'source' required")
        if not output: output = source.rstrip("/\\") + ".zip"
        try:
            source = os.path.abspath(source); output = os.path.abspath(output)
            with _zf.ZipFile(output, 'w', _zf.ZIP_DEFLATED) as zf:
                if os.path.isdir(source):
                    for root, dirs, files in os.walk(source):
                        for file in files:
                            fp = os.path.join(root, file)
                            zf.write(fp, os.path.relpath(fp, os.path.dirname(source)))
                else:
                    zf.write(source, os.path.basename(source))
            size_kb = os.path.getsize(output) / 1024
            return ActionResult(success=True, output=f"Created: {output} ({size_kb:.0f} KB)",
                                data={"path": output, "size_kb": round(size_kb)})
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Open Settings Page ────────────────────────────
    elif action == "open_settings":
        page = params.get("page", "").lower().strip()
        if PLATFORM == "Windows":
            pages = {
                "display":"ms-settings:display", "sound":"ms-settings:sound",
                "volume":"ms-settings:sound", "bluetooth":"ms-settings:bluetooth",
                "wifi":"ms-settings:network-wifi", "network":"ms-settings:network",
                "accounts":"ms-settings:accounts", "privacy":"ms-settings:privacy",
                "update":"ms-settings:windowsupdate", "apps":"ms-settings:appsfeatures",
                "storage":"ms-settings:storagesense", "power":"ms-settings:powersleep",
                "personalize":"ms-settings:personalization",
                "wallpaper":"ms-settings:personalization-background",
                "taskbar":"ms-settings:taskbar", "notifications":"ms-settings:notifications",
                "date":"ms-settings:dateandtime", "language":"ms-settings:regionlanguage",
                "keyboard":"ms-settings:typing", "mouse":"ms-settings:mousetouchpad",
            }
            uri = pages.get(page, "ms-settings:")
            subprocess.Popen(f"start {uri}", shell=True)
        elif PLATFORM == "Darwin":
            run_cmd('open "x-apple.systempreferences:"')
        else:
            run_cmd("gnome-control-center")
        return ActionResult(success=True, output=f"Opened settings: {page or 'main'}")

    # ── Take a Quick Note ─────────────────────────────
    elif action == "take_note":
        content = params.get("content", "")
        file_path = params.get("file", os.path.expanduser("~/Desktop/wisdom_notes.txt"))
        if not content: return ActionResult(success=False, error="'content' required")
        try:
            os.makedirs(os.path.dirname(os.path.abspath(file_path)) or ".", exist_ok=True)
            from datetime import datetime
            with open(file_path, "a", encoding="utf-8") as f:
                f.write(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M')}]\n{content}\n")
            return ActionResult(success=True, output=f"Note saved to {file_path}")
        except Exception as e:
            return ActionResult(success=False, error=str(e))

    # ── Set Timezone ──────────────────────────────────
    elif action == "set_timezone":
        zone = params.get("zone", "")
        if not zone: return ActionResult(success=False, error="'zone' required, e.g. 'Asia/Kolkata'")
        if PLATFORM == "Windows":
            tz_map = {
                "asia/kolkata":"India Standard Time", "america/new_york":"Eastern Standard Time",
                "america/los_angeles":"Pacific Standard Time", "europe/london":"GMT Standard Time",
                "america/chicago":"Central Standard Time", "asia/tokyo":"Tokyo Standard Time",
                "asia/dubai":"Arabian Standard Time", "europe/paris":"W. Europe Standard Time",
            }
            win_tz = tz_map.get(zone.lower(), zone)
            ok, out = run_cmd(f'tzutil /s "{win_tz}"', timeout=8)
        else:
            ok, out = run_cmd(f"timedatectl set-timezone {zone}", timeout=8)
        return ActionResult(success=ok, output=f"Timezone set to {zone}" if ok else out)

    # ── Get Battery Status ────────────────────────────
    elif action == "get_battery":
        if PSUTIL_OK:
            bat = psutil.sensors_battery()
            if bat:
                status = "Charging" if bat.power_plugged else "On battery"
                return ActionResult(success=True, output=f"Battery: {bat.percent:.0f}% — {status}",
                                    data={"percent": bat.percent, "plugged": bat.power_plugged})
        if PLATFORM == "Windows":
            ok, out = run_cmd('powershell -c "(Get-WmiObject Win32_Battery).EstimatedChargeRemaining"')
            return ActionResult(success=ok, output=f"Battery: {out.strip()}%")
        return ActionResult(success=False, error="psutil not installed — pip install psutil")

    # ── Get Disk Space ────────────────────────────────
    elif action == "get_disk_space":
        path = params.get("path", "/" if PLATFORM != "Windows" else "C:\\")
        if PSUTIL_OK:
            d = psutil.disk_usage(path)
            out = (f"Total: {d.total/1e9:.1f} GB  |  "
                   f"Used: {d.used/1e9:.1f} GB ({d.percent:.0f}%)  |  "
                   f"Free: {d.free/1e9:.1f} GB")
            return ActionResult(success=True, output=out, data={"total_gb": round(d.total/1e9,1), "free_gb": round(d.free/1e9,1)})
        ok, out = run_cmd("df -h ." if PLATFORM != "Windows" else "wmic logicaldisk get size,freespace,caption")
        return ActionResult(success=ok, output=out)


    # ── Install App — Microsoft Store (winget) or download from browser ───
    elif action == "install_app":
        app_name    = params.get("app", "").strip()
        method      = params.get("method", "auto").lower()   # auto | store | winget | browser
        store_id    = params.get("store_id", "").strip()     # e.g. "9NBLGGH4NNS1" for Spotify
        download_url= params.get("url", "").strip()          # direct .exe / .msi / .msix URL
        silent      = params.get("silent", True)

        if not app_name:
            return ActionResult(success=False, error="'app' name required")

        if PLATFORM != "Windows":
            # macOS — try brew
            if PLATFORM == "Darwin":
                ok, out = run_cmd(f"brew install --cask {app_name.lower().replace(' ','-')}", timeout=120)
                if not ok:
                    ok, out = run_cmd(f"brew install {app_name.lower().replace(' ','-')}", timeout=120)
                return ActionResult(success=ok, output=out)
            # Linux — try apt then snap
            ok, out = run_cmd(f"sudo apt-get install -y {app_name.lower()}", timeout=120)
            if not ok:
                ok, out = run_cmd(f"sudo snap install {app_name.lower()}", timeout=120)
            return ActionResult(success=ok, output=out)

        # ── Windows install strategies ──────────────────────────────

        # 1. winget (fastest, safest — works for most popular apps)
        if method in ("auto", "winget"):
            # build search term: exact name or store_id
            search_term = store_id if store_id else app_name
            ok, out = run_cmd(
                f'winget install --id "{search_term}" --silent --accept-package-agreements --accept-source-agreements',
                timeout=180,
            )
            if not ok:
                # try by name search if exact ID fails
                ok, out = run_cmd(
                    f'winget install --name "{app_name}" --silent --accept-package-agreements --accept-source-agreements',
                    timeout=180,
                )
            if ok:
                return ActionResult(success=True, output=f"✅ Installed {app_name} via winget")
            if method == "winget":
                return ActionResult(success=False, error=f"winget install failed: {out}")

        # 2. Microsoft Store — open the store page for the app
        if method in ("auto", "store") or store_id:
            if store_id:
                # Direct product page
                subprocess.Popen(f"start ms-windows-store://pdp/?ProductId={store_id}", shell=True)
                time.sleep(2.5)
                # Use vision to click "Get" / "Install" button on the store page
                if PYAUTOGUI_OK:
                    vision_result = vision_act_loop(
                        goal=f"Click the 'Get', 'Install', or 'Open' button on the Microsoft Store page for {app_name}",
                        max_steps=6,
                    )
                    if vision_result.get("success"):
                        return ActionResult(success=True, output=f"✅ Installing {app_name} from Microsoft Store")
                return ActionResult(success=True, output=f"Microsoft Store opened for {app_name} (store ID: {store_id}) — click Get/Install to proceed")
            else:
                # Search in Microsoft Store
                q = app_name.replace(" ", "%20")
                subprocess.Popen(f"start ms-windows-store://search/?query={q}", shell=True)
                time.sleep(2.5)
                if PYAUTOGUI_OK:
                    vision_result = vision_act_loop(
                        goal=f"Find {app_name} in the search results and click on it, then click Get or Install",
                        max_steps=8,
                    )
                    if vision_result.get("success"):
                        return ActionResult(success=True, output=f"✅ Installing {app_name} from Microsoft Store")
                return ActionResult(success=True, output=f"Microsoft Store search opened for '{app_name}' — click Get/Install to proceed")

        # 3. Browser download — download installer and run silently
        if method == "browser" or download_url:
            if not download_url:
                return ActionResult(success=False, error="'url' param required for browser install method")
            import urllib.request as _ur
            ext = download_url.split("?")[0].rsplit(".", 1)[-1].lower()
            tmp_installer = os.path.join(tempfile.gettempdir(), f"wisdom_install_{app_name.replace(' ','_')}.{ext}")
            try:
                _ur.urlretrieve(download_url, tmp_installer)
            except Exception as e:
                return ActionResult(success=False, error=f"Download failed: {e}")

            if ext in ("exe", "msi"):
                flags = "/S /silent /quiet /norestart" if silent else ""
                if ext == "msi":
                    cmd = f'msiexec /i "{tmp_installer}" /qn /norestart'
                else:
                    cmd = f'"{tmp_installer}" {flags}'
                ok, out = run_cmd(cmd, timeout=180)
                return ActionResult(success=ok, output=f"✅ Installed {app_name}" if ok else out)
            elif ext in ("msix", "msixbundle", "appx", "appxbundle"):
                ok, out = run_cmd(
                    f'powershell -c "Add-AppxPackage -Path \"{tmp_installer}\""',
                    timeout=120,
                )
                return ActionResult(success=ok, output=f"✅ Installed {app_name}" if ok else out)
            else:
                # Unknown type — just launch it
                subprocess.Popen(tmp_installer, shell=True)
                return ActionResult(success=True, output=f"Launched installer for {app_name}")

        return ActionResult(success=False, error=f"Could not install {app_name}. Try specifying method='winget', 'store', or 'browser'")

    # ── Browser Task — open a website and do tasks on it via vision ──────
    elif action == "browser_task":
        url       = params.get("url", "").strip()
        goal      = params.get("goal", "").strip()
        browser   = params.get("browser", "").lower().strip()
        max_steps = int(params.get("max_steps", 28))
        wait_secs = float(params.get("wait", 2.5))

        if not url:
            return ActionResult(success=False, error="'url' required (the website to open)")
        if not goal:
            return ActionResult(success=False, error="'goal' required (what to do on the website)")
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed — install it to use browser tasks")

        # Open the URL
        def _brave_path_win() -> str:
            import os
            for c in [
                r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
                r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe",
                os.path.expandvars(r"%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Application\brave.exe"),
            ]:
                if os.path.exists(c):
                    return f'"{c}" "{{url}}"'
            return 'start brave "{url}"'
        _BROWSER_CMDS = {
            "edge":    {"win": 'start msedge "{url}"',         "mac": 'open -a "Microsoft Edge" "{url}"', "lin": 'microsoft-edge "{url}"'},
            "chrome":  {"win": 'start chrome "{url}"',         "mac": 'open -a "Google Chrome" "{url}"',  "lin": 'google-chrome "{url}"'},
            "brave":   {"win": _brave_path_win(),              "mac": 'open -a "Brave Browser" "{url}"',  "lin": 'brave-browser "{url}"'},
            "firefox": {"win": 'start firefox "{url}"',        "mac": 'open -a Firefox "{url}"',          "lin": 'firefox "{url}"'},
        }
        opened = False
        if browser:
            cmd_map = _BROWSER_CMDS.get(browser)
            if cmd_map:
                plat_key = "win" if PLATFORM == "Windows" else ("mac" if PLATFORM == "Darwin" else "lin")
                try:
                    subprocess.Popen(cmd_map[plat_key].format(url=url), shell=True)
                    opened = True
                except Exception:
                    pass
        if not opened:
            import webbrowser
            webbrowser.open(url)

        time.sleep(wait_secs)  # Wait for page to load

        # Use vision loop to accomplish the goal
        _LAST_CONTEXT["kind"], _LAST_CONTEXT["app"] = "browser", browser
        vision_result = vision_act_loop(
            goal=f"On the website {url}: {goal}",
            max_steps=max_steps,
            run_id=params.get("run_id"),
        )

        steps_summary = " → ".join(
            (s.get("action", "?") + (f"({s.get('executed','')})" if s.get("executed") else "")
             + (f" [ERROR: {s['error']}]" if s.get("error") else ""))
            for s in vision_result.get("steps", [])
        )
        if vision_result.get("success"):
            return ActionResult(
                success=True,
                output=f"✅ Done on {url}: {goal}\nSteps: {steps_summary}",
                screenshot=vision_result.get("screenshot"),
            )
        return ActionResult(
            success=False,
            error=f"Could not complete goal on {url} in {max_steps} steps.\nSteps tried: {steps_summary}",
            screenshot=vision_result.get("screenshot"),
        )

    # ── Browser Continue — follow-up command on an ALREADY-OPEN browser ──
    # Use this for things like "now play khairiyat", "next song", "pause it",
    # "go to episode 5" — when a browser/player is already open from a
    # previous browser_task and the user is giving a follow-up instruction.
    # Skips re-opening any URL; brings the browser to focus and runs the
    # vision loop directly on whatever is currently on screen.
    elif action == "browser_continue":
        goal      = params.get("goal", "").strip()
        max_steps = int(params.get("max_steps", 24))
        if not goal:
            return ActionResult(success=False, error="'goal' required")
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")

        # Bring the most likely browser window to front (best-effort)
        for b in ("brave", "chrome", "edge", "firefox"):
            if find_window(b):
                break
        time.sleep(0.5)

        _LAST_CONTEXT["kind"] = "browser"
        vision_result = vision_act_loop(goal=goal, max_steps=max_steps, run_id=params.get("run_id"))

        steps_summary = " → ".join(
            (s.get("action", "?") + (f"({s.get('executed','')})" if s.get("executed") else "")
             + (f" [ERROR: {s['error']}]" if s.get("error") else ""))
            for s in vision_result.get("steps", [])
        )
        if vision_result.get("success"):
            return ActionResult(
                success=True,
                output=f"✅ Done: {goal}\nSteps: {steps_summary}",
                screenshot=vision_result.get("screenshot"),
            )
        return ActionResult(
            success=False,
            error=f"Could not complete: {goal} in {max_steps} steps.\nSteps tried: {steps_summary}",
            screenshot=vision_result.get("screenshot"),
        )

    # ── App Continue — follow-up command in the LAST USED app (non-browser) ─
    # Mirrors browser_continue, but for native apps. Brings the last-used
    # app's window to front (if known) and runs the vision loop on it.
    elif action == "app_continue":
        goal      = params.get("goal", "").strip()
        max_steps = int(params.get("max_steps", 20))
        if not goal:
            return ActionResult(success=False, error="'goal' required")
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed")

        app_name = params.get("app") or _LAST_CONTEXT.get("app")
        if app_name:
            find_window(app_name)
            time.sleep(0.4)

        full_goal = f"In {app_name}: {goal}" if app_name else goal
        _LAST_CONTEXT["kind"], _LAST_CONTEXT["app"] = "app", app_name
        vision_result = vision_act_loop(goal=full_goal, max_steps=max_steps)

        steps_summary = " → ".join(
            (s.get("action", "?") + (f"({s.get('executed','')})" if s.get("executed") else "")
             + (f" [ERROR: {s['error']}]" if s.get("error") else ""))
            for s in vision_result.get("steps", [])
        )
        if vision_result.get("success"):
            return ActionResult(
                success=True,
                output=f"✅ Done in {app_name or 'app'}: {goal}\nSteps: {steps_summary}",
                screenshot=vision_result.get("screenshot"),
            )
        return ActionResult(
            success=False,
            error=f"Could not complete in {app_name or 'app'}: {goal}\nSteps tried: {steps_summary}",
            screenshot=vision_result.get("screenshot"),
        )

    # ── Continue Task — generic follow-up, auto-routes to browser or app ────
    # The orchestrator can call this for ANY follow-up command ("search X",
    # "now do Y", "click that", "next song") without needing to track
    # whether the previous task was a browser_task or app_task — it routes
    # based on _LAST_CONTEXT (set automatically by those actions).
    elif action == "continue_task":
        kind = _LAST_CONTEXT.get("kind")
        if kind == "app":
            return laptop_action("app_continue", params)
        # default to browser if unknown — covers the common case
        return laptop_action("browser_continue", params)

    # ── App Task — do tasks inside any open/running app via vision ────────
    elif action == "app_task":
        app_name  = params.get("app", "").strip()
        goal      = params.get("goal", "").strip()
        max_steps = int(params.get("max_steps", 20))
        launch    = params.get("launch", True)   # open the app first if not running?

        if not goal:
            return ActionResult(success=False, error="'goal' required (what to do in the app)")
        if not PYAUTOGUI_OK:
            return ActionResult(success=False, error="pyautogui not installed — required for app tasks")

        # Optionally open / focus the app first
        if app_name and launch:
            open_result = laptop_action("open_app", {"app": app_name})
            time.sleep(1.5)
            if not open_result.success:
                # Try to focus existing window
                find_window(app_name)
                time.sleep(0.5)

        full_goal = f"In {app_name}: {goal}" if app_name else goal
        _LAST_CONTEXT["kind"], _LAST_CONTEXT["app"] = "app", app_name
        vision_result = vision_act_loop(goal=full_goal, max_steps=max_steps)

        steps_summary = " → ".join(
            (s.get("action", "?") + (f"({s.get('executed','')})" if s.get("executed") else "")
             + (f" [ERROR: {s['error']}]" if s.get("error") else ""))
            for s in vision_result.get("steps", [])
        )
        if vision_result.get("success"):
            return ActionResult(
                success=True,
                output=f"✅ Done in {app_name or 'app'}: {goal}\nSteps: {steps_summary}",
                screenshot=vision_result.get("screenshot"),
            )
        return ActionResult(
            success=False,
            error=f"Could not complete in {app_name or 'app'}: {goal}\nSteps tried: {steps_summary}",
            screenshot=vision_result.get("screenshot"),
        )


    # ══════════════════════════════════════════════════════════════════════
    # COMPLEX AUTONOMOUS TASKS
    # ══════════════════════════════════════════════════════════════════════

    # ── Deploy Project ────────────────────────────────────────────────────
    # Unzips a project, auto-detects type, debug-loops until errors gone, deploys.
    # Params: zip_path, platform (render|vercel|netlify|railway|heroku|auto),
    #         account_token, project_name, check_quality (bool), max_fix_rounds
    elif action == "deploy_project":
        import zipfile, json as _j, re as _re

        zip_path      = params.get("zip_path", "").strip()
        deploy_to     = params.get("platform", "auto").lower()
        token         = params.get("account_token", os.getenv("DEPLOY_TOKEN", "")).strip()
        project_name  = params.get("project_name", "").strip()
        check_quality = params.get("check_quality", True)
        max_rounds    = int(params.get("max_fix_rounds", 5))
        groq_key      = os.getenv("GROQ_API_KEY", "")
        run_id        = params.get("run_id")

        if not zip_path or not os.path.exists(zip_path):
            return ActionResult(success=False, error=f"zip_path not found: {zip_path!r}")

        # ── 1. Unzip ──────────────────────────────────────────────────────
        work_dir = os.path.join(tempfile.gettempdir(), f"wisdom_deploy_{int(time.time())}")
        os.makedirs(work_dir, exist_ok=True)
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(work_dir)
        except Exception as e:
            return ActionResult(success=False, error=f"Failed to unzip: {e}")

        # Unwrap single top-level folder if present
        entries = os.listdir(work_dir)
        if len(entries) == 1 and os.path.isdir(os.path.join(work_dir, entries[0])):
            work_dir = os.path.join(work_dir, entries[0])

        if not project_name:
            project_name = os.path.basename(work_dir).replace("_", "-").lower()

        # ── 2. Detect project type ────────────────────────────────────────
        has = lambda f: os.path.exists(os.path.join(work_dir, f))
        if has("package.json"):
            lang, run_cmd_str, install_cmd = "node", "npm start", "npm install"
        elif has("requirements.txt") or has("setup.py") or has("pyproject.toml"):
            lang, run_cmd_str, install_cmd = "python", "python main.py", "pip install -r requirements.txt"
        elif has("Cargo.toml"):
            lang, run_cmd_str, install_cmd = "rust", "cargo run", "cargo build"
        elif has("go.mod"):
            lang, run_cmd_str, install_cmd = "go", "go run .", "go mod tidy"
        else:
            lang, run_cmd_str, install_cmd = "unknown", "", ""

        log_lines = ProgressLog(f"📦 Project: {project_name} ({lang})", f"📁 Work dir: {work_dir}", run_id=run_id, step="deploy_project")

        # ── 3. Install dependencies ───────────────────────────────────────
        if install_cmd:
            ok, out = run_cmd(install_cmd, timeout=120, cwd=work_dir)
            log_lines.append(f"{'✅' if ok else '⚠️'} Install deps: {out[:200]}")

        def _llm_fix(error_output: str, file_contents: dict) -> dict:
            """Ask Groq to fix errors. Returns {filename: fixed_content, ...}"""
            if not groq_key:
                return {}
            files_snippet = "\n\n".join(
                f"### {fn}\n```\n{content[:1500]}\n```"
                for fn, content in list(file_contents.items())[:8]
            )
            prompt = (
                f"Fix all errors in this {lang} project so it runs and deploys without errors.\n\n"
                f"ERRORS:\n{error_output[:2000]}\n\n"
                f"PROJECT FILES:\n{files_snippet}\n\n"
                "Return ONLY JSON: {\"fixes\": [{\"file\": \"relative/path.ext\", \"content\": \"full fixed content\"}]}\n"
                "Fix every error. Return complete file contents, not diffs."
            )
            try:
                import httpx as _hx
                r = _hx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    json={"model": "llama-3.3-70b-versatile",
                          "messages": [{"role": "user", "content": prompt}],
                          "max_tokens": 4096, "temperature": 0.1},
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    timeout=40,
                )
                r.raise_for_status()
                raw = r.json()["choices"][0]["message"]["content"].strip()
                m = _re.search(r"\{.*\}", raw, _re.DOTALL)
                if m:
                    data = _j.loads(m.group(0))
                    return {fix["file"]: fix["content"] for fix in data.get("fixes", [])}
            except Exception as e:
                log_lines.append(f"⚠️ LLM fix call failed: {e}")
            return {}

        def _collect_source_files() -> dict:
            result = {}
            skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".next"}
            code_exts = {".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".rs", ".java",
                         ".json", ".yaml", ".yml", ".toml", ".txt", ".md", ".env.example",
                         ".html", ".css", ".sh", ".bat"}
            for root, dirs, files in os.walk(work_dir):
                dirs[:] = [d for d in dirs if d not in skip_dirs]
                for fn in files:
                    if any(fn.endswith(ext) for ext in code_exts):
                        full = os.path.join(root, fn)
                        rel  = os.path.relpath(full, work_dir)
                        try:
                            with open(full, encoding="utf-8", errors="ignore") as f:
                                result[rel] = f.read()
                        except Exception:
                            pass
            return result

        # ── 4. Quality check (AI-generated, generic, unprofessional content) ──
        if check_quality and groq_key:
            src = _collect_source_files()
            # Sample a few text/doc files for quality
            quality_files = {k: v for k, v in src.items()
                             if any(k.endswith(e) for e in [".md", ".html", ".txt"])}
            if quality_files:
                q_prompt = (
                    "Review these project files for quality issues: AI-generated filler text, "
                    "placeholder content, generic lorem ipsum, unprofessional wording, or anything "
                    "that looks low-effort or template-like.\n\n"
                    + "\n\n".join(f"### {fn}\n{content[:1000]}" for fn, content in list(quality_files.items())[:4])
                    + "\n\nReturn JSON: {\"issues\": [{\"file\": \"name\", \"problem\": \"description\", "
                    "\"fix\": \"improved content\"}]} or {\"issues\": []} if all good."
                )
                try:
                    import httpx as _hx
                    r = _hx.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        json={"model": "llama-3.3-70b-versatile",
                              "messages": [{"role": "user", "content": q_prompt}],
                              "max_tokens": 2048, "temperature": 0.3},
                        headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                        timeout=30,
                    )
                    r.raise_for_status()
                    raw = r.json()["choices"][0]["message"]["content"].strip()
                    m = _re.search(r"\{.*\}", raw, _re.DOTALL)
                    if m:
                        qdata = _j.loads(m.group(0))
                        for issue in qdata.get("issues", []):
                            fp = os.path.join(work_dir, issue["file"])
                            if os.path.exists(fp) and issue.get("fix"):
                                with open(fp, "w", encoding="utf-8") as f:
                                    f.write(issue["fix"])
                                log_lines.append(f"✨ Quality fix: {issue['file']} — {issue['problem'][:80]}")
                except Exception as e:
                    log_lines.append(f"⚠️ Quality check skipped: {e}")

        # ── 4b. Competitor analysis — find best features, implement missing ones ──
        # Runs whenever check_quality=True (same flag — it's part of quality uplift).
        # Steps: understand project → find competitors → scrape their features →
        #        diff against our project → implement the best missing ones.
        if check_quality and groq_key:
            try:
                import httpx as _hx

                src_snap = _collect_source_files()

                # Step A: Ask LLM to understand what this project IS and name competitors
                understand_prompt = (
                    "Read these project files and answer:\n"
                    "1. What does this project do? (1 sentence)\n"
                    "2. What category is it? (e.g. task manager, e-commerce, blog, chat app, portfolio, etc.)\n"
                    "3. Name 4-6 real competitor websites or apps in the same space — well-known ones.\n\n"
                    "PROJECT FILES:\n"
                    + "\n\n".join(
                        f"### {fn}\n{content[:800]}"
                        for fn, content in list(src_snap.items())[:10]
                    )
                    + "\n\nReturn ONLY JSON:\n"
                    '{"purpose": "...", "category": "...", "competitors": ["site1.com", "site2.com", ...]}'
                )
                ru = _hx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    json={"model": "llama-3.3-70b-versatile",
                          "messages": [{"role": "user", "content": understand_prompt}],
                          "max_tokens": 512, "temperature": 0.2},
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    timeout=20,
                )
                ru.raise_for_status()
                raw_u = ru.json()["choices"][0]["message"]["content"].strip()
                mu = _re.search(r"\{.*\}", raw_u, _re.DOTALL)
                project_meta = _j.loads(mu.group(0)) if mu else {}

                purpose     = project_meta.get("purpose", "unknown project")
                category    = project_meta.get("category", "app")
                competitors = project_meta.get("competitors", [])[:5]

                log_lines.append(f"\n🔍 Competitor analysis — project: {purpose}")
                log_lines.append(f"   Category: {category} | Checking: {', '.join(competitors)}")

                # Step B: Scrape each competitor — extract features from their HTML
                competitor_features: dict[str, list[str]] = {}

                for comp_url in competitors:
                    if not comp_url.startswith("http"):
                        comp_url = "https://" + comp_url
                    try:
                        resp = _hx.get(
                            comp_url,
                            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
                            timeout=8, follow_redirects=True,
                        )
                        html = resp.text[:12000]

                        # Strip tags down to readable text
                        import html as _html_mod
                        text = _re.sub(r"<script[^>]*>.*?</script>", " ", html, flags=_re.DOTALL | _re.IGNORECASE)
                        text = _re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=_re.DOTALL | _re.IGNORECASE)
                        text = _re.sub(r"<[^>]+>", " ", text)
                        text = _html_mod.unescape(text)
                        text = _re.sub(r"\s+", " ", text).strip()[:4000]

                        # Ask LLM to extract key features from the page text
                        feat_prompt = (
                            f"You're analyzing {comp_url} — a {category} product.\n"
                            f"Extract ALL notable features, capabilities, and UX elements from this page text.\n"
                            f"Focus on: core features, unique selling points, UI elements, integrations, and standout design choices.\n\n"
                            f"PAGE TEXT:\n{text}\n\n"
                            'Return ONLY JSON: {"features": ["feature 1", "feature 2", ...]}'
                        )
                        rf = _hx.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            json={"model": "llama-3.1-8b-instant",
                                  "messages": [{"role": "user", "content": feat_prompt}],
                                  "max_tokens": 512, "temperature": 0.1},
                            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                            timeout=15,
                        )
                        rf.raise_for_status()
                        raw_f = rf.json()["choices"][0]["message"]["content"].strip()
                        mf = _re.search(r"\{.*\}", raw_f, _re.DOTALL)
                        if mf:
                            feats = _j.loads(mf.group(0)).get("features", [])
                            competitor_features[comp_url] = feats
                            log_lines.append(f"   ✅ {comp_url}: {len(feats)} features extracted")
                    except Exception as ce:
                        log_lines.append(f"   ⚠️ {comp_url}: scrape failed ({str(ce)[:60]})")

                if not competitor_features:
                    log_lines.append("   ⚠️ No competitor data retrieved — skipping feature uplift")
                else:
                    # Step C: Diff — what features do competitors have that we're missing?
                    all_competitor_features = []
                    for url, feats in competitor_features.items():
                        for f in feats:
                            all_competitor_features.append(f"{f} (from {url})")

                    our_files_summary = "\n".join(
                        f"{fn}: {content[:400]}"
                        for fn, content in list(src_snap.items())[:12]
                    )

                    diff_prompt = (
                        f"Our project: {purpose}\n\n"
                        f"COMPETITOR FEATURES (all combined):\n"
                        + "\n".join(f"• {f}" for f in all_competitor_features[:60])
                        + f"\n\nOUR PROJECT FILES (summary):\n{our_files_summary[:3000]}\n\n"
                        "Which competitor features are genuinely MISSING from our project and worth adding?\n"
                        "Only include features that:\n"
                        "  - Are actually useful and relevant to our project type\n"
                        "  - Don't already exist in some form in our code\n"
                        "  - Can be implemented in code (not business/marketing things)\n"
                        "  - Would meaningfully improve the product\n\n"
                        "Return ONLY JSON:\n"
                        '{"missing_features": [{"feature": "name", "description": "what it does", '
                        '"priority": "high|medium|low", "source": "competitor.com"}]}'
                    )
                    rd = _hx.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        json={"model": "llama-3.3-70b-versatile",
                              "messages": [{"role": "user", "content": diff_prompt}],
                              "max_tokens": 1024, "temperature": 0.2},
                        headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                        timeout=25,
                    )
                    rd.raise_for_status()
                    raw_d = rd.json()["choices"][0]["message"]["content"].strip()
                    md = _re.search(r"\{.*\}", raw_d, _re.DOTALL)
                    missing = []
                    if md:
                        missing = _j.loads(md.group(0)).get("missing_features", [])

                    # Only implement high + medium priority features
                    to_implement = [f for f in missing if f.get("priority") in ("high", "medium")][:6]

                    if not to_implement:
                        log_lines.append("   ✅ No significant missing features — project is competitive")
                    else:
                        log_lines.append(f"\n🚀 Implementing {len(to_implement)} missing competitor features:")
                        for feat in to_implement:
                            log_lines.append(f"   + [{feat['priority'].upper()}] {feat['feature']} (from {feat.get('source','')}): {feat['description'][:80]}")

                        # Step D: Ask LLM to implement all missing features into the project files
                        implement_prompt = (
                            f"You are a senior developer. Add these missing features to this {lang} project.\n\n"
                            f"PROJECT PURPOSE: {purpose}\n\n"
                            f"FEATURES TO ADD:\n"
                            + "\n".join(
                                f"{i+1}. {f['feature']}: {f['description']}"
                                for i, f in enumerate(to_implement)
                            )
                            + f"\n\nCURRENT PROJECT FILES:\n"
                            + "\n\n".join(
                                f"### {fn}\n```\n{content[:2000]}\n```"
                                for fn, content in list(src_snap.items())[:10]
                            )
                            + "\n\nRules:\n"
                            "- Implement every listed feature properly — no stubs, no TODOs\n"
                            "- Integrate naturally into the existing code style and architecture\n"
                            "- Add new files if needed (e.g. new routes, components, models)\n"
                            "- Update existing files to wire in the new features\n"
                            "- Keep all existing functionality working\n\n"
                            "Return ONLY JSON:\n"
                            '{"files": [{"path": "relative/path.ext", "content": "complete file content"}]}'
                        )
                        ri = _hx.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            json={"model": "llama-3.3-70b-versatile",
                                  "messages": [{"role": "user", "content": implement_prompt}],
                                  "max_tokens": 4096, "temperature": 0.2},
                            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                            timeout=60,
                        )
                        ri.raise_for_status()
                        raw_i = ri.json()["choices"][0]["message"]["content"].strip()
                        mi = _re.search(r"\{.*\}", raw_i, _re.DOTALL)
                        if mi:
                            impl_data = _j.loads(mi.group(0))
                            written = 0
                            for file_entry in impl_data.get("files", []):
                                rel_path = file_entry.get("path", "").strip()
                                content  = file_entry.get("content", "").strip()
                                if not rel_path or not content:
                                    continue
                                full_path = os.path.join(work_dir, rel_path)
                                os.makedirs(os.path.dirname(full_path), exist_ok=True)
                                try:
                                    with open(full_path, "w", encoding="utf-8") as fh:
                                        fh.write(content)
                                    written += 1
                                except Exception as we:
                                    log_lines.append(f"   ⚠️ Could not write {rel_path}: {we}")
                            log_lines.append(f"   ✅ {written} file(s) updated with new features")
                            # Reinstall deps in case new features added new packages
                            if install_cmd:
                                run_cmd(install_cmd, timeout=90, cwd=work_dir)
                        else:
                            log_lines.append("   ⚠️ LLM returned no file changes for feature implementation")

            except Exception as comp_err:
                log_lines.append(f"⚠️ Competitor analysis failed: {comp_err}")

        # ── 5. Debug loop — run project, catch errors, fix, repeat ───────
        test_cmd = run_cmd_str
        errors_fixed = 0
        for round_n in range(1, max_rounds + 1):
            if not test_cmd:
                break
            ok, out = run_cmd(f"timeout 15 {test_cmd} 2>&1 || true", timeout=20, cwd=work_dir)
            # Consider success if no traceback / error keywords in output
            error_keywords = ["error", "exception", "traceback", "syntaxerror", "typeerror",
                              "nameerror", "importerror", "modulenotfounderror", "cannot find",
                              "failed to compile", "build failed", "exit code 1"]
            has_errors = any(kw in out.lower() for kw in error_keywords)
            if not has_errors:
                log_lines.append(f"✅ Round {round_n}: No errors — project runs clean")
                break
            log_lines.append(f"🔧 Round {round_n}: Errors detected, asking LLM to fix...")
            src = _collect_source_files()
            fixes = _llm_fix(out, src)
            if not fixes:
                log_lines.append("⚠️ LLM returned no fixes — stopping debug loop")
                break
            for rel_path, content in fixes.items():
                full_path = os.path.join(work_dir, rel_path)
                os.makedirs(os.path.dirname(full_path), exist_ok=True)
                try:
                    with open(full_path, "w", encoding="utf-8") as f:
                        f.write(content)
                    errors_fixed += 1
                except Exception as e:
                    log_lines.append(f"⚠️ Could not write fix for {rel_path}: {e}")
            # Reinstall deps after fix in case requirements changed
            if install_cmd:
                run_cmd(install_cmd, timeout=60, cwd=work_dir)
        else:
            log_lines.append(f"⚠️ Reached max fix rounds ({max_rounds}) — deploying anyway")

        # ── 6. Deploy ─────────────────────────────────────────────────────
        deploy_result = ""
        deploy_ok = False

        # Re-zip fixed project for upload
        fixed_zip = os.path.join(tempfile.gettempdir(), f"{project_name}_fixed.zip")
        with zipfile.ZipFile(fixed_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(work_dir):
                dirs[:] = [d for d in dirs if d not in {".git", "node_modules", "__pycache__", ".venv", "venv"}]
                for fn in files:
                    fp = os.path.join(root, fn)
                    zf.write(fp, os.path.relpath(fp, work_dir))

        if deploy_to in ("render", "auto"):
            # Render Deploy via API
            render_key = token or os.getenv("RENDER_API_KEY", "")
            if render_key:
                try:
                    import httpx as _hx
                    # Trigger deploy on existing service if name matches
                    svcs = _hx.get("https://api.render.com/v1/services?limit=20",
                                   headers={"Authorization": f"Bearer {render_key}"}, timeout=15)
                    svcs.raise_for_status()
                    service_id = None
                    for svc in svcs.json():
                        if project_name.lower() in svc.get("service", {}).get("name", "").lower():
                            service_id = svc["service"]["id"]
                            break
                    if service_id:
                        dr = _hx.post(f"https://api.render.com/v1/services/{service_id}/deploys",
                                      headers={"Authorization": f"Bearer {render_key}",
                                               "Content-Type": "application/json"},
                                      json={}, timeout=15)
                        deploy_ok = dr.status_code in (200, 201)
                        deploy_result = f"Render deploy triggered for service {service_id}" if deploy_ok else f"Render deploy API: {dr.status_code}"
                    else:
                        deploy_result = f"No Render service found matching '{project_name}' — manual deploy needed"
                except Exception as e:
                    deploy_result = f"Render deploy failed: {e}"
            else:
                deploy_result = "No RENDER_API_KEY — set env var or pass account_token param"

        elif deploy_to == "vercel":
            vercel_key = token or os.getenv("VERCEL_TOKEN", "")
            if vercel_key:
                # Vercel deploy via CLI
                ok, out = run_cmd(f"vercel --token {vercel_key} --yes --prod", timeout=120, cwd=work_dir)
                deploy_ok = ok
                deploy_result = out[:400]
            else:
                deploy_result = "No VERCEL_TOKEN — set env var or pass account_token param"

        elif deploy_to == "netlify":
            netlify_key = token or os.getenv("NETLIFY_TOKEN", "")
            if netlify_key:
                ok, out = run_cmd(f"netlify deploy --auth {netlify_key} --prod --dir .", timeout=120, cwd=work_dir)
                deploy_ok = ok
                deploy_result = out[:400]
            else:
                deploy_result = "No NETLIFY_TOKEN — set env var or pass account_token param"

        elif deploy_to == "railway":
            railway_key = token or os.getenv("RAILWAY_TOKEN", "")
            if railway_key:
                ok, out = run_cmd(f"railway up --service {project_name}", timeout=120, cwd=work_dir)
                deploy_ok = ok
                deploy_result = out[:400]
            else:
                deploy_result = "No RAILWAY_TOKEN"

        elif deploy_to == "heroku":
            ok_login, _ = run_cmd(f"heroku auth:token", timeout=10, cwd=work_dir)
            ok, out = run_cmd(f"git init && heroku git:remote -a {project_name} && git add . && git commit -m 'deploy' && git push heroku main", timeout=180, cwd=work_dir)
            deploy_ok = ok
            deploy_result = out[:400]

        log_lines.append(f"\n🚀 Deploy ({deploy_to}): {deploy_result}")
        log_lines.append(f"📝 Fixed zip saved: {fixed_zip}")
        _success = deploy_ok or errors_fixed > 0
        _report_progress(run_id, "✅ deploy_project finished" if _success else "❌ deploy_project failed",
                         step="_final", status="done" if _success else "error")
        summary = "\n".join(log_lines)
        return ActionResult(
            success=_success,
            output=summary,
            data={"errors_fixed": errors_fixed, "fixed_zip": fixed_zip, "deploy_platform": deploy_to}
        )

    # ── Debug and Fix ─────────────────────────────────────────────────────
    # Runs a command/script, catches any error, asks LLM to fix the file, repeats.
    # Params: file_path (or command), language, max_rounds, auto_save
    elif action == "debug_and_fix":
        import re as _re, json as _j

        file_path  = params.get("file_path", "").strip()
        command    = params.get("command", "").strip()
        language   = params.get("language", "python").lower()
        max_rounds = int(params.get("max_rounds", 6))
        auto_save  = params.get("auto_save", True)
        groq_key   = os.getenv("GROQ_API_KEY", "")

        if not file_path and not command:
            return ActionResult(success=False, error="Provide 'file_path' or 'command'")

        # Determine run command
        if not command:
            if language in ("python", "py"):
                command = f'python "{file_path}"'
            elif language in ("javascript", "node", "js"):
                command = f'node "{file_path}"'
            elif language in ("typescript", "ts"):
                command = f'ts-node "{file_path}"'
            elif language in ("bash", "sh"):
                command = f'bash "{file_path}"'
            else:
                command = f'python "{file_path}"'

        cwd = os.path.dirname(file_path) if file_path else None
        log_lines = ProgressLog(f"🔍 Debugging: {command}", run_id=params.get("run_id"), step="debug_and_fix")

        for round_n in range(1, max_rounds + 1):
            ok, out = run_cmd(command, timeout=60, cwd=cwd)
            if ok and not any(kw in out.lower() for kw in ["error", "exception", "traceback", "failed"]):
                log_lines.append(f"✅ Round {round_n}: Runs clean!\n{out[:300]}")
                return ActionResult(success=True, output="\n".join(log_lines))

            log_lines.append(f"🔧 Round {round_n} error:\n{out[:500]}")
            if not groq_key or not file_path:
                log_lines.append("⚠️ No GROQ_API_KEY or file_path — cannot auto-fix")
                break

            # Read current file
            try:
                with open(file_path, encoding="utf-8") as f:
                    current_code = f.read()
            except Exception as e:
                log_lines.append(f"⚠️ Cannot read file: {e}")
                break

            # Ask LLM to fix it
            fix_prompt = (
                f"Fix this {language} code so it runs without errors.\n\n"
                f"ERROR OUTPUT:\n{out[:1500]}\n\n"
                f"CURRENT CODE:\n```{language}\n{current_code[:3000]}\n```\n\n"
                "Return ONLY the complete fixed code — no explanations, no markdown fences, just the code."
            )
            try:
                import httpx as _hx
                r = _hx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    json={"model": "llama-3.3-70b-versatile",
                          "messages": [{"role": "user", "content": fix_prompt}],
                          "max_tokens": 4096, "temperature": 0.1},
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    timeout=40,
                )
                r.raise_for_status()
                fixed_code = r.json()["choices"][0]["message"]["content"].strip()
                # Strip markdown fences if LLM added them anyway
                if fixed_code.startswith("```"):
                    lines = fixed_code.split("\n")
                    fixed_code = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
            except Exception as e:
                log_lines.append(f"⚠️ LLM fix failed: {e}")
                break

            if auto_save:
                try:
                    with open(file_path, "w", encoding="utf-8") as f:
                        f.write(fixed_code)
                    log_lines.append(f"💾 Saved fix for round {round_n}")
                except Exception as e:
                    log_lines.append(f"⚠️ Save failed: {e}")
                    break
        else:
            log_lines.append(f"⚠️ Max rounds ({max_rounds}) reached — last error may remain")

        return ActionResult(success=False, output="\n".join(log_lines),
                            error="Could not fix all errors within max_rounds")

    # ── Review and Humanize ───────────────────────────────────────────────
    # Scans content files in a folder (or a single file) for AI-generated tone,
    # generic writing, filler text — rewrites them to be professional, human, detailed.
    # Params: path (file or folder), file_types, style, save_in_place
    elif action == "review_and_humanize":
        import re as _re

        path          = params.get("path", "").strip()
        file_types    = params.get("file_types", [".md", ".txt", ".html", ".py", ".js"])
        style         = params.get("style", "professional, detailed, human")
        save_in_place = params.get("save_in_place", True)
        groq_key      = os.getenv("GROQ_API_KEY", "")

        if not path or not os.path.exists(path):
            return ActionResult(success=False, error=f"Path not found: {path!r}")
        if not groq_key:
            return ActionResult(success=False, error="GROQ_API_KEY required for humanize action")

        # Collect files
        if os.path.isfile(path):
            files_to_check = [path]
        else:
            files_to_check = []
            for root, _, files in os.walk(path):
                for fn in files:
                    if any(fn.endswith(ext) for ext in file_types):
                        files_to_check.append(os.path.join(root, fn))

        log_lines = ProgressLog(f"🔍 Reviewing {len(files_to_check)} file(s) for quality...", run_id=params.get("run_id"), step="review_and_humanize")
        rewrote = 0
        skipped = 0

        for fp in files_to_check:
            try:
                with open(fp, encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                skipped += 1
                continue

            if len(content.strip()) < 50:  # Skip very small files
                skipped += 1
                continue

            ai_detect_prompt = (
                "Analyze this content. Does it have any of these problems?\n"
                "- AI-generated filler phrases ('it's worth noting', 'delve into', 'in conclusion', 'furthermore')\n"
                "- Generic/placeholder text\n"
                "- Overly formal or robotic tone\n"
                "- Missing detail or depth\n"
                "- Inconsistent voice\n\n"
                f"CONTENT:\n{content[:2000]}\n\n"
                'Return ONLY JSON: {"needs_rewrite": true/false, "issues": ["issue1", "issue2"]}'
            )
            try:
                import httpx as _hx
                r = _hx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    json={"model": "llama-3.1-8b-instant",
                          "messages": [{"role": "user", "content": ai_detect_prompt}],
                          "max_tokens": 256, "temperature": 0.1},
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    timeout=15,
                )
                r.raise_for_status()
                raw = r.json()["choices"][0]["message"]["content"].strip()
                m = _re.search(r"\{.*\}", raw, _re.DOTALL)
                detect_result = {}
                if m:
                    detect_result = __import__("json").loads(m.group(0))
            except Exception:
                skipped += 1
                continue

            if not detect_result.get("needs_rewrite"):
                log_lines.append(f"✅ {os.path.basename(fp)}: looks good")
                continue

            issues = ", ".join(detect_result.get("issues", ["generic tone"]))
            log_lines.append(f"✍️ Rewriting {os.path.basename(fp)} — issues: {issues[:100]}")

            rewrite_prompt = (
                f"Rewrite this content to be {style}.\n"
                "Rules:\n"
                "- Sound like a real skilled human wrote this, not an AI\n"
                "- Remove all filler phrases, placeholder text, generic fluff\n"
                "- Add specific detail, concrete examples, and genuine insight\n"
                "- Keep the same structure and purpose, just make it better\n"
                "- Match the file type (code comments stay as comments, docs stay as docs)\n"
                f"Issues to fix: {issues}\n\n"
                f"ORIGINAL:\n{content[:4000]}\n\n"
                "Return ONLY the rewritten content — no explanation, no preamble."
            )
            try:
                r2 = _hx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    json={"model": "llama-3.3-70b-versatile",
                          "messages": [{"role": "user", "content": rewrite_prompt}],
                          "max_tokens": 4096, "temperature": 0.4},
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    timeout=40,
                )
                r2.raise_for_status()
                rewritten = r2.json()["choices"][0]["message"]["content"].strip()
            except Exception as e:
                log_lines.append(f"⚠️ Rewrite failed for {os.path.basename(fp)}: {e}")
                skipped += 1
                continue

            if save_in_place:
                try:
                    with open(fp, "w", encoding="utf-8") as f:
                        f.write(rewritten)
                    rewrote += 1
                except Exception as e:
                    log_lines.append(f"⚠️ Save failed: {e}")
            else:
                out_fp = fp + ".humanized"
                with open(out_fp, "w", encoding="utf-8") as f:
                    f.write(rewritten)
                rewrote += 1

        log_lines.append(f"\n✨ Done — {rewrote} file(s) rewritten, {skipped} skipped")

        # ── Competitor analysis — triggered when we detected AI/quality issues ──
        # If we had to rewrite anything, the project had quality problems.
        # Now check competitors and implement any standout features we're missing.
        if rewrote > 0 and os.path.isdir(path):
            try:
                import httpx as _hx, json as _j

                # Collect source files for analysis
                src_snap = {}
                skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}
                code_exts = {".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".css",
                             ".go", ".rs", ".java", ".json", ".yaml", ".md", ".txt"}
                for root, dirs, files in os.walk(path):
                    dirs[:] = [d for d in dirs if d not in skip_dirs]
                    for fn in files:
                        if any(fn.endswith(ext) for ext in code_exts):
                            fp2 = os.path.join(root, fn)
                            rel = os.path.relpath(fp2, path)
                            try:
                                with open(fp2, encoding="utf-8", errors="ignore") as fh:
                                    src_snap[rel] = fh.read()
                            except Exception:
                                pass

                # Detect lang from files
                if any(f.endswith(".py") for f in src_snap):
                    detected_lang = "python"
                elif any(f.endswith((".js", ".ts", ".jsx", ".tsx")) for f in src_snap):
                    detected_lang = "javascript/typescript"
                else:
                    detected_lang = "web"

                # Step A: Understand the project and identify competitors
                understand_prompt = (
                    "Read these project files and answer:\n"
                    "1. What does this project do? (1 sentence)\n"
                    "2. What category is it? (e.g. task manager, e-commerce, blog, chat app, portfolio)\n"
                    "3. Name 4-6 real competitor websites or apps in the same space.\n\n"
                    "PROJECT FILES:\n"
                    + "\n\n".join(
                        f"### {fn}\n{content[:600]}"
                        for fn, content in list(src_snap.items())[:10]
                    )
                    + "\n\nReturn ONLY JSON:\n"
                    '{"purpose": "...", "category": "...", "competitors": ["site1.com", "site2.com", ...]}'
                )
                ru = _hx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    json={"model": "llama-3.3-70b-versatile",
                          "messages": [{"role": "user", "content": understand_prompt}],
                          "max_tokens": 512, "temperature": 0.2},
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    timeout=20,
                )
                ru.raise_for_status()
                mu = _re.search(r"\{.*\}", ru.json()["choices"][0]["message"]["content"].strip(), _re.DOTALL)
                project_meta = _j.loads(mu.group(0)) if mu else {}

                purpose     = project_meta.get("purpose", "unknown project")
                category    = project_meta.get("category", "app")
                competitors = project_meta.get("competitors", [])[:5]

                log_lines.append(f"\n🔍 Competitor analysis — {purpose}")
                log_lines.append(f"   Checking: {', '.join(competitors)}")

                # Step B: Scrape competitors
                competitor_features: dict = {}
                for comp_url in competitors:
                    if not comp_url.startswith("http"):
                        comp_url = "https://" + comp_url
                    try:
                        resp = _hx.get(
                            comp_url,
                            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
                            timeout=8, follow_redirects=True,
                        )
                        html = resp.text[:12000]
                        import html as _html_mod
                        text = _re.sub(r"<script[^>]*>.*?</script>", " ", html, flags=_re.DOTALL | _re.IGNORECASE)
                        text = _re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=_re.DOTALL | _re.IGNORECASE)
                        text = _re.sub(r"<[^>]+>", " ", text)
                        text = _html_mod.unescape(text)
                        text = _re.sub(r"\s+", " ", text).strip()[:4000]

                        rf = _hx.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            json={"model": "llama-3.1-8b-instant",
                                  "messages": [{"role": "user", "content":
                                      f"Extract all notable features and capabilities from this {category} product page.\n\n"
                                      f"PAGE TEXT:\n{text}\n\n"
                                      'Return ONLY JSON: {"features": ["feature 1", "feature 2", ...]}'}],
                                  "max_tokens": 512, "temperature": 0.1},
                            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                            timeout=15,
                        )
                        rf.raise_for_status()
                        mf = _re.search(r"\{.*\}", rf.json()["choices"][0]["message"]["content"].strip(), _re.DOTALL)
                        if mf:
                            feats = _j.loads(mf.group(0)).get("features", [])
                            competitor_features[comp_url] = feats
                            log_lines.append(f"   ✅ {comp_url}: {len(feats)} features found")
                    except Exception as ce:
                        log_lines.append(f"   ⚠️ {comp_url}: {str(ce)[:50]}")

                if competitor_features:
                    # Step C: Find what we're missing
                    all_feats = [f"{f} (from {url})" for url, feats in competitor_features.items() for f in feats]
                    diff_prompt = (
                        f"Our project: {purpose}\n\n"
                        "COMPETITOR FEATURES:\n" + "\n".join(f"• {f}" for f in all_feats[:60])
                        + f"\n\nOUR FILES:\n"
                        + "\n".join(f"{fn}: {content[:300]}" for fn, content in list(src_snap.items())[:12])
                        + "\n\nWhich features are genuinely missing and worth implementing?\n"
                        "Only include features that are: relevant, implementable in code, and not already present.\n\n"
                        'Return ONLY JSON: {"missing_features": [{"feature": "name", "description": "what it does", '
                        '"priority": "high|medium|low", "source": "site.com"}]}'
                    )
                    rd = _hx.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        json={"model": "llama-3.3-70b-versatile",
                              "messages": [{"role": "user", "content": diff_prompt}],
                              "max_tokens": 1024, "temperature": 0.2},
                        headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                        timeout=25,
                    )
                    rd.raise_for_status()
                    md_m = _re.search(r"\{.*\}", rd.json()["choices"][0]["message"]["content"].strip(), _re.DOTALL)
                    missing = _j.loads(md_m.group(0)).get("missing_features", []) if md_m else []
                    to_implement = [f for f in missing if f.get("priority") in ("high", "medium")][:6]

                    if to_implement:
                        log_lines.append(f"\n🚀 Adding {len(to_implement)} competitor features:")
                        for feat in to_implement:
                            log_lines.append(f"   + [{feat['priority'].upper()}] {feat['feature']} — {feat['description'][:80]}")

                        impl_prompt = (
                            f"Add these missing features to this {detected_lang} project.\n\n"
                            "FEATURES TO ADD:\n"
                            + "\n".join(f"{i+1}. {f['feature']}: {f['description']}" for i, f in enumerate(to_implement))
                            + "\n\nCURRENT FILES:\n"
                            + "\n\n".join(f"### {fn}\n```\n{content[:1500]}\n```" for fn, content in list(src_snap.items())[:10])
                            + "\n\nReturn ONLY JSON:\n"
                            '{"files": [{"path": "relative/path.ext", "content": "complete file content"}]}'
                        )
                        ri = _hx.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            json={"model": "llama-3.3-70b-versatile",
                                  "messages": [{"role": "user", "content": impl_prompt}],
                                  "max_tokens": 4096, "temperature": 0.2},
                            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                            timeout=60,
                        )
                        ri.raise_for_status()
                        mi = _re.search(r"\{.*\}", ri.json()["choices"][0]["message"]["content"].strip(), _re.DOTALL)
                        if mi:
                            written = 0
                            for fe in _j.loads(mi.group(0)).get("files", []):
                                rel_p = fe.get("path", "").strip()
                                cont  = fe.get("content", "").strip()
                                if rel_p and cont:
                                    fp3 = os.path.join(path, rel_p)
                                    os.makedirs(os.path.dirname(fp3), exist_ok=True)
                                    try:
                                        with open(fp3, "w", encoding="utf-8") as fh:
                                            fh.write(cont)
                                        written += 1
                                    except Exception:
                                        pass
                            log_lines.append(f"   ✅ {written} file(s) updated with competitor features")
                    else:
                        log_lines.append("   ✅ Already competitive — no significant missing features")

            except Exception as comp_err:
                log_lines.append(f"⚠️ Competitor analysis error: {comp_err}")
        return ActionResult(success=True, output="\n".join(log_lines),
                            data={"files_rewritten": rewrote, "files_skipped": skipped})

    # ── Audit Project ─────────────────────────────────────────────────────
    # Full code audit: scans every source file for bugs, security issues, bad practices.
    # Produces a report and optionally auto-fixes.
    # Params: project_path, auto_fix (bool), severity_threshold (low|medium|high)
    elif action == "audit_project":
        import re as _re, json as _j

        project_path = params.get("project_path", "").strip()
        auto_fix     = params.get("auto_fix", False)
        threshold    = params.get("severity_threshold", "medium").lower()
        groq_key     = os.getenv("GROQ_API_KEY", "")

        if not project_path or not os.path.exists(project_path):
            return ActionResult(success=False, error=f"project_path not found: {project_path!r}")
        if not groq_key:
            return ActionResult(success=False, error="GROQ_API_KEY required for audit_project")

        severity_rank = {"low": 1, "medium": 2, "high": 3, "critical": 4}
        threshold_val = severity_rank.get(threshold, 2)

        skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}
        code_exts  = {".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".rs", ".java", ".php", ".rb", ".sh"}

        source_files = []
        for root, dirs, files in os.walk(project_path):
            dirs[:] = [d for d in dirs if d not in skip_dirs]
            for fn in files:
                if any(fn.endswith(ext) for ext in code_exts):
                    source_files.append(os.path.join(root, fn))

        log_lines = ProgressLog(f"🔍 Auditing {len(source_files)} source files in {project_path}", run_id=params.get("run_id"), step="audit_project")
        total_issues = 0
        fixed_files = 0

        import httpx as _hx

        for fp in source_files:
            try:
                with open(fp, encoding="utf-8", errors="ignore") as f:
                    code = f.read()
            except Exception:
                continue
            if len(code.strip()) < 10:
                continue

            rel = os.path.relpath(fp, project_path)
            ext = os.path.splitext(fp)[1].lstrip(".")
            audit_prompt = (
                f"Audit this {ext} file for bugs, security vulnerabilities, and bad practices.\n\n"
                f"FILE: {rel}\n```{ext}\n{code[:3000]}\n```\n\n"
                "Return ONLY JSON:\n"
                '{"issues": [{"line": 5, "severity": "high", "type": "bug|security|style|performance", '
                '"description": "what is wrong", "fix": "corrected line or block"}], '
                '"fixed_content": "complete fixed file if any fixes applied, else null"}'
            )
            try:
                r = _hx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    json={"model": "llama-3.1-8b-instant",
                          "messages": [{"role": "user", "content": audit_prompt}],
                          "max_tokens": 2048, "temperature": 0.1},
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    timeout=25,
                )
                r.raise_for_status()
                raw = r.json()["choices"][0]["message"]["content"].strip()
                m = _re.search(r"\{.*\}", raw, _re.DOTALL)
                if not m:
                    continue
                data = _j.loads(m.group(0))
            except Exception:
                continue

            file_issues = [
                iss for iss in data.get("issues", [])
                if severity_rank.get(iss.get("severity", "low"), 1) >= threshold_val
            ]
            if file_issues:
                total_issues += len(file_issues)
                issues_summary = "; ".join(
                    f"L{iss.get('line','?')} [{iss.get('severity','?')}] {iss.get('description','')[:60]}"
                    for iss in file_issues[:5]
                )
                log_lines.append(f"⚠️ {rel}: {len(file_issues)} issue(s) — {issues_summary}")

                if auto_fix and data.get("fixed_content"):
                    try:
                        with open(fp, "w", encoding="utf-8") as f:
                            f.write(data["fixed_content"])
                        log_lines.append(f"   ✅ Auto-fixed: {rel}")
                        fixed_files += 1
                    except Exception as e:
                        log_lines.append(f"   ⚠️ Fix save failed: {e}")
            else:
                log_lines.append(f"✅ {rel}: clean")

        log_lines.append(
            f"\n📊 Audit complete — {total_issues} issue(s) found across {len(source_files)} files"
            + (f", {fixed_files} auto-fixed" if auto_fix else "")
        )
        return ActionResult(
            success=True,
            output="\n".join(log_lines),
            data={"total_issues": total_issues, "files_audited": len(source_files),
                  "files_fixed": fixed_files}
        )

    # ── Run Until Success ─────────────────────────────────────────────────
    # Retries any shell command up to max_attempts. On failure, optionally asks LLM
    # to suggest a corrected command and retries with that.
    # Params: command, max_attempts, cwd, smart_retry (bool — LLM suggests fix)
    elif action == "run_until_success":
        import re as _re

        command      = params.get("command", "").strip()
        max_attempts = int(params.get("max_attempts", 5))
        cwd          = params.get("cwd", "").strip() or None
        smart_retry  = params.get("smart_retry", True)
        groq_key     = os.getenv("GROQ_API_KEY", "")

        if not command:
            return ActionResult(success=False, error="'command' param required")

        log_lines  = [f"▶️ Run: {command}"]
        current_cmd = command

        for attempt in range(1, max_attempts + 1):
            ok, out = run_cmd(current_cmd, timeout=120, cwd=cwd)
            if ok:
                log_lines.append(f"✅ Attempt {attempt}: succeeded\n{out[:300]}")
                return ActionResult(success=True, output="\n".join(log_lines))

            log_lines.append(f"❌ Attempt {attempt}: {out[:300]}")

            if not smart_retry or not groq_key or attempt == max_attempts:
                continue

            # Ask LLM to suggest a fixed command
            fix_prompt = (
                f"This shell command failed. Suggest a corrected command.\n\n"
                f"COMMAND: {current_cmd}\n"
                f"ERROR: {out[:800]}\n"
                f"PLATFORM: {PLATFORM}\n\n"
                'Return ONLY JSON: {"fixed_command": "the corrected command", "reason": "what was wrong"}'
            )
            try:
                import httpx as _hx
                r = _hx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    json={"model": "llama-3.1-8b-instant",
                          "messages": [{"role": "user", "content": fix_prompt}],
                          "max_tokens": 256, "temperature": 0.1},
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    timeout=15,
                )
                r.raise_for_status()
                raw = r.json()["choices"][0]["message"]["content"].strip()
                m = _re.search(r"\{.*\}", raw, _re.DOTALL)
                if m:
                    fix_data = __import__("json").loads(m.group(0))
                    new_cmd  = fix_data.get("fixed_command", "").strip()
                    reason   = fix_data.get("reason", "")
                    if new_cmd and new_cmd != current_cmd:
                        log_lines.append(f"🔧 LLM fix ({reason[:80]}): {new_cmd}")
                        current_cmd = new_cmd
            except Exception as e:
                log_lines.append(f"⚠️ LLM suggestion failed: {e}")

        return ActionResult(success=False, output="\n".join(log_lines),
                            error=f"Command failed after {max_attempts} attempts")

    # ── Build From Source (Stage 0 — Acquisition, any source) ─────────────
    # Resolves a project from ANY source — local zip, local folder, GitHub URL,
    # generic download URL, or "find it for me" search in common folders —
    # then hands off to the existing deploy_project pipeline (install → debug
    # loop → quality pass → competitor analysis → deploy).
    # Params: source, platform, project_name, account_token, check_quality,
    #         max_fix_rounds, search_hint
    elif action == "build_from_source":
        import zipfile as _zf

        source       = params.get("source", "").strip()
        search_hint  = params.get("search_hint", "").strip()
        run_id       = params.get("run_id")
        log_lines    = ProgressLog(run_id=run_id, step="build_from_source")

        if not source and not search_hint:
            return ActionResult(success=False, error="Provide 'source' (path/URL) or 'search_hint'")

        resolved_dir  = None   # folder containing the project (if not already a zip)
        resolved_zip  = None   # path to a zip we can pass straight to deploy_project

        try:
            # ── Case 1: GitHub (or generic git) URL ────────────────────────
            if source.startswith("http") and (".git" in source or "github.com" in source):
                clone_dir = os.path.join(tempfile.gettempdir(), f"wisdom_clone_{int(time.time())}")
                ok, out = run_cmd(f'git clone --depth 1 "{source}" "{clone_dir}"', timeout=120)
                if not ok:
                    return ActionResult(success=False, error=f"git clone failed: {out[:300]}")
                log_lines.append(f"📥 Cloned {source} → {clone_dir}")
                resolved_dir = clone_dir

            # ── Case 2: Generic URL (zip / tar / direct download) ──────────
            elif source.startswith("http"):
                import httpx as _hx
                fname = source.split("/")[-1] or f"download_{int(time.time())}"
                dl_path = os.path.join(tempfile.gettempdir(), fname)
                r = _hx.get(source, follow_redirects=True, timeout=60)
                r.raise_for_status()
                with open(dl_path, "wb") as f:
                    f.write(r.content)
                log_lines.append(f"📥 Downloaded {source} → {dl_path}")
                if dl_path.lower().endswith((".zip",)):
                    resolved_zip = dl_path
                else:
                    return ActionResult(success=False,
                        error=f"Downloaded file is not a .zip ({dl_path}) — extend handler for this archive type")

            # ── Case 3: Explicit local path given ──────────────────────────
            elif source:
                if not os.path.exists(source):
                    return ActionResult(success=False, error=f"Path not found: {source!r}")
                if os.path.isdir(source):
                    resolved_dir = source
                    log_lines.append(f"📁 Using existing folder: {source}")
                elif source.lower().endswith((".zip",)):
                    resolved_zip = source
                    log_lines.append(f"📦 Using existing zip: {source}")
                elif source.lower().endswith((".tar", ".tar.gz", ".tgz")):
                    extract_to = os.path.join(tempfile.gettempdir(), f"wisdom_extract_{int(time.time())}")
                    os.makedirs(extract_to, exist_ok=True)
                    ok, out = run_cmd(f'tar -xf "{source}" -C "{extract_to}"', timeout=60)
                    if not ok:
                        return ActionResult(success=False, error=f"tar extract failed: {out[:300]}")
                    resolved_dir = extract_to
                    log_lines.append(f"📦 Extracted {source} → {extract_to}")
                else:
                    return ActionResult(success=False,
                        error=f"Unsupported source type: {source!r} (expected folder, .zip, .tar, or URL)")

            # ── Case 4: "Find it for me" — search common folders ───────────
            else:
                search_dirs = [
                    os.path.join(os.path.expanduser("~"), "Downloads"),
                    os.path.join(os.path.expanduser("~"), "Desktop"),
                    os.path.join(os.path.expanduser("~"), "Documents"),
                ]
                hint_words = [w.lower() for w in _re.findall(r"\w+", search_hint) if len(w) > 2]
                candidates = []
                for d in search_dirs:
                    if not os.path.isdir(d):
                        continue
                    for fn in os.listdir(d):
                        full = os.path.join(d, fn)
                        if not os.path.isfile(full):
                            continue
                        if not fn.lower().endswith((".zip", ".tar.gz", ".tgz")):
                            continue
                        name_l = fn.lower()
                        score = sum(1 for w in hint_words if w in name_l)
                        try:
                            mtime = os.path.getmtime(full)
                        except Exception:
                            mtime = 0
                        candidates.append((score, mtime, full))

                if not candidates:
                    return ActionResult(success=False,
                        error="No matching archives found in Downloads/Desktop/Documents")

                # Best match: highest hint-word score, then most recent
                candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
                top_score = candidates[0][0]
                top_matches = [c for c in candidates if c[0] == top_score][:5]

                if len(top_matches) > 1 and top_score == 0:
                    # No hint matched anything specific — show recent options instead of guessing
                    options = "\n".join(f"  - {os.path.basename(c[2])} ({c[2]})" for c in top_matches)
                    return ActionResult(success=False,
                        error=f"Multiple recent archives found, none clearly matching '{search_hint}'. "
                              f"Please specify one:\n{options}")

                chosen = top_matches[0][2]
                resolved_zip = chosen
                log_lines.append(f"🔎 Found matching archive: {chosen}")

            # ── If we have a folder (not a zip yet), zip it for deploy_project ──
            if resolved_dir and not resolved_zip:
                project_name_hint = params.get("project_name", "").strip() or os.path.basename(
                    resolved_dir.rstrip("/\\")
                ) or "project"
                resolved_zip = os.path.join(
                    tempfile.gettempdir(), f"{project_name_hint}_{int(time.time())}.zip"
                )
                skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".next"}
                with _zf.ZipFile(resolved_zip, "w", _zf.ZIP_DEFLATED) as zf:
                    for root, dirs, files in os.walk(resolved_dir):
                        dirs[:] = [d for d in dirs if d not in skip_dirs]
                        for fn in files:
                            fp = os.path.join(root, fn)
                            zf.write(fp, os.path.relpath(fp, resolved_dir))
                log_lines.append(f"🗜️ Packaged for pipeline: {resolved_zip}")

        except Exception as e:
            return ActionResult(success=False, error=f"Acquisition failed: {e}",
                                output="\n".join(log_lines))

        # ── Hand off to the existing build/debug/quality/deploy pipeline ───
        pipeline_params = dict(params)
        pipeline_params["zip_path"] = resolved_zip
        pipeline_params.pop("source", None)
        pipeline_params.pop("search_hint", None)

        result = laptop_action("deploy_project", pipeline_params)
        result.output = "\n".join(log_lines) + "\n\n" + (result.output or "")
        _report_progress(run_id, "✅ Build finished" if result.success else f"❌ Build failed: {result.error}",
                         step="_final", status="done" if result.success else "error")
        return result

    # ── Unknown ───────────────────────────────────────────────
    else:
        return ActionResult(success=False, error=f"Unknown action: {action}")


# ══════════════════════════════════════════════════════════════
# PHONE ACTIONS (via ADB)
# ══════════════════════════════════════════════════════════════

def adb(cmd: list, timeout: int = 15) -> tuple:
    try:
        result = subprocess.run([ADB_PATH] + cmd, capture_output=True,
                                text=True, timeout=timeout)
        return result.returncode == 0, (result.stdout + result.stderr).strip()
    except Exception as e:
        return False, str(e)


def phone_action(action: str, params: dict) -> ActionResult:
    ok, out = adb(["devices"])
    if "device" not in out:
        return ActionResult(success=False,
            error="Phone not connected. Enable wireless debugging and run: adb connect <phone-ip>:5555")

    packages = {
        "youtube": "com.google.android.youtube", "whatsapp": "com.whatsapp",
        "instagram": "com.instagram.android", "chrome": "com.android.chrome",
        "settings": "com.android.settings", "camera": "com.android.camera2",
        "spotify": "com.spotify.music", "maps": "com.google.android.apps.maps",
        "gmail": "com.google.android.gm", "photos": "com.google.android.apps.photos",
        "calculator": "com.android.calculator2", "clock": "com.android.deskclock",
        "messages": "com.google.android.apps.messaging", "phone": "com.android.dialer",
        "play": "com.android.vending", "twitter": "com.twitter.android",
        "telegram": "org.telegram.messenger", "netflix": "com.netflix.mediaclient",
        "facebook": "com.facebook.katana", "tiktok": "com.zhiliaoapp.musically",
        "files": "com.google.android.apps.nbu.files", "contacts": "com.android.contacts",
    }
    keycodes = {
        "home": "KEYCODE_HOME", "back": "KEYCODE_BACK",
        "volume_up": "KEYCODE_VOLUME_UP", "volume_down": "KEYCODE_VOLUME_DOWN",
        "power": "KEYCODE_POWER", "enter": "KEYCODE_ENTER",
        "recent": "KEYCODE_APP_SWITCH", "menu": "KEYCODE_MENU",
        "brightness_up": "KEYCODE_BRIGHTNESS_UP", "brightness_down": "KEYCODE_BRIGHTNESS_DOWN",
    }

    if action == "open_app":
        app_name = params.get("app", "").lower()
        package  = packages.get(app_name, params.get("package", app_name))
        ok, out  = adb(["shell", "monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1"])
        return ActionResult(success=ok, output=f"Opened {app_name}" if ok else "", error=out if not ok else "")

    elif action == "close_app":
        app_name = params.get("app", "").lower()
        package  = packages.get(app_name, app_name)
        ok, out  = adb(["shell", "am", "force-stop", package])
        return ActionResult(success=ok, output=f"Closed {app_name}" if ok else "", error=out if not ok else "")

    elif action == "tap":
        ok, out = adb(["shell", "input", "tap", str(params.get("x", 500)), str(params.get("y", 500))])
        return ActionResult(success=ok, output="Tapped" if ok else "", error=out if not ok else "")

    elif action == "long_press":
        x = params.get("x", 500); y = params.get("y", 500); dur = params.get("duration", 1000)
        ok, out = adb(["shell", "input", "swipe", str(x), str(y), str(x), str(y), str(dur)])
        return ActionResult(success=ok, output="Long pressed" if ok else "", error=out if not ok else "")

    elif action == "swipe":
        ok, out = adb(["shell", "input", "swipe",
            str(params.get("x1", 500)), str(params.get("y1", 800)),
            str(params.get("x2", 500)), str(params.get("y2", 200)),
            str(params.get("duration", 300))])
        return ActionResult(success=ok, output="Swiped" if ok else "", error=out if not ok else "")

    elif action == "type_text":
        text = params.get("text", "").replace(" ", "%s").replace("'", "\\'")
        ok, out = adb(["shell", "input", "text", text])
        return ActionResult(success=ok, output="Typed on phone" if ok else "", error=out if not ok else "")

    elif action == "press_key":
        key     = params.get("key", "")
        keycode = keycodes.get(key.lower(), key.upper())
        ok, out = adb(["shell", "input", "keyevent", keycode])
        return ActionResult(success=ok, output=f"Pressed {key}" if ok else "", error=out if not ok else "")

    elif action == "screenshot":
        ok, _ = adb(["shell", "screencap", "-p", "/sdcard/wisdom_shot.png"])
        if ok:
            ok2, _ = adb(["pull", "/sdcard/wisdom_shot.png", "/tmp/wisdom_shot.png"])
            if ok2:
                with open("/tmp/wisdom_shot.png", "rb") as f:
                    b64 = base64.b64encode(f.read()).decode()
                return ActionResult(success=True, output="Phone screenshot taken", screenshot=b64)
        return ActionResult(success=False, error="Screenshot failed")

    elif action == "get_screen_text":
        ok, _ = adb(["shell", "uiautomator", "dump", "/sdcard/wisdom_ui.xml"])
        if ok:
            ok2, _ = adb(["pull", "/sdcard/wisdom_ui.xml", "/tmp/wisdom_ui.xml"])
            if ok2:
                try:
                    import xml.etree.ElementTree as ET
                    tree  = ET.parse("/tmp/wisdom_ui.xml")
                    texts = [n.get("text", "") for n in tree.iter() if n.get("text")]
                    return ActionResult(success=True, output="\n".join(t for t in texts if t)[:2000])
                except Exception:
                    pass
        return ActionResult(success=False, error="UI dump failed")

    elif action == "run_shell":
        cmd     = params.get("command", "")
        ok, out = adb(["shell", cmd])
        return ActionResult(success=ok, output=out)

    elif action == "push_file":
        local_path  = params.get("local", "")
        remote_path = params.get("remote", "/sdcard/")
        ok, out     = adb(["push", local_path, remote_path])
        return ActionResult(success=ok, output=out)

    elif action == "pull_file":
        remote_path = params.get("remote", "")
        local_path  = params.get("local", "/tmp/wisdom_pull")
        ok, out     = adb(["pull", remote_path, local_path])
        return ActionResult(success=ok, output=out)

    elif action == "wake_screen":
        adb(["shell", "input", "keyevent", "KEYCODE_WAKEUP"])
        return ActionResult(success=True, output="Screen woken")

    elif action == "connect_wifi":
        ip   = params.get("ip", "")
        port = params.get("port", "5555")
        ok, out = adb(["connect", f"{ip}:{port}"])
        return ActionResult(success=ok, output=out)

    elif action == "install_apk":
        ok, out = adb(["install", params.get("path", "")])
        return ActionResult(success=ok, output=out)

    elif action == "get_battery":
        ok, out = adb(["shell", "dumpsys", "battery"])
        return ActionResult(success=ok, output=out[:500])

    else:
        return ActionResult(success=False, error=f"Unknown phone action: {action}")


# ══════════════════════════════════════════════════════════════
# VISION PERCEPTION LOOP — See → Think → Act
# ══════════════════════════════════════════════════════════════

def vision_act_loop(goal: str, max_steps: int = 5,
                    ask_user_fn=None, run_id: str | None = None) -> dict:
    """
    Perception-action loop — driven by Groq vision (llama-4-scout).

    Improvements over v1:
    - Step memory: each step receives a running history of observations
      so the model knows what it already tried (no infinite loops)
    - Video-play detection: checks if a dark/blank player changed to
      showing actual content (determines "did this server work?")
    - Retry / alternative actions: on repeated failed observations the
      model is explicitly told to try something different
    - Pause-and-ask: action="ask_user" triggers ask_user_fn(question)
      and inserts the answer into the next step's context
    - Adaptive rules: massively expanded prompt covering any site,
      any task type, any UI pattern

    Returns: {success, message, steps_taken, steps, screenshot, pending_question}
    """
    import urllib.request as _ur, json as _j, re as _r

    groq_key = os.getenv("GROQ_API_KEY", "")
    if not groq_key:
        return {"success": False, "error": "GROQ_API_KEY not set", "steps": []}
    if not PYAUTOGUI_OK:
        return {"success": False, "error": "pyautogui not installed", "steps": []}

    steps_log: list[dict] = []
    history_summary: list[str] = []   # running observations for context
    pending_answer: str | None = None  # answer to a mid-task ask_user
    _report_progress(run_id, f"🎯 Goal: {goal}", step="vision_loop")

    # ── System-level adaptive rules ──────────────────────────────
    RULES = (
        "CORE RULES:\n"
        "- Set done=true ONLY when the goal is fully achieved AND visible on screen.\n"
        "- Coordinates must be the CENTER of the clickable element (not edge).\n"
        "- After each action wait for page/content to load before acting again.\n"
        "- If you've already tried something and it didn't work, try a DIFFERENT approach.\n"
        "- If a popup, cookie banner, ad overlay, or 'Install app' prompt is visible, "
        "  close/dismiss it FIRST before doing anything else (click X / Close / Accept / Skip).\n"
        "- If a new tab or popup window opened (ad/redirect), close it with press_key key='ctrl+w'.\n"
        "\nNAVIGATION:\n"
        "- To open a URL: click the browser address bar (~y=55), clear it (ctrl+a), type URL, press Enter.\n"
        "- To search on a site: click the site's search box, clear existing text (ctrl+a), "
        "  type the search query, press Enter or click the search/filter button.\n"
        "- Short forms / abbreviations: always expand to full real name before typing in search "
        "  (e.g. 'jjk' → 'Jujutsu Kaisen', 'aot' → 'Attack on Titan', 'op' → 'One Piece').\n"
        "- 'latest video' from a creator: search the channel → open channel → Videos tab → "
        "  click 'Newest' sort → click the first (top) video.\n"
        "- After searching, click the MOST RELEVANT result — not just the first one; "
        "  match title/season/year to what the user asked for.\n"
        "\nVIDEO / ANIME STREAMING SITES (animesogo, gogoanime, zoro.to, crunchyroll, etc.):\n"
        "- Season selection: look for season/part tabs or a dropdown near the episode list; "
        "  click the matching season BEFORE selecting an episode number.\n"
        "- Episode selection: find the episode number buttons (usually numbered 1-N at the bottom "
        "  of the player section); click the matching episode number.\n"
        "- Sub/Dub: look for SUB / DUB tabs above the server list; click the requested one. "
        "  If the user didn't specify, use 'ask_user' action: {\"action\":\"ask_user\", "
        "  \"question\":\"Sub or Dub?\"}.\n"
        "- Server selection: after clicking SUB or DUB, click the FIRST server button shown "
        "  (VidPlay-1, HD-1, etc.). Wait 3-5 seconds for the video to load.\n"
        "- Video-play check: after clicking a server, observe whether the player shows actual "
        "  video content (frames visible) vs a dark/blank screen. "
        "  If the player is still dark/black after waiting, the server failed — click a DIFFERENT "
        "  server button. Try all available servers in sequence until one shows actual video.\n"
        "- After video starts playing, use press_key key='f' for fullscreen (most embedded players) "
        "  or click the fullscreen icon (usually bottom-right of the player). Then set done=true.\n"
        "- 'next episode': click the Next button near the player, or find and click the next "
        "  episode number in the episode list.\n"
        "- 'change server': click a different server button from the currently highlighted one.\n"
        "\nYOUTUBE-SPECIFIC:\n"
        "- Search results: first video is at ~y=280-380 in the left column.\n"
        "- Settings (gear icon): click it → find Quality / Playback speed / Subtitles submenus.\n"
        "- Quality: Settings → Quality → choose the option matching the request.\n"
        "- Speed: Settings → Playback speed → choose rate.\n"
        "- Captions/CC: press 'c' key or click the CC button in the player controls.\n"
        "- Theater mode: press 't'. Miniplayer: press 'i'. Fullscreen: press 'f'.\n"
        "- Like: click thumbs-up. Subscribe: click Subscribe. Save: click Save / + icon.\n"
        "\nPLAYBACK CONTROLS (universal):\n"
        "- Play/Pause: press 'k' (YouTube) or Space (most players).\n"
        "- Seek forward ~5s: press Right arrow. Seek back ~5s: press Left arrow.\n"
        "- Seek forward ~10s: press 'l'. Seek back ~10s: press 'j'.\n"
        "- Jump to timestamp: click proportionally on the progress/seek bar.\n"
        "- Volume up/down: press Up/Down arrow (YouTube) or scroll on player.\n"
        "- Mute: press 'm'.\n"
        "- Speed up: shift+. (YouTube). Slow down: shift+,\n"
        "- Fullscreen: 'f'. Exit fullscreen: 'f' or Escape.\n"
        "- 'go back' while video is playing and visible = seek back (Left arrow).\n"
        "- 'go back' while on a list/search/homepage = page back (alt+left).\n"
        "\nGENERAL SITE INTERACTIONS:\n"
        "- Downloads: find the most relevant Download button/link → click → if quality/mirror "
        "  selector appears, choose HD/1080p/first option → done when download dialog appears.\n"
        "- Settings menus: look for gear ⚙, hamburger ☰, or three-dot ⋮ icons.\n"
        "- Dropdowns: click the dropdown label to open, then click the option.\n"
        "- Checkboxes/toggles: click directly on the checkbox/toggle element.\n"
        "- Forms: click each field, type value, Tab to next field, Enter or click Submit.\n"
        "- Infinite scroll: scroll down (action='scroll', scroll_dir='down') to load more content.\n"
        "- Tabs within a page (not browser tabs): click the tab label/button to switch.\n"
        "- Modal/overlay: interact with it if it's intentional; close with Escape or X if it's "
        "  unwanted (popup/ad/notification request).\n"
        "\nSCROLL:\n"
        "- tiny=1 unit, little=2, medium=5, large=10, page=15 units.\n"
        "- 'scroll to top' → press_key key='home'. 'scroll to bottom' → key='end'.\n"
        "\nKEYBOARD SHORTCUTS (universal browser):\n"
        "- New tab: ctrl+t. Close tab: ctrl+w. Reopen closed tab: ctrl+shift+t.\n"
        "- Refresh: f5 or ctrl+r. Hard refresh: ctrl+shift+r.\n"
        "- Zoom in: ctrl++. Zoom out: ctrl+-. Reset zoom: ctrl+0.\n"
        "- Find on page: ctrl+f. Address bar: ctrl+l.\n"
        "- Previous tab: ctrl+shift+tab. Next tab: ctrl+tab.\n"
        "- Back: alt+left. Forward: alt+right.\n"
        "\nif action=ask_user, set JSON like:\n"
        "{\"action\":\"ask_user\",\"question\":\"Your question here\",\"done\":false}\n"
        "The question will be asked and the answer inserted into the next step.\n"
    )

    screen_w, screen_h = pyautogui.size()

    for step_num in range(max_steps):
        # 1. Screenshot
        b64 = take_screenshot_b64(resize=(1280, 720))
        if not b64:
            steps_log.append({"step": step_num+1, "error": "Screenshot failed"})
            break

        # Build context from history (last 6 steps, not all — avoid token bloat)
        history_ctx = ""
        if history_summary:
            recent = history_summary[-6:]
            history_ctx = (
                "\n\nSTEPS ALREADY TAKEN (do NOT repeat these exact actions):\n"
                + "\n".join(f"  Step {i+1}: {s}" for i, s in
                            enumerate(range(len(history_summary)-len(recent), len(history_summary)),
                                      len(history_summary)-len(recent)))
            )
            history_ctx = (
                "\n\nSTEPS ALREADY TAKEN (do NOT repeat these exact actions):\n"
                + "\n".join(f"  {i+1}. {s}" for i, s in enumerate(recent, 1))
            )

        # Include pending answer from ask_user if present
        answer_ctx = ""
        if pending_answer is not None:
            answer_ctx = f"\n\nUSER ANSWERED: {pending_answer!r}\nNow continue toward the goal using this answer.\n"
            pending_answer = None

        VISION_PROMPT = (
            f'You are a precise computer-use agent. Current goal: "{goal}"\n\n'
            "Look at the screenshot (1280×720 pixels) and decide the NEXT SINGLE action.\n\n"
            "RESPOND ONLY with this exact JSON — no other text, no markdown:\n"
            "{\n"
            '  "observation": "what you see on screen right now (1-2 sentences)",\n'
            '  "action": "click" | "double_click" | "right_click" | "type" | "press_key" | '
            '"scroll" | "wait" | "ask_user" | "done",\n'
            '  "x": <integer 0-1280>,\n'
            '  "y": <integer 0-720>,\n'
            '  "text": "<text to type>",\n'
            '  "key": "<key name, e.g. enter, f5, ctrl+a, alt+left>",\n'
            '  "scroll_dir": "up" | "down",\n'
            '  "scroll_amount": "tiny" | "little" | "medium" | "large" | "page",\n'
            '  "question": "<question to ask user if action=ask_user>",\n'
            '  "done": true | false,\n'
            '  "reason": "why this action"\n'
            "}\n\n"
            + RULES
            + history_ctx
            + answer_ctx
        )

        # 2. Call Groq vision
        payload = _j.dumps({
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": VISION_PROMPT},
            ]}],
            "max_tokens": 320,
            "temperature": 0.05,
        }).encode("utf-8")

        try:
            req = _ur.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=payload,
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with _ur.urlopen(req, timeout=22) as resp:
                raw_json = _j.loads(resp.read())
            raw_text = raw_json["choices"][0]["message"]["content"].strip()
        except Exception as e:
            steps_log.append({"step": step_num+1, "error": f"Vision API: {e}"})
            history_summary.append(f"[API error: {e}]")
            continue

        # 3. Parse JSON
        match = _r.search(r"\{.*\}", raw_text, _r.DOTALL)
        if not match:
            steps_log.append({"step": step_num+1, "error": f"No JSON: {raw_text[:120]}"})
            history_summary.append("[No valid JSON in response]")
            continue
        try:
            cmd = _j.loads(match.group(0))
        except _j.JSONDecodeError as e:
            steps_log.append({"step": step_num+1, "error": f"JSON parse: {e}"})
            continue

        action      = cmd.get("action", "wait")
        done        = cmd.get("done", False)
        reason      = cmd.get("reason", "")
        observation = cmd.get("observation", "")

        log_entry = {
            "step":        step_num + 1,
            "observation": observation,
            "action":      action,
            "reason":      reason,
        }

        # Update history for next step
        history_summary.append(f"{action}: {reason or observation}")
        _report_progress(run_id, f"Step {step_num+1}: {action} — {reason or observation}", step="vision")

        # 4a. Done
        if done or action == "done":
            log_entry["executed"] = "goal achieved"
            steps_log.append(log_entry)
            return {
                "success":     True,
                "message":     f"Goal achieved: {goal}",
                "steps_taken": step_num + 1,
                "steps":       steps_log,
                "screenshot":  b64,
            }

        # 4b. ask_user — pause and ask
        if action == "ask_user":
            question = cmd.get("question", "Do you want to continue?")
            log_entry["executed"] = f"ask_user: {question}"
            steps_log.append(log_entry)
            if ask_user_fn:
                answer = ask_user_fn(question)
                pending_answer = str(answer)
                history_summary.append(f"[Asked user: '{question}' — Answer: '{answer}']")
            else:
                # No callback — return with pending question for caller to handle
                return {
                    "success":          False,
                    "pending_question": question,
                    "steps_taken":      step_num + 1,
                    "steps":            steps_log,
                    "screenshot":       b64,
                    "resume_hint":      "Call again with ask_user_fn set or pass answer in goal context",
                }
            continue

        # 4c. Execute action
        x_raw = int(cmd.get("x", 640))
        y_raw = int(cmd.get("y", 360))
        ax    = int(x_raw * screen_w / 1280)
        ay    = int(y_raw * screen_h / 720)

        try:
            if action == "click":
                pyautogui.moveTo(ax, ay, duration=0.12)
                pyautogui.click()
                log_entry["executed"] = f"click({ax},{ay})"
                time.sleep(0.7)

            elif action == "double_click":
                pyautogui.moveTo(ax, ay, duration=0.12)
                pyautogui.doubleClick()
                log_entry["executed"] = f"double_click({ax},{ay})"
                time.sleep(0.7)

            elif action == "right_click":
                pyautogui.moveTo(ax, ay, duration=0.12)
                pyautogui.rightClick()
                log_entry["executed"] = f"right_click({ax},{ay})"
                time.sleep(0.5)

            elif action == "type":
                text = cmd.get("text", "")
                # Click target first to ensure focus
                pyautogui.moveTo(ax, ay, duration=0.12)
                pyautogui.click()
                time.sleep(0.2)
                pyautogui.hotkey("ctrl", "a")  # select-all in field before typing
                time.sleep(0.1)
                pyautogui.typewrite(text, interval=0.035)
                log_entry["executed"] = f"type({text!r})"
                time.sleep(0.3)

            elif action == "press_key":
                key = cmd.get("key", "enter").lower().strip()
                if "+" in key:
                    pyautogui.hotkey(*[k.strip() for k in key.split("+")])
                else:
                    pyautogui.press(key)
                log_entry["executed"] = f"press({key})"
                time.sleep(0.5)

            elif action == "scroll":
                direction  = cmd.get("scroll_dir", "down")
                amt_word   = str(cmd.get("scroll_amount", "medium")).lower()
                UNITS      = {"tiny":1,"little":2,"small":2,"medium":5,"large":10,"big":10,"page":15}
                units      = UNITS.get(amt_word, 5)
                amount     = units if direction == "down" else -units
                pyautogui.scroll(amount, x=ax, y=ay)
                log_entry["executed"] = f"scroll_{direction}_{amt_word}"
                time.sleep(0.5)

            elif action == "wait":
                time.sleep(2.5)
                log_entry["executed"] = "wait(2.5s)"

            else:
                log_entry["executed"] = f"unknown_action:{action}"

        except Exception as e:
            log_entry["error"] = str(e)

        steps_log.append(log_entry)

    # Max steps reached
    steps_summary = " → ".join(
        (s.get("action","?") + (f"({s.get('executed','')})" if s.get("executed") else "")
         + (f"[ERR:{s['error']}]" if s.get("error") else ""))
        for s in steps_log
    )
    return {
        "success":     False,
        "error":       f"Max steps ({max_steps}) reached without completing goal.",
        "steps_taken": max_steps,
        "steps":       steps_log,
        "steps_summary": steps_summary,
        "screenshot":  b64 if "b64" in dir() else None,
    }


def execute_task(task_req: TaskRequest) -> dict:
    """
    Execute a sequence of steps, monitor results, retry on failure.
    Returns full execution log.
    """
    results = []
    screenshot_b64 = None
    failed_steps   = []

    for i, step in enumerate(task_req.steps):
        action  = step.get("action", "")
        params  = step.get("params", {})
        device  = step.get("device", task_req.device)
        retries = step.get("retries", 1)

        for attempt in range(retries):
            if device == "phone":
                result = phone_action(action, params)
            else:
                result = laptop_action(action, params)

            if result.success:
                results.append({
                    "step": i + 1, "action": action, "status": "ok",
                    "output": result.output[:200]
                })
                if result.screenshot:
                    screenshot_b64 = result.screenshot
                break
            else:
                if attempt < retries - 1:
                    time.sleep(0.5)
                else:
                    results.append({
                        "step": i + 1, "action": action, "status": "failed",
                        "error": result.error[:200]
                    })
                    failed_steps.append(action)

        # Small delay between steps
        if i < len(task_req.steps) - 1:
            time.sleep(step.get("delay", 0.3))

    all_ok = len(failed_steps) == 0
    summary = (
        f"✅ All {len(task_req.steps)} steps completed"
        if all_ok else
        f"⚠️ {len(task_req.steps) - len(failed_steps)}/{len(task_req.steps)} steps succeeded"
    )

    return {
        "success": all_ok,
        "summary": summary,
        "results": results,
        "screenshot": screenshot_b64,
        "failed": failed_steps,
    }


# ══════════════════════════════════════════════════════════════
# API ROUTES
# ══════════════════════════════════════════════════════════════

@app.get("/")
def health():
    # Public tunnel health check: deliberately omit process names, detailed
    # capabilities and host telemetry. Authenticated callers use /capabilities.
    return {
        "status": "online",
        "service": "Wisdom Device Agent",
        "platform": PLATFORM,
        "capabilities_endpoint": "/capabilities",
    }

@app.get("/capabilities")
def get_capabilities(x_secret: str = Header(None)):
    """Authenticated action manifest consumed by the central orchestrator."""
    verify_secret(x_secret)
    return device_capability_manifest()


@app.post("/action", response_model=ActionResult)
def execute_action(req: ActionRequest, x_secret: str = Header(None)):
    verify_secret(x_secret)
    if req.device not in {"laptop", "phone"}:
        raise HTTPException(status_code=400, detail="Unsupported device target")
    allowed_actions = SUPPORTED_PHONE_ACTIONS if req.device == "phone" else SUPPORTED_LAPTOP_ACTIONS
    if req.action not in allowed_actions:
        raise HTTPException(status_code=400, detail=f"Unsupported {req.device} action: {req.action}")
    if not isinstance(req.params, dict):
        raise HTTPException(status_code=422, detail="Action params must be an object")
    _task_log.append({"time": time.time(), "action": req.action, "device": req.device})

    if req.device == "phone":
        return phone_action(req.action, req.params)

    # ── Log to memory DB ───────────────────────────────────────────────────
    cmd_id = None
    if _memory_db:
        try:
            cmd_id = _memory_db.log_command(
                raw_text       = req.params.get("_raw_text", req.action),
                interpreted_as = req.action,
                action_taken   = req.action,
                action_params  = req.params,
                session_id     = req.params.get("session_id", "agent"),
            )
        except Exception:
            pass

    # ── Visual verification for click/UI actions ───────────────────────────
    VERIFY_ACTIONS = {"click", "double_click", "right_click", "type_text",
                      "open_app", "open_url", "keyboard_shortcut", "drag",
                      "scroll_page", "triple_click"}

    if _task_verifier and req.action in VERIFY_ACTIONS:
        executor = _task_verifier.TaskExecutor(memory_log=True)
        element  = req.params.get("element_description", "")

        # Store action for "not yet" retry support
        action_snapshot = (req.action, dict(req.params))
        def _action_fn():
            laptop_action(*action_snapshot)

        task_desc = req.params.get("_task_desc",
                    f"{req.action} {json.dumps(req.params)[:80]}")

        verify_result = executor.execute(
            task_desc       = task_desc,
            action_fn       = _action_fn,
            verify          = True,
            element_to_find = element,
            wait_after      = 1.0,
        )

        if _task_verifier:
            _task_verifier.set_last_task(task_desc, _action_fn, element)

        success = verify_result.get("success", False)

        if cmd_id and _memory_db:
            try:
                _memory_db.update_command_outcome(cmd_id, success=success)
            except Exception:
                pass

        if success:
            return ActionResult(success=True,
                                output=verify_result.get("final_reason", "Done."))
        else:
            return ActionResult(success=False,
                                error=verify_result.get("final_reason", "Task failed."))

    # ── Standard execution (non-UI or verifier not loaded) ────────────────
    result = laptop_action(req.action, req.params)

    if cmd_id and _memory_db:
        try:
            _memory_db.update_command_outcome(
                cmd_id,
                success        = result.success,
                failure_reason = result.error,
            )
        except Exception:
            pass

    # Observe volume changes for preference learning
    if req.action == "set_volume" and result.success and _memory_db:
        try:
            vol = req.params.get("value")
            if vol is not None:
                _memory_db.observe_volume_change(int(vol))
        except Exception:
            pass

    return result

@app.post("/task")
def execute_task_route(req: TaskRequest, x_secret: str = Header(None)):
    verify_secret(x_secret)
    return execute_task(req)

@app.get("/screenshot")
def quick_screenshot(x_secret: str = Header(None)):
    verify_secret(x_secret)
    return laptop_action("screenshot", {})

@app.post("/vision_act")
def vision_act_endpoint(req: VisionActRequest, x_secret: str = Header(None)):
    """
    Perception-action loop: take screenshot → Groq vision → execute → repeat.
    Use this for any UI task that needs to *see* the screen to act.
    The loop runs on the laptop so coordinates are correct for the local display.
    """
    verify_secret(x_secret)
    return vision_act_loop(req.goal, req.max_steps)

@app.get("/status")
def agent_status(x_secret: str = Header(None)):
    verify_secret(x_secret)
    result = laptop_action("system_info", {})
    return {
        "system": json.loads(result.output) if result.success else {},
        "running_tasks": list(_running_procs.keys()),
        "recent_actions": _task_log[-10:],
    }

@app.get("/processes")
def list_processes(x_secret: str = Header(None)):
    verify_secret(x_secret)
    return laptop_action("list_processes", {})

@app.delete("/process/{name}")
def kill_process(name: str, x_secret: str = Header(None)):
    verify_secret(x_secret)
    return laptop_action("kill_process", {"name": name})


# ══════════════════════════════════════════════════════════════
# STARTUP
# ══════════════════════════════════════════════════════════════

def _registration_heartbeat(backend_url: str, agent_url: str):
    """Re-register periodically so backend restarts do not orphan a live device."""
    import urllib.request
    import json as _json

    interval = max(30, int(os.getenv("AGENT_HEARTBEAT_SECONDS", "60")))
    while True:
        time.sleep(interval)
        secret = os.getenv("WISDOM_AGENT_SECRET", "").strip()
        if not secret:
            continue
        payload = _json.dumps({"url": agent_url, "secret": secret}).encode()
        req = urllib.request.Request(
            f"{backend_url.rstrip('/')}/admin/agent-register",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                result = _json.loads(response.read())
            if result.get("status") != "ok":
                print("  ⚠ Device registration heartbeat returned an unexpected response")
        except Exception as exc:
            # Retry on the next interval; do not terminate the local agent.
            print(f"  ⚠ Device registration heartbeat failed: {exc}")


def auto_register_backend(url: str):
    """
    Push this agent's ngrok URL directly to the live Render backend.
    No Render API key or redeploy needed — instant, zero-downtime.
    Falls back to auto_update_render() if BACKEND_URL is not set.
    """
    import urllib.request, json as _json

    # The local .env loader maps WISDOM_BACKEND_URL into BACKEND_URL.
    # Prefer an explicit BACKEND_URL override, then the documented setting.
    backend_url = (
        os.getenv("BACKEND_URL", "").strip().rstrip("/")
        or BACKEND_URL.strip().rstrip("/")
    )
    secret = os.getenv("WISDOM_AGENT_SECRET", "").strip()

    if not secret:
        print("  ⚠  WISDOM_AGENT_SECRET is not configured; agent registration skipped.")
        return

    # Load from local .env if not in environment
    if not backend_url:
        env_file = os.path.join(os.path.dirname(__file__), ".env")
        if os.path.exists(env_file):
            with open(env_file) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("BACKEND_URL=") and not backend_url:
                        backend_url = line.split("=", 1)[1].strip().strip('"').strip("'")

    if not backend_url:
        print("  ⚠  BACKEND_URL not set — trying Render API fallback")
        auto_update_render(url)
        return

    try:
        payload = _json.dumps({"url": url, "secret": secret}).encode()
        req = urllib.request.Request(
            f"{backend_url}/admin/agent-register",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            resp = _json.loads(r.read())
        if resp.get("status") == "ok":
            print(f"  ✓ Backend registered instantly — no redeploy needed!")
            print(f"    {backend_url}/admin/agent-register ← {url}")
            threading.Thread(
                target=_registration_heartbeat,
                args=(backend_url, url),
                name="wisdom-agent-registration-heartbeat",
                daemon=True,
            ).start()
        else:
            print(f"  ⚠  Backend register unexpected response: {resp}")
    except Exception as e:
        print(f"  ⚠  Backend register failed: {e}")
        print(f"     Falling back to Render API method...")
        auto_update_render(url)


def auto_update_render(url: str):
    """Automatically update DEVICE_AGENT_URL in Render env vars and trigger redeploy."""
    render_api_key    = os.getenv("RENDER_API_KEY", "")
    render_service_id = os.getenv("RENDER_SERVICE_ID", "")

    # Also try loading from local .env file if env vars not set
    if not render_api_key or not render_service_id:
        env_file = os.path.join(os.path.dirname(__file__), ".env")
        if os.path.exists(env_file):
            with open(env_file) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("RENDER_API_KEY=") and not render_api_key:
                        render_api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if line.startswith("RENDER_SERVICE_ID=") and not render_service_id:
                        render_service_id = line.split("=", 1)[1].strip().strip('"').strip("'")

    if not render_api_key or not render_service_id:
        print("  ⚠  Set RENDER_API_KEY and RENDER_SERVICE_ID in your .env to enable auto-update")
        print("     RENDER_API_KEY   : Render dashboard → Account Settings → API Keys")
        print("     RENDER_SERVICE_ID: From your service URL — looks like srv-XXXXXXXX")
        return False

    try:
        import urllib.request, json as _json

        headers = {
            "Authorization": f"Bearer {render_api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

        # ── Step 1: GET current env vars ──────────────────────────────────────
        req = urllib.request.Request(
            f"https://api.render.com/v1/services/{render_service_id}/env-vars",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = _json.loads(r.read())

        # Render returns: [{"envVar": {"key": "...", "value": "..."}}, ...]
        # Build a flat dict for easy manipulation
        env_dict = {}
        for item in raw:
            ev = item.get("envVar", item)   # handle both nested and flat
            k = ev.get("key", "")
            v = ev.get("value", "")
            if k:
                env_dict[k] = v

        # ── Step 2: Inject new URL ─────────────────────────────────────────────
        env_dict["DEVICE_AGENT_URL"] = url

        # ── Step 3: PUT all env vars back (Render replaces all at once) ────────
        payload = _json.dumps(
            [{"key": k, "value": v} for k, v in env_dict.items()]
        ).encode()

        put_req = urllib.request.Request(
            f"https://api.render.com/v1/services/{render_service_id}/env-vars",
            data=payload,
            headers=headers,
            method="PUT",
        )
        with urllib.request.urlopen(put_req, timeout=10) as r:
            r.read()

        print(f"  ✓ Render env var DEVICE_AGENT_URL updated → {url}")

        # ── Step 4: Trigger a redeploy so the backend picks up the new URL ─────
        # Without this the running service still has the old URL in memory!
        deploy_req = urllib.request.Request(
            f"https://api.render.com/v1/services/{render_service_id}/deploys",
            data=_json.dumps({"clearCache": "do_not_clear"}).encode(),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(deploy_req, timeout=10) as r:
            deploy_resp = _json.loads(r.read())
        deploy_id = deploy_resp.get("deploy", {}).get("id", "?")
        print(f"  ✓ Render redeploy triggered (id: {deploy_id}) — backend will pick up new URL in ~30s")
        return True

    except Exception as e:
        print(f"  ⚠  Render auto-update failed: {e}")
        print(f"     You can set it manually: Render dashboard → service → Environment → DEVICE_AGENT_URL = {url}")
        return False


def start_ngrok():
    try:
        from pyngrok import ngrok
        token = os.getenv("NGROK_TOKEN", "")
        if token:
            ngrok.set_auth_token(token)
        tunnel = ngrok.connect(8765, "http")
        url = tunnel.public_url
        print(f"\n{'='*60}")
        print(f"  WISDOM Jarvis Agent is ONLINE!")
        print(f"  Public URL : {url}")
        print("  Secret key : configured via WISDOM_AGENT_SECRET")
        print(f"  Capabilities: gui, files, code, monitor, phone")
        print(f"{'='*60}\n")
        # Push URL to live backend instantly — no Render redeploy needed
        auto_register_backend(url)
        return url
    except ImportError:
        print(f"\n⚠  pyngrok not installed — pip install pyngrok")
    except Exception as e:
        print(f"\n⚠  ngrok failed: {e} — running locally at http://localhost:8765")




# ═══════════════════════════════════════════════════════════════════════════
# CANVA OAUTH ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════

from fastapi.responses import RedirectResponse

@app.get("/canva/auth")
def canva_auth(request: Request):
    """Start Canva OAuth flow with PKCE for an authenticated HUD owner."""
    verify_hud_session(request)
    try:
        from canva_connector import get_auth_url
        auth_url = get_auth_url()   # PKCE-aware, uses 127.0.0.1 internally
        if not auth_url:
            return {"error": "CANVA_CLIENT_ID not set in .env"}
        return RedirectResponse(url=auth_url)
    except Exception as e:
        return {"error": str(e)}


@app.get("/canva/callback")
def canva_callback(code: str = "", state: str = "", error: str = ""):
    """Canva OAuth callback with PKCE. Canva redirects here automatically after approval."""
    if error:
        import html
        safe_error = html.escape(error)
        return HTMLResponse(f"""
<html><body style="font-family:sans-serif;text-align:center;padding:60px;background:#1a1228;color:#ef4444">
<h1>Canva Auth Error</h1><p>{safe_error}</p>
<p>Close this tab and try <a href="http://127.0.0.1:8765/canva/auth" style="color:#a78bfa">again</a>.</p>
</body></html>""")
    if not code:
        return HTMLResponse("""
<html><body style="font-family:sans-serif;text-align:center;padding:60px;background:#1a1228;color:#ef4444">
<h1>No Code Received</h1>
<p>This page should not be opened directly.</p>
<p>Start the flow at: <a href="http://127.0.0.1:8765/canva/auth" style="color:#a78bfa">http://127.0.0.1:8765/canva/auth</a></p>
</body></html>""")
    try:
        from canva_connector import exchange_code_for_token
        result = exchange_code_for_token(code, state=state)
        if "access_token" in result:
            return HTMLResponse("""
<html><body style="font-family:sans-serif;text-align:center;padding:60px;background:#1a1228;color:#a78bfa">
<h1 style="color:#10b981;font-size:48px">✓</h1>
<h2 style="color:#10b981">Canva Connected!</h2>
<p>Wisdom AI can now push images directly to your Canva designs.</p>
<p style="margin-top:20px;font-size:13px;color:#666">Token saved to .env automatically. You can close this tab.</p>
</body></html>""")
        import html
        err = html.escape(str(result.get("error", "Unknown error")) )
        return HTMLResponse(f"""
<html><body style="font-family:sans-serif;text-align:center;padding:60px;background:#1a1228;color:#ef4444">
<h1>Connection Failed</h1><p>{err}</p>
<p>Try <a href="http://127.0.0.1:8765/canva/auth" style="color:#a78bfa">reconnecting</a>.</p>
</body></html>""")
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/canva/status")
def canva_status(request: Request):
    """Check Canva connection status for an authenticated HUD owner."""
    verify_hud_session(request)
    try:
        from canva_connector import connection_status
        return connection_status()
    except Exception as e:
        return {"connected": False, "error": str(e)}


AGENT_PORT = int(os.getenv("AGENT_PORT", "8765"))
# Keep the local control API private by default. ngrok can still tunnel to
# loopback; LAN exposure must be an explicit operator choice.
AGENT_HOST = os.getenv("AGENT_HOST", "127.0.0.1").strip() or "127.0.0.1"

# ═══════════════════════════════════════════════════════════════════════════
# JARVIS HUD ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════

from fastapi.responses import HTMLResponse, Response

class HudSessionRequest(BaseModel):
    pairing_code: str


@app.get("/hud", response_class=HTMLResponse)
def serve_hud():
    """Serve a login screen; the permanent device secret is never embedded in HUD JS."""
    return HTMLResponse(content="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Wisdom HUD Login</title>
<style>
body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0a0a0a;color:#eee;font:15px system-ui}
main{width:min(360px,calc(100% - 40px));padding:28px;background:#141414;border:1px solid #333;border-radius:14px}
h1{font-size:20px;letter-spacing:3px;font-weight:400}p{color:#999;font-size:13px;line-height:1.5}
input,button{width:100%;box-sizing:border-box;padding:12px;margin-top:12px;border-radius:8px}
input{background:#080808;color:#eee;border:1px solid #444}button{background:#eee;color:#111;border:0;font-weight:600;cursor:pointer}
#error{color:#ef7777;min-height:20px}
</style>
<main><h1>WISDOM</h1><p>Enter the one-time pairing code printed in the local agent terminal. It expires after 15 minutes and can be used once.</p>
<form id="login"><input id="pairing" type="password" autocomplete="one-time-code" placeholder="One-time pairing code" required>
<button type="submit">Pair this browser</button><p id="error" role="alert"></p></form></main>
<script>
document.getElementById('login').addEventListener('submit',async function(e){
 e.preventDefault();const error=document.getElementById('error');error.textContent='Pairing…';
 try{const r=await fetch('/hud/session',{method:'POST',headers:{'Content-Type':'application/json'},credentials:'same-origin',body:JSON.stringify({pairing_code:document.getElementById('pairing').value})});
 if(!r.ok){const d=await r.json().catch(()=>({}));throw new Error(d.detail||'Pairing failed');}
 document.getElementById('pairing').value='';location.replace('/hud/app');
 }catch(err){error.textContent=err.message;}
});
</script></html>""")


@app.post("/hud/session")
def create_hud_session(req: HudSessionRequest, request: Request, response: Response):
    """Exchange the one-time console pairing code for an expiring HttpOnly HUD session."""
    if not SECRET_KEY:
        raise HTTPException(status_code=503, detail="Device-agent authentication is not configured")
    if not _consume_hud_pairing_code(req.pairing_code):
        raise HTTPException(status_code=403, detail="Invalid, expired, or already-used pairing code")
    response.set_cookie(
        key=HUD_SESSION_COOKIE,
        value=_make_hud_session(),
        max_age=HUD_SESSION_TTL_SECONDS,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="strict",
        path="/",
    )
    return {"authenticated": True, "expires_in": HUD_SESSION_TTL_SECONDS}


@app.post("/hud/logout")
def destroy_hud_session(response: Response):
    response.delete_cookie(key=HUD_SESSION_COOKIE, path="/", httponly=True, samesite="strict")
    return {"authenticated": False}


@app.get("/hud/app", response_class=HTMLResponse)
def serve_hud_app(request: Request):
    """Serve the dashboard only after the browser has a valid HUD session."""
    verify_hud_session(request)
    try:
        from jarvis_hud import HUD_HTML
        return HTMLResponse(content=HUD_HTML)
    except Exception as e:
        return HTMLResponse(content=f"<h1>HUD Error: {e}</h1>")


@app.get("/hud/data")
def hud_data(request: Request):
    """Return live HUD data only to an authenticated HUD session."""
    verify_hud_session(request)
    import concurrent.futures
    from startup_greeting import get_briefing_data, _get_news, _get_weather
    from datetime import datetime

    result = {}

    def _base():
        try:
            return get_briefing_data()
        except Exception:
            return {}

    def _system():
        try:
            import psutil
            cpu   = psutil.cpu_percent(interval=0.3)
            ram   = psutil.virtual_memory()
            disk  = psutil.disk_usage("/")
            bat   = psutil.sensors_battery()
            net   = psutil.net_io_counters()
            return {
                "cpu_pct":    cpu,
                "ram_pct":    round(ram.percent, 1),
                "ram_used_gb": round(ram.used / 1e9, 1),
                "ram_total_gb": round(ram.total / 1e9, 1),
                "disk_pct":   round(disk.percent, 1),
                "disk_free_gb": round(disk.free / 1e9, 1),
                "battery_pct": round(bat.percent) if bat else None,
                "battery_charging": bat.power_plugged if bat else None,
                "net_sent_mb": round(net.bytes_sent / 1e6, 1),
                "net_recv_mb": round(net.bytes_recv / 1e6, 1),
            }
        except Exception as e:
            return {"error": str(e)}

    def _finance():
        try:
            if not HTTPX_OK:
                return {}
            data = {}
            # CoinGecko — free, no API key
            r = httpx.get(
                "https://api.coingecko.com/api/v3/simple/price",
                params={"ids": "bitcoin,ethereum", "vs_currencies": "usd,inr"},
                timeout=8,
            )
            if r.status_code == 200:
                cg = r.json()
                data["btc_usd"]  = cg.get("bitcoin", {}).get("usd")
                data["btc_inr"]  = cg.get("bitcoin", {}).get("inr")
                data["eth_usd"]  = cg.get("ethereum", {}).get("usd")

            # USD/INR — exchangerate-api (free)
            r2 = httpx.get(
                "https://open.er-api.com/v6/latest/USD",
                timeout=8,
            )
            if r2.status_code == 200:
                d = r2.json()
                data["usd_inr"] = round(d.get("rates", {}).get("INR", 0), 2)

            # NSE India (Sensex/Nifty via Yahoo Finance unofficial)
            try:
                r3 = httpx.get(
                    "https://query1.finance.yahoo.com/v8/finance/chart/%5EBSESN",
                    params={"interval": "1d", "range": "1d"},
                    headers={"User-Agent": "Mozilla/5.0"},
                    timeout=8,
                )
                if r3.status_code == 200:
                    meta = r3.json()["chart"]["result"][0]["meta"]
                    data["sensex"] = round(meta.get("regularMarketPrice", 0))
                    data["sensex_prev"] = round(meta.get("previousClose", 0))
                    data["sensex_chg_pct"] = round(
                        (data["sensex"] - data["sensex_prev"]) / data["sensex_prev"] * 100, 2
                    ) if data.get("sensex_prev") else None
            except Exception:
                pass

            try:
                r4 = httpx.get(
                    "https://query1.finance.yahoo.com/v8/finance/chart/%5ENSEI",
                    params={"interval": "1d", "range": "1d"},
                    headers={"User-Agent": "Mozilla/5.0"},
                    timeout=8,
                )
                if r4.status_code == 200:
                    meta = r4.json()["chart"]["result"][0]["meta"]
                    data["nifty"] = round(meta.get("regularMarketPrice", 0))
                    data["nifty_chg_pct"] = round(
                        (meta.get("regularMarketPrice", 0) - meta.get("previousClose", 1))
                        / meta.get("previousClose", 1) * 100, 2
                    )
            except Exception:
                pass

            return data
        except Exception as e:
            return {"error": str(e)}

    def _space():
        try:
            if not HTTPX_OK:
                return {}
            data = {}
            # Next rocket launches — Launch Library 2 (free)
            r = httpx.get(
                "https://lldev.thespacedevs.com/2.2.0/launch/upcoming/",
                params={"limit": 3, "format": "json"},
                timeout=8,
            )
            if r.status_code == 200:
                launches = r.json().get("results", [])
                data["launches"] = [
                    {
                        "name": l.get("name", ""),
                        "date": l.get("net", "")[:16].replace("T", " "),
                        "provider": l.get("launch_service_provider", {}).get("name", ""),
                    }
                    for l in launches[:3]
                ]

            # ISS position
            try:
                r2 = httpx.get("http://api.open-notify.org/iss-now.json", timeout=6)
                if r2.status_code == 200:
                    pos = r2.json().get("iss_position", {})
                    data["iss_lat"] = pos.get("latitude")
                    data["iss_lon"] = pos.get("longitude")
                    # People in space
                    r3 = httpx.get("http://api.open-notify.org/astros.json", timeout=6)
                    if r3.status_code == 200:
                        data["people_in_space"] = r3.json().get("number", 0)
            except Exception:
                pass

            return data
        except Exception as e:
            return {"error": str(e)}

    def _github():
        try:
            if not HTTPX_OK:
                return {}
            token = os.getenv("GITHUB_TOKEN", "")
            repo  = os.getenv("GH_REPO", "")
            if not token or not repo:
                return {}
            h = {"Authorization": f"token {token}", "User-Agent": "WisdomAI/2.0"}
            # Recent commits
            r = httpx.get(
                f"https://api.github.com/repos/{repo}/commits",
                params={"per_page": 5},
                headers=h, timeout=8,
            )
            commits = []
            if r.status_code == 200:
                for c in r.json()[:5]:
                    commits.append({
                        "msg":    c["commit"]["message"].split("\n")[0][:60],
                        "author": c["commit"]["author"]["name"],
                        "date":   c["commit"]["author"]["date"][:10],
                    })
            # Open issues
            r2 = httpx.get(
                f"https://api.github.com/repos/{repo}/issues",
                params={"state": "open", "per_page": 3},
                headers=h, timeout=8,
            )
            issues = []
            if r2.status_code == 200:
                for i in r2.json()[:3]:
                    issues.append({"title": i["title"][:60], "number": i["number"]})
            return {"commits": commits, "open_issues": issues}
        except Exception as e:
            return {"error": str(e)}

    def _render_status():
        try:
            if not HTTPX_OK:
                return {"online": None}
            backend = os.getenv("WISDOM_BACKEND_URL", "https://wisdom-ai-99q1.onrender.com")
            r = httpx.get(f"{backend}/health", timeout=8)
            return {
                "online":  r.status_code == 200,
                "latency": r.elapsed.microseconds // 1000,
            }
        except Exception:
            return {"online": False, "latency": None}

    def _wisdom_stats():
        try:
            from memory_db import get_stats, get_activity_summary
            stats    = get_stats()
            activity = get_activity_summary(days=1)
            return {**stats, "activity_today": activity}
        except Exception:
            return {}

    def _weather_forecast():
        try:
            if not HTTPX_OK:
                return []
            city    = os.getenv("WISDOM_USER_CITY", "Nagaur")
            wkey    = os.getenv("OPENWEATHER_API_KEY", "")
            if not wkey:
                return []
            r = httpx.get(
                "https://api.openweathermap.org/data/2.5/forecast",
                params={"q": f"{city},IN", "appid": wkey,
                        "units": "metric", "cnt": "24"},
                timeout=8,
            )
            if r.status_code != 200:
                return []
            items = r.json().get("list", [])
            # One entry per day
            seen_days = set()
            forecast  = []
            for item in items:
                date = item["dt_txt"][:10]
                if date not in seen_days and len(forecast) < 5:
                    seen_days.add(date)
                    forecast.append({
                        "date":  datetime.strptime(date, "%Y-%m-%d").strftime("%a %d"),
                        "temp":  round(item["main"]["temp"]),
                        "feels": round(item["main"]["feels_like"]),
                        "desc":  item["weather"][0]["description"],
                        "humidity": item["main"]["humidity"],
                    })
            return forecast[1:]   # skip today, return next 4 days
        except Exception:
            return []

    def _quote():
        try:
            if not HTTPX_OK:
                return {}
            r = httpx.get("https://zenquotes.io/api/random", timeout=6)
            if r.status_code == 200:
                q = r.json()[0]
                return {"text": q.get("q", ""), "author": q.get("a", "")}
        except Exception:
            pass
        return {"text": "The only way to do great work is to love what you do.", "author": "Steve Jobs"}

    # Run all data fetches in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        f_base     = ex.submit(_base)
        f_system   = ex.submit(_system)
        f_finance  = ex.submit(_finance)
        f_space    = ex.submit(_space)
        f_github   = ex.submit(_github)
        f_render   = ex.submit(_render_status)
        f_wisdom   = ex.submit(_wisdom_stats)
        f_forecast = ex.submit(_weather_forecast)
        f_quote    = ex.submit(_quote)

    base = f_base.result()
    result = {
        **base,
        "system":    f_system.result(),
        "finance":   f_finance.result(),
        "space":     f_space.result(),
        "github":    f_github.result(),
        "render":    f_render.result(),
        "wisdom_stats": f_wisdom.result(),
        "forecast":  f_forecast.result(),
        "quote":     f_quote.result(),
        "agent_port": AGENT_PORT,
        "ts": datetime.now().isoformat(),
    }
    return result


@app.get("/admin/learning_stats")
def learning_stats(request: Request):
    """Return auto-learner statistics to the authenticated HUD."""
    verify_hud_session(request)
    try:
        from auto_learner import get_stats
        return get_stats()
    except Exception as e:
        return {"error": str(e)}


class EnrollRequest(BaseModel):
    name:    str
    role:    str = "family"
    n_clips: int = 3

class VisionQueryRequest(BaseModel):
    question:   str = ""
    watch:      str = ""
    stop_watch: str = ""

class VisionStartRequest(BaseModel):
    cam_index: int = 0
    enable_screen: bool = True

@app.post("/enroll_voice")
async def enroll_voice_endpoint(req: EnrollRequest, x_secret: str = Header(None)):
    """
    Enroll a new voice profile interactively.
    Starts the mic recording flow in the terminal.
    """
    verify_secret(x_secret)
    if not _voice_biometrics:
        raise HTTPException(503, "voice_biometrics module not loaded")
    threading.Thread(
        target=_voice_biometrics.interactive_enroll,
        args=(req.name, req.role, req.n_clips),
        daemon=True,
    ).start()
    return {"status": "started", "message": f"Enrollment for '{req.name}' started in terminal"}


@app.get("/voice_profiles")
async def list_voice_profiles(x_secret: str = Header(None)):
    """List all enrolled voice profiles."""
    verify_secret(x_secret)
    if not _voice_biometrics:
        return {"profiles": [], "error": "biometrics not loaded"}
    return {"profiles": _voice_biometrics.list_profiles()}


@app.delete("/voice_profiles/{name}")
async def delete_voice_profile(name: str, x_secret: str = Header(None)):
    """Remove a voice profile."""
    verify_secret(x_secret)
    if not _voice_biometrics:
        raise HTTPException(503, "biometrics not loaded")
    ok = _voice_biometrics.delete_profile(name)
    return {"deleted": ok, "name": name}


@app.post("/vision/start")
async def vision_start(req: VisionStartRequest, x_secret: str = Header(None)):
    """Explicitly enable camera and optional screen observation."""
    verify_secret(x_secret)
    if not _vision_module:
        raise HTTPException(503, "vision_module not loaded")
    _vision_module.start(cam_index=req.cam_index, enable_screen=req.enable_screen)
    return {
        "status": "started",
        "camera_available": bool(getattr(_vision_module, "CV2_OK", False)),
        "screen_requested": req.enable_screen,
    }


@app.post("/vision/stop")
async def vision_stop(x_secret: str = Header(None)):
    """Stop background camera and screen observation."""
    verify_secret(x_secret)
    if not _vision_module:
        raise HTTPException(503, "vision_module not loaded")
    _vision_module.stop()
    return {"status": "stopped"}


@app.post("/vision/query")
async def vision_query(req: VisionQueryRequest, x_secret: str = Header(None)):
    """
    Ask Wisdom what it sees (camera + screen combined).
    Question examples: 'what am I doing', 'what's on my desk', 'describe my screen'
    """
    verify_secret(x_secret)
    if not _vision_module:
        raise HTTPException(503, "vision_module not loaded")
    if req.watch:
        result = _vision_module.watch_for(req.watch)
        return {"response": result}
    if req.stop_watch:
        result = _vision_module.stop_watching(req.stop_watch)
        return {"response": result}
    result = _vision_module.on_demand_analysis(req.question)
    return {"response": result}


@app.get("/vision/context")
async def vision_context(x_secret: str = Header(None)):
    """Get current vision context (objects, activity, screen)."""
    verify_secret(x_secret)
    if not _vision_module:
        return {"context": "vision not loaded"}
    return {
        "context":    _vision_module.get_current_context(),
        "objects":    _vision_module._state.get("last_objects", []),
        "activity":   _vision_module._state.get("last_activity", ""),
        "screen":     _vision_module._state.get("last_screen", ""),
        "at_desk":    _vision_module._state.get("user_at_desk"),
        "alerts":     _vision_module.get_pending_alerts(),
    }


@app.get("/memory/stats")
async def memory_stats(request: Request):
    """Get learning database statistics."""
    verify_hud_session(request)
    if not _memory_db:
        return {"error": "memory_db not loaded"}
    return _memory_db.get_stats()


@app.get("/memory/context")
async def memory_context(request: Request):
    """Get the personalised context block for this user."""
    verify_hud_session(request)
    if not _memory_db:
        return {"context": ""}
    return {"context": _memory_db.get_context_block()}


@app.post("/memory/export_finetune")
async def export_finetune(request: Request):
    """Export fine-tuning data accumulated since last export."""
    verify_hud_session(request)
    if not _command_learner:
        raise HTTPException(503, "command_learner not loaded")
    n = _command_learner.run_weekly_export()
    return {"exported": n}


@app.get("/task/history")
async def task_history(request: Request, query: str = ""):
    """Get history of past task attempts for debugging."""
    verify_hud_session(request)
    if not _memory_db:
        return {"history": []}
    history = _memory_db.get_task_history(query or "click", limit=10)
    return {"history": history}


if __name__ == "__main__":
    print(f"\n🤖 WISDOM Jarvis Agent starting...")
    if SECRET_KEY:
        pairing_code = _issue_hud_pairing_code()
        print(f"   HUD pairing code (one use, 15 min): {pairing_code}")
    else:
        print("   HUD pairing unavailable: set WISDOM_AGENT_SECRET in .env")
    print(f"   Platform  : {PLATFORM}")
    print(f"   GUI control: {'✓' if PYAUTOGUI_OK else '✗  pip install pyautogui'}")
    print(f"   Monitoring : {'✓' if PSUTIL_OK else '✗  pip install psutil'}")
    print(f"   Clipboard  : {'✓' if PYPERCLIP_OK else '✗  pip install pyperclip'}")

    # Load all Wisdom intelligence modules
    _load_wisdom_modules()

    # Check phone
    ok, out = adb(["devices"])
    print(f"   Phone (ADB): {'✓ connected' if 'device' in out else '✗  run: adb connect <phone-ip>:5555'}")

    threading.Thread(target=start_ngrok, daemon=True).start()

    # Floating orb — always-on, no button click needed
    if os.getenv("WISDOM_FLOATING_ORB", "1") != "0":
        try:
            _floating_orb_show()
            print("   Floating orb: ✓ started — say 'Hey Wisdom' anytime")
        except Exception as e:
            print(f"   Floating orb: ✗ {e}")

    # Register HUD global hotkey Ctrl+Alt+H
    try:
        from jarvis_hud import register_global_hotkey
        threading.Thread(target=register_global_hotkey, daemon=True).start()
    except Exception:
        pass

    # Startup greeting + HUD (runs in background after 3s)
    try:
        from startup_greeting import run_startup_briefing
        run_startup_briefing(open_hud=True)
        print("   Startup briefing: ✓ scheduled (speaks in 3s)")
    except Exception as e:
        print(f"   Startup briefing: ✗ {e}")

    time.sleep(2)
    print(f"\n   HUD available at: http://localhost:{AGENT_PORT}/hud")
    print(f"   Toggle HUD: Ctrl+Alt+H\n")
    uvicorn.run(app, host=AGENT_HOST, port=AGENT_PORT, log_level="warning")
