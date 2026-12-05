"""
Wisdom AI — Startup Greeting & Daily Briefing
===============================================
Runs when wisdom_agent.py starts (laptop turns on / agent launched).

What it does:
  1. Checks time of day → personalised greeting (Good morning / afternoon / evening)
  2. Pulls from memory_db: tasks completed yesterday, pending tasks, reminders
  3. Fetches news: local (Rajasthan/Nagaur), national (India), international, finance, space
  4. Gets weather for Nagaur
  5. Speaks a natural briefing via ElevenLabs/pyttsx3
  6. Opens the JARVIS HUD dashboard window

Greeting example (morning):
  "Good morning Mukesh. It's Tuesday, June 24th. You have 3 pending tasks from yesterday.
   In Rajasthan, temperatures are expected to hit 42 degrees today.
   Markets opened slightly lower — Sensex down 0.3%.
   You asked me to remind you about the Wisdom AI deployment at 11 AM.
   Ready when you are, sir."
"""

from __future__ import annotations

import os
import re
import json
import time
import threading
from datetime import datetime, timezone, timedelta
from typing import Optional

try:
    import httpx
    HTTPX_OK = True
except ImportError:
    HTTPX_OK = False

try:
    from monitoring.logger import get_logger
    logger = get_logger("sentient.greeting")
except Exception:
    import logging
    logger = logging.getLogger("sentient.greeting")

ELEVEN_KEY = os.getenv("ELEVENLABS_API_KEY", "")
NEWS_KEY   = os.getenv("NEWS_API_KEY", "")
WEATHER_KEY = os.getenv("OPENWEATHER_API_KEY", "")

USER_NAME  = os.getenv("WISDOM_USER_NAME", "Sir")
USER_CITY  = os.getenv("WISDOM_USER_CITY", "Nagaur")
USER_STATE = os.getenv("WISDOM_USER_STATE", "Rajasthan")


# ── Time-aware greeting ────────────────────────────────────────────────────────

def _time_greeting() -> str:
    hour = datetime.now().hour
    if hour < 12:
        return "Good morning"
    elif hour < 17:
        return "Good afternoon"
    elif hour < 21:
        return "Good evening"
    return "Good night"


def _format_date() -> str:
    now = datetime.now()
    return now.strftime("%A, %B %-d")   # e.g. "Tuesday, June 24"


# ── Memory: previous tasks / pending ──────────────────────────────────────────

def _get_task_summary() -> str:
    try:
        from memory_db import _get_conn, _DB_LOCK
        import sqlite3

        with _DB_LOCK:
            conn = _get_conn()
            try:
                # Tasks completed in last 24 hours
                yesterday = time.time() - 86400
                completed = conn.execute(
                    """SELECT COUNT(*) FROM commands
                       WHERE ts > ? AND success=1""",
                    (yesterday,)
                ).fetchone()[0]

                # Most recent commands for context
                recent = conn.execute(
                    """SELECT raw_text FROM commands
                       WHERE ts > ? AND success=1
                       ORDER BY ts DESC LIMIT 5""",
                    (yesterday,)
                ).fetchall()
                recent_texts = [r[0] for r in recent if r[0]]

                # Failed tasks
                failed = conn.execute(
                    """SELECT COUNT(*) FROM commands
                       WHERE ts > ? AND success=0""",
                    (yesterday,)
                ).fetchone()[0]

                return {
                    "completed": completed,
                    "failed":    failed,
                    "recent":    recent_texts,
                }
            finally:
                conn.close()
    except Exception:
        return {"completed": 0, "failed": 0, "recent": []}


# ── Weather ───────────────────────────────────────────────────────────────────

def _get_weather(city: str = USER_CITY) -> str:
    if not HTTPX_OK:
        return ""
    try:
        if WEATHER_KEY:
            r = httpx.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={"q": f"{city},IN", "appid": WEATHER_KEY,
                        "units": "metric", "lang": "en"},
                timeout=8,
            )
            if r.status_code == 200:
                d = r.json()
                temp = round(d["main"]["temp"])
                desc = d["weather"][0]["description"]
                return f"{city}: {temp}°C, {desc}"

        # Fallback: wttr.in (no API key needed)
        r = httpx.get(
            f"https://wttr.in/{city}?format=3",
            headers={"User-Agent": "WisdomAI/2.0"},
            timeout=8,
        )
        if r.status_code == 200:
            return r.text.strip()
    except Exception:
        pass
    return ""


# ── News fetcher ───────────────────────────────────────────────────────────────

def _fetch_rss(url: str, limit: int = 3) -> list[str]:
    """Fetch headlines from an RSS feed (no API key needed)."""
    if not HTTPX_OK:
        return []
    try:
        r = httpx.get(url, timeout=10,
                      headers={"User-Agent": "WisdomAI/2.0 RSS Reader"})
        if r.status_code != 200:
            return []
        titles = re.findall(r"<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>", r.text)
        # Skip first (feed title)
        return [t.strip() for t in titles[1:limit+1] if t.strip() and len(t) > 10]
    except Exception:
        return []


def _get_news() -> dict[str, list[str]]:
    """
    Fetch news from multiple free RSS sources.
    Returns dict of category → list of headlines.
    """
    categories = {}

    # National (India)
    india = []
    india += _fetch_rss("https://feeds.feedburner.com/ndtvnews-top-stories", 3)
    india += _fetch_rss("https://timesofindia.indiatimes.com/rssfeedstopstories.cms", 2)
    categories["india"] = india[:4]

    # Rajasthan / Local
    local = []
    local += _fetch_rss("https://www.patrika.com/rss/rajasthan-news.xml", 3)
    local += _fetch_rss("https://feeds.feedburner.com/ndtvnews-rajasthan", 2)
    categories["rajasthan"] = local[:3]

    # International
    intl = []
    intl += _fetch_rss("https://feeds.bbci.co.uk/news/world/rss.xml", 3)
    intl += _fetch_rss("http://rss.cnn.com/rss/edition_world.rss", 2)
    categories["world"] = intl[:3]

    # Finance
    finance = []
    finance += _fetch_rss("https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms", 3)
    finance += _fetch_rss("https://feeds.feedburner.com/moneycontrol/NzSN", 2)
    categories["finance"] = finance[:3]

    # Technology
    tech = []
    tech += _fetch_rss("https://feeds.feedburner.com/techcrunch/startups", 2)
    tech += _fetch_rss("https://www.theverge.com/rss/index.xml", 2)
    categories["tech"] = tech[:3]

    # Space & Science
    space = []
    space += _fetch_rss("https://www.nasa.gov/rss/dyn/breaking_news.rss", 2)
    space += _fetch_rss("https://www.sciencedaily.com/rss/top/science.xml", 2)
    categories["space"] = space[:3]

    # Remove empty categories
    return {k: v for k, v in categories.items() if v}


# ── Briefing generator ─────────────────────────────────────────────────────────

_FAILURE_MARKERS = ("\U0001F512", "\U0001F50C", "\u26a0", "All configured providers")


def _priv(text: str) -> str:
    """Mark text private so the privacy gateway withholds it from cloud models."""
    try:
        from backend.privacy.gateway import private_block
        return private_block(text)
    except Exception:
        return ""  # gateway unavailable -> never send private text anywhere


def _router_available() -> bool:
    try:
        from backend.providers.router import get_router  # noqa: F401
        return True
    except Exception as e:
        logger.debug(f"AIRouter unavailable for briefing: {e}")
        return False


def _llm_briefing(prompt: str) -> Optional[str]:
    """One short generation via AIRouter (consent, redaction and self-hosted routing apply)."""
    try:
        from backend.providers.router import get_router
        text = (get_router().generate(prompt, task_type="fast", temperature=0.7,
                                      max_tokens=200, domain="general") or "").strip()
    except Exception as e:
        logger.debug(f"LLM briefing failed: {e}")
        return None
    if not text or text.startswith(_FAILURE_MARKERS):
        return None
    return text


def generate_briefing() -> str:
    """
    Build the full startup briefing text using LLM + real data.
    Returns spoken text for TTS.
    """
    greeting = _time_greeting()
    date_str = _format_date()
    tasks    = _get_task_summary()
    weather  = _get_weather()
    news     = _get_news()

    # Build data summary for LLM
    task_note = ""
    if tasks["completed"] > 0:
        task_note = f"Yesterday you completed {tasks['completed']} tasks."
        if tasks["recent"]:
            task_note += f" Recent: {', '.join(tasks['recent'][:3])}."
    if tasks["failed"] > 0:
        task_note += f" {tasks['failed']} tasks need attention."

    news_summary = []
    for cat, headlines in list(news.items())[:4]:
        if headlines:
            news_summary.append(f"{cat.title()}: {headlines[0]}")

    if not _router_available():
        # Simple fallback without LLM
        parts = [f"{greeting} {USER_NAME}. It's {date_str}."]
        if weather:
            parts.append(f"Weather in {USER_CITY}: {weather}.")
        if task_note:
            parts.append(task_note)
        if news_summary:
            parts.append("Top headlines: " + " | ".join(news_summary[:3]))
        parts.append("Wisdom AI is ready. How can I help you today, sir?")
        return " ".join(parts)

    # LLM-generated natural briefing
    prompt = f"""Generate a natural, conversational startup briefing for a personal AI assistant.
Tone: professional, warm, like JARVIS from Iron Man. Concise — under 120 words total.
Do NOT use bullet points. Speak naturally as if talking.

DATA:
- Greeting: {greeting}, {USER_NAME}
- Date: {date_str}
- Weather: {weather or 'unavailable'}
- Tasks: {_priv(task_note) or 'No tasks from yesterday'}
- Headlines: {chr(10).join(news_summary[:4]) or 'No news available'}

Generate the briefing now. End with: "Ready when you are, sir." """

    text = _llm_briefing(prompt)
    if text:
        return text

    # Fallback
    return (f"{greeting} {USER_NAME}. It's {date_str}. "
            f"{task_note} {weather}. "
            "Wisdom AI is ready. Say Hey Wisdom to give me a command.")


# ── TTS speaker ───────────────────────────────────────────────────────────────

def speak_briefing(text: str) -> None:
    """Speak the briefing via ElevenLabs or pyttsx3."""
    if ELEVEN_KEY and HTTPX_OK:
        try:
            r = httpx.post(
                "https://api.elevenlabs.io/v1/text-to-speech/21m00Tcm4TlvDq8ikWAM/stream",
                headers={"xi-api-key": ELEVEN_KEY, "Content-Type": "application/json"},
                json={
                    "text": text[:1000],
                    "model_id": "eleven_turbo_v2",
                    "voice_settings": {"stability": 0.55, "similarity_boost": 0.75},
                },
                timeout=20,
            )
            if r.status_code == 200:
                import tempfile, subprocess
                tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
                tmp.write(r.content)
                tmp.close()
                if os.name == "nt":   # Windows
                    subprocess.Popen(
                        ["powershell", "-c",
                         f"(New-Object Media.SoundPlayer '{tmp.name}').PlaySync()"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    ).wait()
                return
        except Exception as e:
            logger.debug(f"ElevenLabs TTS failed: {e}")

    # Fallback: pyttsx3
    try:
        import pyttsx3
        eng = pyttsx3.init()
        voices = eng.getProperty("voices")
        for v in voices:
            if "zira" in v.name.lower() or "english" in v.name.lower():
                eng.setProperty("voice", v.id)
                break
        eng.setProperty("rate", 160)
        eng.setProperty("volume", 0.95)
        eng.say(text)
        eng.runAndWait()
    except Exception as e:
        logger.debug(f"pyttsx3 TTS failed: {e}")


# ── Public entry point ────────────────────────────────────────────────────────

def run_startup_briefing(open_hud: bool = True) -> None:
    """
    Called on wisdom_agent.py launch.
    Generates briefing, speaks it, opens HUD.
    Runs in background thread so agent starts immediately.
    """
    def _run():
        time.sleep(3)   # wait for agent to fully start
        try:
            text = generate_briefing()
            logger.info(f"Startup briefing: {text[:100]}...")

            # Open HUD first (visual), then speak
            if open_hud:
                try:
                    from jarvis_hud import open_hud as _open_hud
                    threading.Thread(target=_open_hud, daemon=True).start()
                    time.sleep(1)
                except Exception as e:
                    logger.debug(f"HUD open failed: {e}")

            speak_briefing(text)
        except Exception as e:
            logger.error(f"Startup briefing failed: {e}")

    threading.Thread(target=_run, daemon=True, name="startup-briefing").start()


def get_briefing_data() -> dict:
    """
    Return all briefing data as JSON for the HUD dashboard.
    Called by the /hud/data API endpoint.
    """
    weather = _get_weather()
    news    = _get_news()
    tasks   = _get_task_summary()

    return {
        "greeting":  f"{_time_greeting()}, {USER_NAME}",
        "date":      datetime.now().strftime("%A, %d %B %Y"),
        "time":      datetime.now().strftime("%H:%M"),
        "weather":   weather,
        "news":      news,
        "tasks":     tasks,
        "user_name": USER_NAME,
        "user_city": USER_CITY,
    }
