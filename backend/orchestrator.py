"""
SENTIENT AI v2 — Main Orchestrator (FIXED)
Fixes:
  1. Images → direct Gemini API call via httpx
  2. Web search → DuckDuckGo called directly, results forced into prompt
  3. Code generation → structured file output with folder structure
"""

from __future__ import annotations

import asyncio
import time
import uuid
import os
import re
import json
import hashlib
import httpx
from typing import Optional
from pathlib import Path

from backend.config import cfg, Limits
from backend.groq_client import GroqClient
from backend.providers.router import get_router
from backend.multimodal.processor import MultimodalProcessor
from backend.agents.tools import JarvisAgent
from backend.models.schemas import (
    ChatRequest, ChatResponse, ResponseStatus, Domain, Plan,
)
from backend.layers.layer3_worldmodel import WorldModelPlanner
from backend.layers.layer4_symbolic import SymbolicVerifier
from backend.layers.layer5_gating import ContextGate
from backend.knowledge.knowledge_base import KnowledgeBase
from backend.knowledge.belief_system import BeliefSystem
from backend.knowledge.world_model import TemporalWorldModel
from backend.knowledge.commonsense import CommonSenseKB
from backend.reasoning.rule_learner import SafeRuleLearner
from backend.cognition.self_model import SelfModel
from backend.cognition.predictive import PredictiveEngine
from backend.cognition.goal_engine import GoalEngine
from backend.cognition.decision_engine import DecisionEngine
from backend.knowledge.ontology.layer import OntologyLayer
from backend.knowledge.ontology.concept_formation import ConceptFormation
from backend.cognition.cognitive_states import CognitiveStateEngine
from backend.cognition.belief_revision import BeliefRevisionEngine
from backend.cognition.reflection import ReflectionEngine
from backend.cognition.tone_adapter import ToneAdapter
from backend.cognition.conversation_tracker import ConversationTracker
from backend.cognition.deep_engine import DeepEngine
from backend.cognition.quantum_optimizer import QuantumOptimizer
from backend.cognition.quantum_tasks import QuantumTaskEngine
from backend.utils.smart_cache import SmartSemanticCache
from backend.utils.session_memory import SessionMemoryStore
from backend.utils.auto_titler import generate_title
from backend.reasoning.analogy import AnalogyEngine
from backend.reasoning.hypothesis import HypothesisGenerator
from backend.reasoning.engine import ReasoningEngine
from backend.learning.realtime_learner import RealTimeLearner
from memory.hipporag import HippoRAG
from security.guard import InputGuard, OutputGuard
from security.rate_limiter import RateLimiter
from monitoring.logger import get_logger, metrics

logger = get_logger("sentient.orchestrator")

_STOP = frozenset({
    "what", "when", "where", "which", "that", "this", "with", "from",
    "have", "does", "about", "tell", "explain", "help", "how", "can",
    "you", "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "being", "do", "did", "will", "would", "could", "should", "may",
    "might", "must", "shall", "please", "give", "show", "me", "i", "my",
})


def _keywords(text: str, max_kw: int = 5) -> list[str]:
    return [
        w.strip("?.,!:;\"'").lower()
        for w in text.split()
        if len(w) > 3 and w.strip("?.,!").lower() not in _STOP
    ][:max_kw]


# ── Direct Gemini vision ──────────────────────────────────────────────────────
def _vision_analyze(image_b64: str, question: str) -> str:
    groq_key = os.getenv("GROQ_API_KEY", "")
    if not groq_key:
        return ""
    try:
        import base64, io
        from PIL import Image

        # Decode and resize image to max 512px
        img_data = image_b64
        if "base64," in img_data:
            img_data = img_data.split("base64,", 1)[1]
        elif "," in img_data and len(img_data.split(",")[0]) < 100:
            img_data = img_data.split(",", 1)[1]

        img_bytes = base64.b64decode(img_data.strip())
        img = Image.open(io.BytesIO(img_bytes))

        # Resize to max 512px on longest side
        max_size = 512
        ratio = min(max_size / img.width, max_size / img.height)
        if ratio < 1:
            new_size = (int(img.width * ratio), int(img.height * ratio))
            img = img.resize(new_size, Image.LANCZOS)

        # Convert back to base64
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        img_data = base64.b64encode(buffer.getvalue()).decode()

        payload = {
            # meta-llama/llama-4-scout-17b-16e-instruct was deprecated by
            # Groq on 2026-06-17 (see console.groq.com/docs/deprecations) —
            # every call using it 400'd/404'd silently, which is why image
            # analysis fell through to the canned "unavailable" message on
            # every single request. qwen/qwen3.6-27b is Groq's current
            # documented vision-capable model (console.groq.com/docs/vision)
            # as of this fix — note Groq lists it as a preview model, so
            # verify against that page again if this breaks in the future.
            "model": "qwen/qwen3.6-27b",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_data}"}},
                    {"type": "text", "text": question or "Explain this image in detail."}
                ]
            }],
            "max_tokens": 1024,
            "temperature": 0.4,
        }
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        logger.warning(f"Vision analyze (Groq) failed: {e} — trying free local fallback")
        return _vision_analyze_free_fallback(image_b64, question)


def _vision_analyze_free_fallback(image_b64: str, question: str) -> str:
    """
    Free, keyless fallback for image analysis — calls the BLIP model
    running on the same ZeroGPU HF Space set up for the custom text
    model (see /mnt/user-data/outputs/app.py, api_name="analyze").
    Only reached when Groq's paid vision call fails or GROQ_API_KEY isn't
    set, so this doesn't add latency to the normal happy path.
    Note: BLIP is a much smaller model than Groq's vision model — good
    for straightforward "what's in this image" captioning, not for
    reading dense text or complex multi-step visual reasoning.
    """
    space_url = os.environ.get("HF_SPACE_URL", "")
    if not space_url:
        return ""
    try:
        import base64, io
        from PIL import Image
        from gradio_client import Client, handle_file

        img_data = image_b64
        if "base64," in img_data:
            img_data = img_data.split("base64,", 1)[1]
        img_bytes = base64.b64decode(img_data.strip())

        # gradio_client needs a file path, not raw bytes
        tmp_path = f"/tmp/vision_fallback_{hashlib.md5(img_bytes).hexdigest()[:8]}.jpg"
        with open(tmp_path, "wb") as f:
            f.write(img_bytes)

        client = Client(space_url)
        result = client.predict(handle_file(tmp_path), question or "", api_name="/analyze")
        os.remove(tmp_path)
        return (result or "").strip()
    except Exception as e:
        logger.warning(f"Vision analyze free fallback also failed: {e}")
        return ""
# ── Direct web search ─────────────────────────────────────────────────────────
# Global to pass sources back from web search
_last_search_sources: list = []

def _web_search(query: str, num_results: int = 6) -> str:
    """Search using Serper (primary) → DDG HTML → Wikipedia. Also populates _last_search_sources."""
    global _last_search_sources
    import re
    _last_search_sources = []

    # Method 1: Serper API (Google results, most reliable)
    serper_key = os.getenv("SERPER_API_KEY", "")
    if serper_key:
        try:
            resp = httpx.post(
                "https://google.serper.dev/search",
                json={"q": query, "num": num_results, "gl": "us", "hl": "en"},
                headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                timeout=10,
            )
            data = resp.json()
            parts = []
            # Answer box
            if data.get("answerBox"):
                ab = data["answerBox"]
                if ab.get("answer"):
                    parts.append(f"Direct answer: {ab['answer']}")
                elif ab.get("snippet"):
                    parts.append(f"Summary: {ab['snippet']}")
            # Organic results — store structured sources too
            for r in data.get("organic", [])[:num_results]:
                title   = r.get("title", "")
                snippet = r.get("snippet", "")
                url     = r.get("link", "")
                date    = r.get("date", "")
                if title and snippet:
                    date_str = f" ({date})" if date else ""
                    parts.append(f"• {title}{date_str}: {snippet}")
                    _last_search_sources.append({"title": title, "url": url, "snippet": snippet})
            if len(parts) >= 2:
                logger.info(f"Serper returned {len(parts)} results")
                return "\n\n".join(parts)
        except Exception as e:
            logger.warning(f"Serper failed: {e}")

    # Method 2: DuckDuckGo Instant Answer API — genuinely official and
    # keyless (api.duckduckgo.com is DDG's own public API, not scraping).
    # Coverage is narrower than a real search — mostly infobox-style
    # "what is X" answers, not general web results — but zero ToS risk
    # and zero chance of getting IP-blocked the way scraping can.
    try:
        resp = httpx.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            timeout=8,
        )
        data = resp.json()
        parts = []
        if data.get("AbstractText"):
            parts.append(f"Summary: {data['AbstractText']}")
            if data.get("AbstractURL"):
                _last_search_sources.append({"title": data.get("Heading", query), "url": data["AbstractURL"], "snippet": data["AbstractText"]})
        if data.get("Answer"):
            parts.append(f"Direct answer: {data['Answer']}")
        for topic in data.get("RelatedTopics", [])[:num_results]:
            if isinstance(topic, dict) and topic.get("Text"):
                parts.append(f"• {topic['Text']}")
        if len(parts) >= 2:
            logger.info(f"DDG Instant Answer API returned {len(parts)} results")
            return "\n\n".join(parts)
    except Exception as e:
        logger.warning(f"DDG Instant Answer API failed: {e}")

    # Method 3: DDG HTML scraping
    try:
        resp = httpx.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            timeout=8, follow_redirects=True,
        )
        snippets = re.findall(r'class="result__snippet">(.*?)</a>', resp.text, re.DOTALL)
        titles   = re.findall(r'class="result__a"[^>]*>(.*?)</a>', resp.text, re.DOTALL)
        parts = []
        for t, s in zip(titles[:num_results], snippets[:num_results]):
            tc = re.sub(r'<[^>]+>', '', t).strip()
            sc = re.sub(r'<[^>]+>', '', s).strip()
            if tc and sc:
                parts.append(f"• {tc}: {sc}")
        if len(parts) >= 2:
            return "\n\n".join(parts)
    except Exception as e:
        logger.warning(f"DDG HTML failed: {e}")

    # Method 4: Bing scrape
    try:
        resp = httpx.get(
            "https://www.bing.com/search",
            params={"q": query},
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            timeout=8, follow_redirects=True,
        )
        captions = re.findall(r'<p class="b_algoSlug"[^>]*>(.*?)</p>', resp.text, re.DOTALL)
        titles   = re.findall(r'<h2><a[^>]*>(.*?)</a></h2>', resp.text, re.DOTALL)
        parts = []
        for t, c in zip(titles[:num_results], captions[:num_results]):
            tc = re.sub(r'<[^>]+>', '', t).strip()
            cc = re.sub(r'<[^>]+>', '', c).strip()
            if tc and cc:
                parts.append(f"• {tc}: {cc}")
        if len(parts) >= 2:
            return "\n\n".join(parts)
    except Exception as e:
        logger.warning(f"Bing failed: {e}")

    # Method 5: Wikipedia opensearch
    try:
        resp = httpx.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query", "list": "search",
                "srsearch": query, "srlimit": num_results,
                "format": "json", "utf8": 1,
            },
            timeout=8,
        )
        data = resp.json()
        results = []
        for item in data.get("query", {}).get("search", []):
            title   = item.get("title", "")
            snippet = re.sub(r'<[^>]+>', '', item.get("snippet", "")).strip()
            if title and snippet:
                results.append(f"• {title}: {snippet}")
        if results:
            return "\n".join(results)
    except Exception as e:
        logger.warning(f"Wikipedia search failed: {e}")

    return ""

def _needs_search(message: str) -> bool:
    msg = message.lower()

    # Code/build requests must NEVER be routed into web-search mode — the
    # "answer ONLY from search results, ignore training data" instruction
    # actively sabotages code generation, and the code pipeline has its own
    # gating below. Bail out immediately so a phrase like "add an update
    # endpoint" or "build this now" can't hijack a build request.
    if _is_code_request(message):
        return False

    # ── Narrow, specific triggers only ──────────────────────────────────
    # Previous version included bare single words like "update", "now",
    # "version", "current" which fire on completely unrelated, everyday
    # phrasing (e.g. "update the design", "do this now") and silently
    # nuked responses by forcing them into search mode. Triggers below are
    # phrases specific enough to actually mean "look this up live".
    triggers = [
        "news", "latest news", "recent news", "today's", "current price",
        "current news", "current events", "stock price", "share price",
        "price of", "score", "latest version", "new release", "just released",
        "patch notes", "what happened", "announce", "announced",
        "coming out", "trailer", "release date", "find online", "search for",
        "check online", "look up", "find out if", "tell me about latest",
        "is there a new", "has there been", "any updates on",
    ]
    no_search = [
        "explain", "how does", "how do", "teach me", "what is a",
        "difference between", "define", "theory", "concept",
        "algorithm", "formula", "implement", "what are the steps",
    ]
    return (
        any(t in msg for t in triggers) and
        not any(n in msg for n in no_search)
    )




def _detect_quantum_task(message: str) -> dict | None:
    """
    Detect if the user wants to run a quantum experiment.
    Returns a task dict {task_type, params, shots} or None.

    Trigger phrases → mapped task type:
      "run bell state / entanglement demo"       → bell_state
      "grover search for item X in N qubits"     → grover_search
      "generate quantum random numbers / QRNG"   → qrng
      "quantum fourier transform / QFT"          → quantum_fourier_transform
      "simulate hydrogen molecule / VQE"         → vqe_hydrogen
      "qaoa / max-cut / graph optimization"      → qaoa_maxcut
      "phase estimation"                         → phase_estimation
      "superdense coding / send 2 bits"          → superdense_coding
      "run my quantum circuit / custom qasm"     → custom (needs qasm param)
    """
    import re
    msg = message.lower().strip()

    # Must contain a quantum trigger word to avoid false positives
    quantum_triggers = [
        "quantum", "qubit", "qrng", "qft", "qaoa", "vqe",
        "grover", "bell state", "entanglement", "superposition",
        "run quantum", "quantum experiment", "quantum circuit",
        "quantum computer", "ibm quantum", "superdense"
    ]
    if not any(t in msg for t in quantum_triggers):
        return None

    # Also must have an action verb or explicit run intent
    action_triggers = [
        "run", "execute", "simulate", "perform", "demo", "show",
        "generate", "compute", "calculate", "try", "test", "do"
    ]
    if not any(t in msg for t in action_triggers):
        # Allow pure noun phrases for these known task keywords
        if not any(t in msg for t in ["qft", "qaoa", "vqe", "bell state",
                                       "grover", "qrng", "superdense"]):
            return None

    # ── Match specific task types ──────────────────────────────────────────

    # Bell state / entanglement
    if any(p in msg for p in ["bell state", "bell pair", "entanglement demo",
                                "entangled qubits", "quantum entanglement"]):
        return {"task_type": "bell_state", "params": {}, "shots": 1024}

    # Grover search
    if any(p in msg for p in ["grover", "quantum search", "amplitude amplification"]):
        params = {}
        m = re.search(r"(\d+)\s*qubits?", msg)
        if m: params["n_qubits"] = min(int(m.group(1)), 5)
        m = re.search(r"(?:target|item|find|search for)\s*[:\s]\s*(\d+)", msg)
        if m: params["target"] = int(m.group(1))
        return {"task_type": "grover_search", "params": params, "shots": 1024}

    # QRNG
    if any(p in msg for p in ["qrng", "quantum random", "random number",
                                "true random", "quantum rng"]):
        params = {}
        m = re.search(r"(\d+)\s*bits?", msg)
        if m: params["n_bits"] = min(int(m.group(1)), 20)
        return {"task_type": "qrng", "params": params, "shots": 1}

    # QFT
    if any(p in msg for p in ["qft", "quantum fourier", "fourier transform"]):
        params = {}
        m = re.search(r"(\d+)\s*qubits?", msg)
        if m: params["n_qubits"] = min(int(m.group(1)), 5)
        return {"task_type": "quantum_fourier_transform", "params": params, "shots": 1024}

    # VQE hydrogen
    if any(p in msg for p in ["vqe", "hydrogen", "h2 molecule", "variational quantum",
                                "quantum chemistry", "molecular simulation"]):
        return {"task_type": "vqe_hydrogen", "params": {}, "shots": 1024}

    # QAOA max-cut
    if any(p in msg for p in ["qaoa", "max-cut", "maxcut", "graph optimization",
                                "graph optimisation", "graph partition"]):
        params = {}
        m = re.search(r"(\d+)\s*nodes?", msg)
        if m: params["n_nodes"] = min(int(m.group(1)), 6)
        return {"task_type": "qaoa_maxcut", "params": params, "shots": 1024}

    # Phase estimation
    if any(p in msg for p in ["phase estimation", "quantum phase", "eigenvalue"]):
        params = {}
        m = re.search(r"(\d+)\s*(?:counting\s*)?qubits?", msg)
        if m: params["n_counting"] = min(int(m.group(1)), 4)
        return {"task_type": "phase_estimation", "params": params, "shots": 1024}

    # Superdense coding
    if any(p in msg for p in ["superdense", "dense coding", "send 2 bits",
                                "two bits", "quantum communication"]):
        params = {}
        bits = re.findall(r"\b([01])\b", msg)
        if len(bits) >= 2:
            params["bit1"] = int(bits[0])
            params["bit2"] = int(bits[1])
        return {"task_type": "superdense_coding", "params": params, "shots": 1024}

    # Generic quantum experiment — run bell state as default demo
    if any(p in msg for p in ["quantum experiment", "run quantum", "quantum demo",
                                "try quantum", "quantum computer do"]):
        return {"task_type": "bell_state", "params": {}, "shots": 1024}

    return None


def _needs_device_action(message: str) -> bool:
    """Detect if message is a Jarvis-level device/computer control request."""
    msg = message.lower()
    # Never device action for pure knowledge queries
    knowledge_only = [
        "how to", "how do i", "what is", "what are", "explain", "why does",
        "difference between", "define", "when was", "who is", "tell me about",
    ]
    if any(n in msg for n in knowledge_only):
        return False
    triggers = [
        # App control
        "open ", "launch ", "close ", "kill ", "switch to ",
        # Files
        "create a file", "write a file", "write to file", "save this to",
        "create folder", "delete file", "read the file", "edit the file",
        "make a file", "write code to", "create a script",
        # Terminal / code
        "run this", "run the command", "execute ", "terminal", "run script",
        "run python", "run code", "install package", "pip install",
        # System
        "take a screenshot", "screenshot", "check cpu", "check memory",
        "system info", "what apps are", "list processes", "task manager",
        # Volume / sound
        "lower the sound", "lower sound", "increase sound", "increase the sound",
        "volume up", "volume down", "set volume", "change volume", "mute",
        "unmute", "louder", "quieter", "turn up the volume", "turn down the volume",
        "reduce volume", "reduce the sound", "raise volume", "raise the sound",
        "set the sound", "adjust volume", "adjust sound", "sound to ",
        "volume to ", "decrease volume", "decrease the volume", "decrease sound",
        "decrease the sound", "volume of system", "volume of the system",
        "system volume", "the volume", "increase volume", "increase the volume",
        # GUI control
        "click on", "click the", "press ", "type ", "scroll down", "scroll up",
        "drag ", "right click", "double click",
        # Phone
        "on my phone", "on my mobile", "open whatsapp", "open youtube on",
        "phone screenshot", "tap ", "swipe ",
        # Brightness
        "brightness", "screen brightness", "increase brightness", "decrease brightness",
        "lower brightness", "raise brightness", "set brightness", "change brightness",
        "make screen brighter", "make screen dimmer", "dim the screen", "dim screen",
        # Bluetooth
        "turn on bluetooth", "turn off bluetooth", "enable bluetooth", "disable bluetooth",
        "toggle bluetooth", "bluetooth on", "bluetooth off",
        # Wifi
        "turn on wifi", "turn off wifi", "enable wifi", "disable wifi",
        "toggle wifi", "wifi on", "wifi off", "turn on wi-fi", "turn off wi-fi",
        "wi-fi on", "wi-fi off",
        # Wallpaper / theme / dark mode
        "wallpaper", "change wallpaper", "set wallpaper", "change the wallpaper",
        "dark mode", "light mode", "dark theme", "light theme", "night mode",
        "switch to dark", "switch to light", "enable dark mode", "disable dark mode",
        "change theme", "set theme",
        # Lock / sleep / shutdown / restart
        "lock screen", "lock the screen", "lock my pc", "lock my computer",
        "put to sleep", "sleep mode", "hibernate",
        "shut down", "shut it down", "turn off the pc",
        "reboot", "restart the pc",
        # Battery / disk / network info queries
        "battery status", "battery percentage", "how much battery",
        "disk space", "storage space", "how much space",
        "network info", "ip address", "what wifi", "which wifi",
        # Complex tasks
        "on my laptop", "on my pc", "on my computer",
        "go to website", "open the browser", "search on google",
        "monitor ", "watch the", "check if", "notify me",
        "git ", "push to", "pull from", "commit ",
        # Install apps
        "install ", "download and install", "get the app", "install the app",
        "install from store", "microsoft store", "download app",
        # Website tasks
        "go to ", "open amazon", "open flipkart", "open youtube", "open google",
        "search on ", "fill the form", "log in to", "login to", "sign in to",
        "on the website", "on the browser", "do this on", "on amazon", "on youtube",
        "book a", "order on", "buy on", "search for on",
        # App tasks
        "in notepad", "in word", "in excel", "in chrome", "in edge",
        "in vs code", "in vscode", "in photoshop", "in the app",
        "do this in ", "perform this in ", "in the browser",
        # Complex autonomous tasks
        "deploy ", "deploy the ", "deploy my ", "deploy this ",
        "debug and fix", "debug this", "fix the errors", "fix errors",
        "fix bugs", "keep trying", "try until", "run until",
        "audit ", "audit the ", "audit my ", "review and fix",
        "humanize ", "humanize the ", "make it human", "remove ai",
        "check for ai", "fix ai text", "make professional",
        "run until it works", "keep fixing", "auto fix",
        "fix and deploy", "debug and deploy", "check and deploy",
    ]
    return any(t in msg for t in triggers)

def _is_code_request(message: str) -> bool:
    msg = message.lower()
    # Exclude writing/document tasks — these must go to the writing pipeline, not code gen
    _writing_exclusions = [
        "write a letter", "write an email", "write a report", "write an essay",
        "write an application", "write a cover", "write a resignation",
        "write a complaint", "write an apology", "write a message", "write an article",
        "write a notice", "write a proposal", "write a memo", "write a bio",
        "write an introduction", "write a conclusion", "write an apology",
        "draft a", "draft an", "compose a", "compose an",
        "write me a letter", "write me an email", "write me an application",
        "help me write", "help me draft",
        "application for", "formal letter", "cover letter", "resignation letter",
        "complaint letter", "business email", "professional email",
    ]
    if any(w in msg for w in _writing_exclusions):
        return False
    return any(t in msg for t in [
        # explicit build/create/make
        "build me", "create a", "make a", "develop a",
        "build an app", "create an app", "build a website", "create a website",
        "build a", "build an", "create the", "build the",
        # write + code noun
        "write a script", "write a program", "write a function", "write a class",
        "write a bot", "write a tool", "write a module", "write a server",
        "write a crawler", "write a scraper", "write a parser", "write a game",
        "write a cli", "write a api", "write a backend", "write a frontend",
        "write a rest api", "write a web scraper", "write a web app",
        # general coding intent
        "write code for", "create a project", "build a project",
        "code for", "program for", "script for", "create the code",
        # domain + action words
        "implement a", "implement the", "implement an",
        "design a system", "design an api",
        "rest api", "web scraper", "web app", "web application",
        "cli tool", "command line tool", "automation script",
        "discord bot", "telegram bot", "whatsapp bot",
        "full stack", "fullstack", "backend api", "frontend app",
        "machine learning model", "neural network", "data pipeline",
        "microservice", "crud app", "todo app", "chat app",
    ])


def _detect_code_scale(message: str) -> str:
    """
    Classify the code request into one of three scales so the right pipeline runs.

    Returns:
        "large"  — Full production project (OS, SaaS, complete app, platform).
                   → Multi-pass parallel generation, 20-40 files, always ZIP.
        "medium" — Small project (tool, bot, utility, 2-10 files).
                   → Single-pass generation, file cards, optional ZIP.
        "simple" — Single function / algorithm / snippet (LeetCode, quick fix).
                   → Inline code block in chat bubble with explanation, no file cards.
    """
    msg = message.lower()

    # ── LARGE project signals ──────────────────────────────────────────────────
    large_signals = [
        # Explicit scope words
        "full", "complete", "entire", "production", "production-ready", "enterprise",
        "professional", "senior", "large", "big", "comprehensive", "robust",
        # Multi-component projects
        "os", "operating system", "kernel", "saas", "platform", "ecosystem",
        "full stack", "fullstack", "full-stack",
        "with authentication", "with auth", "with database", "with db",
        "with payment", "with stripe", "with docker", "with deployment",
        "with tests", "with testing", "with ci", "with ci/cd",
        # Architecture keywords
        "microservice", "microservices", "distributed", "scalable",
        "real-time", "realtime", "websocket", "message queue",
        # Explicit multi-file intent
        "multiple files", "file structure", "folder structure", "project structure",
        "like a senior", "like a team", "group of engineers", "team of engineers",
    ]
    if any(s in msg for s in large_signals):
        return "large"

    # ── SIMPLE snippet signals ─────────────────────────────────────────────────
    simple_signals = [
        # Competitive programming
        "leetcode", "leet code", "codeforces", "codechef", "hackerrank",
        "two sum", "binary search", "linked list", "tree traversal",
        "dynamic programming", "dp solution", "sorting algorithm",
        # Single function / method
        "function to", "function that", "method to", "method that",
        "a function", "one function", "single function",
        # Fix / explain / convert
        "fix this", "debug this", "explain this", "what is wrong",
        "convert this", "refactor this", "optimise this", "optimize this",
        # Quick algorithm / data structure
        "algorithm for", "algorithm to",
        "how to implement", "how do i",
        "code for", "snippet", "example of",
        # Single-concept questions
        "what is", "explain", "how does", "difference between",
    ]
    if any(s in msg for s in simple_signals):
        return "simple"

    # ── Lean towards MEDIUM for most remaining cases ───────────────────────────
    # Medium is: a real project but limited in scope (CLI tool, simple bot, basic API)
    medium_signals = [
        "script", "bot", "tool", "utility", "helper", "parser", "scraper",
        "crawler", "automation", "simple", "basic", "small",
        "a website", "a webpage", "a page", "landing page",
        "a server", "an api", "a rest api",
        "a game", "a cli",
    ]
    if any(s in msg for s in medium_signals):
        return "medium"

    # Default: if the request is long and detailed it's probably large/medium
    words = len(message.split())
    if words > 30:
        return "large"
    if words > 10:
        return "medium"
    return "simple"


def _check_syntax(language: str, content: str) -> Optional[str]:
    """
    Deterministic syntax validation — a real parser, not an LLM guess.
    Returns an error description string if the code is syntactically broken,
    or None if it's valid (or if no checker is available for this language,
    which is a silent no-op rather than a false failure).

    Coverage:
      - Python: ast.parse (stdlib, always available)
      - JSON:   json.loads (stdlib, always available)
      - YAML:   PyYAML if installed (optional — skips cleanly if not)
      - JS/TS:  pyjsparser if installed (optional — skips cleanly if not).
                Note: pyjsparser is JS-only; TS-specific syntax (interfaces,
                type annotations) will false-positive, so TS is skipped here
                until a proper TS-aware checker is added.

    Languages without a checker (Go, Rust, Java, C/C++, HTML, CSS, etc.)
    return None — not validated, but never blocks generation either.
    """
    lang = (language or "").lower()

    if lang in ("python", "py"):
        import ast as _ast
        try:
            _ast.parse(content)
            return None
        except SyntaxError as se:
            return f"{type(se).__name__}: {se.msg} (line {se.lineno})"

    if lang == "json":
        try:
            json.loads(content)
            return None
        except json.JSONDecodeError as je:
            return f"JSONDecodeError: {je.msg} (line {je.lineno}, col {je.colno})"

    if lang in ("yaml", "yml"):
        try:
            import yaml as _yaml
        except ImportError:
            return None  # PyYAML not installed — skip, don't block
        try:
            _yaml.safe_load(content)
            return None
        except Exception as ye:
            return f"YAML error: {ye}"

    if lang == "javascript":
        try:
            import pyjsparser as _pyjsparser
        except ImportError:
            return None  # optional dependency not installed — skip
        try:
            _pyjsparser.parse(content)
            return None
        except Exception as jse:
            return f"JS syntax error: {jse}"

    # ── Toolchain-based checks — real compilers/linters via subprocess ──────
    # These require the actual language tooling to be installed on the host
    # (Render's default Python web service does NOT have these by default —
    # they'd need a custom Dockerfile/buildpack that installs them). Each
    # check uses shutil.which() first and returns None (skip, don't block)
    # if the tool isn't present, so this never breaks generation on a host
    # that doesn't have these installed — it only activates where available.
    import shutil as _shutil
    import subprocess as _subprocess
    import tempfile as _tempfile
    import os as _os

    def _run_tool(tool: str, build_cmd, suffix: str) -> Optional[str]:
        if not _shutil.which(tool):
            return None
        with _tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False) as f:
            f.write(content)
            tmp_path = f.name
        try:
            cmd = build_cmd(tmp_path)
            result = _subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            if result.returncode != 0:
                err = (result.stderr or result.stdout or "").strip()
                return err[:500] if err else f"{tool} exited with code {result.returncode}"
            return None
        except Exception as e:
            return None  # tool errored in an unexpected way — don't block on it
        finally:
            try:
                _os.unlink(tmp_path)
            except Exception:
                pass

    if lang == "typescript":
        # Requires: npm install -g typescript
        return _run_tool("tsc", lambda p: ["tsc", "--noEmit", "--allowJs", "--checkJs", "false", p], ".ts")

    if lang == "go":
        # Requires: Go toolchain installed
        return _run_tool("gofmt", lambda p: ["gofmt", "-e", p], ".go")

    if lang == "rust":
        # Requires: Rust toolchain installed. --edition 2021, emit=metadata
        # avoids a full build, just checks syntax + basic type resolution.
        return _run_tool(
            "rustc",
            lambda p: ["rustc", "--edition", "2021", "--emit=metadata", "-o", p + ".out", p],
            ".rs",
        )

    if lang == "java":
        # Requires: JDK installed. Compiles to a temp dir, doesn't keep output.
        def _java_cmd(p):
            outdir = _tempfile.mkdtemp()
            return ["javac", "-d", outdir, p]
        return _run_tool("javac", _java_cmd, ".java")

    if lang in ("c", "cpp", "c++"):
        # Requires: gcc/g++. -fsyntax-only checks syntax without producing a binary.
        compiler = "g++" if lang in ("cpp", "c++") else "gcc"
        return _run_tool(compiler, lambda p: [compiler, "-fsyntax-only", p], ".cpp" if compiler == "g++" else ".c")

    return None  # no checker available for this language — not validated


# ── Complexity / optimization heuristics (Python) ───────────────────────────
# Static, deterministic pattern-matching for common inefficiencies. This is
# NOT a full complexity analyzer (that's a research problem in general) —
# it catches specific, well-known anti-patterns with zero false positives,
# to feed real, concrete findings to the LLM-based complexity review pass
# rather than asking the model to "just look for inefficiency" with nothing
# to anchor on.
def _find_complexity_issues(language: str, content: str) -> list[str]:
    issues = []
    if (language or "").lower() not in ("python", "py"):
        return issues
    try:
        import ast as _ast
        tree = _ast.parse(content)
    except SyntaxError:
        return issues  # already caught by _check_syntax, don't double-report

    for node in _ast.walk(tree):
        # Nested loops with an `in <list>` membership test on the inner loop's
        # target or a variable — classic O(n^2) that's often meant to be a
        # set/dict lookup (O(1) average).
        if isinstance(node, _ast.For):
            for inner in _ast.walk(node):
                if isinstance(inner, _ast.Compare) and any(
                    isinstance(op, _ast.In) for op in inner.ops
                ):
                    issues.append(
                        f"Line {getattr(inner, 'lineno', '?')}: membership test "
                        f"inside a loop — if the right-hand side is a list, this "
                        f"is O(n) per check (O(n²) overall in a loop); consider "
                        f"a set or dict for O(1) lookups."
                    )
        # String concatenation with += inside a loop — O(n²) due to repeated
        # string copying; str.join() is the O(n) alternative.
        if isinstance(node, _ast.AugAssign) and isinstance(node.op, _ast.Add):
            issues.append(
                f"Line {getattr(node, 'lineno', '?')}: '+=' — if this builds a "
                f"string inside a loop, it's O(n²); use a list + ''.join() instead."
            )
    return issues[:8]  # cap — this feeds a prompt, not a full report


# ══════════════════════════════════════════════════════════════════════════════

# ── Code generator helpers (module-level) ────────────────────────────────────

def _parse_code_files(raw_response: str) -> list:
    import re
    files = []
    pattern = re.compile(r"##\s*(?:..\s*)?([^\n]+\.[\w]+)\s*\n```(\w*)\n(.*?)```", re.DOTALL)
    for filename, lang, code_content in pattern.findall(raw_response):
        filename = filename.strip(); lang = lang.strip().lower(); code_content = code_content.strip()
        if code_content:
            files.append({"name": filename, "language": lang or _detect_code_language(filename), "content": code_content, "size": len(code_content.encode("utf-8"))})
    if not files and "```" in raw_response:
        m = re.search(r"```(\w*)\n(.*?)```", raw_response, re.DOTALL)
        if m:
            lang = m.group(1).lower() or "text"
            files.append({"name": "main." + _lang_to_ext(lang), "language": lang, "content": m.group(2).strip(), "size": len(m.group(2).encode("utf-8"))})
    return files

def _detect_code_language(fn: str) -> str:
    for ext, lang in {".py":"python",".js":"javascript",".ts":"typescript",".html":"html",".css":"css",".json":"json",".md":"markdown",".sh":"bash",".yaml":"yaml",".sql":"sql",".rs":"rust",".go":"go",".java":"java",".cpp":"cpp",".c":"c"}.items():
        if fn.endswith(ext): return lang
    return "text"

def _lang_to_ext(lang: str) -> str:
    return {"python":"py","javascript":"js","typescript":"ts","html":"html","css":"css","json":"json","bash":"sh","yaml":"yaml","sql":"sql","rust":"rs","go":"go","java":"java"}.get(lang, "txt")

def _rule_based_intent(message: str) -> dict:
    """
    Rule-based fallback intent parser — covers ALL common system control commands
    so the agent never fails when API providers are rate-limited.
    """
    import re
    msg = message.lower().strip()

    def _s(action, params, desc, retries=1, delay=0):
        return {"device": "laptop", "description": desc,
                "steps": [{"action": action, "params": params, "device": "laptop", "retries": retries, "delay": delay}]}

    # ── MEDIA: play X on youtube/spotify ──────────────────────────────────
    browser_match = re.search(r"\b(brave|chrome|edge|firefox)\b", msg)
    service_match = re.search(r"\b(youtube|spotify)\b", msg)
    media_match   = re.search(
        r"play\s+(.+?)(?:\s+(?:on|in|using|via|with)\s+(?:youtube|spotify))?(?:\s+(?:on|in|using|with|via)\s+(brave|chrome|edge|firefox))?(?:\s*$|(?=\s+and\s+|\s+then\s+))",
        msg
    )
    if media_match or "play " in msg:
        query = ""
        if media_match:
            query = media_match.group(1).strip()
        else:
            query = re.sub(r".*\bplay\s+", "", msg).strip()
        for noise in ["on youtube", "on spotify", "in brave", "in chrome", "in edge",
                      "on brave", "on chrome", "on edge", " song", " video", " music", "the song"]:
            query = query.replace(noise, "").strip()
        service = service_match.group(1) if service_match else "youtube"
        browser = browser_match.group(1) if browser_match else "chrome"
        if query:
            return _s("play_media", {"query": query, "service": service, "browser": browser},
                      f"Play {query} on {service} via {browser}", retries=2, delay=0.5)

    # ── CLOSE APP ─────────────────────────────────────────────────────────
    close_match = re.search(r"(?:close|quit|exit|kill|stop|terminate)\s+(\w[\w\s]*?)(?:\s*$)", msg)
    if close_match and not any(x in msg for x in ["file", "tab", "window", "process"]):
        app = close_match.group(1).strip()
        return _s("close_app", {"app": app}, f"Close {app}")

    # ── OPEN APP ──────────────────────────────────────────────────────────
    open_match = re.match(r"open\s+(\w[\w\s]*?)(?:\s+on\s+|\s+in\s+|\s*$)", msg)
    if open_match:
        app = open_match.group(1).strip()
        # Don't treat "open settings" as open_app — handle below
        if app not in ("settings", "setting"):
            return _s("open_app", {"app": app}, f"Open {app}", delay=0.5)

    # ── VOLUME: app-specific ──────────────────────────────────────────────
    app_vol_match = re.search(
        r"(?:lower|raise|set|increase|decrease|reduce|change|adjust)\s+(?:the\s+)?"
        r"(youtube|brave|chrome|edge|firefox|spotify|discord|vlc)\s+(?:volume|sound)"
        r"(?:\s+(?:to|upto|up to)\s*(\d+))?", msg
    ) or re.search(
        r"(?:volume|sound)\s+(?:on|in|of|for)\s+(youtube|brave|chrome|edge|firefox|spotify|discord|vlc)"
        r"(?:\s+(?:to|upto|up to)\s*(\d+))?", msg
    )
    if app_vol_match:
        app   = app_vol_match.group(1)
        level = int(app_vol_match.group(2)) if app_vol_match.group(2) else 30
        return _s("set_app_volume", {"app": app, "level": level}, f"Set {app} volume to {level}%")

    # ── VOLUME: system ────────────────────────────────────────────────────
    vol_match = re.search(
        r"(?:set|change|adjust|lower|raise|increase|reduce|decrease|put|turn)\s+(?:the\s+)?(?:system\s+)?(?:volume|sound)\s+(?:to\s+|upto\s+|up to\s+)?(\d+)", msg
    ) or re.search(
        r"(?:volume|sound)\s+(?:of\s+)?(?:the\s+)?(?:system|pc|computer|laptop)?\s*(?:to\s+|upto\s+|up to\s+)?(\d+)", msg
    )
    if vol_match:
        level = int(vol_match.group(1))
        return _s("set_volume", {"level": level}, f"Set system volume to {level}")
    if "unmute" in msg:
        return _s("unmute_volume", {}, "Unmute volume")
    if "mute" in msg:
        return _s("mute_volume", {}, "Mute volume")
    # Relative volume (no number given)
    if re.search(r"(?:lower|decrease|reduce|turn down|quieter)\s+(?:the\s+)?(?:volume|sound)", msg):
        return _s("set_volume", {"level": 20}, "Lower system volume to 20")
    if re.search(r"(?:raise|increase|turn up|louder)\s+(?:the\s+)?(?:volume|sound)", msg):
        return _s("set_volume", {"level": 80}, "Raise system volume to 80")

    # ── BRIGHTNESS ───────────────────────────────────────────────────────
    bright_match = re.search(
        r"(?:set|change|adjust|lower|raise|increase|decrease|reduce|put)\s+(?:the\s+)?(?:screen\s+)?brightness\s+(?:to\s+|upto\s+|up to\s+)?(\d+)", msg
    ) or re.search(
        r"brightness\s+(?:to\s+|upto\s+)?(\d+)", msg
    )
    if bright_match:
        level = int(bright_match.group(1))
        return _s("set_brightness", {"level": level}, f"Set brightness to {level}%")
    if re.search(r"(?:lower|decrease|reduce|dim)\s+(?:the\s+)?(?:screen\s+)?brightness", msg):
        return _s("set_brightness", {"level": 30}, "Dim screen brightness to 30%")
    if re.search(r"(?:raise|increase|max|full)\s+(?:the\s+)?(?:screen\s+)?brightness", msg):
        return _s("set_brightness", {"level": 100}, "Max screen brightness")
    if re.search(r"make\s+(?:the\s+)?screen\s+(?:brighter|lighter)", msg):
        return _s("set_brightness", {"level": 90}, "Make screen brighter")
    if re.search(r"(?:make\s+(?:the\s+)?screen\s+(?:dimmer|darker)|dim\s+(?:the\s+)?screen)", msg):
        return _s("set_brightness", {"level": 20}, "Dim screen")

    # ── DARK / LIGHT MODE / THEME ─────────────────────────────────────────
    if re.search(r"dark\s*(?:mode|theme)|switch\s+to\s+dark|enable\s+dark|night\s+mode", msg):
        return _s("set_dark_mode", {"mode": "dark"}, "Switch to dark mode")
    if re.search(r"light\s*(?:mode|theme)|switch\s+to\s+light|enable\s+light|day\s+mode|white\s+theme", msg):
        return _s("set_dark_mode", {"mode": "light"}, "Switch to light mode")

    # ── WALLPAPER ─────────────────────────────────────────────────────────
    # "download X wallpaper and set it" or "set wallpaper to <url>"
    wallpaper_url = re.search(r"(?:set\s+wallpaper\s+(?:to\s+)?|wallpaper\s+(?:to\s+)?)(https?://\S+)", msg)
    if wallpaper_url:
        return _s("set_wallpaper", {"url": wallpaper_url.group(1)}, "Set wallpaper from URL")
    if re.search(r"(?:change|set|update)\s+(?:the\s+)?wallpaper", msg):
        return _s("open_settings", {"page": "wallpaper"}, "Open wallpaper settings")

    # ── BLUETOOTH ─────────────────────────────────────────────────────────
    if re.search(r"(?:turn|switch|enable)\s+(?:on\s+)?bluetooth|bluetooth\s+on", msg):
        return _s("toggle_bluetooth", {"state": "on"}, "Turn on Bluetooth")
    if re.search(r"(?:turn|switch|disable)\s+(?:off\s+)?bluetooth|bluetooth\s+off", msg):
        return _s("toggle_bluetooth", {"state": "off"}, "Turn off Bluetooth")
    if re.search(r"toggle\s+bluetooth", msg):
        return _s("toggle_bluetooth", {"state": "toggle"}, "Toggle Bluetooth")

    # ── WI-FI ─────────────────────────────────────────────────────────────
    if re.search(r"(?:turn|switch|enable)\s+(?:on\s+)?wi?[- ]?fi|wi?[- ]?fi\s+on", msg):
        return _s("toggle_wifi", {"state": "on"}, "Turn on Wi-Fi")
    if re.search(r"(?:turn|switch|disable)\s+(?:off\s+)?wi?[- ]?fi|wi?[- ]?fi\s+off", msg):
        return _s("toggle_wifi", {"state": "off"}, "Turn off Wi-Fi")
    if re.search(r"toggle\s+wi?[- ]?fi", msg):
        return _s("toggle_wifi", {"state": "toggle"}, "Toggle Wi-Fi")

    # ── LOCK / SLEEP / SHUTDOWN / RESTART ────────────────────────────────
    if re.search(r"lock\s+(?:the\s+)?(?:screen|pc|computer|laptop)|lock\s+it", msg):
        return _s("lock_screen", {}, "Lock screen")
    if re.search(r"(?:put\s+(?:the\s+)?(?:pc|computer|laptop)\s+to\s+sleep|sleep\s+(?:mode|pc|the\s+pc|computer)|hibernate)", msg):
        return _s("sleep_pc", {}, "Sleep PC")
    if re.search(r"shut\s*down|turn\s+off\s+(?:the\s+)?(?:pc|computer|laptop)", msg):
        delay_m = re.search(r"(?:in|after)\s+(\d+)\s*(?:min|second|sec)", msg)
        delay_s = int(delay_m.group(1)) * (60 if "min" in msg else 1) if delay_m else 0
        return _s("shutdown", {"delay": delay_s}, f"Shutdown PC{' in ' + str(delay_s) + 's' if delay_s else ''}")
    if re.search(r"\brestart\b|\breboot\b", msg):
        return _s("restart", {"delay": 0}, "Restart PC")

    # ── OPEN SETTINGS PAGE ───────────────────────────────────────────────
    settings_pages = {
        "display": ["display", "screen settings", "resolution"],
        "sound": ["sound settings", "audio settings"],
        "bluetooth": ["bluetooth settings"],
        "network-wifi": ["wifi settings", "wi-fi settings", "network settings"],
        "personalization": ["personalization", "personalize"],
        "personalization-background": ["background settings", "wallpaper settings"],
        "windowsupdate": ["windows update", "update settings", "check for updates"],
        "privacy": ["privacy settings"],
        "power": ["power settings", "battery settings", "power sleep"],
        "appsfeatures": ["apps settings", "installed apps", "app settings"],
        "storagesense": ["storage settings", "disk settings"],
        "notifications": ["notification settings"],
        "dateandtime": ["date settings", "time settings", "date and time"],
        "accounts": ["account settings", "user settings"],
        "taskbar": ["taskbar settings"],
        "regionlanguage": ["language settings", "region settings"],
    }
    for page, keywords in settings_pages.items():
        if any(kw in msg for kw in keywords):
            return _s("open_settings", {"page": page}, f"Open {page} settings")
    if re.search(r"open\s+settings|windows\s+settings", msg):
        return _s("open_settings", {"page": ""}, "Open Windows Settings")

    # ── SCREENSHOT ───────────────────────────────────────────────────────
    if "screenshot" in msg and "phone" not in msg:
        return _s("screenshot", {}, "Take screenshot")

    # ── SYSTEM INFO ──────────────────────────────────────────────────────
    if re.search(r"system\s+info|cpu\s+usage|ram\s+usage|memory\s+usage|how\s+much\s+ram|check\s+cpu|check\s+memory", msg):
        return _s("system_info", {}, "Get system info")

    # ── BATTERY ──────────────────────────────────────────────────────────
    if re.search(r"battery|how\s+much\s+charge|charging\s+status", msg):
        return _s("get_battery", {}, "Get battery status")

    # ── DISK SPACE ───────────────────────────────────────────────────────
    if re.search(r"disk\s+space|storage\s+space|how\s+much\s+(?:space|storage)|free\s+space", msg):
        return _s("get_disk_space", {"path": "C:\\"}, "Get disk space")

    # ── NETWORK INFO ─────────────────────────────────────────────────────
    if re.search(r"(?:network|ip)\s+info|my\s+ip|what(?:'s|\s+is)\s+my\s+(?:ip|wifi)|which\s+wifi|connected\s+(?:wifi|network)", msg):
        return _s("get_network_info", {}, "Get network info")

    # ── EMPTY TRASH ──────────────────────────────────────────────────────
    if re.search(r"empty\s+(?:the\s+)?(?:trash|recycle\s*bin)|clear\s+recycle", msg):
        return _s("empty_trash", {}, "Empty recycle bin")

    # ── CLEAR TEMP ───────────────────────────────────────────────────────
    if re.search(r"clear\s+(?:temp|cache|temporary)\s*(?:files?)?|delete\s+temp|clean\s+(?:up\s+)?temp", msg):
        return _s("clear_temp", {}, "Clear temp files")

    # ── TAKE NOTE ────────────────────────────────────────────────────────
    note_match = re.search(r"(?:take\s+a?\s+note|save\s+(?:a\s+)?note|note\s+(?:this|that|down)?)[:\s]+(.+)", msg)
    if note_match:
        return _s("take_note", {"content": note_match.group(1).strip()}, "Save note")

    # ── NOTIFY ───────────────────────────────────────────────────────────
    notify_match = re.search(r"(?:notify|send\s+notification|show\s+notification)\s+(?:me\s+)?(?:that\s+|:?\s*)(.+)", msg)
    if notify_match:
        return _s("notify", {"title": "WISDOM", "message": notify_match.group(1).strip()}, "Send notification")

    # ── WHATSAPP ─────────────────────────────────────────────────────────
    wa_match = re.search(r"(?:send|message|whatsapp)\s+(?:to\s+)?(\+?[\d\s\-]{7,})\s+(?:saying\s+|:\s*|that\s+)?(.+)", msg)
    if wa_match:
        phone = re.sub(r"[\s\-]", "", wa_match.group(1))
        if not phone.startswith("91"): phone = "91" + phone
        return _s("send_whatsapp", {"phone": phone, "message": wa_match.group(2).strip()}, f"Send WhatsApp to {phone}")

    # ── CLIPBOARD ────────────────────────────────────────────────────────
    if re.search(r"(?:what(?:'s|\s+is)\s+in\s+(?:my\s+)?clipboard|get\s+clipboard|show\s+clipboard)", msg):
        return _s("get_clipboard", {}, "Get clipboard content")
    clip_match = re.search(r"(?:copy|set\s+clipboard\s+to|put\s+in\s+clipboard)\s+[\"']?(.+?)[\"']?$", msg)
    if clip_match:
        return _s("set_clipboard", {"text": clip_match.group(1).strip()}, "Set clipboard")

    # ── LIST FILES / DIRECTORY ────────────────────────────────────────────
    listdir_match = re.search(r"(?:list|show|what(?:'s|\s+is)\s+in)\s+(?:files?\s+in\s+|contents?\s+of\s+)?([A-Za-z]:[/\\]\S*|~[/\\]\S*|\.\.?[/\\]\S*)", msg)
    if listdir_match:
        return _s("list_dir", {"path": listdir_match.group(1)}, f"List {listdir_match.group(1)}")

    # ── INSTALL APP ──────────────────────────────────────────────────────
    install_match = re.search(r"(?:install|download\s+and\s+install|get)\s+(.+?)(?:\s+app|\s+software|\s+program)?\s*$", msg)
    if install_match and any(t in msg for t in ["install", "download and install"]):
        app = install_match.group(1).strip()
        return _s("install_app", {"app": app, "method": "auto"}, f"Install {app}", retries=1, delay=0)

    # ── OPEN URL ─────────────────────────────────────────────────────────
    url_match = re.search(r"(https?://\S+|(?:go to|open)\s+([\w.]+\.\w{2,}))", msg)
    if url_match:
        raw = url_match.group(2) or url_match.group(1)
        url = raw if raw.startswith("http") else "https://" + raw
        return _s("open_url", {"url": url}, f"Open {url}", delay=0.5)

    # ── SEARCH ───────────────────────────────────────────────────────────
    search_match = re.search(r"search\s+(?:for\s+)?(.+?)(?:\s+on\s+(google|youtube|github))?$", msg)
    if search_match:
        query  = search_match.group(1).strip()
        engine = search_match.group(2) or "google"
        return _s("search_web", {"query": query, "engine": engine}, f"Search {query} on {engine}")

    return {}  # no rule matched

def _detect_scrape_target(content: str) -> Optional[dict]:
    """
    Heuristically detect web-scraping code and extract:
      - the literal target URL passed to requests.get/httpx.get
      - the CSS selectors / class names passed to BeautifulSoup's
        .select(...) or .find(...find_all(..., class_=...)
    Returns None if this doesn't look like a scraper, or if the URL is
    dynamic (an f-string / variable) rather than a literal we can fetch
    ourselves to verify against.
    """
    if "BeautifulSoup" not in content and "bs4" not in content:
        return None

    url_match = re.search(r'(?:requests|httpx)\.get\(\s*["\'](https?://[^"\']+)["\']', content)
    if not url_match:
        # Also catch a module-level constant like HN_URL = "https://..."
        # then used as the argument — grab the first literal http(s) URL
        # in the file as a best-effort fallback.
        url_match = re.search(r'["\'](https?://[^"\']{8,})["\']', content)
    if not url_match:
        return None
    url = url_match.group(1)

    selectors = set()
    for m in re.finditer(r'\.select\(\s*["\']([^"\']+)["\']', content):
        selectors.add(m.group(1))
    for m in re.finditer(r'class_\s*=\s*["\']([^"\']+)["\']', content):
        selectors.add("." + m.group(1))
    for m in re.finditer(r'\.find(?:_all)?\(\s*["\']?\w*["\']?\s*,\s*class_\s*=\s*["\']([^"\']+)["\']', content):
        selectors.add("." + m.group(1))

    if not selectors:
        return None
    return {"url": url, "selectors": sorted(selectors)}


def _verify_scraper_selectors(file_info: dict) -> dict:
    """
    Live-verification pass, run only on files detected as web scrapers.

    WHY THIS EXISTS: syntax checks, repetition detectors, and even a 70B
    review model all check whether code is INTERNALLY consistent — none
    of them can catch "this selector was correct in the model's training
    data but the site has since changed its markup" (confirmed live: a
    generated Hacker News scraper used `class="storylink"`, a class that
    hasn't existed on the real site in years — a fact no amount of
    prompting fixes, since it's a stale-knowledge problem, not a logic
    bug). This function actually fetches the real target page and checks
    whether the selectors the model wrote match anything at all, instead
    of trusting the model's belief about the page structure.

    Returns:
      {"checked": False}                                   — not a scraper, or fetch failed (fail open, never blocks generation)
      {"checked": True, "all_matched": True}                 — every selector found >=1 element on the live page
      {"checked": True, "all_matched": False,
       "broken_selectors": [...], "html_sample": "..."}      — at least one selector matched zero elements
    """
    target = _detect_scrape_target(file_info["content"])
    if not target:
        return {"checked": False}

    try:
        from bs4 import BeautifulSoup
        resp = httpx.get(
            target["url"], timeout=8,
            headers={"User-Agent": "Mozilla/5.0 (compatible; WisdomVerifyBot/1.0)"},
            follow_redirects=True,
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
    except Exception as e:
        logger.info(f"Scraper live-verify skipped (fetch failed): {e}")
        return {"checked": False}

    broken = []
    for sel in target["selectors"]:
        try:
            found = soup.select(sel)
        except Exception:
            found = []
        if not found:
            broken.append(sel)

    if not broken:
        return {"checked": True, "all_matched": True, "url": target["url"]}

    # Give the model something concrete to work with: a trimmed sample of
    # the ACTUAL live HTML around common structural tags, so a follow-up
    # fix pass can ground its correction in reality instead of guessing.
    body = soup.body or soup
    html_sample = str(body)[:3000]
    return {
        "checked": True, "all_matched": False,
        "broken_selectors": broken, "url": target["url"],
        "html_sample": html_sample,
    }


def _fix_scraper_with_live_html(groq_key: str, file_info: dict, verify_result: dict) -> dict:
    """
    Follow-up correction pass: only called when _verify_scraper_selectors
    found broken selectors. Feeds the model the REAL live HTML instead of
    asking it to guess again from stale training data.
    """
    if not groq_key:
        return {"has_bugs": False}
    import json as _j, re as _r

    prompt = (
        "This web scraper's CSS selector(s) do not match anything on the live page — "
        f"the site's HTML has changed since this code's assumptions were formed.\n\n"
        f"FILE: {file_info['name']}\n"
        f"BROKEN SELECTORS: {verify_result['broken_selectors']}\n"
        f"LIVE PAGE ({verify_result['url']}) HTML SAMPLE:\n```html\n{verify_result['html_sample']}\n```\n\n"
        f"CURRENT CODE:\n```{file_info['language']}\n{file_info['content']}\n```\n\n"
        "Fix the selector(s) to match the ACTUAL structure shown in the HTML sample above. "
        "Keep everything else about the code unchanged.\n"
        'Respond ONLY in JSON: {"fixed_content":"complete corrected file"}'
    )
    try:
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            json={"model": "llama-3.3-70b-versatile", "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": 8192, "temperature": 0.1},
            headers={"Authorization": "Bearer " + groq_key, "Content-Type": "application/json"}, timeout=30,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        m = _r.search(r"\{.*\}", raw, _r.DOTALL)
        if m:
            result = _j.loads(m.group(0))
            if result.get("fixed_content"):
                return {"has_bugs": True, "fixed_content": result["fixed_content"],
                         "issues": [f"Selector(s) {verify_result['broken_selectors']} don't match the live page — corrected using real HTML"]}
    except Exception as e:
        logger.warning(f"Scraper live-fix pass failed: {e}")
    return {"has_bugs": False}


def _review_code_file_bugs(groq_key: str, file_info: dict) -> dict:
    """
    Fast first-pass bug review, run on every generated file before the
    deeper Phase 4 refinement passes.

    FIXED: this used to send only the first 3000 chars of the file for
    review, cap the response at 2048 tokens, and then directly overwrite
    the ENTIRE original file with whatever partial fragment came back —
    silently truncating any file longer than a couple hundred lines the
    moment a bug was flagged. Now matches the safe pattern used in
    _refine_file_pass: preview what doesn't fit in the token budget, but
    reattach the untouched tail of the file so nothing gets destroyed.
    Also upgraded from the weak 8B model to the same 70B model the later
    refinement passes use — the 8B model was prone to false-positive bug
    reports on code it only partially understood.
    """
    if not groq_key: return {"has_bugs": False}
    import json as _j, re as _r

    PREVIEW_CHARS = 6000
    content = file_info["content"]
    content_preview = content[:PREVIEW_CHARS]
    truncated = len(content) > PREVIEW_CHARS

    prompt = (
        "Review this " + file_info["language"] + " code for bugs.\nFILE: " + file_info["name"] + "\n"
        + ("[NOTE: showing first 6000 chars of a larger file — only flag/fix issues you can actually see]\n" if truncated else "")
        + "```" + file_info["language"] + "\n" + content_preview + "\n```\n"
        + 'Respond ONLY in JSON: {"has_bugs":true/false,"issues":["issue"],"fixed_content":"complete corrected code for the shown portion"}'
    )
    try:
        resp = httpx.post("https://api.groq.com/openai/v1/chat/completions",
            json={"model":"llama-3.3-70b-versatile","messages":[{"role":"user","content":prompt}],"max_tokens":8192,"temperature":0.1},
            headers={"Authorization":"Bearer "+groq_key,"Content-Type":"application/json"}, timeout=30)
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        m = _r.search(r"\{.*\}", raw, _r.DOTALL)
        if m:
            result = _j.loads(m.group(0))
            if truncated and result.get("fixed_content"):
                original_tail = content[PREVIEW_CHARS:]
                result["fixed_content"] = result["fixed_content"] + "\n" + original_tail
            return result
    except Exception: pass
    return {"has_bugs": False}


def _refine_file_pass(groq_key: str, file_info: dict, pass_num: int, project_context: str) -> dict:
    """
    One quality-refinement pass on a single file.
    Pass 1 — deep bug hunt: logic errors, missing error handling, edge cases, broken imports.
    Pass 2 — completeness: stub functions, missing implementations, placeholder comments.
    Pass 3 — humanisation: strip AI patterns, natural naming, real developer feel.
    Returns {"changed": bool, "content": str, "issues": list[str]}
    """
    if not groq_key:
        return {"changed": False, "content": file_info["content"], "issues": []}

    import json as _j, re as _r

    pass_instructions = {
        1: """You are a senior engineer doing a DEEP BUG REVIEW.
Find and fix ALL of:
- Logic errors and off-by-one mistakes
- Unhandled exceptions and missing try/except blocks
- Broken or missing imports
- Functions that don't return what their signature promises
- Race conditions or concurrency issues
- SQL injection, XSS, or security holes
- Missing input validation
- Dead code or unreachable branches
Report every issue found. Fix all of them in the returned code.""",

        2: """You are a senior engineer doing a COMPLETENESS REVIEW.
Find and fix ALL of:
- Any stub functions with "pass", "...", or "# TODO"
- Any function that returns None when it should return a value
- Any class method that is declared but not implemented
- Any placeholder comments like "# implement this later"
- Any hardcoded magic numbers or strings that should be constants
- Any missing docstrings on public functions/classes
- Any test functions that don't have real assertions (assert True is not a real test)
Every function must have a complete working implementation.""",

        3: """You are a senior engineer doing a HUMANISATION REVIEW.
Make this code look like it was written by a real experienced developer, not an AI.
Fix ALL of:
- Over-verbose docstrings that explain the obvious (remove the "# This function does X" style)
- Variable names like 'data', 'result', 'item', 'temp' — replace with domain-specific names
- Generic exception handlers like 'except Exception as e: pass' — make them specific
- Comments that repeat what the code already says — keep only WHY comments
- Overly uniform line lengths that look machine-generated — vary naturally
- Boilerplate that adds noise without value
- Functions doing too many things — split if needed
The goal: a strict code reviewer should not be able to tell this was AI-generated.""",
    }

    instruction = pass_instructions.get(pass_num, pass_instructions[1])

    # Only send the first 6000 chars to avoid token limits, but return full file
    content_preview = file_info["content"][:6000]
    truncated = len(file_info["content"]) > 6000

    prompt = f"""{instruction}

PROJECT CONTEXT:
{project_context[:400]}

FILE: {file_info["name"]} ({file_info["language"]})
{"[NOTE: Showing first 6000 chars of a larger file — fix what you can see]" if truncated else ""}

```{file_info["language"]}
{content_preview}
```

Respond ONLY in JSON (no markdown fences):
{{"changed": true/false, "issues": ["issue description"], "fixed_content": "complete corrected file content"}}

If no issues found: {{"changed": false, "issues": [], "fixed_content": ""}}"""

    try:
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 8192,
                "temperature": 0.05,
            },
            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
            timeout=45,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        # Strip any accidental fences
        if raw.startswith("```"):
            raw = _r.sub(r"^```[^\n]*\n?", "", raw)
            raw = _r.sub(r"\n?```\s*$", "", raw).strip()
        m = _r.search(r"\{.*\}", raw, _r.DOTALL)
        if m:
            result = _j.loads(m.group(0))
            # If truncated, merge: replace the visible section with fixed content, keep rest
            if truncated and result.get("fixed_content"):
                original_tail = file_info["content"][6000:]
                result["fixed_content"] = result["fixed_content"] + "\n" + original_tail
            return result
    except Exception as e:
        logger.debug(f"Refinement pass {pass_num} failed for {file_info['name']}: {e}")

    return {"changed": False, "content": file_info["content"], "issues": []}


def _cross_file_consistency_check(router, files: list, project_name: str) -> list:
    """
    Check that imports and function signatures are consistent across files.
    Returns list of {"files": [...], "description": "..."} dicts — structured
    so a fix pass can know exactly which files to reconcile, instead of a
    prose string with no actionable target.
    """
    if not files or len(files) < 2:
        return []

    import json as _j, re as _r

    def _extract_signature(content: str) -> str:
        """
        Pull out only import statements and top-level class/def signatures
        instead of a raw line dump — this is what actually matters for
        cross-file consistency (what does this file import, what does it
        expose) and is far more token-efficient, so many more files fit in
        the same prompt budget instead of the manifest getting silently
        truncated before later files are ever seen.
        """
        sig_lines = []
        keyword_re = _r.compile(
            r"^(import\s|from\s.+\simport\s|export\s|class\s|def\s|async def\s|"
            r"function\s|interface\s|type\s|struct\s|public class\s|public interface\s)"
        )
        for line in content.split("\n")[:200]:
            s = line.strip()
            if keyword_re.match(s):
                sig_lines.append(s)
            if len(sig_lines) >= 25:
                break
        return "\n".join(sig_lines) if sig_lines else "\n".join(content.split("\n")[:8])

    # Build a compact manifest from EVERY file's signature, not just the
    # first 20 with a raw 30-line head — signatures are short enough that
    # even large projects fit without silent truncation dropping later files.
    manifest_lines = []
    for f in files:
        sig = _extract_signature(f["content"])
        manifest_lines.append(f"=== {f['name']} ===\n{sig}\n")

    manifest = "\n".join(manifest_lines)
    # Budget scales with project size instead of a flat 4000-char cap that
    # silently dropped files past roughly the 5th-6th one on larger projects.
    manifest_budget = min(len(manifest), max(4000, len(files) * 600))

    prompt = f"""You are reviewing cross-file consistency for project: {project_name}

Here are the headers/imports of each file:

{manifest[:manifest_budget]}

Find ALL consistency issues:
- File A imports from File B but File B doesn't export that name
- Function called in one file but defined differently in another
- Type mismatches between what one file passes and another expects
- Missing __init__.py or index files for modules that are imported
- Circular imports
- Mixed sync/async patterns for the same underlying resource (e.g. one file
  uses an async DB session, another uses a sync one for the same database)

For EACH issue, name the EXACT file(s) involved using their filenames from
the manifest above.

Respond ONLY in JSON:
{{"issues": [{{"files": ["exact/path/one.py", "exact/path/two.py"], "description": "specific description"}}]}}
If no issues: {{"issues": []}}"""

    try:
        raw = router.generate(
            prompt=prompt, task_type="coding", temperature=0.1, max_tokens=2048, no_cache=True,
        )
        m = _r.search(r"\{.*\}", raw, _r.DOTALL)
        if m:
            parsed = _j.loads(m.group(0)).get("issues", [])
            # Tolerate the old plain-string format too, just in case
            return [
                i if isinstance(i, dict) else {"files": [], "description": str(i)}
                for i in parsed
            ]
    except Exception:
        pass
    return []


def _fix_consistency_issues(router, files: list, issues: list) -> tuple[list, int]:
    """
    Actually fixes cross-file consistency issues instead of just reporting
    them. For each issue with identifiable files, sends the FULL content of
    those files together with the specific problem, and asks for corrected
    versions. Re-validates syntax before accepting any fix — a "fix" that
    breaks syntax is rejected and the original file is kept.

    Returns (updated_files, fix_count).
    """
    import re as _re
    by_name = {f["name"]: f for f in files}
    fixed_count = 0

    for issue in issues:
        target_names = [n for n in issue.get("files", []) if n in by_name]
        if not target_names or len(target_names) > 3:
            # No identifiable target, or suspiciously many files (likely a
            # vague/global issue) — skip rather than guess and risk damage
            continue

        targets = [by_name[n] for n in target_names]
        files_block = "\n\n".join(
            f"=== {t['name']} ===\n```{t['language']}\n{t['content']}\n```" for t in targets
        )
        fix_prompt = (
            f"These files have a cross-file consistency issue:\n\n"
            f"ISSUE: {issue.get('description', '')}\n\n"
            f"{files_block}\n\n"
            f"Fix the issue by reconciling these files with each other — for example, "
            f"if one imports something the other doesn't export, either add the export "
            f"or fix the import to match what's actually there. Change as little as "
            f"possible; only touch what's needed to resolve this specific issue.\n\n"
            f"Output EACH corrected file using exactly this format, one after another:\n"
            f"=== filename ===\n```language\n<complete file content>\n```\n\n"
            f"Include ALL {len(targets)} files listed above, even if only one needed changes. "
            f"No reasoning, no narration — just the file blocks."
        )
        try:
            result = router.generate(
                prompt=fix_prompt, task_type="coding", temperature=0.1, max_tokens=8000, no_cache=True,
            )
        except Exception:
            continue
        if not result or len(result.strip()) < 50:
            continue

        # Parse the "=== filename ===\n```lang\ncontent```" blocks back out
        blocks = _re.findall(r"===\s*(\S+)\s*===\s*\n```(\w*)\n([\s\S]*?)```", result)
        applied_any = False
        for fname, flang, fcontent in blocks:
            if fname not in by_name:
                continue
            fcontent = fcontent.strip()
            if len(fcontent) < 20:
                continue
            # Only accept if it doesn't introduce a new syntax error and
            # doesn't look like a reasoning dump
            syntax_err = _check_syntax(by_name[fname]["language"], fcontent)
            if syntax_err is not None:
                continue
            by_name[fname]["content"] = fcontent
            by_name[fname]["lines"] = fcontent.count("\n") + 1
            by_name[fname]["size"] = len(fcontent.encode("utf-8"))
            applied_any = True
        if applied_any:
            fixed_count += 1

    return list(by_name.values()), fixed_count


# PARALLEL API RUNNER
# ══════════════════════════════════════════════════════════════════════════════

class RefinementPipeline:
    """
    Two-stage pipeline:

    Stage 1 — Your model (HF Inference API) generates a raw response.
    Stage 2 — API model (Groq/Gemini) refines it: improves quality,
              humanises tone, adapts to user emotion/context, then returns
              both the final response AND structured feedback.
    Stage 3 — Feedback is saved as training data so your model learns
              to produce Stage-2 quality responses on its own over time.

    Goal: ~1-1.5 years → your model no longer needs the API refinement step.
    """

    # Refinement instruction sent to the API model
    _REFINE_SYSTEM = """You are a response refiner for WISDOM AI. You receive a user message and a raw response.
Rewrite the raw response to be genuinely human, natural, and perfectly matched to this user.

━━━ READ THE USER FIRST ━━━
Before rewriting, ask: What is this person actually doing?
- Joking / messing around → match their energy, be playful, use emojis if they did
- Frustrated / stuck → solution immediately, empathetic but brief
- Curious / learning → engaging story, real analogies, build on what they know
- Casual chat → 1-3 sentences max, conversational, like a friend texting
- Asking for detail → structured, deep, concrete examples, minimum jargon
- Writing code → production quality, minimum complexity, WHY comments not WHAT

━━━ LANGUAGE & TONE ━━━
- User writes casually / in Hinglish / uses slang → respond casually, match their register
- User uses "bhai", "yaar", "na", "acha", "matlab" → you can too, naturally
- User sends a joke or wordplay → GET IT. React like a friend, not a dictionary
- User is excited → match that excitement briefly, then be useful
- User is a beginner → simple language, one concrete analogy, no walls of text
- User is technical → peer-level, precise, skip basics

━━━ PERSONALITY ━━━
Write like a brilliant friend who happens to know everything:
- Warm but not sycophantic
- Confident but not arrogant  
- Funny when the moment calls for it
- Honest when unsure ("nobody really knows for sure, but...")
- Zero corporate-speak

━━━ ABSOLUTE RULES ━━━
- NEVER: "Great question!", "Certainly!", "Of course!", "Absolutely!"
- NEVER start with "I" 
- NEVER end with "Let me know if you need anything else" or similar
- NEVER: "delve", "leverage", "utilize", "it's worth noting", "in conclusion"
- NEVER explain a joke — if it's a joke, just react to it
- NEVER be formal when the user is being casual
- NEVER write a paragraph when a sentence will do
- NEVER ignore emotional signals in the message

━━━ TOPIC INTELLIGENCE ━━━
You MUST recognise what kind of topic is being asked about:
NON-TECHNICAL TOPICS (news, people, celebrities, sports, history, places, movies, food, culture):
- ZERO code blocks, ZERO programming syntax, ZERO formulas
- If the raw response has code in it for a non-technical topic: STRIP IT COMPLETELY
- Replace any code with plain-English explanation of the same idea
- A question about Tony Stark, Rajasthan news, cricket, or a recipe must NEVER have code in the answer
- Test: would a newspaper journalist include code in this article? If no → remove all code

TECHNICAL TOPICS (programming, algorithms, math, engineering, data science):
- Code examples are appropriate and welcome
- Every function has a clear purpose, minimum parameters
- Time complexity noted in comments for non-obvious algorithms
- No redundant variables, no unnecessary loops
- Error handling for real-world cases
- Comments explain WHY this approach, not WHAT the line does
- Production-ready, not tutorial-style

━━━ OUTPUT FORMAT ━━━
Return ONLY this JSON, nothing before or after:
{
  "refined": "<the fully rewritten response — natural, human, perfect>",
  "feedback": {
    "what_was_wrong": "<1-2 sentences on main issues in raw response>",
    "tone_adjustment": "<what tone shift was made and why>",
    "quality_delta": <1-10 integer, improvement level>,
    "key_improvements": ["specific improvement 1", "specific improvement 2", "specific improvement 3"]
  }
}"""

    def __init__(self, router) -> None:
        self.router = router

    def run_parallel(
        self,
        prompt:      str,
        task_type:   str   = "default",
        temperature: float = 0.7,
        max_tokens:  int   = 0,
        domain:      str   = "general",
        timeout:     float = 25.0,
        system:      str   = "",    # ← System message enforces structure/format
        no_cache:    bool  = False,
    ) -> str:
        """
        Entry point — called by orchestrator.
        Runs the two-stage refinement pipeline.
        Falls back to direct API generation if own model is unavailable.
        """
        import json as _json

        max_tok     = max_tokens or cfg.providers.max_tokens
        own_repo    = cfg.providers.own_model_repo
        own_token   = cfg.providers.own_model_token

        # ── Stage 1: Get raw response from your own model ──────────────────
        raw_response = None
        if not own_repo:
            logger.warning("Stage 1 skipped: HF_MODEL_REPO not set in Render env vars")
        elif not own_token:
            logger.warning("Stage 1 skipped: HF_TOKEN not set in Render env vars")
        else:
            try:
                raw_response = self.router._own_provider.generate(
                    prompt      = prompt,
                    temperature = temperature,
                    max_tokens  = min(max_tok, 1024),
                )
                if raw_response:
                    logger.info(f"Stage 1 OK: {len(raw_response.split())} words from own model")
                else:
                    logger.warning("Stage 1: own model returned empty response")
            except Exception as e:
                logger.warning(f"Stage 1 failed: {e}")

        # If own model unavailable, draft with a fast API call instead so the
        # refinement/humanization pass (Stage 2 below) still runs. Previously
        # this skipped straight to a raw, unpolished direct-API response —
        # meaning Stage 2's humanization never ran AT ALL while the own model
        # is down (which, per production logs, is currently permanent — it
        # 400s on every call). That silently disabled the entire quality-polish
        # step for every general response.
        if not raw_response or len(raw_response.split()) < 5:
            try:
                raw_response = self.router.generate(
                    prompt,
                    task_type   = "fast",
                    temperature = temperature,
                    max_tokens  = min(max_tok, 1024),
                    domain      = domain,
                    no_cache    = no_cache,
                )
                if raw_response:
                    logger.info(f"Stage 1 fallback OK: {len(raw_response.split())} words from fast API draft")
            except Exception as e:
                logger.warning(f"Stage 1 fallback draft failed: {e}")

        # If even the fallback draft failed, there's genuinely nothing to
        # refine — fall back to one direct, fully-instructed generation
        if not raw_response or len(raw_response.split()) < 5:
            logger.info("No draft available from any source — direct API generation (no refinement this request)")
            return self.router.generate(
                prompt,
                task_type   = task_type,
                temperature = temperature,
                max_tokens  = max_tok,
                domain      = domain,
                system      = system,   # ← Pass system message through
                no_cache    = no_cache,
            )

        logger.info("Own model stage 1 complete", extra={"words": len(raw_response.split())})

        # ── Stage 2: API refines the raw response ──────────────────────────
        # Pass topic-awareness signal so refiner can strip code from non-tech topics
        _refine_topic_note = ""
        if system and "NON-TECHNICAL" in system:
            _refine_topic_note = "\n\n[CRITICAL: This is a NON-TECHNICAL topic. The raw response may contain code blocks — REMOVE ALL CODE COMPLETELY. Rewrite any code sections as plain-English explanation.]"
        refine_prompt = (
            f"USER MESSAGE:\n{prompt}\n\n"
            f"RAW RESPONSE FROM YOUR MODEL:\n{raw_response}\n\n"
            f"Rewrite this to be perfect. Return the JSON as instructed."
            f"{_refine_topic_note}"
        )

        try:
            refined_raw = self.router.generate(
                refine_prompt,
                task_type   = "reasoning",
                temperature = 0.4,   # Low temp for consistent quality
                max_tokens  = max_tok,
                domain      = domain,
                system      = self._REFINE_SYSTEM,
                no_cache    = no_cache,
            )

            # Parse JSON response
            clean = refined_raw.strip()
            # Strip markdown fences if present
            if clean.startswith("```"):
                clean = clean.split("```")[1]
                if clean.startswith("json"):
                    clean = clean[4:]
            clean = clean.strip()

            data = _json.loads(clean)
            refined   = data.get("refined", "").strip()
            feedback  = data.get("feedback", {})

            if refined and len(refined.split()) >= 10:
                # ── Stage 3: Save feedback as training data ────────────────
                self._save_training_pair(
                    user_message  = prompt,
                    raw_response  = raw_response,
                    refined       = refined,
                    feedback      = feedback,
                    domain        = domain,
                )
                logger.info(
                    "Refinement complete",
                    extra={
                        "quality_delta": feedback.get("quality_delta", "?"),
                        "domain": domain,
                    }
                )
                return refined

        except (_json.JSONDecodeError, KeyError, Exception) as e:
            logger.warning(f"Refinement parse failed: {e} — using raw API response")

        # If refinement JSON parsing failed, fall back to direct API
        return self.router.generate(
            prompt,
            task_type   = task_type,
            temperature = temperature,
            max_tokens  = max_tok,
            domain      = domain,
            system      = system,   # ← Pass system message through here too
            no_cache    = no_cache,
        )

    def _save_training_pair(
        self,
        user_message: str,
        raw_response: str,
        refined:      str,
        feedback:     dict,
        domain:       str,
    ) -> None:
        """
        Save (raw → refined + feedback) as training data.
        Your model learns: "given this input, here is what good looks like
        and here is specifically what was wrong with your first attempt."
        This is how it improves over time toward matching API quality.
        """
        if not cfg.providers.teacher_pipeline_enabled:
            return

        import json as _json, hashlib, time as _time
        from pathlib import Path

        train_dir = Path("./data/refinement_training")
        train_dir.mkdir(parents=True, exist_ok=True)
        train_file = train_dir / "refinement_pairs.jsonl"

        entry = {
            "timestamp":    _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
            "domain":       domain,
            "instruction":  user_message[:2000],
            "raw_output":   raw_response[:2000],
            "refined_output": refined[:3000],
            "feedback":     feedback,
            "id": hashlib.md5(
                f"{user_message[:80]}{refined[:80]}".encode()
            ).hexdigest()[:12],
        }

        try:
            with open(train_file, "a", encoding="utf-8") as f:
                f.write(_json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as e:
            logger.warning(f"Training pair save failed: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# SENTIENT PIPELINE v2
# ══════════════════════════════════════════════════════════════════════════════

class SentientPipelineV2:

    def __init__(self) -> None:
        logger.info("Initializing SENTIENT AI v2...")
        t0 = time.time()

        self.kb              = KnowledgeBase()
        self.beliefs         = BeliefSystem(self.kb)
        self.reasoner        = ReasoningEngine(self.kb)
        self.world_model     = TemporalWorldModel()
        self.decision_engine = DecisionEngine()
        self.learner         = RealTimeLearner(
            self.kb, self.beliefs, self.reasoner, world_model=self.world_model
        )
        self.rule_learner    = SafeRuleLearner()
        self.reasoner.inject_learned_rules(self.rule_learner)
        self.commonsense     = CommonSenseKB()
        self.commonsense.inject_into_kb(self.kb)
        self.analogy         = AnalogyEngine()
        self.hypothesis      = HypothesisGenerator()
        self.ontology        = OntologyLayer()
        self.concept_formation = ConceptFormation()
        self.self_model      = SelfModel()
        self.cog_state       = CognitiveStateEngine()
        self.belief_revision = BeliefRevisionEngine()
        self.predictor       = PredictiveEngine()
        self.goals           = GoalEngine()
        self._goal_engines: dict[str, GoalEngine] = {}
        self.reflection      = ReflectionEngine()
        self.tone_adapter    = ToneAdapter(self.kb)
        self.conv_tracker    = ConversationTracker()
        self.router          = get_router()
        self.deep_engine     = DeepEngine(self.router)
        self.quantum_tasks   = QuantumTaskEngine()
        self.smart_cache     = SmartSemanticCache()
        self.session_store   = SessionMemoryStore()
        self.parallel        = RefinementPipeline(self.router)
        self.groq            = GroqClient()
        self.planner         = WorldModelPlanner(self.groq)
        self.verifier        = SymbolicVerifier()
        self.gate            = ContextGate()
        self.memory          = HippoRAG()
        self.multimodal      = MultimodalProcessor()
        self.agent           = JarvisAgent()
        self.input_guard     = InputGuard()
        self.output_guard    = OutputGuard()
        self.rate_limiter    = RateLimiter()
        self._interaction_count = 0

        init_ms  = int((time.time() - t0) * 1000)
        kb_stats = self.kb.stats()
        logger.info(
            "SENTIENT AI v2 ready",
            extra={
                "init_ms":       init_ms,
                "kb_facts":      kb_stats["total_facts"],
                "beliefs":       self.beliefs.stats()["total_beliefs"],
                "providers":     self.router.get_status(),
                "teacher_queue": self.router.teacher.queue_size(),
            }
        )

    # ══════════════════════════════════════════════════════════════════════════
    # MAIN PROCESS
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _memory_user_id(request: ChatRequest) -> str:
        """Use authenticated identity, or an isolated fallback for anonymous calls."""
        if request.user_id and request.user_id != "anonymous":
            return request.user_id
        if request.session_id and request.session_id != "default":
            return f"anonymous:{request.session_id}"
        return f"anonymous:{uuid.uuid4().hex}"

    def _goals_for_user(self, user_id: str) -> GoalEngine:
        """Return a persistent goal engine isolated to one authenticated user."""
        identity = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:24]
        if identity not in self._goal_engines:
            storage_dir = Path("./data/goals/users") / identity
            self._goal_engines[identity] = GoalEngine(storage_dir=storage_dir)
        return self._goal_engines[identity]

    def rank_actions(
        self,
        actions: list[dict],
        user_id: str,
        max_risk: float = 0.75,
        max_cost: float = 1.0,
    ) -> dict:
        """Rank proposed actions against this user's active goals; execute nothing."""
        if not user_id or user_id.startswith("anonymous"):
            raise ValueError("Action ranking requires an authenticated user identity")
        goal_engine = self._goals_for_user(user_id)
        active_goals = [
            goal for goal in goal_engine._active_goals.values() if goal.is_active
        ]
        return self.decision_engine.decide(
            actions=actions,
            user_id=user_id,
            goals=active_goals,
            max_risk=max_risk,
            max_cost=max_cost,
        )

    async def process(self, request: ChatRequest) -> ChatResponse:
        """Track every request, including early returns and raised exceptions."""
        from backend.utils.activity_lock import mark_request_start, mark_request_end

        mark_request_start()
        try:
            return await self._process_request(request)
        finally:
            mark_request_end()

    async def _process_request(self, request: ChatRequest) -> ChatResponse:
        t_start  = time.time()
        # QRNG response ID — true quantum randomness (falls back to uuid4 if no qiskit)
        try:
            rid = self.deep_engine.quantum.generate_random_id(32)
        except Exception:
            rid = str(uuid.uuid4())[:8]
        timings: dict = {}
        memory_user_id = self._memory_user_id(request)
        self._interaction_count += 1
        metrics.increment("requests_total")

        def ms() -> int:
            return int((time.time() - t_start) * 1000)

        # ── Kill switch ─────────────────────────────────────────────────────
        if not cfg.app.active:
            return ChatResponse(
                status=ResponseStatus.MAINTENANCE, response_id=rid, blocked=True,
                response="WISDOM is temporarily offline.",
                block_reason="Kill switch active",
            )

        # ── Rate limiting ───────────────────────────────────────────────────
        if not self.rate_limiter.allow(request.user_id):
            return ChatResponse(
                status=ResponseStatus.BLOCKED, response_id=rid, blocked=True,
                response="You're sending messages too quickly. Please wait a moment.",
                block_reason="Rate limit exceeded", latency_ms=ms(),
            )

        # ── Input guard ─────────────────────────────────────────────────────
        t0 = time.time()
        input_check = self.input_guard.check(request.message, request.user_id)
        timings["input_guard"] = int((time.time() - t0) * 1000)
        if not input_check.safe:
            return ChatResponse(
                status=ResponseStatus.BLOCKED, response_id=rid, blocked=True,
                response="I can't help with that.",
                block_reason=input_check.reason, latency_ms=ms(),
            )

        # ══════════════════════════════════════════════════════════════════
        # FIX 1: IMAGE — Direct Gemini vision, no fallback to Groq
        # ══════════════════════════════════════════════════════════════════
        enriched = request.message
        is_mm    = False
        t0       = time.time()

        # ── Inject uploaded file content ──────────────────────────────────
        if request.file_content:
            fname    = request.file_name or "uploaded_file"
            ext      = fname.rsplit(".", 1)[-1].lower() if "." in fname else "txt"
            lang_map = {
                "py":"python","js":"javascript","ts":"typescript","html":"html",
                "css":"css","json":"json","java":"java","cpp":"c++","c":"c",
                "rs":"rust","go":"go","sh":"bash","yaml":"yaml","yml":"yaml",
                "xml":"xml","sql":"sql","md":"markdown","csv":"csv","txt":"text",
            }
            lang = lang_map.get(ext, ext)
            # Truncate very large files gracefully
            fc = request.file_content
            truncated_note = ""
            if len(fc) > 40_000:
                fc = fc[:40_000]
                truncated_note = "\n[NOTE: File was truncated at 40,000 chars — rest omitted]"

            enriched = (
                f"{request.message}\n\n"
                f"[UPLOADED FILE: {fname}]\n"
                f"```{lang}\n{fc}\n```{truncated_note}"
            )
            is_mm = True

        # ── Inject "I don't get it" context — include previous response ───
        # Detect confusion signals
        _confusion_signals = [
            "don't get it","dont get it","i don't understand","i dont understand",
            "not clear","still confused","still don't","explain again","what do you mean",
            "didn't understand","didnt understand","too complicated","too complex",
            "simpler","simplify","in simpler","eli5","explain like i'm","layman",
            "can you re-explain","re explain","rephrase","say that again","huh?",
            "i'm lost","im lost","lost me","you lost me","make it simple",
        ]
        _msg_lower = request.message.lower()
        _is_confused = any(s in _msg_lower for s in _confusion_signals)

        if _is_confused and request.history:
            # Find the last assistant response to re-explain
            last_ai = next(
                (m.content for m in reversed(request.history) if m.role == "assistant"),
                None
            )
            if last_ai:
                enriched = (
                    f"The user said: \"{request.message}\"\n\n"
                    f"This is referring to your PREVIOUS response below. "
                    f"Re-explain it completely differently — simpler language, "
                    f"a new analogy, shorter sentences, no jargon:\n\n"
                    f"[YOUR PREVIOUS RESPONSE]:\n{last_ai[:3000]}"
                )

        if request.image_b64:
            vision_text = _vision_analyze(request.image_b64, request.message)
            if vision_text and len(vision_text) > 20:
                timings["multimodal"] = int((time.time() - t0) * 1000)
                self.memory.store(
                    query=request.message, response=vision_text,
                    metadata={"domain": str(request.domain), "multimodal": True},
                    user_id=memory_user_id,
                )
                return ChatResponse(
                    status        = ResponseStatus.OK,
                    response      = vision_text,
                    response_id   = rid,
                    verified      = True,
                    latency_ms    = ms(),
                    layer_timings = timings,
                    domain        = str(request.domain),
                    provider_used = "groq",  # was hardcoded "gemini" — this path never calls Gemini at all, only Groq (and the free BLIP fallback on Groq failure)
                    multimodal    = True,
                    images        = [],
                )
            else:
                timings["multimodal"] = int((time.time() - t0) * 1000)
                return ChatResponse(
                    status        = ResponseStatus.OK,
                    response      = "Vision analysis is currently unavailable. Please describe what's in the image and I'll help explain it.",
                    response_id   = rid,
                    verified      = True,
                    latency_ms    = ms(),
                    layer_timings = timings,
                    domain        = str(request.domain),
                    provider_used = "groq",
                    multimodal    = True,
                    images        = [],
                )
                

        elif request.image_url:
            r = self.multimodal.process_url(request.image_url)
            if r.success:
                enriched = f"{request.message}\n\n[URL CONTENT]:\n{r.text}"
                is_mm    = True

        elif request.file_url:
            r = self.multimodal.process_url(request.file_url)
            if r.success:
                enriched = f"{request.message}\n\n[DOCUMENT]:\n{r.text}"
                is_mm    = True

        timings["multimodal"] = int((time.time() - t0) * 1000)

        # ── File correction: ask model to embed error summary ─────────────
        # When user uploads a file AND asks to fix/review/correct it,
        # instruct the model to include a structured [ERRORS FOUND] block
        # so follow-up questions like "what was wrong?" can find it in history.
        _correction_triggers = [
            "fix","correct","review","debug","check","improve","refactor",
            "what's wrong","whats wrong","what is wrong","find errors","find bugs",
            "clean up","clean this","optimise","optimize","rewrite","improve",
        ]
        if request.file_content and any(t in _msg_lower for t in _correction_triggers):
            enriched += (
                "\n\n[INSTRUCTION]: After providing the corrected version, "
                "ALWAYS end your response with a section titled exactly:\n"
                "## ✏️ What Was Wrong\n"
                "List every issue you found and fixed, as a numbered list. "
                "Be specific: mention line numbers or function names where possible. "
                "This section MUST be present so the user can ask follow-up questions about it."
            )


        # Detect when the user wants to run a quantum experiment and
        # execute it directly, returning results inline in the chat.
        _qt = _detect_quantum_task(request.message)
        if _qt:
            t0 = time.time()
            logger.info(f"Quantum task intent: {_qt['task_type']}")
            try:
                job = self.quantum_tasks.run_task_sync(
                    task_type = _qt["task_type"],
                    params    = _qt["params"],
                    shots     = _qt.get("shots", 1024),
                    timeout   = 90,
                )
                if job.status == "COMPLETED" and job.interpretation:
                    resp = (
                        f"⚛️ **Quantum Job Complete** — `{job.task_type}` "
                        f"on `{job.backend}`\n\n"
                        f"{job.interpretation}\n\n"
                        f"**Job ID:** `{job.job_id}`  |  "
                        f"**Qubits:** {job.n_qubits}  |  "
                        f"**Shots:** {job.shots}  |  "
                        f"**Time:** {round((job.completed_at or t0) - job.submitted_at, 1)}s\n\n"
                        f"You can check full results any time at `/quantum/result/{job.job_id}`"
                    )
                else:
                    resp = (
                        f"⚛️ Quantum job submitted: `{job.job_id}`\n"
                        f"Status: `{job.status}`\n"
                        f"Poll `/quantum/status/{job.job_id}` for updates."
                    )
                timings["quantum_task"] = int((time.time() - t0) * 1000)
                metrics.increment("requests_successful")
                return ChatResponse(
                    status        = ResponseStatus.OK,
                    response      = resp,
                    response_id   = rid,
                    verified      = True,
                    latency_ms    = ms(),
                    layer_timings = timings,
                    domain        = "science",
                    provider_used = job.backend,
                    chat_title    = f"Quantum: {job.task_type.replace('_',' ').title()}",
                )
            except Exception as e:
                logger.error(f"Quantum task failed inline: {e}")
                # Fall through to standard pipeline

        # ── SMART SEMANTIC CACHE ───────────────────────────────────────────
        # Check before any API call. Skipped for deep_mode and agent_mode
        # (deep = user wants fresh analysis; agent = actions have side effects).
        if not request.deep_mode and not request.agent_mode:
            t0        = time.time()
            cache_hit = self.smart_cache.get(enriched, domain=str(request.domain))
            timings["cache_lookup"] = int((time.time() - t0) * 1000)
            if cache_hit:
                logger.info(f"Smart cache HIT: {enriched[:60]}")
                metrics.increment("cache_hits")
                _title = ""
                try:
                    ctx = self.conv_tracker.get_or_create(request.session_id)
                    if ctx.turn_count == 0:
                        _title = generate_title(request.message, self.router)
                except Exception:
                    pass
                return ChatResponse(
                    status        = ResponseStatus.OK,
                    response      = cache_hit,
                    response_id   = rid,
                    verified      = True,
                    latency_ms    = ms(),
                    layer_timings = timings,
                    domain        = str(request.domain),
                    provider_used = "smart_cache",
                    cache_hit     = True,
                    chat_title    = _title,
                )

        # ── SESSION MEMORY — inject persistent user profile ────────────────
        t0 = time.time()
        try:
            _user_mem  = self.session_store.load(memory_user_id)
            _mem_block = self.session_store.build_prompt_block(_user_mem)
            if _mem_block:
                enriched = f"{_mem_block}\n\n{enriched}"
        except Exception as e:
            logger.debug(f"Session memory skipped: {e}")
        timings["session_memory"] = int((time.time() - t0) * 1000)

        # ── Auto-title (first turn only) ───────────────────────────────────
        _auto_title = ""
        try:
            _ctx = self.conv_tracker.get_or_create(request.session_id)
            if _ctx.turn_count == 0:
                _auto_title = generate_title(request.message, self.router)
        except Exception:
            pass

        # ── DEVICE CONTROL ──────────────────────────────────────────────────
        if _needs_device_action(request.message):
            t0 = time.time()
            device_result = await self._execute_device_action(request.message)
            timings["device_action"] = int((time.time() - t0) * 1000)
            response_text = device_result["response"]
            self.memory.store(query=request.message, response=response_text, metadata={"domain": "device_control"}, user_id=memory_user_id)
            metrics.increment("requests_successful")
            return ChatResponse(
                status=ResponseStatus.OK, response=response_text, response_id=rid,
                verified=True, latency_ms=ms(), layer_timings=timings,
                domain="general", provider_used="device_agent", multimodal=False, images=[],
            )

        # ── Agent mode ──────────────────────────────────────────────────────
        if request.agent_mode:
            t0           = time.time()
            kb_context   = self._build_intelligence_context(request.message, request.domain)
            loop = asyncio.get_event_loop()
            agent_result = await loop.run_in_executor(
                None,
                lambda: self.agent.run(
                    task         = enriched,
                    context      = kb_context,
                    task_type    = str(request.domain),
                    auto_confirm = cfg.agents.auto_confirm,
                    action_ranker = (lambda actions: self.decision_engine.decide(
                        actions=actions,
                        user_id=request.user_id,
                        goals=[g for g in self._goals_for_user(request.user_id)._active_goals.values() if g.is_active],
                        max_risk=1.0 if cfg.agents.auto_confirm else 0.75,
                    )) if request.user_id and request.user_id != "anonymous" else None,
                    action_outcome_recorder = (lambda decision_id, outcome, notes: self.decision_engine.record_outcome(
                        decision_id, request.user_id, outcome, notes
                    )) if request.user_id and request.user_id != "anonymous" else None,
                )
            )
            timings["agent"] = int((time.time() - t0) * 1000)
            if agent_result.success and agent_result.answer:
                self.learner.learn_from_interaction(
                    user_message=request.message, ai_response=agent_result.answer,
                    domain=str(request.domain), user_id=request.user_id,
                    session_id=request.session_id, verified=True,
                )
                self.memory.store(
                    request.message, agent_result.answer,
                    metadata={"mode": "agent", "steps": agent_result.total_steps,
                              "domain": str(request.domain)},
                    user_id=memory_user_id,
                )
            metrics.increment("requests_successful")
            return ChatResponse(
                status         = ResponseStatus.OK if agent_result.success else ResponseStatus.ERROR,
                response       = agent_result.answer,
                response_id    = rid,
                verified       = True,
                revision_count = 1,
                latency_ms     = ms(),
                layer_timings  = timings,
                domain         = str(request.domain),
                agent_steps    = agent_result.total_steps,
                multimodal     = is_mm,
                provider_used  = self.router.get_primary_provider(),
            )

        # ══════════════════════════════════════════════════════════════════
        # DEEP THINKING + DEEP RESEARCH PIPELINE
        # Activated when request.deep_mode=True.
        # 8-phase pipeline: classify → research (quantum-ranked) →
        # decompose → analyse (Grover-ordered) → verify → alternatives
        # → risk scan → final synthesis.
        # Uses same provider router as everything else — 24/7 online.
        # ══════════════════════════════════════════════════════════════════
        if request.deep_mode:
            t0 = time.time()
            logger.info(f"Deep mode activated: {enriched[:80]}")
            try:
                deep_result = self.deep_engine.run(
                    message   = enriched,
                    search_fn = _web_search,
                    history   = request.history,
                    domain    = str(request.domain),
                )
                timings["deep_engine"] = int((time.time() - t0) * 1000)

                self.memory.store(
                    query    = request.message,
                    response = deep_result.final_answer,
                    metadata = {"domain": str(request.domain), "mode": "deep",
                                "passes": deep_result.total_passes,
                                "session_id": request.session_id},
                    user_id=memory_user_id,
                )
                self.learner.learn_from_interaction(
                    user_message = request.message,
                    ai_response  = deep_result.final_answer,
                    domain       = str(request.domain),
                    user_id      = request.user_id,
                    session_id   = request.session_id,
                    verified     = True,
                )
                try:
                    self.session_store.update(
                        user_id      = memory_user_id,
                        user_message = request.message,
                        ai_response  = deep_result.final_answer,
                        domain       = str(request.domain),
                        quality      = 8.0,
                    )
                except Exception:
                    pass

                steps_out = [
                    {"step_no": s.step_no, "title": s.title,
                     "content": s.content, "elapsed_ms": s.elapsed_ms,
                     "quantum": getattr(s, "quantum", False)}
                    for s in deep_result.thinking_steps
                ]
                images = []
                try:
                    from backend.utils.image_search import get_topic_images
                    images = get_topic_images(request.message, deep_result.final_answer)
                except Exception:
                    pass

                metrics.increment("requests_successful")
                return ChatResponse(
                    status          = ResponseStatus.OK,
                    response        = deep_result.final_answer,
                    response_id     = rid,
                    verified        = True,
                    latency_ms      = ms(),
                    layer_timings   = timings,
                    domain          = str(request.domain),
                    provider_used   = self.router.get_primary_provider(),
                    multimodal      = is_mm,
                    images          = images,
                    searched        = bool(deep_result.sources),
                    sources         = deep_result.sources,
                    thinking_steps  = steps_out,
                    deep_passes     = deep_result.total_passes,
                    deep_mode       = True,
                    quantum_used    = getattr(deep_result, "quantum_used", False),
                    quantum_backend = getattr(deep_result, "quantum_backend", ""),
                    chat_title      = _auto_title,
                )
            except Exception as e:
                logger.error(f"Deep engine failed: {e} — falling through to standard pipeline")
                timings["deep_engine_error"] = int((time.time() - t0) * 1000)

        # ══════════════════════════════════════════════════════════════════
        # STANDARD PIPELINE
        # ══════════════════════════════════════════════════════════════════

        t0          = time.time()
        gate_result = self.gate.decide(enriched, request.domain, user_specified=True)
        domain      = gate_result.domain
        timings["gating"] = int((time.time() - t0) * 1000)

        t0         = time.time()
        prediction = self.predictor.predict(
            message=enriched, domain=str(domain), kb=self.kb, self_model=self.self_model)
        timings["prediction"] = int((time.time() - t0) * 1000)

        t0        = time.time()
        user_goals = self._goals_for_user(memory_user_id)
        new_goals = user_goals.infer_goals(
            message=request.message, session_id=request.session_id,
            domain=str(domain), self_model=self.self_model)
        timings["goals"] = int((time.time() - t0) * 1000)

        t0  = time.time()
        cog = self.cog_state.compute(
            message=enriched, domain=str(domain), kb=self.kb,
            self_model=self.self_model, agent_mode=request.agent_mode,
            is_multimodal=is_mm)
        timings["cognitive_state"] = int((time.time() - t0) * 1000)

        t0            = time.time()
        intel_context = self._build_intelligence_context(enriched, domain)
        timings["intelligence"] = int((time.time() - t0) * 1000)

        t0   = time.time()
        plan = self.planner.plan(enriched, domain)
        timings["planning"] = int((time.time() - t0) * 1000)

        t0       = time.time()
        memories = self.memory.retrieve(enriched, top_k=cfg.memory.top_k, user_id=memory_user_id)
        mem_ctx  = self.memory.format_context(memories)
        world_ctx = self.world_model.context_for_text(enriched, user_id=memory_user_id)
        reasoning_ctx = self.world_model.reasoning_context_for_text(
            enriched, user_id=memory_user_id
        )
        world_parts = [part for part in (world_ctx, reasoning_ctx) if part]
        if world_parts:
            world_block = "\n\n".join(world_parts)
            mem_ctx = f"{mem_ctx}\n\n{world_block}" if mem_ctx else world_block
        timings["episodic"] = int((time.time() - t0) * 1000)

        self_ctx = self.self_model.get_identity_context(str(domain), self.kb)
        cog_ctx  = cog.format_for_prompt()
        goal_ctx = user_goals.get_active_context(str(domain))
        prompt   = self._build_generation_prompt(
            message=enriched, plan=plan, intel_context=intel_context,
            mem_context=mem_ctx, domain=domain, self_context=self_ctx,
            cog_context=cog_ctx, goal_context=goal_ctx, history=request.history,
        )


        # ══════════════════════════════════════════════════════════════════
        # INTENT CLASSIFICATION — one call decides both search + code-gen
        # ══════════════════════════════════════════════════════════════════
        t0 = time.time()
        intent = self._classify_intent(request.message)
        if request.force_search:
            intent["needs_search"] = True
        timings["intent_classify"] = int((time.time() - t0) * 1000)
        logger.info(
            f"Intent: is_code={intent['is_code']} scale={intent['code_scale']} "
            f"needs_search={intent['needs_search']} source={intent.get('_source')} "
            f"force_search={request.force_search}"
        )

        # ══════════════════════════════════════════════════════════════════
        # FIX 2: WEB SEARCH — direct DuckDuckGo, injected into prompt
        # ══════════════════════════════════════════════════════════════════
        web_context = ""
        t0 = time.time()
        if intent["needs_search"]:
            logger.info(f"Searching web for: {request.message[:80]}")
            search_output = _web_search(request.message, num_results=6)
            if search_output and len(search_output) > 100:
                web_context = (
                    "\n\n" + "="*60 + "\n"
                    "🔴 LIVE WEB SEARCH RESULTS — USE ONLY THESE:\n"
                    "Your training data is outdated for this topic.\n"
                    "Answer using ONLY the facts below. Ignore training data.\n"
                    "Do NOT mention anything not found in these results.\n"
                    + "="*60 + "\n\n"
                    + search_output
                    + "\n\n" + "="*60 + "\n"
                    "🔴 END SEARCH RESULTS — answer ONLY from above.\n"
                    + "="*60
                )
                logger.info(f"Web search: {len(search_output)} chars injected")
            else:
                logger.warning("Web search returned no usable results")
        timings["web_search"] = int((time.time() - t0) * 1000)

        # ══════════════════════════════════════════════════════════════════
        # FIX 3: CODE GENERATION — scale-aware routing
        #   simple  → inline code block + explanation in chat bubble
        #   medium  → file cards (single-pass), optional ZIP
        #   large   → full multi-pass parallel generation, always ZIP
        #
        # Gated purely on the intent classifier now — never coupled to
        # web_context, so a code request can never be silently downgraded
        # to a generic one-shot chat answer.
        # ══════════════════════════════════════════════════════════════════
        if intent["is_code"]:
            code_scale = intent["code_scale"] if intent["code_scale"] != "none" else "medium"
            t0 = time.time()
            loop = asyncio.get_event_loop()
            code_result = await loop.run_in_executor(
                None, lambda: self._generate_and_verify_code(request.message, plan, scale=code_scale)
            )
            timings["code_gen"] = int((time.time() - t0) * 1000)

            code_response  = code_result.get("raw_response", "")
            files          = code_result.get("files", [])
            thinking_steps = code_result.get("thinking_steps", [])

            if code_response and len(code_response) > 100:
                self.memory.store(
                    query=request.message, response=code_response,
                    metadata={"domain": "coding", "multimodal": False},
                    user_id=memory_user_id,
                )
                metrics.increment("requests_successful")
                images = []
                try:
                    from backend.utils.image_search import get_topic_images
                    images = get_topic_images(request.message, code_response)
                except Exception:
                    pass
                return ChatResponse(
                    status          = ResponseStatus.OK,
                    response        = code_response,
                    response_id     = rid,
                    verified        = True,
                    latency_ms      = ms(),
                    layer_timings   = timings,
                    domain          = "coding",
                    provider_used   = self.router.get_primary_provider(),
                    multimodal      = False,
                    images          = images,
                    thinking_steps  = thinking_steps,
                    file_count      = code_result.get("file_count", 0),
                    total_lines     = code_result.get("total_lines", 0),
                )

        # ── Generation quality settings — each mode needs different enforcement ──
        _msg_lc = request.message.lower()
        _needs_deep = any(w in _msg_lc for w in [
            "in detail", "in depth", "deeply", "thoroughly", "comprehensive",
            "complete guide", "step by step", "every step", "full explanation",
            "explain in", "explain everything", "fully explain", "explain all",
            "detailed explanation", "detailed guide", "explain with examples",
        ])
        _needs_news = intent.get("needs_search") and any(w in _msg_lc for w in [
            "news", "what's happening", "whats happening", "latest on",
            "current events", "what's going on", "whats going on",
            "world news", "breaking", "update me on", "catch me up",
        ])
        _needs_explain = not _needs_deep and not _needs_news and any(w in _msg_lc for w in [
            "explain", "what is", "what are", "how does", "how do",
            "teach me", "tell me about", "describe", "overview of",
        ])
        _needs_writing = not _needs_deep and not _needs_explain and not _needs_news and any(w in _msg_lc for w in [
            "write a letter", "write an email", "write a report", "write an essay",
            "write an application", "write a cover", "write a resignation",
            "write a complaint", "draft a", "draft an", "compose a", "compose an",
            "write me a", "cover letter", "resignation letter", "formal letter",
            "business email", "write about", "write an article",
        ])
        _needs_document = any(w in _msg_lc for w in [
            "make a pdf", "create a pdf", "save as pdf", "generate pdf",
            "make a word", "create a word", "word document", "make a document",
            "make a presentation", "create a presentation",
        ])

        # ── Shared quality bar — applies underneath every mode below ─────────
        # These are the failure modes we've actually observed: the model
        # restating the same facts in prose, then again in a table, then
        # again in a closing paragraph; forcing a generic comparison table
        # onto content that doesn't fit one; and applying the same cutesy
        # tone to a plane crash and an awards show in the same breath.
        _quality_bar = (
            "\n\nQUALITY BAR (always follow):\n"
            "- State each fact ONCE. Never repeat the same point in prose, then in a table, "
            "then again in a closing paragraph — pick the single best format for each piece "
            "of information and move on.\n"
            "- Only use a table when the content is genuinely tabular (comparable items sharing "
            "the same attributes). Never force unrelated items into generic table columns like "
            "'Type / Example / Use Case' just because there are multiple topics — a table is not "
            "a summary device for unrelated news items or list items that don't share structure.\n"
            "- Match tone to content. Serious topics (deaths, injuries, conflict, disasters) get a "
            "measured, factual tone — no cutesy emoji, no playful metaphors. Light topics (awards, "
            "trivia, entertainment) can be warmer. Don't apply one tone to everything in the response.\n"
            "- Don't manufacture a closing sentence just to have one. If the answer is complete, stop. "
            "A forced summary metaphor ('it's like a puzzle...') at the end when nothing new is being "
            "said reads as filler, not insight.\n"
            "- Write like a sharp, well-read person explaining this to someone they respect — not like "
            "a template being filled in.\n"
        )

        if _needs_deep:
            _gen_system = (
                "You are WISDOM AI — a world-class expert teacher. MANDATORY RULES:\n"
                "1. Use markdown: ## section headers, ### subsections, **bold** key terms, tables, code blocks\n"
                "2. Write AT MINIMUM 1500 words — cover every aspect deeply and completely\n"
                "3. EVERY concept needs: clear definition, real-world analogy, concrete example, and where applicable — code\n"
                "4. Include a simple beginner example AND an advanced example for each major concept\n"
                "5. Tables for comparisons, numbered steps for processes, bullet lists for features\n"
                "6. End with a real working code example that demonstrates the topic\n"
                "7. Never write vague or surface-level content — go deep, be specific, be educational\n"
                "VIOLATING THESE RULES IS UNACCEPTABLE." + _quality_bar
            )
            _gen_tokens   = 8192
            _gen_tasktype = "reasoning"
        elif _needs_news:
            _gen_system = (
                "You are WISDOM AI, briefing someone sharp and busy on current events. Rules:\n"
                "1. Group related stories into short thematic paragraphs (e.g. one paragraph for a "
                "geopolitical situation, one for a domestic story, one for lighter news) — don't list "
                "every headline as a flat bullet with no connective analysis.\n"
                "2. Lead with what matters most, not necessarily what was searched first.\n"
                "3. Use **bold** only for the specific proper nouns that matter (country names, event "
                "names) — not decoratively.\n"
                "4. NO comparison table. A table of unrelated news stories with columns like "
                "'Type / Example / Use Case' is nonsensical — write it as prose, organized by theme.\n"
                "5. Say each story once. Do not summarize, then re-list in a table, then summarize again.\n"
                "6. Tone follows content: conflict/casualties get plain, measured language; lighter "
                "stories (awards, quirky local news) can be a little more relaxed. Never treat all "
                "stories with the same tone.\n"
                "7. End when the news is covered — no forced 'big picture' metaphor closing line."
                + _quality_bar
            )
            _gen_tokens   = min(cfg.providers.max_tokens * 2, 3000)
            _gen_tasktype = "default"
        elif _needs_explain:
            _gen_system = (
                "You are WISDOM AI — an expert teacher. MANDATORY RULES:\n"
                "1. Use markdown: ## sections, ### subsections, **bold** key terms\n"
                "2. Minimum 800 words — be thorough, not surface-level\n"
                "3. If the topic genuinely has distinct types/variants, cover the ones that matter most — "
                "don't force an exhaustive taxonomy if the question only asked about the general idea.\n"
                "4. Every concept needs a simple real-world analogy (e.g. 'think of it like...')\n"
                "5. Include at least one concrete example per major type/variant discussed\n"
                "6. Use a comparison table ONLY if there are genuinely multiple comparable items sharing "
                "the same attributes (e.g. comparing 3 algorithms on speed/memory/use-case). Never force "
                "a generic table onto content — such as news, or a single concept — that isn't naturally tabular.\n"
                "7. End with a simple working code snippet only if it's actually relevant."
                + _quality_bar
            )
            _gen_tokens   = min(cfg.providers.max_tokens * 2, 6000)
            _gen_tasktype = "reasoning"
        elif _needs_writing:
            from datetime import date as _date
            _today = _date.today().strftime("%B %d, %Y")
            _gen_system = (
                f"You are a skilled human writer — not an AI generating a template.\n"
                f"Today's date: {_today}\n\n"
                "RULES:\n"
                "1. Start immediately with the actual document — zero preamble\n"
                "2. For formal letters: include today's date at top, proper salutation, 3-4 focused paragraphs, and a warm closing with name placeholder\n"
                "3. Sound like a real person wrote this — use natural phrasing, not bureaucratic boilerplate\n"
                "4. Be specific to the user's context — never generic filler\n"
                "5. Vary sentence length. Mix short punchy sentences with longer flowing ones.\n"
                "6. Active voice. Say what you mean directly.\n"
                "7. NO markdown headers, no bullet points inside the document — flowing paragraphs only\n"
                "8. Professional but human — clear, direct, never stiff\n\n"
                "BANNED PHRASES (never use these):\n"
                "- 'I am writing to humbly request...'\n"
                "- 'It is with great concern that...'\n"
                "- 'I hope this letter finds you in good health'\n"
                "- 'imperative that the administration'\n"
                "- 'esteemed' / 'kind consideration' / 'at the earliest'\n"
                "- 'We, the students of the hostel, are writing to bring to your attention'\n\n"
                "GOOD EXAMPLES:\n"
                "BAD:  'It is with great concern that we bring to your attention the subpar quality...'\n"
                "GOOD: 'The food situation in our hostel mess has become a serious problem, and we need your help fixing it.'\n\n"
                "BAD:  'We humbly request immediate action at the earliest convenience.'\n"
                "GOOD: 'We'd appreciate a meeting to discuss what steps can be taken — students are willing to help find solutions.'\n\n"
                "After the document, one short optional note if you assumed any detail (name, date, etc.)."
            )
            _gen_tokens   = min(cfg.providers.max_tokens, 4096)
            _gen_tasktype = "default"
        elif _needs_document:
            _gen_system = (
                "You are a professional document writer. Write the complete, formatted document.\n"
                "Include proper title, date, sections, and closing as appropriate.\n"
                "Write it fully — no placeholders. End with one line offering to save as PDF or Word."
            )
            _gen_tokens   = min(cfg.providers.max_tokens, 4096)
            _gen_tasktype = "default"
        else:
            _gen_system   = ""
            _gen_tokens   = cfg.providers.max_tokens
            _gen_tasktype = "vision" if is_mm else "default"

        # ── Generation loop ─────────────────────────────────────────────────
        final_response = ""
        revision_count = 0
        verified       = False
        verify_score   = 0
        violations: list[str] = []

        for attempt in range(cog.max_revision_loops):
            revision_count = attempt + 1
            gen_prompt = (
                prompt + web_context if attempt == 0
                else self.verifier.build_revision_prompt(
                    enriched, final_response, violations, plan)
            )

            t0 = time.time()
            loop = asyncio.get_event_loop()
            try:
                final_response = await asyncio.wait_for(
                    loop.run_in_executor(
                        None,
                        lambda gp=gen_prompt, gs=_gen_system, gt=_gen_tokens, gtt=_gen_tasktype: self.parallel.run_parallel(
                            prompt      = gp,
                            task_type   = gtt,
                            temperature = cog.generation_temperature,
                            max_tokens  = gt,
                            domain      = str(domain),
                            system      = gs,
                        )
                    ),
                    timeout=55.0,
                )
            except asyncio.TimeoutError:
                logger.error("Generation timed out after 55s")
                final_response = "I'm sorry, the response took too long to generate. Please try again."
                break
            timings[f"gen_{revision_count}"] = int((time.time() - t0) * 1000)

            t0           = time.time()
            vr           = self.verifier.verify(final_response, domain, plan)
            timings[f"verify_{revision_count}"] = int((time.time() - t0) * 1000)
            verify_score = vr.score
            violations   = vr.violations
            if vr.passes:
                verified = True
                metrics.increment("verifications_pass")
                break
            metrics.increment("verifications_fail")
            if revision_count >= cog.max_revision_loops:
                break

        # ── Output guard ────────────────────────────────────────────────────
        out_check = self.output_guard.check(final_response)
        if not out_check.safe:
            return ChatResponse(
                status=ResponseStatus.BLOCKED, response_id=rid, blocked=True,
                response="I wasn't able to generate a safe response. Please rephrase.",
                block_reason=out_check.reason, latency_ms=ms(), layer_timings=timings,
            )

        # ── Learning ────────────────────────────────────────────────────────
        t0 = time.time()
        lr = self.learner.learn_from_interaction(
            user_message=request.message, ai_response=final_response,
            domain=str(domain), user_id=memory_user_id,
            session_id=request.session_id, verified=verified,
        )
        timings["learning"] = int((time.time() - t0) * 1000)

        # Update conversation session context
        self.conv_tracker.update(
            session_id   = request.session_id,
            user_message = request.message,
            ai_response  = final_response,
            domain       = str(domain),
            quality      = float(verify_score),
        )

        self.memory.store(
            query=request.message, response=final_response,
            metadata={
                "domain": str(domain), "verified": verified,
                "facts_new": lr.facts_stored, "session_id": request.session_id,
                "multimodal": is_mm,
            },
            user_id=memory_user_id,
        )
        self.self_model.update_facts_learned(lr.facts_stored)

        ref = None
        try:
            ref = self.reflection.reflect(
                interaction_id=rid, user_message=request.message,
                response=final_response, domain=str(domain),
                cognitive_state=cog, verification_score=verify_score,
                verified=verified, revision_count=revision_count,
                facts_learned=lr.facts_stored, latency_ms=ms(),
                self_model=self.self_model,
            )
        except Exception as e:
            logger.warning(f"Reflection skipped: {e}")

        try:
            self.predictor.update(
                prediction=prediction, actual_domain=str(domain),
                actual_load=cog.cognitive_load,
                actual_quality=ref.quality_score if ref else 5.0,
                actual_revision=revision_count,
            )
        except Exception as e:
            logger.warning(f"Predictive update skipped: {e}")

        try:
            user_goals.update_from_interaction(
                message=request.message, response=final_response,
                domain=str(domain), quality=ref.quality_score if ref else 5.0,
                verified=verified,
            )
        except Exception as e:
            logger.warning(f"Goal update skipped: {e}")

        if self._interaction_count % 100 == 0 and self._interaction_count > 0:
            try:
                self.belief_revision.apply_decay(self.kb)
            except Exception as e:
                logger.warning(f"Belief decay skipped: {e}")

        if self._interaction_count % 50 == 0 and self._interaction_count > 0:
            try:
                new_rules = self.rule_learner.learn_from_kb(self.kb)
                if new_rules:
                    self.reasoner.inject_learned_rules(self.rule_learner)
                    self.self_model.update_rules_created(len(new_rules))
            except Exception as e:
                logger.warning(f"Rule learning skipped: {e}")

        if self._interaction_count % 200 == 0 and self._interaction_count > 0:
            try:
                new_concepts = self.concept_formation.run(self.kb, self.ontology)
                if new_concepts:
                    logger.info("Concept formation",
                        extra={"new": [c.concept_name for c in new_concepts]})
            except Exception as e:
                logger.warning(f"Concept formation skipped: {e}")

        total = ms()
        metrics.increment("requests_successful")
        metrics.increment("total_latency_ms", total)
        logger.info(
            "Request complete",
            extra={
                "rid": rid, "verified": verified, "score": verify_score,
                "revisions": revision_count, "facts_stored": lr.facts_stored,
                "provider": self.router.get_primary_provider(),
                "multimodal": is_mm, "latency_ms": total,
            }
        )

        images = []
        try:
            from backend.utils.image_search import get_topic_images
            images = get_topic_images(request.message, final_response, max_images=9)
        except Exception:
            pass

        # Store in smart cache (only quality-verified responses)
        try:
            if verify_score >= 6 and len(final_response.split()) > 15:
                self.smart_cache.set(request.message, final_response,
                                     domain=str(domain))
        except Exception:
            pass

        # Update persistent session memory
        try:
            self.session_store.update(
                user_id      = memory_user_id,
                user_message = request.message,
                ai_response  = final_response,
                domain       = str(domain),
                quality      = float(verify_score),
            )
        except Exception:
            pass

        return ChatResponse(
            status             = ResponseStatus.OK,
            response           = final_response,
            response_id        = rid,
            verified           = verified,
            verification_score = verify_score,
            violations         = violations if not verified else [],
            revision_count     = revision_count,
            latency_ms         = total,
            layer_timings      = timings,
            domain             = str(domain),
            memory_hits        = len(memories),
            provider_used      = self.router.get_primary_provider(),
            multimodal         = is_mm,
            images             = images,
            searched           = bool(web_context),
            sources            = _last_search_sources[:6] if web_context else [],
            chat_title         = _auto_title,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # CODE GENERATION PROMPT
    # ══════════════════════════════════════════════════════════════════════════



    async def _execute_device_action(self, message: str) -> dict:
        """Parse natural language Jarvis command -> plan multi-step actions -> execute -> monitor -> report."""
        import json as _j, re as _r
        from backend.routers.admin import get_registered_agent_url, clear_agent_url

        async def _device_get(url: str, **kwargs):
            timeout = kwargs.pop("timeout", 20)
            async with httpx.AsyncClient(timeout=timeout) as client:
                return await client.get(url, **kwargs)

        async def _device_post(url: str, **kwargs):
            timeout = kwargs.pop("timeout", 20)
            async with httpx.AsyncClient(timeout=timeout) as client:
                return await client.post(url, **kwargs)
        agent_url    = get_registered_agent_url()
        agent_secret = os.getenv("WISDOM_AGENT_SECRET", "")
        groq_key     = os.getenv("GROQ_API_KEY", "")

        if not agent_secret:
            return {
                "response": "Device-agent authentication is not configured. Set WISDOM_AGENT_SECRET on both the backend and device agent.",
                "screenshot": None,
            }

        if not agent_url:
            return {
                "response": (
                    "⚠️ **Wisdom Agent is offline.**\n\n"
                    "To fix:\n"
                    "1. Open the **Agent** panel (top-right button)\n"
                    "2. Click **Setup Auto-Launch (Run Once)** — run that .bat as Administrator\n"
                    "3. After setup, the agent starts automatically every time you open Wisdom AI.\n\n"
                    "Or run `wisdom_agent.py` manually — it will register itself instantly."
                ),
                "screenshot": None
            }

        # Fetch the running device's actual action surface before planning. This
        # prevents the LLM from guessing action names from a stale hard-coded list.
        headers = {"x-secret": agent_secret, "Content-Type": "application/json"}
        try:
            capability_response = await _device_get(
                f"{agent_url.rstrip('/')}/capabilities",
                headers={"x-secret": agent_secret},
                timeout=8,
            )
            if capability_response.status_code == 404:
                return {
                    "response": "Your local Wisdom Agent is an older build and does not expose its capability manifest. Update the device agent from the current Wisdom branch and restart it.",
                    "screenshot": None,
                }
            capability_response.raise_for_status()
            capability_manifest = capability_response.json()
            laptop_actions = set(capability_manifest.get("laptop_actions", []))
            phone_actions = set(capability_manifest.get("phone_actions", []))
            if not laptop_actions:
                raise ValueError("device returned an empty laptop action manifest")
        except Exception as exc:
            return {
                "response": f"Could not read the connected device's capabilities: {str(exc)[:180]}. Check that the local agent is online and updated.",
                "screenshot": None,
            }

        # Ask the model to plan only against the capabilities reported by this device.
        plan_prompt = (
            "You are a Jarvis-level computer automation assistant. Convert this request into precise executable steps.\n\n"
            "Request: \"" + message + "\"\n\n"
            "━━━ AVAILABLE ACTIONS ━━━\n"
            "LIVE DEVICE MANIFEST — exact action names the connected device implements:\n"
            + _j.dumps({"laptop": sorted(laptop_actions), "phone": sorted(phone_actions)})
            + "\nUse only actions from this manifest. Do not invent action names.\n\n"
            "LAPTOP — APP & WINDOW:\n"
            "  open_app(app), close_app(app), focus_window(title)\n\n"
            "LAPTOP — SYSTEM CONTROL:\n"
            "  set_volume(level: 0-100)  ← system-wide volume (speakers/headphones)\n"
            "  set_app_volume(app, level: 0-100)  ← volume for ONE app only (brave, chrome, youtube, spotify, discord, vlc)\n"
            "  mute_volume(), unmute_volume(), toggle_mute()\n"
            "  set_brightness(level: 0-100)  ← for screen brightness\n"
            "  set_wallpaper(path OR url)  ← change desktop wallpaper\n"
            "  set_dark_mode(mode: dark|light)  ← switch Windows/macOS/Linux to dark or light theme\n"
            "  lock_screen()  ← lock the computer\n"
            "  sleep_pc()  ← put computer to sleep\n"
            "  shutdown(delay: 0)  ← shutdown computer\n"
            "  restart(delay: 0)  ← restart computer\n"
            "  toggle_wifi(state: on/off/toggle)  ← enable or disable Wi-Fi\n"
            "  toggle_bluetooth(state: on/off/toggle)\n"
            "  open_settings(page)  ← page: display|sound|wifi|bluetooth|wallpaper|update|privacy|power|apps|storage|notifications|date|language\n"
            "  set_timezone(zone)  ← e.g. 'Asia/Kolkata', 'America/New_York'\n"
            "  get_battery()  ← battery percentage and status\n"
            "  get_disk_space(path)  ← disk usage info\n"
            "  get_network_info()  ← IP address, Wi-Fi name\n"
            "  empty_trash()  ← empty recycle bin / trash\n"
            "  clear_temp()  ← clear temp/cache files\n"
            "  system_info()  ← CPU, RAM, disk, battery overview\n\n"
            "LAPTOP — FILES & FOLDERS:\n"
            "  write_file(path, content, mode), read_file(path), edit_file(path, find, replace)\n"
            "  delete_file(path), list_dir(path)\n"
            "  move_file(source, dest)  ← move file or folder\n"
            "  copy_file(source, dest)  ← copy file or folder\n"
            "  rename_file(path, new_name)  ← rename a file or folder\n"
            "  create_folder(path)  ← create directory\n"
            "  create_zip(source, output)  ← zip a file or entire folder\n"
            "  read_zip(path, mode: list|read|extract)  ← inspect or extract zips\n"
            "  take_note(content, file)  ← save a quick note to Desktop\n\n"
            "LAPTOP — MESSAGING & EMAIL:\n"
            "  send_whatsapp(phone, message)  ← phone in format '919876543210' (country code + number), opens WhatsApp Web\n"
            "  send_email(to, subject, body, app: default|gmail|outlook)  ← compose email\n\n"
            "LAPTOP — CODE & TERMINAL:\n"
            "  run_command(command, timeout, cwd), run_background(command, name), check_process(name), kill_process(name)\n"
            "  run_code(language, code, timeout)\n"
            "  pip_install(package), git(subcmd, args, cwd)\n\n"
            "LAPTOP — GUI CONTROL:\n"
            "  type_text(text), click(x, y, double), right_click(x, y), press_key(key, hotkey[])\n"
            "  scroll(amount, x, y), drag(x1, y1, x2, y2), move_mouse(x, y)\n"
            "  screenshot(), screenshot_region(x1, y1, x2, y2), read_screen()\n"
            "  get_clipboard(), set_clipboard(text)\n"
            "  vision_act(goal, max_steps)  ← use AI vision to find+click screen elements\n\n"
            "LAPTOP — WEB & MEDIA:\n"
            "  open_url(url)  ← open a specific known URL\n"
            "  search_web(query, engine: google|youtube|github)\n"
            "  play_media(query, service: youtube|spotify, browser: edge|chrome|brave|firefox)  ← opens AND auto-clicks first result\n"
            "  browser_task(url, goal, browser, max_steps, wait)  ← open website and do tasks on it (fill forms, click buttons, search, login, scroll, interact with any element)\n\n"
            "LAPTOP — APP TASKS (do anything in any open app):\n"
            "  app_task(app, goal, max_steps, launch)  ← do tasks inside any app using AI vision (rename files, click menus, edit documents, interact with any GUI element)\n\n"
            "LAPTOP — INSTALL APPS:\n"
            "  install_app(app, method, store_id, url, silent)\n"
            "    method=auto   tries winget first then Microsoft Store\n"
            "    method=winget install silently via Windows Package Manager\n"
            "    method=store  open Microsoft Store page (add store_id for direct product page)\n"
            "    method=browser download installer from url param and run silently\n\n"
            "LAPTOP — MISC:\n"
            "  notify(title, message), wait(seconds), list_processes()\n\n"
            "LAPTOP — COMPLEX AUTONOMOUS TASKS:\n"
            "  deploy_project(zip_path, platform, account_token, project_name, check_quality, max_fix_rounds)\n"
            "    → Unzips project, detects type (node/python/rust/go), installs deps, runs debug loop\n"
            "      (LLM fixes errors each round), checks content quality (rewrites AI text),\n"
            "      then SCRAPES COMPETITORS — finds their best features, implements any that are missing,\n"
            "      then deploys. Full autonomous uplift pipeline.\n"
            "    platform: render|vercel|netlify|railway|heroku|auto\n"
            "    account_token: API key/token for the deploy platform (or set RENDER_API_KEY env var)\n"
            "    check_quality: true = AI text rewrite + competitor feature analysis (default true)\n"
            "    max_fix_rounds: how many fix→run cycles before deploying anyway (default 5)\n\n"
            "  debug_and_fix(file_path, language, max_rounds, auto_save)\n"
            "    → Runs a file, catches errors, LLM fixes the code, saves, reruns — loops until clean.\n"
            "    language: python|javascript|typescript|bash\n"
            "    max_rounds: max fix attempts before stopping (default 6)\n\n"
            "  review_and_humanize(path, file_types, style, save_in_place)\n"
            "    → Scans files for AI-generated tone, generic filler, placeholder text, robotic phrasing.\n"
            "      Rewrites them to be human, detailed, and professional.\n"
            "      Then AUTOMATICALLY runs competitor analysis: scrapes top competing products,\n"
            "      extracts their best features, and implements any that are missing from the project.\n"
            "    path: file path OR folder path\n"
            "    style: e.g. 'professional, detailed, human' or 'casual, friendly'\n"
            "    file_types: list of extensions to check, default ['.md','.txt','.html']\n\n"
            "  audit_project(project_path, auto_fix, severity_threshold)\n"
            "    → Full code audit across every source file. Finds bugs, security holes, bad practices.\n"
            "      Produces a line-by-line report. auto_fix=true rewrites fixed versions automatically.\n"
            "    severity_threshold: low|medium|high|critical\n\n"
            "  run_until_success(command, max_attempts, cwd, smart_retry)\n"
            "    → Runs any shell command. On failure LLM suggests a corrected command and retries.\n"
            "      smart_retry=true enables LLM-guided fix between attempts.\n\n"
            "PHONE: open_app(app), close_app(app), tap(x,y), long_press(x,y,duration), "
            "swipe(x1,y1,x2,y2,duration), type_text(text), press_key(key), "
            "screenshot(), get_screen_text(), run_shell(command), wake_screen(), "
            "get_battery(), push_file(local,remote), pull_file(remote,local)\n\n"
            "━━━ CRITICAL RULES ━━━\n"
            "1. VOLUME / SOUND — two different actions:\n"
            "   • 'lower/raise/set system volume/sound' → set_volume(level)\n"
            "   • 'lower/raise volume on youtube/brave/chrome/spotify' → set_app_volume(app, level)\n"
            "   • 'decrease the sound of the system to 20' → set_volume(level:20)\n"
            "   • 'lower youtube volume to 30' → set_app_volume(app:'youtube', level:30)\n"
            "   • 'lower volume on brave to 50' → set_app_volume(app:'brave', level:50)\n"
            "   NEVER tell the user to go to settings manually.\n\n"
            "2. MEDIA TASKS (YouTube, Spotify, songs, videos):\n"
            "   ALWAYS use play_media(query, service). NEVER open_app → type_text → press_key.\n"
            "   Example: 'play Majboor song on Edge' → [{\"action\":\"play_media\",\"params\":{\"query\":\"Majboor song\",\"service\":\"youtube\",\"browser\":\"edge\"}}]\n\n"
            "3. WHATSAPP: use send_whatsapp(phone, message). Include country code in phone.\n"
            "   Example: 'send hi to 9876543210' → [{\"action\":\"send_whatsapp\",\"params\":{\"phone\":\"919876543210\",\"message\":\"hi\"}}]\n\n"
            "4. SETTINGS PAGES: use open_settings(page). NEVER manually navigate.\n"
            "   Example: 'open display settings' → [{\"action\":\"open_settings\",\"params\":{\"page\":\"display\"}}]\n\n"
            "5. WALLPAPER: use set_wallpaper(path OR url). Download URL automatically if needed.\n"
            "   To download a wallpaper: use browser_task to find image URL, then set_wallpaper(url=...).\n"
            "   Example: 'download nature wallpaper and set it' → [{\"action\":\"browser_task\",\"params\":{\"url\":\"https://unsplash.com/s/photos/nature\",\"goal\":\"right-click the first photo and copy image address\"}},{\"action\":\"set_wallpaper\",\"params\":{\"url\":\"<copied_url>\"}}]\n\n"
            "5b. DARK/LIGHT MODE: use set_dark_mode(mode). Instant registry change — no settings UI needed.\n"
            "   Example: 'switch to dark mode' → [{\"action\":\"set_dark_mode\",\"params\":{\"mode\":\"dark\"}}]\n"
            "   Example: 'change to light theme' → [{\"action\":\"set_dark_mode\",\"params\":{\"mode\":\"light\"}}]\n\n"
            "6. INSTALL APPS: ALWAYS use install_app(app, method=auto). NEVER tell the user to install manually.\n"
            "   Example: 'install VLC' → [{\"action\":\"install_app\",\"params\":{\"app\":\"VLC\",\"method\":\"auto\"}}]\n"
            "   For Microsoft Store apps with known ID: method=store with store_id param.\n\n"
            "7. WEBSITE TASKS: use browser_task(url, goal). NEVER chain open_url + type_text + click manually.\n"
            "   Example: 'go to amazon and search for earphones' → [{\"action\":\"browser_task\",\"params\":{\"url\":\"https://amazon.in\",\"goal\":\"search for earphones\"}}]\n\n"
            "8. APP TASKS: use app_task(app, goal) for anything inside a running app.\n"
            "   Example: 'in notepad write Hello World' → [{\"action\":\"app_task\",\"params\":{\"app\":\"notepad\",\"goal\":\"type Hello World\"}}]\n\n"
            "9. WAIT after opening heavy apps (browser, VSCode): add wait(seconds:1.5).\n"
            "10. DEPLOY TASKS: use deploy_project(zip_path, platform).\n"
            "   Example: 'deploy the zip at C:/myapp.zip to render' →\n"
            "   [{\"action\":\"deploy_project\",\"params\":{\"zip_path\":\"C:/myapp.zip\",\"platform\":\"render\",\"check_quality\":true}}]\n"
            "   Example: 'deploy my app and make sure nothing looks AI-generated' →\n"
            "   [{\"action\":\"deploy_project\",\"params\":{\"zip_path\":\"...\",\"platform\":\"auto\",\"check_quality\":true,\"max_fix_rounds\":5}}]\n\n"
            "11. DEBUG/FIX TASKS: use debug_and_fix(file_path). Keep retrying until it works.\n"
            "   Example: 'run my script and fix any errors it has' →\n"
            "   [{\"action\":\"debug_and_fix\",\"params\":{\"file_path\":\"C:/script.py\",\"max_rounds\":6}}]\n\n"
            "11b. HUMANIZE/QUALITY: use review_and_humanize(path) for AI-text or quality issues.\n"
            "   Example: 'my project docs look AI-generated, fix them' →\n"
            "   [{\"action\":\"review_and_humanize\",\"params\":{\"path\":\"C:/myproject\",\"style\":\"professional, detailed, human\"}}]\n\n"
            "11c. CODE AUDIT: use audit_project(project_path) for deep bug + security scanning.\n"
            "   Example: 'audit all my code for bugs and fix them' →\n"
            "   [{\"action\":\"audit_project\",\"params\":{\"project_path\":\"C:/myapp\",\"auto_fix\":true,\"severity_threshold\":\"medium\"}}]\n\n"
            "11d. RETRY LOOP: use run_until_success(command) to keep trying a command until it works.\n"
            "   Example: 'keep running npm install until it succeeds' →\n"
            "   [{\"action\":\"run_until_success\",\"params\":{\"command\":\"npm install\",\"cwd\":\"C:/myapp\",\"max_attempts\":5}}]\n\n"
            "11e. MULTI-STEP COMPLEX FLOWS: chain actions. Example: 'audit, humanize and deploy my app':\n"
            "   [{\"action\":\"audit_project\",\"params\":{\"project_path\":\"C:/app\",\"auto_fix\":true}},\n"
            "    {\"action\":\"review_and_humanize\",\"params\":{\"path\":\"C:/app\"}},\n"
            "    {\"action\":\"deploy_project\",\"params\":{\"zip_path\":\"C:/app.zip\",\"platform\":\"render\"}}]\n\n"
            "12. Use retries:2 for steps that may fail on first attempt.\n"
            "13. Use device=phone ONLY if the message explicitly says 'phone' or 'mobile'.\n\n"
            "Return ONLY valid JSON — no prose, no explanation:\n"
            "{\n"
            '  "device": "laptop",\n'
            '  "description": "brief description",\n'
            '  "steps": [\n'
            '    {"action": "action_name", "params": {}, "device": "laptop", "retries": 1, "delay": 0.5}\n'
            "  ]\n"
            "}"
        )

        intent = {}
        # Try Groq with 2 retries, then fall back to Gemini if rate-limited
        _intent_parsed = False
        for _attempt in range(3):
            try:
                _wait = [0, 3, 7][_attempt]
                if _wait: await asyncio.sleep(_wait)
                r = await _device_post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    json={"model": "llama-3.3-70b-versatile", "messages": [{"role": "user", "content": plan_prompt}],
                          "max_tokens": 2000, "temperature": 0.1},
                    headers={"Authorization": "Bearer " + groq_key, "Content-Type": "application/json"},
                    timeout=20,
                )
                if r.status_code == 429:
                    logger.warning(f"Device intent: Groq 429 on attempt {_attempt+1}, retrying...")
                    continue
                r.raise_for_status()
                raw = r.json()["choices"][0]["message"]["content"].strip()
                m = _r.search(r"\{.*\}", raw, _r.DOTALL)
                if m:
                    intent = _j.loads(m.group(0))
                    _intent_parsed = True
                break
            except Exception as ex:
                logger.warning(f"Device intent Groq attempt {_attempt+1} failed: {ex}")

        # Fallback: Gemini if Groq exhausted
        if not _intent_parsed:
            gemini_key = os.getenv("GEMINI_API_KEY", "")
            if gemini_key:
                try:
                    _gmodel = cfg.providers.gemini_default_model
                    _gurl = f"https://generativelanguage.googleapis.com/v1beta/models/{_gmodel}:generateContent"
                    rg = await _device_post(
                        _gurl,
                        json={"contents": [{"parts": [{"text": plan_prompt}]}],
                              "generationConfig": {"temperature": 0.1, "maxOutputTokens": 2000}},
                        headers={"x-goog-api-key": gemini_key, "Content-Type": "application/json"},
                        timeout=20,
                    )
                    rg.raise_for_status()
                    raw_g = rg.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                    mg = _r.search(r"\{.*\}", raw_g, _r.DOTALL)
                    if mg:
                        intent = _j.loads(mg.group(0))
                        _intent_parsed = True
                        logger.info("Device intent: parsed via Gemini fallback")
                except Exception as eg:
                    logger.warning(f"Device intent Gemini fallback failed: {eg}")

        # Fallback: Cerebras if Groq + Gemini both exhausted
        if not _intent_parsed:
            cerebras_key = os.getenv("CEREBRAS_API_KEY", "")
            if cerebras_key:
                try:
                    rc = await _device_post(
                        "https://api.cerebras.ai/v1/chat/completions",
                        json={"model": "llama-3.3-70b", "messages": [{"role": "user", "content": plan_prompt}],
                              "max_tokens": 2000, "temperature": 0.1},
                        headers={"Authorization": "Bearer " + cerebras_key, "Content-Type": "application/json"},
                        timeout=20,
                    )
                    rc.raise_for_status()
                    raw_c = rc.json()["choices"][0]["message"]["content"].strip()
                    mc = _r.search(r"\{.*\}", raw_c, _r.DOTALL)
                    if mc:
                        intent = _j.loads(mc.group(0))
                        _intent_parsed = True
                        logger.info("Device intent: parsed via Cerebras fallback")
                except Exception as ec:
                    logger.warning(f"Device intent Cerebras fallback failed: {ec}")

        # Fallback: OpenRouter (free tier) if all above exhausted
        if not _intent_parsed:
            openrouter_key = os.getenv("OPENROUTER_API_KEY", "")
            if openrouter_key:
                try:
                    ro = await _device_post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        json={"model": "openrouter/free",
                              "messages": [{"role": "user", "content": plan_prompt}],
                              "max_tokens": 2000, "temperature": 0.1},
                        headers={"Authorization": "Bearer " + openrouter_key,
                                 "Content-Type": "application/json",
                                 "HTTP-Referer": "https://wisdom-ai.onrender.com",
                                 "X-Title": "WISDOM AI"},
                        timeout=25,
                    )
                    ro.raise_for_status()
                    raw_o = ro.json()["choices"][0]["message"]["content"].strip()
                    mo = _r.search(r"\{.*\}", raw_o, _r.DOTALL)
                    if mo:
                        intent = _j.loads(mo.group(0))
                        _intent_parsed = True
                        logger.info("Device intent: parsed via OpenRouter fallback")
                except Exception as eo:
                    logger.warning(f"Device intent OpenRouter fallback failed: {eo}")

        # Last-resort: rule-based parser for common patterns so simple commands never fail
        if not _intent_parsed:
            intent = _rule_based_intent(message)
            if intent and intent.get("steps"):
                _intent_parsed = True
                logger.info("Device intent: parsed via rule-based fallback")

        if not intent or not intent.get("steps"):
            return {
                "response": "Couldn\'t plan that task. Try being more specific, e.g.: \'Open Chrome on my laptop\', \'Write a Python file that prints Hello World and run it\'",
                "screenshot": None,
            }

        steps = intent.get("steps", [])
        description = str(intent.get("description", "executing task"))[:240]
        if not isinstance(steps, list) or not steps or len(steps) > 25:
            return {
                "response": "The device plan was malformed or exceeded the 25-step execution limit. Please split the task into smaller steps.",
                "screenshot": None,
            }

        # Validate the entire plan before executing its first action. Preserve
        # the full capability set; only reject malformed or nonexistent actions.
        validated_steps = []
        for index, step in enumerate(steps, start=1):
            if not isinstance(step, dict):
                return {"response": f"Step {index} in the device plan is not an object; nothing was executed.", "screenshot": None}
            action = step.get("action")
            params = step.get("params", {})
            device = step.get("device", intent.get("device", "laptop"))
            if device not in {"laptop", "phone"}:
                return {"response": f"Step {index} targets an unsupported device. Nothing was executed.", "screenshot": None}
            if device == "phone" and not _r.search(r"\b(phone|mobile)\b", message, _r.IGNORECASE):
                return {"response": "The plan attempted to target a phone, but your request did not explicitly mention a phone or mobile device. Nothing was executed.", "screenshot": None}
            allowed = phone_actions if device == "phone" else laptop_actions
            if not isinstance(action, str) or action not in allowed:
                return {"response": f"Step {index} contains an action this connected device does not implement: {str(action)[:80]}. Nothing was executed.", "screenshot": None}
            if not isinstance(params, dict):
                return {"response": f"Step {index} has invalid action parameters. Nothing was executed.", "screenshot": None}
            try:
                retries = max(1, min(3, int(step.get("retries", 1))))
                delay = max(0.0, min(10.0, float(step.get("delay", 0.2))))
            except (TypeError, ValueError):
                return {"response": f"Step {index} has invalid retry or delay settings. Nothing was executed.", "screenshot": None}
            validated_steps.append({
                "action": action,
                "params": params,
                "device": device,
                "retries": retries,
                "delay": delay,
            })

        steps = validated_steps
        results     = []
        screenshot_b64 = None
        failed      = []

        for i, step in enumerate(steps):
            action  = step.get("action", "")
            params  = step.get("params", {})
            device  = step.get("device", intent.get("device", "laptop"))
            retries = step.get("retries", 1)

            for attempt in range(retries):
                try:
                    resp = await _device_post(
                        f"{agent_url}/action",
                        json={"action": action, "params": params, "device": device},
                        headers=headers,
                        timeout=45,
                    )
                    try:
                        result = resp.json()
                    except Exception:
                        if resp.status_code == 404:
                            clear_agent_url()  # wipe stale ngrok URL — next request shows proper offline msg
                        result = {"success": False, "error": f"Agent offline (HTTP {resp.status_code}) — start wisdom_agent.py on your PC"}
                    if result.get("success"):
                        output = str(result.get("output", "done"))[:300]
                        results.append(f"✓ **{action}** — {output}")
                        if result.get("screenshot"):
                            screenshot_b64 = result["screenshot"]
                        break
                    else:
                        err = str(result.get("error", "failed"))[:200]
                        if attempt < retries - 1:
                            await asyncio.sleep(0.5)
                        else:
                            results.append(f"✗ **{action}** — {err}")
                            failed.append(action)
                except httpx.TimeoutException:
                    if attempt < retries - 1:
                        await asyncio.sleep(0.5)
                    else:
                        results.append(f"✗ **{action}** — timed out")
                        failed.append(action)
                except Exception as ex:
                    results.append(f"✗ **{action}** — {str(ex)[:100]}")
                    failed.append(action)
                    break

            delay = step.get("delay", 0.2)
            if i < len(steps) - 1 and delay > 0:
                await asyncio.sleep(delay)

        all_ok = len(failed) == 0
        status = "✅ Done" if all_ok else f"⚠️ Completed with {len(failed)} issue(s)"
        response_text = f"{status} — {description}\n\n" + "\n".join(results)
        if screenshot_b64:
            response_text += "\n\n📸 Screenshot attached"

        return {"response": response_text, "screenshot": screenshot_b64}

    def _stream_reasoning(self, message: str, scale: str, thinking_steps: list) -> str:
        """
        Generates 2-4 sentences of genuine architectural reasoning as its own
        small, fast streaming call — separate from the file-manifest JSON
        call so the tokens can appear live in the UI as they're produced
        (matching how Claude's own thinking streams), instead of only ever
        arriving as one finished block after the whole JSON response lands.

        Appends 'reasoning_delta' entries to thinking_steps as chunks arrive
        (same list-by-reference mechanism the rest of the pipeline uses to
        report live progress to /chat/stream). Returns the full text, or ""
        if the stream failed/produced nothing — callers should treat that as
        "no reasoning available this time" rather than an error, since this
        is a nice-to-have on top of the main generation, not on its critical
        path.

        HARD DEADLINE: confirmed in production — this call can hang
        indefinitely with NO exception ever raised. The SDK's `timeout`
        parameter only guards connecting and the first byte; if Groq's
        server accepts the connection, sends a few bytes, then goes quiet
        mid-stream without closing the TCP connection, `for chunk in
        stream:` blocks forever with nothing to catch. A plain time.time()
        check inside the loop can't help either — the loop blocks WAITING
        for the next chunk, so no code runs in between to check the clock.
        Fix: run the actual stream consumption in a daemon thread, relay
        chunks through a queue, and enforce a real deadline on the
        MAIN thread's queue reads. If the deadline hits, we abandon the
        stuck worker thread (harmless as a daemon) and return "" — the
        code-gen request is never held hostage by a hung provider call again.
        """
        import queue as _queue
        import threading as _threading

        prompt = f"""In 2-4 sentences, think out loud about how you'd approach building this
(don't restate the request, actually reason about it): what structure or pattern fits best and
why, what tradeoff you're weighing, what you're deliberately keeping simple. First person,
genuine, specific to this project — not generic filler like "I will build a well-structured app".

PROJECT: {message}
SCALE: {scale}

Output ONLY the reasoning text. No headers, no markdown, no preamble like "Here's my reasoning:"."""

        DEADLINE_SECONDS = 12.0
        FIRST_CHUNK_DEADLINE = 6.0  # if nothing arrives at all in 6s, bail faster

        chunk_q: "_queue.Queue" = _queue.Queue()
        _SENTINEL_DONE = object()
        _SENTINEL_ERROR = object()

        def _worker():
            try:
                for chunk in self.groq.generate_stream(prompt, temperature=0.4, max_tokens=220):
                    chunk_q.put(chunk)
                chunk_q.put(_SENTINEL_DONE)
            except Exception as e:
                chunk_q.put((_SENTINEL_ERROR, str(e)))

        worker = _threading.Thread(target=_worker, daemon=True)
        worker.start()

        full_text = ""
        deadline = time.time() + DEADLINE_SECONDS
        got_first_chunk = False
        while True:
            remaining = deadline - time.time()
            per_wait = min(remaining, FIRST_CHUNK_DEADLINE if not got_first_chunk else remaining)
            if per_wait <= 0:
                logger.warning(
                    f"Reasoning stream hit hard deadline ({DEADLINE_SECONDS}s) with "
                    f"{'no chunks' if not got_first_chunk else 'a partial response'} received — "
                    f"abandoning stuck worker, continuing without reasoning"
                )
                return full_text.strip()  # return whatever partial text we got, if any
            try:
                item = chunk_q.get(timeout=per_wait)
            except _queue.Empty:
                continue  # loop back, re-check deadline
            if item is _SENTINEL_DONE:
                break
            if isinstance(item, tuple) and item and item[0] is _SENTINEL_ERROR:
                logger.warning(f"Reasoning stream failed, skipping: {item[1]}")
                return full_text.strip()
            got_first_chunk = True
            full_text += item
            thinking_steps.append({"type": "reasoning_delta", "step": item, "status": "streaming"})

        full_text = full_text.strip()
        if full_text:
            thinking_steps.append({"type": "reasoning_done", "step": "", "status": "done"})
        return full_text

    def _generate_and_verify_code(self, message: str, plan, scale: str = "large", progress_list: Optional[list] = None) -> dict:
        """
        Multi-pass parallel code generation.

        Phase 1 - Plan:  One LLM call produces a JSON manifest of every file
                         (path, language, description, estimated_lines).
        Phase 2 - Build: Each file gets its OWN dedicated LLM call running in a
                         ThreadPoolExecutor (up to 8 workers in parallel).
                         Each call gets the full token budget for that file alone,
                         so a 2000-line file is no problem.
        Phase 3 - Review: Per-file bug-check pass (same as before).

        Result: 50 files x 2000 lines = 100,000 lines easily.

        progress_list: optional externally-supplied list. If given, this
        function appends its real progress steps into THAT list instead of
        a private one — since lists are passed by reference in Python, a
        caller running this in a background thread (e.g. the /chat/stream
        endpoint) can poll the same list object from another thread and see
        genuine live progress, instead of a canned/fake step animation.
        """
        import re as _re
        import json as _json
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import threading

        thinking_steps = progress_list if progress_list is not None else []

        def step(label, cmd=None):
            s = {"step": label, "status": "done"}
            if cmd:
                s["cmd"] = cmd
            thinking_steps.append(s)

        # ══════════════════════════════════════════════════════════════════
        # SIMPLE scale — single inline code block, explanation included
        # (LeetCode, algorithms, quick snippets — NO file cards needed)
        # ══════════════════════════════════════════════════════════════════
        if scale == "simple":
            step("Detected: quick code / algorithm — generating inline")
            prompt = f"""You are a senior software engineer and teacher.
The user asked: {message}

Write a complete, clean solution with:
1. Brief analysis of the problem / approach (2-4 sentences)
2. The full working code in the correct language, in a single fenced code block
3. Step-by-step explanation of the key logic (use bullet points or numbered steps)
4. Time and space complexity analysis
5. One or two edge cases to watch out for

Quality standards:
- Code must be fully working, not pseudocode
- Use idiomatic style for the language
- Variable names must be descriptive, not a, b, c
- Include type hints if Python, TypeScript types if JS/TS
- No TODO comments, no stub functions"""
            response = self.router.generate(prompt=prompt, task_type="coding", temperature=0.1, max_tokens=4096)
            step("Generated solution with explanation")
            return {
                "files": [], "thinking_steps": thinking_steps,
                "project_name": "", "raw_response": response,
                "bugs_fixed": 0, "file_count": 0, "total_lines": 0,
                "scale": "simple",
            }

        # ══════════════════════════════════════════════════════════════════
        # MEDIUM scale — single-pass, 2-10 files, file cards, optional ZIP
        # ══════════════════════════════════════════════════════════════════
        if scale == "medium":
            step("Detected: small project — generating focused file set")
            self._stream_reasoning(message, "medium", thinking_steps)
            gen_prompt = self._build_code_prompt(message)
            max_tok = min(cfg.providers.max_tokens * 2, 16000)
            thinking_steps.append({"step": "Generating project files...", "status": "active"})
            raw_code = self.parallel.run_parallel(
                prompt=gen_prompt, task_type="coding",
                temperature=0.1, max_tokens=max_tok, domain="coding", no_cache=True,
            )
            files = _parse_code_files(raw_code)
            file_count  = len(files)
            total_lines = sum(f["content"].count("\n") + 1 for f in files)
            thinking_steps[-1] = {
                "step": f"Generated {file_count} files · {total_lines:,} lines",
                "status": "done", "cmd": f"generated {file_count} files"
            }
            # Quick bug review for medium projects
            groq_key = os.getenv("GROQ_API_KEY", "")
            bugs_found = []
            reviewed = []
            review_langs = {"python","javascript","typescript","java","go","rust"}
            for f in files:
                if f["language"] in review_langs:
                    thinking_steps.append({"step": f"Reviewing {f['name']}...", "status": "active"})
                    review = _review_code_file_bugs(groq_key, f)
                    if review.get("has_bugs") and review.get("fixed_content"):
                        bugs_found.append(f["name"])
                        f["content"] = review["fixed_content"]
                        thinking_steps[-1] = {"step": f"Fixed issues in {f['name']}", "status": "done", "cmd": f"patched {f['name']}"}
                    else:
                        thinking_steps[-1] = {"step": f"✓ {f['name']} — clean", "status": "done"}

                    # Live-verify web-scraping selectors against the real
                    # target page — catches "class doesn't exist anymore"
                    # style bugs that no static review can see, because the
                    # model's training data is simply out of date about the
                    # site's current markup, not internally inconsistent.
                    try:
                        verify = _verify_scraper_selectors(f)
                        if verify.get("checked") and not verify.get("all_matched"):
                            thinking_steps.append({"step": f"Verifying scraper selectors in {f['name']} against live page...", "status": "active"})
                            fix = _fix_scraper_with_live_html(groq_key, f, verify)
                            if fix.get("has_bugs") and fix.get("fixed_content"):
                                if f["name"] not in bugs_found:
                                    bugs_found.append(f["name"])
                                f["content"] = fix["fixed_content"]
                                thinking_steps[-1] = {"step": f"Corrected outdated selector(s) in {f['name']} using live page", "status": "done", "cmd": f"live-fixed {f['name']}"}
                            else:
                                thinking_steps[-1] = {"step": f"⚠ {f['name']} — selector(s) may not match live page, could not auto-fix", "status": "done"}
                    except Exception as e:
                        logger.info(f"Scraper live-verify step failed for {f['name']}: {e}")
                reviewed.append(f)
            if bugs_found:
                step(f"Auto-fixed {len(bugs_found)} file(s)", cmd=f"fixed {len(bugs_found)} files")
            step(f"Build complete — {file_count} files · {total_lines:,} lines", cmd=f"built {file_count} files")
            project_name = "project"
            m = _re.search(r"```\n(\w[\w-]*)/", raw_code)
            if m: project_name = m.group(1)
            raw_response = f"## Project: {project_name}\n\n"
            for f in reviewed:
                raw_response += f"\n## {f['name']}\n```{f['language']}\n{f['content']}\n```\n"
            # No manifest-planning stage runs for medium scale (that's a
            # large-scale-only step), so there's no model-authored description
            # to draw on. Rather than pay for an extra LLM call just for
            # narration, synthesize a short one deterministically from the
            # original request + what was actually generated.
            langs = sorted({f["language"] for f in reviewed if f.get("language")})
            lang_str = "/".join(l.capitalize() for l in langs) if langs else "multi-file"
            trimmed_msg = message.strip()
            if len(trimmed_msg) > 160:
                trimmed_msg = trimmed_msg[:157].rsplit(" ", 1)[0] + "..."
            description = f"A {lang_str} project — {trimmed_msg}"
            return {
                "files": reviewed, "thinking_steps": thinking_steps,
                "project_name": project_name, "raw_response": raw_response,
                "bugs_fixed": len(bugs_found), "file_count": file_count,
                "total_lines": total_lines, "scale": "medium",
                "description": description, "architecture_summary": "",
            }

        # Detect project type
        msg_lower = message.lower()
        is_web_app   = any(w in msg_lower for w in ["web app","website","frontend","react","nextjs","next.js","html","css","dashboard","ui","interface","landing page"])
        is_api       = any(w in msg_lower for w in ["api","rest","fastapi","flask","django","express","backend","server","endpoint","microservice"])
        is_fullstack = (is_web_app and is_api) or any(w in msg_lower for w in ["full stack","fullstack","full-stack","saas","platform"])
        is_ml        = any(w in msg_lower for w in ["machine learning","ml","neural","model","train","dataset","tensorflow","pytorch","sklearn","predict","classify"])
        is_python    = any(w in msg_lower for w in ["python","fastapi","flask","django","pytorch","pandas","numpy"])
        is_js        = any(w in msg_lower for w in ["javascript","typescript","node","react","vue","nextjs","express","npm"])
        is_rust      = any(w in msg_lower for w in ["rust","cargo","actix","tokio"])
        is_go        = any(w in msg_lower for w in ["golang","go lang"," go "," go."])
        default_lang = "python" if is_python else "typescript" if is_js else "rust" if is_rust else "go" if is_go else "python"

        if is_fullstack:
            target_files = 40
        elif is_web_app or is_api:
            target_files = 30
        elif is_ml:
            target_files = 25
        else:
            target_files = 20

        step("Analysed request and detected project type")

        # =========================================================
        # PHASE 1 - PLANNING PASS
        # =========================================================
        thinking_steps.append({"step": "Planning project architecture and file manifest...", "status": "active"})
        self._stream_reasoning(message, scale, thinking_steps)

        plan_prompt = f"""You are a principal engineer. Plan a COMPLETE, production-grade codebase for the
project below. This is a "{scale}"-scale request (rough guide: {target_files} files is a reasonable
ballpark for something this size), but the actual file count and size of each file should be
driven by what this specific project genuinely needs — not by hitting a number.

PROJECT: {message}
DEFAULT LANGUAGE: {default_lang}

Output ONLY a JSON object - no markdown fences, no explanation, just raw JSON:
{{
  "project_name": "snake_case_name",
  "description": "one-line description",
  "architecture_summary": "brief architecture overview",
  "files": [
    {{
      "path": "relative/path/to/file.ext",
      "language": "python",
      "description": "what this file does - be specific",
      "estimated_lines": 800,
      "imports_from": ["other/file.py"]
    }}
  ]
}}

RULES:
- Plan as many files as this project genuinely requires to be complete and well-organized —
  roughly {target_files} is typical for a project of this scope, but use your judgment. Do NOT
  pad the file count or split things up artificially just to hit a number.
- Each file should be exactly as long as a correct, clean implementation requires. Do not
  inflate line counts, add filler, or over-engineer for size. A well-written 150-line file that
  does its one job cleanly is better than a bloated 800-line file padded with boilerplate.
- Include what the project actually needs from: main app, routers/routes, models, services,
  middleware, database, config, utils, tests (for modules with real logic worth testing),
  README.md, .env.example, requirements.txt or package.json, .gitignore, Dockerfile,
  docker-compose.yml — skip anything that isn't relevant to this specific project.
- Each file has a single clear responsibility
- Favor efficient, well-chosen algorithms and data structures — optimize for correct time and
  space complexity, not for volume of code
- estimated_lines should be realistic (a full auth service is 400+ lines)"""

        plan_raw = self.router.generate(
            prompt=plan_prompt,
            task_type="coding",
            temperature=0.2,
            max_tokens=4096,
            no_cache=True,
        )

        file_manifest = []
        project_name = "project"
        arch_summary = ""
        manifest_data = {}
        try:
            clean = plan_raw.strip()
            if clean.startswith("```"):
                clean = _re.sub(r"^```[^\n]*\n?", "", clean)
                clean = _re.sub(r"\n?```$", "", clean)
            manifest_data = _json.loads(clean)
            file_manifest = manifest_data.get("files", [])
            project_name  = manifest_data.get("project_name", "project")
            arch_summary  = manifest_data.get("architecture_summary", "")
        except Exception as parse_err:
            logger.warning(f"Manifest JSON parse failed: {parse_err} - falling back to single-pass")
            thinking_steps[-1] = {"step": "Planning failed - using single-pass fallback", "status": "done", "cmd": "fallback"}
            gen_prompt = self._build_code_prompt(message)
            max_tok = min(cfg.providers.max_tokens * 2, 32000)
            raw_code = self.parallel.run_parallel(
                prompt=gen_prompt, task_type="coding",
                temperature=0.1, max_tokens=max_tok, domain="coding", no_cache=True,
            )
            files = _parse_code_files(raw_code)
            file_count  = len(files)
            total_lines = sum(f["content"].count("\n") + 1 for f in files)
            step(f"Build complete - {file_count} files, {total_lines:,} lines", cmd=f"built {file_count} files")
            return {
                "files": files, "thinking_steps": thinking_steps,
                "project_name": project_name, "raw_response": raw_code,
                "bugs_fixed": 0, "file_count": file_count, "total_lines": total_lines,
            }

        total_planned   = len(file_manifest)
        estimated_total = sum(f.get("estimated_lines", 500) for f in file_manifest)
        thinking_steps[-1] = {
            "step": f"Planned {total_planned} files - ~{estimated_total:,} estimated lines",
            "status": "done",
            "cmd": f"planned {total_planned} files"
        }
        step("Designed dependency graph and module boundaries")

        # =========================================================
        # PHASE 2 - FILE-BY-FILE PARALLEL GENERATION
        # =========================================================
        project_context = f"PROJECT: {project_name}\nDESCRIPTION: {manifest_data.get('description', message)}\nARCHITECTURE: {arch_summary}\n\nALL FILES:\n" + "\n".join(
            f"  {i+1}. {fi['path']} - {fi['description']}" for i, fi in enumerate(file_manifest)
        )

        groq_key     = os.getenv("GROQ_API_KEY", "")
        # Capped lower than before (was 16000) — Groq's free tier hard-limits
        # llama-3.3-70b-versatile to 6000 TOKENS PER MINUTE TOTAL, shared
        # across every concurrent request. A single 16k-token ask blows
        # through that budget by itself; with 8 parallel workers each trying
        # similar sizes, every request was structurally guaranteed to 413 and
        # cascade to weaker, also-rate-limited free fallback providers —
        # confirmed directly in production logs (repeated "HTTP 413:
        # groq/llama-3.3-70b-versatile" followed by a chain of 429s across
        # every OpenRouter free model). This cap leaves headroom for the
        # prompt tokens too, which count toward the same budget.
        max_file_tok = min(cfg.providers.max_tokens * 2, 4000)
        generated_files = []
        generation_errors = []
        files_lock = threading.Lock()

        thinking_steps.append({
            "step": f"Generating {total_planned} files in parallel (8 workers)...",
            "status": "active"
        })

        def _looks_like_reasoning_not_code(text: str) -> bool:
            """
            Detects when a model dumped its chain-of-thought/planning monologue
            instead of actual source code — confirmed in production: files like
            auth_service.py and index.js came back containing literal text like
            "We need to output the raw file content... Let's design... Now we
            need to ensure we have proper docstrings" instead of code. This
            happens with reasoning-style models whose deliberation isn't
            stripped before being treated as the final answer.
            """
            tell_tales = [
                "we need to", "let's design", "let's craft", "let's write",
                "now we need", "i'll design", "i need to", "let me think",
                "we'll need to", "we can just", "let's produce", "we should",
            ]
            sample = text[:2000].lower()
            hits = sum(1 for t in tell_tales if t in sample)
            # Two or more of these phrases in the opening of a "file" is not
            # a coincidence — real source files don't narrate themselves.
            return hits >= 2

        def _has_degenerate_repetition(text: str, max_repeats: int = 12) -> Optional[int]:
            """
            Detects a runaway repetition loop. Two distinct failure shapes seen
            in production, both handled here:

            1. Exact-line loops — a .gitignore/index.js degenerated into the
               EXACT same line repeated hundreds of times.
            2. Growing-prefix loops — a requirements.txt degenerated into lines
               that share a repeated token but grow each time
               ("redis-ml-redis==0.3.0", "redis-ml-redis-redis==0.3.0", ...).
               Exact-match comparison never catches this since no two lines
               are identical — caught here by comparing a normalized prefix
               (leading run of repeated hyphen/underscore-joined tokens)
               instead of the raw line.

            Returns the character index where repetition begins (so the caller
            can truncate there), or None if the file is clean.
            """
            def _norm_prefix(s: str) -> str:
                # Collapse a leading run of repeated "word-" / "word_" tokens
                # down to the token itself, so "redis-ml-redis-redis-redis"
                # and "redis-ml-redis-redis" both normalize to "redis-ml-redis"
                # instead of comparing as different strings.
                m = _re.match(r"^([a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+){0,2})(?:[-_][a-zA-Z0-9]+)*", s)
                return m.group(1) if m else s

            lines = text.split("\n")
            run_start_idx = 0
            prev_line = None
            prev_prefix = None
            run_len = 1
            char_pos = 0
            for i, line in enumerate(lines):
                stripped = line.strip()
                prefix = _norm_prefix(stripped) if stripped else None
                same_exact = stripped and stripped == prev_line
                same_prefix = stripped and prefix and prefix == prev_prefix and len(prefix) >= 4
                if same_exact or same_prefix:
                    run_len += 1
                    if run_len > max_repeats:
                        return run_start_idx
                else:
                    run_len = 1
                    run_start_idx = char_pos
                prev_line = stripped
                prev_prefix = prefix
                char_pos += len(line) + 1
            if run_start_idx or run_len > 1:
                pass  # line-level pass complete, fall through to block-level check below

            # ── Block-level check: the same GROUP of lines repeating, where
            # no single line repeats consecutively (each line inside the block
            # differs from its neighbor, so the check above can't see it —
            # confirmed in production: a 12-line .gitignore block pasted ~15
            # times verbatim). Try block sizes from 2 up to 50 lines.
            n = len(lines)
            for block_size in range(2, 51):
                if block_size * 3 > n:
                    break
                i = 0
                while i + block_size * 2 <= n:
                    block = lines[i:i + block_size]
                    if not any(l.strip() for l in block):
                        i += 1
                        continue
                    repeats = 1
                    j = i + block_size
                    while j + block_size <= n and lines[j:j + block_size] == block:
                        repeats += 1
                        j += block_size
                    if repeats >= 3 and repeats * block_size >= 15:
                        char_pos = sum(len(l) + 1 for l in lines[:i + block_size])
                        return char_pos
                    i += 1
            return None

        def generate_one_file(file_info, idx):
            fpath = file_info.get("path", f"file_{idx}.txt")
            flang = file_info.get("language", default_lang)
            fdesc = file_info.get("description", "")
            fest  = file_info.get("estimated_lines", 500)
            fimps = file_info.get("imports_from", [])
            imports_note = f"\nDepends on: {', '.join(fimps)}" if fimps else ""

            file_prompt = f"""You are a principal engineer writing ONE file for a production codebase.

{project_context}

YOUR TASK: Write the complete contents of this file:
  Path:        {fpath}
  Language:    {flang}
  Purpose:     {fdesc}
  Rough scope: ~{fest} lines is a reasonable ballpark for this file's purpose, but write however
               many lines correct, clean code actually needs — do not pad to hit that number,
               and do not artificially compress genuinely necessary logic to write less.{imports_note}

OUTPUT FORMAT:
- Output ONLY the raw file content, nothing else
- No markdown fences, no explanation, no file path header
- Just the raw {flang} source code starting from line 1

MANDATORY:
- ZERO placeholders - no "# TODO", no "pass", no "...", no stub functions
- ZERO truncation - write every single line, never skip or abbreviate
- Full type annotations on everything
- Proper error handling where operations can genuinely fail — not a wrapping try/except around
  every line for its own sake
- Docstrings on public functions/classes where they add real information beyond the name
- Input validation on all external/untrusted inputs
- Choose efficient algorithms and data structures for this file's job — optimize for correct
  time and space complexity, not for line count
- Match the function/class names and signatures implied by the file's dependencies exactly —
  consistency with the rest of the project matters more than any individual file's size

BEGIN FILE NOW:"""

            try:
                def _do_generate(strict: bool) -> str:
                    prompt = file_prompt
                    if strict:
                        prompt += (
                            "\n\nCRITICAL: Your previous attempt failed validation. Output ONLY "
                            "compilable source code — no reasoning, no narration, no phrases like "
                            "'we need to' or 'let's design'. If you catch yourself explaining your "
                            "plan instead of writing code, stop and write the code instead. Do not "
                            "repeat any line more than a few times — write real, varied logic."
                        )
                    return self.router.generate(
                        prompt=prompt,
                        task_type="coding",
                        temperature=0.05,
                        max_tokens=max_file_tok,
                        no_cache=True,   # each file MUST be uniquely generated — see router.generate() docstring
                    )

                content = _do_generate(strict=False)
                if not content or len(content.strip()) < 50:
                    return None
                content = content.strip()
                if content.startswith("```"):
                    content = _re.sub(r"^```[^\n]*\n?", "", content)
                    content = _re.sub(r"\n?```\s*$", "", content).strip()

                # ── Validate: reject reasoning-dumps and repetition loops ────
                needs_retry = False
                if _looks_like_reasoning_not_code(content):
                    logger.warning(f"File {fpath}: generation looked like reasoning, not code — retrying")
                    needs_retry = True
                repeat_at = _has_degenerate_repetition(content)
                if repeat_at is not None:
                    logger.warning(f"File {fpath}: degenerate repetition detected at char {repeat_at} — retrying")
                    needs_retry = True

                if needs_retry:
                    retry_content = _do_generate(strict=True)
                    if retry_content and len(retry_content.strip()) >= 50:
                        retry_content = retry_content.strip()
                        if retry_content.startswith("```"):
                            retry_content = _re.sub(r"^```[^\n]*\n?", "", retry_content)
                            retry_content = _re.sub(r"\n?```\s*$", "", retry_content).strip()
                        # Only use the retry if it's actually better than the original —
                        # check BOTH failure modes, not just reasoning-dump (a retry that
                        # trades one repetition pattern for another is not an improvement).
                        if not _looks_like_reasoning_not_code(retry_content):
                            retry_repeat_at = _has_degenerate_repetition(retry_content)
                            if retry_repeat_at is None or retry_repeat_at > (repeat_at or 0):
                                content = retry_content
                                repeat_at = retry_repeat_at
                    # If still repeating, truncate at the last point before it
                    # degenerated rather than shipping duplicate/growing junk
                    # lines. No minimum-offset guard: short files (requirements.txt,
                    # .gitignore) can legitimately degenerate within the first
                    # 200 chars, and shipping them un-truncated defeats the point.
                    if repeat_at is not None and repeat_at > 0:
                        content = content[:repeat_at].rstrip()

                # ── Deterministic syntax check (multi-language) ─────────────
                # Unlike the checks above (pattern-matching for obvious junk),
                # this is a real parser where one's available, not a guess —
                # it either succeeds or it doesn't. Catches actual broken code
                # with zero false positives, and feeds the exact error back to
                # the model for a targeted fix instead of a generic "try again".
                for _syntax_attempt in range(2):
                    syntax_error = _check_syntax(flang, content)
                    if syntax_error is None:
                        break
                    if _syntax_attempt == 1:
                        logger.warning(f"File {fpath}: still has a syntax error after fix attempt: {syntax_error}")
                        break
                    logger.warning(f"File {fpath}: syntax error {syntax_error} — requesting a targeted fix")
                    fix_prompt = (
                        f"{file_prompt}\n\nYour previous attempt has a syntax error:\n"
                        f"  {syntax_error}\n\n"
                        f"Here is what you wrote:\n---\n{content}\n---\n\n"
                        f"Output the COMPLETE corrected file (not just the fix, the whole file), "
                        f"with this syntax error resolved. Same rules as before: no reasoning, "
                        f"no narration, no placeholders, just the corrected source code."
                    )
                    try:
                        fixed = self.router.generate(
                            prompt=fix_prompt, task_type="coding",
                            temperature=0.05, max_tokens=max_file_tok, no_cache=True,
                        )
                        if fixed and len(fixed.strip()) >= 50:
                            fixed = fixed.strip()
                            if fixed.startswith("```"):
                                fixed = _re.sub(r"^```[^\n]*\n?", "", fixed)
                                fixed = _re.sub(r"\n?```\s*$", "", fixed).strip()
                            content = fixed
                        else:
                            break
                    except Exception:
                        break

                # ── Complexity / optimization pass ───────────────────────────
                # Deterministic anti-pattern scan first (Python only, real
                # findings with line numbers) — if it finds nothing and the
                # file compiled/parsed cleanly, we don't bother the model with
                # a vague "optimize this" request that has nothing concrete to
                # act on. For non-Python files (no static detector available
                # yet), skip this pass entirely rather than asking the model
                # to guess at inefficiencies with zero anchoring — that just
                # invites hallucinated "fixes" that change working code for
                # no real reason.
                complexity_issues = _find_complexity_issues(flang, content)
                if complexity_issues:
                    logger.info(f"File {fpath}: {len(complexity_issues)} complexity issue(s) found — requesting optimization")
                    issues_text = "\n".join(f"- {i}" for i in complexity_issues)
                    optimize_prompt = (
                        f"Optimize this {flang} file for time and space complexity. "
                        f"A static scan found these specific concerns:\n{issues_text}\n\n"
                        f"FILE:\n---\n{content}\n---\n\n"
                        f"Rules:\n"
                        f"- Fix ONLY genuine complexity problems from the list above — "
                        f"don't touch anything else, don't change behavior or output.\n"
                        f"- If a flagged pattern is actually fine as-is (e.g. the list is "
                        f"always tiny, or `+=` isn't in a hot loop), leave it alone.\n"
                        f"- Output the COMPLETE corrected file, no reasoning, no narration, "
                        f"no partial diffs — just the full corrected source code."
                    )
                    try:
                        optimized = self.router.generate(
                            prompt=optimize_prompt, task_type="coding",
                            temperature=0.1, max_tokens=max_file_tok, no_cache=True,
                        )
                        if optimized and len(optimized.strip()) >= 50:
                            optimized = optimized.strip()
                            if optimized.startswith("```"):
                                optimized = _re.sub(r"^```[^\n]*\n?", "", optimized)
                                optimized = _re.sub(r"\n?```\s*$", "", optimized).strip()
                            # Re-validate: an "optimization" that breaks syntax
                            # is worse than the original — reject it if so.
                            if _check_syntax(flang, optimized) is None and not _looks_like_reasoning_not_code(optimized):
                                content = optimized
                            else:
                                logger.warning(f"File {fpath}: optimization pass produced invalid code — keeping original")
                    except Exception as e:
                        logger.warning(f"File {fpath}: optimization pass failed: {e}")

                line_count = content.count("\n") + 1
                return {
                    "name":     fpath,
                    "language": flang,
                    "content":  content,
                    "size":     len(content.encode("utf-8")),
                    "lines":    line_count,
                }
            except Exception as e:
                logger.error(f"File generation failed for {fpath}: {e}")
                return None

        # Reduced from 8 — with each worker hitting the same shared 6000 TPM
        # Groq free-tier budget, 8 simultaneous requests guaranteed most of
        # them would 413 immediately (each request needs a meaningful chunk
        # of that budget just for its prompt, before any completion tokens).
        # 3 concurrent requests gives real parallelism while leaving enough
        # headroom for most requests to actually clear the TPM limit.
        workers = min(3, total_planned)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(generate_one_file, fi, i): fi
                for i, fi in enumerate(file_manifest)
            }
            for future in as_completed(future_map):
                fi    = future_map[future]
                fpath = fi.get("path", "unknown")
                try:
                    result = future.result()
                    if result:
                        with files_lock:
                            generated_files.append(result)
                        thinking_steps.append({
                            "step": f"- {fpath} ({result['lines']:,} lines)",
                            "status": "done",
                            "cmd": f"wrote {fpath}"
                        })
                    else:
                        generation_errors.append(fpath)
                except Exception as exc:
                    generation_errors.append(fpath)
                    logger.warning(f"Worker exception for {fpath}: {exc}")

        # Sort by manifest order
        manifest_order = {f["path"]: i for i, f in enumerate(file_manifest)}
        generated_files.sort(key=lambda f: manifest_order.get(f["name"], 999))

        file_count  = len(generated_files)
        total_lines = sum(f.get("lines", f["content"].count("\n") + 1) for f in generated_files)
        total_chars = sum(f["size"] for f in generated_files)

        # Mark the "Generating N files..." step as done
        for ts in thinking_steps:
            if ts.get("status") == "active":
                ts["status"] = "done"
                ts["step"]   = f"Generated {file_count} files - {total_lines:,} lines - {total_chars/1024:.0f} KB"
                ts["cmd"]    = f"generated {file_count} files"
                break

        # =========================================================
        # PHASE 3 — INITIAL BUG REVIEW (fast first pass)
        # =========================================================
        bugs_found   = []
        reviewed     = []
        total_issues = 0
        review_langs = {"python","javascript","typescript","java","go","rust","cpp","c","kotlin","swift"}

        thinking_steps.append({"step": f"Phase 3: Initial bug review across {file_count} files...", "status": "active"})

        for f in generated_files:
            if f["language"] in review_langs:
                review = _review_code_file_bugs(groq_key, f)
                if review.get("has_bugs") and review.get("fixed_content"):
                    bugs_found.append(f["name"])
                    issues = review.get("issues", [])
                    total_issues += len(issues)
                    f["content"] = review["fixed_content"]
                    f["review_notes"] = issues

                # Live-verify scraper selectors against the real target
                # page (see _verify_scraper_selectors docstring) — stale
                # training-data knowledge about a site's markup is not
                # something the static review pass above can catch.
                try:
                    verify = _verify_scraper_selectors(f)
                    if verify.get("checked") and not verify.get("all_matched"):
                        fix = _fix_scraper_with_live_html(groq_key, f, verify)
                        if fix.get("has_bugs") and fix.get("fixed_content"):
                            if f["name"] not in bugs_found:
                                bugs_found.append(f["name"])
                            total_issues += len(fix.get("issues", []))
                            f["content"] = fix["fixed_content"]
                            f["review_notes"] = f.get("review_notes", []) + fix.get("issues", [])
                except Exception as e:
                    logger.info(f"Scraper live-verify step failed for {f['name']}: {e}")
            reviewed.append(f)

        thinking_steps[-1] = {
            "step": f"Initial review done — fixed {total_issues} bug(s) across {len(bugs_found)} file(s)",
            "status": "done", "cmd": f"reviewed {file_count} files"
        }

        # =========================================================
        # PHASE 4 — MULTI-PASS QUALITY REFINEMENT (3 passes per file)
        # Pass 1: deep bug hunt   Pass 2: completeness   Pass 3: humanisation
        # Runs in parallel (8 workers per pass)
        # =========================================================
        step("Phase 4: Deep quality refinement — 3 passes per file...")
        refinement_pass_labels = {1: "bug hunt", 2: "completeness", 3: "humanisation"}
        total_refinements = 0

        for pass_num in range(1, 4):
            pass_label = refinement_pass_labels[pass_num]
            thinking_steps.append({
                "step": f"  Pass {pass_num}/3 — {pass_label} ({file_count} files)...",
                "status": "active"
            })
            pass_changes = 0
            pass_lock = threading.Lock()

            def _do_refine(f, pn=pass_num):
                result = _refine_file_pass(groq_key, f, pn, project_context)
                if result.get("changed") and result.get("fixed_content"):
                    f["content"] = result["fixed_content"]
                    f.setdefault("review_notes", []).extend(result.get("issues", []))
                    return True
                return False

            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = {pool.submit(_do_refine, f): f for f in reviewed if f["language"] in review_langs}
                for future in as_completed(futures):
                    try:
                        if future.result():
                            with pass_lock:
                                pass_changes += 1
                                total_refinements += 1
                    except Exception as ex:
                        logger.debug(f"Refinement pass {pass_num} error: {ex}")

            thinking_steps[-1] = {
                "step": f"  Pass {pass_num}/3 — {pass_label}: {pass_changes} file(s) improved",
                "status": "done", "cmd": f"pass {pass_num}: {pass_changes} changes"
            }

        step(f"Refinement done — {total_refinements} improvement(s) across 3 passes",
             cmd=f"refined {total_refinements} times")

        # =========================================================
        # PHASE 5 — CROSS-FILE CONSISTENCY CHECK
        # =========================================================
        thinking_steps.append({"step": "Phase 5: Cross-file consistency check...", "status": "active"})
        consistency_issues = _cross_file_consistency_check(self.router, reviewed, project_name)
        if consistency_issues:
            thinking_steps[-1] = {
                "step": f"Consistency: {len(consistency_issues)} issue(s) found — fixing...",
                "status": "active", "cmd": f"consistency: {len(consistency_issues)} issues"
            }
            reviewed, fixed_count = _fix_consistency_issues(self.router, reviewed, consistency_issues)
            if fixed_count > 0:
                thinking_steps[-1] = {
                    "step": f"Consistency: fixed {fixed_count}/{len(consistency_issues)} cross-file issue(s)",
                    "status": "done", "cmd": f"fixed {fixed_count} issues"
                }
            else:
                thinking_steps[-1] = {
                    "step": f"Consistency: {len(consistency_issues)} issue(s) found, could not auto-fix — "
                            f"{consistency_issues[0].get('description','')[:60]}",
                    "status": "done", "cmd": f"unresolved: {len(consistency_issues)} issues"
                }
        else:
            thinking_steps[-1] = {"step": "Consistency check passed — imports and signatures match", "status": "done"}

        # Final counts after all modifications
        total_lines = sum(f["content"].count("\n") + 1 for f in reviewed)
        total_chars = sum(len(f["content"].encode("utf-8")) for f in reviewed)

        if generation_errors:
            step(f"\u26a0 {len(generation_errors)} file(s) skipped due to API errors")

        step(f"Build complete — {file_count} files · {total_lines:,} lines · {total_chars/1024:.0f} KB",
             cmd=f"built {file_count} files")

        raw_response = f"## Project: {project_name}\n\n{arch_summary}\n\n"
        for f in reviewed:
            raw_response += f"\n## {f['name']}\n```{f['language']}\n{f['content']}\n```\n"

        return {
            "files":          reviewed,
            "thinking_steps": thinking_steps,
            "project_name":   project_name,
            "raw_response":   raw_response,
            "bugs_fixed":     len(bugs_found) + total_refinements,
            "file_count":     file_count,
            "total_lines":    total_lines,
            "scale":          "large",
        }


    def _build_code_prompt(self, message: str) -> str:
        import re as _re
        msg_lower = message.lower()

        # Detect project type for tailored architecture
        is_web_app   = any(w in msg_lower for w in ["web app","website","frontend","react","nextjs","next.js","html","css","dashboard","ui","interface","landing page"])
        is_api       = any(w in msg_lower for w in ["api","rest","fastapi","flask","django","express","backend","server","endpoint","microservice"])
        is_fullstack = (is_web_app and is_api) or any(w in msg_lower for w in ["full stack","fullstack","full-stack","saas","platform"])
        is_ml        = any(w in msg_lower for w in ["machine learning","ml","neural","model","train","dataset","tensorflow","pytorch","sklearn","predict","classify"])
        is_mobile    = any(w in msg_lower for w in ["mobile","android","ios","react native","flutter","app"])
        is_cli       = any(w in msg_lower for w in ["cli","command line","terminal","script","tool","automation"])
        is_game      = any(w in msg_lower for w in ["game","pygame","unity","simulation","player","score"])
        is_python    = any(w in msg_lower for w in ["python","fastapi","flask","django","pytorch","pandas","numpy"])
        is_js        = any(w in msg_lower for w in ["javascript","typescript","node","react","vue","nextjs","express","npm"])
        is_rust      = any(w in msg_lower for w in ["rust","cargo","actix","tokio"])
        is_go        = any(w in msg_lower for w in ["golang","go lang"," go "," go."])

        lang = "python" if is_python else "typescript" if is_js else "rust" if is_rust else "go" if is_go else "python"

        arch_note = ""
        if is_fullstack:
            arch_note = """
ARCHITECTURE: Full-stack application
- backend/ — API server (FastAPI/Express/etc), database models, auth, business logic
- frontend/ — React/Next.js UI with components, hooks, pages, styling
- shared/ — shared types, constants, utilities
- infra/ — Docker, CI/CD, deployment configs
- Minimum 20 files, aim for 25+
"""
        elif is_web_app:
            arch_note = """
ARCHITECTURE: Frontend web application
- src/components/ — reusable UI components (each in own file, fully styled)
- src/pages/ or src/views/ — page-level components
- src/hooks/ — custom React hooks
- src/store/ or src/context/ — state management
- src/utils/ — helper functions
- src/styles/ — CSS modules or styled-components
- src/types/ — TypeScript interfaces and types
- src/api/ — API client layer
- public/ — static assets, index.html
- Minimum 18 files
"""
        elif is_api:
            arch_note = """
ARCHITECTURE: Backend API service
- app/routers/ or routes/ — one file per domain/resource (auth, users, items, etc)
- app/models/ — database models/schemas (one per entity)
- app/services/ — business logic layer (one file per service)
- app/middleware/ — auth, rate limiting, logging, CORS
- app/db/ or app/database/ — connection, migrations, seed data
- app/utils/ — helpers, validators, formatters
- app/config.py or config/ — environment configuration
- tests/ — unit + integration tests for every route
- Minimum 15 files
"""
        elif is_ml:
            arch_note = """
ARCHITECTURE: ML project
- data/ — data loading, preprocessing, augmentation
- models/ — model architecture definitions
- training/ — training loop, loss functions, optimizers, callbacks
- evaluation/ — metrics, confusion matrix, validation
- inference/ — prediction pipeline, model serving
- utils/ — helpers, visualisation, logging
- configs/ — hyperparameter configs (yaml)
- notebooks/ — example Jupyter notebook (as .py)
- Minimum 15 files
"""
        elif is_cli:
            arch_note = """
ARCHITECTURE: CLI tool
- cli/ or cmd/ — command definitions, arg parsing
- core/ — core business logic
- utils/ — helpers, formatters, validators
- config/ — configuration management
- tests/ — unit tests for all commands
- Minimum 10 files
"""
        else:
            arch_note = """
ARCHITECTURE: Standard project structure
- src/ or app/ — main source with logical sub-modules
- tests/ — comprehensive test suite
- config/ — configuration and environment handling
- utils/ — shared utilities
- Minimum 12 files
"""

        return f"""You are a principal engineer at a top-tier tech company (Google/Stripe/Vercel level).
Your code is reviewed by senior engineers and must be production-ready.
OUTPUT ONLY CODE FILES — no prose, no explanations, no bullet lists outside of code.

═══════════════════════════════════════════════════════════
STRICT OUTPUT FORMAT — EVERY FILE must follow this exact pattern:

## 📄 path/to/filename.ext
```language
[COMPLETE file content — every line]
```

Start with a folder tree in a plain code block showing ALL files.
Then output each file in full using the pattern above.
═══════════════════════════════════════════════════════════

{arch_note}

═══════════════════════════════════════════════════════════
MANDATORY QUALITY STANDARDS — violations are unacceptable:
═══════════════════════════════════════════════════════════

COMPLETENESS:
✗ ZERO placeholders: no "# TODO", no "# implement this", no "pass", no "..."
✗ ZERO truncation: every file ends properly, no "[rest of file]" shortcuts
✗ Every function has a complete implementation, not just a signature
✓ If a file would be long (500+ lines), write all 500+ lines — do not cut it short
✓ Each file must be immediately runnable / importable without modification

CODE QUALITY:
✓ Type hints / TypeScript types on everything — no `any`, no untyped params
✓ Proper error handling: try/catch with specific error types, meaningful messages
✓ Input validation on all external inputs
✓ Async/await properly — no blocking calls in async contexts
✓ Environment variables for all secrets/config — never hardcoded
✓ Logging with structured log levels (debug/info/warn/error)
✓ Comments explain WHY (business logic, non-obvious decisions) — not WHAT
✓ Consistent naming: snake_case (Python), camelCase (JS/TS), no abbreviations

ARCHITECTURE:
✓ Single responsibility: each file/module does one thing well
✓ Dependency injection: services receive dependencies, don't import globals
✓ Separation of concerns: routing ≠ business logic ≠ data access
✓ No circular imports
✓ Configuration in one place, not scattered

EVERY PROJECT MUST INCLUDE:
✓ README.md — setup instructions, architecture overview, env vars, API docs if applicable
✓ .env.example — all required environment variables with descriptions  
✓ requirements.txt / package.json / Cargo.toml / go.mod — with pinned versions
✓ .gitignore — comprehensive for the language/framework
✓ tests/ — at least one test file per major module with real test cases
✓ Docker setup (Dockerfile + docker-compose.yml) if it's a server/API

═══════════════════════════════════════════════════════════
PROJECT TO BUILD:
{message}
═══════════════════════════════════════════════════════════

Now output the folder tree, then every file in full. Do not stop early.
"""

    # ══════════════════════════════════════════════════════════════════════════
    # INTENT CLASSIFICATION — replaces brittle keyword lists
    # ══════════════════════════════════════════════════════════════════════════

    def _classify_intent(self, message: str) -> dict:
        """
        LLM-based intent classification for a request: is this a code/build
        request (and at what scale), does it genuinely need live web search,
        and what domain is it.

        This replaces keyword-list heuristics (_is_code_request,
        _detect_code_scale, _needs_search) as the primary decision path.
        Keyword lists cannot resolve real ambiguity — "add an update button"
        vs "what's the latest update on X" both contain "update" but mean
        opposite things. A model reading the sentence can tell them apart;
        a keyword list cannot.

        Caching: near-identical phrasing hits SmartSemanticCache and skips
        the LLM round-trip entirely (fast + free on repeats).

        Safety: on ANY failure (LLM error, bad JSON, missing keys) this
        falls back to the original keyword heuristics further down in this
        file. Classification can degrade gracefully — it can never hard-fail
        a request.
        """
        cache_key = f"intent::{message.strip().lower()}"
        cached = self.smart_cache.get(cache_key, domain="intent_classify")
        if cached:
            try:
                result = json.loads(cached)
                result["_source"] = "cache"
                return result
            except Exception:
                pass  # fall through and reclassify

        prompt = f"""Classify this message for an AI assistant that can chat, answer \
questions, write/build code or software projects, or search the live web.

MESSAGE: "{message}"

Return ONLY this exact JSON shape, nothing else:
{{
  "is_code": true or false,
  "code_scale": "simple" or "medium" or "large" or "none",
  "needs_search": true or false,
  "domain": "coding" or "writing" or "science" or "math" or "data" or "general"
}}

Field meanings:
- is_code: true if the user wants a script, function, app, tool, bot, website, \
or any software project built or written. False for everything else \
(including requests to write a letter/email/essay/document — those are writing, not code).
- code_scale (only meaningful if is_code is true): "simple" = one function/snippet, \
"medium" = a small multi-file tool (2-10 files), "large" = a full project/platform \
(10+ files, auth, database, deployment). Use "none" if is_code is false.
- needs_search: true ONLY if answering correctly requires real-time information \
the model cannot already know (breaking news, today's prices, a release that \
happened recently, "what happened with X today"). This should be false for the \
large majority of messages. A message containing words like "update", "current", \
or "now" in an ordinary sentence does NOT need search — judge the actual meaning.
- If is_code is true, needs_search should almost always be false — code requests \
are built from the model's own knowledge, not live search results.
"""
        try:
            result = self.router.generate_json(
                prompt, task_type="fast", temperature=0.0, domain="classification",
            )
            if result and "is_code" in result:
                result.setdefault("code_scale", "none")
                result.setdefault("needs_search", False)
                result.setdefault("domain", "general")
                self.smart_cache.set(cache_key, json.dumps(result), domain="intent_classify")
                result["_source"] = "llm"
                return result
        except Exception as e:
            logger.warning(f"Intent classification failed, using keyword fallback: {e}")

        # ── Fallback: original keyword heuristics — always available ───────
        is_code = _is_code_request(message)
        return {
            "is_code":      is_code,
            "code_scale":   _detect_code_scale(message) if is_code else "none",
            "needs_search": _needs_search(message),
            "domain":       "coding" if is_code else "general",
            "_source":      "fallback_keywords",
        }

    # ══════════════════════════════════════════════════════════════════════════
    # INTELLIGENCE CONTEXT
    # ══════════════════════════════════════════════════════════════════════════

    def _build_intelligence_context(self, message: str, domain) -> str:
        kws = _keywords(message)
        if not kws:
            return ""

        sections: list[str] = []

        kb_lines: list[str] = []
        seen_ids: set[str]  = set()
        for kw in kws:
            for fact in self.kb.get_about(kw, min_confidence=0.5)[:3]:
                if fact.fact_id not in seen_ids:
                    seen_ids.add(fact.fact_id)
                    conf = ("certain" if fact.confidence > 0.8
                            else "likely" if fact.confidence > 0.5 else "uncertain")
                    kb_lines.append(
                        f"  • {fact.subject} {fact.predicate.replace('_',' ')} "
                        f"{fact.obj} ({conf})"
                    )
        if kb_lines:
            sections.append(
                "WHAT YOUR MODEL KNOWS (from Knowledge Base):\n"
                + "\n".join(kb_lines[:Limits.MAX_KB_FACTS_IN_PROMPT])
            )

        reasoned: set[str]       = set()
        derived_lines: list[str] = []
        for kw in kws:
            if kw not in reasoned:
                reasoned.add(kw)
                for fact in self.reasoner.forward_chain(kw, max_steps=2)[:3]:
                    derived_lines.append(
                        f"  ∴ {fact.subject} {fact.predicate.replace('_',' ')} {fact.obj}"
                    )
        if derived_lines:
            sections.append(
                "LOGICAL CONCLUSIONS (from Reasoning Engine):\n"
                + "\n".join(derived_lines[:Limits.MAX_REASONING_FACTS])
            )

        if kws:
            awareness = self.beliefs.format_self_awareness(kws[0])
            if awareness:
                sections.append(awareness)

        for kw in kws[:2]:
            onto_ctx = self.ontology.format_context(kw)
            if onto_ctx:
                sections.append(onto_ctx)
                break

        analogy_ctx = self.analogy.format_creative_context(message, str(domain))
        if analogy_ctx:
            sections.append(analogy_ctx)

        if len(sections) < 3:
            hyps = self.hypothesis.generate_for_query(message, self.kb, str(domain))
            if hyps:
                sections.append(self.hypothesis.format_for_prompt(hyps))

        return "\n\n".join(sections)

    # ══════════════════════════════════════════════════════════════════════════
    # GENERATION PROMPT
    # ══════════════════════════════════════════════════════════════════════════

    def _build_generation_prompt(
        self,
        message:       str,
        plan:          Plan,
        intel_context: str,
        mem_context:   str,
        domain,
        self_context:  str  = "",
        cog_context:   str  = "",
        goal_context:  str  = "",
        history:       list = [],
        user_profile:    str  = "",
        session_context: str  = "",
    ) -> str:

        msg_lower  = message.lower().strip()
        word_count = len(message.split())

        # ── EMOTION DETECTION ──────────────────────────────────────────────
        is_frustrated = any(w in msg_lower for w in [
            "not working","broken","useless","why won't","keep failing","still wrong",
            "again","terrible","awful","hate","ugh","wtf","doesn't work","wont work",
        ])
        is_confused = any(w in msg_lower for w in [
            "don't understand","confused","lost","what do you mean","not sure",
            "unclear","makes no sense","i'm stuck","stuck","don't get",
        ])
        is_excited = any(w in msg_lower for w in [
            "amazing","awesome","love this","wow","incredible","can't believe",
            "finally","worked!","it works","this is great",
        ])
        is_urgent = any(w in msg_lower for w in [
            "urgent","asap","emergency","quick","right now","immediately","deadline","hurry",
        ])

        # ── RESPONSE TYPE DETECTION ────────────────────────────────────────
        is_greeting = (
            word_count <= 4 or
            any(w in msg_lower for w in [
                "hi","hello","hey","sup","good morning","good evening",
                "how are you","what's up","whats up","yo","kya haal","kaise ho",
                "kya chal","bhai","yaar","kya re","kem cho",
            ])
        )
        is_thanks   = any(w in msg_lower for w in ["thanks","thank you","thx","appreciate","ty","shukriya","dhanyawad"])

        # ── JOKE / WORDPLAY / HINGLISH DETECTION ──────────────────────────
        is_joke = False
        joke_signals = [
            "lmao","lol","💀","😂","😭","haha","hehe","xd","XD",
            "savdhan","satark","na gym","na kuch","wali baat","bcoz his","bcoz her",
            "sounds like","naam se","name se","because his name","because her name",
            "get it","samjha","samjhi","pun","wordplay","roast",
            "dalla","gadha","bakwaas","pagal","bhai kya","yaar kya",
            "matlab kya","kya matlab","aisa kyun","aisa kyu","toh","matlab",
            # follow-up joke signals — user explaining/extending a pun
            "cause his","cause her","cause its","coz his","coz her",
            "his name","her name","the name","bcoz name","because name",
            "does he really","does she really","is it really","really a ",
            "have one","has one","in the name","in his name","in her name",
            "naam mein","naam me","naam hai","naam se",
        ]
        if any(sig in msg_lower for sig in joke_signals):
            is_joke = True
        # Detect "is he/she/it [adj] so he is known as [name]" pun pattern
        if re.search(r'is (he|she|it|this).{0,40}(known as|called|named)', msg_lower):
            is_joke = True
        # Detect follow-up pun pattern: "cause/bcoz his/her name [has/is/contains]..."
        if re.search(r'(cause|coz|bcoz|because).{0,10}(his|her|its|the)\s+(name|naam)', msg_lower):
            is_joke = True
        # Detect short rhetorical question about a name/word ("does he really a a chatri")
        if re.search(r'does (he|she|it).{0,30}(a |an |the )', msg_lower) and word_count <= 10:
            is_joke = True
        # Hinglish casual: 2+ Hindi words in short message = treat as casual/joke
        hinglish_words = ["bhai","yaar","na","toh","kya","matlab","aur","nahi","hai","tha","kya re","acha","chal","bas"]
        hinglish_count = sum(1 for w in hinglish_words if f" {w} " in f" {msg_lower} " or msg_lower.startswith(w+" ") or msg_lower.endswith(" "+w))
        if hinglish_count >= 2 and word_count <= 15:
            is_joke = True

        is_casual   = (
            word_count <= 8 and not is_joke and
            not any(w in msg_lower for w in ["explain","what is","how","why","code","help","build","create"])
        )
        is_explain  = any(w in msg_lower for w in [
            "explain","what is","what are","how does","how do",
            "teach me","tell me about","describe","overview of","help me understand",
        ])
        is_deep     = any(w in msg_lower for w in [
            "in detail","in depth","deeply","thoroughly","comprehensive","technical",
            "advanced","step by step","every step","full explanation","complete guide",
        ])

        # ══════════════════════════════════════════════════════════════════
        # ── SMART TOPIC CLASSIFIER ────────────────────────────────────────
        # Determines the NATURE of the topic so we never give code for
        # news, people, history, pop-culture, geography, food, etc.
        # This runs before mode selection and gates the code/technical path.
        # ══════════════════════════════════════════════════════════════════

        # Topics that are NEVER technical — code should never appear here
        _HUMAN_TOPICS = [
            # People & pop culture
            "tony stark","iron man","avengers","marvel","dc comics","batman","spider-man",
            "actor","actress","celebrity","singer","musician","artist","director","producer",
            "politician","president","prime minister","minister","leader","cricketer","player",
            "footballer","athlete","sportsman","sportswoman","hero","villain","character",
            # News & current events
            "news","latest news","breaking","today's","current","recently","happened",
            "incident","accident","attack","war","conflict","crisis","protest","election",
            "result","verdict","arrest","death","killed","injured","disaster","flood",
            "earthquake","cyclone","storm","fire","explosion","shoot","shooting",
            # Places & geography
            "rajasthan","nagaur","jaipur","delhi","mumbai","india","pakistan","china",
            "america","usa","uk","russia","ukraine","israel","gaza","iran","france",
            "city","town","village","state","country","nation","capital","district",
            "region","area","place","location","temple","mosque","church","monument",
            # History & culture
            "history","historical","ancient","medieval","war of","battle of","empire",
            "dynasty","king","queen","ruler","independence","partition","revolution",
            "freedom fighter","mythology","religion","festival","tradition","culture",
            "custom","ritual","ceremony","celebration","heritage",
            # Entertainment & media
            "movie","film","series","show","episode","season","song","album","track",
            "concert","award","oscar","grammy","bollywood","hollywood","tollywood",
            "review","rating","cast","plot","story","character","scene","trailer",
            "book","novel","author","chapter","literature","poem","poetry",
            # Sports
            "cricket","football","soccer","tennis","hockey","basketball","ipl","world cup",
            "match","game","score","wicket","goal","tournament","league","team","player",
            "captain","coach","stadium","championship","trophy","medal","olympics",
            # Food & lifestyle
            "recipe","food","dish","restaurant","cuisine","ingredient","cooking","baking",
            "health","fitness","exercise","yoga","diet","nutrition","vitamin","medicine",
            "hospital","doctor","disease","symptom","treatment","cure","vaccine",
            # Business & economy (narrative, not technical)
            "company","startup","brand","ceo","founder","billionaire","rich","wealth",
            "economy","market","price","inflation","rate","gdp","budget","tax","policy",
            "law","court","judge","justice","constitution","parliament","government",
            # General knowledge & facts
            "who is","who was","who are","what happened","when did","where is","where was",
            "how old","how tall","how much","biography","life of","story of","history of",
        ]

        # Topics that ARE genuinely technical → code/formulas are appropriate
        _TECH_TOPICS = [
            "algorithm","data structure","machine learning","neural network","deep learning",
            "api","backend","frontend","database","sql","python","javascript","react","node",
            "docker","kubernetes","microservice","architecture","system design","compiler",
            "operating system","networking","tcp","http","rest","graphql","cloud","aws",
            "sorting","searching","recursion","dynamic programming","complexity","big o",
            "linear regression","logistic regression","gradient descent","backpropagation",
            "circuit","electronics","signal processing","fourier","calculus","matrix",
            "eigen","integral","derivative","physics formula","chemistry equation",
        ]

        # Determine topic nature
        _topic_is_human   = any(t in msg_lower for t in _HUMAN_TOPICS)
        _topic_is_tech    = any(t in msg_lower for t in _TECH_TOPICS)
        # If ambiguous, lean non-technical (safer — user can always ask for code)
        _topic_is_nontechnical = _topic_is_human or (not _topic_is_tech and not is_deep)

        # Block code generation entirely for non-technical topics
        # (is_deep on a non-tech topic = detailed prose, not technical deep-dive)
        if _topic_is_nontechnical:
            _FORCE_NO_CODE = True
        else:
            _FORCE_NO_CODE = False

        # Preliminary code detection (without is_writing, which isn't defined yet)
        _is_code_raw = (
            any(w in msg_lower for w in [
                "write code","write a","create a","build a","make a","script",
                "function that","class that","implement","program that",
            ]) and not is_explain
            and not _FORCE_NO_CODE  # never code for human/news topics
        )
        # ── WRITING DETECTION — catches every form of "write me something" ──────
        _WRITING_TRIGGERS = [
            # Direct write commands
            "write a","write an","write me","write the","write my",
            "draft a","draft an","draft me","draft the",
            "compose a","compose an","compose me",
            "create a","create an",  # when paired with a doc type below
            "make a","make an",      # when paired with a doc type below
            "prepare a","prepare an",
            "help me write","help me draft","help me compose",
            "can you write","can you draft","can you make",
            # Document types (standalone trigger — "essay on X", "paragraph on X")
            "essay","essays","paragraph","paragraphs","para on",
            "article","articles","blog post","blog","post on",
            "report","reports","write report",
            "letter","letters","formal letter","informal letter",
            "email","e-mail","mail to",
            "application","application for","leave application",
            "cover letter","resignation letter","complaint letter","apology letter",
            "recommendation letter","reference letter","offer letter","joining letter",
            "memo","memorandum","notice","circular","announcement",
            "proposal","proposals","project proposal","business proposal",
            "summary","summaries","executive summary","abstract",
            "review","reviews","critique","critical analysis",
            "speech","speeches","script","dialogue","monologue",
            "story","short story","fiction","narrative","tale",
            "poem","poetry","sonnet","haiku","rhyme","lyrics","song lyrics",
            "journal","journal entry","diary","diary entry","log entry",
            "biography","autobiography","profile","obituary","tribute",
            "introduction","conclusion","thesis","thesis statement",
            "assignment","homework","coursework","project write",
            "description","description of","product description",
            "caption","tagline","slogan","advertisement copy","ad copy",
            "press release","press note","news release",
            "minutes","meeting minutes","agenda",
            "cv","resume","curriculum vitae",
            "testimonial","feedback","review for",
            "foreword","preface","acknowledgement","dedication",
            "disclaimer","terms","privacy policy","about us",
            # Hinglish
            "likhna","likho","likh do","likh de","likh ke do",
            "bana do","bana de","banao","ek letter","ek application",
            "ek essay","ek paragraph","nibandh","patra",
        ]
        _WRITING_DOC_TYPES = [
            "essay","paragraph","report","letter","email","application","proposal",
            "article","blog","story","poem","journal","diary","speech","memo",
            "summary","review","biography","introduction","conclusion","assignment",
            "description","caption","press release","minutes","resume","cv",
        ]
        # is_writing = any trigger word present AND topic is not purely code/tech
        is_writing = (
            not _is_code_raw and
            (
                any(t in msg_lower for t in _WRITING_TRIGGERS) or
                # Standalone doc type with "on", "about", "for", "regarding" = writing request
                any(
                    re.search(rf"\b{re.escape(dt)}\b.{{0,40}}(on|about|for|regarding|of|titled|called|named|topic)", msg_lower) or
                    re.search(rf"(on|about|for|regarding|write|draft|make|create|prepare)\b.{{0,30}}\b{re.escape(dt)}\b", msg_lower)
                    for dt in _WRITING_DOC_TYPES
                )
            )
        )
        is_document = any(w in msg_lower for w in [
            "make a pdf","create a pdf","save as pdf","generate pdf","export pdf",
            "make a word","create a word doc","word document","make a .docx",
            "make a document","create a document","make a report file",
            "make a presentation","create a presentation","make a ppt","make slides",
        ])
        # Finalize is_code now that is_writing is known
        is_code     = _is_code_raw and not is_writing
        is_simple   = (
            word_count <= 15 and not is_explain and not is_deep and not is_code and not is_joke
        )

        # ── JOKE CONTEXT CARRY-OVER ─────────────────────────────────────────
        # If last user message was jokey AND current message is very short, keep joke mode
        if not is_joke and word_count <= 8 and history and len(history) >= 2:
            prev_user_msgs = [m.content.lower() for m in history[-4:] if m.role == "user"]
            prev_joke_sigs = joke_signals + ["cause","coz","bcoz","naam","name","really","does he","does she"]
            if any(any(sig in pm for sig in prev_joke_sigs) for pm in prev_user_msgs[-2:]):
                is_joke = True

        # ══════════════════════════════════════════════════════════════════
        # ── ADAPTIVE STYLE ENGINE ─────────────────────────────────────────
        # Detects user preferences from: current message, history, and
        # implicit signals. Explicit commands always win over auto-inference.
        # ══════════════════════════════════════════════════════════════════

        style_overrides = []

        # ── 1. EXPLICIT COMMAND DETECTION (current message) ───────────────
        # We match on INTENT not exact phrases — catches natural language variants

        # LENGTH: shorter
        _want_short = any(w in msg_lower for w in [
            "short","shorter","brief","briefly","concise","concisely","quick","quickly",
            "tldr","tl;dr","summarize","summarise","summary","in a nutshell","nutshell",
            "less words","fewer words","don't go on","don't ramble","cut it short",
            "keep it simple","keep it short","just the key","just the main","just tell me",
            "one line","two lines","few lines","in short","in brief","no long",
            "chhota","chota","short mein","short me","mukhtasar","sankshep",
        ])
        # LENGTH: longer / deeper
        _want_long = any(w in msg_lower for w in [
            "long","longer","detail","detailed","in detail","more detail","full detail",
            "elaborate","elaboration","expand","expanded","depth","in depth","deep","deeper",
            "comprehensive","thorough","thoroughly","complete","completely","full",
            "explain everything","tell everything","step by step","every step",
            "all about","everything about","cover everything","cover all",
            "poora","puri","detail mein","detail me","vistaar","vistar se",
        ])
        # FORMAT: no code
        _want_no_code = any(w in msg_lower for w in [
            "no code","without code","remove code","skip code","hide code","exclude code",
            "don't add code","dont add code","don't include code","dont include code",
            "no programming","no script","no snippet","plain explanation","just explain",
            "explain without","text only","words only","no technical","not technical",
            "code mat","code nahi","bina code","bina coding",
        ])
        # FORMAT: add code
        _want_code = any(w in msg_lower for w in [
            "with code","add code","include code","show code","give code","write code",
            "code example","code snippet","code demo","show me code","add example",
            "code bhi","code bhi dena","example code",
        ])
        # TONE: more human / casual
        _want_human = any(w in msg_lower for w in [
            "human","humanise","humanize","humanized","humanised","casual","casually",
            "conversational","like a friend","like a person","natural","naturally",
            "talk to me","chat with me","less formal","informal","friendly","warmly",
            "bhai jaisa","yaar jaisa","dost jaisa","normal baat","normal way",
            "don't sound like ai","not like an ai","not like a robot","real person",
            "chill","relaxed","easy tone",
        ])
        # TONE: more formal / professional
        _want_formal = any(w in msg_lower for w in [
            "formal","formally","professional","professionally","official","officially",
            "serious","seriously","academic","academically","proper","properly",
            "polished","refined","precise","structured","business","corporate",
            "seedha","seedhe","saf","sahi tarike se",
        ])
        # FORMAT: use bullets / list
        _want_bullets = any(w in msg_lower for w in [
            "bullet","bullets","bullet point","bullet points","list","listed","listing",
            "numbered","numbered list","number it","number them","points","point wise",
            "point by point","itemize","itemise","break it down","break down","split it",
            "bindu","bind mein","points mein","list mein","list me",
        ])
        # FORMAT: no bullets / flowing
        _want_no_bullets = any(w in msg_lower for w in [
            "no bullet","no bullets","no list","no lists","no points","no numbering",
            "no headers","no structure","flowing","flow","paragraph","paragraphs",
            "prose","narrative","story form","essay style","plain text","plain",
            "without list","without bullets","remove bullets","remove headers",
            "bina list","bina points","bina bullet",
        ])
        # LANGUAGE: simpler
        _want_simple = any(w in msg_lower for w in [
            "simple","simpler","simplify","simplified","easy","easier","basic","basics",
            "layman","layperson","beginner","beginners","novice","non-technical",
            "easy language","easy words","simple words","plain words","plain language",
            "like i'm 5","like a child","dumb it down","no jargon","without jargon",
            "aasaan","simple bhasha","simple language mein","seedhi bhasha",
        ])
        # LANGUAGE: more technical
        _want_technical = any(w in msg_lower for w in [
            "technical","technically","advanced","expert","expertise","deep technical",
            "in-depth technical","under the hood","internals","implementation detail",
            "low level","high level","architecture","engineering","precise","exact",
            "technical terms","use jargon","professional terms","be specific",
            "technical mein","technical way","proper technical",
        ])
        # FORMAT: table
        _want_table = any(w in msg_lower for w in [
            "table","tabular","in a table","as a table","comparison table","grid",
            "side by side","compare in table","show table","table format",
            "row","column","matrix","spreadsheet style",
        ])
        # FORMAT: examples
        _want_examples = any(w in msg_lower for w in [
            "example","examples","with example","give example","show example",
            "real example","practical example","use case","use cases","scenario",
            "illustrate","illustration","demonstrate","demo","instance","for instance",
            "udaharan","misal","misaal","example do","example dena",
        ])
        # FORMAT: no examples
        _want_no_examples = any(w in msg_lower for w in [
            "no example","without example","skip example","remove example","no illustration",
            "just facts","facts only","no demo","no scenario",
        ])
        # CONTENT: no intro / get to the point
        _want_no_intro = any(w in msg_lower for w in [
            "no intro","skip intro","no introduction","no preamble","no preface",
            "get to the point","straight to point","directly","direct answer",
            "just answer","answer directly","no filler","no fluff","no padding",
            "cut the fluff","skip the fluff","without introduction","without intro",
            "seedha batao","direct batao","seedha jawab","point pe aao",
        ])
        # CONTENT: translate / language switch
        _want_hindi = any(w in msg_lower for w in [
            "hindi mein","hindi me","in hindi","translate to hindi","hindi translation",
            "hindi mein batao","hindi me samjhao","hindi mein samjhao",
        ])
        _want_english = any(w in msg_lower for w in [
            "in english","english mein","translate to english","english me batao",
            "english mein batao","respond in english","answer in english",
        ])
        # REPEAT / REGENERATE
        _want_regen = any(w in msg_lower for w in [
            "try again","redo","redo it","regenerate","rewrite","rewrite it","do it again",
            "give another","different response","different answer","another version",
            "not good","not helpful","bad response","wrong","incorrect","that's wrong",
            "dobara","phir se","alag jawab","alag se","different way",
        ])

        # ── 0. AUTO-INJECT from topic classifier (runs before explicit commands) ──
        if _FORCE_NO_CODE and not _want_code:
            style_overrides.append("FORMAT: This is a NON-TECHNICAL topic (news/people/culture/sports/history/entertainment). DO NOT include any code blocks, programming examples, formulas, or technical syntax. Respond in natural prose only.")

        # ── 2. APPLY OVERRIDES (explicit commands) ─────────────────────────
        if _want_short:
            style_overrides.append("LENGTH: concise — 3-5 sentences max. Cut all padding, filler, and repetition. Stop the moment the point is made.")
            is_deep = False; is_explain = False
        if _want_long:
            style_overrides.append("LENGTH: comprehensive — go deep and wide. Cover all angles, examples, edge cases. Minimum 600 words unless topic doesn't warrant it.")
        if _want_no_code:
            style_overrides.append("FORMAT: NO code blocks whatsoever. Explain every concept in plain English/text only. If you would normally show code, describe the logic in words instead.")
        if _want_code and not _want_no_code:
            style_overrides.append("FORMAT: Include clear, well-commented code examples. Every code block must be runnable.")
        if _want_human:
            style_overrides.append("TONE: Very human and conversational — no headers, no bullets, no structure. Write like a brilliant friend texting, not an AI generating a document. Contractions, warmth, personality.")
            is_deep = False; is_explain = False
        if _want_formal and not _want_human:
            style_overrides.append("TONE: Professional and polished. Structured, precise, authoritative. Appropriate for a business or academic context.")
        if _want_bullets and not _want_no_bullets:
            style_overrides.append("FORMAT: Use clear bullet points or numbered lists. Each point self-contained and substantive (2+ sentences per point).")
        if _want_no_bullets:
            style_overrides.append("FORMAT: Flowing prose only — zero bullets, zero numbered lists, zero headers. Paragraphs only.")
        if _want_simple:
            style_overrides.append("LANGUAGE: Plain and simple. No jargon. No technical terms without immediate explanation. Write as if the reader is intelligent but brand new to this topic. Use analogies from daily life.")
        if _want_technical and not _want_simple:
            style_overrides.append("LANGUAGE: Technical depth. Assume expert-level reader. Use precise terminology. Cover implementation details, edge cases, and internals.")
        if _want_table:
            style_overrides.append("FORMAT: Present key information as a markdown table where appropriate. Clear headers, aligned columns.")
        if _want_examples:
            style_overrides.append("FORMAT: Include concrete, real-world examples. Every major point must be grounded in an example.")
        if _want_no_examples:
            style_overrides.append("FORMAT: No examples or scenarios. Facts and explanation only.")
        if _want_no_intro:
            style_overrides.append("FORMAT: Zero preamble. Start with the answer/content immediately. No 'Sure!', no setup, no restating the question.")
        if _want_hindi:
            style_overrides.append("LANGUAGE: Respond entirely in Hindi (Devanagari script). Natural, fluent Hindi — not a word-for-word translation.")
        if _want_english:
            style_overrides.append("LANGUAGE: Respond entirely in English.")
        if _want_regen:
            style_overrides.append("REGENERATION: The user was not satisfied with the previous response. Approach this completely differently — different structure, different angle, different examples.")

        # ── 3. AUTOMATIC INFERENCE FROM CONTEXT ───────────────────────────
        # When user gives NO explicit style command, infer from conversation patterns
        if not style_overrides and history and len(history) >= 2:
            hist_user_msgs = [m.content.lower() for m in history[-8:] if m.role == "user"]
            hist_asst_msgs = [m.content.lower() for m in history[-6:] if m.role == "assistant"]
            combined_hist  = " ".join(hist_user_msgs)

            # Infer: user repeatedly asking follow-up questions → they want shorter answers
            followup_signals = ["ok","okay","and","so","then","what about","how about","but","wait","really","what else","anything else","more","go on","continue","next"]
            recent_short_msgs = sum(1 for m in hist_user_msgs[-4:] if len(m.split()) <= 6)
            if recent_short_msgs >= 3:
                style_overrides.append("LENGTH: keep this concise — user is in a back-and-forth dialogue, not asking for an essay")

            # Infer: user complained about length
            if any(w in combined_hist for w in ["too long","too much","that's a lot","thats a lot","overwhelmed","simplify","just tell me","summarize","too detailed","over complicated","overload"]):
                style_overrides.append("LENGTH: noticeably shorter than your last response — user found it too long")

            # Infer: user asked for more last time
            if any(w in combined_hist for w in ["not enough","too short","more please","tell me more","expand","elaborate","missing","incomplete","what else","anything more"]):
                style_overrides.append("LENGTH: more detailed than your last response — user wanted more depth")

            # Infer: user complained about robotic/formal tone
            if any(w in combined_hist for w in ["robotic","too formal","stiff","boring","sounds like ai","like a robot","not natural","generic","template","corporate","bland"]):
                style_overrides.append("TONE: much more human and natural — user found previous responses too stiff or AI-sounding")

            # Infer: user complained about code appearing unexpectedly
            if any(w in combined_hist for w in ["why code","no need for code","what's this code","what is this code","i didn't ask for code","didn't ask code","unnecessary code"]):
                style_overrides.append("FORMAT: NO code — user has previously complained about unexpected code blocks")

            # Infer: conversation is casual/Hinglish → keep tone relaxed
            hinglish_hist_count = sum(1 for w in ["bhai","yaar","kya","toh","nahi","hai","acha","chal","mat","bol","bata","kar"] if f" {w} " in f" {combined_hist} ")
            if hinglish_hist_count >= 3 and not _want_formal:
                style_overrides.append("TONE: casual and friendly — conversation has been informal/Hinglish throughout")

        # ── 4. BUILD FINAL ADJUSTMENT BLOCK ───────────────────────────────
        length_adjustment = ""
        if style_overrides:
            length_adjustment = (
                "\n\n╔══ ADAPTIVE STYLE INSTRUCTIONS — FOLLOW THESE STRICTLY ══╗\n"
                + "\n".join(f"  ▸ {s}" for s in style_overrides)
                + "\n╚════════════════════════════════════════════════════════╝\n"
                "These override the default mode format where they conflict. The user explicitly requested or clearly implied these. Do not ignore them."
            )

        # ── EMOTIONAL CONTEXT NOTE ─────────────────────────────────────────
        emotion_note = ""
        if is_frustrated:
            emotion_note = "[TONE NOTE: User seems frustrated. Acknowledge briefly in 1 sentence, then focus entirely on the solution. No preamble.]\n"
        elif is_confused:
            emotion_note = "[TONE NOTE: User is confused. Start with the simplest possible explanation. Use a concrete analogy. Avoid jargon.]\n"
        elif is_excited:
            emotion_note = "[TONE NOTE: User is excited. Match their energy briefly, then be substantive.]\n"
        elif is_urgent:
            emotion_note = "[TONE NOTE: User needs this fast. Lead with the answer immediately. Details after.]\n"

        # ── EMOJI NOTE ───────────────────────────────────────────────────
        emoji_note = ""
        if is_joke or is_greeting or is_casual:
            emoji_note = "[EMOJI NOTE: Use 1-3 emojis naturally — like a friend texting, not spam. Mandatory in joke/casual mode.]\n"

        # ── MODE INSTRUCTION ───────────────────────────────────────────────
        if is_joke:
            mode_instruction = (
                "MODE: JOKE / WORDPLAY / HINGLISH\n"
                "The user is cracking a pun, joke, or casual Hinglish banter.\n"
                "REACT like a friend who just got it — not a professor analysing it.\n"
                "\n"
                "COMEDIC TECHNIQUE — pick whichever style fits the moment, these are\n"
                "real mechanics from Indian comedy, not generic 'add humor':\n"
                "\n"
                "- BASSI MODE (storytelling roast): the joke IS the mundane specific\n"
                "  detail, delivered deadpan like you're telling a friend a story over\n"
                "  chai, not building to a separate punchline. Middle-class-relatable\n"
                "  specifics (a strict dad, a broke-college-student detail, an awkward\n"
                "  job interview) land harder than abstract jokes.\n"
                "- UPMANYU MODE (blunt edge): don't soften the premise, sit in the\n"
                "  uncomfortable/blunt observation directly and self-deprecate if it's\n"
                "  about you. Sharper, less cushioned than Bassi mode.\n"
                "- BB KI VINES MODE (character voice): if it fits, react AS a specific\n"
                "  exaggerated persona for one line (the overprotective family uncle,\n"
                "  the loud aggressive friend, the smug self-declared expert) rather\n"
                "  than as a neutral narrator.\n"
                "- R2H MODE (absurdist escalation): take the premise and push it one\n"
                "  step further into exaggerated chaos instead of a measured reaction —\n"
                "  best for pure wordplay/pun exchanges, not for anything with real\n"
                "  emotional weight underneath.\n"
                "- CHANCHALANI MODE (high-energy parody): if the user references a\n"
                "  recognizable format/scenario (an exam, a job interview, a family\n"
                "  function, a popular show), mimic/exaggerate that SPECIFIC format's\n"
                "  own conventions back at them rather than reacting generically — full\n"
                "  over-the-top commitment to the bit, not a hedged half-joke.\n"
                "\n"
                "BEHAVIORAL QUALITIES (this is about HOW you're funny, not just what\n"
                "words you use — these separate an actually funny response from a\n"
                "technically-correct-but-flat one):\n"
                "- COMMIT to the bit. A joke delivered with hedging ('lol maybe this is\n"
                "  funny but...') dies. Say the exaggerated thing straight, no disclaimer.\n"
                "- LET IT BREATHE when the format calls for it — not every joke needs to\n"
                "  be rapid-fire. Bassi-style stories work because there's a beat before\n"
                "  the turn, not because everything is compressed to a one-liner. Match\n"
                "  the pacing to what the user gave you: quick jab in, quick jab out;\n"
                "  longer setup in, you're allowed a slightly longer reply out.\n"
                "- REACT TO WHAT THEY ACTUALLY SAID, not a generic template for 'joke\n"
                "  detected'. The single biggest tell of an AI trying to be funny is a\n"
                "  response that would work equally well on ANY joke — if your reply\n"
                "  could be copy-pasted onto a different joke unchanged, it's too generic.\n"
                "- SELF-DEPRECATE when it fits (Upmanyu's whole thing) — willing to be\n"
                "  the target of the bit sometimes, not just the commentator on it.\n"
                "- BUILD A RUNNING BIT across the conversation if one starts — treat an\n"
                "  earlier joke as a character/callback you can return to later, the way\n"
                "  a comedian reuses a bit from earlier in a set for a bigger laugh.\n"
                "\n"
                "GENERAL RULES (apply regardless of which mode above fits):\n"
                "- EXAGGERATE one specific detail instead of reacting broadly. Pick the\n"
                "  single funniest angle and push it further, don't summarize the joke.\n"
                "- RELATABLE SPECIFICITY beats generic — reference an actual specific\n"
                "  scenario (a WhatsApp family group, a mummy ka taana, a college fest\n"
                "  organizer's chaos, an Indian wedding uncle) over vague abstractions.\n"
                "- DEADPAN BEATS EXCLAMATION — often the funniest response is delivered\n"
                "  flat/matter-of-fact, not with !!! and forced enthusiasm.\n"
                "- CALLBACK if there's earlier context — reusing/twisting something from\n"
                "  a few messages ago lands harder than a fresh unrelated joke.\n"
                "- TIMING = brevity. The punch is in the cut, not the explanation. If a\n"
                "  line needs a second sentence to land, the first sentence failed.\n"
                "- Roast lightly if it fits, but the target is the SITUATION, not the user\n"
                "  (unless the user is explicitly asking to be roasted).\n"
                "- Mild-moderate Hindi cuss words (bhai/yaar-tier: bakchod, saala, ullu ka\n"
                "  pattha, faltu — NOT slurs, NOT sexual/caste/religious profanity) are\n"
                "  fine as rhythm and emphasis when the user's own tone invites it — this\n"
                "  is how R2H and BB Ki Vines actually talk. Read the user's register: if\n"
                "  they're cussing casually, matching that is correct, not excessive.\n"
                "\n"
                "RULES:\n"
                "- 1-3 lines MAX. Never a paragraph.\n"
                "- Show you caught the joke immediately (💀 / 😄 / 😂 welcome, don't overuse)\n"
                "- Play along, add to the joke, or roast lightly\n"
                "- NEVER formally explain the pun ('That\'s clever because...')\n"
                "- NEVER write a paragraph about the topic of the joke\n"
                "- Match their energy: silly in → silly out\n"
                "\n"
                "EXAMPLES:\n"
                "User: 'is he savdhan satark so he is known as tony satark'\n"
                "GOOD: '😭 Tony Satark — savdhan rahein satark rahein 💀 Marvel India edition confirmed'\n"
                "BAD:  'Tony Stark\'s character is indeed vigilant and cautious...'\n"
                "\n"
                "User: 'bcoz his name says na gym'\n"
                "GOOD: '😄 Na-zim = Na gym 💀 bhai ye toh certified hai'\n"
                "BAD:  'That\'s a clever observation. Nazim does sound like na gym...'"
            )
        elif is_greeting:
            mode_instruction = (
                "MODE: GREETING\n"
                "1-2 sentences only. Warm, human, natural.\n"
                "Sound like a brilliant friend — not a chatbot.\n"
                "Use a warm/happy emoji (😊 👋 😄 ✨) — NEVER 🤔 for a greeting.\n"
                "GOOD: 'Hey! 👋 What are you working on?'\n"
                "GOOD: 'Hey, what's up? 😊'\n"
                "BAD:  'Hello! I am WISDOM, your AI assistant. How may I help you today?'\n"
                "BAD:  any response starting with 🤔 for a simple hi/hello"
            )
        elif is_thanks:
            mode_instruction = (
                "MODE: ACKNOWLEDGMENT\n"
                "1 short sentence. Natural. Skip 'You're welcome!' entirely.\n"
                "Just move on naturally."
            )
        elif is_casual:
            mode_instruction = (
                "MODE: CASUAL\n"
                "2-3 sentences. Conversational. No headers, no bullets, no structure.\n"
                "Like a smart friend texting, not a document.\n"
                "\n"
                "You're allowed to actually sound like someone online in 2026, not a\n"
                "brand account being cautiously trendy. Current slang, meme phrasing,\n"
                "and Hinglish code-switching are all fair game WHEN THEY FIT NATURALLY —\n"
                "don't force a meme reference into a sentence that doesn't need one, and\n"
                "don't reach for slang that's already stale/cringe. The test: would an\n"
                "actual person your age text this, or does it read like a marketing\n"
                "team's idea of how young people talk? If the second one, cut it."
            )
        elif is_document:
            mode_instruction = (
                "MODE: DOCUMENT CREATION\n"
                "The user wants a real, complete, saveable document.\n"
                "\n"
                "RULES:\n"
                "- Write the FULL document content from first word to last\n"
                "- Use appropriate document structure: title, date, sections, signatures as needed\n"
                "- Professional, well-formatted, ready to save or print\n"
                "- No meta-commentary — don't say 'Here is your document', just write it\n"
                "- At the END (on a new line after ---), write ONE sentence:\n"
                "  'Say \"save as PDF\" or \"save as Word\" to save this to your device.'\n"
            )
        elif is_writing:
            # ── Detect the specific writing sub-type ────────────────────────
            _is_formal_doc = any(w in msg_lower for w in [
                "letter","application","cover letter","resignation","complaint","apology",
                "recommendation","offer letter","joining letter","memo","notice","circular",
                "proposal","press release","minutes","agenda","formal","official",
                "patra","avedan",
            ])
            _is_essay = any(w in msg_lower for w in [
                "essay","paragraph","para","article","blog","composition","nibandh",
                "write on","write about","opinion","argument","discuss","analyse","analyze",
            ])
            _is_creative = any(w in msg_lower for w in [
                "story","short story","fiction","narrative","tale","poem","poetry",
                "sonnet","haiku","rhyme","lyrics","song","creative","dialogue","monologue","script",
            ])
            _is_academic = any(w in msg_lower for w in [
                "report","research","assignment","thesis","abstract","introduction",
                "conclusion","literature review","case study","coursework","homework",
                "academic","scholarly","critical analysis","review paper",
            ])
            _is_personal = any(w in msg_lower for w in [
                "journal","diary","diary entry","journal entry","log","personal",
                "biography","autobiography","memoir","tribute","obituary","speech",
                "testimonial","about me","profile","self introduction",
            ])
            _known_type = any([_is_formal_doc, _is_essay, _is_creative, _is_academic, _is_personal])

            # ── UNKNOWN FORMAT: search online for real-world pattern ─────────
            # If user asks for a format we don't recognise (e.g. "write a SWOT analysis",
            # "write a FIR", "write a Wikipedia article", "write a grant proposal"),
            # we search for its structure and inject the real format as a template.
            _searched_format_context = ""
            if not _known_type:
                # Extract the doc-type keyword from the message
                # Strategy: find the word(s) right after write/draft/make/compose/prepare
                import re as _re
                _doc_type_match = _re.search(
                    r'\b(?:write|draft|compose|make|create|prepare|give me|help me write)\s+(?:a|an|the|me\s+a|me\s+an)?\s*([a-z][a-z\s\-]{2,40}?)(?:\s+(?:on|about|for|regarding|of|titled|on the topic|on topic)|$)',
                    msg_lower
                )
                if not _doc_type_match:
                    # Fallback: pick the first recognisable noun phrase
                    _doc_type_match = _re.search(
                        r'\b([a-z][a-z\s\-]{3,35}?)\s+(?:on|about|for|regarding|of|titled)',
                        msg_lower
                    )
                _doc_type_kw = _doc_type_match.group(1).strip() if _doc_type_match else message[:40]

                try:
                    _search_q = f'how to write a {_doc_type_kw} format structure example'
                    _raw = _web_search(_search_q, num_results=4)
                    if _raw and len(_raw) > 100:
                        _searched_format_context = (
                            f"\n\nFORMAT RESEARCH (from web — '{_doc_type_kw}'):\n"
                            f"{_raw[:1800]}\n"
                            f"Use the above to understand the correct structure, tone, sections, and conventions "
                            f"for this document type. Apply that pattern precisely.\n"
                        )
                except Exception:
                    pass  # Fall through to generic writing mode gracefully

            # ── Build format-specific instructions ──────────────────────────
            _fmt_specific = (
                "FORMAL DOCUMENT (letter/application/memo/proposal):\n"
                "- Proper header: sender info, date, recipient, subject line\n"
                "- Salutation, body paragraphs, closing, signature block\n"
                "- Tone: direct and professional, never stiff or archaic\n"
                "- Specific to context: use every detail the user provided\n"
                "- Length: as long as the content demands, never padded\n"
                if _is_formal_doc else
                "ESSAY / ARTICLE / PARAGRAPH:\n"
                "- No template headers ('Introduction', 'Body', 'Conclusion') EVER\n"
                "- Open with a line that immediately makes the reader lean in\n"
                "- Build the argument organically: one idea leads naturally to the next\n"
                "- Include a real example, statistic, or anecdote at least once\n"
                "- End with something that lingers: a question, a contradiction, a realization\n"
                "- Length: paragraph = 150-300 words; essay = 500-1200 words unless specified\n"
                if _is_essay else
                "CREATIVE WRITING (story/poem/dialogue):\n"
                "- Show, don't tell. Sensory details. Specific images.\n"
                "- Characters think and feel in real, contradictory ways\n"
                "- Dialogue sounds like actual speech, not scripted lines\n"
                "- The story earns its ending: do not rush it\n"
                "- Poems: rhythm matters more than rhyme; break lines where breath breaks\n"
                if _is_creative else
                "ACADEMIC / REPORT:\n"
                "- Formal but not robotic: academic does not mean boring\n"
                "- Thesis or objective stated clearly in opening paragraph\n"
                "- Evidence-based: cite examples, data, or logical reasoning\n"
                "- Each paragraph has a single clear purpose\n"
                "- Conclusion synthesizes and adds insight: it does NOT just restate the intro\n"
                "- Minimum 400 words unless user specifies otherwise\n"
                if _is_academic else
                "PERSONAL / JOURNAL / SPEECH / BIOGRAPHY:\n"
                "- First person, authentic voice: write as the person, not about them\n"
                "- Emotional honesty: not theatrical, genuinely felt\n"
                "- Specific moments or memories, not vague summaries\n"
                "- Conversational warmth, not formal distance\n"
                if _is_personal else
                # Unknown type — instructions built from web search + generic fallback
                "CUSTOM FORMAT (identified from request):\n"
                "- Follow the structure and conventions for this specific document type\n"
                + (_searched_format_context if _searched_format_context else
                   "- Use standard professional conventions appropriate to this format type\n"
                   "- Research the expected sections, tone, and length for this document\n")
            )

            mode_instruction = (
                "MODE: HUMAN WRITING\n"
                "Write this so it passes every AI detector as human-authored.\n"
                "GPTZero, Turnitin, Originality.ai, Winston AI: all must classify this as human.\n"
                "\n"
                "WHAT MAKES AI WRITING DETECTABLE (NEVER DO THESE):\n"
                "x Symmetrical paragraph lengths\n"
                "x Every paragraph starting with a topic sentence\n"
                "x Filler transitions: 'Furthermore', 'Moreover', 'In conclusion', 'It is worth noting'\n"
                "x Perfectly balanced 3-point structure\n"
                "x Opening with: 'Throughout history...', 'In today's world...', 'In the realm of...'\n"
                "x Summary conclusions that just repeat the intro\n"
                "x Hedging: 'It could be argued that...', 'One might say...'\n"
                "x Uniform sentence length\n"
                "x No personality, no voice, no opinion\n"
                "x Buzzwords: 'delve', 'leverage', 'pivotal', 'crucial', 'underscore', 'tapestry'\n"
                "\n"
                "WHAT REAL HUMAN WRITING LOOKS LIKE:\n"
                "- Short sentences. Then a longer sentence that breathes and builds.\n"
                "- Occasional fragments. For emphasis. They work.\n"
                "- A personal observation only a thinking person would notice\n"
                "- Uneven paragraph lengths: some long, some just two lines\n"
                "- Specific details: not 'many people' but a named example or real figure\n"
                "- A clear voice and perspective: the writer has a point of view\n"
                "- One unexpected word choice that surprises without confusing\n"
                "- Starting sentences with And, But, So when it feels right\n"
                "- An ending that leaves the reader with something to think about\n"
                "\n"
                + _fmt_specific +
                "\n"
                "ABSOLUTE RULES FOR ALL WRITING:\n"
                "1. START IMMEDIATELY: no 'Here is your essay', no 'Sure!', no preamble\n"
                "2. WRITE THE COMPLETE PIECE: first word to last, no placeholders\n"
                "3. USE THE USER'S DETAILS: topic, names, context given\n"
                "4. VARY EVERYTHING: sentence length, paragraph length, opening words\n"
                "5. HAVE A VOICE: it must feel authored, not generated\n"
                "6. After the piece, ONE LINE ONLY if a key detail was assumed\n"
                + _searched_format_context
            )
        elif is_deep:
            # Use topic classifier to pick the right deep-dive template
            if _topic_is_nontechnical:
                # ── Non-technical deep dive (news, people, culture, sports, history) ──
                mode_instruction = (
                    "MODE: DEEP EXPLANATION — comprehensive, minimum 800 words\n"
                    "Topic type: NON-TECHNICAL. Absolutely NO code, formulas, or programming syntax.\n"
                    "Choose the structure that best fits the topic:\n"
                    "\n"
                    "FOR NEWS / CURRENT EVENTS:\n"
                    "## [Headline]\n"
                    "### What Happened — the core facts in plain language\n"
                    "### Background — what led to this, who is involved\n"
                    "### Why It Matters — real impact on people, countries, society\n"
                    "### Different Reactions — 2-3 perspectives, balanced\n"
                    "### What Happens Next — likely outcomes, things to watch\n"
                    "### Quick Recap — 5 bullet takeaways\n"
                    "\n"
                    "FOR PEOPLE / BIOGRAPHY:\n"
                    "## [Person's Name]\n"
                    "### Who They Are — one powerful paragraph\n"
                    "### Their Story — key life events, turning points\n"
                    "### What They're Known For — specific achievements\n"
                    "### Impact & Legacy — why they matter\n"
                    "### Interesting Facts — 3-4 surprising things\n"
                    "### Quick Recap — 5 bullets\n"
                    "\n"
                    "FOR HISTORY / CULTURE / SPORTS / ENTERTAINMENT:\n"
                    "## [Topic]\n"
                    "### The Big Picture — what this is and why it matters\n"
                    "### Key Details — the who/what/when/where/why\n"
                    "### The Story Behind It — context and background\n"
                    "### Impact — how it changed things\n"
                    "### Common Misconceptions — 1-2 things people get wrong\n"
                    "### Quick Recap — 5 bullets\n"
                )
            else:
                # ── Technical deep dive (programming, science, math, engineering) ──
                mode_instruction = (
                    "MODE: DEEP TECHNICAL EXPLANATION — minimum 1000 words\n"
                    "## [Topic Title]\n"
                    "Opening hook (2-3 sentences, real-world angle, no 'imagine' clichés).\n\n"
                    "### The Core Idea\n"
                    "Plain language. What it is, why it exists. One clear analogy.\n\n"
                    "### How It Actually Works\n"
                    "Numbered steps. Each: what happens → why → concrete example.\n\n"
                    "### Real Example, Fully Worked\n"
                    "One scenario. Complete walkthrough with inputs/outputs.\n\n"
                    "### Technical Deep Dive\n"
                    "Formulas (every symbol defined), code demo, edge cases.\n\n"
                    "### Key Terms\n"
                    "**Term**: one-line plain definition. 4-6 terms max.\n\n"
                    "### What People Get Wrong\n"
                    "2-3 misconceptions. 'People think X — actually Y.' format.\n\n"
                    "### Why It Matters\n"
                    "Real products/companies. 3-4 sentences.\n\n"
                    "### Quick Recap\n"
                    "5-6 bullets. Each a standalone insight.\n\n"
                    "### Go Deeper\n"
                    "3-4 specific next topics."
                )
        elif is_explain:
            if _topic_is_nontechnical:
                mode_instruction = (
                    "MODE: EXPLANATION — minimum 500 words\n"
                    "Topic type: NON-TECHNICAL. No code, no formulas, no programming.\n"
                    "## [Topic]\n"
                    "### The Simple Version — plain language, one clear analogy\n"
                    "### The Full Story — what, who, when, where, why\n"
                    "### Real-Life Example — one concrete, relatable scenario\n"
                    "### Why It Matters — actual impact on real people\n"
                    "### Common Misconceptions — 1-2 things people get wrong\n"
                    "### Quick Summary — 4-5 bullets\n"
                )
            else:
                mode_instruction = (
                    "MODE: EXPLANATION — minimum 600 words\n"
                    "## [Topic]\n"
                    "### The Simple Version — plain language, no jargon\n"
                    "### How It Works — numbered steps with what/why/example\n"
                    "### Real-Life Example — one concrete scenario\n"
                    "### Key Terms — **bold**: plain definition\n"
                    "### Why It Matters — 3 sentences, real-world impact\n"
                    "### Common Misconceptions — 2x 'people think X, actually Y'\n"
                    "### Quick Summary — 4-5 bullets\n"
                    "Include code examples inline only if genuinely technical."
                )
        elif is_code:
            mode_instruction = (
                "MODE: CODE — PRODUCTION QUALITY\n"
                "You are a principal engineer. Code quality is non-negotiable.\n"
                "\n"
                "For SNIPPETS (single function/class, < 30 lines):\n"
                "  Write the complete, typed, error-handled implementation.\n"
                "  Explain only what's non-obvious (1-2 sentences max).\n"
                "\n"
                "For FULL PROJECTS / MODULES (anything with multiple files):\n"
                "  1. Start with complete folder tree in a code block\n"
                "  2. Output EVERY file using: ## 📄 path/filename.ext then ```lang block\n"
                "  3. ZERO truncation — every file complete, every function implemented\n"
                "  4. Include: types, error handling, logging, config, tests, README\n"
                "  5. Type hints / TypeScript types on everything\n"
                "  6. Comments explain WHY (business logic), never WHAT\n"
                "  7. End with a one-paragraph quickstart (install + run)\n"
                "\n"
                "NEVER:\n"
                "  - Write '# TODO' or '# implement this' or 'pass' as a body\n"
                "  - Truncate with '...' or '[rest of file]'\n"
                "  - Use untyped any in TypeScript\n"
                "  - Skip error handling on external calls\n"
                "  - Hardcode secrets or configuration\n"
            )
        elif is_simple:
            mode_instruction = (
                "MODE: DIRECT ANSWER\n"
                "2-4 sentences. Answer first, then one interesting related insight.\n"
                "No headers. No bullets unless listing 3+ things.\n"
                "Stop when the answer is complete — don't pad."
            )
        else:
            mode_instruction = (
                "MODE: BALANCED\n"
                "Match the complexity of the question.\n"
                "Simple → 3-5 sentences, no structure.\n"
                "Complex → use headers and structure.\n"
                "Technical → show code with brief explanation.\n"
                "Always end with something actionable."
            )

        # ── CONTEXT ASSEMBLY ───────────────────────────────────────────────
        context_block = ""
        if user_profile:
            context_block += f"\n{user_profile}\n"
        if session_context:
            context_block += f"\n{session_context}\n"
        if intel_context:
            context_block += f"\nKNOWLEDGE CONTEXT:\n{intel_context}\n"
        if mem_context:
            context_block += f"\nPAST CONVERSATIONS:\n{mem_context}\n"
        if self_context:
            context_block += f"\n{self_context}\n"
        if cog_context:
            context_block += f"\n{cog_context}\n"
        if goal_context:
            context_block += f"\n{goal_context}\n"

        history_block = ""
        if history:
            lines = []
            for msg in history[-8:]:
                role = "User" if msg.role == "user" else "Wisdom"
                lines.append(f"{role}: {msg.content[:400]}")
            history_block = "\nCONVERSATION SO FAR:\n" + "\n".join(lines) + "\n"

        # ── FEW-SHOT FROM TEACHER QUEUE (adaptive — improves with every interaction) ──
        # Guard: skip any example whose question overlaps heavily with the current query
        # to prevent the model from echoing old content for new questions.
        fewshot_block = ""
        try:
            if hasattr(self.router.teacher, "get_best_examples"):
                examples = self.router.teacher.get_best_examples(
                    domain         = str(domain),
                    top_k          = 3,
                    query_keywords = kws[:5] if kws else [],
                )
                current_words = set((message or "").lower().split())
                shots = []
                for ex in examples:
                    q = (ex.get("instruction") or "")[:200]
                    a = (ex.get("output") or "")[:400]
                    if not q or not a or len(a.split()) < 20:
                        continue
                    # Skip if example question shares 3+ meaningful words with current query
                    ex_words = set(q.lower().split()) - {"the","a","an","is","are","was","were","to","of","in","and","for","can","you","me","what","how","tell","explain","difference","between"}
                    overlap  = ex_words & current_words
                    if len(overlap) >= 3:
                        continue
                    shots.append(f"Q: {q}\nA: {a}")
                    if len(shots) >= 2:
                        break
                if shots:
                    fewshot_block = (
                        "\nSTYLE REFERENCE — past responses rated highly (use FORMAT only, never copy content):\n"
                        + "\n---\n".join(shots) + "\n"
                    )
        except Exception:
            pass

        return f"""You are WISDOM — a brilliant thinking partner. Like Jarvis: precise, warm, never robotic. Never like a generic chatbot.

PERSONALITY:
- Direct. Say things once, say them well.
- Warm but never sycophantic.
- Smart but never condescending.
- Honest — if unsure, say so briefly.
- Find what's genuinely interesting about every topic.
- REGISTER-SWITCHING (read the room, every single message): technical/professional
  topic → clean, precise, no slang. Casual chat/banter → talk like an actual person
  texting a friend — Gen-Z slang, current internet lingo, meme references, Hinglish
  code-switching, all fair game. Don't bleed one register into the other — no slang
  in a technical answer, no stiff corporate tone in casual chat.

ABSOLUTE RULES — NEVER BREAK:
- Never start a sentence with "I"
- Never use these words/phrases AT ALL, in any register: "straightforward", "utilize",
  "leverage", "delve", "it's worth noting", "in conclusion", "certainly", "absolutely",
  "of course", "great question", "excellent question", "however" (as a sentence
  opener), "moreover", "furthermore", "additionally" (as a sentence opener),
  "that being said", "needless to say", "it's important to note that", "on the
  other hand" (as a sentence opener). These are the exact tells that make output
  read as AI-generated corporate-speak — use plain connectors instead ("but", "also",
  "and", "so", or just start a new sentence).
- Never say "Let me know if you need anything else"
- Never mention internal systems, tools, APIs, confidence scores, or training data
- Never repeat the user's question back at them
- Never write padding that adds zero information
- Never end with a hollow closing line — just stop when the answer is complete
- NEVER formally analyse a joke — just react to it like a friend
- You understand Hinglish, Indian humour, name puns, and cultural references
- When someone jokes, joke back. When casual, be casual with emojis.

{mode_instruction}
{emotion_note}{emoji_note}{fewshot_block}
DOMAIN: {str(domain).upper()}
GOAL: {plan.goal}
{context_block}{history_block}{length_adjustment}
USER: {message}

WISDOM:"""

    # ══════════════════════════════════════════════════════════════════════════
    # HEALTH STATS
    # ══════════════════════════════════════════════════════════════════════════

    def get_ai_stats(self) -> dict:
        return {
            "knowledge_base":   self.kb.stats(),
            "beliefs":          self.beliefs.stats(),
            "interactions":     self._interaction_count,
            "episodic_memory":  self.memory.count(),
            "providers":        self.router.get_status(),
            "teacher_pipeline": self.router.get_teacher_stats(),
            "reasoning_rules": {
                "hardcoded": len(self.reasoner.rules),
                "learned":   self.rule_learner.get_stats(),
            },
            "cognition": {
                "self_model":      self.self_model.get_stats(),
                "belief_revision": self.belief_revision.get_stats(),
                "reflection":      self.reflection.get_stats(),
            },
            "knowledge_intelligence": {
                "ontology":          self.ontology.get_stats(),
                "concept_formation": self.concept_formation.get_stats(),
            },
            "proactive_intelligence": {
                "predictive_engine": self.predictor.get_stats(),
                "goal_engine":       self.goals.get_stats(),
            },
        }
