"""
SENTIENT AI v2 — Multi-Provider AI Router
==========================================
This module solves the fundamental problem: "What happens when free APIs die?"

ANSWER: By then, YOUR model has already learned everything from them.

TEACHER-STUDENT ARCHITECTURE:
═══════════════════════════════
Every API call through this router is simultaneously:
  1. An inference call (get the answer NOW)
  2. A teacher interaction (save the answer as training data for YOUR model)
  3. A quality assessment (score the response — only good responses train your model)

Timeline:
  Week 1-4:   Groq/Gemini answer everything. Your model collects training data.
  Week 4-8:   Kaggle trains your model on collected data. Quality monitored.
  Week 8+:    Your model quality crosses threshold → auto-switches to your model
  Future:     Free APIs die → your model already trained → zero disruption

PROVIDER CHAIN (in priority order):
  1. Your own trained model (if quality threshold met)
  2. Groq — LLaMA 3.3 70B — fastest, 500+ t/s — PRIMARY TEACHER
  3. Gemini — 1.5 Flash/Pro — MULTIMODAL teacher, images/video
  4. OpenRouter — 50+ free models — fallback teacher
  5. Together AI — LLaMA 405B — last resort teacher

AUTO MODEL SELECTION:
  Task type → best model for that task:
  fast:         LLaMA 3.1 8B (quick questions, planning pass)
  reasoning:    LLaMA 3.3 70B or DeepSeek R1 (complex thinking)
  coding:       DeepSeek Coder or Qwen 2.5 Coder
  vision:       Gemini 1.5 Flash (ONLY free multimodal model)
  long_context: Gemini 1.5 Pro (1M token context)
  agent:        LLaMA 3.3 70B (tool use, structured output)

QUALITY SCORING:
  Every response is scored 0-10 based on:
  - Length (too short = bad, appropriate = good)
  - Coherence (does it make sense?)
  - Completeness (does it answer the question?)
  Only responses scoring >= cfg.providers.teacher_quality_threshold
  are saved as training data.

RATE LIMIT MANAGEMENT:
  - Each provider has its own request tracker
  - When a provider approaches its limit → pre-emptively switch
  - No waiting, no errors, seamless transition
  - Users never see "rate limit exceeded"
"""

from __future__ import annotations

import json
import os
import re
import time
import base64
import hashlib
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any

import requests

from backend.config import cfg, Limits
from monitoring.logger import get_logger, metrics

# Quantum optimizer — lazy import (works without qiskit installed)
_quantum_opt = None
def _get_quantum():
    global _quantum_opt
    if _quantum_opt is None:
        try:
            from backend.cognition.quantum_optimizer import QuantumOptimizer
            _quantum_opt = QuantumOptimizer()
        except Exception:
            pass
    return _quantum_opt

logger = get_logger("sentient.router")

# ══════════════════════════════════════════════════════════════════════════════
# OWN MODEL PROVIDER — loads Luckylobster/wisdom_ai from HuggingFace
# ══════════════════════════════════════════════════════════════════════════════

class OwnModelProvider:
    """
    Calls WISDOM's own trained model via HuggingFace Inference API.
    No local RAM/GPU needed — runs on HF's servers.
    Used as Priority 0: tried first on every request.
    Falls back to API providers if HF is unavailable or cold-starting.
    """

    # HF Inference API endpoint.
    # NOTE: _HF_URL (the old "classic" api-inference.huggingface.co endpoint)
    # has been removed from the attempt list — confirmed in production logs
    # that this domain no longer resolves at all (NameResolutionError on every
    # single call), so trying it was pure wasted latency on every generation.
    # HuggingFace has fully migrated to the router endpoint below.
    _HF_URL        = "https://api-inference.huggingface.co/models/{repo}"  # kept for reference, not used
    _HF_ROUTER_URL = "https://router.huggingface.co/hf-inference/models/{repo}"

    def __init__(self) -> None:
        self._ready                = False
        self._failed               = False
        self._load_attempted       = False
        self._consecutive_failures = 0
        # Never permanently disable — reset failure counter every 10 minutes
        # so DNS / network blips don't kill the model for the whole session
        self._max_failures         = 5
        self._last_failure_time    = 0.0

    def _check(self) -> bool:
        """Verify repo and token are configured."""
        import time as _time
        # Reset failure counter if it's been >10 minutes since last failure
        # This lets the model recover after Render DNS blips at startup
        if self._consecutive_failures >= self._max_failures:
            if _time.time() - self._last_failure_time > 600:
                logger.info("Own model: resetting failure counter after cooldown")
                self._consecutive_failures = 0
                self._failed = False
                self._load_attempted = False

        if self._load_attempted:
            return self._ready

        self._load_attempted = True
        repo  = cfg.providers.own_model_repo
        token = cfg.providers.own_model_token

        if not repo or not token:
            logger.info("Own model: HF_MODEL_REPO or HF_TOKEN not set — skipping")
            self._failed = True
            return False

        self._ready = True
        logger.info("Own model (HF Inference API) ready", extra={"repo": repo})
        return True

    def generate(
        self,
        prompt:      str,
        system:      str   = "",
        temperature: float = 0.75,
        max_tokens:  int   = 512,
    ) -> str | None:
        """
        Call your HuggingFace model via Inference API.
        Retries on cold start (503) and DNS errors.
        Returns None on failure so caller falls back to other providers.
        """
        import time as _time
        if self._failed:
            return None
        if not self._check():
            return None
        if self._consecutive_failures >= self._max_failures:
            # Check if cooldown period passed
            if _time.time() - self._last_failure_time < 600:
                return None
            # Cooldown passed — reset and try again
            self._consecutive_failures = 0
            self._failed = False
            self._load_attempted = False
            if not self._check():
                return None

        repo  = cfg.providers.own_model_repo
        token = cfg.providers.own_model_token
        # Only the router URL — the classic endpoint is confirmed dead (DNS
        # no longer resolves), so there is no working fallback URL to try.
        urls  = [
            self._HF_ROUTER_URL.format(repo=repo),
        ]

        system_msg = system or (
            "You are WISDOM, a reasoning assistant with a knowledge base. "
            "You reason carefully and thoughtfully before answering. "
            "You are direct, warm, and insightful — like a brilliant friend, "
            "not a textbook. You never say hollow phrases like 'Great question!' "
            "or 'Certainly!'. You think before you speak."
        )

        # Format as chat string — works for most instruction-tuned models
        formatted = f"<|system|>\n{system_msg}\n<|user|>\n{prompt}\n<|assistant|>\n"

        payload = {
            "inputs": formatted,
            "parameters": {
                "max_new_tokens":     max_tokens,
                "temperature":        max(temperature, 0.01),
                "top_p":              0.92,
                "repetition_penalty": 1.15,
                "do_sample":          temperature > 0,
                "return_full_text":   False,   # Only return new tokens
            },
            "options": {
                "wait_for_model": True,    # Don't fail on cold start — wait
                "use_cache":      False,
            }
        }

        import time as _time
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

        # Try each URL with up to 3 attempts (handles cold start + DNS blips)
        for url in urls:
            for attempt in range(3):
                wait = [0, 15, 30][attempt]  # HF cold start needs up to 40s
                if wait:
                    logger.info(f"Own model: waiting {wait}s before retry (attempt {attempt+1})")
                    _time.sleep(wait)
                try:
                    resp = requests.post(
                        url,
                        headers = headers,
                        json    = payload,
                        timeout = 45,  # Increased for cold start
                    )

                    if resp.status_code == 503:
                        # Model is loading (cold start) — retry with longer wait
                        logger.info(f"Own model cold-starting (503), attempt {attempt+1}/3")
                        continue  # retry this URL

                    if resp.status_code == 200:
                        data = resp.json()
                        if isinstance(data, list) and data:
                            text = data[0].get("generated_text", "").strip()
                        elif isinstance(data, dict):
                            text = (data.get("generated_text") or
                                    data.get("choices", [{}])[0].get("message", {}).get("content", "")).strip()
                        else:
                            text = ""

                        if text:
                            self._consecutive_failures = 0
                            logger.info("Own model responded", extra={"repo": repo, "url": url, "words": len(text.split())})
                            return text
                        # Empty response — try next URL
                        break

                    if resp.status_code in (401, 403):
                        logger.warning(f"Own model auth error {resp.status_code} — check HF_TOKEN")
                        self._failed = True
                        return None

                    if resp.status_code == 400:
                        # "Model not supported by provider hf-inference" is a
                        # permanent configuration problem, not a transient one —
                        # confirmed in production logs to fail identically on
                        # every single call. Trip the cooldown immediately
                        # instead of burning a failed request on every future
                        # generation until the natural failure counter climbs.
                        logger.warning(
                            f"Own model HTTP 400 on {url}: {resp.text[:150]} — "
                            f"treating as permanent, cooling down for 10 min"
                        )
                        self._consecutive_failures = self._max_failures
                        self._last_failure_time = _time.time()
                        return None

                    logger.warning(f"Own model HTTP {resp.status_code} on {url}: {resp.text[:150]}")
                    break  # Try next URL

                except requests.Timeout:
                    logger.warning(f"Own model timeout on {url} attempt {attempt+1}")
                    if attempt == 2:
                        break  # Move to next URL
                except Exception as e:
                    logger.warning(f"Own model error on {url}: {e}")
                    break  # Try next URL (DNS error etc)

        # All URLs exhausted
        self._consecutive_failures += 1
        self._last_failure_time = _time.time()
        logger.warning(f"Own model unavailable after all retries (failures={self._consecutive_failures})")
        return None

    @property
    def is_available(self) -> bool:
        return self._ready and self._consecutive_failures < self._max_failures

    @property
    def attempted(self) -> bool:
        return self._load_attempted


# ── Paths for teacher-student data collection ──────────────────────────────────
_TEACHER_DIR  = Path("./data/teacher_student")
_TEACHER_DIR.mkdir(parents=True, exist_ok=True)
_TEACHER_QUEUE = _TEACHER_DIR / "teacher_queue.jsonl"
_QUALITY_LOG   = _TEACHER_DIR / "quality_log.jsonl"
_MODEL_SCORES  = _TEACHER_DIR / "model_scores.json"


# ══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ModelCandidate:
    """
    Represents a specific model on a specific provider.
    Used for task-type routing.
    """
    provider_name: str
    model_id:      str
    task_types:    list[str]    # Which tasks this model is best for
    supports_vision: bool = False
    context_length:  int  = 8_192


@dataclass
class ProviderHealth:
    """
    Tracks the health and rate limit status of one provider.
    Updated in real-time as requests are made.
    """
    name:          str
    rpm_limit:     int
    _request_times: deque = field(default_factory=deque)
    _error_count:   int   = 0
    _last_error:    float = 0.0
    _cooldown_sec:  int   = 30   # After generic error, wait this long
    _hard_blocked_until: float = 0.0   # After 429, block until this timestamp

    def record_success(self) -> None:
        """Record a successful request and prune old timestamps."""
        now = time.time()
        self._request_times.append(now)
        # Keep only last 60 seconds
        while self._request_times and self._request_times[0] < now - 60:
            self._request_times.popleft()

    def record_error(self) -> None:
        """Record a failed request for backoff tracking."""
        self._error_count += 1
        self._last_error   = time.time()

    def record_rate_limit(self) -> None:
        """Hard 429 — block this provider for 45 seconds then retry (shorter window = faster recovery)."""
        self._error_count     += 1
        self._last_error       = time.time()
        self._hard_blocked_until = time.time() + 45   # 45s — recovers faster while still respecting windows

    @property
    def current_rpm(self) -> int:
        now = time.time()
        return sum(1 for t in self._request_times if t > now - 60)

    @property
    def is_rate_limited(self) -> bool:
        return self.current_rpm >= (self.rpm_limit - 2)

    @property
    def is_in_cooldown(self) -> bool:
        if time.time() < self._hard_blocked_until:
            return True   # Hard-blocked after a 429
        if self._error_count == 0:
            return False
        return (time.time() - self._last_error) < self._cooldown_sec

    @property
    def requests_remaining(self) -> int:
        return max(0, self.rpm_limit - self.current_rpm)


@dataclass
class GenerationResult:
    """Result of a generation call, including quality metadata."""
    text:          str
    provider:      str
    model:         str
    quality_score: float = 0.0
    latency_ms:    int   = 0
    tokens_used:   int   = 0
    success:       bool  = True
    error:         str   = ""


# ══════════════════════════════════════════════════════════════════════════════
# RESPONSE QUALITY SCORER
# ══════════════════════════════════════════════════════════════════════════════

class ResponseQualityScorer:
    """
    Scores AI responses 0-10 for teacher-student training selection.

    Only high-quality responses (score >= threshold) become training data.
    This ensures your model learns from GOOD examples, not mediocre ones.

    Scoring criteria:
      +2.0  Appropriate length (50-500 words)
      +2.0  Structured response (headers, lists, or clear paragraphs)
      +2.0  Technical accuracy signals (code blocks, definitions, examples)
      +1.5  Complete (doesn't end mid-sentence or with "...")
      +1.5  Relevant (contains keywords from the question)
      +1.0  Professional tone (no excessive hedging, not just "I don't know")
    """

    def score(self, prompt: str, response: str) -> float:
        """Return quality score 0.0-10.0."""
        score = 0.0
        words = response.split()
        word_count = len(words)

        # 1. Length score (2.0 max)
        if 50 <= word_count <= 500:
            score += 2.0
        elif 20 <= word_count < 50 or 500 < word_count <= 800:
            score += 1.0
        elif word_count > 800:
            score += 0.5   # Too verbose
        # else: too short = 0

        # 2. Structure score (2.0 max)
        has_code    = bool(re.search(r'```|`\w', response))
        has_list    = bool(re.search(r'^\s*[-•*\d\.]\s', response, re.MULTILINE))
        has_headers = bool(re.search(r'^#{1,4}\s', response, re.MULTILINE))
        has_paras   = response.count('\n\n') >= 1
        structure_count = sum([has_code, has_list, has_headers, has_paras])
        score += min(2.0, structure_count * 0.5)

        # 3. Technical content (2.0 max)
        tech_signals = [
            bool(re.search(r'```[\w]*\n[\s\S]+?```', response)),  # Code block
            bool(re.search(r'def\s+\w+|class\s+\w+|function\s+\w+', response)),
            bool(re.search(r'O\(n|Big-O|complexity', response, re.I)),
            bool(re.search(r'example[:\s]|for example|for instance', response, re.I)),
            bool(re.search(r'\$\$[\s\S]+?\$\$|\\[a-z]+\{', response)),  # Math
        ]
        score += min(2.0, sum(tech_signals) * 0.5)

        # 4. Completeness (1.5 max)
        truncation_signals = [
            response.rstrip().endswith("..."),
            response.rstrip()[-1:] in (",", " ", "and", "but"),
            bool(re.search(r'\[truncated\]|\[cut off\]', response, re.I)),
        ]
        if not any(truncation_signals):
            score += 1.5

        # 5. Relevance (1.5 max)
        prompt_keywords = set(
            w.lower() for w in re.findall(r'\b\w{4,}\b', prompt)
            if w.lower() not in {"what", "when", "where", "which", "that", "this",
                                  "with", "have", "does", "tell", "explain", "how"}
        )
        if prompt_keywords:
            response_lower = response.lower()
            matched = sum(1 for kw in prompt_keywords if kw in response_lower)
            relevance_ratio = matched / len(prompt_keywords)
            score += min(1.5, relevance_ratio * 1.5)

        # 6. Professional tone (1.0 max)
        unhelpful = [
            bool(re.search(r"I don't know|I cannot|I'm not able|I'm sorry, I", response, re.I)),
            bool(re.search(r"As an AI language model", response, re.I)),
            word_count < 10,
        ]
        if not any(unhelpful):
            score += 1.0

        return round(min(10.0, score), 2)


# ══════════════════════════════════════════════════════════════════════════════
# OWN MODEL QUALITY TRACKER
# ══════════════════════════════════════════════════════════════════════════════

class OwnModelTracker:
    """
    Tracks the quality of your trained model over time.
    Decides when YOUR model is good enough to replace the API teachers.

    Strategy:
      - Run periodic comparison: send same prompt to both teacher and own model
      - Score both responses with ResponseQualityScorer
      - Track rolling average quality over last 50 comparisons
      - When own model >= threshold → set as primary provider
    """

    def __init__(self) -> None:
        self._scores: deque[float] = deque(maxlen=50)
        self._comparison_count = 0
        self._ready            = False
        self._load()

    def record_comparison(self, own_score: float, teacher_score: float) -> None:
        ratio = own_score / max(teacher_score, 0.1)
        self._scores.append(ratio)
        self._comparison_count += 1
        self._save()
        logger.info(
            "Model comparison recorded",
            extra={
                "own_score":     own_score,
                "teacher_score": teacher_score,
                "ratio":         round(ratio, 3),
                "comparisons":   self._comparison_count,
                "avg_ratio":     round(self.average_ratio, 3),
            }
        )

    def record_own_response(self, score: float) -> None:
        """Record quality of own model response."""
        self._scores.append(score / 10.0)
        self._save()

    @property
    def average_ratio(self) -> float:
        return sum(self._scores) / len(self._scores) if self._scores else 0.0

    @property
    def is_ready(self) -> bool:
        """True when own model quality meets the threshold."""
        if len(self._scores) < 10:
            return False   # Need at least 10 comparisons
        threshold_ratio = cfg.providers.own_model_readiness_threshold / 10.0
        self._ready     = self.average_ratio >= threshold_ratio
        return self._ready

    def _save(self) -> None:
        try:
            data = {
                "scores":     list(self._scores),
                "count":      self._comparison_count,
                "avg_ratio":  self.average_ratio,
                "is_ready":   self.is_ready,
            }
            _MODEL_SCORES.write_text(json.dumps(data, indent=2))
        except OSError:
            pass

    def _load(self) -> None:
        if not _MODEL_SCORES.exists():
            return
        try:
            data = json.loads(_MODEL_SCORES.read_text())
            for s in data.get("scores", []):
                self._scores.append(float(s))
            self._comparison_count = data.get("count", 0)
        except (json.JSONDecodeError, OSError):
            pass


# ══════════════════════════════════════════════════════════════════════════════
# TEACHER-STUDENT PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class TeacherStudentPipeline:
    """
    Saves high-quality API responses as training data for YOUR model.

    This is the core mechanism for model independence:
      API response → Quality score → If good → Save → Kaggle trains YOUR model

    Training data format (Alpaca instruction format):
      {
        "instruction": "user's question",
        "input":       "",
        "output":      "API's high-quality response",
        "source":      "groq/llama-3.3-70b-versatile",
        "quality":     8.5,
        "domain":      "coding",
        "timestamp":   "2025-01-15T14:30:00Z"
      }

    Separate queues per domain ensure balanced training data.
    """

    def __init__(self) -> None:
        self.scorer      = ResponseQualityScorer()
        self._buffer:    list[dict] = []
        self._buf_limit: int        = Limits.DISTILL_SAVE_INTERVAL
        self._total_saved: int      = 0

    def process(
        self,
        prompt:    str,
        response:  str,
        provider:  str,
        model:     str,
        domain:    str = "general",
    ) -> float:
        """
        Score and potentially save this API response as training data.

        Args:
            prompt:   The user's input (becomes 'instruction')
            response: The API's response (becomes 'output')
            provider: Which provider answered
            model:    Which model answered
            domain:   Task domain for balanced dataset

        Returns:
            Quality score (0.0-10.0). Useful for logging.
        """
        if not cfg.providers.teacher_pipeline_enabled:
            return 0.0

        score = self.scorer.score(prompt, response)

        # Only save high-quality responses as training data
        if score >= cfg.providers.teacher_quality_threshold:
            example = {
                "instruction": prompt[:2000],
                "input":       "",
                "output":      response[:3000],
                "source":      f"{provider}/{model}",
                "quality":     score,
                "domain":      domain,
                "timestamp":   time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "_id":         (
                    _get_quantum().generate_random_id(48)
                    if _get_quantum() else
                    hashlib.md5(f"{prompt[:100]}{response[:100]}".encode()).hexdigest()[:12]
                ),
            }
            self._buffer.append(example)
            metrics.increment("teacher_examples_collected")

            if len(self._buffer) >= self._buf_limit:
                self._flush()

        # Log every response quality for analysis
        self._log_quality(prompt[:50], provider, model, score)
        return score

    def _flush(self) -> None:
        """Write buffer to disk."""
        if not self._buffer:
            return
        try:
            with open(_TEACHER_QUEUE, "a", encoding="utf-8") as f:
                for ex in self._buffer:
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            self._total_saved += len(self._buffer)
            logger.info(
                "Teacher data flushed",
                extra={"examples": len(self._buffer), "total": self._total_saved}
            )
            self._buffer.clear()
        except OSError as e:
            logger.error(f"Teacher flush failed: {e}")

    def _log_quality(
        self, prompt_preview: str, provider: str, model: str, score: float
    ) -> None:
        try:
            entry = {
                "ts":       time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "provider": provider,
                "model":    model,
                "score":    score,
                "prompt":   prompt_preview,
            }
            with open(_QUALITY_LOG, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            pass

    def queue_size(self) -> int:
        """How many training examples have been collected."""
        if not _TEACHER_QUEUE.exists():
            return 0
        try:
            with open(_TEACHER_QUEUE) as f:
                return sum(1 for line in f if line.strip())
        except OSError:
            return 0

    def get_best_examples(
        self,
        domain:          str       = "general",
        top_k:           int       = 2,
        query_keywords:  list[str] = [],
    ) -> list[dict]:
        """
        Return the top-k most relevant high-quality examples from the teacher queue.
        Relevance = quality score + keyword overlap with current query.
        This is how WISDOM gets better over time — past great answers guide future ones.
        """
        if not _TEACHER_QUEUE.exists():
            return []
        try:
            candidates = []
            kw_set = {w.lower() for w in query_keywords if len(w) > 2}

            with open(_TEACHER_QUEUE) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ex = json.loads(line)
                        ex_domain = ex.get("domain", "general")
                        quality   = float(ex.get("quality", 0))
                        # Include examples from same domain OR general, quality >= 7
                        if quality < 7.0:
                            continue
                        if ex_domain != domain and ex_domain != "general" and domain != "general":
                            continue
                        # Keyword overlap — how relevant is this example to current query?
                        instruction_words = set(
                            (ex.get("instruction") or "").lower().split()
                        )
                        overlap = len(kw_set & instruction_words) if kw_set else 0
                        # Composite score: quality (max 10) + relevance bonus (up to +3)
                        ex["_score"] = quality + min(3.0, overlap * 0.75)
                        candidates.append(ex)
                    except (json.JSONDecodeError, ValueError):
                        continue

            candidates.sort(key=lambda x: x.get("_score", 0), reverse=True)
            # ── Quantum training selector: maximise quality × diversity ──
            qopt = _get_quantum()
            if qopt and len(candidates) > top_k:
                try:
                    candidates = qopt.select_training_examples(
                        candidates, top_k=min(top_k * 3, len(candidates))
                    )
                except Exception:
                    pass   # fall through to classical sort
            return candidates[:top_k]
        except OSError:
            return []

    def __del__(self) -> None:
        """Flush remaining buffer on shutdown."""
        try:
            self._flush()
        except Exception:
            pass


# ══════════════════════════════════════════════════════════════════════════════
# AI ROUTER
# ══════════════════════════════════════════════════════════════════════════════

class ResponseCache:
    """
    TTL-based response cache — eliminates redundant API calls for repeated questions.
    Identical query + task_type → return cached answer immediately.
    This alone prevents most rate-limit exhaustion for 24/7 operation.

    TTL: 10 minutes (hot questions). Max 1000 entries (auto-evicts oldest).
    """
    _TTL     = 600   # seconds
    _MAX     = 1000

    def __init__(self) -> None:
        self._store: dict[str, tuple[str, float]] = {}   # key → (response, timestamp)

    def _key(self, prompt: str, task_type: str) -> str:
        # Include BOTH head and tail so long-history prompts don't alias
        # Head = system prompt, tail = the actual user question (never cut off)
        head = prompt[:200]
        tail = prompt[-150:] if len(prompt) > 200 else ""
        raw  = f"{task_type}:{head}:{tail}"
        return hashlib.sha256(raw.encode()).hexdigest()[:20]

    def get(self, prompt: str, task_type: str) -> Optional[str]:
        key = self._key(prompt, task_type)
        entry = self._store.get(key)
        if not entry:
            return None
        response, ts = entry
        if time.time() - ts > self._TTL:
            del self._store[key]
            return None
        return response

    def set(self, prompt: str, task_type: str, response: str, quality: float = 0.0) -> None:
        if quality < 4.0:
            return   # Don't cache low-quality responses
        if len(self._store) >= self._MAX:
            # Evict the 10 oldest entries
            oldest = sorted(self._store.items(), key=lambda x: x[1][1])[:10]
            for k, _ in oldest:
                del self._store[k]
        self._store[self._key(prompt, task_type)] = (response, time.time())

    def stats(self) -> dict:
        return {"cached_entries": len(self._store), "ttl_seconds": self._TTL}


# Provider and model registry — Cerebras first (30k TPM free, zero 429s in practice)
_PROVIDER_MODELS: list[ModelCandidate] = [
    # Cerebras — ultra-fast, 30k TPM free, PRIMARY for 24/7
    # NOTE (2026-08): llama-3.3-70b and llama3.1-8b/70b have been fully
    # retired from Cerebras's public endpoint (llama-3.3-70b deprecated
    # 2026-02-16; confirmed via inference-docs.cerebras.ai/models/overview
    # that the only Production model left is gpt-oss-120b, with gemma-4-31b
    # and zai-glm-4.7 as Preview-only). Calling either old Llama ID now 404s
    # on literally every single request ("Model not supported"/"invalid
    # model") which was silently forcing every generation to cascade past
    # Cerebras straight into Groq -> Gemini -> OpenRouter free tier (the
    # ~30s+ per-call latency seen in production logs). Updated to the
    # models Cerebras actually serves today.
    ModelCandidate("cerebras", "gpt-oss-120b",        ["default","reasoning","agent","coding","planning","fast"], False, 128_000),
    # Preview model — full accuracy/speed but Cerebras may drop it on short
    # notice, so it's a secondary candidate, not relied on for "fast" alone.
    ModelCandidate("cerebras", "gemma-4-31b",         ["default","planning"],                              False, 128_000),
    # Groq — 30 RPM free — secondary
    ModelCandidate("groq", "llama-3.3-70b-versatile",  ["default","reasoning","agent","coding"],            False, 32_768),
    ModelCandidate("groq", "llama-3.1-8b-instant",     ["fast","planning"],                                 False, 8_192),
    ModelCandidate("groq", "gemma2-9b-it",              ["fast","planning","default"],                       False, 8_192),
    # Together — Qwen2.5-Coder-32B is a CODE-SPECIALIZED model, promoted here
    # for coding tasks specifically (only tagged "coding", so this has zero
    # effect on chat/reasoning/planning ordering or cost). It used to sit
    # dead last, behind an entire chain of generic non-code-specialized free
    # chat models — meaning it was almost never actually used even though
    # it's plausibly the best available code-quality option in this list.
    # Note: unlike everything above, this is a paid (cheap) API — using it
    # this early means it's used regularly for code, not just as a rare
    # last-resort fallback. Move it back down if you'd rather keep cost at
    # effectively zero and only use free models for code too.
    ModelCandidate("together", "Qwen/Qwen2.5-Coder-32B-Instruct",              ["coding"],      False, 32_768),
    # Gemini free — 15 RPM
    ModelCandidate("gemini", "gemini-2.0-flash",        ["vision","multimodal","fast","default"],            True,  1_000_000),
    ModelCandidate("gemini", "gemini-2.0-flash-lite",   ["reasoning","long_context","coding","default"],     True,  1_000_000),
    # OpenRouter — use `openrouter/free` FIRST: auto-routes to best available free model,
    # so it NEVER 404s. Then list specific verified models as named fallbacks.
    # Verified active free slugs — June 2026 (from openrouter.ai/collections/free-models)
    ModelCandidate("openrouter", "openrouter/free",                                    ["default","agent","reasoning","coding","planning","fast"], False, 131_072),
    ModelCandidate("openrouter", "openai/gpt-oss-120b:free",                           ["default","reasoning","agent","coding"],         False, 131_072),
    ModelCandidate("openrouter", "openai/gpt-oss-20b:free",                            ["default","fast","planning"],                    False, 131_072),
    ModelCandidate("openrouter", "nvidia/nemotron-3-super-120b-a12b:free",             ["default","reasoning","agent"],                  False, 1_000_000),
    ModelCandidate("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free",             ["reasoning","coding"],                           False, 1_000_000),
    ModelCandidate("openrouter", "nvidia/nemotron-3-nano-30b-a3b:free",                ["default","fast"],                               False, 262_144),
    ModelCandidate("openrouter", "google/gemma-4-31b-it:free",                         ["default","reasoning","vision"],                 True,  262_144),
    ModelCandidate("openrouter", "google/gemma-4-26b-a4b-it:free",                     ["default","fast","vision"],                      True,  262_144),
    ModelCandidate("openrouter", "moonshotai/kimi-k2.6:free",                          ["coding","default","agent"],                     False, 262_144),
    ModelCandidate("openrouter", "z-ai/glm-4.5-air:free",                              ["default","reasoning","fast"],                   False, 131_072),
    ModelCandidate("openrouter", "poolside/laguna-m.1:free",                           ["coding"],                                       False, 262_144),
    ModelCandidate("openrouter", "nvidia/nemotron-nano-9b-v2:free",                    ["fast","planning"],                              False, 128_000),
    ModelCandidate("openrouter", "nvidia/nemotron-nano-12b-v2-vl:free",                ["vision","default"],                             True,  128_000),
    # Together AI — paid but cheap, deep last-resort fallback for non-coding tasks
    ModelCandidate("together", "meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo", ["reasoning"],  False, 32_768),
    ModelCandidate("together", "meta-llama/Llama-3.2-3B-Instruct-Turbo",       ["fast"],        False, 8_192),
]


class AIRouter:
    """
    Intelligent AI provider router with teacher-student pipeline.

    This is the central nervous system of SENTIENT AI:
      - Picks the best provider + model for each task type
      - Never lets rate limits cause errors (pre-emptive switching)
      - Scores every response for teacher-student training
      - Tracks your own model's progress toward independence
      - Automatically uses YOUR model when it's ready

    Usage:
        router = AIRouter()
        result = router.generate("Explain recursion", task_type="coding")
        result = router.generate_with_image("What is this?", image_bytes)
    """

    _PROVIDER_URLS = {
        "cerebras":   "https://api.cerebras.ai/v1/chat/completions",   # 30k TPM free
        "groq":       "https://api.groq.com/openai/v1/chat/completions",
        "openrouter": "https://openrouter.ai/api/v1/chat/completions",
        "together":   "https://api.together.xyz/v1/chat/completions",
        "gemini":     "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
    }

    _PROVIDER_KEYS = {
        "cerebras":   "CEREBRAS_API_KEY",
        "groq":       "GROQ_API_KEY",
        "gemini":     "GEMINI_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "together":   "TOGETHER_API_KEY",
    }

    def __init__(self) -> None:
        # Health trackers — Cerebras gets a very high RPM limit (it's 30k TPM not RPM)
        self._health: dict[str, ProviderHealth] = {
            "cerebras":   ProviderHealth("cerebras",   9999),  # 30k TPM free — effectively never RPM-limited; use a high number
            "groq":       ProviderHealth("groq",       cfg.providers.groq_rpm),
            "gemini":     ProviderHealth("gemini",     cfg.providers.gemini_rpm),
            "openrouter": ProviderHealth("openrouter", cfg.providers.openrouter_rpm),
            "together":   ProviderHealth("together",   cfg.providers.together_rpm),
        }
        self.teacher   = TeacherStudentPipeline()
        self.own_model = OwnModelTracker()
        self._scorer   = ResponseQualityScorer()
        self._cache    = ResponseCache()   # TTL cache — prevents duplicate API calls

        # ── Own model provider (WISDOM's trained brain) ────────────────────────
        self._own_provider = OwnModelProvider()

        available = self._get_available_providers()
        logger.info(
            "AI Router initialized",
            extra={
                "available_providers":  available,
                "teacher_pipeline":     cfg.providers.teacher_pipeline_enabled,
                "own_model_ready":      self.own_model.is_ready,
                "own_model_repo":       cfg.providers.own_model_repo,
                "teacher_queue_size":   self.teacher.queue_size(),
            }
        )

    # ── Primary interface ──────────────────────────────────────────────────────

    def generate(
        self,
        prompt:      str,
        task_type:   str   = "default",
        temperature: float = 0.7,
        max_tokens:  int   = 0,
        system:      str   = "",
        domain:      str   = "general",
        no_cache:    bool  = False,
    ) -> str:
        """
        Generate text using best available provider.
        Falls back through chain automatically.
        Saves high-quality responses as training data.
        Never raises — always returns a string.

        Args:
            prompt:      User prompt / full generation prompt
            task_type:   One of: fast, default, reasoning, coding, vision,
                         long_context, agent, planning
            temperature: Sampling temperature (0=deterministic, 1=creative)
            max_tokens:  Override max tokens (0 = use config default)
            system:      Optional system message
            domain:      Task domain for training data categorization
            no_cache:    Bypass the semantic cache entirely (get AND set).
                         MUST be True for any caller generating multiple
                         distinct outputs from prompts that share a large
                         common prefix — e.g. per-file code generation
                         within one project, where every file's prompt
                         shares the same project_context block. The cache's
                         TF-IDF similarity check has no way to know two
                         such prompts are asking for *different files*; it
                         only sees ~90% token overlap and returns file A's
                         cached content for file B's request. Confirmed in
                         production logs: 18 consecutive "Cache hit" events
                         during a single multi-file generation run.

        Returns:
            Generated text string
        """
        max_tok = max_tokens or cfg.providers.max_tokens
        t_start = time.time()

        # ── Cache check — skip API entirely for repeated questions ───────────
        cached = None if no_cache else self._cache.get(prompt, task_type)
        if cached:
            logger.info("Cache hit — skipping API call", extra={"task_type": task_type})
            return cached

        # ── Priority 0: WISDOM's own trained model (HF Inference API) ───────────
        # Always try own model first — no quality gate needed since it runs on
        # HF's servers, not locally. Falls back to APIs if HF is unavailable.
        own_response_cache: str | None = None

        if cfg.providers.own_model_repo and cfg.providers.own_model_token:
            try:
                own_response_cache = self._own_provider.generate(
                    prompt      = prompt,
                    system      = system,
                    temperature = temperature,
                    max_tokens  = min(max_tok, 1024),
                )
                if own_response_cache and len(own_response_cache.split()) >= 8:
                    elapsed = int((time.time() - t_start) * 1000)
                    quality = self._scorer.score(prompt, own_response_cache)
                    self.own_model.record_own_response(quality)
                    logger.info("Own model (HF API) responded", extra={
                        "quality": quality, "latency_ms": elapsed, "domain": domain})
                    metrics.increment("own_model_responses")
                    return own_response_cache   # Always use it — no quality gate
            except Exception as e:
                logger.warning(f"Own model attempt failed: {e}")

        # ── Priority 1+: API providers (Groq → Gemini → OpenRouter → Together) ─
        for candidate in self._select_candidates(task_type, vision=False):
            # Re-check cooldown state on every iteration, not just once when
            # the list was built. A provider can have MANY model candidates
            # (OpenRouter alone has ~15) — if an earlier candidate from the
            # SAME provider just got a 429 a few lines up in this very loop,
            # the remaining same-provider candidates already in this
            # pre-built list would otherwise still get tried one by one,
            # each a guaranteed-wasted round trip to confirm what's already
            # known. Confirmed in production logs: 6 different OpenRouter
            # models 429ing back-to-back within a single call.
            h = self._health.get(candidate.provider_name)
            if h and h.is_in_cooldown:
                continue
            try:
                result = self._call(candidate, prompt, temperature, max_tok, system)
                if not result.success or not result.text:
                    continue

                self._health[candidate.provider_name].record_success()
                result.latency_ms = int((time.time() - t_start) * 1000)
                metrics.increment("total_latency_ms", result.latency_ms)

                # Teacher-student: score and potentially save as training data
                quality = self.teacher.process(
                    prompt   = prompt,
                    response = result.text,
                    provider = candidate.provider_name,
                    model    = candidate.model_id,
                    domain   = domain,
                )
                metrics.increment("teacher_quality_total", quality)

                # Cache successful response to avoid burning quota on repeats
                if not no_cache:
                    self._cache.set(prompt, task_type, result.text, quality)

                logger.info(
                    "Generation complete",
                    extra={
                        "provider":    candidate.provider_name,
                        "model":       candidate.model_id,
                        "task_type":   task_type,
                        "quality":     quality,
                        "latency_ms":  result.latency_ms,
                        "domain":      domain,
                    }
                )
                return result.text

            except requests.Timeout:
                logger.warning(f"Timeout: {candidate.provider_name}/{candidate.model_id}")
                self._health[candidate.provider_name].record_error()
            except requests.HTTPError as e:
                status_code = e.response.status_code if hasattr(e, 'response') and e.response is not None else 0
                logger.warning(f"HTTP {status_code}: {candidate.provider_name}/{candidate.model_id}")
                if status_code == 429:
                    # Real rate limit — block this provider for 90s (full window reset)
                    self._health[candidate.provider_name].record_rate_limit()
                    logger.info(f"Provider {candidate.provider_name} rate-limited — blocked for 90s")
                else:
                    self._health[candidate.provider_name].record_error()
            except Exception as e:
                logger.warning(f"Provider {candidate.provider_name} error: {e}")
                self._health[candidate.provider_name].record_error()

        # ── All API providers failed — try own model regardless of quality threshold ──
        # Better to give an imperfect response than an error message.
        if cfg.providers.own_model_repo:
            logger.info("All APIs exhausted — attempting own model as fallback")
            try:
                fallback = own_response_cache or self._own_provider.generate(
                    prompt      = prompt,
                    system      = system,
                    temperature = temperature,
                    max_tokens  = min(max_tok, 1024),
                )
                if fallback and len(fallback.split()) >= 8:
                    logger.info("Own model served as API fallback")
                    metrics.increment("own_model_fallback_responses")
                    return fallback
            except Exception as e:
                logger.warning(f"Own model fallback failed: {e}")

        available_keys = [p for p, k in self._PROVIDER_KEYS.items() if os.getenv(k)]
        logger.error("ALL providers exhausted", extra={"task_type": task_type, "configured": available_keys})
        metrics.increment("provider_exhaustion_count")
        if not available_keys:
            return (
                "⚠️ No AI provider API keys are configured. "
                "Please set `GROQ_API_KEY` in your Render environment variables and redeploy."
            )

        # ── Auto-recovery: wait for the soonest provider to unblock, then retry ──
        # Instead of showing an error, find which provider unblocks soonest and wait.
        now = time.time()
        soonest_unblock = None
        for pname, h in self._health.items():
            if pname not in available_keys:
                continue
            unblock_at = h._hard_blocked_until
            if unblock_at > now:
                if soonest_unblock is None or unblock_at < soonest_unblock:
                    soonest_unblock = unblock_at

        if soonest_unblock is not None:
            wait_sec = soonest_unblock - now + 1.5   # +1.5s buffer
            if wait_sec <= 50:   # Only auto-wait if ≤50s — avoids Render 60s timeout
                logger.info(f"Auto-recovery: waiting {wait_sec:.1f}s for providers to unblock")
                time.sleep(wait_sec)
                # Retry once after wait
                for candidate in self._select_candidates(task_type, vision=False):
                    h = self._health.get(candidate.provider_name)
                    if h and h.is_in_cooldown:
                        continue
                    try:
                        result = self._call(candidate, prompt, temperature, max_tok, system)
                        if result.success and result.text:
                            self._health[candidate.provider_name].record_success()
                            logger.info(f"Auto-recovery succeeded via {candidate.provider_name}")
                            return result.text
                    except requests.HTTPError as e:
                        status_code = e.response.status_code if hasattr(e, 'response') and e.response is not None else 0
                        if status_code == 429:
                            self._health[candidate.provider_name].record_rate_limit()
                        continue
                    except Exception:
                        continue

        return (
            "All configured providers are currently rate-limited. "
            f"(Tried: {', '.join(available_keys)}) Please wait a moment and try again."
        )

    def generate_json(
        self,
        prompt:      str,
        task_type:   str   = "planning",
        temperature: float = 0.2,
        domain:      str   = "general",
    ) -> dict:
        """
        Generate structured JSON output.
        Uses low temperature for deterministic results.
        Strips markdown fences and parses safely.
        Returns empty dict on parse failure — never raises.
        """
        full_prompt = (
            prompt
            + "\n\nRespond ONLY with valid JSON. "
            "No markdown code fences, no explanation before or after the JSON."
        )
        raw = self.generate(full_prompt, task_type=task_type,
                            temperature=temperature, max_tokens=800, domain=domain)

        # Strip common formatting artifacts
        clean = re.sub(r'^```(?:json)?\s*', '', raw.strip())
        clean = re.sub(r'\s*```$', '', clean).strip()
        # Find JSON object or array
        json_match = re.search(r'[\{\[][\s\S]*[\}\]]', clean)
        if json_match:
            clean = json_match.group(0)

        try:
            return json.loads(clean)
        except json.JSONDecodeError:
            logger.debug(f"JSON parse failed. Raw: {raw[:200]}")
            return {}

    def generate_with_image(
        self,
        prompt:      str,
        image_bytes: bytes,
        mime_type:   str   = "image/jpeg",
        task_type:   str   = "vision",
        temperature: float = 0.7,
        max_tokens:  int   = 0,
        domain:      str   = "general",
    ) -> str:
        """
        Generate response from image + text.
        Auto-selects vision-capable provider (Gemini first, OpenRouter fallback).
        Returns text description/analysis of the image.
        """
        max_tok = max_tokens or cfg.providers.max_tokens

        for candidate in self._select_candidates(task_type, vision=True):
            try:
                result = self._call_vision(
                    candidate, prompt, image_bytes, mime_type, temperature, max_tok)
                if not result.success or not result.text:
                    continue

                self._health[candidate.provider_name].record_success()
                # Vision responses are high-quality training data for multimodal learning
                self.teacher.process(
                    prompt   = f"[IMAGE ANALYSIS] {prompt}",
                    response = result.text,
                    provider = candidate.provider_name,
                    model    = candidate.model_id,
                    domain   = domain,
                )
                logger.info(f"Vision response: {candidate.provider_name}/{candidate.model_id}")
                return result.text

            except Exception as e:
                logger.warning(f"Vision provider {candidate.provider_name}: {e}")
                self._health[candidate.provider_name].record_error()

        return (
            "I'm unable to process images at the moment. "
            "Set GEMINI_API_KEY for free image analysis."
        )

    # ── Status and monitoring ──────────────────────────────────────────────────

    def get_status(self) -> dict[str, Any]:
        """Comprehensive status for /health and monitoring."""
        status = {
            pname: {
                "available":          bool(os.getenv(self._PROVIDER_KEYS.get(pname, ""), "")),
                "current_rpm":        h.current_rpm,
                "rpm_limit":          h.rpm_limit,
                "requests_remaining": h.requests_remaining,
                "is_rate_limited":    h.is_rate_limited,
                "is_in_cooldown":     h.is_in_cooldown,
                "supports_vision":    pname in ("gemini", "openrouter"),
            }
            for pname, h in self._health.items()
        }
        status["own_model"] = {
            "available":      self._own_provider.is_available,
            "repo":           cfg.providers.own_model_repo,
            "load_attempted": self._own_provider.attempted,
            "quality_ratio":  round(self.own_model.average_ratio, 3),
            "tracker_ready":  self.own_model.is_ready,
        }
        return status

    def get_teacher_stats(self) -> dict[str, Any]:
        """Teacher-student pipeline statistics."""
        return {
            "queue_size":         self.teacher.queue_size(),
            "own_model_ready":    self.own_model.is_ready,
            "own_model_ratio":    round(self.own_model.average_ratio, 3),
            "teacher_enabled":    cfg.providers.teacher_pipeline_enabled,
            "quality_threshold":  cfg.providers.teacher_quality_threshold,
            "readiness_threshold": cfg.providers.own_model_readiness_threshold,
        }

    def get_primary_provider(self) -> str:
        """Name of the currently preferred provider."""
        for c in self._select_candidates("default", vision=False):
            return c.provider_name
        return "none"

    # ── Provider selection ─────────────────────────────────────────────────────

    def _select_candidates(
        self, task_type: str, vision: bool
    ) -> list[ModelCandidate]:
        """
        Return ordered list of model candidates for this task.

        Priority:
          1. Your own model (if ready and available)
          2. Vision-capable providers first (if vision=True)
          3. Not rate-limited providers before rate-limited ones
          4. Not in cooldown before cooldown providers

        Within same tier, preserve the registry order (Groq first by default).
        """
        available = [
            c for c in _PROVIDER_MODELS
            if os.getenv(self._PROVIDER_KEYS.get(c.provider_name, ""), "")
            and task_type in c.task_types
        ]

        if not available:
            # Fall back to default task type
            available = [
                c for c in _PROVIDER_MODELS
                if os.getenv(self._PROVIDER_KEYS.get(c.provider_name, ""), "")
                and "default" in c.task_types
            ]

        if vision:
            vision_first = [c for c in available if c.supports_vision]
            rest         = [c for c in available if not c.supports_vision]
            available    = vision_first + rest

        # Sort: healthy providers before rate-limited/cooldown
        def priority(c: ModelCandidate) -> int:
            h = self._health.get(c.provider_name)
            if not h:
                return 99
            if h.is_in_cooldown:
                return 3
            if h.is_rate_limited:
                return 2
            return 1

        ordered = sorted(available, key=priority)

        # Skip providers under a CONFIRMED hard cooldown (a real 429 was seen
        # recently) rather than merely deprioritizing them. Previously these
        # still got tried last — meaning every call in a multi-call pipeline
        # (code-gen alone needs 10-20+ sequential calls) re-hit the same
        # already-known-blocked provider for a guaranteed-wasted round trip,
        # confirmed directly in production logs: "HTTP 429: groq/..." repeating
        # on nearly every single call for minutes at a stretch. Only skip if
        # something else is available — if EVERYTHING is in cooldown, still
        # try them all rather than fail with zero attempts.
        not_blocked = [c for c in ordered if not self._health.get(c.provider_name) or not self._health[c.provider_name].is_in_cooldown]
        if not_blocked:
            return not_blocked
        return ordered

    def _get_available_providers(self) -> list[str]:
        return [
            pname for pname in self._PROVIDER_KEYS
            if os.getenv(self._PROVIDER_KEYS[pname], "")
        ]

    # ── Provider call implementations ─────────────────────────────────────────

    def _call(
        self,
        candidate:   ModelCandidate,
        prompt:      str,
        temperature: float,
        max_tokens:  int,
        system:      str,
    ) -> GenerationResult:
        """Call provider API. Returns GenerationResult."""
        if candidate.provider_name == "gemini":
            return self._call_gemini(candidate, prompt, temperature, max_tokens, system)
        return self._call_openai_compat(candidate, prompt, temperature, max_tokens, system)

    def _call_openai_compat(
        self,
        candidate:   ModelCandidate,
        prompt:      str,
        temperature: float,
        max_tokens:  int,
        system:      str,
    ) -> GenerationResult:
        """Call any OpenAI-compatible API (Groq, OpenRouter, Together)."""
        api_key = os.getenv(self._PROVIDER_KEYS[candidate.provider_name], "")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
        }
        if candidate.provider_name == "openrouter":
            headers["HTTP-Referer"] = "https://sentient-ai.app"
            headers["X-Title"]      = "SENTIENT AI v2"

        messages = []
        if "\nUSER MESSAGE:\n" in prompt and not system:
            # Split at the USER MESSAGE: marker — instructions go to system role
            parts = prompt.split("\nUSER MESSAGE:\n", 1)
            messages.append({"role": "system", "content": parts[0].strip()})
            messages.append({"role": "user",   "content": parts[1].replace("\nRESPONSE:","").strip()})
        else:
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

        r = requests.post(
            self._PROVIDER_URLS[candidate.provider_name],
            headers = headers,
            json    = {
                "model":       candidate.model_id,
                "messages":    messages,
                "max_tokens":  max_tokens,
                "temperature": temperature,
            },
            timeout = cfg.providers.timeout,
        )
        r.raise_for_status()

        content = r.json()["choices"][0]["message"]["content"]
        usage   = r.json().get("usage", {})
        return GenerationResult(
            text        = (content or "").strip(),
            provider    = candidate.provider_name,
            model       = candidate.model_id,
            tokens_used = usage.get("total_tokens", 0),
        )

    def _call_gemini(
        self,
        candidate:   ModelCandidate,
        prompt:      str,
        temperature: float,
        max_tokens:  int,
        system:      str,
    ) -> GenerationResult:
        """Call Google Gemini API (different format from OpenAI)."""
        api_key = os.getenv("GEMINI_API_KEY", "")
        url     = self._PROVIDER_URLS["gemini"].format(model=candidate.model_id)
        url    += f"?key={api_key}"

        # Build contents (system goes into first user message for Gemini)
        combined_prompt = f"{system}\n\n{prompt}" if system else prompt
        payload = {
            "contents": [{"role": "user", "parts": [{"text": combined_prompt}]}],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature":     temperature,
            },
        }

        r = requests.post(url, json=payload, timeout=cfg.providers.timeout)
        r.raise_for_status()

        data = r.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return GenerationResult(text="", provider="gemini",
                                    model=candidate.model_id, success=False,
                                    error="No candidates in Gemini response")
        parts = candidates[0].get("content", {}).get("parts", [])
        text  = parts[0].get("text", "") if parts else ""
        return GenerationResult(
            text     = text.strip(),
            provider = "gemini",
            model    = candidate.model_id,
        )

    def _call_vision(
        self,
        candidate:   ModelCandidate,
        prompt:      str,
        image_bytes: bytes,
        mime_type:   str,
        temperature: float,
        max_tokens:  int,
    ) -> GenerationResult:
        """Call vision API with image. Handles Gemini and OpenAI vision formats."""
        b64_image = base64.b64encode(image_bytes).decode("utf-8")

        if candidate.provider_name == "gemini":
            api_key = os.getenv("GEMINI_API_KEY", "")
            url     = self._PROVIDER_URLS["gemini"].format(model=candidate.model_id)
            url    += f"?key={api_key}"
            payload = {
                "contents": [{
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime_type, "data": b64_image}},
                    ]
                }],
                "generationConfig": {
                    "maxOutputTokens": max_tokens,
                    "temperature":     temperature,
                },
            }
            r = requests.post(url, json=payload, timeout=cfg.providers.timeout)
            r.raise_for_status()
            parts = r.json()["candidates"][0]["content"]["parts"]
            return GenerationResult(
                text=parts[0]["text"].strip(), provider="gemini", model=candidate.model_id)

        else:
            # OpenAI vision format (OpenRouter llama vision)
            api_key = os.getenv(self._PROVIDER_KEYS[candidate.provider_name], "")
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type":  "application/json",
            }
            if candidate.provider_name == "openrouter":
                headers["HTTP-Referer"] = "https://sentient-ai.app"

            payload = {
                "model":   candidate.model_id,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text",      "text": prompt},
                        {"type": "image_url", "image_url": {
                            "url": f"data:{mime_type};base64,{b64_image}"
                        }},
                    ],
                }],
                "max_tokens":  max_tokens,
                "temperature": temperature,
            }
            r = requests.post(
                self._PROVIDER_URLS[candidate.provider_name],
                headers=headers, json=payload, timeout=cfg.providers.timeout)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            return GenerationResult(
                text=content.strip(), provider=candidate.provider_name,
                model=candidate.model_id)


# ── Singleton ──────────────────────────────────────────────────────────────────
_router_instance: Optional[AIRouter] = None


def get_router() -> AIRouter:
    """Get (or create) the global AI router singleton."""
    global _router_instance
    if _router_instance is None:
        _router_instance = AIRouter()
    return _router_instance
