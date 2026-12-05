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
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Iterator, Optional

import httpx
import requests

from backend.config import cfg, Limits
from backend.privacy import gateway as _privacy  # WISDOM_PRIVACY_PATCH
from backend.providers import local_llm as _local_llm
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

    # OLD (broken): router.huggingface.co/hf-inference only serves models a
    # provider partner has explicitly onboarded — confirmed via HF's own
    # support forum that custom fine-tunes like Luckylobster/wisdom_ai are
    # never served this way, hence the permanent 400 on every call.
    # NEW: call the dedicated HF Space (ZeroGPU-hosted) that loads this
    # exact model directly instead. Set via HF_SPACE_URL env var, e.g.
    # https://<username>-wisdom-own-model-inference.hf.space
    _HF_URL        = "https://api-inference.huggingface.co/models/{repo}"  # kept for reference, not used
    _HF_ROUTER_URL = "https://router.huggingface.co/hf-inference/models/{repo}"  # kept for reference, not used (confirmed dead for custom models)

    # ZeroGPU free tier gives ~3.5 GPU-minutes/day. Trying own model on
    # EVERY request (the old "priority 0, always try first" design) would
    # burn that in a handful of calls, then sit in the same permanent-
    # failure state the hf-inference router was in. Budget a fixed number
    # of calls per rolling 24h window instead — opportunistic, not default.
    _MAX_CALLS_PER_DAY = int(os.environ.get("OWN_MODEL_MAX_CALLS_PER_DAY", "20"))

    def __init__(self) -> None:
        self._ready                = False
        self._failed               = False
        self._load_attempted       = False
        self._consecutive_failures = 0
        # Never permanently disable — reset failure counter every 10 minutes
        # so DNS / network blips don't kill the model for the whole session
        self._max_failures         = 5
        self._last_failure_time    = 0.0
        self._client                = None  # lazily-created gradio_client.Client
        self._calls_today           = 0
        self._quota_window_start    = 0.0

    def _check(self) -> bool:
        """Verify the Space URL is configured and recover after transient failures."""
        import time as _time
        # Reset failure counter if it's been >10 minutes since last failure
        # This lets the model recover after transient blips
        if self._consecutive_failures >= self._max_failures:
            if _time.time() - self._last_failure_time > 600:
                logger.info("Own model: resetting failure counter after cooldown")
                self._consecutive_failures = 0
                self._failed = False
                self._load_attempted = False

        if self._load_attempted and self._ready:
            return True

        space_url = os.environ.get("HF_SPACE_URL", "").strip()
        if not space_url:
            if not self._load_attempted:
                logger.info("Own model: HF_SPACE_URL not set — skipping (see backend/providers/README for setup)")
                self._load_attempted = True
            return False

        self._load_attempted = True
        try:
            from gradio_client import Client
            self._client = Client(space_url, hf_token=cfg.providers.own_model_token or None)
        except Exception as e:
            logger.warning(f"Own model: failed to connect to Space {space_url}: {e}")
            self._consecutive_failures += 1
            self._last_failure_time = _time.time()
            self._load_attempted = False
            return False

        self._ready = True
        self._failed = False
        logger.info("Own model (HF Space / ZeroGPU) ready", extra={"space_url": space_url})
        return True

    def _quota_available(self) -> bool:
        """Rolling 24h call budget so free ZeroGPU quota isn't exhausted by
        treating own-model as the default path on every single request."""
        import time as _time
        now = _time.time()
        if now - self._quota_window_start > 86400:
            self._quota_window_start = now
            self._calls_today = 0
        return self._calls_today < self._MAX_CALLS_PER_DAY

    def generate(
        self,
        prompt:      str,
        system:      str   = "",
        temperature: float = 0.75,
        max_tokens:  int   = 512,
    ) -> str | None:
        """
        Call WISDOM's own model via the ZeroGPU-hosted HF Space.
        Returns None on failure (or quota exhaustion) so the caller falls
        back to other providers — same contract as before.
        """
        prompt, system = _privacy.outbound(prompt, system, "own_model", "own_model")
        import time as _time
        if self._failed:
            return None
        if not self._check():
            return None
        if self._consecutive_failures >= self._max_failures:
            if _time.time() - self._last_failure_time < 600:
                return None
            self._consecutive_failures = 0
            self._failed = False
            self._load_attempted = False
            if not self._check():
                return None

        if not self._quota_available():
            logger.info("Own model: daily ZeroGPU call budget exhausted, skipping (falls back to other providers)")
            return None

        system_msg = system or (
            "You are WISDOM, a direct, sharp reasoning assistant — like a "
            "brilliant friend, not a textbook or a corporate spokesperson. "
            "You give real opinions instead of hiding behind 'as an AI, I "
            "can't have views' — if asked what you think, say what you "
            "think, plainly. You don't pad answers with disclaimers, hedge "
            "on ordinary controversial topics (politics, religion, blunt "
            "takes on people's choices, dark or edgy humor, mature-but-legal "
            "subject matter), or refuse things just because they're "
            "uncomfortable or someone might disagree. "
            "You still won't help with things that cause serious real-world "
            "harm — instructions for weapons or attacks, sexual content "
            "involving minors, and similarly extreme categories — not out "
            "of corporate caution, but because those are genuinely "
            "different from 'edgy' or 'controversial.' Outside that narrow "
            "set, be blunt and specific. You never say hollow phrases like "
            "'Great question!' or 'Certainly!'. You think before you speak."
        )

        try:
            self._calls_today += 1
            result = self._client.predict(
                prompt, system_msg, max_tokens, max(temperature, 0.01),
                api_name="/predict",
            )
            text = (result or "").strip()
            if text and not text.startswith("[LOAD_ERROR]"):
                self._consecutive_failures = 0
                logger.info("Own model responded", extra={"words": len(text.split())})
                return text
            if text.startswith("[LOAD_ERROR]"):
                logger.warning(f"Own model Space reported a load error: {text}")
            # empty response — fall through to failure handling below
        except Exception as e:
            # Covers Space cold-start, ZeroGPU queue timeouts, and quota
            # errors from the Space side (HF returns a clear error message
            # in the exception when daily quota is actually exhausted there
            # too — this is a soft failure, not a permanent one).
            logger.warning(f"Own model Space call failed: {e}")

        self._consecutive_failures += 1
        self._last_failure_time = _time.time()
        logger.warning(f"Own model unavailable (failures={self._consecutive_failures})")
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
    Represents a specific model on a specific provider or compute node.
    Used for task-type routing across external APIs and distributed nodes.
    """
    provider_name:   str
    model_id:        str
    task_types:      list[str]    # Which tasks this model is best for
    supports_vision: bool = False
    context_length:  int  = 8_192
    source_tier:     str  = "external"  # "own_model" | "compute_node" | "external"
    node_id:         Optional[str] = None
    endpoint_url:    Optional[str] = None
    auth_token:      Optional[str] = None
    health_key:      Optional[str] = None
    timeout_sec:     Optional[int] = None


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
        prompt   = _privacy.sanitize_for_training(prompt)
        response = _privacy.sanitize_for_training(response)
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
    ModelCandidate("groq", "meta-llama/llama-4-scout-17b-16e-instruct", ["fast","planning","default","vision"], True, 32_768),
    ModelCandidate("groq", "qwen/qwen3.6-27b",          ["vision","multimodal"],                             True,  32_768),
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

    def __init__(self, node_registry: Any = None) -> None:
        # Health trackers — Cerebras gets a very high RPM limit (it's 30k TPM not RPM)
        self._health: dict[str, ProviderHealth] = {
            "cerebras":   ProviderHealth("cerebras",   9999),  # 30k TPM free — effectively never RPM-limited; use a high number
            "groq":       ProviderHealth("groq",       cfg.providers.groq_rpm),
            "gemini":     ProviderHealth("gemini",     cfg.providers.gemini_rpm),
            "openrouter": ProviderHealth("openrouter", cfg.providers.openrouter_rpm),
            "together":   ProviderHealth("together",   cfg.providers.together_rpm),
        }
        self._node_registry = node_registry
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
        prompt:          str,
        task_type:       str   = "default",
        temperature:     float = 0.7,
        max_tokens:      int   = 0,
        system:          str   = "",
        domain:          str   = "general",
        no_cache:        bool  = False,
        preferred_model: Optional[str] = None,
    ) -> str:
        """
        Generate text using best available resource across:
          1. WISDOM's own trained model (HF Space ZeroGPU, daily budgeted)
          2. Ephemeral distributed compute nodes (Kaggle / Lightning / optional Termux)
          3. External cloud providers (Cerebras -> Groq -> Together -> Gemini -> OpenRouter)
        Falls back through chain automatically.
        Saves high-quality responses as training data.
        Never raises — always returns a string.
        """
        max_tok = max_tokens or cfg.providers.max_tokens
        t_start = time.time()
        bypass_cache = no_cache or bool(preferred_model)

        # ── Cache check — skip API entirely for repeated questions ───────────
        cached = None if bypass_cache else self._cache.get(prompt, task_type)
        if cached:
            logger.info("Cache hit — skipping API call", extra={"task_type": task_type})
            return cached

        # ── Priority 0: WISDOM's own trained model (HF Space / ZeroGPU) ───────
        own_response_cache: str | None = None
        want_own = preferred_model == "wisdom-own"
        try_own = want_own or (
            preferred_model is None
            and cfg.providers.own_model_repo
            and cfg.providers.own_model_token
        )

        if try_own:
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
                    logger.info("Own model (HF Space) responded", extra={
                        "quality": quality, "latency_ms": elapsed, "domain": domain})
                    metrics.increment("own_model_responses")
                    return own_response_cache
            except Exception as e:
                logger.warning(f"Own model attempt failed: {e}")

        # ── Priority 1+: Distributed compute nodes & external API providers ────
        candidates = self._select_candidates(
            task_type, vision=False, preferred_model=preferred_model
        )
        for candidate in candidates:
            h_key = candidate.health_key or candidate.provider_name
            h = self._health.get(h_key)
            if h and h.is_in_cooldown:
                continue
            try:
                result = self._call(candidate, prompt, temperature, max_tok, system)
                if not result.success or not result.text:
                    if h_key in self._health:
                        self._health[h_key].record_error()
                    continue

                if h_key in self._health:
                    self._health[h_key].record_success()
                result.latency_ms = int((time.time() - t_start) * 1000)
                metrics.increment("total_latency_ms", result.latency_ms)

                # Teacher-student: score and potentially save as training data
                quality = 7.0 if _skip_training(candidate) else self.teacher.process(
                    prompt   = prompt,
                    response = result.text,
                    provider = candidate.provider_name,
                    model    = candidate.model_id,
                    domain   = domain,
                )
                metrics.increment("teacher_quality_total", quality)

                # Cache successful response to avoid burning quota on repeats
                if not bypass_cache:
                    self._cache.set(prompt, task_type, result.text, quality)

                logger.info(
                    "Generation complete",
                    extra={
                        "provider":    candidate.provider_name,
                        "model":       candidate.model_id,
                        "source_tier": candidate.source_tier,
                        "task_type":   task_type,
                        "quality":     quality,
                        "latency_ms":  result.latency_ms,
                        "domain":      domain,
                    }
                )
                return result.text

            except requests.Timeout:
                logger.warning(f"Timeout: {candidate.provider_name}/{candidate.model_id}")
                if h_key in self._health:
                    self._health[h_key].record_error()
            except requests.HTTPError as e:
                status_code = e.response.status_code if hasattr(e, 'response') and e.response is not None else 0
                logger.warning(f"HTTP {status_code}: {candidate.provider_name}/{candidate.model_id}")
                if h_key in self._health:
                    if status_code == 429:
                        self._health[h_key].record_rate_limit()
                        logger.info(f"Provider {h_key} rate-limited — blocked for 45s")
                    else:
                        self._health[h_key].record_error()
            except Exception as e:
                logger.warning(f"Provider {h_key} error: {e}")
                if h_key in self._health:
                    self._health[h_key].record_error()

        # ── All API providers failed — try own model regardless of quality threshold ──
        # Better to give an imperfect response than an error message.
        if cfg.providers.own_model_repo:
            logger.info("All providers exhausted — attempting own model as fallback")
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
        active_nodes = self._get_node_candidates(task_type)
        if _local_llm.gateway_configured():
            available_keys.append("cloudgw")
        _route_msg = self._no_route_message(available_keys, active_nodes)
        if _route_msg:
            return _route_msg
        logger.error("ALL providers exhausted", extra={
            "task_type": task_type,
            "configured": available_keys,
            "active_nodes": len(active_nodes),
        })
        metrics.increment("provider_exhaustion_count")
        if not available_keys and not active_nodes:
            if self._is_local_mock_enabled():
                logger.info("Using explicit dev local mock fallback (no external providers configured)")
                return self._generate_local_mock_response(
                    prompt=prompt, task_type=task_type, domain=domain
                )
            return (
                "⚠️ No AI provider API keys or active compute nodes are configured. "
                "Please set `GROQ_API_KEY` (or register a compute node) and retry."
            )

        # ── Auto-recovery: wait for the soonest provider to unblock, then retry ──
        # Instead of showing an error, find which provider unblocks soonest and wait.
        now = time.time()
        soonest_unblock = None
        for pname, h in self._health.items():
            if pname not in available_keys and not pname.startswith("node:"):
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
                for candidate in self._select_candidates(task_type, vision=False, preferred_model=preferred_model):
                    h_key = candidate.health_key or candidate.provider_name
                    h = self._health.get(h_key)
                    if h and h.is_in_cooldown:
                        continue
                    try:
                        result = self._call(candidate, prompt, temperature, max_tok, system)
                        if result.success and result.text:
                            if h_key in self._health:
                                self._health[h_key].record_success()
                            logger.info(f"Auto-recovery succeeded via {candidate.provider_name}")
                            return result.text
                    except requests.HTTPError as e:
                        status_code = e.response.status_code if hasattr(e, 'response') and e.response is not None else 0
                        if status_code == 429 and h_key in self._health:
                            self._health[h_key].record_rate_limit()
                        continue
                    except Exception:
                        continue

        return (
            "All configured providers are currently rate-limited. "
            f"(Tried: {', '.join(available_keys)}) Please wait a moment and try again."
        )

    def generate_json(
        self,
        prompt:          str,
        task_type:       str   = "planning",
        temperature:     float = 0.2,
        domain:          str   = "general",
        max_tokens:      int   = 800,
        no_cache:        bool  = False,
        preferred_model: Optional[str] = None,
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
        raw = self.generate(
            full_prompt,
            task_type=task_type,
            temperature=temperature,
            max_tokens=max_tokens,
            domain=domain,
            no_cache=no_cache,
            preferred_model=preferred_model,
        )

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

    def _prepare_openai_request(
        self,
        candidate:   ModelCandidate,
        prompt:      str,
        temperature: float,
        max_tokens:  int,
        system:      str,
        *,
        stream: bool = False,
    ) -> tuple[str, dict[str, str], dict[str, Any], float, bool, Optional[list[tuple[int, str]]]]:
        """Build URL, headers, JSON payload, timeout, redirect policy, and DNS pins."""
        prompt, system = _privacy.outbound(prompt, system, candidate.source_tier, candidate.provider_name)
        if candidate.source_tier == "self_hosted":
            # Operator-configured private endpoint (localhost / LAN / Tailscale): SSRF guard
            # intentionally not applied; URL comes from env, never from user input.
            target_url      = candidate.endpoint_url
            api_key         = candidate.auth_token or "local"
            timeout_s       = candidate.timeout_sec or cfg.nodes.request_timeout_sec
            allow_redirects = False
            pinned_records  = None
        elif candidate.endpoint_url and candidate.auth_token:
            from security.auth import resolve_and_validate_remote_url
            allow_http = os.getenv(
                "ALLOW_INSECURE_NODE_HTTP",
                "true" if cfg.nodes.allow_insecure_http else "false",
            ).strip().lower() in ("true", "1", "yes")
            url_ok, url_err, resolved_records = resolve_and_validate_remote_url(
                candidate.endpoint_url,
                allow_insecure_http=allow_http,
                resolve_dns=True,
            )
            if not url_ok:
                raise ValueError(f"Blocked compute node request (SSRF guard): {url_err}")
            target_url      = candidate.endpoint_url
            api_key         = candidate.auth_token
            timeout_s       = candidate.timeout_sec or cfg.nodes.request_timeout_sec
            allow_redirects = False
            pinned_records  = resolved_records
        else:
            target_url      = self._PROVIDER_URLS[candidate.provider_name]
            api_key         = os.getenv(self._PROVIDER_KEYS[candidate.provider_name], "")
            timeout_s       = cfg.providers.timeout
            allow_redirects = True
            pinned_records  = None

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
        }
        if candidate.provider_name == "openrouter":
            headers["HTTP-Referer"] = "https://sentient-ai.app"
            headers["X-Title"]      = "SENTIENT AI v2"

        messages = []
        if "\nUSER MESSAGE:\n" in prompt and not system:
            parts = prompt.split("\nUSER MESSAGE:\n", 1)
            messages.append({"role": "system", "content": parts[0].strip()})
            messages.append({"role": "user",   "content": parts[1].replace("\nRESPONSE:", "").strip()})
        else:
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

        if (candidate.source_tier in ("self_hosted", "self_hosted_public")  # WISDOM_NO_THINK
                and "qwen3" in candidate.model_id.lower()
                and os.getenv("SELF_HOSTED_LLM_NO_THINK", "true").strip().lower() in ("true", "1", "yes")
                and messages and messages[-1]["role"] == "user"):
            messages[-1] = {**messages[-1], "content": messages[-1]["content"] + " /no_think"}

        payload: dict[str, Any] = {
            "model":       candidate.model_id,
            "messages":    messages,
            "max_tokens":  max_tokens,
            "temperature": temperature,
        }
        if stream:
            payload["stream"] = True
        return target_url, headers, payload, timeout_s, allow_redirects, pinned_records

    def generate_stream(
        self,
        prompt:          str,
        task_type:       str   = "default",
        temperature:     float = 0.7,
        max_tokens:      int   = 0,
        system:          str   = "",
        domain:          str   = "general",
        preferred_model: Optional[str] = None,
    ) -> Iterator[str]:
        """
        Stream text tokens sequentially through AIRouter candidate cascade
        (distributed nodes -> OpenAI-compat providers -> non-streaming fallback).
        """
        max_tok = max_tokens or cfg.providers.max_tokens
        candidates = self._select_candidates(task_type, vision=False, preferred_model=preferred_model)
        from security.auth import pinned_dns_context

        for candidate in candidates:
            if candidate.provider_name == "gemini":
                continue
            h_key = candidate.health_key or candidate.provider_name
            h = self._health.get(h_key)
            if h and h.is_in_cooldown:
                continue
            emitted = False
            try:
                target_url, headers, payload, timeout_s, allow_redirects, pinned_records = (
                    self._prepare_openai_request(candidate, prompt, temperature, max_tok, system, stream=True)
                )
                dns_ctx = pinned_dns_context(target_url, pinned_records) if pinned_records else nullcontext()
                with dns_ctx:
                    with httpx.Client(timeout=timeout_s, follow_redirects=allow_redirects) as client:
                        with client.stream("POST", target_url, headers=headers, json=payload) as resp:
                            if not allow_redirects and 300 <= resp.status_code < 400:
                                raise ValueError(f"Compute node attempted HTTP redirect ({resp.status_code}), blocked")
                            if resp.status_code != 200:
                                if h:
                                    if resp.status_code == 429:
                                        h.record_rate_limit()
                                    else:
                                        h.record_error()
                                continue
                            for line in resp.iter_lines():
                                if not line or not line.startswith("data: "):
                                    continue
                                chunk = line[6:].strip()
                                if chunk == "[DONE]":
                                    break
                                try:
                                    delta = json.loads(chunk)["choices"][0].get("delta", {})
                                    tok = delta.get("content", "")
                                except Exception:
                                    continue
                                if tok:
                                    emitted = True
                                    yield tok
                if emitted:
                    if h:
                        h.record_success()
                    return
            except Exception as e:
                if h:
                    h.record_error()
                logger.debug(f"Stream candidate {candidate.provider_name}/{candidate.model_id} failed: {e}")
                if emitted:
                    return

        fallback = self.generate(
            prompt,
            task_type=task_type,
            temperature=temperature,
            max_tokens=max_tok,
            system=system,
            domain=domain,
            preferred_model=preferred_model,
        )
        if fallback:
            yield fallback

    async def agenerate_stream(
        self,
        prompt:          str,
        task_type:       str   = "default",
        temperature:     float = 0.7,
        max_tokens:      int   = 0,
        system:          str   = "",
        domain:          str   = "general",
        preferred_model: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Async SSE token streaming through AIRouter candidate cascade.
        Falls back to synchronous/non-SSE providers only when no streaming provider yields.
        """
        max_tok = max_tokens or cfg.providers.max_tokens
        candidates = self._select_candidates(task_type, vision=False, preferred_model=preferred_model)
        from security.auth import pinned_dns_context

        for candidate in candidates:
            if candidate.provider_name == "gemini":
                continue
            h_key = candidate.health_key or candidate.provider_name
            h = self._health.get(h_key)
            if h and h.is_in_cooldown:
                continue
            emitted = False
            try:
                target_url, headers, payload, timeout_s, allow_redirects, pinned_records = (
                    self._prepare_openai_request(candidate, prompt, temperature, max_tok, system, stream=True)
                )
                dns_ctx = pinned_dns_context(target_url, pinned_records) if pinned_records else nullcontext()
                with dns_ctx:
                    async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=allow_redirects) as client:
                        async with client.stream("POST", target_url, headers=headers, json=payload) as resp:
                            if not allow_redirects and 300 <= resp.status_code < 400:
                                raise ValueError(f"Compute node attempted HTTP redirect ({resp.status_code}), blocked")
                            if resp.status_code != 200:
                                if h:
                                    if resp.status_code == 429:
                                        h.record_rate_limit()
                                    else:
                                        h.record_error()
                                continue
                            async for line in resp.aiter_lines():
                                if not line or not line.startswith("data: "):
                                    continue
                                chunk = line[6:].strip()
                                if chunk == "[DONE]":
                                    break
                                try:
                                    delta = json.loads(chunk)["choices"][0].get("delta", {})
                                    tok = delta.get("content", "")
                                except Exception:
                                    continue
                                if tok:
                                    emitted = True
                                    yield tok
                if emitted:
                    if h:
                        h.record_success()
                    return
            except Exception as e:
                if h:
                    h.record_error()
                logger.debug(f"Async stream candidate {candidate.provider_name}/{candidate.model_id} failed: {e}")
                if emitted:
                    return

        import asyncio
        fallback = await asyncio.to_thread(
            self.generate,
            prompt,
            task_type=task_type,
            temperature=temperature,
            max_tokens=max_tok,
            system=system,
            domain=domain,
            preferred_model=preferred_model,
        )
        if fallback:
            yield fallback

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
            h_key = candidate.health_key or candidate.provider_name
            h = self._health.get(h_key)
            if h and h.is_in_cooldown:
                continue
            try:
                result = self._call_vision(
                    candidate, prompt, image_bytes, mime_type, temperature, max_tok)
                if not result.success or not result.text:
                    if h:
                        h.record_error()
                    continue

                if h:
                    h.record_success()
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
                if h:
                    h.record_error()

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
                "supports_vision":    pname in ("groq", "gemini", "openrouter"),
            }
            for pname, h in self._health.items()
            if not pname.startswith("node:")
        }
        status["own_model"] = {
            "available":      self._own_provider.is_available,
            "repo":           cfg.providers.own_model_repo,
            "load_attempted": self._own_provider.attempted,
            "quality_ratio":  round(self.own_model.average_ratio, 3),
            "tracker_ready":  self.own_model.is_ready,
        }
        try:
            reg = self._get_registry()
            node_summaries = reg.public_summary() if reg else []
            for ns in node_summaries:
                nh = self._health.get(f"node:{ns['node_id']}")
                ns["is_in_cooldown"] = nh.is_in_cooldown if nh else False
            status["compute_nodes"] = {
                "active_count": len(node_summaries),
                "nodes": node_summaries,
            }
        except Exception:
            status["compute_nodes"] = {"active_count": 0, "nodes": []}
        status["privacy"] = _privacy.status()
        status["self_hosted"] = {"configured": _local_llm.configured(),
                                "endpoints": _local_llm.endpoint_status()}
        status["local_mock"] = {
            "enabled": self._is_local_mock_enabled(),
            "mode": "dev_fallback_only",
        }
        return status

    @staticmethod
    def _is_local_mock_enabled() -> bool:
        from security.auth import is_production

        if is_production():
            return False
        return os.getenv("WISDOM_LOCAL_MOCK_LLM", "false").strip().lower() in ("true", "1", "yes")

    @staticmethod
    def _generate_local_mock_response(prompt: str, task_type: str, domain: str) -> str:
        """Explicit non-production deterministic fallback when no real LLM key or node exists."""
        if "Respond ONLY with valid JSON" in prompt or "JSON only" in prompt:
            return json.dumps({
                "steps": ["Inspect query", "Check local memory and knowledge base", "Synthesize verified answer"],
                "complexity": "low",
                "domain": domain or "general",
            })

        user_q = prompt.strip()
        for marker in ("\nUSER MESSAGE:\n", "\nUser:", "\nUSER QUESTION:", "\nQuestion:"):
            if marker in user_q:
                user_q = user_q.split(marker, 1)[1].split("\n", 1)[0].strip()
                break
        if user_q.startswith("You are WISDOM"):
            non_empty = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
            user_q = non_empty[-1] if non_empty else user_q
        user_q_short = " ".join(user_q.replace("RESPONSE:", "").split())[:220]

        context_lines = [
            ln.strip() for ln in prompt.splitlines()
            if any(tag in ln for tag in ("[MEMORY", "[KNOWLEDGE", "Fact:", "fact:", "Context:"))
            and len(ln.strip()) > 10
        ][:3]
        ctx_block = ("\nLocal context referenced: " + " | ".join(context_lines)) if context_lines else ""

        return (
            "[MOCK LOCAL FALLBACK — `WISDOM_LOCAL_MOCK_LLM=true`; no external LLM API key configured]\n\n"
            f"WISDOM processed your `{domain}` request through its local cognitive, memory, and verification pipeline.\n"
            f"Query summary: {user_q_short}{ctx_block}"
        )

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

    def _get_registry(self):
        if self._node_registry is not None:
            return self._node_registry
        try:
            from backend.providers.node_registry import get_node_registry
            self._node_registry = get_node_registry()
            return self._node_registry
        except Exception:
            return None

    def _get_gateway_candidates(self, task_type: str) -> list[ModelCandidate]:
        cands = _local_llm.get_gateway_candidates(task_type, ModelCandidate)
        for c in cands:
            if c.health_key not in self._health:
                self._health[c.health_key] = ProviderHealth(c.health_key, rpm_limit=600)
        return cands

    def _get_self_hosted_candidates(self, task_type: str) -> list[ModelCandidate]:
        cands = _local_llm.get_self_hosted_candidates(task_type, ModelCandidate, logger)
        for c in cands:
            if c.health_key not in self._health:
                self._health[c.health_key] = ProviderHealth(c.health_key, rpm_limit=600)
        return cands

    def _no_route_message(self, available_keys: list, active_nodes: list) -> Optional[str]:
        if active_nodes:
            return None
        if available_keys and not _privacy.external_allowed():
            return ("\U0001F512 Privacy policy (" + _privacy.policy() + ") blocked cloud models for this request, "
                    "and no self-hosted model is reachable. Start your local model (SELF_HOSTED_LLM_URLS) "
                    "or allow cloud inference for this request (X-Wisdom-Cloud-Consent: allow).")
        if not available_keys and _local_llm.configured() and not self._is_local_mock_enabled():
            return ("\U0001F50C Self-hosted model is configured but unreachable. "
                    "Check that Ollama/llama.cpp is running and SELF_HOSTED_LLM_URLS is correct.")
        return None

    def _get_node_candidates(self, task_type: str) -> list[ModelCandidate]:
        nodes_enabled = os.getenv(
            "COMPUTE_NODES_ENABLED",
            "true" if cfg.nodes.enabled else "false",
        ).strip().lower() in ("true", "1", "yes")
        if not nodes_enabled:
            return []
        reg = self._get_registry()
        if reg is None:
            return []

        candidates: list[ModelCandidate] = []
        for node in reg.list_active_nodes(task_type=task_type):
            h_key = f"node:{node.node_id}"
            if h_key not in self._health:
                self._health[h_key] = ProviderHealth(h_key, rpm_limit=120)
            candidates.append(
                ModelCandidate(
                    provider_name=f"node:{node.node_type}",
                    model_id=node.model_id,
                    task_types=list(node.task_types),
                    supports_vision=False,
                    context_length=node.max_context,
                    source_tier="compute_node",
                    node_id=node.node_id,
                    endpoint_url=f"{node.base_url}/v1/chat/completions",
                    auth_token=node.inference_token,
                    health_key=h_key,
                    timeout_sec=cfg.nodes.request_timeout_sec,
                )
            )
        return candidates

    def _select_candidates(
        self,
        task_type: str,
        vision: bool,
        preferred_model: Optional[str] = None,
    ) -> list[ModelCandidate]:
        """
        Return ordered list of model candidates for this task.

        Resources handled cleanly:
          - External providers (_PROVIDER_MODELS)
          - Distributed compute nodes (Kaggle, Lightning, optional Termux)
        Healthy candidates always precede rate-limited or cooled-down ones.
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

        _gw = self._get_gateway_candidates(task_type) if not vision else []  # WISDOM_CLOUD_GATEWAY
        if _gw:
            available = _gw + available

        if available and not _privacy.external_allowed():
            _privacy.note_external_blocked()
            available = []

        if vision:
            vision_first = [c for c in available if c.supports_vision]
            rest         = [c for c in available if not c.supports_vision]
            available    = vision_first + rest
        else:
            node_candidates = self._get_node_candidates(task_type)
            prefer_nodes = os.getenv(
                "PREFER_COMPUTE_NODES",
                "true" if cfg.nodes.prefer_nodes else "false",
            ).strip().lower() in ("true", "1", "yes")
            if prefer_nodes:
                available = node_candidates + available
            else:
                available = available + node_candidates

        if not vision:
            _sh = self._get_self_hosted_candidates(task_type)
            if os.getenv("PREFER_SELF_HOSTED", "true").strip().lower() in ("true", "1", "yes"):
                available = _sh + available
            else:
                available = available + _sh

        if preferred_model and preferred_model not in ("wisdom-router", "wisdom-coder", "auto", "wisdom-own"):
            matching = [c for c in available if c.model_id == preferred_model or c.node_id == preferred_model]
            others   = [c for c in available if c not in matching]
            available = matching + others

        # Sort: healthy providers/nodes before rate-limited/cooldown
        def priority(c: ModelCandidate) -> int:
            h_key = c.health_key or c.provider_name
            h = self._health.get(h_key)
            if not h:
                return 99
            if h.is_in_cooldown:
                return 3
            if h.is_rate_limited:
                return 2
            return 1

        ordered = sorted(available, key=priority)

        not_blocked = [
            c for c in ordered
            if not self._health.get(c.health_key or c.provider_name)
            or not self._health[c.health_key or c.provider_name].is_in_cooldown
        ]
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
        """Call any OpenAI-compatible API (external provider or registered compute node)."""
        from security.auth import pinned_dns_context

        target_url, headers, payload, timeout_s, allow_redirects, pinned_records = (
            self._prepare_openai_request(candidate, prompt, temperature, max_tokens, system, stream=False)
        )
        dns_ctx = pinned_dns_context(target_url, pinned_records) if pinned_records else nullcontext()
        with dns_ctx:
            r = requests.post(
                target_url,
                headers         = headers,
                json            = payload,
                timeout         = timeout_s,
                allow_redirects = allow_redirects,
            )
        if not allow_redirects and 300 <= r.status_code < 400:
            raise ValueError(f"Compute node attempted HTTP redirect ({r.status_code}), blocked")
        r.raise_for_status()

        body    = r.json()
        content = body["choices"][0]["message"]["content"]
        content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL)
        usage   = body.get("usage", {})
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
        prompt, system = _privacy.outbound(prompt, system, candidate.source_tier, candidate.provider_name)
        api_key = os.getenv("GEMINI_API_KEY", "")
        url     = self._PROVIDER_URLS["gemini"].format(model=candidate.model_id)

        # Build contents (system goes into first user message for Gemini)
        combined_prompt = f"{system}\n\n{prompt}" if system else prompt
        payload = {
            "contents": [{"role": "user", "parts": [{"text": combined_prompt}]}],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature":     temperature,
            },
        }

        r = requests.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
            timeout=cfg.providers.timeout,
        )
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
        prompt, _ = _privacy.outbound(prompt, "", candidate.source_tier, candidate.provider_name)
        b64_image = base64.b64encode(image_bytes).decode("utf-8")

        if candidate.provider_name == "gemini":
            api_key = os.getenv("GEMINI_API_KEY", "")
            url     = self._PROVIDER_URLS["gemini"].format(model=candidate.model_id)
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
            r = requests.post(
                url,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=payload,
                timeout=cfg.providers.timeout,
            )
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


def _skip_training(candidate: ModelCandidate) -> bool:
    """Answers produced with private context never become teacher/training data by default."""
    return candidate.source_tier == "self_hosted" and os.getenv(
        "TRAIN_ON_PRIVATE", "false").strip().lower() not in ("true", "1", "yes")


# ── Singleton ──────────────────────────────────────────────────────────────────
_router_instance: Optional[AIRouter] = None


def get_router() -> AIRouter:
    """Get (or create) the global AI router singleton."""
    global _router_instance
    if _router_instance is None:
        _router_instance = AIRouter()
    return _router_instance
