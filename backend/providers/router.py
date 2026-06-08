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

logger = get_logger("sentient.router")

# ══════════════════════════════════════════════════════════════════════════════
# OWN MODEL PROVIDER — loads Luckylobster/wisdom_ai from HuggingFace
# ══════════════════════════════════════════════════════════════════════════════

class OwnModelProvider:
    """
    Loads and runs WISDOM's own trained HuggingFace model locally.
    Used as the first-priority provider when quality threshold is met.

    The model loads lazily on first use — no startup delay.
    Falls back gracefully if GPU/model unavailable.
    """

    def __init__(self) -> None:
        self._model     = None
        self._tokenizer = None
        self._device    = None
        self._ready     = False
        self._failed    = False   # Don't retry after fatal load error
        self._load_attempted = False

    def _load(self) -> bool:
        """Lazy-load the model. Returns True if successful."""
        if self._load_attempted:
            return self._ready
        self._load_attempted = True

        repo  = cfg.providers.own_model_repo   # "Luckylobster/wisdom_ai"
        token = cfg.providers.own_model_token   # HF_TOKEN

        if not repo or not token:
            logger.info("Own model: HF_MODEL_REPO or HF_TOKEN not set — skipping")
            self._failed = True
            return False

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            logger.info(f"Loading own model: {repo}")

            self._tokenizer = AutoTokenizer.from_pretrained(repo, token=token)

            # Use GPU if available, else CPU
            has_cuda = torch.cuda.is_available()
            self._device = "cuda" if has_cuda else "cpu"

            self._model = AutoModelForCausalLM.from_pretrained(
                repo,
                token       = token,
                torch_dtype = torch.float16 if has_cuda else torch.float32,
                device_map  = "auto" if has_cuda else None,
            )
            if not has_cuda:
                self._model = self._model.to("cpu")

            self._ready = True
            logger.info(
                "Own model loaded successfully",
                extra={"repo": repo, "device": self._device}
            )
            return True

        except ImportError:
            logger.warning("Own model: transformers/torch not installed — skipping")
            self._failed = True
            return False
        except Exception as e:
            logger.warning(f"Own model load failed: {e}")
            self._failed = True
            return False

    def generate(
        self,
        prompt:      str,
        system:      str   = "",
        temperature: float = 0.75,
        max_tokens:  int   = 512,
    ) -> str | None:
        """
        Generate response using own model.
        Returns None if model unavailable (triggers fallback to API providers).
        """
        if self._failed:
            return None
        if not self._load():
            return None

        try:
            import torch

            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            else:
                messages.append({
                    "role": "system",
                    "content": (
                        "You are WISDOM, a reasoning assistant with a knowledge base. "
                        "You reason carefully and thoughtfully before answering. "
                        "You are direct, warm, and insightful — like a brilliant friend, "
                        "not a textbook. You never say hollow phrases like 'Great question!' "
                        "or 'Certainly!'. You think before you speak."
                    )
                })
            messages.append({"role": "user", "content": prompt})

            text   = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._tokenizer(text, return_tensors="pt").to(self._device)

            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens      = max_tokens,
                    do_sample           = temperature > 0,
                    temperature         = max(temperature, 0.01),
                    top_p               = 0.92,
                    repetition_penalty  = 1.15,
                    min_new_tokens      = 20,
                    pad_token_id        = self._tokenizer.eos_token_id,
                )

            # Decode only newly generated tokens
            input_len = inputs["input_ids"].shape[1]
            new_tokens = outputs[0][input_len:]
            response = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

            return response if response else None

        except Exception as e:
            logger.warning(f"Own model inference error: {e}")
            return None

    @property
    def is_available(self) -> bool:
        """True if model is loaded and ready."""
        return self._ready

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
    _cooldown_sec:  int   = 30   # After error, wait this long before retrying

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

    @property
    def current_rpm(self) -> int:
        now = time.time()
        return sum(1 for t in self._request_times if t > now - 60)

    @property
    def is_rate_limited(self) -> bool:
        return self.current_rpm >= (self.rpm_limit - 2)

    @property
    def is_in_cooldown(self) -> bool:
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
                "_id":         hashlib.md5(
                    f"{prompt[:100]}{response[:100]}".encode()
                ).hexdigest()[:12],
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

    def get_best_examples(self, domain: str = "general", top_k: int = 2) -> list[dict]:
        """
        Return top-k highest quality examples from the teacher queue
        for a given domain. Used as few-shot examples in the generation prompt
        so the model learns what a 'good' Wisdom response looks like.
        """
        if not _TEACHER_QUEUE.exists():
            return []
        try:
            examples = []
            with open(_TEACHER_QUEUE) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ex = json.loads(line)
                        if ex.get("domain", "general") == domain and ex.get("quality", 0) >= 7.0:
                            examples.append(ex)
                    except json.JSONDecodeError:
                        continue
            # Sort by quality descending, return top_k
            examples.sort(key=lambda x: x.get("quality", 0), reverse=True)
            return examples[:top_k]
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

# Provider and model registry
_PROVIDER_MODELS: list[ModelCandidate] = [
    # Groq providers
    ModelCandidate("groq", "llama-3.3-70b-versatile",        ["default","general","reasoning","agent","coding"],  False, 32_768),
    ModelCandidate("groq", "llama-3.1-8b-instant",           ["fast","planning"],                                 False, 8_192),
    # Gemini providers (ONLY free multimodal)
    ModelCandidate("gemini", "gemini-1.5-flash",             ["vision","multimodal","fast","default"],           True,  1_000_000),
    ModelCandidate("gemini", "gemini-1.5-pro",               ["reasoning","long_context"],                      True,  1_000_000),
    # OpenRouter free models
    ModelCandidate("openrouter", "deepseek/deepseek-r1:free",            ["reasoning"],          False, 32_768),
    ModelCandidate("openrouter", "deepseek/deepseek-coder-v2-lite-instruct:free", ["coding"],   False, 32_768),
    ModelCandidate("openrouter", "meta-llama/llama-3.1-70b-instruct:free", ["default","agent"], False, 32_768),
    ModelCandidate("openrouter", "qwen/qwen-2.5-72b-instruct:free",        ["fast","planning"], False, 32_768),
    ModelCandidate("openrouter", "meta-llama/llama-3.2-11b-vision-instruct:free", ["vision"],   True,  32_768),
    # Together AI
    ModelCandidate("together", "meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo", ["reasoning"], False, 32_768),
    ModelCandidate("together", "Qwen/Qwen2.5-Coder-32B-Instruct",              ["coding"],     False, 32_768),
    ModelCandidate("together", "meta-llama/Llama-3.2-3B-Instruct-Turbo",       ["fast"],       False, 8_192),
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
        "groq":       "https://api.groq.com/openai/v1/chat/completions",
        "openrouter": "https://openrouter.ai/api/v1/chat/completions",
        "together":   "https://api.together.xyz/v1/chat/completions",
        "gemini":     "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
    }

    _PROVIDER_KEYS = {
        "groq":       "GROQ_API_KEY",
        "gemini":     "GEMINI_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "together":   "TOGETHER_API_KEY",
    }

    def __init__(self) -> None:
        # Health trackers per provider
        self._health: dict[str, ProviderHealth] = {
            "groq":       ProviderHealth("groq",       cfg.providers.groq_rpm),
            "gemini":     ProviderHealth("gemini",     cfg.providers.gemini_rpm),
            "openrouter": ProviderHealth("openrouter", cfg.providers.openrouter_rpm),
            "together":   ProviderHealth("together",   cfg.providers.together_rpm),
        }
        self.teacher   = TeacherStudentPipeline()
        self.own_model = OwnModelTracker()
        self._scorer   = ResponseQualityScorer()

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

        Returns:
            Generated text string
        """
        max_tok = max_tokens or cfg.providers.max_tokens
        t_start = time.time()

        # ── Priority 0: WISDOM's own trained model ─────────────────────────────
        # Try own model first — it knows WISDOM's personality and reasoning style.
        # Falls back to API providers automatically if it returns None.
        if cfg.providers.own_model_repo:
            try:
                own_response = self._own_provider.generate(
                    prompt      = prompt,
                    system      = system,
                    temperature = temperature,
                    max_tokens  = min(max_tok, 512),   # Own model token limit
                )
                if own_response and len(own_response.split()) >= 15:
                    elapsed = int((time.time() - t_start) * 1000)
                    # Score own model response and track quality
                    quality = self._scorer.score(prompt, own_response)
                    self.own_model.record_own_response(quality)

                    logger.info(
                        "Own model responded",
                        extra={
                            "quality":    quality,
                            "latency_ms": elapsed,
                            "words":      len(own_response.split()),
                            "domain":     domain,
                        }
                    )
                    metrics.increment("own_model_responses")

                    # If quality is good enough, return it
                    # If quality is poor, fall through to API providers
                    if quality >= 5.0:
                        return own_response
                    else:
                        logger.info(
                            f"Own model quality too low ({quality:.1f}) — using API fallback"
                        )
            except Exception as e:
                logger.warning(f"Own model attempt failed: {e}")

        # ── Priority 1+: API providers (Groq → Gemini → OpenRouter → Together) ─
        for candidate in self._select_candidates(task_type, vision=False):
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

                # Quality gate: if 8b returns a poor response, try 70b next
                if quality < 3.5 and candidate.model_id == "llama-3.1-8b-instant":
                    logger.info(
                        f"Quality too low ({quality:.1f}) on 8b — escalating to 70b",
                        extra={"model": candidate.model_id, "quality": quality}
                    )
                    try:
                        better = next(
                            c for c in _PROVIDER_MODELS
                            if c.provider_name == "groq"
                            and c.model_id == "llama-3.3-70b-versatile"
                            and os.getenv(self._PROVIDER_KEYS["groq"], "")
                        )
                        result70 = self._call(better, prompt, temperature, max_tok, system)
                        if result70.success and result70.text:
                            q70 = self.teacher.process(
                                prompt=prompt, response=result70.text,
                                provider="groq", model=better.model_id, domain=domain,
                            )
                            logger.info(f"70b quality: {q70:.1f}")
                            return result70.text
                    except (StopIteration, Exception) as e:
                        logger.warning(f"70b escalation failed: {e}")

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
                logger.warning(f"HTTP {e.response.status_code}: {candidate.provider_name}")
                self._health[candidate.provider_name].record_error()
                if e.response.status_code == 429:
                    # Hard rate limit hit — mark as limited immediately
                    for _ in range(5):
                        self._health[candidate.provider_name].record_success()
            except Exception as e:
                logger.warning(f"Provider {candidate.provider_name} error: {e}")
                self._health[candidate.provider_name].record_error()

        # All providers failed
        logger.error("ALL providers exhausted", extra={"task_type": task_type})
        metrics.increment("provider_exhaustion_count")
        return (
            "I'm temporarily unable to generate a response. "
            "All AI providers are unavailable right now. Please try again in a moment."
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

        return sorted(available, key=priority)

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
