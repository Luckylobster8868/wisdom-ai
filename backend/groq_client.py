"""SENTIENT AI v2 — Groq API Client"""
import json, time, re, os
from typing import Optional
from groq import Groq, RateLimitError, APITimeoutError, APIConnectionError
from backend.config import cfg
from monitoring.logger import get_logger, metrics

logger = get_logger("sentient.groq")

class GroqClient:
    def __init__(self):
        if not cfg.providers.groq_api_key:
            raise RuntimeError("GROQ_API_KEY not set.")
        self.client  = Groq(api_key=cfg.providers.groq_api_key)
        self.model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        self._tokens_used        = 0
        self._requests_this_min  = 0
        self._minute_start       = time.time()
        logger.info("Groq client ready", extra={"model": self.model})

    def generate(self, prompt: str, temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None, system: Optional[str] = None) -> str:
        self._throttle()
        messages = []
        if system: messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        last_err = None
        for attempt in range(cfg.providers.max_retries):
            try:
                t0 = time.time()
                resp = self.client.chat.completions.create(
                    model       = self.model,
                    messages    = messages,
                    max_tokens  = max_tokens or cfg.providers.max_tokens,
                    temperature = temperature if temperature is not None else cfg.providers.temperature,
                    timeout     = cfg.providers.timeout,
                )
                usage = resp.usage
                if usage: self._tokens_used += usage.total_tokens
                text = resp.choices[0].message.content or ""
                logger.info("Generated", extra={"latency_ms": int((time.time()-t0)*1000),
                            "tokens": usage.total_tokens if usage else "?"})
                return text.strip()
            except RateLimitError as e:
                wait = 2 ** attempt
                time.sleep(wait); last_err = e
            except (APITimeoutError, APIConnectionError) as e:
                time.sleep(1); last_err = e
            except Exception as e:
                last_err = e; break
        logger.error("Groq failed", extra={"error": str(last_err)})
        return "I was unable to generate a response at this time. Please try again."

    def generate_stream(self, prompt: str, temperature: Optional[float] = None,
                         max_tokens: Optional[int] = None, system: Optional[str] = None):
        """
        Real token-by-token streaming — a generator yielding text deltas as
        the model produces them, instead of blocking for the whole
        completion. Used for the reasoning preamble so it can appear live in
        the UI (matching how Claude's own thinking streams) rather than
        arriving as one finished block after the fact.

        On any failure mid-stream, yields nothing further and returns —
        caller should treat an empty/partial result as "fall back to
        non-streaming" rather than erroring the whole request.
        """
        self._throttle()
        messages = []
        if system: messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        try:
            t0 = time.time()
            stream = self.client.chat.completions.create(
                model       = self.model,
                messages    = messages,
                max_tokens  = max_tokens or cfg.providers.max_tokens,
                temperature = temperature if temperature is not None else cfg.providers.temperature,
                timeout     = cfg.providers.timeout,
                stream      = True,
            )
            total_chars = 0
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    total_chars += len(delta)
                    yield delta
            logger.info("Streamed", extra={"latency_ms": int((time.time()-t0)*1000), "chars": total_chars})
        except (RateLimitError, APITimeoutError, APIConnectionError) as e:
            logger.warning("Groq stream failed mid-way, stopping stream", extra={"error": str(e)})
            return
        except Exception as e:
            logger.error("Groq stream failed", extra={"error": str(e)})
            return

    def generate_json(self, prompt: str, temperature: float = 0.2) -> dict:
        raw = self.generate(
            prompt + "\n\nRespond ONLY with valid JSON. No markdown, no explanation.",
            temperature=temperature, max_tokens=800)
        clean = re.sub(r'^```(?:json)?\s*', '', raw.strip())
        clean = re.sub(r'\s*```$', '', clean).strip()
        m = re.search(r'\{.*\}', clean, re.DOTALL)
        if m: clean = m.group(0)
        try: return json.loads(clean)
        except Exception: return {}

    def _throttle(self):
        now = time.time()
        if now - self._minute_start >= 60:
            self._requests_this_min = 0
            self._minute_start = now
        self._requests_this_min += 1
        if self._requests_this_min > cfg.providers.groq_rpm:
            wait = 60 - (now - self._minute_start) + 1
            time.sleep(wait)
            self._requests_this_min = 1
            self._minute_start = time.time()

    def get_token_usage(self): return {"tokens_used": self._tokens_used}
