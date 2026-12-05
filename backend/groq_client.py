"""SENTIENT AI v2 — Router-Backed Compatibility Client (formerly direct GroqClient)"""
import json
import os
import re
from typing import Optional

from backend.config import cfg
from backend.providers.router import get_router
from monitoring.logger import get_logger

logger = get_logger("sentient.groq")


class GroqClient:
    """
    Backward-compatible generation facade that routes all requests through the
    central AIRouter instead of bypassing it with direct Groq SDK calls.
    """

    def __init__(self, router=None):
        self.router = router or get_router()
        self.model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        self._tokens_used = 0
        logger.info("Router-backed compatibility client ready", extra={"model": self.model})

    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system: Optional[str] = None,
    ) -> str:
        temp = temperature if temperature is not None else cfg.providers.temperature
        toks = max_tokens or cfg.providers.max_tokens
        text = self.router.generate(
            prompt=prompt,
            task_type="default",
            temperature=temp,
            max_tokens=toks,
            system=system or "",
        )
        self._tokens_used += max(1, len((text or "").split()))
        return (text or "").strip()

    def generate_stream(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system: Optional[str] = None,
    ):
        temp = temperature if temperature is not None else cfg.providers.temperature
        toks = max_tokens or cfg.providers.max_tokens
        yield from self.router.generate_stream(
            prompt=prompt,
            task_type="default",
            temperature=temp,
            max_tokens=toks,
            system=system or "",
        )

    def generate_json(self, prompt: str, temperature: float = 0.2) -> dict:
        return self.router.generate_json(prompt, task_type="planning", temperature=temperature)

    def get_token_usage(self):
        return {"tokens_used": self._tokens_used}
