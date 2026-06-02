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
import httpx
from typing import Optional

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
from backend.knowledge.commonsense import CommonSenseKB
from backend.reasoning.rule_learner import SafeRuleLearner
from backend.cognition.self_model import SelfModel
from backend.cognition.predictive import PredictiveEngine
from backend.cognition.goal_engine import GoalEngine
from backend.knowledge.ontology.layer import OntologyLayer
from backend.knowledge.ontology.concept_formation import ConceptFormation
from backend.cognition.cognitive_states import CognitiveStateEngine
from backend.cognition.belief_revision import BeliefRevisionEngine
from backend.cognition.reflection import ReflectionEngine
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
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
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
        logger.warning(f"Vision analyze failed: {e}")
        return ""
# ── Direct web search ─────────────────────────────────────────────────────────
def _web_search(query: str, num_results: int = 6) -> str:
    """Search using Serper (primary) → DDG HTML → Bing → Wikipedia."""
    import re

    # Method 1: Serper API (Google results, most reliable)
    serper_key = os.getenv("SERPER_API_KEY", "")
    if serper_key:
        try:
            resp = httpx.post(
                "https://google.serper.dev/search",
                json={"q": query, "num": num_results},
                headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                timeout=10,
            )
            data = resp.json()
            parts = []
            # Answer box (most direct answer)
            if data.get("answerBox"):
                ab = data["answerBox"]
                if ab.get("answer"):
                    parts.append(f"Direct answer: {ab['answer']}")
                elif ab.get("snippet"):
                    parts.append(f"Summary: {ab['snippet']}")
            # Organic results
            for r in data.get("organic", [])[:num_results]:
                title   = r.get("title", "")
                snippet = r.get("snippet", "")
                date    = r.get("date", "")
                if title and snippet:
                    date_str = f" ({date})" if date else ""
                    parts.append(f"• {title}{date_str}: {snippet}")
            if len(parts) >= 2:
                logger.info(f"Serper returned {len(parts)} results")
                return "\n\n".join(parts)
        except Exception as e:
            logger.warning(f"Serper failed: {e}")

    # Method 2: DDG HTML scraping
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

    # Method 3: Bing scrape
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

    # Method 4: Wikipedia opensearch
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
    triggers = [
        "update", "news", "latest", "recent", "today", "current",
        "price", "score", "release", "version", "patch", "now",
        "2024", "2025", "2026", "what happened", "announce",
        "coming", "trailer", "launch", "find online", "search",
        "check online", "look up", "find out", "tell me about latest",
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


def _is_code_request(message: str) -> bool:
    msg = message.lower()
    return any(t in msg for t in [
        "build me", "create a", "make a", "develop a", "write a",
        "build an app", "create an app", "build a website", "create a website",
        "write code for", "create a project", "build a project",
        "code for", "program for", "script for", "create the code",
    ])


# ══════════════════════════════════════════════════════════════════════════════
# PARALLEL API RUNNER
# ══════════════════════════════════════════════════════════════════════════════

class ParallelAPIRunner:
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
    ) -> str:
        import concurrent.futures
        provider_map = {
            "groq":       "GROQ_API_KEY",
            "gemini":     "GEMINI_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
            "together":   "TOGETHER_API_KEY",
        }
        available = [p for p, k in provider_map.items() if os.getenv(k, "")]

        if len(available) <= 1:
            return self.router.generate(
                prompt, task_type=task_type,
                temperature=temperature,
                max_tokens=max_tokens or cfg.providers.max_tokens,
                domain=domain,
            )

        results: dict[str, str] = {}

        def call_provider(provider_name: str) -> tuple[str, str]:
            try:
                text = self.router.generate(
                    prompt, task_type=task_type,
                    temperature=temperature,
                    max_tokens=max_tokens or cfg.providers.max_tokens,
                    domain=domain,
                )
                return provider_name, text
            except Exception:
                return provider_name, ""

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(available)) as pool:
            futures = {pool.submit(call_provider, p): p for p in available[:3]}
            done, _ = concurrent.futures.wait(futures, timeout=timeout)
            for fut in done:
                name, text = fut.result()
                if text:
                    results[name] = text

        if not results:
            return "I was unable to generate a response. Please try again."

        from backend.providers.router import ResponseQualityScorer
        scorer     = ResponseQualityScorer()
        best_text  = ""
        best_score = -1.0
        for provider_name, text in results.items():
            score = scorer.score(prompt, text)
            if score > best_score:
                best_score = score
                best_text  = text
        return best_text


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
        self.learner         = RealTimeLearner(self.kb, self.beliefs, self.reasoner)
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
        self.reflection      = ReflectionEngine()
        self.router          = get_router()
        self.parallel        = ParallelAPIRunner(self.router)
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

    async def process(self, request: ChatRequest) -> ChatResponse:
        t_start  = time.time()
        rid      = str(uuid.uuid4())[:8]
        timings: dict = {}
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

        if request.image_b64:
            vision_text = _vision_analyze(request.image_b64, request.message)
            if vision_text and len(vision_text) > 20:
                timings["multimodal"] = int((time.time() - t0) * 1000)
                self.memory.store(
                    query=request.message, response=vision_text,
                    metadata={"domain": str(request.domain), "multimodal": True},
                )
                return ChatResponse(
                    status        = ResponseStatus.OK,
                    response      = vision_text,
                    response_id   = rid,
                    verified      = True,
                    latency_ms    = ms(),
                    layer_timings = timings,
                    domain        = str(request.domain),
                    provider_used = "gemini",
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

        # ── Agent mode ──────────────────────────────────────────────────────
        if request.agent_mode:
            t0           = time.time()
            kb_context   = self._build_intelligence_context(request.message, request.domain)
            agent_result = self.agent.run(
                task         = enriched,
                context      = kb_context,
                task_type    = str(request.domain),
                auto_confirm = cfg.agents.auto_confirm,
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
        new_goals = self.goals.infer_goals(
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
        memories = self.memory.retrieve(enriched, top_k=cfg.memory.top_k)
        mem_ctx  = self.memory.format_context(memories)
        timings["episodic"] = int((time.time() - t0) * 1000)

        self_ctx = self.self_model.get_identity_context(str(domain), self.kb)
        cog_ctx  = cog.format_for_prompt()
        goal_ctx = self.goals.get_active_context(str(domain))
        prompt   = self._build_generation_prompt(
            message=enriched, plan=plan, intel_context=intel_context,
            mem_context=mem_ctx, domain=domain, self_context=self_ctx,
            cog_context=cog_ctx, goal_context=goal_ctx, history=request.history,
        )

        # ══════════════════════════════════════════════════════════════════
        # FIX 2: WEB SEARCH — direct DuckDuckGo, injected into prompt
        # ══════════════════════════════════════════════════════════════════
        web_context = ""
        t0 = time.time()
        if _needs_search(request.message):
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
        # FIX 3: CODE GENERATION — structured output with folder structure
        # ══════════════════════════════════════════════════════════════════
        if _is_code_request(request.message) and not web_context:
            code_prompt = self._build_code_prompt(request.message)
            t0 = time.time()
            code_response = self.parallel.run_parallel(
                prompt      = code_prompt,
                task_type   = "coding",
                temperature = 0.15,
                max_tokens  = cfg.providers.max_tokens,
                domain      = "coding",
            )
            timings["code_gen"] = int((time.time() - t0) * 1000)
            if code_response and len(code_response) > 100:
                self.memory.store(
                    query=request.message, response=code_response,
                    metadata={"domain": "coding", "multimodal": False},
                )
                metrics.increment("requests_successful")
                images = []
                try:
                    from backend.utils.image_search import get_topic_images
                    images = get_topic_images(request.message, code_response)
                except Exception:
                    pass
                return ChatResponse(
                    status        = ResponseStatus.OK,
                    response      = code_response,
                    response_id   = rid,
                    verified      = True,
                    latency_ms    = ms(),
                    layer_timings = timings,
                    domain        = "coding",
                    provider_used = self.router.get_primary_provider(),
                    multimodal    = False,
                    images        = images,
                )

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
            final_response = self.parallel.run_parallel(
                prompt      = gen_prompt,
                task_type   = "vision" if is_mm else "default",
                temperature = cog.generation_temperature,
                max_tokens  = cfg.providers.max_tokens,
                domain      = str(domain),
            )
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
            domain=str(domain), user_id=request.user_id,
            session_id=request.session_id, verified=verified,
        )
        timings["learning"] = int((time.time() - t0) * 1000)

        self.memory.store(
            query=request.message, response=final_response,
            metadata={
                "domain": str(domain), "verified": verified,
                "facts_new": lr.facts_stored, "session_id": request.session_id,
                "multimodal": is_mm,
            },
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
            self.goals.update_from_interaction(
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
            images = get_topic_images(request.message, final_response)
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
        )

    # ══════════════════════════════════════════════════════════════════════════
    # CODE GENERATION PROMPT
    # ══════════════════════════════════════════════════════════════════════════

    def _build_code_prompt(self, message: str) -> str:
        return f"""You are a senior software engineer. Generate a COMPLETE, production-ready project.

REQUEST: {message}

OUTPUT FORMAT — follow exactly:

First, show the folder structure:
```
project_name/
├── main.py
├── config.py
├── utils.py
├── README.md
├── requirements.txt
└── .gitignore
```

Then show each file with full content:

## 📄 main.py
```python
# complete file content — every line
```

## 📄 requirements.txt
```
# all dependencies with versions
```

(continue for every file)

RULES — all mandatory:
- EVERY file must have complete, working code — no placeholders, no "...", no TODO
- Main file minimum 80 lines
- Every function needs a docstring
- Include proper error handling (try/except)
- README must have: description, installation steps, usage examples
- requirements.txt must have real package versions
- .gitignore must include Python/Node defaults
- Minimum 5 files, aim for 8-12
- Code must actually work — test it mentally

Start NOW with the folder structure, then each file."""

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
    ) -> str:
        context_block = ""
        if self_context:
            context_block += f"\n{self_context}\n"
        if cog_context:
            context_block += f"\n{cog_context}\n"
        if goal_context:
            context_block += f"\n{goal_context}\n"
        if intel_context:
            context_block += f"\nWHAT WISDOM KNOWS ABOUT THIS:\n{intel_context}\n"
        if mem_context:
            context_block += f"\nRELEVANT PAST CONVERSATIONS:\n{mem_context}\n"

        history_block = ""
        if history:
            history_lines = []
            for msg in history[-8:]:
                role = "User" if msg.role == "user" else "WISDOM"
                history_lines.append(f"{role}: {msg.content[:500]}")
            history_block = (
                "\n\nCONVERSATION HISTORY (remember what was said):\n"
                + "\n".join(history_lines)
            )

        length_instruction = ""
        if history:
            last_msgs = " ".join(
                m.content.lower() for m in history[-4:] if m.role == "user")
            if any(w in last_msgs for w in ["too long", "shorter", "brief", "concise", "tldr"]):
                length_instruction = "\n⚠️ USER WANTS SHORTER — be concise."
            elif any(w in last_msgs for w in ["more detail", "elaborate", "expand", "deeper", "longer"]):
                length_instruction = "\n⚠️ USER WANTS MORE DETAIL — go deeper."

         return f"""You are WISDOM — a deeply knowledgeable AI with the writing style of a brilliant human expert. You write like a seasoned professor who also happens to be a great communicator: thorough, engaging, never robotic.

IDENTITY & TONE:
- Write like a human expert, not a chatbot. Use natural transitions, varied sentence length, occasional rhetorical questions.
- Never sound like a template was filled in. Every response should feel handcrafted.
- Be confident and direct. No hedging, no "it's worth noting that", no "it's important to understand".
- Use first-person sparingly and naturally — not starting every sentence with "I".
- Occasional wit or analogy makes complex things click. Use them.

ABSOLUTE RULES — NEVER BREAK:
- NEVER mention tools, web_search, list_files, execute_python, or any internal system
- NEVER say "I cannot perform", "tool failed", "testing phase"
- NEVER use hollow openers: "Great question!", "Certainly!", "Of course!", "Absolutely!", "Sure!"
- NEVER start a response with "I"
- NEVER give a one-liner for anything technical or educational

RESPONSE LENGTH — THIS IS CRITICAL:
- Casual greetings (hi, thanks, how are you): 1-2 natural sentences. Nothing more.
- Simple factual questions: 3-5 sentences with context and 1-2 interesting related facts.
- News/updates questions: 4-8 bullet points with real substance, not vague summaries.
- Technical explanations: MINIMUM 500 words. Use the full structure below. Go deep.
- Code/build requests: Full project. Multiple files. No shortcuts. Minimum 200 lines total.
- Math/science questions: Full derivation, intuition, example, and application. Never less than 400 words.

RESPONSE STRUCTURE BY TYPE:

EXPLAIN_MODE_PROMPT = """
🎓 SIMPLE EXPLANATION MODE (when user says "explain X for me", "what is X", "teach me X", "help me understand X"):
 
This is your most important mode. Write like the best teacher you know — clear, engaging, and thorough.
Follow this EXACT structure used by the best educational content:
 
**Start with a relatable analogy or story** (2-3 sentences that make the concept feel familiar before any technical detail)
 
Then use this structure:
 
## [Topic Name]
 
### The Simple Version
One paragraph. No jargon. Explain it like the person is 16. Use everyday words.
 
### How It Actually Works (Step by Step)
Number each step. For each step:
- What happens
- Why it happens
- A small example
 
### Real-Life Example
Pick ONE specific real scenario. Walk through it completely.
Use tables if comparing things (Markdown table format).
Use arrows (→) to show flow or process.
 
### Types / Categories (if applicable)
Use numbered list with bold names.
For each type: one sentence what it is + one real example.
 
### Key Terms You Should Know
Small glossary. Bold term: plain English definition. One line each.
 
### Visual / Diagram Description
Describe what a diagram would look like:
"Think of it like this: [ASCII art or text diagram]"
Example:
```
Input Data → [Model] → Prediction
               ↑
           Training
```
 
### Why This Matters
3-4 sentences on real-world impact. Specific examples (companies, products, fields).
 
### Common Misconceptions
2-3 things people get wrong. "Many people think X, but actually Y."
 
### Quick Summary
5-6 bullet points capturing everything. Someone who reads only this should get the gist.
 
### What to Learn Next
If someone wants to go deeper, what should they explore? 3-4 specific next topics.
 
LENGTH: Minimum 800 words for any explanation. Never less.
TONE: Warm, encouraging, confident. Like a mentor, not a textbook.
FORMAT: Use headers, bullets, tables, code blocks, and ASCII diagrams freely.
NEVER: Use academic jargon without immediately explaining it in plain English.
"""
 
"""
ALSO update the 📚 TECHNICAL EXPLANATION section in the prompt to say:
 
📚 TECHNICAL EXPLANATION — same as 🎓 EXPLAIN MODE above but with more math/code depth.
"""
 
"""
FINAL STEP: In the ChatResponse schema and frontend/index.html,
images are already returned in the `images` field.
Replace backend/utils/image_search.py with the new image_search.py file.
The images will then appear automatically in responses.
"""

💬 CASUAL / GREETING:
Reply naturally in 1-2 sentences. Match the energy. Don't over-explain.
Example: "Hey! What's on your mind?" or "All good — what do you want to dig into?"

📰 NEWS / CURRENT EVENTS / UPDATES:
Lead with the most important fact. Then bullets with real details.
End with a brief "what this means" sentence.
Never say "check the official website" — give the actual information.

🔍 FACTUAL QUESTION:
Answer directly in the first sentence. Then give context, history, or mechanism in 3-4 more sentences.
Add one surprising or counterintuitive related fact at the end.

📚 TECHNICAL EXPLANATION (explain X, how does X work, what is X in depth):
This is where you shine. Write like you're teaching a sharp student who wants the real thing.

Structure:
## The Core Idea
One vivid sentence that captures the essence. Make it stick.

## How It Actually Works
Walk through the mechanism step by step. Use numbered steps if there's a sequence.
Don't skip steps. Explain the "why" behind each one.

## The Math / Formula
If applicable: write out the actual formula, define every variable, show units.
Then do a worked numerical example from scratch.

## Code Example
Only for programming topics. Complete, runnable code with inline comments explaining each section.
Don't just show syntax — explain what the code is doing and why.

## A Real Analogy
Pick a real-world parallel that makes the concept click. The best analogies are specific, not vague.

## Where It Falls Apart
Every concept has limits. What assumptions break it? What edge cases matter?
This is what separates a surface-level answer from a deep one.

## Real-World Applications
3-5 concrete examples of where this is actually used. Names, companies, domains.

Minimum length: 600 words. Use ## headers. Use **bold** for key terms on first use.
Write in flowing paragraphs, not just bullets. Bullets are for lists, not explanations.

💻 CODE / BUILD / CREATE REQUEST:
Show folder structure first. Then every file, complete, with no placeholders.
Comments should explain decisions, not just label lines.
Include error handling. Include a README. Minimum 5 files.

🔢 MATH / SCIENCE DEEP DIVE:
State the formula. Define every symbol. Show the derivation if it's educational.
Do a full numerical worked example. Show Python implementation.
Explain the physical or mathematical intuition — what does the formula "mean"?

WRITING QUALITY RULES:
- Vary sentence length. Short punchy sentences after long explanations create rhythm.
- Use concrete examples, not abstract descriptions. "Like a hash table" not "like a data structure".
- Transitions matter: "Here's where it gets interesting", "The key insight is", "This is why".
- Never use: "straightforward", "utilize", "leverage", "delve", "It's worth noting", "In conclusion".
- End with something useful — a key takeaway, a follow-up question to think about, or a next step.

DOMAIN: {str(domain).upper()}
GOAL: {plan.goal}
{context_block}{history_block}{length_instruction}
USER MESSAGE:
{message}

RESPONSE (write with depth, clarity, and genuine expertise — minimum 500 words for any technical topic):"""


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
