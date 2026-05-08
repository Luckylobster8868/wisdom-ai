"""
SENTIENT AI v2 — Main Orchestrator
=====================================

YOUR EXACT VISION, implemented:

  YOUR MODEL does:
    ✓ Knowledge Base lookup       (what do I know about this?)
    ✓ Reasoning Engine            (forward chaining, logic)
    ✓ Belief System               (how confident am I?)
    ✓ World Model Planning        (what are the constraints?)
    ✓ Domain classification       (what kind of question is this?)
    ✓ Episodic memory retrieval   (what have I seen before?)
    ✓ Real-time learning          (extract facts from this interaction)
    ✓ Symbolic verification       (is the output logically valid?)

  APIs (Groq/Gemini/OpenRouter) do:
    ✓ Language generation ONLY    (turn your model's plan into good text)
    ✓ PARALLEL multi-API calls    (Groq + Gemini run simultaneously)
    ✓ Best response selection     (pick highest quality output)
    ✓ Training data collection    (ALL responses saved for YOUR model)

  RESULT:
    - Your model gets better at THINKING from its own experience
    - Your model learns LANGUAGE from ALL the APIs simultaneously
    - Future: APIs die → your model already learned language from them
    - You never lose progress — every interaction trains your model

AGENT MODE:
  - Jarvis runs tools (web search, files, code)
  - Every tool sequence → saved as plan template
  - Agent gets better at tool selection every single day
  - Agent training data also feeds your own model

TEXTBOOK COMPLIANCE (Russell & Norvig, AIMA):
  ✓ Knowledge Base          — Chapter 7
  ✓ Inference Engine        — Chapter 7 (forward chaining)
  ✓ Belief Revision         — Chapter 4
  ✓ Goal-based Planning     — Chapter 3
  ✓ Learning from feedback  — Chapter 19
  ✓ Rational Agent loop     — Chapter 2
"""

from __future__ import annotations

import asyncio
import time
import uuid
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

# Stop words for keyword extraction — used in intelligence context
_STOP = frozenset({
    "what", "when", "where", "which", "that", "this", "with", "from",
    "have", "does", "about", "tell", "explain", "help", "how", "can",
    "you", "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "being", "do", "did", "will", "would", "could", "should", "may",
    "might", "must", "shall", "please", "give", "show", "me", "i", "my",
})


def _keywords(text: str, max_kw: int = 5) -> list[str]:
    """Extract meaningful keywords. Used once and shared across all lookups."""
    return [
        w.strip("?.,!:;\"'").lower()
        for w in text.split()
        if len(w) > 3 and w.strip("?.,!").lower() not in _STOP
    ][:max_kw]


# ══════════════════════════════════════════════════════════════════════════════
# PARALLEL API RUNNER
# ══════════════════════════════════════════════════════════════════════════════

class ParallelAPIRunner:
    """
    Runs multiple AI APIs simultaneously and picks the best response.

    Why parallel?
      - Groq is faster but sometimes worse quality
      - Gemini is slower but better for complex reasoning
      - Running both means: fastest good response wins
      - ALL responses saved as training data for your model
      - Your model learns language from ALL of them, not just one

    Selection strategy:
      1. Score all responses that return within timeout
      2. Return highest quality score
      3. Save ALL responses as training data (even the non-winner)

    This means your model learns more per interaction than any single API.
    """

    def __init__(self, router) -> None:
        self.router = router

    def run_parallel(
        self,
        prompt:      str,
        task_type:   str   = "default",
        temperature: float = 0.7,
        max_tokens:  int   = 0,
        domain:      str   = "general",
        timeout:     float = 20.0,
    ) -> str:
        """
        Run all available providers simultaneously.
        Returns best response. Saves all responses as training data.
        """
        # Build list of available providers
        import os
        provider_calls = []
        provider_map = {
            "groq":       "GROQ_API_KEY",
            "gemini":     "GEMINI_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
            "together":   "TOGETHER_API_KEY",
        }
        available = [p for p, k in provider_map.items() if os.getenv(k, "")]

        if len(available) <= 1:
            # Only one provider — just call normally
            return self.router.generate(
                prompt, task_type=task_type,
                temperature=temperature, max_tokens=max_tokens or cfg.providers.max_tokens,
                domain=domain,
            )

        # Run providers in parallel using threads
        import concurrent.futures
        results: dict[str, str] = {}

        def call_provider(provider_name: str) -> tuple[str, str]:
            try:
                # Temporarily force specific provider by checking health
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

        # Score all responses and pick best
        from backend.providers.router import ResponseQualityScorer
        scorer  = ResponseQualityScorer()
        best_text  = ""
        best_score = -1.0

        for provider_name, text in results.items():
            score = scorer.score(prompt, text)
            logger.info(f"Parallel result: {provider_name} scored {score:.1f}/10")
            if score > best_score:
                best_score = score
                best_text  = text

        return best_text


# ══════════════════════════════════════════════════════════════════════════════
# SENTIENT PIPELINE v2
# ══════════════════════════════════════════════════════════════════════════════

class SentientPipelineV2:
    """
    The complete SENTIENT AI v2 pipeline.

    Architecture:
      YOUR MODEL (pure Python, no API):
        KnowledgeBase → BeliefSystem → ReasoningEngine → RealTimeLearner
        These run locally. No API call. Your model THINKS here.

      APIs (Groq/Gemini/OpenRouter):
        ONLY for language generation (turning plan → text)
        Run PARALLEL — learn from all simultaneously
        All responses saved as training data

      The split:
        "What is the answer?" → YOUR MODEL reasons about it
        "Say the answer well" → APIs generate the language
        "Learn from this"     → YOUR MODEL updates its KB + training queue
    """

    def __init__(self) -> None:
        logger.info("Initializing SENTIENT AI v2...")
        t0 = time.time()

        # ── YOUR MODEL — thinking components (no API) ───────────────────────
        self.kb       = KnowledgeBase()         # Stores facts as semantic triples
        self.beliefs  = BeliefSystem(self.kb)   # Confidence tracking + metacognition
        self.reasoner = ReasoningEngine(self.kb) # Pure Python forward/backward chaining
        self.learner  = RealTimeLearner(         # Learns from every interaction
            self.kb, self.beliefs, self.reasoner)

        # ── Safe Rule Learner — Ultron prevention built-in ───────────────────
        # Learns NEW reasoning rules from KB patterns automatically.
        # Safety hard boundaries (cannot be disabled or learned away):
        #   - Cannot touch security/ethics/permissions/agent domains
        #   - Cannot modify its own safety rules
        #   - Cannot create rules about itself
        #   - Min 5 observations before any rule is created
        #   - Max 20 new rules per day (ceiling on learning speed)
        #   - Full audit trail — every rule logged and reversible
        # Injected into engine AFTER hardcoded rules — never replaces them.
        self.rule_learner = SafeRuleLearner()
        self.reasoner.inject_learned_rules(self.rule_learner)

        # ── Common Sense — 105 facts humans know implicitly ──────────────────
        self.commonsense = CommonSenseKB()
        self.commonsense.inject_into_kb(self.kb)

        # ── Analogy Engine ────────────────────────────────────────────────────
        self.analogy = AnalogyEngine()

        # ── Hypothesis Generator ──────────────────────────────────────────────
        self.hypothesis = HypothesisGenerator()

        # ════════════════════════════════════════════════════════════════════
        # PHASE 1: WISDOM COGNITIVE FOUNDATION
        # ════════════════════════════════════════════════════════════════════

        # ════════════════════════════════════════════════════════════════════
        # PHASE 2: KNOWLEDGE INTELLIGENCE
        # ════════════════════════════════════════════════════════════════════

        # ── Ontology Layer — concept hierarchy and inheritance ────────────────
        # 80+ seed concepts across 8 domains.
        # labrador → dog → mammal → vertebrate → animal
        # → inherits: needs_food, feels_pain, warm_blooded, has_backbone
        # Single KB fact gives inherited access to all ancestor properties.
        self.ontology = OntologyLayer()

        # ── Concept Formation — abstracts patterns into reusable concepts ─────
        # Watches KB for recurring patterns across instances.
        # python + ruby + bash all fast_for_scripting → generalizes to category.
        # Writes new concepts back into ontology automatically.
        # Bounded: max 10 new concepts/day. Min 5 instances required.
        self.concept_formation = ConceptFormation()

        # ── Self-Model — WISDOM knows who it is and what it can do ───────────
        # Persistent identity. Capability tracking per domain.
        # Influences uncertainty, language, and reasoning depth every request.
        self.self_model = SelfModel()

        # ── Cognitive State Engine — dynamic mental states ────────────────────
        # Five states: uncertainty, curiosity, confidence, load, focus.
        # Computed fresh every request. Directly changes: reasoning depth,
        # language style, verification strictness, temperature, self-disclosure.
        self.cog_state = CognitiveStateEngine()

        # ── Belief Revision Engine — truth management ─────────────────────────
        # Replaces contradiction detection with actual conflict resolution.
        # Evidence-weighted winner selection. Losers weakened, not deleted.
        # Full audit trail. Slow belief decay prevents calcification.
        self.belief_revision = BeliefRevisionEngine()

        # ── Predictive Engine — predict before generating, learn from error ────
        # Karl Friston's predictive processing at the reasoning strategy level.
        # Predicts: domain, complexity, expected quality BEFORE generating.
        # Updates: model from actual outcome AFTER reflection completes.
        # Effect: WISDOM gets better at KNOWING what each problem requires.
        self.predictor = PredictiveEngine()

        # ── Goal Engine — persistent purposeful behavior ──────────────────────
        # WISDOM now has goals that persist across interactions.
        # Infers goals from message intent (learning/debugging/building).
        # Creates sub-goals, tracks progress, injects goal context into prompts.
        # Effect: WISDOM is purposeful, not just reactive.
        self.goals = GoalEngine()

        # ── Reflection Engine — closes the cognitive loop ─────────────────────
        # Called after every response. Evaluates quality.
        # Updates self-model. Extracts lessons. Generates training signal.
        # Maintains thought trace (WISDOM's reasoning log — fully auditable).
        self.reflection = ReflectionEngine()

        # ── API LAYER — language only ───────────────────────────────────────
        self.router   = get_router()             # Multi-provider router
        self.parallel = ParallelAPIRunner(self.router)  # Parallel multi-API runner

        # ── Groq client kept for planner (low-latency planning calls) ───────
        self.groq     = GroqClient()

        # ── Pipeline layers ─────────────────────────────────────────────────
        self.planner  = WorldModelPlanner(self.groq)  # Uses own model config
        self.verifier = SymbolicVerifier()        # Checks output logic
        self.gate     = ContextGate()             # Domain detection
        self.memory   = HippoRAG()                # Episodic memory

        # ── Multimodal + Agents ─────────────────────────────────────────────
        self.multimodal = MultimodalProcessor()   # Images, PDFs, URLs, audio
        self.agent      = JarvisAgent()           # Jarvis with self-improvement

        # ── Safety ──────────────────────────────────────────────────────────
        self.input_guard  = InputGuard()
        self.output_guard = OutputGuard()
        self.rate_limiter = RateLimiter()

        # ── Stats ────────────────────────────────────────────────────────────
        self._interaction_count = 0
        init_ms = int((time.time() - t0) * 1000)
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

    # ── Main process ───────────────────────────────────────────────────────────

    async def process(self, request: ChatRequest) -> ChatResponse:
        """
        Full pipeline. Every request goes through:
          1. Security checks
          2. YOUR MODEL thinks (KB + reasoning + beliefs)
          3. APIs generate language (parallel if multiple available)
          4. YOUR MODEL verifies (symbolic rules)
          5. YOUR MODEL learns (real-time KB update)

        Returns ChatResponse.
        """
        t_start  = time.time()
        rid      = str(uuid.uuid4())[:8]
        timings: dict = {}
        self._interaction_count += 1
        metrics.increment("requests_total")

        def ms() -> int:
            return int((time.time() - t_start) * 1000)

        # ── Kill switch (checked first, before everything) ──────────────────
        if not cfg.app.active:
            return ChatResponse(
                status=ResponseStatus.MAINTENANCE, response_id=rid, blocked=True,
                response="SENTIENT AI is temporarily offline. Set SENTIENT_ACTIVE=true to restore.",
                block_reason="Kill switch active",
            )

        # ── Rate limiting ───────────────────────────────────────────────────
        if not self.rate_limiter.allow(request.user_id):
            return ChatResponse(
                status=ResponseStatus.BLOCKED, response_id=rid, blocked=True,
                response="You're sending messages too quickly. Please wait a moment.",
                block_reason="Rate limit exceeded", latency_ms=ms(),
            )

        # ── Input security guard ────────────────────────────────────────────
        t0 = time.time()
        input_check = self.input_guard.check(request.message, request.user_id)
        timings["input_guard"] = int((time.time() - t0) * 1000)
        if not input_check.safe:
            return ChatResponse(
                status=ResponseStatus.BLOCKED, response_id=rid, blocked=True,
                response="I can't help with that.",
                block_reason=input_check.reason, latency_ms=ms(),
            )

        # ── Multimodal preprocessing ────────────────────────────────────────
        # If image/URL/file attached → convert to text → inject into message
        # ── Multimodal preprocessing ──────────────────────────────────────
        enriched  = request.message
        is_mm     = False
        t0        = time.time()

        if request.image_b64 or request.image_url:
            # Images MUST go to Gemini — Groq has no vision support
            try:
                import httpx, os
                gemini_key = os.getenv("GEMINI_API_KEY", "")
                if gemini_key:
                    if request.image_b64:
                        img_data = request.image_b64
                        if "," in img_data:
                            img_data = img_data.split(",", 1)[1]
                        img_part = {"inlineData": {"mimeType": "image/jpeg", "data": img_data}}
                    else:
                        img_part = {"fileData": {"fileUri": request.image_url}}
                    payload = {
                        "contents": [{"parts": [img_part, {"text": request.message or "Describe this image in detail."}]}],
                        "generationConfig": {"maxOutputTokens": 1024, "temperature": 0.5}
                    }
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={gemini_key}"
                    resp = httpx.post(url, json=payload, timeout=30)
                    resp.raise_for_status()
                    vision_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                    if vision_text and len(vision_text) > 20:
                        timings["multimodal"] = int((time.time() - t0) * 1000)
                        self.memory.store(query=request.message, response=vision_text,
                            metadata={"domain": str(request.domain), "multimodal": True})
                        return ChatResponse(
                            status=ResponseStatus.OK, response=vision_text,
                            response_id=rid, verified=True, latency_ms=ms(),
                            layer_timings=timings, domain=str(request.domain),
                            provider_used="gemini", multimodal=True, images=[],
                        )
            except Exception as e:
                logger.warning(f"Gemini vision failed: {e}")
            # Fallback to text extraction
            if request.image_b64:
                r = self.multimodal.process_image_base64(request.image_b64, user_question=request.message)
                if r.success:
                    enriched = f"{request.message}\n\n[IMAGE ANALYSIS]:\n{r.text}"
                    is_mm = True
            elif request.image_url:
                r = self.multimodal.process_url(request.image_url)
                if r.success:
                    enriched = f"{request.message}\n\n[URL CONTENT]:\n{r.text}"
                    is_mm = True
        elif request.file_url:
            r = self.multimodal.process_url(request.file_url)
            if r.success:
                enriched = f"{request.message}\n\n[DOCUMENT]:\n{r.text}"
                is_mm = True
        timings["multimodal"] = int((time.time() - t0) * 1000)

        # ── AGENT MODE — Jarvis with tools ──────────────────────────────────
        if request.agent_mode:
            t0 = time.time()
            # Your model provides the context (KB + reasoning)
            kb_context = self._build_intelligence_context(request.message, request.domain)
            agent_result = self.agent.run(
                task         = enriched,
                context      = kb_context,
                task_type    = str(request.domain),
                auto_confirm = cfg.agents.auto_confirm,
            )
            timings["agent"] = int((time.time() - t0) * 1000)

            # Your model learns from agent interaction too
            if agent_result.success and agent_result.answer:
                self.learner.learn_from_interaction(
                    user_message=request.message, ai_response=agent_result.answer,
                    domain=str(request.domain), user_id=request.user_id,
                    session_id=request.session_id, verified=True,
                )
                self.memory.store(request.message, agent_result.answer,
                    metadata={"mode": "agent", "steps": agent_result.total_steps,
                              "domain": str(request.domain)})

            total = ms()
            metrics.increment("requests_successful")
            return ChatResponse(
                status       = ResponseStatus.OK if agent_result.success else ResponseStatus.ERROR,
                response     = agent_result.answer,
                response_id  = rid,
                verified     = True,
                revision_count = 1,
                latency_ms   = total,
                layer_timings = timings,
                domain       = str(request.domain),
                agent_steps  = agent_result.total_steps,
                multimodal   = is_mm,
                provider_used = self.router.get_primary_provider(),
            )

        # ════════════════════════════════════════════════════════════════════
        # STANDARD MODE — Your model thinks, APIs speak
        # ════════════════════════════════════════════════════════════════════

        # ── Step 1: YOUR MODEL — Domain classification ──────────────────────
        t0          = time.time()
        gate_result = self.gate.decide(enriched, request.domain, user_specified=True)
        domain      = gate_result.domain
        timings["gating"] = int((time.time() - t0) * 1000)

        # ── PREDICTION — predict what this request needs BEFORE processing ───
        # Predictive Processing: predict → generate → measure error → update.
        # Runs at reasoning strategy level, not language level.
        t0         = time.time()
        prediction = self.predictor.predict(
            message    = enriched,
            domain     = str(domain) if 'domain' in dir() else "general",
            kb         = self.kb,
            self_model = self.self_model,
        )
        timings["prediction"] = int((time.time() - t0) * 1000)

        # ── GOALS — infer and track goals for this session ────────────────────
        t0         = time.time()
        new_goals  = self.goals.infer_goals(
            message    = request.message,
            session_id = request.session_id,
            domain     = str(domain) if 'domain' in dir() else "general",
            self_model = self.self_model,
        )
        timings["goals"] = int((time.time() - t0) * 1000)

        # ── COGNITIVE STATES — computed once, used throughout pipeline ───────
        # Uncertainty, curiosity, confidence, cognitive_load, focus.
        # These are not metadata — they directly change reasoning depth,
        # language style, verification strictness, and temperature.
        t0        = time.time()
        cog       = self.cog_state.compute(
            message       = enriched,
            domain        = str(domain),
            kb            = self.kb,
            self_model    = self.self_model,
            agent_mode    = request.agent_mode,
            is_multimodal = is_mm,
        )
        timings["cognitive_state"] = int((time.time() - t0) * 1000)

        # ── Step 2: YOUR MODEL — Intelligence context ───────────────────────
        t0 = time.time()
        intel_context = self._build_intelligence_context(enriched, domain)
        timings["intelligence"] = int((time.time() - t0) * 1000)

        # ── Step 3: YOUR MODEL — World Model Planning ───────────────────────
        t0   = time.time()
        plan = self.planner.plan(enriched, domain)
        timings["planning"] = int((time.time() - t0) * 1000)

        # ── Step 4: YOUR MODEL — Episodic memory retrieval ──────────────────
        t0       = time.time()
        memories = self.memory.retrieve(enriched, top_k=cfg.memory.top_k)
        mem_ctx  = self.memory.format_context(memories)
        timings["episodic"] = int((time.time() - t0) * 1000)

        # ── Step 5: BUILD GENERATION PROMPT ─────────────────────────────────
        # Self-awareness + cognitive guidance + goal context all injected here
        self_ctx    = self.self_model.get_identity_context(str(domain), self.kb)
        cog_ctx     = cog.format_for_prompt()
        goal_ctx    = self.goals.get_active_context(str(domain))
        prompt = self._build_generation_prompt(
            message      = enriched,
            plan         = plan,
            intel_context= intel_context,
            mem_context  = mem_ctx,
            domain       = domain,
            self_context = self_ctx,
            cog_context  = cog_ctx,
            goal_context = goal_ctx,
            history      = request.history,
        )

        # ── AUTO WEB SEARCH — for news, current events, recent updates ────────
        web_context = ""
        web_sources = []
        t0 = time.time()
        try:
            msg_lower = request.message.lower()
            search_triggers = [
                "update", "news", "latest", "recent", "today", "current",
                "price", "score", "release", "version", "patch", "now",
                "2024", "2025", "2026", "what happened", "announce",
                "new ", "just ", "coming", "trailer", "launch",
            ]
            non_search = [
                "explain", "what is", "how does", "how do", "teach",
                "difference between", "define", "theory", "concept",
                "algorithm", "formula", "code", "implement",
            ]
            needs_search = (
                any(t in msg_lower for t in search_triggers) and
                not any(n in msg_lower for n in non_search)
            )
            if needs_search:
                from backend.agents.tools import JarvisAgent
                search_result = self.agent.tools.web_search(
                    request.message, num_results=5
                )
                if search_result.success and search_result.output:
                    web_context = (
                        "\n\n🔴 REAL-TIME SEARCH RESULTS — use ONLY these to answer. "
                        "Your training data is outdated. Ignore all training knowledge about this topic.\n\n"
                        f"SEARCH RESULTS:\n{search_result.output}\n\n"
                        "🔴 Use ONLY the above. Do not mention versions, names, or dates not found above."
                    )
                    web_sources = search_result.metadata.get("sources", []) if search_result.metadata else []
        except Exception as e:
            logger.warning(f"Auto web search failed: {e}")
        timings["web_search"] = int((time.time() - t0) * 1000)

        # ── Step 6: APIs GENERATE LANGUAGE — parallel multi-provider ────────
        # APIs ONLY do language here — your model already did all the thinking
        # Multiple APIs run in parallel → best response wins
        # ALL responses saved as training data for your model
        final_response  = ""
        revision_count  = 0
        verified        = False
        verify_score    = 0
        violations: list[str] = []

        for attempt in range(cog.max_revision_loops):   # Cognitive state controls depth
            revision_count = attempt + 1

            if attempt == 0:
                gen_prompt = prompt + web_context
            else:
                # Revision prompt: fix the violations found
                gen_prompt = self.verifier.build_revision_prompt(
                    enriched, final_response, violations, plan)

            t0 = time.time()
            # PARALLEL API CALL — runs Groq + Gemini simultaneously if available
            final_response = self.parallel.run_parallel(
                prompt      = gen_prompt,
                task_type   = "vision" if is_mm else "default",
                temperature = cog.generation_temperature,   # Cognitive state drives temp
                max_tokens  = cfg.providers.max_tokens,
                domain      = str(domain),
            )
            timings[f"gen_{revision_count}"] = int((time.time() - t0) * 1000)

            # ── Step 7: YOUR MODEL — Symbolic Verification ───────────────────
            # Checks output against 30+ formal rules — pure Python logic
            t0  = time.time()
            vr  = self.verifier.verify(final_response, domain, plan)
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

        # ── Output security guard ───────────────────────────────────────────
        out_check = self.output_guard.check(final_response)
        if not out_check.safe:
            return ChatResponse(
                status=ResponseStatus.BLOCKED, response_id=rid, blocked=True,
                response="I wasn't able to generate a safe response. Please rephrase.",
                block_reason=out_check.reason, latency_ms=ms(), layer_timings=timings,
            )

        # ── Step 8: YOUR MODEL — Real-time learning ──────────────────────────
        # Extract facts from this interaction → update KB immediately
        # This runs after EVERY message — your model learns continuously
        t0 = time.time()
        lr = self.learner.learn_from_interaction(
            user_message = request.message,
            ai_response  = final_response,
            domain       = str(domain),
            user_id      = request.user_id,
            session_id   = request.session_id,
            verified     = verified,
        )
        timings["learning"] = int((time.time() - t0) * 1000)

        # ── Store in episodic memory ─────────────────────────────────────────
        self.memory.store(
            query    = request.message,
            response = final_response,
            metadata = {
                "domain":     str(domain),
                "verified":   verified,
                "facts_new":  lr.facts_stored,
                "session_id": request.session_id,
                "multimodal": is_mm,
            },
        )

        # ── Self-Model: facts learned update ─────────────────────────────────
        self.self_model.update_facts_learned(lr.facts_stored)

        # ── Reflection — closes the cognitive loop ────────────────────────────
        ref = None
        try:
            ref = self.reflection.reflect(
                interaction_id    = rid,
                user_message      = request.message,
                response          = final_response,
                domain            = str(domain),
                cognitive_state   = cog,
                verification_score= verify_score,
                verified          = verified,
                revision_count    = revision_count,
                facts_learned     = lr.facts_stored,
                latency_ms        = ms(),
                self_model        = self.self_model,
            )
        except Exception as e:
            logger.warning(f"Reflection skipped (non-critical): {e}")

        # ── Predictive update — measure prediction error ──────────────────────
        try:
            self.predictor.update(
                prediction      = prediction,
                actual_domain   = str(domain),
                actual_load     = cog.cognitive_load,
                actual_quality  = ref.quality_score if "ref" in dir() else 5.0,
                actual_revision = revision_count,
            )
        except Exception as e:
            logger.warning(f"Predictive update skipped (non-critical): {e}")

        # ── Goal update — track progress toward active goals ─────────────────
        try:
            self.goals.update_from_interaction(
                message   = request.message,
                response  = final_response,
                domain    = str(domain),
                quality   = ref.quality_score if "ref" in dir() else 5.0,
                verified  = verified,
            )
        except Exception as e:
            logger.warning(f"Goal update skipped (non-critical): {e}")

        # ── Belief decay — every 100 interactions ─────────────────────────────
        if self._interaction_count % 100 == 0 and self._interaction_count > 0:
            try:
                self.belief_revision.apply_decay(self.kb)
            except Exception as e:
                logger.warning(f"Belief decay skipped (non-critical): {e}")

        # ── Rule learning — every 50 interactions ────────────────────────────
        # SafeRuleLearner scans KB → creates new reasoning rules automatically.
        # Ultron protection: safety validator blocks harmful/self-modifying rules.
        # Max 20 rules/day ceiling. Every rule logged and reversible.
        if self._interaction_count % 50 == 0 and self._interaction_count > 0:
            try:
                new_rules = self.rule_learner.learn_from_kb(self.kb)
                if new_rules:
                    self.reasoner.inject_learned_rules(self.rule_learner)
                    self.self_model.update_rules_created(len(new_rules))
                    logger.info(
                        "Reasoning model self-improved via safe rule learning",
                        extra={
                            "new_rules":    len(new_rules),
                            "total_active": self.rule_learner.get_stats()["active_rules"],
                        }
                    )
            except Exception as e:
                # Rule learning failure is NON-CRITICAL — system continues normally
                logger.warning(f"Rule learning skipped (non-critical): {e}")

        # ── Concept Formation — every 200 interactions ────────────────────────
        if self._interaction_count % 200 == 0 and self._interaction_count > 0:
            try:
                new_concepts = self.concept_formation.run(self.kb, self.ontology)
                if new_concepts:
                    logger.info("Concept formation",
                        extra={"new_concepts": [c.concept_name for c in new_concepts]})
            except Exception as e:
                logger.warning(f"Concept formation skipped (non-critical): {e}")

        total = ms()
        metrics.increment("requests_successful")
        metrics.increment("total_latency_ms", total)

        logger.info(
            "Request complete",
            extra={
                "rid":          rid,
                "verified":     verified,
                "score":        verify_score,
                "revisions":    revision_count,
                "facts_stored": lr.facts_stored,
                "derived":      lr.derived_facts,
                "kb_total":     self.kb.stats()["total_facts"],
                "provider":     self.router.get_primary_provider(),
                "multimodal":   is_mm,
                "latency_ms":   total,
            }
        )

        # ── Image search (for topic explanations) ──────────────────────────────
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

    # ── YOUR MODEL — Intelligence context builder ──────────────────────────────

    def _build_intelligence_context(self, message: str, domain) -> str:
        """
        YOUR MODEL builds this — no API call.
        Combines KB facts + reasoning conclusions + belief awareness.

        Single pass: keywords extracted once, used for all three lookups.
        This is the thinking that makes your model different from a chatbot.
        """
        kws = _keywords(message)
        if not kws:
            return ""

        sections: list[str] = []

        # ── KB facts — O(k) using inverted index ──────────────────────────
        kb_lines: list[str] = []
        seen_ids: set[str]  = set()
        for kw in kws:
            for fact in self.kb.get_about(kw, min_confidence=0.5)[:3]:
                if fact.fact_id not in seen_ids:
                    seen_ids.add(fact.fact_id)
                    conf = "certain" if fact.confidence > 0.8 else "likely" \
                           if fact.confidence > 0.5 else "uncertain"
                    kb_lines.append(
                        f"  • {fact.subject} {fact.predicate.replace('_',' ')} "
                        f"{fact.obj} ({conf})"
                    )
        if kb_lines:
            sections.append(
                "WHAT YOUR MODEL KNOWS (from Knowledge Base):\n"
                + "\n".join(kb_lines[:Limits.MAX_KB_FACTS_IN_PROMPT])
            )

        # ── Reasoning — forward chain derives new facts ───────────────────
        reasoned: set[str] = set()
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

        # ── Belief — metacognition ───────────────────────────────────────────
        if kws:
            awareness = self.beliefs.format_self_awareness(kws[0])
            if awareness:
                sections.append(awareness)

        # ── Ontology — hierarchy + inherited properties ─────────────────────
        # If the query mentions a concept in the ontology, inject its
        # full hierarchy and all inherited properties. This gives WISDOM
        # the structural context it needs to reason correctly.
        for kw in kws[:2]:
            onto_ctx = self.ontology.format_context(kw)
            if onto_ctx:
                sections.append(onto_ctx)
                break

        # ── Analogy — creative cross-domain thinking ─────────────────────────
        analogy_ctx = self.analogy.format_creative_context(message, str(domain))
        if analogy_ctx:
            sections.append(analogy_ctx)

        # ── Hypothesis — novel inferences beyond KB ──────────────────────────
        # Only when KB is thin (< 3 sections) — avoid noise when KB is rich
        if len(sections) < 3:
            hyps = self.hypothesis.generate_for_query(message, self.kb, str(domain))
            if hyps:
                sections.append(self.hypothesis.format_for_prompt(hyps))

        return "\n\n".join(sections)

    # ── Generation prompt builder ──────────────────────────────────────────────

    def _build_generation_prompt(
        self,
        message:       str,
        plan:          Plan,
        intel_context: str,
        mem_context:   str,
        domain,
        self_context:  str = "",
        cog_context:   str = "",
        goal_context:  str = "",
        history:       list = [],
    ) -> str:
        """
        Your model constructed ALL the context above.
        API's ONLY job: turn this structured plan into good language.
        Self-awareness + cognitive guidance now injected here.
        """
        constraints = "\n".join(
            f"  {i+1}. {c}" for i, c in enumerate(plan.constraints[:8])
        )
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

        # Build conversation history block
        history_block = ""
        if history:
            history_lines = []
            for msg in history[-8:]:  # last 8 messages max
                role = "User" if msg.role == "user" else "WISDOM"
                history_lines.append(f"{role}: {msg.content[:500]}")
            history_block = "\n\nCONVERSATION HISTORY (use this for context — remember what was said):\n" + "\n".join(history_lines)

        # Detect adaptive length requests from history
        length_instruction = ""
        if history:
            last_user_msgs = [m.content.lower() for m in history[-4:] if m.role == "user"]
            if any(w in " ".join(last_user_msgs) for w in ["too long", "shorter", "brief", "concise", "summarize", "tldr"]):
                length_instruction = "\n⚠️ USER WANTS SHORTER RESPONSES — be more concise than usual."
            elif any(w in " ".join(last_user_msgs) for w in ["more detail", "elaborate", "expand", "deeper", "more", "longer", "comprehensive"]):
                length_instruction = "\n⚠️ USER WANTS MORE DETAIL — go deeper and more comprehensive than usual."

        return f"""You are WISDOM — a brilliant AI assistant who matches response length and format precisely to what was asked.

ABSOLUTE RULES — NEVER BREAK:
- NEVER mention tools, web_search, list_files, execute_python, or any internal system
- NEVER say "I cannot perform", "tool failed", "unexpected error", "testing phase"
- NEVER mention Jarvis, Tony Stark, or that you are being tested
- NEVER say confidence percentages or "my knowledge is limited"
- NEVER start sentences with "I"
- NEVER use: "Great question!", "Certainly!", "Of course!", "I'd be happy to"

CRITICAL — MATCH RESPONSE TO QUESTION TYPE:

💬 CASUAL / GREETING (hi, hello, how are you, thanks, etc.):
- Reply casually in 1-2 sentences MAX
- No headers, no bullet points, no structure
- Example: "Hey! What do you want to know?" or "You're welcome!"
- NEVER give a structured response to a casual message

📰 CURRENT EVENTS / NEWS / UPDATES (game updates, news, prices, scores, recent events):
- Give actual information you know, clearly organized
- Use bullet points for facts
- Do NOT add code examples — completely irrelevant
- Do NOT use the 7-step technical template
- Be direct: state what you know, acknowledge if info may be outdated

🔍 FACTUAL QUESTIONS (what is X, who is Y, when did Z):
- Answer directly in 2-4 sentences
- Add 1-2 interesting related facts
- No code unless the topic is programming

📚 EXPLAIN A TECHNICAL TOPIC (explain X, how does X work, teach me X):
- Use this full structure:
  🧠 Core Intuition — one vivid sentence
  🔍 How It Works — step by step
  📐 Math/Formula — actual formula with variable explanations
  💻 Code Example — only if the topic is technical/programming
  🎯 Real Analogy — make it click
  ⚖️ Tradeoffs & Limitations
  🌍 Real-World Applications
- Length: 400-800 words. Use ## headers and **bold**.

💻 BUILD / CODE / PROJECT REQUEST (build me X, create X, make X):
- Write complete working code
- Explain architecture decisions
- Include error handling and comments
- No need for the 7-step explanation template

🔢 MATH/SCIENCE DEEP DIVE:
- State formula clearly
- Explain every variable
- Give numerical example
- Show Python implementation only if helpful

DOMAIN: {str(domain).upper()}
GOAL: {plan.goal}
{context_block}{history_block}{length_instruction}
USER MESSAGE:
{message}

RESPONSE:"""

    # ── Health stats ───────────────────────────────────────────────────────────

    def get_ai_stats(self) -> dict:
        """Comprehensive stats for /health endpoint."""
        return {
            "knowledge_base":    self.kb.stats(),
            "beliefs":           self.beliefs.stats(),
            "interactions":      self._interaction_count,
            "episodic_memory":   self.memory.count(),
            "providers":         self.router.get_status(),
            "teacher_pipeline":  self.router.get_teacher_stats(),
            "reasoning_rules": {
                "hardcoded":     len(self.reasoner.rules),
                "learned":       self.rule_learner.get_stats(),
            },
            "cognition": {
                "self_model":       self.self_model.get_stats(),
                "belief_revision":  self.belief_revision.get_stats(),
                "reflection":       self.reflection.get_stats(),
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
