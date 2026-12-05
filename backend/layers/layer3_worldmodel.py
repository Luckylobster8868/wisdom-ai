"""SENTIENT AI v2 — Layer 3: World Model Planner"""
import time
from typing import Optional
from backend.config import cfg
from backend.models.schemas import Plan, Domain
from monitoring.logger import get_logger

logger = get_logger("sentient.planner")

DOMAIN_CONSTRAINTS = {
    Domain.WEBDEV:  ["Use semantic HTML5","CSS must be responsive","No inline styles",
                     "All images need alt attributes","No deprecated HTML tags",
                     "Include viewport meta tag","No var keyword in JS"],
    Domain.CODING:  ["State time complexity in Big-O","Handle edge cases",
                     "No bare except clauses","Add comments for complex logic",
                     "Validate function inputs"],
    Domain.SCIENCE: ["Distinguish fact from theory","State confidence level",
                     "No fabricated statistics","Acknowledge uncertainty"],
    Domain.MATH:    ["Show all steps","State assumptions","Check answer by substitution"],
    Domain.DATA:    ["Address missing values","Set random seeds","Use vectorized ops"],
    Domain.WRITING: ["Match requested tone","Clear structure","Avoid filler words"],
    Domain.GENERAL: ["Be factually accurate","Acknowledge uncertainty","Be concise"],
}

class WorldModelPlanner:
    def __init__(self, groq_client=None):
        from backend.providers.router import get_router
        self.groq = groq_client or get_router()

    # Word counts below this threshold skip the planner API call entirely
    _SIMPLE_THRESHOLD = 12

    def plan(self, message: str, domain: Domain = Domain.GENERAL) -> Plan:
        if not cfg.planner.enabled:
            return self._default(message, domain)
        # Skip the API call for short/conversational messages — saves rate limit budget
        # for the actual generation call that follows
        word_count = len(message.split())
        if word_count <= self._SIMPLE_THRESHOLD:
            return self._default(message, domain)
        try:
            return self._extract(message, domain)
        except Exception as e:
            logger.error(f"Planner failed: {e}")
            return self._default(message, domain)

    def build_generation_prompt(self, message, plan, context="", memories="") -> str:
        constraints = "\n".join(f"  {i+1}. {c}" for i,c in enumerate(plan.constraints[:8]))
        mem_block   = f"\nPAST KNOWLEDGE:\n{memories}" if memories.strip() else ""
        ctx_block   = f"\nCONTEXT:\n{context}" if context and context.strip() else ""
        return f"""You are SENTIENT AI — a reasoning assistant.

DOMAIN: {plan.domain.upper()}
GOAL: {plan.goal}
APPROACH: {plan.approach}
{mem_block}{ctx_block}

CONSTRAINTS your response must satisfy:
{constraints}

USER: {message}
RESPONSE:"""

    def _extract(self, message: str, domain: Domain) -> Plan:
        rules = DOMAIN_CONSTRAINTS.get(domain, DOMAIN_CONSTRAINTS[Domain.GENERAL])
        prompt = f"""Analyze this request and create a plan.
User request: "{message}"
Domain: {domain}

Respond ONLY with valid JSON:
{{
  "goal": "one sentence — what user wants",
  "constraints": ["specific constraint 1", "specific constraint 2"],
  "approach": "one sentence — best approach",
  "complexity": "simple|medium|complex",
  "needs_retrieval": true
}}"""
        raw = self.groq.generate_json(prompt, temperature=cfg.planner.plan_temperature)
        return self._merge(raw, domain)

    def _merge(self, raw: dict, domain: Domain) -> Plan:
        library = DOMAIN_CONSTRAINTS.get(domain, DOMAIN_CONSTRAINTS[Domain.GENERAL])
        constraints = list(library)
        for c in raw.get("constraints", []):
            if c and len(c) > 5 and c not in constraints:
                constraints.append(c)
        complexity = raw.get("complexity", "medium")
        if complexity not in ("simple","medium","complex"): complexity = "medium"
        return Plan(
            goal            = raw.get("goal", "Answer the user's question accurately."),
            constraints     = constraints,
            approach        = raw.get("approach", "Provide a clear, accurate response."),
            complexity      = complexity,
            needs_retrieval = raw.get("needs_retrieval", True),
            domain          = str(domain),
        )

    def _default(self, message: str, domain: Domain) -> Plan:
        return Plan(
            goal            = f"Answer accurately: {message[:200]}",
            constraints     = DOMAIN_CONSTRAINTS.get(domain, DOMAIN_CONSTRAINTS[Domain.GENERAL]),
            approach        = "Provide a clear, accurate, structured response.",
            complexity      = "medium",
            needs_retrieval = True,
            domain          = str(domain),
        )
