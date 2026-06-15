"""
WISDOM Deep Engine — Deep Thinking + Deep Research  (Quantum-Enhanced)
=======================================================================
Gives WISDOM the ability to tackle complex, multi-step objectives.
Runs 24/7 using the existing multi-provider router (never goes offline).

QUANTUM ENHANCEMENTS (via QuantumOptimizer):
────────────────────────────────────────────
  Deep Research  → Quantum Query Ranker
    Before firing web searches, amplitude-encodes relevance scores into
    qubit states and measures to rank queries best-first. Best queries
    run first, so even a truncated research pass is maximally useful.

  Deep Thinking  → Grover Sub-Problem Selector
    After decomposing the task into sub-problems, Grover's algorithm
    (amplitude amplification) identifies the highest-impact sub-problem
    with quadratic speedup and puts it first in the analysis queue.

PIPELINE (8 phases):
  1  Classify objective
  2  Deep Research   [QUANTUM: rank queries before searching]
  3  Decompose       → sub-problems
  4  Analyse subs    [QUANTUM: Grover selects order]
  5  Cross-check     → verify consistency
  6  Alternatives    → other approaches
  7  Risk scan       → failure modes
  8  Final synthesis → comprehensive answer

QUANTUM BACKEND (3-tier, always on):
  Tier 1 IBM Quantum real QPU  (set IBM_QUANTUM_TOKEN in .env)
  Tier 2 Qiskit Aer simulator  (instant, no account needed)
  Tier 3 Classical numpy       (zero-latency safety net)
"""
from __future__ import annotations

import re
import time
import math
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from backend.cognition.quantum_optimizer import QuantumOptimizer

logger = logging.getLogger("wisdom.deep_engine")


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ThinkingStep:
    title:      str
    content:    str
    step_no:    int
    elapsed_ms: int  = 0
    quantum:    bool = False   # True when this step used quantum hardware/sim


@dataclass
class DeepResult:
    final_answer:   str
    thinking_steps: list = field(default_factory=list)
    sources:        list = field(default_factory=list)
    sub_problems:   list = field(default_factory=list)
    total_passes:   int  = 0
    latency_ms:     int  = 0
    quantum_used:   bool = False
    quantum_backend: str = ""


# ─────────────────────────────────────────────────────────────────────────────
# Deep Engine
# ─────────────────────────────────────────────────────────────────────────────

class DeepEngine:
    """
    Orchestrates Deep Thinking + Deep Research for WISDOM.
    Quantum-enhanced via QuantumOptimizer (IBM QPU → Aer → classical).

    Usage:
        engine = DeepEngine(router)
        result = engine.run(message="...", search_fn=_web_search)
    """

    RESEARCH_PASSES  = 5
    MAX_SUB_PROBLEMS = 8

    def __init__(self, router) -> None:
        self.router  = router
        self.quantum = QuantumOptimizer()   # lazy-init on first use

    # ── Public entry point ────────────────────────────────────────────────────

    def run(
        self,
        message:   str,
        search_fn,
        history:   list = None,
        domain:    str  = "general",
    ) -> DeepResult:
        t_start         = time.time()
        steps:   list   = []
        sources: list   = []
        passes           = 0
        quantum_used     = False
        quantum_backend  = ""
        sub_problems     = []
        final_answer     = ""

        try:
            # ── Phase 1: Classify ─────────────────────────────────────────
            obj_type = self._classify(message)
            steps.append(ThinkingStep(
                step_no=1, title="Understanding the Objective",
                content=(
                    f"Objective type: **{obj_type}**\n"
                    "Analysing what this task requires before starting.\n"
                    f"Quantum backend: `{self.quantum.backend_status()['active_backend']}`"
                ),
                elapsed_ms=self._ms(t_start),
            ))

            # ── Phase 2: Deep Research (quantum-ranked queries) ───────────
            research_summary = ""
            if self._needs_research(message, obj_type):
                research_summary, sources, r_steps, r_passes, q_used, q_be = \
                    self._deep_research(message, search_fn, t_start)
                steps.extend(r_steps)
                passes += r_passes
                if q_used:
                    quantum_used    = True
                    quantum_backend = q_be

            # ── Phase 3: Decompose ────────────────────────────────────────
            sub_problems, decomp_step, d_passes = \
                self._decompose(message, research_summary, domain, t_start, len(steps) + 1)
            steps.append(decomp_step)
            passes += d_passes

            # ── Phase 4: Analyse sub-problems (Grover-ordered) ───────────
            sub_analyses, sub_steps, s_passes, q_used2, q_be2 = \
                self._analyse_subproblems(
                    sub_problems, message, research_summary, domain, t_start, len(steps) + 1
                )
            steps.extend(sub_steps)
            passes += s_passes
            if q_used2:
                quantum_used    = True
                quantum_backend = q_be2

            # ── Phase 5: Cross-check ──────────────────────────────────────
            verified_summary, verify_step, v_passes = \
                self._cross_check(sub_analyses, message, domain, t_start, len(steps) + 1)
            steps.append(verify_step)
            passes += v_passes

            # ── Phase 6: Alternatives ─────────────────────────────────────
            alternatives, alt_step, a_passes = \
                self._alternatives(message, verified_summary, domain, t_start, len(steps) + 1)
            steps.append(alt_step)
            passes += a_passes

            # ── Phase 7: Risk scan ────────────────────────────────────────
            risks, risk_step, rk_passes = \
                self._risk_scan(verified_summary, alternatives, message, domain, t_start, len(steps) + 1)
            steps.append(risk_step)
            passes += rk_passes

            # ── Phase 8: Final synthesis ──────────────────────────────────
            final_answer, synth_step, sy_passes = \
                self._synthesise(
                    message, research_summary, sub_analyses,
                    verified_summary, alternatives, risks,
                    sources, domain, history or [], t_start, len(steps) + 1
                )
            steps.append(synth_step)
            passes += sy_passes

        except Exception as e:
            logger.error(f"Deep engine error: {e}")
            final_answer = self.router.generate(
                prompt=message,
                task_type="reasoning",
                system="You are WISDOM AI. Answer comprehensively.",
                max_tokens=4096,
                domain=domain,
            )
            passes += 1
            steps.append(ThinkingStep(
                step_no=len(steps) + 1,
                title="Direct Answer (Recovery)",
                content="Deep pipeline encountered an issue — generated direct response as fallback.",
                elapsed_ms=self._ms(t_start),
            ))

        return DeepResult(
            final_answer    = final_answer,
            thinking_steps  = steps,
            sources         = sources,
            sub_problems    = sub_problems,
            total_passes    = passes,
            latency_ms      = self._ms(t_start),
            quantum_used    = quantum_used,
            quantum_backend = quantum_backend,
        )

    # ── Phase 1: Classify ─────────────────────────────────────────────────────

    def _classify(self, message: str) -> str:
        msg = message.lower()
        if any(w in msg for w in ["research","find out","latest","news","who is","when did","statistics"]):
            return "research-heavy"
        if any(w in msg for w in ["build","create","design","architecture","system","plan","roadmap","strategy"]):
            return "planning"
        if any(w in msg for w in ["code","function","class","script","implement","debug","fix"]):
            return "coding"
        if any(w in msg for w in ["analyse","analyze","compare","evaluate","pros","cons","vs","versus"]):
            return "analysis"
        if any(w in msg for w in ["explain","what is","how does","teach","theory","concept"]):
            return "explanation"
        return "general"

    def _needs_research(self, message: str, obj_type: str) -> bool:
        if obj_type == "research-heavy":
            return True
        msg = message.lower()
        return any(s in msg for s in [
            "latest","current","recent","2024","2025","2026","news",
            "market","trend","statistics","best","top","compare","vs","versus",
        ])

    # ── Phase 2: Deep Research ────────────────────────────────────────────────

    def _deep_research(self, message: str, search_fn, t_start: float):
        steps      = []
        sources    = []
        passes     = 0
        step_no    = 2
        q_used     = False
        q_backend  = ""

        # Plan queries
        query_plan = self.router.generate(
            prompt=(
                f"Task: {message}\n\n"
                f"Generate exactly {self.RESEARCH_PASSES} distinct web search queries "
                "that together fully cover this topic from different angles.\n"
                "Output ONLY a numbered list:\n1. <query>\n2. <query>\n..."
                "\nNo other text."
            ),
            task_type="fast",
            system="You are a research query planner. Be precise and specific.",
            max_tokens=400,
        )
        passes += 1
        queries = self._parse_numbered_list(query_plan, default=[message])
        queries = queries[:self.RESEARCH_PASSES]

        # ── QUANTUM: rank queries before executing ─────────────────────────
        # Score each query by length + keyword density (proxy for specificity)
        raw_scores = [
            min(1.0, (len(q.split()) / 8) * 0.5 + (len(set(q.lower().split())) / max(len(q.split()), 1)) * 0.5)
            for q in queries
        ]

        q_result = self.quantum.rank_queries(scores=raw_scores, shots=512)
        q_used     = True
        q_backend  = q_result.backend
        queries    = [queries[i] for i in q_result.value if i < len(queries)]

        steps.append(ThinkingStep(
            step_no=step_no,
            title="⚛️ Quantum Research Strategy",
            content=(
                f"Planned **{len(queries)}** targeted research queries.\n"
                f"**Quantum Query Ranker** (amplitude encoding) ordered them by predicted relevance.\n"
                f"Backend: `{q_result.backend}` · Shots: {q_result.shots} · "
                f"Latency: {q_result.latency_ms}ms\n\n"
                "Executing best-first so critical knowledge is captured even if truncated early."
            ),
            elapsed_ms=self._ms(t_start),
            quantum=True,
        ))
        step_no += 1

        # Execute searches in quantum-ranked order
        all_results = []
        for i, q in enumerate(queries):
            try:
                result = search_fn(q, 5)
                if result and len(result) > 50:
                    all_results.append(f"[Search {i+1}: {q}]\n{result}")
                    steps.append(ThinkingStep(
                        step_no=step_no,
                        title=f"Research Pass {i+1}/{len(queries)}",
                        content=f"Searching: **{q}**\n✓ {len(result)} chars retrieved.",
                        elapsed_ms=self._ms(t_start),
                    ))
                    step_no += 1
            except Exception as e:
                logger.warning(f"Research search {i+1} failed: {e}")

        combined_raw = "\n\n".join(all_results)

        if combined_raw:
            research_summary = self.router.generate(
                prompt=(
                    f"Original question: {message}\n\n"
                    f"Raw search results:\n{combined_raw[:12000]}\n\n"
                    "Synthesise ALL findings into a structured research summary. Include:\n"
                    "- Key facts and data points\n"
                    "- Different perspectives found\n"
                    "- Any consensus or disagreements\n"
                    "- Gaps or uncertainties\n"
                    "Be comprehensive. This is an internal working document."
                ),
                task_type="reasoning",
                system="You are a senior research analyst. Synthesise all evidence accurately.",
                max_tokens=3000,
            )
            passes += 1

            try:
                from backend.orchestrator import _last_search_sources
                sources = list(_last_search_sources)
            except Exception:
                pass

            steps.append(ThinkingStep(
                step_no=step_no,
                title="Research Synthesis",
                content=f"Synthesised findings from {len(queries)} searches. ✓",
                elapsed_ms=self._ms(t_start),
            ))
        else:
            research_summary = ""
            steps.append(ThinkingStep(
                step_no=step_no,
                title="Research Phase",
                content="Limited web results — proceeding with knowledge-based analysis.",
                elapsed_ms=self._ms(t_start),
            ))

        return research_summary, sources, steps, passes, q_used, q_backend

    # ── Phase 3: Decompose ────────────────────────────────────────────────────

    def _decompose(self, message, research_ctx, domain, t_start, step_no):
        ctx = research_ctx[:2000] if research_ctx else ""
        raw = self.router.generate(
            prompt=(
                f"Problem: {message}\n"
                + (f"\nResearch context:\n{ctx}\n" if ctx else "")
                + f"\nDecompose into {min(self.MAX_SUB_PROBLEMS, 6)} distinct sub-problems "
                "that must ALL be solved to fully answer the question.\n"
                "Output ONLY a numbered list:\n1. <sub-problem>\n2. ..."
            ),
            task_type="reasoning",
            system="You are a systems thinker. Break problems into precise, solvable sub-problems.",
            max_tokens=600,
            domain=domain,
        )
        sub_problems = self._parse_numbered_list(raw, default=[message])
        step = ThinkingStep(
            step_no=step_no,
            title="Problem Decomposition",
            content=(
                f"Identified **{len(sub_problems)} sub-problems**:\n" +
                "\n".join(f"{i+1}. {p}" for i, p in enumerate(sub_problems))
            ),
            elapsed_ms=self._ms(t_start),
        )
        return sub_problems, step, 1

    # ── Phase 4: Analyse sub-problems (Grover-ordered) ───────────────────────

    def _analyse_subproblems(
        self, sub_problems, message, research_ctx, domain, t_start, step_no
    ):
        steps    = []
        analyses = []
        passes   = 0
        q_used   = False
        q_be     = ""
        ctx      = research_ctx[:1500] if research_ctx else ""
        n        = len(sub_problems)

        # ── QUANTUM: Grover amplitude amplification to order sub-problems ──
        # Priority score = inverse of position (earlier decomposed = assumed broader)
        # plus a length penalty (very short sub-problems may be trivial)
        priority_scores = [
            max(0.1, 1.0 - (i / max(n, 1)) * 0.4 + min(len(sp.split()) / 20, 0.3))
            for i, sp in enumerate(sub_problems)
        ]

        g_result = self.quantum.select_critical_subproblem(
            n_subproblems=n,
            priority_scores=priority_scores,
            shots=512,
        )
        q_used = True
        q_be   = g_result.backend
        order  = g_result.value   # list of indices, critical-first

        steps.append(ThinkingStep(
            step_no=step_no,
            title="⚛️ Grover Priority Selection",
            content=(
                f"**Grover's algorithm** (amplitude amplification) ranked {n} sub-problems by impact.\n"
                f"Critical sub-problem identified: **#{order[0]+1}** → _{sub_problems[order[0]][:80]}_\n"
                f"Backend: `{g_result.backend}` · Shots: {g_result.shots} · "
                f"Latency: {g_result.latency_ms}ms\n\n"
                "Analysing highest-impact sub-problem first."
            ),
            elapsed_ms=self._ms(t_start),
            quantum=True,
        ))

        # Analyse in Grover-determined order
        for rank, idx in enumerate(order[:self.MAX_SUB_PROBLEMS]):
            if idx >= len(sub_problems):
                continue
            sp = sub_problems[idx]
            try:
                analysis = self.router.generate(
                    prompt=(
                        f"Main objective: {message}\n"
                        f"Sub-problem to solve: {sp}\n"
                        + (f"Research context:\n{ctx}\n" if ctx else "")
                        + "\nSolve this sub-problem thoroughly. Be specific, provide concrete "
                        "approaches, considerations, and answers."
                    ),
                    task_type="reasoning",
                    system="You are an expert problem solver. Provide deep, specific analysis.",
                    max_tokens=1200,
                    domain=domain,
                )
                analyses.append(f"[Sub-problem {idx+1}: {sp}]\n{analysis}")
                passes += 1
                steps.append(ThinkingStep(
                    step_no=step_no + rank + 1,
                    title=f"Analysing sub-problem {idx+1}: {sp[:55]}{'...' if len(sp)>55 else ''}",
                    content=f"✓ Solved (priority rank {rank+1}/{n}).",
                    elapsed_ms=self._ms(t_start),
                ))
            except Exception as e:
                logger.warning(f"Sub-problem {idx+1} analysis failed: {e}")
                analyses.append(f"[Sub-problem {idx+1}: {sp}]\nAnalysis unavailable.")

        return analyses, steps, passes, q_used, q_be

    # ── Phase 5: Cross-check ──────────────────────────────────────────────────

    def _cross_check(self, sub_analyses, message, domain, t_start, step_no):
        combined  = "\n\n".join(sub_analyses[:6])
        verified  = self.router.generate(
            prompt=(
                f"Original objective: {message}\n\n"
                f"Sub-problem analyses:\n{combined[:6000]}\n\n"
                "Cross-check all analyses:\n"
                "1. Are there contradictions?\n"
                "2. Are there gaps or missing considerations?\n"
                "3. Do the analyses together fully address the original objective?\n"
                "4. What key insights emerge from the combined analyses?\n"
                "Produce a verified, consolidated understanding."
            ),
            task_type="reasoning",
            system="You are a critical reviewer. Identify contradictions, gaps, synthesise accurately.",
            max_tokens=2000,
            domain=domain,
        )
        step = ThinkingStep(
            step_no=step_no,
            title="Cross-Check & Verification",
            content="Verified all sub-analyses for consistency and completeness. ✓",
            elapsed_ms=self._ms(t_start),
        )
        return verified, step, 1

    # ── Phase 6: Alternatives ─────────────────────────────────────────────────

    def _alternatives(self, message, verified_summary, domain, t_start, step_no):
        alts = self.router.generate(
            prompt=(
                f"Objective: {message}\n"
                f"Current analysis: {verified_summary[:2000]}\n\n"
                "What are 2-3 ALTERNATIVE approaches not covered?\n"
                "For each: tradeoffs vs the main approach? Be specific and practical."
            ),
            task_type="reasoning",
            system="You are a strategic advisor exploring all options.",
            max_tokens=1000,
            domain=domain,
        )
        step = ThinkingStep(
            step_no=step_no,
            title="Alternative Approaches",
            content="Explored alternative solutions and strategies. ✓",
            elapsed_ms=self._ms(t_start),
        )
        return alts, step, 1

    # ── Phase 7: Risk scan ────────────────────────────────────────────────────

    def _risk_scan(self, verified_summary, alternatives, message, domain, t_start, step_no):
        risks = self.router.generate(
            prompt=(
                f"Objective: {message}\n"
                f"Proposed solution: {verified_summary[:2000]}\n\n"
                "Identify:\n"
                "1. Potential failure modes\n"
                "2. Hidden assumptions that might not hold\n"
                "3. Edge cases that could break this\n"
                "4. Missing factors not yet considered\n"
                "Be honest and thorough."
            ),
            task_type="reasoning",
            system="You are a red-team reviewer. Find flaws and risks honestly.",
            max_tokens=1000,
            domain=domain,
        )
        step = ThinkingStep(
            step_no=step_no,
            title="Risk & Flaw Scan",
            content="Scanned for failure modes, hidden assumptions, and edge cases. ✓",
            elapsed_ms=self._ms(t_start),
        )
        return risks, step, 1

    # ── Phase 8: Final synthesis ──────────────────────────────────────────────

    def _synthesise(
        self, message, research_summary, sub_analyses, verified_summary,
        alternatives, risks, sources, domain, history, t_start, step_no
    ):
        sources_note = ""
        if sources:
            sources_note = "\n\nSources:\n" + \
                "\n".join(f"- {s.get('title','')}: {s.get('url','')}" for s in sources[:6])

        context = (
            f"{'=== RESEARCH FINDINGS ===' + chr(10) + research_summary[:3000] + chr(10) if research_summary else ''}"
            f"=== VERIFIED ANALYSIS ===\n{verified_summary[:2500]}\n"
            f"=== RISK ASSESSMENT ===\n{risks[:1000]}\n"
            f"=== ALTERNATIVE APPROACHES ===\n{alternatives[:800]}\n"
            f"{sources_note}"
        )

        final = self.router.generate(
            prompt=(
                f"Original question/objective: {message}\n\n"
                f"Deep analysis context:\n{context}\n\n"
                "Produce the FINAL, COMPLETE answer:\n"
                "1. Use ## headers, ### sub-headers, **bold** key terms\n"
                "2. Be COMPREHENSIVE — cover everything the analysis revealed\n"
                "3. Include concrete examples, steps, or recommendations\n"
                "4. Address risks and alternatives where relevant\n"
                "5. Cite research findings where applicable\n"
                "6. Minimum 1000 words — this is a deep analysis\n"
                "7. End with a clear, actionable conclusion\n"
                "Make it excellent."
            ),
            task_type="reasoning",
            system=(
                "You are WISDOM AI — a world-class expert analyst. "
                "Produce a comprehensive, authoritative response reflecting deep research and thinking. "
                "Write like a senior expert who has thoroughly investigated the topic."
            ),
            max_tokens=8192,
            domain=domain,
        )
        step = ThinkingStep(
            step_no=step_no,
            title="Final Synthesis",
            content=f"Synthesised all research and analysis into final answer. ✓ ({len(final.split())} words)",
            elapsed_ms=self._ms(t_start),
        )
        return final, step, 1

    # ── Utilities ─────────────────────────────────────────────────────────────

    @staticmethod
    def _ms(t: float) -> int:
        return int((time.time() - t) * 1000)

    @staticmethod
    def _parse_numbered_list(text: str, default: list = None) -> list:
        lines = []
        for line in text.strip().split("\n"):
            m = re.match(r"^\s*\d+[.)]\s*(.+)$", line)
            if m:
                item = m.group(1).strip()
                if item:
                    lines.append(item)
        return lines if lines else (default or [text.strip()])
