"""SENTIENT AI v2 — Layer 5: Context-Dependent Gating"""
import re, math
from dataclasses import dataclass
from backend.models.schemas import Domain
from monitoring.logger import get_logger

logger = get_logger("sentient.gating")

# Quantum VQC classifier — lazy import
_quantum = None
def _get_quantum():
    global _quantum
    if _quantum is None:
        try:
            from backend.cognition.quantum_optimizer import QuantumOptimizer
            _quantum = QuantumOptimizer()
        except Exception:
            pass
    return _quantum

SIGNALS = {
    Domain.WEBDEV:  {"kw":["html","css","javascript","react","frontend","api","dom","tailwind","bootstrap","responsive","flexbox","cors","nginx","website"],"temp":0.6,"retrieval":"hybrid","verify":"high"},
    Domain.CODING:  {"kw":["python","algorithm","function","class","recursion","sort","complexity","big-o","debug","refactor","code","implement"],"temp":0.4,"retrieval":"hybrid","verify":"high"},
    Domain.SCIENCE: {"kw":["physics","chemistry","biology","quantum","machine learning","neural network","research","experiment","hypothesis"],"temp":0.3,"retrieval":"graph","verify":"high"},
    Domain.MATH:    {"kw":["solve","prove","calculate","derivative","integral","matrix","equation","algebra","calculus","theorem"],"temp":0.2,"retrieval":"dense","verify":"high"},
    Domain.DATA:    {"kw":["pandas","numpy","sklearn","dataframe","dataset","feature","accuracy","regression","classification"],"temp":0.4,"retrieval":"hybrid","verify":"high"},
    Domain.WRITING: {"kw":["write","draft","essay","article","blog","email","paragraph","grammar","tone","story"],"temp":0.8,"retrieval":"dense","verify":"medium"},
    Domain.GENERAL: {"kw":[],"temp":0.7,"retrieval":"dense","verify":"medium"},
}

@dataclass
class GateDecision:
    domain: Domain; confidence: float; adapter_id: str
    generation_temp: float; retrieval_strategy: str
    verification_strict: str; fallback_domain: Domain

class ContextGate:
    def decide(self, message: str, user_domain: Domain = Domain.GENERAL,
               user_specified: bool = False) -> GateDecision:
        if user_specified and user_domain != Domain.GENERAL:
            return self._build(user_domain, 0.95)
        domain, conf = self._detect(message)
        if conf < 0.2 and user_domain != Domain.GENERAL:
            return self._build(user_domain, 0.60)
        return self._build(domain, conf)

    def _detect(self, message: str):
        ml = message.lower()
        scores = {}
        for domain, sig in SIGNALS.items():
            if domain == Domain.GENERAL: continue
            score = sum(1.0 for kw in sig["kw"] if kw in ml)
            scores[domain] = score
        if not scores or max(scores.values()) == 0:
            return Domain.GENERAL, 0.0
        best  = max(scores, key=lambda d: scores[d])
        total = sum(scores.values()) + 0.001
        conf  = min(scores[best] / total, 0.99)

        # ── Quantum VQC tie-breaker ─────────────────────────────────────
        # When two domains are close in score (conf < 0.5), ask the VQC
        # for a second opinion. Its entanglement captures cross-domain
        # signals that simple keyword counting misses.
        if conf < 0.50:
            qopt = _get_quantum()
            if qopt:
                try:
                    r = qopt.classify_domain(message, shots=256)
                    if r.value and r.value[0]["domain"] != "general":
                        q_domain = r.value[0]["domain"]
                        q_score  = r.value[0]["score"]
                        if q_score > 0.40:
                            # Map string back to Domain enum
                            domain_map = {
                                "webdev": Domain.WEBDEV, "coding":  Domain.CODING,
                                "science":Domain.SCIENCE,"math":    Domain.MATH,
                                "writing":Domain.WRITING,"data":    Domain.DATA,
                                "general":Domain.GENERAL,
                            }
                            vqc_domain = domain_map.get(q_domain, Domain.GENERAL)
                            # Blend: keep keyword best unless VQC strongly disagrees
                            if vqc_domain != best and q_score > conf + 0.15:
                                logger.debug(
                                    f"VQC override: {best}→{vqc_domain} "
                                    f"(kw_conf={conf:.2f}, vqc={q_score:.2f})"
                                )
                                return vqc_domain, min(q_score, 0.85)
                except Exception:
                    pass   # never crash gating — fall through to keyword result

        return best, conf

    def _build(self, domain: Domain, conf: float) -> GateDecision:
        sig = SIGNALS.get(domain, SIGNALS[Domain.GENERAL])
        return GateDecision(
            domain=domain, confidence=conf,
            adapter_id=f"adapter-{domain}-latest",
            generation_temp=sig["temp"],
            retrieval_strategy=sig["retrieval"],
            verification_strict=sig["verify"],
            fallback_domain=Domain.GENERAL,
        )
