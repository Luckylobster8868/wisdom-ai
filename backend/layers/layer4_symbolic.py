"""SENTIENT AI v2 — Layer 4: Symbolic Verifier"""
import re, time
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional
from backend.config import cfg
from backend.models.schemas import VerificationResult, Domain, Plan
from monitoring.logger import get_logger, metrics

logger = get_logger("sentient.symbolic")

class Severity(str, Enum):
    LOW = "low"; MEDIUM = "medium"; HIGH = "high"

@dataclass
class Violation:
    rule: str; description: str; severity: Severity; location: str = ""
    def to_string(self): return f"[{self.severity.upper()}] {self.description}"

class SymbolicVerifier:
    DEDUCTIONS = {Severity.HIGH: 3, Severity.MEDIUM: 2, Severity.LOW: 1}

    def __init__(self):
        self.domain_checkers = {
            Domain.WEBDEV:  [self._check_deprecated_html, self._check_inline_styles,
                             self._check_missing_alt, self._check_missing_viewport,
                             self._check_js_var, self._check_dom_in_loop],
            Domain.CODING:  [self._check_nested_loops, self._check_bare_except,
                             self._check_magic_numbers, self._check_mutable_default],
            Domain.SCIENCE: [self._check_unsourced_stats, self._check_overconfident],
            Domain.MATH:    [self._check_skipped_steps],
            Domain.DATA:    [self._check_no_null_handling, self._check_row_loop],
            Domain.WRITING: [self._check_filler_words],
            Domain.GENERAL: [],
        }
        self.universal = [self._check_empty, self._check_truncated, self._check_refusal]

    def verify(self, response: str, domain: Domain, plan: Optional[Plan] = None,
               original_msg: str = "") -> VerificationResult:
        violations = []
        for checker in self.domain_checkers.get(domain, []):
            try: violations.extend(checker(response))
            except Exception: pass
        for checker in self.universal:
            try: violations.extend(checker(response))
            except Exception: pass
        score = max(0, 10 - sum(self.DEDUCTIONS.get(v.severity, 2) for v in violations))
        passes = score >= cfg.planner.min_verify_score
        if passes: metrics.increment("verifications_pass")
        else:      metrics.increment("verifications_fail")
        return VerificationResult(passes=passes, score=score,
                                  violations=[v.to_string() for v in violations], domain=str(domain))

    def build_revision_prompt(self, original_message, previous_response, violations, plan) -> str:
        vblock = "\n".join(f"  - {v}" for v in violations)
        return f"""Your previous response had these issues that must be fixed:
VIOLATIONS:
{vblock}

ORIGINAL REQUEST: {original_message}
PREVIOUS RESPONSE (DO NOT REPEAT): {previous_response[:1000]}

Fix ALL violations. Goal: {plan.goal}
YOUR CORRECTED RESPONSE:"""

    def _check_deprecated_html(self, r):
        v = []
        for tag, msg in [("<center>","Use CSS instead"),("<font>","Use CSS font properties"),
                         ("<marquee>","Use CSS animations"),("<frame>","Deprecated, use CSS")]:
            if tag in r.lower():
                v.append(Violation(f"deprecated-{tag[1:-1]}", f"Deprecated tag {tag}: {msg}", Severity.HIGH))
        return v

    def _check_inline_styles(self, r):
        n = len(re.findall(r'style\s*=\s*["\'][^"\']*["\']', r))
        return [Violation("inline-styles", f"{n} inline styles found. Use CSS classes.", Severity.MEDIUM)] if n > 3 else []

    def _check_missing_alt(self, r):
        imgs = len(re.findall(r'<img\b', r, re.I))
        alts = len(re.findall(r'\balt\s*=', r, re.I))
        return [Violation("missing-alt", f"{imgs-alts} images missing alt attribute.", Severity.HIGH)] if imgs > alts else []

    def _check_missing_viewport(self, r):
        if re.search(r'<html\b', r, re.I) and 'viewport' not in r.lower():
            return [Violation("missing-viewport", "Missing viewport meta tag for mobile.", Severity.HIGH)]
        return []

    def _check_js_var(self, r):
        n = len(re.findall(r'\bvar\s+\w+', r))
        return [Violation("js-var", f"{n} 'var' usages. Use const/let.", Severity.MEDIUM)] if n > 0 else []

    def _check_dom_in_loop(self, r):
        if re.search(r'(?:for|while)\s*\([^)]*\)\s*\{[^}]*(?:querySelector|getElementById)', r, re.DOTALL):
            return [Violation("dom-in-loop", "DOM query inside loop — O(n²). Cache outside loop.", Severity.HIGH)]
        return []

    def _check_nested_loops(self, r):
        if re.search(r'for\s+\w+\s+in\s+.+:\s*\n\s+(?:.*\n\s+)*\s*for\s+', r):
            return [Violation("nested-loops", "Nested loops detected — likely O(n²). Consider optimization.", Severity.MEDIUM)]
        return []

    def _check_bare_except(self, r):
        if re.search(r'except\s*:', r) or re.search(r'catch\s*\(\s*\)', r):
            return [Violation("bare-except", "Bare except/catch — catch specific exceptions.", Severity.HIGH)]
        return []

    def _check_magic_numbers(self, r):
        blocks = re.findall(r'```[\w]*\n(.*?)```', r, re.DOTALL)
        count  = sum(len(re.findall(r'\b[2-9]\d{2,}\b', b)) for b in blocks)
        return [Violation("magic-numbers", f"{count} magic numbers. Use named constants.", Severity.LOW)] if count > 3 else []

    def _check_mutable_default(self, r):
        if re.search(r'def\s+\w+\s*\([^)]*=\s*[\[\{]', r):
            return [Violation("mutable-default", "Mutable default argument (list/dict). Use None.", Severity.HIGH)]
        return []

    def _check_unsourced_stats(self, r):
        stats = re.findall(r'\d+\.?\d*\s*(?:%|percent)', r, re.I)
        sources = any(w in r.lower() for w in ["according to","study","research","source:"])
        return [Violation("unsourced-stats", f"{len(stats)} statistics with no source reference.", Severity.HIGH)] if len(stats) > 2 and not sources else []

    def _check_overconfident(self, r):
        found = re.findall(r'\b(always works|never fails|100%|certainly|definitely is)\b', r, re.I)
        return [Violation("overconfident", f"Overconfident claims: {', '.join(found[:2])}. Add qualifiers.", Severity.MEDIUM)] if found else []

    def _check_skipped_steps(self, r):
        found = re.findall(r'\b(obviously|clearly|trivially|it is easy to see)\b', r, re.I)
        return [Violation("skipped-steps", "Phrases like 'obviously' skip steps. Show all work.", Severity.MEDIUM)] if len(found) > 1 else []

    def _check_no_null_handling(self, r):
        if re.search(r'\bDataFrame\b|\bdf\[', r) and not re.search(r'dropna|fillna|isna|isnull', r):
            return [Violation("no-null-handling", "DataFrame used but no null handling found.", Severity.HIGH)]
        return []

    def _check_row_loop(self, r):
        if re.search(r'iterrows\(\)|itertuples\(\)', r):
            return [Violation("row-loop", "iterrows/itertuples is slow. Use vectorized pandas ops.", Severity.HIGH)]
        return []

    def _check_filler_words(self, r):
        n = len(re.findall(r'\b(very|quite|really|basically|literally|definitely|absolutely)\b', r, re.I))
        return [Violation("filler-words", f"{n} filler words. Be precise.", Severity.LOW)] if n > 5 else []

    def _check_empty(self, r):
        return [Violation("empty", "Response is empty.", Severity.HIGH)] if len(r.strip()) < 10 else []

    def _check_truncated(self, r):
        if r.rstrip().endswith(("...", " and", " but", " the")):
            return [Violation("truncated", "Response appears cut off.", Severity.HIGH)]
        return []

    def _check_refusal(self, r):
        for phrase in ["i cannot","i am unable","i'm unable","i don't have the ability"]:
            if phrase in r.lower() and len(r.split()) < 40:
                return [Violation("unjustified-refusal", "Short refusal without explanation.", Severity.MEDIUM)]
        return []
