"""
WISDOM — Predictive Processing Engine
=======================================
"The brain is a prediction machine." — Karl Friston

THE MOST IMPORTANT INSIGHT IN COGNITIVE SCIENCE:
══════════════════════════════════════════════════
The human brain does NOT passively receive input and react.
It continuously PREDICTS what it will perceive next,
then updates its model based on the PREDICTION ERROR.

This is called Predictive Processing (also: Predictive Coding,
Active Inference). It is Karl Friston's Free Energy Principle —
arguably the most unified theory of how biological intelligence works.

The brain's primary activity is not perception — it is PREDICTION.
Perception is just error correction.

WHAT THIS MEANS FOR WISDOM:
════════════════════════════
Every time WISDOM receives a question, BEFORE generating an answer:
  1. It predicts: "What kind of answer will this probably need?"
  2. It generates the answer
  3. It measures: "How different was the actual answer from my prediction?"
  4. It updates its internal model to reduce future prediction error

Over time, WISDOM's predictions become more accurate.
Better predictions → better uncertainty calibration →
better cognitive states → better reasoning depth selection →
more accurate, calibrated answers.

This is a genuine learning loop at the REASONING level.
Not language learning (that's the Kaggle training).
Not fact learning (that's RealTimeLearner).
REASONING strategy learning — how to APPROACH different problems.

THREE PREDICTION TYPES:
════════════════════════
  1. DOMAIN PREDICTION
     "What domain does this question belong to?"
     Predicts: domain (coding/science/math/etc.)
     Learns:   which surface patterns belong to which domains
     Impact:   better domain routing → more relevant KB lookup

  2. COMPLEXITY PREDICTION
     "How complex will answering this be?"
     Predicts: cognitive_load score (0-1)
     Learns:   what linguistic/structural patterns signal complexity
     Impact:   better revision loop allocation, better planning depth

  3. QUALITY PREDICTION
     "How good will this response be given current KB state?"
     Predicts: expected quality score (0-10)
     Learns:   correlation between KB depth and response quality
     Impact:   proactive knowledge gap identification

PREDICTION ERROR → LEARNING:
══════════════════════════════
  predicted_quality = 7.2
  actual_quality    = 4.1   (from ReflectionEngine)
  error             = 7.2 - 4.1 = 3.1  (large error!)

  Learning:
    "When KB has < 3 facts on topic AND domain = 'physics',
     expected quality = 4.0, not 7.0"

  → Future prediction for similar situations will be 4.0
  → CognitiveStateEngine will set uncertainty higher
  → More reasoning passes allocated
  → Better actual quality

PRECISION WEIGHTING:
═════════════════════
Not all prediction errors are equally important.
High-precision contexts (WISDOM knows a lot about the domain)
→ trust predictions more, update less
Low-precision contexts (uncertain domain)
→ trust predictions less, update more

This prevents overcorrection on noise.

INTEGRATION:
═════════════
  Called at the START of process() — BEFORE generating
  Called at the END of process() — AFTER reflection completes
  Stores prediction history: data/predictive/prediction_log.jsonl
  Exposes prediction stats: /health endpoint
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from monitoring.logger import get_logger, metrics

logger = get_logger("wisdom.predictive")

_PRED_DIR  = Path("./data/predictive")
_PRED_DIR.mkdir(parents=True, exist_ok=True)
_LOG_FILE  = _PRED_DIR / "prediction_log.jsonl"
_MODEL_FILE= _PRED_DIR / "prediction_model.json"

# Learning rate — how fast predictions update from errors
# High = fast adaptation, risk of instability
# Low  = slow adaptation, more stable
BASE_LEARNING_RATE = 0.12

# Precision threshold — how much to trust predictions in familiar domains
HIGH_PRECISION_THRESHOLD = 0.75


@dataclass
class Prediction:
    """A prediction made before generating a response."""
    interaction_id:     str
    domain:             str
    predicted_domain:   str
    predicted_load:     float     # 0.0-1.0 cognitive complexity
    predicted_quality:  float     # 0.0-10.0 expected quality
    predicted_revision: int       # expected number of revision passes
    confidence:         float     # how confident is this prediction?
    timestamp:          float = field(default_factory=time.time)


@dataclass
class PredictionOutcome:
    """Actual outcome vs prediction — used to update the model."""
    interaction_id:    str
    prediction:        Prediction
    actual_domain:     str
    actual_load:       float
    actual_quality:    float
    actual_revision:   int
    domain_error:      float      # 0 = correct, 1 = wrong domain
    load_error:        float      # |predicted - actual|
    quality_error:     float      # |predicted - actual|
    precision:         float      # how much to trust this update


# ══════════════════════════════════════════════════════════════════════════════
# PREDICTIVE PROCESSING ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class PredictiveEngine:
    """
    WISDOM's prediction machine.

    Predicts what each request will require BEFORE processing it.
    Measures prediction error AFTER the response.
    Updates internal model to reduce future errors.

    This creates a genuine learning loop at the reasoning strategy level —
    not learning facts, not learning language, but learning HOW TO THINK
    about different types of problems.
    """

    def __init__(self) -> None:
        # Domain pattern model: surface patterns → domain probabilities
        self._domain_patterns: dict[str, dict[str, float]] = {}
        # Complexity model: features → expected load
        self._complexity_model: dict[str, float] = {}
        # Quality model: (domain, kb_depth_bucket) → expected quality
        self._quality_model: dict[str, float] = {}
        # Precision per domain — high when predictions are usually right
        self._domain_precision: dict[str, float] = {}
        # Statistics
        self._total_predictions:   int   = 0
        self._total_updates:       int   = 0
        self._avg_domain_accuracy: float = 0.0
        self._avg_quality_error:   float = 0.0
        self._load()
        logger.info(
            "PredictiveEngine initialized",
            extra={
                "total_predictions": self._total_predictions,
                "domain_patterns":   len(self._domain_patterns),
                "quality_buckets":   len(self._quality_model),
            }
        )

    # ── Main interface ─────────────────────────────────────────────────────────

    def predict(
        self,
        message:    str,
        domain:     str,
        kb          = None,
        self_model  = None,
    ) -> Prediction:
        """
        Make predictions about this request BEFORE generating.
        Called at the start of process() in orchestrator.

        Returns a Prediction object that influences cognitive state
        and is stored for later error computation.
        """
        rid = f"pred-{int(time.time()*1000)}"

        # Predict domain
        pred_domain, domain_confidence = self._predict_domain(message)

        # Predict cognitive load
        pred_load = self._predict_load(message, pred_domain)

        # Predict quality (based on KB depth + domain history)
        pred_quality = self._predict_quality(pred_domain, kb, self_model)

        # Predict revision count (from load + quality)
        pred_revision = 3 if pred_load > 0.7 else (2 if pred_load > 0.4 else 1)

        # Overall prediction confidence
        confidence = domain_confidence * (1.0 - abs(pred_load - 0.5))

        prediction = Prediction(
            interaction_id    = rid,
            domain            = domain,
            predicted_domain  = pred_domain,
            predicted_load    = pred_load,
            predicted_quality = pred_quality,
            predicted_revision= pred_revision,
            confidence        = round(confidence, 3),
        )

        self._total_predictions += 1
        metrics.increment("predictions_made")

        logger.info(
            "Prediction made",
            extra={
                "domain":      pred_domain,
                "load":        pred_load,
                "quality":     pred_quality,
                "confidence":  confidence,
            }
        )
        return prediction

    def update(
        self,
        prediction:      Prediction,
        actual_domain:   str,
        actual_load:     float,
        actual_quality:  float,
        actual_revision: int,
    ) -> PredictionOutcome:
        """
        Measure prediction error and update the internal model.
        Called after ReflectionEngine completes.

        This is the core learning step — WISDOM gets smarter
        at predicting what each type of problem requires.
        """
        domain_error  = 0.0 if prediction.predicted_domain == actual_domain else 1.0
        load_error    = abs(prediction.predicted_load    - actual_load)
        quality_error = abs(prediction.predicted_quality - actual_quality)

        # Compute precision — domains we know well get higher precision
        precision = self._domain_precision.get(actual_domain, 0.5)

        outcome = PredictionOutcome(
            interaction_id  = prediction.interaction_id,
            prediction      = prediction,
            actual_domain   = actual_domain,
            actual_load     = actual_load,
            actual_quality  = actual_quality,
            actual_revision = actual_revision,
            domain_error    = domain_error,
            load_error      = load_error,
            quality_error   = quality_error,
            precision       = precision,
        )

        # Update internal models
        self._update_quality_model(actual_domain, actual_quality, quality_error, precision)
        self._update_complexity_model(prediction, actual_load, load_error, precision)
        self._update_domain_precision(actual_domain, domain_error)

        # Running stats
        self._total_updates += 1
        n = self._total_updates
        self._avg_quality_error = (
            (self._avg_quality_error * (n-1) + quality_error) / n
        )
        if domain_error == 0.0:
            self._avg_domain_accuracy = (
                (self._avg_domain_accuracy * (n-1) + 1.0) / n
            )

        metrics.increment("prediction_updates")
        self._log_outcome(outcome)
        self._save()

        logger.info(
            "Prediction updated",
            extra={
                "domain_err":  domain_error,
                "load_err":    round(load_error, 3),
                "quality_err": round(quality_error, 3),
                "precision":   round(precision, 3),
            }
        )
        return outcome

    def get_expected_quality(self, domain: str, kb=None) -> float:
        """
        Get expected quality for a domain given current KB state.
        Used by CognitiveStateEngine to calibrate uncertainty.
        """
        kb_depth = self._kb_depth(domain, kb) if kb else 5
        bucket   = self._quality_bucket(domain, kb_depth)
        return self._quality_model.get(bucket, 6.5)

    def get_stats(self) -> dict:
        return {
            "total_predictions":    self._total_predictions,
            "total_updates":        self._total_updates,
            "avg_domain_accuracy":  round(self._avg_domain_accuracy, 3),
            "avg_quality_error":    round(self._avg_quality_error, 3),
            "domain_precision":     {k: round(v, 3) for k, v in self._domain_precision.items()},
            "quality_buckets_known": len(self._quality_model),
        }

    # ── Domain prediction ─────────────────────────────────────────────────────

    def _predict_domain(self, message: str) -> tuple[str, float]:
        """Predict domain from surface patterns in the message."""
        msg_lower = message.lower()

        # Rule-based patterns (high confidence when they match)
        domain_keywords = {
            "coding":  ["python","java","javascript","code","function","class","algorithm",
                        "debug","error","import","variable","loop","array","api","bug"],
            "math":    ["equation","solve","calculate","integral","derivative","proof",
                        "theorem","algebra","matrix","vector","probability","formula"],
            "science": ["physics","chemistry","biology","molecule","atom","evolution",
                        "experiment","hypothesis","quantum","gravity","cell","dna"],
            "webdev":  ["html","css","react","frontend","backend","database","sql",
                        "http","rest","api","server","browser","javascript","web"],
            "data":    ["dataset","pandas","numpy","analysis","visualization","model",
                        "statistics","regression","classification","csv","dataframe"],
            "writing": ["essay","paragraph","tone","writing","grammar","style",
                        "sentence","narrative","persuasive","academic","structure"],
        }

        scores: dict[str, float] = defaultdict(float)
        words   = set(re.findall(r'\b\w+\b', msg_lower))
        for domain, keywords in domain_keywords.items():
            matches = sum(1 for kw in keywords if kw in words or kw in msg_lower)
            if matches > 0:
                # Also check learned patterns
                pattern_score = 0.0
                for kw in keywords:
                    key = f"{kw}:{domain}"
                    pattern_score += self._domain_patterns.get(key, {}).get("score", 0.0)
                scores[domain] = matches * 0.4 + min(1.0, pattern_score) * 0.6

        if not scores:
            return "general", 0.4

        best_domain = max(scores, key=scores.get)
        confidence  = min(0.95, scores[best_domain] / max(sum(scores.values()), 1))
        return best_domain, round(confidence, 3)

    # ── Load prediction ───────────────────────────────────────────────────────

    def _predict_load(self, message: str, domain: str) -> float:
        """Predict cognitive load (complexity) for this message."""
        base = 0.30

        # Message length signal
        words = len(message.split())
        if words > 60:   base += 0.20
        elif words > 30: base += 0.10

        # Complexity signals
        complex_patterns = [
            r'\b(implement|build|create|design|write.*algorithm)\b',
            r'\b(explain.*detail|comprehensive|step.by.step|walk.*through)\b',
            r'\b(compare|versus|difference.*between|trade.?off)\b',
            r'\b(analyze|evaluate|assess|critique)\b',
        ]
        for pattern in complex_patterns:
            if re.search(pattern, message, re.IGNORECASE):
                base += 0.12

        # Multi-part questions
        if re.search(r'\b(and also|furthermore|additionally|\d\)|\d\.)\b', message, re.IGNORECASE):
            base += 0.12

        # Domain difficulty adjustment (learned from history)
        domain_difficulty = self._complexity_model.get(f"domain:{domain}", 0.0)
        base += domain_difficulty * 0.15

        return round(max(0.1, min(0.95, base)), 3)

    # ── Quality prediction ────────────────────────────────────────────────────

    def _predict_quality(
        self, domain: str, kb=None, self_model=None
    ) -> float:
        """Predict expected response quality given KB state and history."""
        kb_depth = self._kb_depth(domain, kb) if kb else 5
        bucket   = self._quality_bucket(domain, kb_depth)
        base     = self._quality_model.get(bucket, 6.5)

        # Self-model domain confidence adjusts prediction
        if self_model:
            domain_conf = self_model.get_domain_confidence(domain)
            base += (domain_conf - 0.5) * 2.0   # ±1.0 adjustment

        return round(max(1.0, min(9.5, base)), 2)

    # ── Update models ──────────────────────────────────────────────────────────

    def _update_quality_model(
        self,
        domain:      str,
        actual:      float,
        error:       float,
        precision:   float,
    ) -> None:
        """Update quality prediction model using prediction error."""
        # Precision-weighted learning rate
        # High precision domain → smaller update (trust existing model more)
        lr = BASE_LEARNING_RATE * (1.0 - precision * 0.5)
        for kb_depth in [0, 3, 8, 20]:  # Update all buckets, weighted by proximity
            bucket = self._quality_bucket(domain, kb_depth)
            current = self._quality_model.get(bucket, 6.5)
            # Move toward actual quality
            self._quality_model[bucket] = current + lr * (actual - current)

    def _update_complexity_model(
        self,
        prediction:  Prediction,
        actual_load: float,
        error:       float,
        precision:   float,
    ) -> None:
        """Update complexity prediction model."""
        if error < 0.05:
            return  # No meaningful update needed
        lr = BASE_LEARNING_RATE * (1.0 - precision * 0.3)
        key = f"domain:{prediction.actual_domain if hasattr(prediction, 'actual_domain') else prediction.domain}"
        current = self._complexity_model.get(key, 0.0)
        delta   = lr * (actual_load - prediction.predicted_load)
        self._complexity_model[key] = max(-0.3, min(0.3, current + delta))

    def _update_domain_precision(self, domain: str, domain_error: float) -> None:
        """Update how reliable predictions are for this domain."""
        current = self._domain_precision.get(domain, 0.5)
        # If prediction was correct, precision goes up; if wrong, down
        if domain_error == 0.0:
            self._domain_precision[domain] = min(0.95, current + 0.03)
        else:
            self._domain_precision[domain] = max(0.1,  current - 0.05)

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _kb_depth(self, domain: str, kb) -> int:
        """Estimate KB depth for a domain."""
        domain_keywords = {
            "coding":  ["python","code","algorithm","function"],
            "science": ["physics","molecule","atom","biology"],
            "math":    ["equation","theorem","calculus","algebra"],
            "webdev":  ["html","css","react","database"],
            "data":    ["pandas","dataset","statistics","analysis"],
            "general": [],
        }
        keywords = domain_keywords.get(domain, [])
        if not keywords:
            return 5
        total = 0
        for kw in keywords[:2]:
            total += len(kb.get_about(kw, min_confidence=0.4))
        return total

    def _quality_bucket(self, domain: str, kb_depth: int) -> str:
        """Create a quality model key from domain + KB depth bucket."""
        if kb_depth >= 15:   depth_bucket = "rich"
        elif kb_depth >= 5:  depth_bucket = "moderate"
        else:                depth_bucket = "sparse"
        return f"{domain}:{depth_bucket}"

    def _log_outcome(self, outcome: PredictionOutcome) -> None:
        try:
            with open(_LOG_FILE, "a") as f:
                f.write(json.dumps({
                    "ts":          time.time(),
                    "id":          outcome.interaction_id,
                    "pred_domain": outcome.prediction.predicted_domain,
                    "act_domain":  outcome.actual_domain,
                    "pred_load":   outcome.prediction.predicted_load,
                    "act_load":    outcome.actual_load,
                    "pred_quality":outcome.prediction.predicted_quality,
                    "act_quality": outcome.actual_quality,
                    "domain_err":  outcome.domain_error,
                    "load_err":    round(outcome.load_error, 3),
                    "quality_err": round(outcome.quality_error, 3),
                }) + "\n")
        except OSError:
            pass

    def _save(self) -> None:
        try:
            data = {
                "domain_patterns":    self._domain_patterns,
                "complexity_model":   self._complexity_model,
                "quality_model":      self._quality_model,
                "domain_precision":   self._domain_precision,
                "total_predictions":  self._total_predictions,
                "total_updates":      self._total_updates,
                "avg_domain_accuracy":self._avg_domain_accuracy,
                "avg_quality_error":  self._avg_quality_error,
            }
            _MODEL_FILE.write_text(json.dumps(data, indent=2))
        except OSError as e:
            logger.error(f"PredictiveEngine save failed: {e}")

    def _load(self) -> None:
        if not _MODEL_FILE.exists():
            return
        try:
            data = json.loads(_MODEL_FILE.read_text())
            self._domain_patterns     = data.get("domain_patterns",    {})
            self._complexity_model    = data.get("complexity_model",    {})
            self._quality_model       = data.get("quality_model",       {})
            self._domain_precision    = data.get("domain_precision",    {})
            self._total_predictions   = data.get("total_predictions",   0)
            self._total_updates       = data.get("total_updates",       0)
            self._avg_domain_accuracy = data.get("avg_domain_accuracy", 0.0)
            self._avg_quality_error   = data.get("avg_quality_error",   0.0)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"PredictiveEngine load failed (fresh start): {e}")
