"""
Stage 6 — metacognition: confidence and uncertainty as computed data,
not a prompted claim ("think about your limitations" is explicitly not
this — see the project's own plan).

Built directly on Stage 4's WorldModel rather than a separate demo:
distance to the nearest known regime centroid is a genuine EPISTEMIC
uncertainty signal ("have I seen something like this before?"), and
each regime's own running prediction-error variance is a genuine
ALEATORIC uncertainty signal ("even when I have seen this regime, how
noisy is the outcome?"). These are kept SEPARATE rather than collapsed
into one opaque number, because they call for different responses: an
unfamiliar input should raise epistemic doubt (gather more data, or
abstain); a familiar-but-inherently-noisy input should show low
aleatoric confidence without that being mistaken for "doesn't know
this regime" — a wide error bar on a well-understood noisy process is
correct, not a failure of knowledge.
"""
import numpy as np


class ConfidenceEstimator:
    def __init__(
        self,
        distance_scale: float = 1.0,
        min_samples_for_confidence: int = 10,
        error_ema_alpha: float = 0.05,
    ) -> None:
        self.distance_scale = distance_scale
        self.min_samples_for_confidence = min_samples_for_confidence
        self.error_ema_alpha = error_ema_alpha
        self._error_ema: dict[int, float] = {}

    def epistemic_confidence(self, distance: float, n_samples_seen: int) -> float:
        """
        High when the input is close to a known regime centroid AND
        that regime's predictor has seen enough data to be trusted.
        Both factors matter independently: a brand-new regime (distance
        near 0 to itself, since it was just created FROM this sample)
        still shouldn't be trusted yet if n_samples_seen is tiny.
        """
        familiarity = float(np.exp(-distance / self.distance_scale))
        sufficiency = min(1.0, n_samples_seen / self.min_samples_for_confidence)
        return familiarity * sufficiency

    def update_aleatoric(self, regime_id: int, error: float) -> None:
        prev = self._error_ema.get(regime_id, 1.0)
        self._error_ema[regime_id] = (1 - self.error_ema_alpha) * prev + self.error_ema_alpha * error**2

    def aleatoric_confidence(self, regime_id: int) -> float:
        variance = self._error_ema.get(regime_id, 1.0)
        return 1.0 / (1.0 + variance)

    def overall_confidence(self, distance: float, n_samples_seen: int, regime_id: int) -> float:
        return self.epistemic_confidence(distance, n_samples_seen) * self.aleatoric_confidence(regime_id)

    def should_abstain(
        self,
        distance: float,
        n_samples_seen: int,
        regime_id: int,
        epistemic_threshold: float = 0.3,
        aleatoric_threshold: float = 0.3,
    ) -> bool:
        """
        Abstain if EITHER signal independently says not to trust this
        prediction — an OR-gate over two separate reasons, not a single
        multiplied score. Diagnosed empirically (see
        experiments/run_metacognition_v0.py session notes): epistemic
        confidence correlates ~0 with per-step error IN-distribution
        (correlation 0.08 measured) — it's a coarse, mostly-binary
        "have I ever seen anything like this" signal, useful for
        flagging genuine novelty (measured 0.84 familiar vs 0.41 novel)
        but not for ranking difficulty among familiar inputs. Aleatoric
        confidence correlates strongly with error (-0.42 measured) and
        calibrates cleanly on its own (verified: perfectly monotonic
        5-bucket reliability curve). Multiplying them into one number
        for both jobs let epistemic's in-distribution noise scramble
        aleatoric's otherwise-clean ranking — this method keeps them
        doing only the job each is actually good at.
        """
        epistemic = self.epistemic_confidence(distance, n_samples_seen)
        aleatoric = self.aleatoric_confidence(regime_id)
        return epistemic < epistemic_threshold or aleatoric < aleatoric_threshold
