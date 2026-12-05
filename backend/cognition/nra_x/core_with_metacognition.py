"""
NRA-X with metacognition (Stage 6) — composes Stage 4's `WorldModel`
with a `ConfidenceEstimator`, adding one new capability the project's
plan explicitly asks for: the system can say "I don't know" (abstain)
rather than emit a possibly-wrong prediction, when confidence falls
below `abstain_threshold`. Composition, not modification — WorldModel
itself is untouched, so Stage 4's own validated results still hold.
"""
from collections import deque
from typing import Any

import numpy as np

from .metacognition import ConfidenceEstimator
from .representation import ResonanceEncoder
from .world_model import WorldModel


class NRAXCoreWithMetacognition:
    def __init__(
        self,
        window_size: int = 32,
        fs: float = 50.0,
        n_bands: int = 4,
        include_last_k: int = 2,
        learning_rate: float = 0.1,
        max_regimes: int = 8,
        new_regime_threshold: float = 0.5,
        centroid_alpha: float = 0.02,
        novelty_ema_alpha: float = 0.2,
        min_novel_samples: int = 20,
        distance_scale: float | None = None,
        min_samples_for_confidence: int = 10,
        epistemic_abstain_threshold: float = 0.3,
        aleatoric_abstain_threshold: float = 0.3,
    ) -> None:
        self.encoder = ResonanceEncoder(window_size, fs, n_bands, include_last_k)
        self.window_size = window_size
        self._buffer: deque[float] = deque(maxlen=window_size)
        self.world_model = WorldModel(
            dim=self.encoder.output_dim,
            signature_dim=n_bands,
            max_regimes=max_regimes,
            new_regime_threshold=new_regime_threshold,
            centroid_alpha=centroid_alpha,
            learning_rate=learning_rate,
            novelty_ema_alpha=novelty_ema_alpha,
            min_novel_samples=min_novel_samples,
        )
        # distance_scale ties epistemic decay to new_regime_threshold by
        # default, so "right at the boundary of counting as a new
        # regime" reads as ~37% (1/e) familiarity — a principled default
        # derived from an already-meaningful quantity, not an arbitrary
        # extra knob.
        self.confidence = ConfidenceEstimator(
            distance_scale=new_regime_threshold if distance_scale is None else distance_scale,
            min_samples_for_confidence=min_samples_for_confidence,
        )
        self.epistemic_abstain_threshold = epistemic_abstain_threshold
        self.aleatoric_abstain_threshold = aleatoric_abstain_threshold
        self.step_count = 0

    @property
    def is_ready(self) -> bool:
        return len(self._buffer) == self.window_size

    def _current_window(self) -> np.ndarray:
        return np.array(self._buffer, dtype=np.float64)

    def step(self, observation: float) -> dict[str, Any]:
        pred = None
        error = None
        regime_id = None
        epistemic = None
        aleatoric = None
        abstained = False

        if self.is_ready:
            z = self.encoder.encode(self._current_window())
            pred, regime_id, distance, _is_new, should_update = self.world_model.predict(z)
            n_seen = self.world_model.predictors[regime_id].n_updates
            epistemic = self.confidence.epistemic_confidence(distance, n_seen)
            aleatoric = self.confidence.aleatoric_confidence(regime_id)
            # Reported confidence is aleatoric alone — diagnosed
            # empirically to be the signal that actually calibrates
            # (see ConfidenceEstimator.should_abstain's docstring for
            # the measurements). Epistemic stays available in the
            # returned dict for inspection but isn't blended in.
            abstained = self.confidence.should_abstain(
                distance, n_seen, regime_id,
                epistemic_threshold=self.epistemic_abstain_threshold,
                aleatoric_threshold=self.aleatoric_abstain_threshold,
            )

            error = observation - pred
            if should_update:
                self.world_model.update(z, regime_id, error)
                self.confidence.update_aleatoric(regime_id, error)

        self._buffer.append(observation)
        self.step_count += 1

        return {
            "step": self.step_count,
            "prediction": pred,
            "error": error,
            "regime_id": regime_id,
            "epistemic_confidence": epistemic,
            "aleatoric_confidence": aleatoric,
            "confidence": aleatoric,
            "abstained": abstained,
            "n_regimes": self.world_model.n_regimes,
        }
