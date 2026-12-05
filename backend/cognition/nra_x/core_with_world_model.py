"""
NRA-X with a world model (Stage 4) — composes ResonanceEncoder (the
validated v0 representation) with WorldModel's per-regime predictors,
rather than modifying either. Deliberately does NOT reuse NRAXCore's
single shared predictor at all: the entire point of this stage is that
there is no single shared predictor whose weights get dragged between
regimes — each regime gets its own, managed by WorldModel.
"""
from collections import deque
from typing import Any

import numpy as np

from .representation import ResonanceEncoder
from .world_model import WorldModel


class NRAXCoreWithWorldModel:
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
    ) -> None:
        self.encoder = ResonanceEncoder(window_size, fs, n_bands, include_last_k)
        self.window_size = window_size
        self._buffer: deque[float] = deque(maxlen=window_size)
        self.world_model = WorldModel(
            dim=self.encoder.output_dim,
            signature_dim=n_bands,  # classify on phase-invariant band ratios only — see WorldModel docstring
            max_regimes=max_regimes,
            new_regime_threshold=new_regime_threshold,
            centroid_alpha=centroid_alpha,
            learning_rate=learning_rate,
            novelty_ema_alpha=novelty_ema_alpha,
            min_novel_samples=min_novel_samples,
        )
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
        regime_distance = None
        is_new_regime = False
        was_updated = False
        z = None

        if self.is_ready:
            z = self.encoder.encode(self._current_window())
            pred, regime_id, regime_distance, is_new_regime, should_update = self.world_model.predict(z)
            error = observation - pred
            if should_update:
                self.world_model.update(z, regime_id, error)
            was_updated = should_update

        self._buffer.append(observation)
        self.step_count += 1

        return {
            "step": self.step_count,
            "prediction": pred,
            "error": error,
            "regime_id": regime_id,
            "regime_distance": regime_distance,
            "is_new_regime": is_new_regime,
            "was_updated": was_updated,
            "n_regimes": self.world_model.n_regimes,
        }

    def get_state(self) -> dict[str, Any]:
        return {
            "step_count": self.step_count,
            "n_regimes": self.world_model.n_regimes,
            "regime_update_counts": [p.n_updates for p in self.world_model.predictors],
        }
