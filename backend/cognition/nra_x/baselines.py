"""
Baseline: online linear predictor over raw lag values (no resonance
encoding). Uses the exact same normalized-LMS update rule as
NRAXCore — same learning rate, same L2 term, same confidence formula —
so that any measured difference between this and NRA-X is attributable
to the *representation* (resonance features vs. raw lags), not to a
difference in the learning algorithm. That isolation is the entire
point of this baseline; a fair comparison needs everything except the
one thing under test held constant.
"""
from collections import deque
from typing import Any

import numpy as np


class OnlineARBaseline:
    def __init__(
        self,
        order: int = 2,
        learning_rate: float = 0.1,
        l2: float = 1e-6,
        error_ema_alpha: float = 0.05,
        history_cap: int = 10_000,
    ) -> None:
        self.order = order
        self.learning_rate = learning_rate
        self.l2 = l2
        self.error_ema_alpha = error_ema_alpha
        self._history_cap = history_cap

        self._buffer: deque[float] = deque(maxlen=order)
        self.weights = np.zeros(order, dtype=np.float64)
        self.bias = 0.0
        self.error_variance_ema = 1.0
        self.step_count = 0

        self.prediction_history: list[float] = []
        self.error_history: list[float] = []

    @property
    def is_ready(self) -> bool:
        return len(self._buffer) == self.order

    def step(self, observation: float) -> dict[str, Any]:
        pred: float | None = None
        error: float | None = None
        confidence = 0.0

        if self.is_ready:
            z = np.array(self._buffer, dtype=np.float64)
            pred = float(self.weights @ z + self.bias)
            confidence = 1.0 / (1.0 + self.error_variance_ema)

            error = observation - pred
            denom = float(z @ z) + self.l2
            self.weights += (self.learning_rate * error / denom) * z
            self.bias += self.learning_rate * error * 0.01
            self.error_variance_ema = (
                (1 - self.error_ema_alpha) * self.error_variance_ema
                + self.error_ema_alpha * error**2
            )

            self.prediction_history.append(pred)
            self.error_history.append(error)
            if len(self.prediction_history) > self._history_cap:
                self.prediction_history.pop(0)
                self.error_history.pop(0)

        self._buffer.append(observation)
        self.step_count += 1

        return {
            "step": self.step_count,
            "prediction": pred,
            "error": error,
            "confidence": confidence,
        }

    def get_state(self) -> dict[str, Any]:
        return {
            "step_count": self.step_count,
            "weights": self.weights.copy(),
            "bias": self.bias,
            "error_variance_ema": self.error_variance_ema,
            "confidence": 1.0 / (1.0 + self.error_variance_ema),
            "n_predictions_made": len(self.prediction_history),
        }
