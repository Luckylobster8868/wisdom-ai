"""
NRA-X v0 core — see nra_x/__init__.py for scope.

Implements exactly the loop the plan specifies:

    z_t = Encoder(x_t)                    # representation
    pred = Model(z_t)                     # prediction
    error = x_(t+1) - pred                # prediction error
    Model_weights <- Update(error, z_t)   # state update

State here is the predictor's weight vector plus a running error-
variance estimate used for a confidence signal — nothing hidden, both
are exposed via get_state().
"""
from collections import deque
from typing import Any

import numpy as np

from .representation import ResonanceEncoder


class NRAXCore:
    def __init__(
        self,
        window_size: int = 32,
        fs: float = 50.0,
        n_bands: int = 4,
        include_last_k: int = 2,
        learning_rate: float = 0.1,
        l2: float = 1e-6,
        error_ema_alpha: float = 0.05,
        history_cap: int = 10_000,
        excitation_floor_frac: float = 0.25,
        zz_alpha: float = 0.05,
    ) -> None:
        self.encoder = ResonanceEncoder(window_size, fs, n_bands, include_last_k)
        self.window_size = window_size
        self.learning_rate = learning_rate
        self.l2 = l2
        self.error_ema_alpha = error_ema_alpha
        self._history_cap = history_cap

        # Excitation-floor NLMS (Stage 10f fix — see step() for the full
        # explanation). `excitation_floor_frac` is a judgment call, not
        # fit to any experiment: 0.25 means the step size can never exceed
        # 4x what it would be at typical excitation, regardless of how
        # close z momentarily comes to zero. `zz_alpha` matches
        # `error_ema_alpha`'s order of magnitude (both track a "typical
        # recent scale", not fast dynamics).
        self.excitation_floor_frac = excitation_floor_frac
        self.zz_alpha = zz_alpha
        self._zz_ema: float | None = None
        self._zz_warmup: list[float] = []

        self._buffer: deque[float] = deque(maxlen=window_size)
        self.weights = np.zeros(self.encoder.output_dim, dtype=np.float64)
        self.bias = 0.0
        self.error_variance_ema = 1.0
        self.step_count = 0

        self.prediction_history: list[float] = []
        self.error_history: list[float] = []

    @property
    def is_ready(self) -> bool:
        """True once the buffer holds a full window and predictions begin."""
        return len(self._buffer) == self.window_size

    def _current_window(self) -> np.ndarray:
        return np.array(self._buffer, dtype=np.float64)

    def current_window(self) -> np.ndarray | None:
        """Public accessor: the current window if full, else None. Used
        by NRAXCoreWithMemory to encode the same representation the
        online model is about to predict from, without reaching into
        a private method."""
        return self._current_window() if self.is_ready else None

    def peek_prediction(self) -> tuple[float | None, float]:
        """
        Prediction for the NEXT observation, without consuming it or
        updating state. Returns (prediction, confidence); prediction is
        None until the buffer has a full window to encode.
        """
        if not self.is_ready:
            return None, 0.0
        z = self.encoder.encode(self._current_window())
        pred = float(self.weights @ z + self.bias)
        confidence = 1.0 / (1.0 + self.error_variance_ema)
        return pred, confidence

    def step(self, observation: float) -> dict[str, Any]:
        """
        Feed one new real-valued observation.

        If the buffer was already full (a prediction was pending for
        this observation), scores that prediction, applies a
        normalized-LMS state update, and records the result. Always
        pushes the observation into the buffer afterward.
        """
        pred: float | None = None
        error: float | None = None
        confidence = 0.0

        if self.is_ready:
            z = self.encoder.encode(self._current_window())
            pred = float(self.weights @ z + self.bias)
            confidence = 1.0 / (1.0 + self.error_variance_ema)

            error = observation - pred
            # Normalized LMS: step size bounded regardless of feature-
            # vector scale. Standard online-learning stabilizer, not
            # NRA-specific — the representation (z) is what's under test.
            #
            # Excitation floor (Stage 10f): plain NLMS's step size is
            # learning_rate / (z@z + l2). With l2 this small (1e-6), that
            # step size is UNBOUNDED as z@z -> 0 — and on a resonant
            # signal, z (built from recent raw samples) genuinely does
            # pass near zero at every zero-crossing. At those moments the
            # update is driven almost entirely by observation noise (the
            # true signal content in z is near zero there too), and the
            # resulting weight correction can be large and poorly
            # informed. Root-caused by direct trace on Stage 10e's worst
            # seed: z@z collapsed to 0.00076 at one zero-crossing (vs a
            # typical 0.1-0.9), a ~600x step-size spike from a single
            # noisy sample, and the next several steps' elevated error
            # was the predictor correcting that one bad update — this
            # was the dominant cause of the surprise gate's seed
            # fragility (NRAXCoreWithMemory), not anything in the gate's
            # own code. Standard adaptive-filtering fix: floor the
            # denominator at a fraction of the regressor's TYPICAL
            # (EMA'd) energy, not its instantaneous value, so the step
            # size can't balloon past a bounded multiple of normal no
            # matter how close z comes to zero at any single step.
            zz = float(z @ z)
            if self._zz_ema is None:
                self._zz_warmup.append(zz)
                if len(self._zz_warmup) >= 20:
                    self._zz_ema = float(np.median(self._zz_warmup))
                denom = zz + self.l2  # no floor yet — not enough data to set one
            else:
                floor = self.excitation_floor_frac * self._zz_ema
                denom = max(zz, floor) + self.l2
                self._zz_ema = (1 - self.zz_alpha) * self._zz_ema + self.zz_alpha * zz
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
        """Everything the plan requires this system to expose."""
        return {
            "step_count": self.step_count,
            "weights": self.weights.copy(),
            "bias": self.bias,
            "error_variance_ema": self.error_variance_ema,
            "confidence": 1.0 / (1.0 + self.error_variance_ema),
            "n_predictions_made": len(self.prediction_history),
        }
