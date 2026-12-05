"""
NRA-X with planning (Stage 5) — the first NRA-X core with real agency.
Every previous stage only observed; this one acts, observes the
consequence, and learns from it, closing the full loop the project's
architecture always specified but hadn't yet implemented:

    observation -> representation -> ACTION (planned) -> new observation
        -> prediction error -> per-action model update

`choose_action()` and `observe()` are separate calls (not one `step()`)
because the caller has to apply the chosen action to a real environment
in between them — this class doesn't own the environment.

Goal quantity, and why it isn't the raw observation: `ControllableDampingEnv`
is a zero-mean oscillator — no action can push it into a fixed positive
band, since it swings symmetric regardless of damping. What damping
actually governs is AMPLITUDE (energy), so the planner targets a
trailing envelope (RMS over the last `envelope_window` raw samples),
which is always non-negative and genuinely shaped by the chosen action,
rather than the raw signed value.

Predicting DELTA envelope from CURRENT ENVELOPE ALONE (not the full
representation) — and why, in two steps:

(1) Predicting absolute next-envelope directly performed barely better
    than random action selection, despite fixing two real bugs first
    (exploration lock-in, then a missing envelope feature). Root cause:
    envelope has ~0.95 autocorrelation step-to-step, so that term
    dominates any 1-step prediction; the action-dependent effect on top
    is a small perturbation buried in noise (measured: learned
    difference between actions' predictions was 0.061, vs. natural
    step-to-step envelope noise std of 0.099).
(2) Switching to a delta target (using the full 7-dim representation)
    didn't fix it either — diagnosed further and found a DIFFERENT
    problem: with 7 input dimensions, each action's predictor needs
    dense data coverage across the whole envelope range to fit
    correctly, but action selection is inherently lopsided (an action
    that's rarely chosen at high envelope has almost no training data
    there) — measured 5509 vs 475 updates for the two actions, and the
    high-dimensional fit extrapolated with the WRONG SIGN exactly in
    the region that mattered (high envelope). This is a real,
    well-known bandit/RL problem: you only learn an action's effect in
    the states where you actually took it.

The fix: constrain the model to the actual physical structure instead
of needing dense coverage to discover it. Damping's effect on envelope
change depends only on current envelope (delta ~ (r_action-1)*envelope
+ noise) — nothing about the frequency-content features is relevant to
decay physics. A 1-dimensional fit is dramatically better-conditioned
under lopsided data than a 7-dimensional one: measured correct-sign
predictions across the entire target-band region (envelope 0.4-0.9)
even with the same 5509-vs-475 update imbalance that broke the 7-dim
version. (The only region that still shows an inconsistent sign is
very low envelope, where both actions' true delta is dominated by the
same noise-floor effect regardless of damping — a real, low-stakes
ambiguity, not a modeling failure, since it barely matters for staying
inside the target band.)
"""
from collections import deque
from typing import Any

import numpy as np

from .planning import ActionPlanner
from .representation import ResonanceEncoder


class NRAXCoreWithPlanning:
    def __init__(
        self,
        window_size: int = 16,
        fs: float = 50.0,
        n_bands: int = 4,
        include_last_k: int = 2,
        n_actions: int = 2,
        learning_rate: float = 0.1,
        l2: float = 0.2,
        target_lo: float = 0.3,
        target_hi: float = 0.7,
        default_action: int = 0,
        envelope_window: int = 4,
        epsilon: float = 0.3,
        seed: int = 0,
    ) -> None:
        self.encoder = ResonanceEncoder(window_size, fs, n_bands, include_last_k)
        self.window_size = window_size
        self.envelope_window = envelope_window
        self._buffer: deque[float] = deque(maxlen=window_size)
        # dim=1: envelope only — see module docstring for why the
        # frequency-content features were dropped from the planner
        # specifically (they're still computed by self.encoder and
        # available for other purposes, just not useful for decay
        # physics, and including them broke extrapolation under
        # lopsided bandit-style data coverage).
        self.planner = ActionPlanner(1, n_actions, learning_rate=learning_rate, l2=l2, epsilon=epsilon, seed=seed)
        self.target_lo = target_lo
        self.target_hi = target_hi
        self.default_action = default_action
        self.step_count = 0
        self.action_history: list[int] = []

    @property
    def is_ready(self) -> bool:
        return len(self._buffer) == self.window_size

    def _current_window(self) -> np.ndarray:
        return np.array(self._buffer, dtype=np.float64)

    def _envelope_including(self, new_value: float) -> float:
        """Trailing RMS over the last `envelope_window` samples,
        including `new_value` as the most recent one."""
        tail = list(self._buffer)[-(self.envelope_window - 1) :] + [new_value]
        return float(np.sqrt(np.mean(np.square(tail))))

    def _current_envelope(self) -> float:
        tail = list(self._buffer)[-self.envelope_window :]
        return float(np.sqrt(np.mean(np.square(tail))))

    def choose_action(self) -> tuple[int, np.ndarray | None]:
        """
        Returns (action, predicted_ABSOLUTE_envelope_per_action) — the
        planner's predictors learn deltas internally (see module
        docstring), and take envelope alone as input, not the full
        representation. `offset=current_envelope` reconstructs absolute
        values here so the decision and the returned array both stay in
        the goal band's own units. Before the window is full there's no
        representation to plan from, so this returns `default_action`
        with no predictions — an explicit, inspectable fallback, not a
        silent zero.
        """
        if not self.is_ready:
            return self.default_action, None
        current_envelope = self._current_envelope()
        z = np.array([current_envelope])
        return self.planner.choose_action(z, self.target_lo, self.target_hi, offset=current_envelope)

    def observe(self, action: int, observation: float) -> dict[str, Any]:
        """
        Call after applying `action` to the real environment and
        observing the resulting raw value. Updates the chosen action's
        predictor against the resulting DELTA envelope (actual_envelope
        minus the envelope at decision time — see module docstring for
        why delta, not absolute, and why envelope-only, not the full
        representation) using the SAME input `choose_action` used, then
        pushes the new observation into the window for the next step.
        """
        result: dict[str, Any] = {"step": self.step_count, "action": action, "observation": observation}
        if self.is_ready:
            envelope_before = self._current_envelope()
            z = np.array([envelope_before])
            envelope_after = self._envelope_including(observation)
            delta_target = envelope_after - envelope_before
            predicted_delta = self.planner.predictors[action].predict(z)
            error = delta_target - predicted_delta
            self.planner.update(z, action, error)
            result["predicted_envelope"] = envelope_before + predicted_delta
            result["actual_envelope"] = envelope_after
            result["error"] = error

        self._buffer.append(observation)
        self.step_count += 1
        self.action_history.append(action)
        return result

    def get_state(self) -> dict[str, Any]:
        return {
            "step_count": self.step_count,
            "action_counts": [self.action_history.count(a) for a in range(self.planner.n_actions)],
        }
