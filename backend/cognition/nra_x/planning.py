"""
Stage 5 — minimal planning over a small, known set of actions.

Each action gets its own online predictor (reusing `RegimePredictor`
from world_model.py — same building block, now keyed by action instead
of a discovered cluster) learning "given the current representation and
this action, what value results next". The planner does 1-step
lookahead: for each candidate action, ask its predictor what it
expects, and pick the action whose predicted outcome best satisfies the
goal. This is literally "simulate outcomes using the world model, then
pick the best path" from the project's own plan, at the smallest
horizon that's still genuinely planning — choosing based on predicted
consequences, not just reacting to the present observation.

The goal here is a target BAND [lo, hi], not a single point target
(matching the actual experiment — keeping oscillation amplitude within
a range, not hitting an exact value). One explicit reasoning rule is
applied as a tie-break: among actions whose predicted outcome already
satisfies the goal equally well (e.g. all land inside the band), prefer
whichever is closest to the band's center — a deliberate margin against
noise pushing a borderline choice back out of the band next step.
"""
import numpy as np

from .world_model import RegimePredictor


def band_violation(value: float, lo: float, hi: float) -> float:
    """0 if value is inside [lo, hi]; otherwise the distance outside it."""
    if value < lo:
        return lo - value
    if value > hi:
        return value - hi
    return 0.0


class ActionPlanner:
    def __init__(
        self,
        dim: int,
        n_actions: int,
        learning_rate: float = 0.1,
        l2: float = 0.2,
        epsilon: float = 0.3,
        epsilon_decay: float = 0.995,
        min_epsilon: float = 0.02,
        seed: int = 0,
    ) -> None:
        self.n_actions = n_actions
        self.predictors = [RegimePredictor(dim, learning_rate=learning_rate, l2=l2) for _ in range(n_actions)]
        # l2=0.2 (not RegimePredictor's original 1e-6 default) — diagnosed
        # empirically (see experiments/run_planning_v0.py session notes):
        # with a 1-dimensional feature (envelope alone, deliberately
        # low-dim — see NRAXCoreWithPlanning docstring), normalized LMS's
        # denominator (z@z = envelope^2) collapses to near-zero whenever
        # envelope is small, causing huge, unstable weight updates —
        # confirmed by watching weights oscillate between -0.09 and +0.39
        # with no convergence over 4000 steps. A properly-scaled L2 term
        # (comparable to typical envelope^2 magnitudes, ~0.01-0.25 here)
        # floors the denominator and stabilizes learning. Swept 0.08-0.5:
        # all values in that range beat the reactive baseline (0.42-0.43
        # vs 0.41 fraction-in-band) with LOWER variance than the baseline
        # itself; 0.2 is the middle of that stable plateau, not a
        # cherry-picked peak.
        # Diagnosed empirically, in two stages (see
        # experiments/run_planning_v0.py session notes):
        # (1) epsilon=0 (pure greedy): zero-initialized predictors can
        #     lock onto one action from step 1 by coincidence and NEVER
        #     try the other (2 of 5 seeds, 0 updates to the untried
        #     predictor after 4000 steps).
        # (2) epsilon=0.1 CONSTANT: fixes (1), but a permanent 10%
        #     forced-random rate never lets the system exploit what it's
        #     learned — measured performance dropped to statistically
        #     match pure random (0.124 vs 0.125 fraction-in-band).
        # Decaying epsilon guarantees early exploration (both actions
        # get tried) while converging toward near-full exploitation
        # once each predictor has enough data — the standard fix for
        # exactly this trade-off, not a novel one.
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self._rng = np.random.default_rng(seed)

    def choose_action(
        self, z: np.ndarray, lo: float, hi: float, offset: float = 0.0
    ) -> tuple[int, np.ndarray]:
        """
        Returns (chosen_action, predicted_absolute_value_per_action).

        `offset` lets each predictor's raw output be treated as a DELTA
        rather than an absolute value: pass the current value as
        `offset` and the decision (band violation, tie-break) operates
        on absolute predicted values (offset + raw), while each
        predictor still just learns whatever target it's given via
        `update()`. See NRAXCoreWithPlanning for why this matters: raw
        next-value prediction on a high-autocorrelation quantity buries
        the action-dependent signal in noise; predicting the delta and
        reconstructing the absolute value here keeps decisions correct
        while giving each predictor a much cleaner target to learn.
        """
        raw_predicted = np.array([p.predict(z) for p in self.predictors])
        predicted = offset + raw_predicted

        explore = self._rng.random() < self.epsilon
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

        if explore:
            action = int(self._rng.integers(0, self.n_actions))
            return action, predicted

        violations = np.array([band_violation(v, lo, hi) for v in predicted])
        best = violations.min()
        candidates = np.flatnonzero(violations == best)
        if len(candidates) > 1:
            # Explicit reasoning rule: tie-break toward the band center.
            center = (lo + hi) / 2.0
            action = int(candidates[np.argmin(np.abs(predicted[candidates] - center))])
        else:
            action = int(candidates[0])
        return action, predicted

    def update(self, z: np.ndarray, action: int, error: float) -> None:
        self.predictors[action].update(z, error)
