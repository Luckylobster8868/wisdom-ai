"""
Budgeted adaptive predictor (V4, protocol section 6).

Persistence is the default. The NRA-X pipeline runs only when recent,
causally available evidence says it may be worth the cost, and never on
more than a fixed share of steps. Everything used at step t depends only
on samples before t.

Time is cut into blocks of `block_len` steps. Each block is in one mode,
chosen at its start from earlier blocks:

  SHADOW  NRA-X runs on the first `audit_len` steps only (an audit);
          the output is persistence.
  ACTIVE  NRA-X runs every step; the output is NRA-X's prediction when
          its recent error is no worse than persistence's, else
          persistence.

At the end of a block the relative advantage of NRA-X over persistence,
(sum|e_P| - sum|e_C|) / sum|e_P| over the steps where both ran, decides
the next mode. A hysteresis gap separates promotion from demotion, and a
cap limits how many recent blocks may be ACTIVE.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

SHADOW = "shadow"
ACTIVE = "active"


@dataclass(frozen=True)
class AdaptiveConfig:
    block_len: int = 256
    audit_len: int = 32
    promote_threshold: float = 0.05  # SHADOW -> ACTIVE needs advantage >= this
    demote_threshold: float = 0.0  # ACTIVE stays ACTIVE while advantage >= this
    budget_blocks: int = 8  # look-back, in blocks, for the cap below
    max_active_blocks: int = 4  # at most this many ACTIVE blocks in that window
    choose_alpha: float = 0.1  # smoothing of the per-step error comparison

    @property
    def worst_case_fraction(self) -> float:
        """Upper bound on the share of steps on which NRA-X executes."""
        shadow_blocks = self.budget_blocks - self.max_active_blocks
        audit_share = self.audit_len / self.block_len
        return (self.max_active_blocks + shadow_blocks * audit_share) / self.budget_blocks


class AdaptivePredictor:
    """Call `predict(window)` then, once the target is known, `update(target)`.

    `stepper` is anything with `predict(window) -> float` and
    `update(target)` (normally an NRAXStepper).
    """

    def __init__(self, stepper, config: AdaptiveConfig | None = None) -> None:
        config = config or AdaptiveConfig()
        self.stepper = stepper
        self.config = config
        self.steps = 0
        self.ran = False  # did NRA-X execute on the latest step
        self.used = False  # was NRA-X's prediction the output on the latest step
        self._mode = SHADOW
        self._pos = 0
        self._prev_advantage: float | None = None
        self._active_history: deque[bool] = deque(maxlen=config.budget_blocks)
        self._block_p = 0.0
        self._block_c = 0.0
        self._recent_p: float | None = None
        self._recent_c: float | None = None
        self._p = 0.0
        self._c = 0.0

    @property
    def mode(self) -> str:
        return self._mode

    def predict(self, window: np.ndarray) -> float:
        cfg = self.config
        if self._pos == 0:
            self._choose_mode()
        self._p = float(window[-1])
        self.ran = self._mode == ACTIVE or self._pos < cfg.audit_len
        self.used = False
        if not self.ran:
            return self._p
        self._c = self.stepper.predict(window)
        if self._mode == ACTIVE and self._recent_p is not None and self._recent_c <= self._recent_p:
            self.used = True
            return self._c
        return self._p

    def update(self, target: float) -> None:
        cfg = self.config
        if self.ran:
            self.stepper.update(target)
            error_p = abs(target - self._p)
            error_c = abs(target - self._c)
            self._block_p += error_p
            self._block_c += error_c
            if self._recent_p is None:
                self._recent_p, self._recent_c = error_p, error_c
            else:
                self._recent_p += cfg.choose_alpha * (error_p - self._recent_p)
                self._recent_c += cfg.choose_alpha * (error_c - self._recent_c)
        self.steps += 1
        self._pos += 1
        if self._pos == cfg.block_len:
            self._end_block()

    def _choose_mode(self) -> None:
        cfg = self.config
        if self._prev_advantage is None:
            wants_active = False
        elif self._mode == ACTIVE:
            wants_active = self._prev_advantage >= cfg.demote_threshold
        else:
            wants_active = self._prev_advantage >= cfg.promote_threshold
        allowed = sum(self._active_history) < cfg.max_active_blocks
        self._mode = ACTIVE if (wants_active and allowed) else SHADOW

    def _end_block(self) -> None:
        self._prev_advantage = (self._block_p - self._block_c) / self._block_p if self._block_p > 0 else 0.0
        self._active_history.append(self._mode == ACTIVE)
        self._block_p = 0.0
        self._block_c = 0.0
        self._pos = 0
