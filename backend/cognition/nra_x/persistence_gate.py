"""
Persistence-based surprise gate (Stage 10f), extracted from
`NRAXCoreWithMemory` into a standalone, reusable class so it can be
used by more than one pipeline without duplicating its logic (see
V3_PROTOCOL_DRAFT.md's memory-added variant, which uses this directly
on a different predictor's continuous-ratio slice).

This extraction is behavior-preserving: `NRAXCoreWithMemory` is
refactored to use this class internally, and its existing tests (the
Stage 10 seed-robustness numbers) are the check that nothing changed.
That check confirms the refactor, not any new integration this class
is used in afterward — see V3_PROTOCOL_DRAFT.md for that distinction.

Full design history and the five sub-stages (10a-10f) that led to this
specific mechanism are documented in README.md and in
core_with_memory.py's module docstring; not repeated here.
"""
from __future__ import annotations

import numpy as np


class PersistenceGate:
    def __init__(
        self,
        n_bands: int,
        persist_steps: int = 5,
        ratio_ema_alpha: float = 0.01,
        hold_steps: int = 250,
        decay_steps: int = 200,
        revert_confirm: int = 50,
    ) -> None:
        self.n_bands = n_bands
        self.persist_steps = persist_steps
        self.ratio_ema_alpha = ratio_ema_alpha
        self.hold_steps = hold_steps
        self.decay_steps = decay_steps
        self.revert_confirm = revert_confirm

        self._slow_ratio_ema: np.ndarray | None = None
        self._dominant_streak = 0
        self._hold_remaining = 0
        self._decay_remaining = 0
        self._pretrigger_dominant: int | None = None
        self._revert_streak = 0

    @property
    def current_value(self) -> float:
        """The gate value as of the last `update()` call, without
        advancing state — for reporting (e.g. `get_state()`-style
        callers) between steps."""
        if self.n_bands == 0:
            return 0.0
        if self._hold_remaining > 0:
            return 1.0
        if self._decay_remaining > 0:
            return self._decay_remaining / self.decay_steps
        return float(np.clip(self._dominant_streak / self.persist_steps, 0.0, 1.0))

    def update(self, ratios: np.ndarray) -> float:
        """
        Advance the persistence/hold state machine from this step's
        band-power ratios and return the resulting gate value.

        Detection: 0 while the currently-dominant band matches the
        slowly-tracked "normal" dominant band (trust the online model
        fully); a switch is CONFIRMED once the dominant band has
        differed for `persist_steps` consecutive steps. The slow EMA
        only updates while NOT in a sustained departure, so a genuine
        switch doesn't slowly drag "normal" to match it before
        detection has a chance to fire.

        Hold: confirming a switch does NOT hand control back to the
        (fast-resolving) detector immediately. It holds the gate at 1.0
        for `hold_steps`, then linearly decays it to 0 over
        `decay_steps` — giving the online predictor the recovery window
        it actually needs, independent of how quickly the
        representation itself stops looking anomalous.

        Ongoing confirmation: a hold, once triggered, is not
        unconditional. The dominant band from just before the trigger
        is frozen as `_pretrigger_dominant`. If the CURRENT dominant
        band reverts back to that frozen value for `revert_confirm`
        consecutive steps at any point during hold or decay, the hold
        is cancelled immediately. A false alarm (transient flicker)
        reverts to where it started; a genuine switch's dominant band
        moves to its new value and stays there. This — not
        prediction-error magnitude, measured to be backwards on the
        synthetic task this was validated on — is what makes a
        wrongly-triggered hold cheap instead of costing up to ~450
        steps regardless of whether it was real.
        """
        if self.n_bands == 0:
            return 0.0  # no spectral features to compare — nothing to gate on
        if self._slow_ratio_ema is None:
            self._slow_ratio_ema = ratios.copy()
            return 0.0

        current_dominant = int(np.argmax(ratios))
        in_hold_or_decay = self._hold_remaining > 0 or self._decay_remaining > 0

        if not in_hold_or_decay:
            baseline_dominant = int(np.argmax(self._slow_ratio_ema))
            self._dominant_streak = self._dominant_streak + 1 if current_dominant != baseline_dominant else 0
            if self._dominant_streak == self.persist_steps:
                self._hold_remaining, self._decay_remaining = self.hold_steps, self.decay_steps
                self._pretrigger_dominant = baseline_dominant
                self._revert_streak = 0
                in_hold_or_decay = True

        if in_hold_or_decay:
            if current_dominant == self._pretrigger_dominant:
                self._revert_streak += 1
                if self._revert_streak >= self.revert_confirm:
                    self._hold_remaining = 0
                    self._decay_remaining = 0
                    self._dominant_streak = 0
            else:
                self._revert_streak = 0

        if self._hold_remaining > 0:
            gate = 1.0
            self._hold_remaining -= 1
            if self._hold_remaining == 0:
                self._decay_remaining = self.decay_steps
        elif self._decay_remaining > 0:
            gate = self._decay_remaining / self.decay_steps
            self._decay_remaining -= 1
        else:
            gate = float(np.clip(self._dominant_streak / self.persist_steps, 0.0, 1.0))

        if self._dominant_streak < self.persist_steps and self._hold_remaining == 0 and self._decay_remaining == 0:
            self._slow_ratio_ema = (1 - self.ratio_ema_alpha) * self._slow_ratio_ema + self.ratio_ema_alpha * ratios
        return gate
