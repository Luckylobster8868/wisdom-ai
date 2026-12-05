"""
NRA-X with episodic memory (Stage 3, gated in Stage 3.5) — built on top
of, not instead of, the validated v0 core (`NRAXCore`). Composition
rather than inheritance/modification: v0's loop is already tested and
measured (see README.md's Stage-2 results), so this wraps it rather
than changing it, keeping the two independently comparable.

Design choice worth stating plainly: the weight update always uses the
ONLINE submodel's own prediction error, never the memory-blended
prediction. If memory influenced learning too, a good recall could mask
the online model's own errors and slow its adaptation — memory is meant
to help the *reported* prediction recover quickly in a revisited
regime, not to change what the online model learns.

Stage 3.5 addition — surprise gating: the first version of this class
blended in the nearest memory match whenever similarity cleared a fixed
threshold, with no regard for whether the online model needed help.
Measured result (see README.md): +12-35% better error right after a
regime switch, but -17% to -49% worse in steady state, where the online
model had already converged and had nothing to gain from a recalled
episode. A surprise gate fixes this by trusting the online model fully
in steady state and leaning on memory only when the model is
genuinely struggling.

Stage 10f — the gate's mechanism (history below, current design after):
the original gate compared a fast vs. slow EMA of the online model's
own squared error (ratio-based, self-calibrating to the task's error
scale). Across Stages 10a/10c/10e this was found to be fundamentally
unreliable on this task (seed-robustness audit): PREDICTION ERROR
turned out to be a bad surprise signal here, because the online
model's own error has sustained, multi-step excursions even with NO
regime change, for reasons fully root-caused by direct tracing (see
README Stage 10f): (1) NLMS's step size is unbounded as the regressor
vector's energy -> 0, which happens near every zero-crossing of a
resonant signal and occasionally produces a large, noise-driven weight
correction; (2) the band-power-ratio features are a *ratio of noisy
quantities* (band power / total power) and swing wildly and spuriously
whenever a short window's total energy briefly drops. Both are real
and were fixed at their source (see NRAXCore / ResonanceEncoder), but
neither fix was sufficient alone, because the two phenomena's resulting
error bursts are statistically indistinguishable from a genuine regime
switch in magnitude AND duration (measured: a spurious burst can last
up to 35 steps, longer than any genuine post-switch burst's 20) — so
no amount of tuning an error-magnitude-based detector (EMA, rolling
median, even CUSUM with several baseline designs, all tried and
measured) could cleanly separate them.

The gate was therefore redesigned around a different signal entirely:
not error magnitude, but SUSTAINED REPRESENTATION DRIFT. A genuine
regime switch changes the signal's true frequency content, so the
dominant frequency band (argmax of the ratio features) shifts and
STAYS shifted. The spurious error bursts above are transient noise in
the ratio computation — the dominant band flickers but returns to its
prior value within a few steps. `_dominant_streak` counts consecutive
steps where the current dominant band differs from a slowly-tracked
"normal" dominant band; a switch is CONFIRMED once that streak sustains
for `persist_steps` steps, which transient flicker essentially never
does but a genuine switch always does. Measured in isolation: 100/100
genuine switches detected across two independent seed sets and a
second, differently-parameterized task, with the pre-switch
false-positive rate reduced from "most seeds fail" to essentially
zero.

Detection alone was not the full fix, though — confirming this
honestly required a second round of measurement. The raw detector
confirms a switch almost immediately (the window re-fills with
new-regime data in ~window_size steps) and then the mismatch signal
self-resolves just as fast, so a gate driven only by "is the dominant
band CURRENTLY mismatched" snaps back to 0 within 1-2 steps of firing
— long before the online PREDICTOR's weights have actually re-adapted
(that takes much longer; see Stage 2/3.5's own recovery-curve
results). Measured directly: with no hold period, the raw detector
made Stage 3.5's actual recovery benefit WORSE than no gate at all (all
20 seeds), because it was gating memory off again right when the
predictor still needed it. Detecting "something changed" and knowing
"how long help is still needed" are different questions — fixed here
by decoupling them: once `persist_steps` confirms a switch, the gate
HOLDS at 1.0 for `hold_steps`, then linearly decays over
`decay_steps`, independent of the (fast-resolving) detector's own
state. `hold_steps`/`decay_steps` were set from where Stage 10a's own
recovery-benefit measurement showed the benefit was concentrated (first
~50-200 steps after a switch), not fit to this result.

Measured after adding hold/decay (20 seeds): genuine switches detected
20/20 (was 14/20); recovery benefit positive in 16/20 seeds (+26.2%);
BUT a new problem, found by measuring end-to-end rather than assuming
the fix was complete: a hold, once triggered — including on the rare
remaining false positives (measured: only 1/20 seeds) — committed to
the full ~450 steps (hold+decay) regardless of whether it was genuine,
which (a) made steady-state cost materially WORSE (-46.6%, vs. the
original gate's -4.8%) and (b) gave spurious activation a long tail
(one seed: 250 steps) even though the mean (12.7) looked reasonable.

Fixed with a second mechanism — ONGOING confirmation during hold, not
just a one-time check at trigger time. First attempt used the online
model's own prediction error as a corroboration signal (hold only if
error is elevated during a short post-trigger window): measured to be
actively WRONG on this task — a genuine switch's post-switch error was
found to be, if anything, BELOW its pre-switch baseline (median 0.78x
across 30 seeds), while ordinary noise alone pushes a 25-step window's
error ratio as high as 4x (p99=3.19x) with no switch at all. Error
magnitude cannot corroborate a switch here in either direction; this
approach was dropped.

What worked: using the SAME signal already shown reliable for
detection (the dominant band), not a different one, for ongoing
validation. At trigger time, the dominant band *before* the trigger is
frozen as `_pretrigger_dominant`. Throughout hold/decay, if the
*current* dominant band reverts back to matching that frozen pre-trigger
value for `revert_confirm` consecutive steps, the hold is cancelled
immediately — this is exactly what a false alarm (transient flicker
that returns to where it started) looks like, whereas a genuine switch's
dominant band moves to its new value and does not revert.
`revert_confirm=50` was chosen from a sweep (20-100) as the point where
recovery benefit matched the no-revert-check version while spurious
activation was already minimized.

Final measured result (20 seeds in-sample; see README Stage 10f for an
out-of-sample validation too): switches detected 20/20; recovery
benefit +26.2% in 16/20 seeds (matches the no-revert-check version
exactly — the ongoing check cost no detection power); steady-state cost
-3.1% (recovered to roughly the original gate's -4.8%, not the
intermediate redesign's -46.6%); spurious activation mean 0.2, max 2
steps (was: original gate mean 37.9; hold-only intermediate design
mean 12.7 but max 250).
"""
from typing import Any

import numpy as np

from .core import NRAXCore
from .memory import EpisodicMemory
from .persistence_gate import PersistenceGate


class NRAXCoreWithMemory:
    def __init__(
        self,
        window_size: int = 32,
        fs: float = 50.0,
        n_bands: int = 4,
        include_last_k: int = 2,
        learning_rate: float = 0.1,
        memory_capacity: int = 500,
        similarity_threshold: float = 0.5,
        persist_steps: int = 5,
        ratio_ema_alpha: float = 0.01,
        hold_steps: int = 250,
        decay_steps: int = 200,
        revert_confirm: int = 50,
    ) -> None:
        self._online = NRAXCore(
            window_size=window_size,
            fs=fs,
            n_bands=n_bands,
            include_last_k=include_last_k,
            learning_rate=learning_rate,
        )
        self.memory = EpisodicMemory(capacity=memory_capacity, similarity_threshold=similarity_threshold)
        self._pending_z: np.ndarray | None = None
        self.n_bands = n_bands

        # Surprise-gate state (Stage 10f redesign — see module docstring
        # for the full history of why this replaced the error-EMA gate,
        # and why detection (persist_steps) and hold duration
        # (hold_steps/decay_steps) are two separate mechanisms rather
        # than one. None of these four were fit to a single result in
        # isolation — see the docstring and README Stage 10f for the
        # sweeps and the honest trade-offs each one measured.
        # Gate extracted to PersistenceGate (nra_x/persistence_gate.py)
        # so it can be reused by other pipelines without duplicating
        # this logic. Parameters unchanged from the original Stage 10f
        # values — kept as constructor arguments here so existing
        # callers of NRAXCoreWithMemory are unaffected.
        self._gate = PersistenceGate(
            n_bands=n_bands,
            persist_steps=persist_steps,
            ratio_ema_alpha=ratio_ema_alpha,
            hold_steps=hold_steps,
            decay_steps=decay_steps,
            revert_confirm=revert_confirm,
        )

    @property
    def is_ready(self) -> bool:
        return self._online.is_ready

    def step(self, observation: float) -> dict[str, Any]:
        online_pred, confidence = self._online.peek_prediction()
        blended_pred = online_pred
        recall_used = False
        similarity = 0.0
        gate = 0.0

        z = None
        if self._online.is_ready:
            window = self._online.current_window()
            z = self._online.encoder.encode(window)
            gate = self._gate.update(z[: self.n_bands])
            recalled_target, similarity = self.memory.recall(z)
            if recalled_target is not None:
                blend_weight = gate * similarity
                blended_pred = blend_weight * recalled_target + (1 - blend_weight) * online_pred
                recall_used = blend_weight > 0.0

        # Let the underlying online model do its normal update — this
        # is what makes its own error signal come from ITS OWN
        # prediction, not the blended one (see module docstring).
        result = self._online.step(observation)

        if z is not None:
            self.memory.store(z, observation)

        error = None if blended_pred is None else observation - blended_pred

        return {
            "step": result["step"],
            "prediction": blended_pred,
            "online_prediction": online_pred,
            "error": error,
            "confidence": confidence,
            "recall_used": recall_used,
            "recall_similarity": similarity,
            "surprise_gate": gate,
        }

    def get_state(self) -> dict[str, Any]:
        state = self._online.get_state()
        state["memory_size"] = len(self.memory)
        state["surprise_gate"] = self._gate.current_value
        return state
