"""
Stage 4 — minimal world model.

Online clustering of the representation space into a small number of
discrete "regimes", each with its own dedicated linear predictor. This
is a semantic fact in the sense the project's plan means it: "when in
regime k, use predictor k" is explicit, inspectable state (you can list
`world_model.centroids` and `world_model.predictors` and see exactly
what's believed), not a number buried in a blended weight update.

This targets the same regime-switching problem Stage 3's episodic
memory addressed via point recall, but structurally instead of
statistically: rather than recalling individual past (z, target) pairs
and blending them into a prediction, each regime gets its own
persistent predictor that is simply never touched while a different
regime is active. Switching back to a known regime means switching
back to an already-adapted model, not re-deriving one from scattered
recalled points — closer to what "semantic memory" is supposed to mean
(a standing belief about the world) versus "episodic memory" (specific
remembered instances).
"""
import numpy as np


class RegimePredictor:
    """One regime's own online linear predictor — same normalized-LMS
    update rule as NRAXCore/OnlineARBaseline (see those modules'
    docstrings for why: isolating the thing under test)."""

    def __init__(self, dim: int, learning_rate: float = 0.1, l2: float = 1e-6) -> None:
        self.weights = np.zeros(dim, dtype=np.float64)
        self.bias = 0.0
        self.learning_rate = learning_rate
        self.l2 = l2
        self.n_updates = 0

    def predict(self, z: np.ndarray) -> float:
        return float(self.weights @ z + self.bias)

    def update(self, z: np.ndarray, error: float) -> None:
        denom = float(z @ z) + self.l2
        self.weights += (self.learning_rate * error / denom) * z
        self.bias += self.learning_rate * error * 0.01
        self.n_updates += 1


class WorldModel:
    """
    Assigns each representation to the nearest existing regime centroid
    if within `new_regime_threshold` distance; otherwise creates a new
    regime (bounded by `max_regimes`, so this can't grow without limit
    on a long-running, noisy signal). Centroids update via a slow
    running average so a regime's identity doesn't drift from a
    handful of noisy samples.

    Classification and prediction deliberately use DIFFERENT slices of
    the representation, via `signature_dim`. Diagnosed empirically
    (see experiments/run_world_model_v0.py session notes): with a
    ResonanceEncoder using `include_last_k > 0`, those raw-tail
    dimensions swing with oscillation PHASE, not regime identity —
    e.g. ±1.3 with std ~0.49 within a single true regime, pushing
    step-to-step distance over a 0.3 threshold ~29% of the time even
    with nothing about the regime actually changing. Classifying on
    the full vector fragmented one true regime into several spurious
    ones. The band-energy-ratio dimensions (the encoder's first
    `signature_dim` outputs) are phase-invariant and genuinely
    regime-characteristic, so classification uses only those; the full
    vector (ratios + raw tail) is still used for the predictor itself,
    since the raw recent values do help short-term prediction accuracy
    — they just shouldn't determine regime membership.

    Novelty handling (v4 — replaces an earlier threshold/patience
    design): a first version required `novelty_patience` CONSECUTIVE
    raw-novel samples before creating a new regime, and assigned every
    sample to the nearest existing regime while waiting. Measured
    trade-off: a tight threshold caught genuine transitions fast but
    fragmented stationary regimes (noise spikes); a loose threshold
    stopped fragmenting but took long enough to confirm a transition
    that the OLD regime's predictor absorbed several samples of the
    NEW regime's data while waiting — contaminating exactly the
    predictor that's supposed to stay untouched. Both knobs traded off
    against the same underlying cost: wrongly assigning samples during
    the ambiguous window.

    The fix here removes that cost instead of trading it: while a novel
    reading is unconfirmed, samples are SKIPPED (no predictor update at
    all) rather than force-assigned to the nearest existing regime. A
    short EMA of the novel signature (not the raw single sample)
    decides confirmation, so an isolated noise spike reverts before
    confirming and never touches any predictor; a genuine, sustained
    transition confirms within a few samples and creates a new regime
    with zero contamination of the old one. The only cost is a handful
    of skipped (not misused) training samples during a real transition
    — categorically cheaper than a wrong update.
    """

    def __init__(
        self,
        dim: int,
        signature_dim: int | None = None,
        max_regimes: int = 8,
        new_regime_threshold: float = 0.5,
        centroid_alpha: float = 0.02,
        learning_rate: float = 0.1,
        novelty_ema_alpha: float = 0.2,
        min_novel_samples: int = 20,
        warm_start_new_regimes: bool = False,
    ) -> None:
        self.dim = dim
        self.signature_dim = dim if signature_dim is None else signature_dim
        self.max_regimes = max_regimes
        self.new_regime_threshold = new_regime_threshold
        self.centroid_alpha = centroid_alpha
        self.learning_rate = learning_rate
        self.novelty_ema_alpha = novelty_ema_alpha
        self.min_novel_samples = min_novel_samples
        # Default False preserves the exact original behavior (new
        # regimes zero-initialized) for every existing caller. Added
        # for V3's cold-start intervention (see V3_PROTOCOL_DRAFT.md):
        # when True, a newly created regime's predictor copies the
        # nearest existing regime's current weights/bias instead of
        # starting at zero. Only takes effect when at least one regime
        # already exists; the very first regime has no "nearest" to
        # copy from and is always zero-initialized either way.
        self.warm_start_new_regimes = warm_start_new_regimes
        self._pending_novel_ema: np.ndarray | None = None
        self._pending_novel_count = 0
        self.centroids: list[np.ndarray] = []
        self.predictors: list[RegimePredictor] = []

    @property
    def n_regimes(self) -> int:
        return len(self.centroids)

    def _signature(self, z: np.ndarray) -> np.ndarray:
        return z[: self.signature_dim]

    def classify(self, z: np.ndarray) -> tuple[int, float, bool, bool]:
        """
        Returns (regime_id, distance, is_newly_created, should_update).
        `regime_id` is always a usable nearest-regime guess (for
        producing a prediction even when uncertain); `should_update` is
        False exactly when the sample is an unconfirmed novel reading
        and must NOT be used to train any predictor — see class
        docstring for why that's the actual fix, not just a threshold.
        """
        sig = self._signature(z)
        if not self.centroids:
            self._create_regime(z)
            return 0, 0.0, True, True

        centroids = np.array([self._signature(c) for c in self.centroids])
        dists = np.linalg.norm(centroids - sig, axis=1)
        idx = int(np.argmin(dists))
        raw_dist = float(dists[idx])

        if raw_dist <= self.new_regime_threshold:
            self._pending_novel_ema = None
            self._pending_novel_count = 0
            return idx, raw_dist, False, True

        # Novel reading — track a short EMA of just the novel signature,
        # separate from any existing centroid's own slow-moving average.
        if self._pending_novel_ema is None:
            self._pending_novel_ema = sig.copy()
            self._pending_novel_count = 1
        else:
            a = self.novelty_ema_alpha
            self._pending_novel_ema = (1 - a) * self._pending_novel_ema + a * sig
            self._pending_novel_count += 1

        ema_dists = np.linalg.norm(centroids - self._pending_novel_ema, axis=1)
        ema_idx = int(np.argmin(ema_dists))
        ema_dist = float(ema_dists[ema_idx])

        if ema_dist <= self.new_regime_threshold:
            # The raw spike was transient noise — smoothed signature
            # actually still belongs to an existing regime. Nothing was
            # contaminated while we waited, since unconfirmed samples
            # were never assigned anywhere.
            self._pending_novel_ema = None
            self._pending_novel_count = 0
            return ema_idx, ema_dist, False, True

        if self._pending_novel_count >= self.min_novel_samples and len(self.centroids) < self.max_regimes:
            self._create_regime(z, warm_start_from=ema_idx if self.warm_start_new_regimes else None)
            new_id = len(self.centroids) - 1
            self._pending_novel_ema = None
            self._pending_novel_count = 0
            return new_id, 0.0, True, True

        # Still unconfirmed: return a best-guess regime id (so a
        # prediction can still be produced) but flag that this sample
        # must not be used to train anything yet.
        return idx, raw_dist, False, False

    def _create_regime(self, z: np.ndarray, warm_start_from: int | None = None) -> None:
        self.centroids.append(z.copy())
        predictor = RegimePredictor(self.dim, learning_rate=self.learning_rate)
        if warm_start_from is not None:
            source = self.predictors[warm_start_from]
            predictor.weights = source.weights.copy()
            predictor.bias = source.bias
        self.predictors.append(predictor)

    def predict(self, z: np.ndarray) -> tuple[float, int, float, bool, bool]:
        regime_id, dist, is_new, should_update = self.classify(z)
        pred = self.predictors[regime_id].predict(z)
        return pred, regime_id, dist, is_new, should_update

    def update(self, z: np.ndarray, regime_id: int, error: float) -> None:
        self.predictors[regime_id].update(z, error)
        self.centroids[regime_id] = (1 - self.centroid_alpha) * self.centroids[regime_id] + self.centroid_alpha * z
