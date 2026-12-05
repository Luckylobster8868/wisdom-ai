"""
Encoder: turns a sliding window of raw scalar observations into a
compact feature vector.

Grounded in NRA-Lab's validated finding (see nra-lab/results/ —
30-subject LOSO on UCI HAR, ~93-94% mean accuracy) that band-energy
ratios from an FFT are a cheap, useful representation for physical
time-series data with real frequency structure. NRA-X keeps its own
minimal implementation here rather than importing nra_lab directly:
nra-lab's representations operate on pre-windowed batches for offline
classification (fit/transform over a whole dataset); NRA-X needs a
single-window, online, per-step encode call inside a streaming loop.
The underlying math (rFFT -> power -> band ratios) is the same idea,
re-derived for the streaming case rather than shared code, since the
two call patterns are different enough that sharing would mean forcing
one to awkwardly wrap the other.
"""
import numpy as np


class ResonanceEncoder:
    def __init__(
        self,
        window_size: int = 32,
        fs: float = 50.0,
        n_bands: int = 4,
        include_last_k: int = 2,
        energy_floor_frac: float = 0.1,
        energy_ema_alpha: float = 0.05,
    ) -> None:
        if include_last_k > window_size:
            raise ValueError("include_last_k cannot exceed window_size")
        self.window_size = window_size
        self.fs = fs
        self.n_bands = n_bands
        self.include_last_k = include_last_k
        nyquist = fs / 2.0
        self.band_edges = np.linspace(0.0, nyquist, n_bands + 1)
        self.freqs = np.fft.rfftfreq(window_size, d=1.0 / fs)

        # Low-energy ratio shrinkage (Stage 10f). Root-caused by direct
        # trace on a real failing seed: near every zero-crossing of a
        # resonant signal, a short window's total FFT power is tiny and
        # dominated by observation noise rather than genuine signal
        # content, so band_power/total becomes a near-arbitrary split of
        # mostly-noise energy — producing wild, spurious ratio swings
        # (observed: dominant-band share flipping 0.87 -> 0.31 -> 0.99
        # across a ~15-step window with NO change in the signal's true
        # frequency) that then corrupt the online predictor fit on those
        # samples. Fix: when a window's total power is well below its
        # own recent (EMA'd) typical level, shrink the ratio estimate
        # toward the uniform "I don't know which band" prior, in
        # proportion to how low-confidence this window's total power is.
        # This does not affect ordinary windows (total power near its
        # own typical level), only the genuinely low-energy ones.
        self.energy_floor_frac = energy_floor_frac
        self.energy_ema_alpha = energy_ema_alpha
        self._power_ema: float | None = None
        self._power_warmup: list[float] = []

    @property
    def output_dim(self) -> int:
        return self.n_bands + self.include_last_k

    def encode(self, window: np.ndarray) -> np.ndarray:
        """window: shape (window_size,), oldest sample first, most recent last."""
        if window.shape[0] != self.window_size:
            raise ValueError(f"expected window of length {self.window_size}, got {window.shape[0]}")

        spectrum = np.fft.rfft(window)
        power = np.abs(spectrum) ** 2
        raw_total = float(power.sum())
        total = 1.0 if raw_total == 0.0 else raw_total

        ratios = np.empty(self.n_bands, dtype=np.float64)
        for b in range(self.n_bands):
            lo, hi = self.band_edges[b], self.band_edges[b + 1]
            if b == self.n_bands - 1:
                # rfftfreq includes the Nyquist bin itself for even
                # window sizes; a strict "<" upper bound would silently
                # drop it from every band, so the last band is closed
                # on both ends to make sure every frequency bin lands
                # in exactly one band.
                mask = (self.freqs >= lo) & (self.freqs <= hi)
            else:
                mask = (self.freqs >= lo) & (self.freqs < hi)
            ratios[b] = power[mask].sum() / total

        # Low-energy shrinkage: see __init__ docstring for why. Confidence
        # weight is 0 (full shrink to uniform) when this window's power is
        # at or below the floor, ramping linearly to 1 (no shrink, use the
        # raw ratios as-is) once power reaches the typical EMA level.
        # With n_bands=0 there are no ratio components to shrink at all,
        # so this block is skipped entirely (previously raised
        # ZeroDivisionError on `1.0 / self.n_bands` -- never hit before
        # since every prior use of this class had n_bands>0).
        if self.n_bands == 0:
            pass
        elif self._power_ema is None:
            self._power_warmup.append(raw_total)
            if len(self._power_warmup) >= 20:
                self._power_ema = float(np.median(self._power_warmup))
        else:
            floor = self.energy_floor_frac * self._power_ema
            confidence = np.clip((raw_total - floor) / (self._power_ema - floor + 1e-12), 0.0, 1.0)
            uniform = 1.0 / self.n_bands
            ratios = confidence * ratios + (1 - confidence) * uniform
            self._power_ema = (1 - self.energy_ema_alpha) * self._power_ema + self.energy_ema_alpha * raw_total

        tail = window[-self.include_last_k :] if self.include_last_k else np.empty(0)
        return np.concatenate([ratios, tail])
