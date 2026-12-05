"""
Episodic memory for NRA-X (Stage 3).

Stores (representation, target) pairs from past steps and supports
nearest-neighbor recall: given a new representation, find the most
similar past episode and return what actually happened next that time.

Motivation, concretely: an online linear predictor's weights reflect
whatever regime it has seen *recently* — if the signal switches away
from a pattern and later switches back, the weights have since been
dragged toward the intervening regime and need to re-adapt from
scratch. Episodic recall doesn't have that problem: if the current
representation closely matches one seen before, the stored outcome is
returned directly, with no re-learning required.

Deliberately simple: linear-scan nearest neighbor over a bounded
(capped) buffer — no approximate-NN library, no vector database. At
this scale (thousands of episodes, single-digit-dimensional
representations) that's fast enough, and there's no evidence yet that
this needs to be more than this (see the project's "avoid unnecessary
abstractions" principle).
"""
from collections import deque

import numpy as np


class EpisodicMemory:
    def __init__(self, capacity: int = 500, similarity_threshold: float = 0.5) -> None:
        self.capacity = capacity
        self.similarity_threshold = similarity_threshold
        self._z_buffer: deque[np.ndarray] = deque(maxlen=capacity)
        self._target_buffer: deque[float] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._z_buffer)

    def store(self, z: np.ndarray, target: float) -> None:
        self._z_buffer.append(z.copy())
        self._target_buffer.append(float(target))

    def recall(self, z: np.ndarray) -> tuple[float | None, float]:
        """
        Returns (recalled_target, similarity) for the closest stored
        episode. similarity is in (0, 1], via exp(-distance) — bounded,
        monotonic in distance, no arbitrary scale to tune per-feature.
        Returns (None, similarity) if memory is empty or nothing is
        close enough (similarity below similarity_threshold) — the
        caller decides what "not close enough" means for its own use,
        this class doesn't silently substitute a low-confidence recall.
        """
        if not self._z_buffer:
            return None, 0.0
        Z = np.array(self._z_buffer)
        dists = np.linalg.norm(Z - z, axis=1)
        idx = int(np.argmin(dists))
        similarity = float(np.exp(-dists[idx]))
        if similarity < self.similarity_threshold:
            return None, similarity
        return float(self._target_buffer[idx]), similarity
