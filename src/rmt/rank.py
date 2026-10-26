"""Rank selection by parallel analysis."""
from __future__ import annotations

import numpy as np


def parallel_analysis_rank(Y: np.ndarray, n_shuffles: int = 20, q: float = 0.99,
                           rng: np.random.Generator | None = None) -> tuple[int, float]:
    """(r, edge): number of singular values of Y above an entry-shuffled noise edge.

    Shuffling all entries keeps their marginal distribution, so heavy tails set
    the edge, and destroys low-rank structure. The edge is the q-quantile of the
    top singular value across shuffles. Signal energy stays in the shuffled
    entries, so strong spikes raise the edge slightly. With n_shuffles = 20 the
    0.99 quantile is close to the largest shuffle, so pure noise gives r >= 1
    about 1 time in 21, not 1 in 100.
    """
    rng = rng or np.random.default_rng(0)
    flat = Y.ravel()
    tops = [np.linalg.svd(rng.permutation(flat).reshape(Y.shape), compute_uv=False)[0]
            for _ in range(n_shuffles)]
    edge = float(np.quantile(tops, q))
    s = np.linalg.svd(Y, compute_uv=False)
    return int(np.sum(s > edge)), edge
