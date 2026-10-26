"""Noise correlation between copies and a parametric null for cross-copy overlap.

Convention as in rmt.spiked: Y is m x n, m <= n, noise entries var 1/n.
"""
from __future__ import annotations

import numpy as np

from rmt.overlap import squared_overlaps, windowed_overlap


def _project_out(Y: np.ndarray, Q: np.ndarray, P: np.ndarray) -> np.ndarray:
    """(I - QQ^T) Y (I - PP^T) for column-orthonormal Q, P."""
    Y = Y - Q @ (Q.T @ Y)
    return Y - (Y @ P) @ P.T


def _union_residuals(Ya, Yb, r):
    """(Ra, Rb, Q, P): Ya, Yb with the span of both copies' top-r singular vectors removed."""
    Ua, _, Vta = np.linalg.svd(Ya, full_matrices=False)
    Ub, _, Vtb = np.linalg.svd(Yb, full_matrices=False)
    Q = np.linalg.qr(np.hstack([Ua[:, :r], Ub[:, :r]]))[0]
    P = np.linalg.qr(np.hstack([Vta[:r].T, Vtb[:r].T]))[0]
    return _project_out(Ya, Q, P), _project_out(Yb, Q, P), Q, P


def residual_correlation(Ya: np.ndarray, Yb: np.ndarray, r: int, method: str = "union") -> float:
    """Entrywise correlation of Ya, Yb after removing their top-r signal subspaces.

    Estimates the correlation of their noise; checkpoints of one run are not independent.

    method="union": remove the span of both copies' top-r singular vectors
    (up to 2r directions per side) from both. Least biased when the signal
    rotates between copies.
    method="own": each copy removes only its own top-r part. Biased low,
    more so under rotation; kept for comparison.
    """
    if method == "own":
        Ua, _, Vta = np.linalg.svd(Ya, full_matrices=False)
        Ub, _, Vtb = np.linalg.svd(Yb, full_matrices=False)
        Ra = _project_out(Ya, Ua[:, :r], Vta[:r].T)
        Rb = _project_out(Yb, Ub[:, :r], Vtb[:r].T)
    elif method == "union":
        Ra, Rb, _, _ = _union_residuals(Ya, Yb, r)
    else:
        raise ValueError(f"unknown method {method!r}")
    Ra, Rb = Ra.ravel(), Rb.ravel()
    Ra = Ra - Ra.mean()
    Rb = Rb - Rb.mean()
    return float(Ra @ Rb / np.sqrt((Ra @ Ra) * (Rb @ Rb)))


def simulated_cross_overlap_null(x_a, x_b, m, n, rho, trials=20, rng=None, window=2, n_bottom=40,
                                 top_window=0):
    """Simulated null for cross-copy overlap: fixed spikes in noise with correlation rho.

    Returns (top_mean, top_lo, top_hi, bottom_mean, bottom_hi): windowed overlap
    (half-width top_window) of the top-k directions (mean, 2.5%, 97.5%) and
    windowed overlap (half-width window) of the bottom n_bottom directions
    (mean, 97.5%). top_window=0 is the diagonal squared overlap; set it to match
    the observed-side statistic.
    """
    rng = rng or np.random.default_rng(0)
    x_a = np.nan_to_num(np.asarray(x_a, float))
    x_b = np.nan_to_num(np.asarray(x_b, float))
    k = len(x_a)
    top = np.zeros((trials, k))
    bot = np.zeros(trials)
    for t in range(trials):
        # same directions in both copies, noise correlated at rho
        U = np.linalg.qr(rng.standard_normal((m, k)))[0]
        V = np.linalg.qr(rng.standard_normal((n, k)))[0]
        Za = rng.standard_normal((m, n)) / np.sqrt(n)
        Zb = rho * Za + np.sqrt(1 - rho ** 2) * rng.standard_normal((m, n)) / np.sqrt(n)
        Ua = np.linalg.svd((U * x_a) @ V.T + Za, full_matrices=False)[0]
        Ub = np.linalg.svd((U * x_b) @ V.T + Zb, full_matrices=False)[0]
        O = squared_overlaps(Ua, Ub)
        top[t] = [windowed_overlap(O, i, top_window) for i in range(k)]
        bot[t] = np.mean([windowed_overlap(O, i, window) for i in range(m - n_bottom, m)])
    return (top.mean(0), np.percentile(top, 2.5, 0), np.percentile(top, 97.5, 0),
            float(bot.mean()), float(np.percentile(bot, 97.5)))


def _complement(Q: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the orthogonal complement of column-orthonormal Q."""
    return np.linalg.qr(Q, mode="complete")[0][:, Q.shape[1]:]


def shared_permutation(Ra, Rb, rng):
    """Ra, Rb with the same random row permutation and the same random column permutation."""
    rows = rng.permutation(Ra.shape[0])
    cols = rng.permutation(Ra.shape[1])
    return Ra[np.ix_(rows, cols)], Rb[np.ix_(rows, cols)]


def resampled_cross_overlap_null(Ya, Yb, x_a, x_b, r, trials=20, rng=None, window=2, top_window=0,
                                 n_bottom=40):
    """Cross-copy overlap null built from the observed noise instead of Gaussian noise.

    The union residuals (as in residual_correlation) keep the copies' own noise
    and its correlation. They are expressed in bases of the complements of the
    removed q row and p column directions, giving a full-rank (m - q) x (n - p)
    pair; in the original coordinates the shared removed subspace would give
    both copies the same exact null directions and fake bottom overlap near 1.
    Each copy is scaled to entry variance 1/n (sd estimated with the removed
    directions as lost degrees of freedom), the units of simulated_cross_overlap_null,
    so x_a, x_b are spike strengths in units of noise sd * sqrt(n).

    Per trial: a shared row and column permutation of the pair, spikes x_a, x_b
    planted along the same random directions in both copies, then the statistics
    of simulated_cross_overlap_null. Overlaps are unchanged by a shared rotation
    and the spike directions are Haar, so the permutation does not change the
    null's distribution; trial-to-trial variation comes from the spike directions
    while the noise realisation stays fixed.

    Returns (top_mean, top_lo, top_hi, bottom_mean, bottom_hi) as simulated_cross_overlap_null.
    """
    rng = rng or np.random.default_rng(0)
    x_a = np.nan_to_num(np.asarray(x_a, float))
    x_b = np.nan_to_num(np.asarray(x_b, float))
    k = len(x_a)
    n = Ya.shape[1]
    Ra, Rb, Q, P = _union_residuals(Ya, Yb, r)
    B, C = _complement(Q), _complement(P)
    Ra, Rb = B.T @ Ra @ C, B.T @ Rb @ C
    Ra = Ra / np.sqrt(n * np.mean(Ra ** 2))
    Rb = Rb / np.sqrt(n * np.mean(Rb ** 2))
    m_r, n_r = Ra.shape
    top = np.zeros((trials, k))
    bot = np.zeros(trials)
    for t in range(trials):
        Na, Nb = shared_permutation(Ra, Rb, rng)
        U = np.linalg.qr(rng.standard_normal((m_r, k)))[0]
        V = np.linalg.qr(rng.standard_normal((n_r, k)))[0]
        Ua = np.linalg.svd((U * x_a) @ V.T + Na, full_matrices=False)[0]
        Ub = np.linalg.svd((U * x_b) @ V.T + Nb, full_matrices=False)[0]
        O = squared_overlaps(Ua, Ub)
        top[t] = [windowed_overlap(O, i, top_window) for i in range(k)]
        bot[t] = np.mean([windowed_overlap(O, i, window) for i in range(m_r - n_bottom, m_r)])
    return (top.mean(0), np.percentile(top, 2.5, 0), np.percentile(top, 97.5, 0),
            float(bot.mean()), float(np.percentile(bot, 97.5)))
