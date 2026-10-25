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


def residual_correlation(Ya: np.ndarray, Yb: np.ndarray, r: int, method: str = "union") -> float:
    """Entrywise correlation of Ya, Yb after removing their top-r signal subspaces.

    Estimates the correlation of their noise; checkpoints of one run are not independent.

    method="union": remove the span of both copies' top-r singular vectors
    (up to 2r directions per side) from both. Least biased when the signal
    rotates between copies.
    method="own": each copy removes only its own top-r part. Biased low,
    more so under rotation; kept for comparison.
    """
    Ua, _, Vta = np.linalg.svd(Ya, full_matrices=False)
    Ub, _, Vtb = np.linalg.svd(Yb, full_matrices=False)
    if method == "own":
        Ra = _project_out(Ya, Ua[:, :r], Vta[:r].T)
        Rb = _project_out(Yb, Ub[:, :r], Vtb[:r].T)
    elif method == "union":
        Q = np.linalg.qr(np.hstack([Ua[:, :r], Ub[:, :r]]))[0]
        P = np.linalg.qr(np.hstack([Vta[:r].T, Vtb[:r].T]))[0]
        Ra, Rb = _project_out(Ya, Q, P), _project_out(Yb, Q, P)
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
