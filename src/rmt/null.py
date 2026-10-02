"""Noise correlation between copies and a parametric null for cross-copy overlap.

Convention as in rmt.spiked: Y is m x n, m <= n, noise entries var 1/n.
"""
from __future__ import annotations

import numpy as np

from rmt.overlap import squared_overlaps, windowed_overlap


def residual_correlation(Ya: np.ndarray, Yb: np.ndarray, r: int) -> float:
    """Entrywise correlation of Ya, Yb after removing each one's own top-r SVD part.

    Estimates the correlation of their noise; checkpoints of one run are not independent.
    """
    def resid(Y):
        U, s, Vt = np.linalg.svd(Y, full_matrices=False)
        return Y - (U[:, :r] * s[:r]) @ Vt[:r]
    Ra, Rb = resid(Ya).ravel(), resid(Yb).ravel()
    Ra = Ra - Ra.mean()
    Rb = Rb - Rb.mean()
    return float(Ra @ Rb / np.sqrt((Ra @ Ra) * (Rb @ Rb)))


def simulated_cross_overlap_null(x_a, x_b, m, n, rho, trials=20, rng=None, window=2, n_bottom=40):
    """Simulated null for cross-copy overlap: fixed spikes in noise with correlation rho.

    Returns (top_mean, top_lo, top_hi, bottom_mean, bottom_hi): diagonal squared
    overlaps of the top-k directions (mean, 2.5%, 97.5%) and windowed overlap of
    the bottom n_bottom directions (mean, 97.5%).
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
        top[t] = np.diag(O)[:k]
        bot[t] = np.mean([windowed_overlap(O, i, window) for i in range(m - n_bottom, m)])
    return (top.mean(0), np.percentile(top, 2.5, 0), np.percentile(top, 97.5, 0),
            float(bot.mean()), float(np.percentile(bot, 97.5)))
