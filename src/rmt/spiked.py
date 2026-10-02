"""Spiked model: BBP transition, singular-value map, vector overlaps.

Convention: Y is m x n with m <= n, beta = m / n.
Noise model Y = X + Z / sqrt(n), Z_ij iid with mean 0, var 1
(i.e. Y already divided by sigma). Left vectors live in R^m.
"""
from __future__ import annotations

import numpy as np

# Tracy-Widom (beta=1) upper quantiles (Tracy & Widom 1996; Bornemann 2010)
TW1_QUANTILE = {0.95: 0.9793, 0.99: 2.0234}


def tw_edge_threshold(m: int, n: int, q: float = 0.99) -> float:
    """Finite-size threshold on the largest squared singular value of pure noise.

    Johnstone (2001) centring/scaling for real Wishart; exact only for Gaussian noise.
    """
    mu = (np.sqrt(n - 1) + np.sqrt(m)) ** 2
    s = (np.sqrt(n - 1) + np.sqrt(m)) * (1 / np.sqrt(n - 1) + 1 / np.sqrt(m)) ** (1 / 3)
    return float((mu + s * TW1_QUANTILE[q]) / n)


def bbp_threshold(beta: float) -> float:
    """Signal singular value below which a spike is undetectable."""
    return beta ** 0.25


def signal_from_observed(y: np.ndarray, beta: float) -> np.ndarray:
    """Invert y = sqrt((x + 1/x)(x + beta/x)) for x; NaN inside the bulk."""
    y = np.asarray(y, dtype=float)
    x = np.full_like(y, np.nan)
    ok = y > 1 + np.sqrt(beta)
    # y^2 = x^2 + 1 + beta + beta / x^2, a quadratic in x^2
    t = y[ok] ** 2 - beta - 1
    x[ok] = np.sqrt((t + np.sqrt(t ** 2 - 4 * beta)) / 2)
    return x


def overlap_left(x: np.ndarray, beta: float) -> np.ndarray:
    """Asymptotic squared cosine between observed and true left vector; 0 below BBP."""
    x = np.asarray(x, dtype=float)
    c2 = (x ** 4 - beta) / (x ** 4 + beta * x ** 2)
    return np.where(np.isfinite(c2) & (c2 > 0), c2, 0.0)


def overlap_right(x: np.ndarray, beta: float) -> np.ndarray:
    """Asymptotic squared cosine between observed and true right vector; 0 below BBP."""
    x = np.asarray(x, dtype=float)
    c2 = (x ** 4 - beta) / (x ** 4 + x ** 2)
    return np.where(np.isfinite(c2) & (c2 > 0), c2, 0.0)
