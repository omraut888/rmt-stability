"""Marchenko-Pastur law and noise-level estimation.

Convention: Y is m x n with m <= n, beta = m / n.
Noise model Y = X + sigma Z, Z_ij iid with mean 0, var 1.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import integrate, optimize


def orient(W: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return (Y, transposed) with Y of shape m x n, m <= n."""
    if W.shape[0] <= W.shape[1]:
        return W, False
    return W.T, True


def mp_edges(beta: float) -> tuple[float, float]:
    """Support [a, b] of MP(beta), unit noise variance."""
    s = np.sqrt(beta)
    return (1 - s) ** 2, (1 + s) ** 2


def mp_pdf(lam: np.ndarray, beta: float) -> np.ndarray:
    """MP density of squared singular values."""
    a, b = mp_edges(beta)
    lam = np.asarray(lam, dtype=float)
    out = np.zeros_like(lam)
    inside = (lam > a) & (lam < b)
    x = lam[inside]
    out[inside] = np.sqrt((b - x) * (x - a)) / (2 * np.pi * beta * x)
    return out


def mp_cdf(x: float, beta: float) -> float:
    """MP CDF, by quadrature of the density."""
    a, b = mp_edges(beta)
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    val, _ = integrate.quad(lambda t: mp_pdf(np.array([t]), beta)[0], a, x, limit=200)
    return float(val)


def mp_median(beta: float) -> float:
    """Median of MP(beta)."""
    a, b = mp_edges(beta)
    return float(optimize.brentq(lambda x: mp_cdf(x, beta) - 0.5, a + 1e-12, b - 1e-12))


@lru_cache(maxsize=None)
def _mp_cdf_grid(beta: float, grid: int) -> tuple[np.ndarray, np.ndarray]:
    """(xs, MP CDF at xs) on an even grid over the support; quadrature runs once per (beta, grid)."""
    a, b = mp_edges(beta)
    xs = np.linspace(a, b, grid)
    theo = np.array([mp_cdf(x, beta) for x in xs])
    # cached arrays are shared between callers
    xs.flags.writeable = theo.flags.writeable = False
    return xs, theo


def ks_vs_mp(sq_sv: np.ndarray, beta: float, grid: int = 400) -> float:
    """KS distance between squared, noise-normalised singular values and MP(beta).

    Mass above the upper edge counts against the fit (outliers are deviation).
    """
    xs, theo = _mp_cdf_grid(float(beta), grid)
    emp = np.searchsorted(np.sort(sq_sv), xs, side="right") / len(sq_sv)
    return float(np.max(np.abs(emp - theo)))


def estimate_sigma(sv: np.ndarray, m: int, n: int) -> float:
    """Gavish-Donoho median estimate of per-entry noise sd.

    Robust to a few outliers; biased upward if much of the spectrum is signal.
    """
    beta = m / n
    return float(np.median(sv) / np.sqrt(n * mp_median(beta)))
