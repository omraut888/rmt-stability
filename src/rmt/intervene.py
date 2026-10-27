"""Interventions on one weight matrix for H5 (PREREGISTRATION.md, Amendment 4, A4.3).

W is oriented m x n, m <= n (rmt.mp.orient), with SVD W = U S V^T and singular
values descending. r is the TW99 outlier count; the bulk is indices r, ..., m-1
(0-based). One draw at dose d gives three modified matrices:

  (i)   bulk randomization: a uniform subset B of round(d (m - r)) bulk indices
        (halves round up); U_B and V_B are replaced by Haar-random orthonormal
        vectors orthogonal to the kept columns (top r and bulk outside B).
        W' = U' S V'^T: same singular values, same top-r and untreated bulk pairs.
  (ii)  subspace-matched noise: W + E, E = P_U⊥ G P_V⊥ with P_U⊥, P_V⊥ the
        projections off the top-r left and right singular subspaces.
  (iii) isotropic matched noise: W + G.

G is iid Gaussian, and both noises are rescaled to ||E||_F = ||W' - W||_F.
The seed sets B, the Haar bases and both noises; each gets its own child stream.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

INTERVENTIONS = ("bulk", "subspace", "isotropic")


def n_treated(m: int, r: int, dose: float) -> int:
    """k = round(dose * (m - r)), halves rounded up."""
    return int(np.floor(dose * (m - r) + 0.5))


def haar_complement(K: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k Haar-random orthonormal columns orthogonal to the orthonormal columns of K.

    QR of a Gaussian matrix projected off span(K), signs fixed so that R has a
    positive diagonal.
    """
    G = rng.standard_normal((K.shape[0], k))
    for _ in range(2):  # second pass removes the rounding left by the first
        G -= K @ (K.T @ G)
    Q, R = np.linalg.qr(G)
    return Q * np.sign(np.diag(R))


def _rescaled(E: np.ndarray, norm: float) -> np.ndarray:
    if norm == 0.0:
        return np.zeros_like(E)
    return E * (norm / np.linalg.norm(E))


@dataclass
class Draw:
    bulk: np.ndarray       # W'
    subspace: np.ndarray   # W + P_U⊥ G P_V⊥, matched norm
    isotropic: np.ndarray  # W + G, matched norm
    treated: np.ndarray    # B: sorted 0-based bulk indices
    norm: float            # ||W' - W||_F

    def __getitem__(self, intervention: str) -> np.ndarray:
        return getattr(self, intervention)


def draw(W: np.ndarray, r: int, dose: float, seed: int, svd=None) -> Draw:
    """One draw of all three interventions on W at the given dose.

    svd: (U, s, Vt) of W from np.linalg.svd(W, full_matrices=False), to reuse
    across draws.
    """
    m, n = W.shape
    if m > n:
        raise ValueError(f"W must be oriented m <= n, got {m} x {n}")
    if not 0 <= r <= m:
        raise ValueError(f"r = {r} outside [0, {m}]")
    U, s, Vt = svd if svd is not None else np.linalg.svd(W, full_matrices=False)
    V = Vt.T
    rng_bulk, rng_sub, rng_iso = (np.random.default_rng(c) for c in np.random.SeedSequence(seed).spawn(3))

    k = n_treated(m, r, dose)
    B = np.sort(rng_bulk.choice(np.arange(r, m), size=k, replace=False))
    kept = np.setdiff1d(np.arange(m), B)
    UB = haar_complement(U[:, kept], k, rng_bulk)
    VB = haar_complement(V[:, kept], k, rng_bulk)
    # W' = W - U_B S_B V_B^T + U'_B S_B V'_B^T leaves the kept part of W bit-for-bit
    W_bulk = W - (U[:, B] * s[B]) @ V[:, B].T + (UB * s[B]) @ VB.T
    norm = float(np.linalg.norm(W_bulk - W))

    Ur, Vr = U[:, :r], V[:, :r]
    G = rng_sub.standard_normal((m, n))
    E = G - Ur @ (Ur.T @ G)
    E -= (E @ Vr) @ Vr.T
    W_sub = W + _rescaled(E, norm)
    W_iso = W + _rescaled(rng_iso.standard_normal((m, n)), norm)
    return Draw(bulk=W_bulk, subspace=W_sub, isotropic=W_iso, treated=B, norm=norm)
