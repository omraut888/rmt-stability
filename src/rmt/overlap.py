"""Overlaps between singular bases."""
from __future__ import annotations

import numpy as np


def squared_overlaps(Ua: np.ndarray, Ub: np.ndarray) -> np.ndarray:
    """|<ua_i, ub_j>|^2 for column-orthonormal Ua, Ub."""
    return (Ua.T @ Ub) ** 2


def windowed_overlap(O: np.ndarray, i: int, w: int) -> float:
    """Overlap mass of reference direction i with comparison directions i-w..i+w.

    The window absorbs rotations among near-degenerate singular values.
    """
    lo, hi = max(0, i - w), min(O.shape[1], i + w + 1)
    return float(O[i, lo:hi].sum())
