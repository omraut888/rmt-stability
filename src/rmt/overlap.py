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


def iid_floor(m: int, n_bottom: int, w: int, n_cols: int | None = None) -> float:
    """Expected mean windowed overlap of the bottom n_bottom directions if the bases were random.

    For Haar-random bases E|<u_i, v_j>|^2 = 1/m, so direction i's expected overlap is its window
    size / m. windowed_overlap truncates the window at the end of the spectrum, so the last w
    directions have smaller windows: for n_bottom = 40 and w = 2 the mean size is 197/40 = 4.925,
    not 2w + 1 = 5.
    """
    n_cols = m if n_cols is None else n_cols
    sizes = [min(n_cols, i + w + 1) - max(0, i - w) for i in range(m - n_bottom, m)]
    return float(np.mean(sizes)) / m
