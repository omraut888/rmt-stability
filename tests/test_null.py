import numpy as np
import pytest

from rmt.null import residual_correlation, simulated_cross_overlap_null

M, N = 768, 3072
SPIKES = np.array([5.0, 4.0, 3.0, 2.5, 2.0, 1.5])
WINDOW = 2


def correlated_pair(x, rho, seed):
    """Two copies sharing spikes x, noise correlated at rho."""
    rng = np.random.default_rng(seed)
    k = len(x)
    U = np.linalg.qr(rng.standard_normal((M, k)))[0]
    V = np.linalg.qr(rng.standard_normal((N, k)))[0]
    X = (U * x) @ V.T
    Za = rng.standard_normal((M, N)) / np.sqrt(N)
    Zb = rho * Za + np.sqrt(1 - rho ** 2) * rng.standard_normal((M, N)) / np.sqrt(N)
    return X + Za, X + Zb


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.9])
def test_residual_correlation_recovers_rho(rho):
    Ya, Yb = correlated_pair(SPIKES, rho, seed=0)
    assert residual_correlation(Ya, Yb, r=len(SPIKES)) == pytest.approx(rho, abs=0.01)


@pytest.fixture(scope="module")
def null_rho09():
    # 5 trials keeps the suite fast
    return simulated_cross_overlap_null(
        SPIKES, SPIKES, M, N, rho=0.9, trials=5,
        rng=np.random.default_rng(1), window=WINDOW,
    )


def test_null_shapes_and_ordering(null_rho09):
    top_mean, top_lo, top_hi, bottom_mean, bottom_hi = null_rho09
    for a in (top_mean, top_lo, top_hi):
        assert a.shape == SPIKES.shape
    assert np.all(top_lo <= top_mean) and np.all(top_mean <= top_hi)
    assert bottom_hi >= bottom_mean


def test_correlated_noise_inflates_bottom_overlap(null_rho09):
    # iid noise: bottom directions are random, overlap ~ (2w + 1) / m
    floor = (2 * WINDOW + 1) / M
    assert null_rho09[3] > 5 * floor
