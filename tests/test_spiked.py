import numpy as np
import pytest

from rmt.overlap import squared_overlaps, windowed_overlap
from rmt.spiked import (
    bbp_threshold,
    overlap_left,
    signal_from_observed,
    tw_edge_threshold,
)

M, N = 768, 3072
BETA = M / N
SPIKES = np.array([3.0, 2.0, 1.5])


def planted(x, seed):
    """Y = U diag(x) V^T + Z / sqrt(n); returns (Y, U)."""
    rng = np.random.default_rng(seed)
    k = len(x)
    U = np.linalg.qr(rng.standard_normal((M, k)))[0]
    V = np.linalg.qr(rng.standard_normal((N, k)))[0]
    Z = rng.standard_normal((M, N)) / np.sqrt(N)
    return (U * x) @ V.T + Z, U


@pytest.fixture(scope="module")
def spiked_svd():
    Y, U = planted(SPIKES, seed=0)
    Uh, s, _ = np.linalg.svd(Y, full_matrices=False)
    return U, Uh, s


def test_left_overlaps_match_theory(spiked_svd):
    U, Uh, _ = spiked_svd
    k = len(SPIKES)
    emp = np.diag(squared_overlaps(U, Uh[:, :k]))
    np.testing.assert_allclose(emp, overlap_left(SPIKES, BETA), atol=0.02)


def test_observed_sv_match_bbp_map(spiked_svd):
    _, _, s = spiked_svd
    pred = np.sqrt((SPIKES + 1 / SPIKES) * (SPIKES + BETA / SPIKES))
    # finite-size fluctuations at 768 x 3072 are ~0.02
    np.testing.assert_allclose(s[: len(SPIKES)], pred, atol=0.03)


def test_signal_from_observed_recovers_x(spiked_svd):
    _, _, s = spiked_svd
    x_hat = signal_from_observed(s[: len(SPIKES)], BETA)
    np.testing.assert_allclose(x_hat, SPIKES, atol=0.03)


def test_subthreshold_spike_invisible():
    x = np.array([0.6])
    assert x[0] < bbp_threshold(BETA)
    Y, U = planted(x, seed=1)
    Uh = np.linalg.svd(Y, full_matrices=False)[0]
    assert squared_overlaps(U, Uh[:, :1])[0, 0] < 0.1


def test_pure_noise_below_tw_edge():
    rng = np.random.default_rng(2)
    Y = rng.standard_normal((M, N)) / np.sqrt(N)
    s = np.linalg.svd(Y, compute_uv=False)
    assert s[0] ** 2 < tw_edge_threshold(M, N, q=0.99)


@pytest.mark.parametrize("i, w", [(0, 0), (5, 2), (9, 3)])
def test_windowed_overlap_identity(i, w):
    assert windowed_overlap(np.eye(10), i, w) == pytest.approx(1.0)
