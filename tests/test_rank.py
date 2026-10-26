import numpy as np
import pytest

from rmt.rank import parallel_analysis_rank

M, N = 200, 800
SPIKES = np.array([5.0, 4.0, 3.0, 2.5, 2.0, 1.5])


# 20 shuffles: pure noise gives r >= 1 about 1 time in 21, so allow 1
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pure_gaussian_noise_rank_near_zero(seed):
    rng = np.random.default_rng(seed)
    r, _ = parallel_analysis_rank(rng.standard_normal((M, N)) / np.sqrt(N),
                                  rng=np.random.default_rng(100 + seed))
    assert r <= 1


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pure_t3_noise_rank_near_zero(seed):
    rng = np.random.default_rng(seed)
    Z = rng.standard_t(3, (M, N)) / np.sqrt(3) / np.sqrt(N)
    r, _ = parallel_analysis_rank(Z, rng=np.random.default_rng(100 + seed))
    assert r <= 1


def test_recovers_planted_spikes():
    rng = np.random.default_rng(0)
    k = len(SPIKES)
    U = np.linalg.qr(rng.standard_normal((M, k)))[0]
    V = np.linalg.qr(rng.standard_normal((N, k)))[0]
    Y = (U * SPIKES) @ V.T + rng.standard_normal((M, N)) / np.sqrt(N)
    r, edge = parallel_analysis_rank(Y, rng=np.random.default_rng(1))
    assert r == k
    s = np.linalg.svd(Y, compute_uv=False)
    assert s[k - 1] > edge > s[k]
