import numpy as np
import pytest
from scipy import integrate

from rmt.mp import estimate_sigma, ks_vs_mp, mp_cdf, mp_edges, mp_median, mp_pdf, orient

M, N = 768, 3072
SIGMA = 0.02
BETAS = [0.1, 0.25, 0.5, 1.0]


@pytest.fixture(scope="module")
def noise_sv():
    rng = np.random.default_rng(0)
    Y = SIGMA * rng.standard_normal((M, N))
    return np.linalg.svd(Y, compute_uv=False)


@pytest.mark.parametrize(
    "shape, flipped",
    [((3, 5), False), ((5, 3), True), ((4, 4), False)],
)
def test_orient(shape, flipped):
    W = np.arange(np.prod(shape), dtype=float).reshape(shape)
    Y, t = orient(W)
    assert Y.shape[0] <= Y.shape[1]
    assert t is flipped
    np.testing.assert_array_equal(Y, W.T if flipped else W)


@pytest.mark.parametrize("beta", BETAS)
def test_mp_pdf_integrates_to_one(beta):
    a, b = mp_edges(beta)
    # beta = 1: integrable 1/sqrt(x) blow-up at 0
    val, _ = integrate.quad(lambda t: mp_pdf(np.array([t]), beta)[0], a, b, limit=200)
    assert val == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("beta", BETAS)
def test_mp_median_inside_support(beta):
    a, b = mp_edges(beta)
    assert a < mp_median(beta) < b


def test_estimate_sigma_pure_noise(noise_sv):
    assert estimate_sigma(noise_sv, M, N) == pytest.approx(SIGMA, rel=0.01)


def test_ks_small_for_pure_noise(noise_sv):
    sigma = estimate_sigma(noise_sv, M, N)
    sq = (noise_sv / (sigma * np.sqrt(N))) ** 2
    assert ks_vs_mp(sq, M / N) < 0.02


def ks_uncached(sq_sv, beta, grid=400):
    """ks_vs_mp as it was before the MP CDF grid was cached."""
    a, b = mp_edges(beta)
    xs = np.linspace(a, b, grid)
    theo = np.array([mp_cdf(x, beta) for x in xs])
    emp = np.searchsorted(np.sort(sq_sv), xs, side="right") / len(sq_sv)
    return float(np.max(np.abs(emp - theo)))


@pytest.mark.parametrize("m, n, spikes", [(768, 768, 0), (768, 3072, 0), (768, 3072, 6), (300, 1200, 6)])
def test_cached_ks_matches_uncached(m, n, spikes):
    rng = np.random.default_rng(m + n + spikes)
    Y = rng.standard_normal((m, n)) / np.sqrt(n)
    if spikes:
        U = np.linalg.qr(rng.standard_normal((m, spikes)))[0]
        V = np.linalg.qr(rng.standard_normal((n, spikes)))[0]
        Y += (U * np.linspace(3.0, 0.85, spikes)) @ V.T
    sq = np.linalg.svd(Y, compute_uv=False) ** 2
    ref = ks_uncached(sq, m / n)
    # first call may fill the cache, second must read it
    for _ in range(2):
        assert abs(ks_vs_mp(sq, m / n) - ref) <= 1e-12
