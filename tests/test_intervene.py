import numpy as np
import pytest

from rmt.intervene import INTERVENTIONS, draw, n_treated

R = 6
DOSES = [0.1, 0.25, 0.5, 1.0]


def spiked(m, n, seed=0):
    """Six spikes in Gaussian noise, m x n."""
    rng = np.random.default_rng(seed)
    U = np.linalg.qr(rng.standard_normal((m, R)))[0]
    V = np.linalg.qr(rng.standard_normal((n, R)))[0]
    x = np.array([8.0, 6.0, 5.0, 4.0, 3.0, 2.5])
    return (U * x) @ V.T + rng.standard_normal((m, n)) / np.sqrt(n)


@pytest.fixture(scope="module", params=[(96, 96), (96, 384)], ids=["square", "rect"])
def case(request):
    m, n = request.param
    W = spiked(m, n)
    return W, np.linalg.svd(W, full_matrices=False)


def tol(W):
    return 1e-10 * np.linalg.norm(W, 2)


@pytest.mark.parametrize("dose", DOSES)
def test_bulk_randomization_preserves_singular_values(case, dose):
    W, (U, s, Vt) = case
    d = draw(W, R, dose, seed=1, svd=(U, s, Vt))
    assert np.abs(np.linalg.svd(d.bulk, compute_uv=False) - s).max() < tol(W)


@pytest.mark.parametrize("dose", DOSES)
def test_top_and_untreated_bulk_pairs_unchanged(case, dose):
    W, (U, s, Vt) = case
    V = Vt.T
    d = draw(W, R, dose, seed=2, svd=(U, s, Vt))
    kept = np.setdiff1d(np.arange(W.shape[0]), d.treated)
    assert set(range(R)) <= set(kept)
    # W' v_i = s_i u_i and W'^T u_i = s_i v_i for every kept pair
    assert np.abs(d.bulk @ V[:, kept] - U[:, kept] * s[kept]).max() < tol(W)
    assert np.abs(d.bulk.T @ U[:, kept] - V[:, kept] * s[kept]).max() < tol(W)


def test_treated_pairs_are_replaced(case):
    W, (U, s, Vt) = case
    d = draw(W, R, 1.0, seed=3, svd=(U, s, Vt))
    B = d.treated
    Ub, _, _ = np.linalg.svd(d.bulk, full_matrices=False)
    # the treated directions no longer match one-to-one: mean squared overlap of old with new is ~1/(m - r)
    overlap = (U[:, B].T @ Ub[:, B]) ** 2
    assert np.diag(overlap).mean() < 0.1


@pytest.mark.parametrize("dose", DOSES)
def test_subspace_noise_orthogonal_to_top_r(case, dose):
    W, (U, s, Vt) = case
    d = draw(W, R, dose, seed=4, svd=(U, s, Vt))
    E = d.subspace - W
    assert np.abs(U[:, :R].T @ E).max() < 1e-12 * np.linalg.norm(E)
    assert np.abs(E @ Vt[:R].T).max() < 1e-12 * np.linalg.norm(E)
    # isotropic noise is not restricted
    Ei = d.isotropic - W
    assert np.linalg.norm(U[:, :R].T @ Ei) > 0.1 * np.linalg.norm(Ei) * np.sqrt(R / W.shape[0])


@pytest.mark.parametrize("dose", DOSES)
def test_matched_norms_exact(case, dose):
    W, svd = case
    d = draw(W, R, dose, seed=5, svd=svd)
    target = np.linalg.norm(d.bulk - W)
    assert d.norm == pytest.approx(target, rel=1e-14)
    for name in ("subspace", "isotropic"):
        assert np.linalg.norm(d[name] - W) == pytest.approx(target, rel=1e-12)


@pytest.mark.parametrize("dose", DOSES)
def test_dose_subset_size(case, dose):
    W, svd = case
    m = W.shape[0]
    d = draw(W, R, dose, seed=6, svd=svd)
    assert len(d.treated) == n_treated(m, R, dose) == int(np.floor(dose * (m - R) + 0.5))
    assert len(np.unique(d.treated)) == len(d.treated)
    assert d.treated.min() >= R and d.treated.max() < m
    if dose == 1.0:
        assert np.array_equal(d.treated, np.arange(R, m))


def test_n_treated_rounds_halves_up():
    assert n_treated(768, 141, 0.5) == 314  # 313.5
    assert n_treated(768, 143, 0.5) == 313  # 312.5 -> 313, not banker's 312
    assert n_treated(768, 140, 0.1) == 63   # 62.8


def test_seed_reproducible_and_distinct(case):
    W, svd = case
    a, b, c = (draw(W, R, 0.5, seed=sd, svd=svd) for sd in (7, 7, 8))
    for name in INTERVENTIONS:
        assert np.array_equal(a[name], b[name])
        assert not np.array_equal(a[name], c[name])
    assert np.array_equal(a.treated, b.treated)


def test_svd_argument_optional(case):
    W, svd = case
    a, b = draw(W, R, 0.25, seed=9, svd=svd), draw(W, R, 0.25, seed=9)
    assert np.allclose(a.bulk, b.bulk, atol=tol(W))


def test_r_zero_rotates_whole_matrix():
    W = np.random.default_rng(0).standard_normal((64, 256)) / 16
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    d = draw(W, 0, 1.0, seed=10, svd=(U, s, Vt))
    assert np.array_equal(d.treated, np.arange(64))
    assert np.abs(np.linalg.svd(d.bulk, compute_uv=False) - s).max() < tol(W)
    # at r = 0 the subspace noise is unrestricted: same norm as isotropic
    assert np.linalg.norm(d.subspace - W) == pytest.approx(np.linalg.norm(d.isotropic - W), rel=1e-12)


def test_empty_bulk_is_no_op():
    W = spiked(32, 64)
    d = draw(W, 32, 1.0, seed=11)
    assert len(d.treated) == 0 and d.norm == 0.0
    for name in INTERVENTIONS:
        assert np.array_equal(d[name], W)


def test_rejects_unoriented():
    with pytest.raises(ValueError):
        draw(np.zeros((10, 5)), 0, 1.0, seed=0)
