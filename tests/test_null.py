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


# bias checks use spikes near the BBP edge, where the residual method matters
WEAK = np.array([3.0, 2.0, 1.5, 1.2, 1.0, 0.85])


def rotated_pair(x, rho, seed, c2=0.7):
    """Like correlated_pair, but Yb's directions have squared overlap c2 with Ya's."""
    rng = np.random.default_rng(seed)
    k = len(x)
    B = np.linalg.qr(rng.standard_normal((M, 2 * k)))[0]
    C = np.linalg.qr(rng.standard_normal((N, 2 * k)))[0]
    U, Uperp, V, Vperp = B[:, :k], B[:, k:], C[:, :k], C[:, k:]
    Ub = np.sqrt(c2) * U + np.sqrt(1 - c2) * Uperp
    Vb = np.sqrt(c2) * V + np.sqrt(1 - c2) * Vperp
    Za = rng.standard_normal((M, N)) / np.sqrt(N)
    Zb = rho * Za + np.sqrt(1 - rho ** 2) * rng.standard_normal((M, N)) / np.sqrt(N)
    return (U * x) @ V.T + Za, (Ub * x) @ Vb.T + Zb


def test_own_method_matches_rank_r_removal():
    Ya, Yb = correlated_pair(WEAK, 0.5, seed=0)
    k = len(WEAK)

    def resid(Y):
        U, s, Vt = np.linalg.svd(Y, full_matrices=False)
        R = (Y - (U[:, :k] * s[:k]) @ Vt[:k]).ravel()
        return R - R.mean()
    Ra, Rb = resid(Ya), resid(Yb)
    old = Ra @ Rb / np.sqrt((Ra @ Ra) * (Rb @ Rb))
    assert residual_correlation(Ya, Yb, r=k, method="own") == pytest.approx(old, abs=1e-10)


def test_unknown_method_raises():
    Ya, Yb = correlated_pair(WEAK, 0.5, seed=0)
    with pytest.raises(ValueError):
        residual_correlation(Ya, Yb, r=2, method="nope")


@pytest.mark.parametrize("rho", [0.5, 0.8])
def test_union_bias_small_same_spikes(rho):
    # mean over seeds; one draw has sd ~4e-4
    errs = [residual_correlation(*correlated_pair(WEAK, rho, seed=s), r=len(WEAK)) - rho
            for s in range(8)]
    assert abs(np.mean(errs)) < 0.001


@pytest.mark.parametrize("rho", [0.5, 0.8])
def test_union_less_biased_than_own_under_rotation(rho):
    union, own = [], []
    for s in range(2):
        Ya, Yb = rotated_pair(WEAK, rho, seed=s)
        union.append(residual_correlation(Ya, Yb, r=len(WEAK), method="union") - rho)
        own.append(residual_correlation(Ya, Yb, r=len(WEAK), method="own") - rho)
    assert abs(np.mean(union)) < abs(np.mean(own))


def _old_null(x_a, x_b, m, n, rho, trials=20, rng=None, window=2, n_bottom=40):
    """Frozen copy of simulated_cross_overlap_null before top_window was added."""
    from rmt.overlap import squared_overlaps, windowed_overlap
    rng = rng or np.random.default_rng(0)
    x_a = np.nan_to_num(np.asarray(x_a, float))
    x_b = np.nan_to_num(np.asarray(x_b, float))
    k = len(x_a)
    top = np.zeros((trials, k))
    bot = np.zeros(trials)
    for t in range(trials):
        U = np.linalg.qr(rng.standard_normal((m, k)))[0]
        V = np.linalg.qr(rng.standard_normal((n, k)))[0]
        Za = rng.standard_normal((m, n)) / np.sqrt(n)
        Zb = rho * Za + np.sqrt(1 - rho ** 2) * rng.standard_normal((m, n)) / np.sqrt(n)
        Ua = np.linalg.svd((U * x_a) @ V.T + Za, full_matrices=False)[0]
        Ub = np.linalg.svd((U * x_b) @ V.T + Zb, full_matrices=False)[0]
        O = squared_overlaps(Ua, Ub)
        top[t] = np.diag(O)[:k]
        bot[t] = np.mean([windowed_overlap(O, i, window) for i in range(m - n_bottom, m)])
    return (top.mean(0), np.percentile(top, 2.5, 0), np.percentile(top, 97.5, 0),
            float(bot.mean()), float(np.percentile(bot, 97.5)))


# small sizes: these tests check bookkeeping, not asymptotics
M_S, N_S, N_BOTTOM_S = 80, 200, 20


@pytest.mark.parametrize("kwargs", [{}, {"top_window": 0}])
def test_top_window_0_reproduces_old_null(kwargs):
    new = simulated_cross_overlap_null(SPIKES, SPIKES, M_S, N_S, rho=0.5, trials=4,
                                       rng=np.random.default_rng(3), window=WINDOW,
                                       n_bottom=N_BOTTOM_S, **kwargs)
    old = _old_null(SPIKES, SPIKES, M_S, N_S, rho=0.5, trials=4,
                    rng=np.random.default_rng(3), window=WINDOW, n_bottom=N_BOTTOM_S)
    for a, b in zip(new, old):
        np.testing.assert_array_equal(a, b)


def test_top_window_matches_windowed_overlap(monkeypatch):
    import rmt.null
    from rmt.overlap import squared_overlaps, windowed_overlap
    captured = []

    def capture(Ua, Ub):
        O = squared_overlaps(Ua, Ub)
        captured.append(O)
        return O
    monkeypatch.setattr(rmt.null, "squared_overlaps", capture)

    w, k = 2, len(SPIKES)
    trials = 1  # one trial: mean and both percentiles equal the per-trial statistic
    top_mean, top_lo, top_hi, _, _ = simulated_cross_overlap_null(
        SPIKES, SPIKES, M_S, N_S, rho=0.5, trials=trials, rng=np.random.default_rng(4),
        window=WINDOW, n_bottom=N_BOTTOM_S, top_window=w)
    assert len(captured) == trials
    O = captured[0]
    expected = np.array([windowed_overlap(O, i, w) for i in range(k)])
    for a in (top_mean, top_lo, top_hi):
        np.testing.assert_array_equal(a, expected)
    # edge truncation: direction 0 sums columns 0..w only
    assert expected[0] == O[0, :w + 1].sum()
    # and the window actually differs from the diagonal
    assert np.all(expected >= np.diag(O)[:k]) and np.any(expected > np.diag(O)[:k])
