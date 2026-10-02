"""Check the RMT machinery on synthetic matrices where the truth is known.

Shape matches Pythia-160m mlp.dense_h_to_4h (3072 x 768, oriented 768 x 3072).

T1  pure noise: MP fit (KS) and noise-level recovery
T2  planted spikes: observed singular values and vector overlaps vs theory
T3  two independent noisy copies of one signal: cross-overlap = c_a^2 * c_b^2
T4  correlated noise across copies: theory under-predicts cross-overlap and
    bulk-vector overlap rises above the 1/m floor, so the bulk measures noise
    correlation. The real pipeline depends on this control.
"""
import json
from pathlib import Path

import numpy as np

from rmt.mp import estimate_sigma, ks_vs_mp, mp_edges
from rmt.overlap import squared_overlaps, windowed_overlap
from rmt.spiked import bbp_threshold, overlap_left, signal_from_observed, tw_edge_threshold

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "synthetic"

rng = np.random.default_rng(20261001)
m, n = 768, 3072
beta = m / n
sigma = 0.02  # arbitrary entry scale, must be recovered
results = {}


def noise():
    return sigma * rng.standard_normal((m, n))


def svd(Y):
    U, s, Vt = np.linalg.svd(Y, full_matrices=False)
    return U, s, Vt


# T1
Y = noise()
_, s, _ = svd(Y)
sig_hat = estimate_sigma(s, m, n)
lam = (s / (sig_hat * np.sqrt(n))) ** 2
results["T1"] = {
    "sigma_true": sigma, "sigma_hat": sig_hat,
    "rel_err": abs(sig_hat - sigma) / sigma,
    "ks_vs_mp": ks_vs_mp(lam, beta),
    "max_eig": float(lam.max()),
    "mp_edge": mp_edges(beta)[1],
    "tw99_threshold": tw_edge_threshold(m, n, 0.99),
}

# T2
# X = sum_k x_k * sigma*sqrt(n) * u_k v_k^T, so in noise-normalised units
# the k-th signal singular value is x_k
xs = np.array([3.0, 2.0, 1.5, 1.2, 1.0, 0.85, 0.6])  # last one below BBP (0.707)
k = len(xs)
Utrue = np.linalg.qr(rng.standard_normal((m, k)))[0]
Vtrue = np.linalg.qr(rng.standard_normal((n, k)))[0]
X = (Utrue * (xs * sigma * np.sqrt(n))) @ Vtrue.T


def spiked_copy(Z):
    U, s, Vt = svd(X + Z)
    sh = estimate_sigma(s, m, n)
    y = s / (sh * np.sqrt(n))
    return U, y, Vt.T


trials = 20
emp_c2 = np.zeros((trials, k))
emp_y = np.zeros((trials, k))
for t in range(trials):
    U, y, V = spiked_copy(noise())
    O = squared_overlaps(Utrue, U)
    emp_c2[t] = O.max(axis=1)
    emp_y[t] = y[:k]
pred_y = np.where(xs > bbp_threshold(beta),
                  np.sqrt((xs + 1 / xs) * (xs + beta / xs)), np.nan)
results["T2"] = {
    "x": xs.tolist(),
    "bbp_threshold": bbp_threshold(beta),
    "y_pred": pred_y.tolist(),
    "y_emp_mean": emp_y.mean(0).tolist(),
    "c2_left_pred": overlap_left(xs, beta).tolist(),
    "c2_left_emp_mean": emp_c2.mean(0).tolist(),
    "c2_left_emp_sd": emp_c2.std(0).tolist(),
    "x_recovered_from_y": signal_from_observed(emp_y.mean(0), beta).tolist(),
}


# T3 / T4
def cross_overlap(rho, trials=10):
    obs = np.zeros((trials, k))
    bulk = np.zeros(trials)
    for t in range(trials):
        Za = noise()
        Zb = rho * Za + np.sqrt(1 - rho ** 2) * noise()
        Ua, ya, _ = spiked_copy(Za)
        Ub, yb, _ = spiked_copy(Zb)
        O = squared_overlaps(Ua, Ub)
        obs[t] = [O[i, i] for i in range(k)]
        mid = np.arange(200, 600)  # deep-bulk indices
        bulk[t] = np.mean([windowed_overlap(O, i, 2) for i in mid])
    return obs.mean(0), bulk.mean()


c2 = overlap_left(xs, beta)
pred_cross = c2 * c2
for rho in [0.0, 0.5, 0.9]:
    obs, bulk = cross_overlap(rho)
    results[f"T3T4_rho{rho}"] = {
        "cross_pred_independent": pred_cross.tolist(),
        "cross_obs": obs.tolist(),
        "bulk_windowed_overlap_w2": bulk,
        "bulk_floor_if_random_(2w+1)/m": 5 / m,
    }

OUT_DIR.mkdir(parents=True, exist_ok=True)
with open(OUT_DIR / "synthetic_validation.json", "w") as f:
    json.dump(results, f, indent=2)

np.set_printoptions(precision=3, suppress=True)
print(f"T1 sigma rel err {results['T1']['rel_err']:.4f}  KS {results['T1']['ks_vs_mp']:.4f}"
      f"  max eig {results['T1']['max_eig']:.4f} | MP edge {results['T1']['mp_edge']:.4f}"
      f"  TW99 {results['T1']['tw99_threshold']:.4f}")
print("T2 x            ", xs)
print("   y pred       ", pred_y)
print("   y emp        ", emp_y.mean(0))
print("   c2 pred      ", overlap_left(xs, beta))
print("   c2 emp       ", emp_c2.mean(0))
print("   x recovered  ", signal_from_observed(emp_y.mean(0), beta))
for rho in [0.0, 0.5, 0.9]:
    r = results[f"T3T4_rho{rho}"]
    print(f"T3/4 rho={rho}: cross pred {np.array(r['cross_pred_independent'])}")
    print(f"              cross obs  {np.array(r['cross_obs'])}  bulk {r['bulk_windowed_overlap_w2']:.4f}"
          f" (floor {5/m:.4f})")
