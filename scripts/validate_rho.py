"""T5: does residual_correlation recover the true noise correlation, and does
the simulated null match observed cross-overlap under correlated noise?"""
import json
from pathlib import Path

import numpy as np

from rmt.null import residual_correlation, simulated_cross_overlap_null
from rmt.overlap import squared_overlaps

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "synthetic"

rng = np.random.default_rng(7)
m, n = 768, 3072
beta = m / n
xs = np.array([3.0, 2.0, 1.5, 1.2, 1.0, 0.85])
k = len(xs)
U = np.linalg.qr(rng.standard_normal((m, k)))[0]
V = np.linalg.qr(rng.standard_normal((n, k)))[0]
X = (U * xs) @ V.T
out = {}
for rho in [0.0, 0.3, 0.5, 0.8, 0.95]:
    Za = rng.standard_normal((m, n)) / np.sqrt(n)
    Zb = rho * Za + np.sqrt(1 - rho ** 2) * rng.standard_normal((m, n)) / np.sqrt(n)
    Ya, Yb = X + Za, X + Zb
    rho_hat = residual_correlation(Ya, Yb, r=k)
    Ua = np.linalg.svd(Ya, full_matrices=False)[0]
    Ub = np.linalg.svd(Yb, full_matrices=False)[0]
    obs = np.diag(squared_overlaps(Ua[:, :k], Ub[:, :k]))
    # bottom-direction outputs unused here
    mu, lo, hi, _, _ = simulated_cross_overlap_null(xs, xs, m, n, rho_hat, trials=20, rng=rng)
    inside = float(np.mean((obs >= lo) & (obs <= hi)))
    out[rho] = dict(rho_hat=rho_hat, obs=obs.tolist(), null_mean=mu.tolist(), frac_inside_band=inside)
    print(f"rho {rho:.2f} -> rho_hat {rho_hat:.3f} | obs {np.round(obs, 3)} | null {np.round(mu, 3)} | inside95 {inside:.2f}")

OUT_DIR.mkdir(parents=True, exist_ok=True)
with open(OUT_DIR / "synthetic_validation_rho.json", "w") as f:
    json.dump(out, f, indent=2)
