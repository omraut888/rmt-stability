"""Regime-gate thresholds (Amendment 1, criteria a and b) from Gaussian simulation.

For each oriented matrix shape (--shapes MxN ..., or every shape of a Pythia
model with --model, default 160m), simulate pure Gaussian noise
(entry variance 1/n) plus 6 spikes x = 3.0 / 2.0 / 1.5 / 1.2 / 1.0 / 0.85 along
random directions, and take the 99th percentile of each gate statistic:

  (a) bulk KS: sigma from the median singular value (Gavish-Donoho), squared
      normalised singular values at or below the TW99 threshold kept as the
      bulk, KS distance of the bulk to MP(beta) (rmt.mp.ks_vs_mp).
  (b) bulk-vector IPR: max(m * sum u^4, n * sum v^4) for the left and right
      singular vectors of the largest bulk singular value (the first at or
      below the TW99 edge, after the same normalisation as (a)). Scaled so a
      delocalised vector gives about 3; the gate is one-sided (only
      localisation fails it). Top vectors are not used: in trained transformers
      they can be legitimately localised (outlier features, massive activations).

A trained matrix passes (a) or (b) if its statistic is at or below the
threshold for its shape. The 95% CI on each percentile is from order statistics.

Shapes come from config.json only (no weights are read). For Pythia-160M,
hidden 768 and MLP 3072:
  768 x 768   Q, K, V (after splitting query_key_value), attention.dense
  768 x 3072  mlp.dense_h_to_4h (transposed), mlp.dense_4h_to_h
Pythia-160M writes regime_thresholds.json, another model
regime_thresholds_<model>.json, --shapes regime_thresholds_<shapes>.json
(--out overrides). Pythia-70M is 512 x 512 and 512 x 2048, Pythia-410M
1024 x 1024 and 1024 x 4096. The gate code reads every regime_thresholds*.json
and takes the thresholds for the matrix's shape (load_thresholds).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import binom

from pythia import config, shapes
from rmt.mp import estimate_sigma, ks_vs_mp, orient
from rmt.spiked import tw_edge_threshold

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "synthetic"

xs = np.array([3.0, 2.0, 1.5, 1.2, 1.0, 0.85])
Q = 0.99


def load_thresholds(needed=None):
    """{shape name: thresholds}, merged over every regime_thresholds*.json; a shape must not disagree across files."""
    out = {}
    for path in sorted(OUT_DIR.glob("regime_thresholds*.json")):
        with open(path) as f:
            for name, th in json.load(f)["thresholds"].items():
                if name in out and out[name] != th:
                    raise ValueError(f"thresholds for {name} differ between files ({path})")
                out[name] = th
    if needed is not None:
        missing = [s for s in needed if s not in out]
        if missing:
            raise FileNotFoundError(f"no regime thresholds for shapes {missing}; run derive_regime_thresholds.py")
        out = {s: out[s] for s in needed}
    return out


def parse_shape(name):
    m, n = (int(v) for v in name.split("x"))
    return name, (m, n)


def _normalised_sq_sv(s, m, n):
    """Squared singular values in MP units (sigma from the median singular value)."""
    return (s / estimate_sigma(s, m, n)) ** 2 / n


def bulk_ks(W):
    """Gate (a): KS distance of the median-normalised bulk (<= TW99) to MP."""
    Y, _ = orient(W)
    m, n = Y.shape
    lam = _normalised_sq_sv(np.linalg.svd(Y, compute_uv=False), m, n)
    return ks_vs_mp(lam[lam <= tw_edge_threshold(m, n, 0.99)], m / n)


def bulk_ipr(W):
    """Gate (b): max dimension-scaled IPR of the left and right vectors of the largest bulk singular value."""
    Y, _ = orient(W)
    m, n = Y.shape
    U, s, Vt = np.linalg.svd(Y, full_matrices=False)
    # singular values are sorted, so this is the first at or below the edge
    i = int(np.argmax(_normalised_sq_sv(s, m, n) <= tw_edge_threshold(m, n, 0.99)))
    return float(max(m * np.sum(U[:, i] ** 4), n * np.sum(Vt[i] ** 4)))


def quantile_ci(v, q=Q, level=0.95):
    """Order-statistic CI for the q-quantile of v."""
    v = np.sort(v)
    lo = int(binom.ppf((1 - level) / 2, len(v), q))
    hi = int(binom.ppf((1 + level) / 2, len(v), q))
    return float(v[max(lo - 1, 0)]), float(v[min(hi, len(v) - 1)])


def simulate(m, n, reps, rng):
    k = len(xs)
    ks, ipr = np.zeros(reps), np.zeros(reps)
    for t in range(reps):
        U = np.linalg.qr(rng.standard_normal((m, k)))[0]
        V = np.linalg.qr(rng.standard_normal((n, k)))[0]
        Y = (U * xs) @ V.T + rng.standard_normal((m, n)) / np.sqrt(n)
        ks[t], ipr[t] = bulk_ks(Y), bulk_ipr(Y)
    return ks, ipr


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--model", help="Pythia size, e.g. 70m, 160m, 410m (default 160m); shapes from config.json")
    g.add_argument("--shapes", nargs="+", metavar="MxN", help="oriented shapes, m <= n, e.g. 512x512 512x2048")
    p.add_argument("--out", help="output file name in results/synthetic/")
    args = p.parse_args()

    t0 = time.time()
    if args.shapes:
        shape_list = dict(parse_shape(s) for s in args.shapes)
        assert all(m <= n for m, n in shape_list.values()), "shapes must be oriented, m <= n"
        source, default_out = "shapes", "regime_thresholds_" + "_".join(shape_list) + ".json"
    else:
        model = args.model or "160m"
        shape_list = shapes(config(model))
        source = f"model pythia-{model}"
        default_out = "regime_thresholds.json" if model == "160m" else f"regime_thresholds_{model}.json"
    out_path = OUT_DIR / (args.out or default_out)
    print(f"{source}, shapes {list(shape_list)}, reps {args.reps}, seed {args.seed}, x {xs}, quantile {Q}")
    out = {}
    for i, (name, (m, n)) in enumerate(shape_list.items()):
        tc = time.time()
        # one generator per shape, so adding a shape leaves the others unchanged
        ks, ipr = simulate(m, n, args.reps, np.random.default_rng(args.seed + i))
        out[name] = dict(
            ks_q99=float(np.quantile(ks, Q)), ks_q99_ci95=quantile_ci(ks),
            ks_median=float(np.median(ks)), ks_max=float(ks.max()),
            ipr_q99=float(np.quantile(ipr, Q)), ipr_q99_ci95=quantile_ci(ipr),
            ipr_median=float(np.median(ipr)), ipr_max=float(ipr.max()),
            runtime_s=time.time() - tc)
        print(f"{name}: done in {out[name]['runtime_s']:.0f}s", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    settings = dict(reps=args.reps, seed=args.seed, x=xs.tolist(), quantile=Q, shapes=shape_list,
                    bulk="squared sv / (sigma_hat^2 n) <= TW99", ipr="max(m sum u^4, n sum v^4), largest singular value <= TW99")
    if args.shapes or args.model not in (None, "160m"):
        settings["source"] = source
    with open(out_path, "w") as f:
        json.dump(dict(settings=settings, thresholds=out), f, indent=2)

    print(f"\nsummary (99th percentile under Gaussian noise + {len(xs)} spikes; 95% CI from order statistics)")
    print(f"{'shape':<10} {'KS q99':>8} {'CI95':>18} {'median':>8}   {'bulk IPR q99':>13} {'CI95':>16} {'median':>7}")
    for name, s in out.items():
        print(f"{name:<10} {s['ks_q99']:8.5f} [{s['ks_q99_ci95'][0]:.5f}, {s['ks_q99_ci95'][1]:.5f}]"
              f" {s['ks_median']:8.5f}   {s['ipr_q99']:13.3f} [{s['ipr_q99_ci95'][0]:.3f}, {s['ipr_q99_ci95'][1]:.3f}]"
              f" {s['ipr_median']:7.3f}")
    print(f"\ntotal runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
