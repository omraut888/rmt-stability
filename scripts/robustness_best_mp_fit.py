"""Exploratory robustness check of gate (a): best-case MP fit (Amendment 3, A3.2).

For every trained matrix at step72000 and step143000 of Pythia-70M, 160M and
410M, minimise the bulk KS over the noise level sigma instead of taking sigma
from the median singular value:

  bulk(sigma)  squared normalised singular values s^2 / (sigma^2 n) at or below
               the TW99 edge (the same edge for every sigma, in MP units)
  KS(sigma)    rmt.mp.ks_vs_mp(bulk(sigma), beta), as in bulk_ks
  search       401 log-spaced sigma / sigma_hat over [0.25, 2.0] plus 1.0
               exactly, refined with 201 even values between the two grid
               neighbours of the minimum. sigma_hat is in the grid, so the
               best-case KS is never above bulk_ks.

A matrix passes best-case (a) if its best-case KS is at or below its shape's
(a) threshold (load_thresholds). Recorded per matrix: bulk_ks, best-case KS,
the optimal sigma / sigma_hat, the bulk size and the TW99 count r at the
optimum.

Gate diagnostics only: no cross-checkpoint statistic, persistence statistic,
perplexity or ablation. Weights come from the local Hugging Face cache.
Output: results/stage1/summary_best_mp_fit.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from derive_regime_thresholds import bulk_ks, load_thresholds
from pythia import TYPES, config, load_layer, open_rev, shapes
from rmt.mp import estimate_sigma, ks_vs_mp
from rmt.spiked import tw_edge_threshold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "stage1" / "summary_best_mp_fit.json"

MODELS = ["70m", "160m", "410m"]
REVS = ["step72000", "step143000"]
GRID = np.union1d(np.geomspace(0.25, 2.0, 401), [1.0])
REFINE = 201


def best_mp_fit(Y, s=None):
    """(best-case KS, sigma / sigma_hat at the optimum, bulk size, r) for an oriented matrix.

    s: np.linalg.svd(Y, compute_uv=False), if already computed."""
    m, n = Y.shape
    beta = m / n
    s = np.linalg.svd(Y, compute_uv=False) if s is None else s
    sq = s ** 2 / (estimate_sigma(s, m, n) ** 2 * n)  # normalised by sigma_hat
    tw = tw_edge_threshold(m, n, 0.99)

    def ks(ratio):
        lam = sq / ratio ** 2
        bulk = lam[lam <= tw]
        return ks_vs_mp(bulk, beta) if bulk.size else 1.0

    vals = np.array([ks(c) for c in GRID])
    j = int(np.argmin(vals))
    fine = np.linspace(GRID[max(j - 1, 0)], GRID[min(j + 1, len(GRID) - 1)], REFINE)
    fvals = np.array([ks(c) for c in fine])
    # keep the coarse optimum if refinement does not improve on it
    c, best = (fine[np.argmin(fvals)], fvals.min()) if fvals.min() < vals[j] else (GRID[j], vals[j])
    n_bulk = int(np.sum(sq / c ** 2 <= tw))
    return float(best), float(c), n_bulk, m - n_bulk


def run_model(model, thresholds):
    cfg = config(model)
    n_heads, layers = cfg["num_attention_heads"], range(cfg["num_hidden_layers"])
    th = load_thresholds(shapes(cfg))
    thresholds.update(th)
    out = {}
    for rev in REVS:
        with open_rev(model, rev) as f:
            for i in layers:
                for t, Y in load_layer(f, i, n_heads).items():
                    m, n = Y.shape
                    shape = f"{m}x{n}"
                    ks0 = bulk_ks(Y)
                    best, c, n_bulk, r = best_mp_fit(Y)
                    thr = th[shape]["ks_q99"]
                    cell = dict(type=t, layer=i, shape=shape, bulk_ks=ks0, best_ks=best, sigma_ratio=c,
                                n_bulk=n_bulk, r_at_best=r, ks_threshold=thr,
                                pass_a=bool(ks0 <= thr), pass_a_best=bool(best <= thr))
                    out[f"{rev}/{t}/{i}"] = cell
                    print(f"{model} {rev} {t:<18} layer {i:2d} | bulk KS {ks0:.4f} | best {best:.4f}"
                          f" at sigma/sigma_hat {c:.3f} (bulk {n_bulk}, r {r}) | thr {thr:.5f}"
                          f" {'pass' if cell['pass_a_best'] else 'FAIL'}", flush=True)
    return len(layers), out


def table(n_layers, cells):
    out = {}
    for t in TYPES:
        out[t] = {}
        for rev in REVS:
            cs = [c for k, c in cells.items() if k.startswith(f"{rev}/{t}/")]
            out[t][rev] = dict(n=len(cs), pass_a=sum(c["pass_a"] for c in cs),
                               pass_a_best=sum(c["pass_a_best"] for c in cs),
                               min_best_ks_over_threshold=min(c["best_ks"] / c["ks_threshold"] for c in cs),
                               median_sigma_ratio=float(np.median([c["sigma_ratio"] for c in cs])))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()

    t0 = time.time()
    thresholds, models = {}, {}
    for model in args.models:
        n_layers, cells = run_model(model, thresholds)
        models[model] = dict(n_layers=n_layers, table=table(n_layers, cells), matrices=cells)

    print("\nbest-case (a) pass counts, out of layers per type (median-sigma (a) in brackets)")
    print(f"{'model':<6} {'type':<18} " + " ".join(f"{r:>16}" for r in REVS))
    for model, d in models.items():
        for t in TYPES:
            row = [f"{d['table'][t][r]['pass_a_best']}/{d['n_layers']} ({d['table'][t][r]['pass_a']})" for r in REVS]
            print(f"{model:<6} {t:<18} " + " ".join(f"{x:>16}" for x in row))

    settings = dict(revisions=REVS, grid=dict(lo=0.25, hi=2.0, n_log=401, includes_1=True, refine=REFINE),
                    tw_quantile=0.99, amendment="A3.2")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(settings=settings, thresholds=thresholds, models=models), f, indent=1)
    print(f"\nsummary JSON written to {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
