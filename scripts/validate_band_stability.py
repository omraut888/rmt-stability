"""T7: are the null band limits stable at 100 trials?

One configuration from validate_rho.py: same spikes, rho = 0.8, union rho_hat.
For each data seed the null is run at 100 and at 500 trials from the same null
seed (seed + 10_000, separate from the data generator), so the 100-trial run
is the first 100 trials of the 500-trial run and the difference is the error
of stopping at 100.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from rmt.null import residual_correlation, simulated_cross_overlap_null
from rmt.overlap import squared_overlaps

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "synthetic"

m, n = 768, 3072
xs = np.array([3.0, 2.0, 1.5, 1.2, 1.0, 0.85])
k = len(xs)
RHO = 0.8
WINDOW = 2
N_BOTTOM = 40  # matches the null's default


def run_seed(seed, trial_counts):
    data_rng = np.random.default_rng(seed)
    U = np.linalg.qr(data_rng.standard_normal((m, k)))[0]
    V = np.linalg.qr(data_rng.standard_normal((n, k)))[0]
    X = (U * xs) @ V.T
    Za = data_rng.standard_normal((m, n)) / np.sqrt(n)
    Zb = RHO * Za + np.sqrt(1 - RHO ** 2) * data_rng.standard_normal((m, n)) / np.sqrt(n)
    Ya, Yb = X + Za, X + Zb
    rho_hat = residual_correlation(Ya, Yb, r=k)
    Ua = np.linalg.svd(Ya, full_matrices=False)[0]
    Ub = np.linalg.svd(Yb, full_matrices=False)[0]
    obs = np.diag(squared_overlaps(Ua, Ub))[:k]
    out = dict(rho_hat=rho_hat, rho_err=rho_hat - RHO, obs=obs.tolist(), bands={})
    for trials in trial_counts:
        t0 = time.time()
        mu, lo, hi, _, _ = simulated_cross_overlap_null(
            xs, xs, m, n, rho_hat, trials=trials, rng=np.random.default_rng(seed + 10_000),
            window=WINDOW, n_bottom=N_BOTTOM)
        inside = (obs >= lo) & (obs <= hi)
        out["bands"][trials] = dict(mean=mu.tolist(), lo=lo.tolist(), hi=hi.tolist(),
                                    inside=inside.tolist(), runtime_s=time.time() - t0)
        print(f"seed {seed} trials {trials} | rho_hat {rho_hat:.4f} | inside {inside.astype(int)}"
              f" | lo {np.round(lo, 4)} hi {np.round(hi, 4)} | {time.time() - t0:.1f}s", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=int, nargs=2, default=[100, 500], metavar=("FEW", "MANY"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    few, many = args.trials

    t0 = time.time()
    print(f"trials {few} vs {many}, seeds {args.seeds}, rho {RHO}, x {xs}")
    res = {seed: run_seed(seed, args.trials) for seed in args.seeds}

    # |few - many| per seed x spike, for each limit
    diffs = {}
    for key in ("lo", "hi", "mean"):
        d = np.array([np.abs(np.array(res[s]["bands"][few][key]) - res[s]["bands"][many][key])
                      for s in args.seeds])
        diffs[key] = d
    width = np.array([np.array(res[s]["bands"][many]["hi"]) - res[s]["bands"][many]["lo"]
                      for s in args.seeds])
    cov = {t: np.array([res[s]["bands"][t]["inside"] for s in args.seeds]) for t in (few, many)}

    print(f"\nsummary: |limit at {few} - limit at {many}| per spike, mean (max) over seeds;"
          f" width = {many}-trial band width")
    print(f"{'x':>5} {'|d lo|':>17} {'|d hi|':>17} {'|d mean|':>17} {'width':>8}"
          f" {'|d lo|/w':>9} {'|d hi|/w':>9}  cov {few} / {many}")
    for j, x in enumerate(xs):
        cells = " ".join(f"{diffs[key][:, j].mean():.5f} ({diffs[key][:, j].max():.5f})"
                         for key in ("lo", "hi", "mean"))
        print(f"{x:5.2f} {cells} {width[:, j].mean():8.4f}"
              f" {(diffs['lo'][:, j] / width[:, j]).mean():9.3f} {(diffs['hi'][:, j] / width[:, j]).mean():9.3f}"
              f"  {int(cov[few][:, j].sum())}/{len(args.seeds)} / {int(cov[many][:, j].sum())}/{len(args.seeds)}")
    for t in (few, many):
        print(f"coverage at {t} trials: {int(cov[t].sum())}/{cov[t].size} = {cov[t].mean():.3f}")
    n_flip = int((cov[few] != cov[many]).sum())
    print(f"band checks that change between {few} and {many}: {n_flip}/{cov[few].size}")

    elapsed = time.time() - t0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = dict(trials=args.trials, seeds=args.seeds, rho=RHO, x=xs.tolist(),
                   abs_diff={key: dict(per_seed_spike=d.tolist(), mean_per_spike=d.mean(0).tolist(),
                                       max_per_spike=d.max(0).tolist()) for key, d in diffs.items()},
                   band_width_many=width.tolist(),
                   coverage={t: float(c.mean()) for t, c in cov.items()},
                   n_checks_changed=n_flip, runtime_s=elapsed)
    with open(OUT_DIR / "validate_band_stability.json", "w") as f:
        json.dump(dict(summary=summary, runs=res), f, indent=2)
    print(f"\ntotal runtime {elapsed:.1f}s")


if __name__ == "__main__":
    main()
