"""T5: does residual_correlation recover the true noise correlation, and does
the simulated null match observed cross-overlap under correlated noise?

Data and null use separate generators (seed and seed + 10_000) so the null
never shares a stream with the data. Repeated over several data seeds.

--top-window w compares the windowed top-direction overlap (half-width w) on
both the observed and the null side. w = 0 is the diagonal overlap and writes
synthetic_validation_rho.json; other w write synthetic_validation_rho_w<w>.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from rmt.null import residual_correlation, simulated_cross_overlap_null
from rmt.overlap import iid_floor, squared_overlaps, windowed_overlap
from validate_heavy_tail import wilson

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "synthetic"

m, n = 768, 3072
xs = np.array([3.0, 2.0, 1.5, 1.2, 1.0, 0.85])
k = len(xs)
RHOS = [0.0, 0.3, 0.5, 0.8, 0.95]
WINDOW = 2
N_BOTTOM = 40  # matches the null's default
FLOOR = iid_floor(m, N_BOTTOM, WINDOW)  # bottom overlap if directions were random (truncated windows)


def run_seed(seed, null_trials, top_window=0):
    data_rng = np.random.default_rng(seed)
    null_rng = np.random.default_rng(seed + 10_000)
    U = np.linalg.qr(data_rng.standard_normal((m, k)))[0]
    V = np.linalg.qr(data_rng.standard_normal((n, k)))[0]
    X = (U * xs) @ V.T
    out = {}
    for rho in RHOS:
        Za = data_rng.standard_normal((m, n)) / np.sqrt(n)
        Zb = rho * Za + np.sqrt(1 - rho ** 2) * data_rng.standard_normal((m, n)) / np.sqrt(n)
        Ya, Yb = X + Za, X + Zb
        rho_hat = residual_correlation(Ya, Yb, r=k)
        Ua = np.linalg.svd(Ya, full_matrices=False)[0]
        Ub = np.linalg.svd(Yb, full_matrices=False)[0]
        O = squared_overlaps(Ua, Ub)
        obs = np.array([windowed_overlap(O, i, top_window) for i in range(k)])
        bot_obs = float(np.mean([windowed_overlap(O, i, WINDOW) for i in range(m - N_BOTTOM, m)]))
        mu, lo, hi, bot_mu, bot_hi = simulated_cross_overlap_null(
            xs, xs, m, n, rho_hat, trials=null_trials, rng=null_rng,
            window=WINDOW, n_bottom=N_BOTTOM, top_window=top_window)
        inside = (obs >= lo) & (obs <= hi)
        # -1 below band, 0 inside, +1 above
        side = np.where(obs < lo, -1, np.where(obs > hi, 1, 0))
        out[rho] = dict(
            rho_hat=rho_hat, rho_err=rho_hat - rho,
            obs=obs.tolist(), null_mean=mu.tolist(), null_lo=lo.tolist(), null_hi=hi.tolist(),
            inside=inside.tolist(), side=side.tolist(), frac_inside_band=float(inside.mean()),
            bottom_obs=bot_obs, bottom_null_mean=bot_mu, bottom_null_hi=bot_hi,
            bottom_floor=FLOOR, bottom_obs_over_floor=bot_obs / FLOOR,
        )
        print(f"seed {seed} rho {rho:.2f} | rho_hat {rho_hat:.4f} err {rho_hat - rho:+.5f}"
              f" | inside {inside.astype(int)} side {side}"
              f" | bottom obs {bot_obs:.4f} null {bot_mu:.4f} hi97.5 {bot_hi:.4f}"
              f" floor {FLOOR:.4f} obs/floor {bot_obs / FLOOR:.1f}", flush=True)
    return out


def report(res, seeds):
    """Print the pooled summary of a run and return its coverage fields."""
    # coverage pooled over seeds
    print("\ncoverage of 95% band (pooled over seeds)")
    cov = {}
    all_inside = []
    for rho in RHOS:
        ins = np.array([res[s][rho]["inside"] for s in seeds])  # seeds x k
        all_inside.append(ins)
        cov[rho] = dict(frac=float(ins.mean()), per_spike=ins.mean(0).tolist())
        print(f"  rho {rho:.2f}: {int(ins.sum())}/{ins.size} = {ins.mean():.2f}"
              f"  per spike {np.round(ins.mean(0), 2)}")
    all_inside = np.array(all_inside)  # rho x seeds x k
    per_spike = all_inside.mean((0, 1))
    hits, total = int(all_inside.sum()), all_inside.size
    lo, hi = wilson(hits, total)
    sides = np.array([res[s][rho]["side"] for s in seeds for rho in RHOS])
    n_below, n_above = int((sides < 0).sum()), int((sides > 0).sum())
    print(f"  overall: {hits}/{total} = {all_inside.mean():.2f}  Wilson95 [{lo:.3f}, {hi:.3f}]"
          f"  below {n_below} above {n_above}")
    print(f"  per spike x={xs}: {np.round(per_spike, 2)}")

    print("\nrho_hat - rho (rows rho, columns seeds)")
    for rho in RHOS:
        errs = np.array([res[s][rho]["rho_err"] for s in seeds])
        print(f"  rho {rho:.2f}: {' '.join(f'{e:+.5f}' for e in errs)}  mean {errs.mean():+.5f}")

    print("\nbottom-direction overlap (mean over seeds)")
    for rho in RHOS:
        r = [res[s][rho] for s in seeds]
        b = np.mean([x["bottom_obs"] for x in r])
        print(f"  rho {rho:.2f}: obs {b:.4f}"
              f"  null {np.mean([x['bottom_null_mean'] for x in r]):.4f}"
              f"  hi97.5 {np.mean([x['bottom_null_hi'] for x in r]):.4f}"
              f"  floor {FLOOR:.4f}  obs/floor {b / FLOOR:.1f}")
    return dict(coverage_by_rho=cov, coverage_overall=float(all_inside.mean()),
                coverage_hits=hits, coverage_total=total, coverage_wilson95=(lo, hi),
                n_below_band=n_below, n_above_band=n_above, coverage_per_spike=per_spike.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--null-trials", type=int, default=100)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--top-window", type=int, default=0,
                   help="half-width of the top-direction overlap window, both sides (default 0)")
    p.add_argument("--summarize", metavar="PATH",
                   help="print the summary of an existing output JSON instead of running")
    args = p.parse_args()

    if args.summarize:
        with open(args.summarize) as f:
            saved = json.load(f)
        s = saved["summary"]
        # JSON keys are strings; restore int seeds and float rhos
        res = {int(seed): {float(rho): cell for rho, cell in cells.items()}
               for seed, cells in saved["runs"].items()}
        print(f"{args.summarize}: null trials {s['null_trials']}, seeds {s['seeds']},"
              f" top window {s.get('top_window', 0)}")
        report(res, s["seeds"])
        return

    t0 = time.time()
    print(f"null trials {args.null_trials}, seeds {args.seeds}, x {xs}, top window {args.top_window}")
    res = {seed: run_seed(seed, args.null_trials, args.top_window) for seed in args.seeds}
    cov = report(res, args.seeds)

    elapsed = time.time() - t0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = dict(null_trials=args.null_trials, seeds=args.seeds, x=xs.tolist(), top_window=args.top_window,
                   **cov, runtime_s=elapsed)
    name = "synthetic_validation_rho" + (f"_w{args.top_window}" if args.top_window else "")
    with open(OUT_DIR / f"{name}.json", "w") as f:
        json.dump(dict(summary=summary, runs=res), f, indent=2)
    print(f"\ntotal runtime {elapsed:.1f}s")


if __name__ == "__main__":
    main()
