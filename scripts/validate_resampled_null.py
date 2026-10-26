"""T8: does the resampled null with parallel-analysis r fix the heavy-tail failures of T6?

Same conditions, spikes, rho values, seeds and data draws as validate_heavy_tail.py
(noise and conditions are imported from it). Changes: r is chosen per pair by
parallel analysis (max over the two copies) instead of fixed at the true rank,
and the band comes from resampled_cross_overlap_null, which plants spikes in
the observed union residuals instead of Gaussian noise.

--fixed-r uses the true rank k instead (no parallel analysis), so it tests the
null alone; the default tests the full pipeline. Both use the same data draws.

Generators: data seed, null seed + 10_000, parallel analysis seed + 20_000.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from rmt.null import residual_correlation, resampled_cross_overlap_null
from rmt.overlap import squared_overlaps, windowed_overlap
from rmt.rank import parallel_analysis_rank
from validate_heavy_tail import CONDITIONS, N_BOTTOM, POWER_ALPHA, RHOS, WINDOW, k, noise, wilson, xs

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "synthetic"


def run_seed(cond, seed, null_trials, fixed_r=False):
    kind, df, m, n = CONDITIONS[cond]
    data_rng = np.random.default_rng(seed)
    null_rng = np.random.default_rng(seed + 10_000)
    pa_rng = np.random.default_rng(seed + 20_000)
    U = np.linalg.qr(data_rng.standard_normal((m, k)))[0]
    V = np.linalg.qr(data_rng.standard_normal((n, k)))[0]
    X = (U * xs) @ V.T
    out = {}
    for rho in RHOS:
        Za = noise(data_rng, kind, df, m, n)
        Zb = rho * Za + np.sqrt(1 - rho ** 2) * noise(data_rng, kind, df, m, n)
        Ya, Yb = X + Za, X + Zb
        if fixed_r:
            r_noise = r_a = r_b = None
            r = k
        else:
            r_noise = parallel_analysis_rank(Za, rng=pa_rng)[0]
            r_a, r_b = parallel_analysis_rank(Ya, rng=pa_rng)[0], parallel_analysis_rank(Yb, rng=pa_rng)[0]
            r = max(r_a, r_b)
        rho_hat = residual_correlation(Ya, Yb, r=r)
        Ua = np.linalg.svd(Ya, full_matrices=False)[0]
        Ub = np.linalg.svd(Yb, full_matrices=False)[0]
        O = squared_overlaps(Ua, Ub)
        obs = np.diag(O)[:k]
        bot_obs = float(np.mean([windowed_overlap(O, i, WINDOW) for i in range(m - N_BOTTOM, m)]))
        mu, lo, hi, bot_mu, bot_hi = resampled_cross_overlap_null(
            Ya, Yb, xs, xs, r, trials=null_trials, rng=null_rng,
            window=WINDOW, top_window=0, n_bottom=N_BOTTOM)
        inside = (obs >= lo) & (obs <= hi)
        # -1 below band, 0 inside, +1 above
        side = np.where(obs < lo, -1, np.where(obs > hi, 1, 0))
        out[rho] = dict(
            r_noise=r_noise, r_a=r_a, r_b=r_b, r=r, rho_hat=rho_hat, rho_err=rho_hat - rho,
            obs=obs.tolist(), null_mean=mu.tolist(), null_lo=lo.tolist(), null_hi=hi.tolist(),
            inside=inside.tolist(), side=side.tolist(), frac_inside_band=float(inside.mean()),
            bottom_obs=bot_obs, bottom_null_mean=bot_mu, bottom_null_hi=bot_hi,
            bottom_above_null_hi=bool(bot_obs > bot_hi),
        )
        print(f"{cond} seed {seed} rho {rho:.2f} | r noise {r_noise} copies {r_a},{r_b}"
              f" | rho_hat {rho_hat:.4f} err {rho_hat - rho:+.5f}"
              f" | inside {inside.astype(int)} side {side}"
              f" | bottom obs {bot_obs:.4f} null {bot_mu:.4f} hi97.5 {bot_hi:.4f}", flush=True)
    return out


def summarize(cond, res, seeds):
    fixed_r = res[seeds[0]][RHOS[0]]["r_noise"] is None
    cells = [res[s][rho] for s in seeds for rho in RHOS]
    inside = np.array([[res[s][rho]["inside"] for s in seeds] for rho in RHOS])  # rho x seeds x k
    hits, total = int(inside.sum()), inside.size
    sides = np.array([c["side"] for c in cells])
    summ = dict(
        coverage=hits / total, coverage_hits=hits, coverage_total=total,
        coverage_wilson95=wilson(hits, total),
        coverage_by_rho={rho: float(inside[i].mean()) for i, rho in enumerate(RHOS)},
        coverage_per_spike=inside.mean((0, 1)).tolist(),
        n_below_band=int((sides < 0).sum()), n_above_band=int((sides > 0).sum()),
        rho_err_mean={rho: float(np.mean([res[s][rho]["rho_err"] for s in seeds])) for rho in RHOS},
        # None under --fixed-r: no parallel analysis on pure noise
        r_noise_mean=None if fixed_r else float(np.mean([c["r_noise"] for c in cells])),
        r_mean=float(np.mean([c["r"] for c in cells])),
        r_values=sorted({c["r"] for c in cells}),
        bottom_by_rho={rho: dict(
            obs=float(np.mean([res[s][rho]["bottom_obs"] for s in seeds])),
            null_hi=float(np.mean([res[s][rho]["bottom_null_hi"] for s in seeds])),
            n_above_null_hi=int(sum(res[s][rho]["bottom_above_null_hi"] for s in seeds)))
            for rho in RHOS},
    )
    lo, hi = summ["coverage_wilson95"]
    print(f"\n[{cond}] coverage {hits}/{total} = {summ['coverage']:.3f}  Wilson95 [{lo:.3f}, {hi:.3f}]"
          f"  below {summ['n_below_band']} above {summ['n_above_band']}")
    print(f"  per spike x={xs}: {np.round(summ['coverage_per_spike'], 2)}")
    for rho in RHOS:
        b = summ["bottom_by_rho"][rho]
        print(f"  rho {rho:.2f}: cov {summ['coverage_by_rho'][rho]:.2f}"
              f"  rho_hat-rho {summ['rho_err_mean'][rho]:+.5f}"
              f"  bottom obs {b['obs']:.4f} null hi97.5 {b['null_hi']:.4f}"
              f" (above in {b['n_above_null_hi']}/{len(seeds)})")
    if fixed_r:
        print(f"  fixed r = {k} (true rank)\n", flush=True)
    else:
        print(f"  parallel-analysis r: pure noise mean {summ['r_noise_mean']:.2f},"
              f" data mean {summ['r_mean']:.2f} (values {summ['r_values']}, true {k})\n", flush=True)
    return summ


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--null-trials", type=int, default=100)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    p.add_argument("--fixed-r", action="store_true",
                   help=f"use the true rank {k} instead of parallel analysis (tests the null alone)")
    args = p.parse_args()
    out_path = OUT_DIR / ("validate_resampled_null_fixed_r.json" if args.fixed_r
                          else "validate_resampled_null.json")
    rank = f"fixed at true rank {k}" if args.fixed_r else "parallel analysis, 20 shuffles, q 0.99, max over copies"

    t0 = time.time()
    print(f"null trials {args.null_trials}, seeds {args.seeds}, x {xs}, power alpha {POWER_ALPHA}, r {rank}")
    runs, summary = {}, {}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for cond in args.conditions:
        tc = time.time()
        runs[cond] = {seed: run_seed(cond, seed, args.null_trials, args.fixed_r) for seed in args.seeds}
        summary[cond] = summarize(cond, runs[cond], args.seeds)
        summary[cond]["runtime_s"] = time.time() - tc
        # saved after every condition so a long run can be interrupted
        settings = dict(null_trials=args.null_trials, seeds=args.seeds, x=xs.tolist(), rhos=RHOS,
                        window=WINDOW, top_window=0, n_bottom=N_BOTTOM, power_alpha=POWER_ALPHA,
                        rank=rank,
                        conditions={c: dict(zip(("kind", "df", "m", "n"), CONDITIONS[c]))
                                    for c in args.conditions})
        with open(out_path, "w") as f:
            json.dump(dict(settings=settings, summary=summary, runs=runs), f, indent=2)

    r_label = f"fixed r = {k}" if args.fixed_r else "parallel-analysis r"
    print(f"summary (resampled null, {r_label}; coverage target 0.95; rho_hat - rho per rho)")
    print(f"{'cond':<9} {'m x n':<10} {'cov':>5} {'Wilson95':>14} {'below':>5} {'above':>5}"
          f" {'r noise':>7} {'r data':>6}  " + " ".join(f"{'err@' + str(r):>9}" for r in RHOS))
    for cond, s in summary.items():
        _, _, m, n = CONDITIONS[cond]
        lo, hi = s["coverage_wilson95"]
        errs = " ".join(f"{s['rho_err_mean'][r]:+9.5f}" for r in RHOS)
        r_noise = "-" if s["r_noise_mean"] is None else f"{s['r_noise_mean']:.2f}"
        print(f"{cond:<9} {f'{m}x{n}':<10} {s['coverage']:5.3f} [{lo:.3f}, {hi:.3f}]"
              f" {s['n_below_band']:5d} {s['n_above_band']:5d}"
              f" {r_noise:>7} {s['r_mean']:6.2f}  {errs}")
    print(f"\ntotal runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
