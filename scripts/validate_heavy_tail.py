"""T6: do the coverage and rho_hat checks of validate_rho.py survive non-Gaussian noise?

Same spikes, rho values, seeds and null as validate_rho.py; only the noise changes.
All noise is scaled to entry variance 1/n. The null stays Gaussian, so this
measures what happens when its noise model is wrong.

  gauss           Gaussian, reference (same draws as validate_rho.py)
  t5, t3          Student-t, df = 5 and 3
  powerlaw        U diag(s) V^T, s_i ~ i^-alpha, random orthogonal U, V (non-MP bulk)
  gauss_sq, t3_sq square 768 x 768 (beta = 1)

Correlated copies: Zb = rho Za + sqrt(1 - rho^2) Z', Z' an independent draw of
the same noise, so entries have correlation rho and unit variance.
r inflation counts singular values of the pure-noise matrix Za above the
Gaussian TW 99% threshold; a Gaussian copy should give ~0.01 on average.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from rmt.null import residual_correlation, simulated_cross_overlap_null
from rmt.overlap import squared_overlaps, windowed_overlap
from rmt.spiked import tw_edge_threshold

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "synthetic"

xs = np.array([3.0, 2.0, 1.5, 1.2, 1.0, 0.85])
k = len(xs)
RHOS = [0.0, 0.3, 0.5, 0.8, 0.95]
WINDOW = 2
N_BOTTOM = 40  # matches the null's default
POWER_ALPHA = 0.25  # s_i ~ i^-alpha; s_1^2 ~ 14 at 768 x 3072, vs MP edge 2.25

# name: (kind, df, m, n)
CONDITIONS = {
    "gauss": ("gauss", None, 768, 3072),
    "t5": ("t", 5, 768, 3072),
    "t3": ("t", 3, 768, 3072),
    "powerlaw": ("powerlaw", None, 768, 3072),
    "gauss_sq": ("gauss", None, 768, 768),
    "t3_sq": ("t", 3, 768, 768),
}


def noise(rng, kind, df, m, n, alpha=POWER_ALPHA):
    """m x n noise with entry variance 1/n."""
    if kind == "gauss":
        return rng.standard_normal((m, n)) / np.sqrt(n)
    if kind == "t":
        return rng.standard_t(df, (m, n)) / np.sqrt(df / (df - 2)) / np.sqrt(n)
    if kind == "powerlaw":
        U = np.linalg.qr(rng.standard_normal((m, m)))[0]
        V = np.linalg.qr(rng.standard_normal((n, m)))[0]
        Z = (U * np.arange(1, m + 1) ** -alpha) @ V.T
        return Z / np.sqrt(n * np.mean(Z ** 2))
    raise ValueError(f"unknown noise {kind!r}")


def wilson(hits, total, z=1.96):
    """Wilson score interval for a binomial proportion."""
    p = hits / total
    c = (p + z ** 2 / (2 * total)) / (1 + z ** 2 / total)
    h = z * np.sqrt(p * (1 - p) / total + z ** 2 / (4 * total ** 2)) / (1 + z ** 2 / total)
    return float(max(c - h, 0.0)), float(min(c + h, 1.0))


def run_seed(cond, seed, null_trials):
    kind, df, m, n = CONDITIONS[cond]
    tw = tw_edge_threshold(m, n, 0.99)
    data_rng = np.random.default_rng(seed)
    null_rng = np.random.default_rng(seed + 10_000)
    U = np.linalg.qr(data_rng.standard_normal((m, k)))[0]
    V = np.linalg.qr(data_rng.standard_normal((n, k)))[0]
    X = (U * xs) @ V.T
    out = {}
    for rho in RHOS:
        Za = noise(data_rng, kind, df, m, n)
        Zb = rho * Za + np.sqrt(1 - rho ** 2) * noise(data_rng, kind, df, m, n)
        n_tw = int(np.sum(np.linalg.svd(Za, compute_uv=False) ** 2 > tw))
        Ya, Yb = X + Za, X + Zb
        rho_hat = residual_correlation(Ya, Yb, r=k)
        Ua = np.linalg.svd(Ya, full_matrices=False)[0]
        Ub = np.linalg.svd(Yb, full_matrices=False)[0]
        O = squared_overlaps(Ua, Ub)
        obs = np.diag(O)[:k]
        bot_obs = float(np.mean([windowed_overlap(O, i, WINDOW) for i in range(m - N_BOTTOM, m)]))
        mu, lo, hi, bot_mu, bot_hi = simulated_cross_overlap_null(
            xs, xs, m, n, rho_hat, trials=null_trials, rng=null_rng,
            window=WINDOW, n_bottom=N_BOTTOM)
        inside = (obs >= lo) & (obs <= hi)
        # -1 below band, 0 inside, +1 above
        side = np.where(obs < lo, -1, np.where(obs > hi, 1, 0))
        out[rho] = dict(
            rho_hat=rho_hat, rho_err=rho_hat - rho, n_noise_above_tw99=n_tw,
            obs=obs.tolist(), null_mean=mu.tolist(), null_lo=lo.tolist(), null_hi=hi.tolist(),
            inside=inside.tolist(), side=side.tolist(), frac_inside_band=float(inside.mean()),
            bottom_obs=bot_obs, bottom_null_mean=bot_mu, bottom_null_hi=bot_hi,
            bottom_above_null_hi=bool(bot_obs > bot_hi),
        )
        print(f"{cond} seed {seed} rho {rho:.2f} | rho_hat {rho_hat:.4f} err {rho_hat - rho:+.5f}"
              f" | noise>TW99 {n_tw} | inside {inside.astype(int)} side {side}"
              f" | bottom obs {bot_obs:.4f} null {bot_mu:.4f} hi97.5 {bot_hi:.4f}", flush=True)
    return out


def summarize(cond, res, seeds):
    inside = np.array([[res[s][rho]["inside"] for s in seeds] for rho in RHOS])  # rho x seeds x k
    hits, total = int(inside.sum()), inside.size
    summ = dict(
        coverage=hits / total, coverage_hits=hits, coverage_total=total,
        coverage_wilson95=wilson(hits, total),
        coverage_by_rho={rho: float(inside[i].mean()) for i, rho in enumerate(RHOS)},
        coverage_per_spike=inside.mean((0, 1)).tolist(),
        n_below_band=int(sum((np.array(res[s][rho]["side"]) < 0).sum() for s in seeds for rho in RHOS)),
        n_above_band=int(sum((np.array(res[s][rho]["side"]) > 0).sum() for s in seeds for rho in RHOS)),
        rho_err_mean={rho: float(np.mean([res[s][rho]["rho_err"] for s in seeds])) for rho in RHOS},
        n_noise_above_tw99_mean=float(np.mean([res[s][rho]["n_noise_above_tw99"]
                                               for s in seeds for rho in RHOS])),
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
    print(f"  pure-noise sv above TW99: mean {summ['n_noise_above_tw99_mean']:.2f}\n", flush=True)
    return summ


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--null-trials", type=int, default=100)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    args = p.parse_args()

    t0 = time.time()
    print(f"null trials {args.null_trials}, seeds {args.seeds}, x {xs}, power alpha {POWER_ALPHA}")
    runs, summary = {}, {}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for cond in args.conditions:
        tc = time.time()
        runs[cond] = {seed: run_seed(cond, seed, args.null_trials) for seed in args.seeds}
        summary[cond] = summarize(cond, runs[cond], args.seeds)
        summary[cond]["runtime_s"] = time.time() - tc
        # saved after every condition so a long run can be interrupted
        settings = dict(null_trials=args.null_trials, seeds=args.seeds, x=xs.tolist(), rhos=RHOS,
                        window=WINDOW, n_bottom=N_BOTTOM, power_alpha=POWER_ALPHA,
                        conditions={c: dict(zip(("kind", "df", "m", "n"), CONDITIONS[c]))
                                    for c in args.conditions})
        with open(OUT_DIR / "validate_heavy_tail.json", "w") as f:
            json.dump(dict(settings=settings, summary=summary, runs=runs), f, indent=2)

    print("summary (coverage target 0.95; rho_hat - rho per rho; bottom: obs / null hi97.5)")
    print(f"{'cond':<9} {'m x n':<10} {'cov':>5} {'Wilson95':>14} {'>TW99':>6}  "
          + " ".join(f"{'err@' + str(r):>9}" for r in RHOS) + "  bottom obs/hi @" + ",".join(map(str, RHOS)))
    for cond, s in summary.items():
        _, _, m, n = CONDITIONS[cond]
        lo, hi = s["coverage_wilson95"]
        errs = " ".join(f"{s['rho_err_mean'][r]:+9.5f}" for r in RHOS)
        bots = " ".join(f"{s['bottom_by_rho'][r]['obs'] / s['bottom_by_rho'][r]['null_hi']:.2f}" for r in RHOS)
        print(f"{cond:<9} {f'{m}x{n}':<10} {s['coverage']:5.3f} [{lo:.3f}, {hi:.3f}] "
              f"{s['n_noise_above_tw99_mean']:6.2f}  {errs}  {bots}")
    print(f"\ntotal runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
