"""Bias of the noise-correlation estimate rho_hat, and its effect on the null.

Backs PREREGISTRATION.md section 8, entries 6 and 7. Every number those
entries cite is printed under "cited numbers" with a label (E6a, E7c, ...).

Experiment 1: residual methods (own, shared, union) plus a true-subspace
control, under three scenarios at rho in {0.3, 0.5, 0.8, 0.95}, 12 reps:
  A  same 6 spikes in both copies, r = 6
  B  copy b's directions rotated, squared overlap 0.7 with copy a's, r = 6
  C  same data as A, r over-selected at 12
  r4 same data as A, union with r under-selected at 4
Experiment 2: the null's bottom-direction threshold at rho vs rho + 0.005.
"""
import json
import time
from pathlib import Path

import numpy as np

from rmt.null import residual_correlation, simulated_cross_overlap_null

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "synthetic"

m, n = 768, 3072
xs = np.array([3.0, 2.0, 1.5, 1.2, 1.0, 0.85])
k = len(xs)
RHOS = [0.3, 0.5, 0.8, 0.95]
REPS = 12
C_ROT = 0.7  # scenario B: squared overlap of matching directions
METHODS = ["own", "shared", "union"]
SEED_METHODS = 2026
SEED_NULL = 99
NULL_RHO, NULL_SHIFT, NULL_TRIALS = 0.8, 0.005, 100


def corr(Ra, Rb):
    a, b = Ra.ravel() - Ra.mean(), Rb.ravel() - Rb.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def project_out(Y, Q, P):
    # (I - QQ^T) Y (I - PP^T), as in rmt.null
    Y = Y - Q @ (Q.T @ Y)
    return Y - (Y @ P) @ P.T


def method_estimates(Ya, Yb, svds, r):
    """rho_hat for own, shared and union, reusing precomputed SVDs of Ya, Yb, Ya + Yb."""
    (Ua, _, Vta), (Ub, _, Vtb), (Us, _, Vts) = svds
    Ua, Va, Ub, Vb = Ua[:, :r], Vta[:r].T, Ub[:, :r], Vtb[:r].T
    Qs, Ps = Us[:, :r], Vts[:r].T
    Qu = np.linalg.qr(np.hstack([Ua, Ub]))[0]
    Pu = np.linalg.qr(np.hstack([Va, Vb]))[0]
    return {
        "own": corr(project_out(Ya, Ua, Va), project_out(Yb, Ub, Vb)),
        "shared": corr(project_out(Ya, Qs, Ps), project_out(Yb, Qs, Ps)),
        "union": corr(project_out(Ya, Qu, Pu), project_out(Yb, Qu, Pu)),
    }


def summarize(errs):
    e = np.array(errs)
    return {"bias": float(e.mean()), "se": float(e.std(ddof=1) / np.sqrt(len(e)))}


def experiment_methods():
    rng = np.random.default_rng(SEED_METHODS)
    errs = {}  # (scenario, method, rho) -> list of rho_hat - rho
    for rho in RHOS:
        for t in range(REPS):
            B = np.linalg.qr(rng.standard_normal((m, 2 * k)))[0]
            C = np.linalg.qr(rng.standard_normal((n, 2 * k)))[0]
            U, Uperp, V, Vperp = B[:, :k], B[:, k:], C[:, :k], C[:, k:]
            Za = rng.standard_normal((m, n)) / np.sqrt(n)
            Zb = rho * Za + np.sqrt(1 - rho ** 2) * rng.standard_normal((m, n)) / np.sqrt(n)
            Xa = (U * xs) @ V.T
            Ub = np.sqrt(C_ROT) * U + np.sqrt(1 - C_ROT) * Uperp
            Vb = np.sqrt(C_ROT) * V + np.sqrt(1 - C_ROT) * Vperp
            data = {"A": (Xa + Za, Xa + Zb), "B": (Xa + Za, (Ub * xs) @ Vb.T + Zb)}
            for scen, (Ya, Yb) in data.items():
                svds = [np.linalg.svd(Y, full_matrices=False) for Y in (Ya, Yb, Ya + Yb)]
                runs = {scen: method_estimates(Ya, Yb, svds, k)}
                if t == 0:
                    # local own and union must match the package
                    for meth in ("own", "union"):
                        d = runs[scen][meth] - residual_correlation(Ya, Yb, r=k, method=meth)
                        assert abs(d) < 1e-10, (meth, d)
                if scen == "A":
                    runs["C"] = method_estimates(Ya, Yb, svds, 2 * k)
                    runs["r4"] = {"union": method_estimates(Ya, Yb, svds, 4)["union"]}
                    runs["oracle"] = {"true_subspace": corr(project_out(Ya, U, V), project_out(Yb, U, V))}
                for name, ests in runs.items():
                    for meth, v in ests.items():
                        errs.setdefault((name, meth, rho), []).append(v - rho)
        print(f"  experiment 1: rho {rho} done", flush=True)
    out = {}
    for (name, meth, rho), e in errs.items():
        out.setdefault(name, {}).setdefault(meth, {})[str(rho)] = summarize(e)
    return out


def experiment_threshold():
    out = {}
    for rho in [NULL_RHO, NULL_RHO + NULL_SHIFT]:
        # same null seed at both rho, so the difference is due to rho alone
        _, _, _, bmu, bhi = simulated_cross_overlap_null(
            xs, xs, m, n, rho, trials=NULL_TRIALS, rng=np.random.default_rng(SEED_NULL))
        out[f"{rho:.3f}"] = {"bottom_mean": bmu, "bottom_hi97.5": bhi}
    lo, hi = out[f"{NULL_RHO:.3f}"]["bottom_hi97.5"], out[f"{NULL_RHO + NULL_SHIFT:.3f}"]["bottom_hi97.5"]
    out["rel_drop_if_rho_low"] = (hi - lo) / hi
    return out


def main():
    t0 = time.time()
    meth = experiment_methods()
    thr = experiment_threshold()

    print(f"\nexperiment 1: bias of rho_hat (mean over {REPS} reps, +- se)")
    rows = [(s, mt) for s in "ABC" for mt in METHODS] + [("r4", "union"), ("oracle", "true_subspace")]
    labels = {"A": "A same, r=6", "B": "B rotated, r=6", "C": "C over, r=12",
              "r4": "A data, r=4", "oracle": "A data"}
    print(f"  {'scenario':15s} {'method':14s} " + " ".join(f"{'rho=' + str(r):>18s}" for r in RHOS))
    for s, mt in rows:
        cells = [f"{meth[s][mt][str(r)]['bias']:+.5f}+-{meth[s][mt][str(r)]['se']:.5f}" for r in RHOS]
        print(f"  {labels[s]:15s} {mt:14s} " + " ".join(f"{c:>18s}" for c in cells))

    print(f"\nexperiment 2: null at rho vs rho + {NULL_SHIFT} ({k} spikes, {NULL_TRIALS} trials, null seed {SEED_NULL})")
    for key in [f"{NULL_RHO:.3f}", f"{NULL_RHO + NULL_SHIFT:.3f}"]:
        print(f"  rho {key}: bottom mean {thr[key]['bottom_mean']:.4f}  bottom 97.5% {thr[key]['bottom_hi97.5']:.4f}")

    def biases(s, mt, rhos=RHOS):
        return [meth[s][mt][str(r)]["bias"] for r in rhos]

    def span(v):
        # [closest to 0, furthest from 0]
        v = sorted(v, key=abs)
        return [v[0], v[-1]]

    def sgn(v):
        return f"{v:+.4f}"

    def rng_(v):
        return " to ".join(sgn(x) for x in v)

    # label -> (value, formatter)
    cited = {
        "E6a own, scenario A, range over rho": (span(biases("A", "own")), rng_),
        "E6b own, scenario B, worst": (span(biases("B", "own"))[1], sgn),
        "E6c own, scenario C (r=12), worst": (span(biases("C", "own"))[1], sgn),
        "E6d true-subspace control, largest |bias|": (
            max(abs(b) for b in biases("oracle", "true_subspace")), "{:.5f}".format),
        "E6d true-subspace control, largest se": (
            max(meth["oracle"]["true_subspace"][str(r)]["se"] for r in RHOS), "{:.5f}".format),
        "E6e union, scenario B, range over rho": (span(biases("B", "union")), rng_),
        "E6f rho where shared beats union, scenario A": (
            [r for r in RHOS if abs(meth["A"]["shared"][str(r)]["bias"]) < abs(meth["A"]["union"][str(r)]["bias"])], str),
        "E6f rho where shared beats union, scenario C": (
            [r for r in RHOS if abs(meth["C"]["shared"][str(r)]["bias"]) < abs(meth["C"]["union"][str(r)]["bias"])], str),
        "E7a union, scenario C (r=12), worst": (span(biases("C", "union"))[1], sgn),
        "E7b null bottom 97.5% at rho = 0.8": (thr[f"{NULL_RHO:.3f}"]["bottom_hi97.5"], "{:.4f}".format),
        "E7b null bottom 97.5% at rho = 0.805": (thr[f"{NULL_RHO + NULL_SHIFT:.3f}"]["bottom_hi97.5"], "{:.4f}".format),
        "E7b relative drop when rho is 0.005 low": (thr["rel_drop_if_rho_low"], "{:.1%}".format),
        "E7c union r=4 (A data), rho 0.5": (meth["r4"]["union"]["0.5"]["bias"], sgn),
        "E7c union r=4 (A data), rho 0.8": (meth["r4"]["union"]["0.8"]["bias"], sgn),
        "E7c union r=6 (same data), rho 0.5": (meth["A"]["union"]["0.5"]["bias"], sgn),
        "E7c union r=6 (same data), rho 0.8": (meth["A"]["union"]["0.8"]["bias"], sgn),
    }
    print("\ncited numbers (PREREGISTRATION.md section 8)")
    for key, (v, f) in cited.items():
        print(f"  {key:48s} {f(v)}")
    cited = {key: v for key, (v, _) in cited.items()}

    elapsed = time.time() - t0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "rho_bias_experiments.json", "w") as f:
        json.dump(dict(settings=dict(m=m, n=n, x=xs.tolist(), rhos=RHOS, reps=REPS, c_rot=C_ROT,
                                     seed_methods=SEED_METHODS, seed_null=SEED_NULL,
                                     null_rho=NULL_RHO, null_shift=NULL_SHIFT, null_trials=NULL_TRIALS),
                       methods=meth, threshold=thr, cited=cited, runtime_s=elapsed), f, indent=2)
    print(f"\ntotal runtime {elapsed:.1f}s")


if __name__ == "__main__":
    main()
