"""Exploratory draw-level reanalysis of H5 (PREREGISTRATION.md, Amendment 5, A5.4). Descriptive only.

The 3 draws are replicates. For unit u and draw j, d_{u,j} = mean_w (NLL_{bulk,j}(w)
- NLL_{subspace,j}(w)), and the same with isotropic noise as a secondary. Per unit:
d̄_u (the A4.4 mean D), the between-draw SD s_u, t_u = d̄_u / (s_u / sqrt 3), and
whether all three d_{u,j} > 0. Reported per model and checkpoint: median and range
of t_u, the fraction of units with all three d_{u,j} > 0, the fraction of step143000
units whose t_u exceeds the 95th percentile of the same model's step-0 t_u, and per
type the median d̄_u and the per-draw relative perplexity increases. No significance
claim; it cannot overturn A5.1-A5.2.

Scope: 70M step0, 160M step0 and 160M step143000. 70M step143000 is excluded while
the 70M step-0 check stands failed (A4.5) and is never loaded.

Output: printed tables and results/h5/draw_level.json.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import analyze_h5 as A

SCOPE = [("70m", "step0"), ("160m", "step0"), ("160m", "step143000")]
CONTRASTS = {"D": "subspace", "D_iso": "isotropic"}
REF_PCT = 95


def unit_draw_stats(base, arrs):
    """Per-draw contrasts and the per-unit draw-level summaries."""
    out = {}
    for name, x in CONTRASTS.items():
        d = (arrs["bulk"] - arrs[x]).mean(axis=1)  # one value per draw; the baseline cancels
        s = d.std(ddof=1)
        out[name] = dict(d=d.tolist(), mean=float(d.mean()), sd=float(s),
                         t=float(d.mean() / (s / np.sqrt(len(d)))) if s > 0 else float(np.sign(d.mean()) * np.inf),
                         all_positive=bool((d > 0).all()))
    out["rel_increase_draws"] = {x: [A.rel_increase(arrs[x][j] - base) for j in range(len(arrs[x]))]
                                 for x in A.INTERVENTIONS}
    return out


def summarize(units, ref_t=None):
    res = {}
    for name in CONTRASTS:
        t = np.array([u[name]["t"] for u in units.values()])
        res[name] = dict(n_units=len(t), t_median=float(np.median(t)), t_min=float(t.min()), t_max=float(t.max()),
                         frac_all_positive=float(np.mean([u[name]["all_positive"] for u in units.values()])))
        if ref_t is not None:
            thr = float(np.percentile(ref_t[name], REF_PCT))
            res[name].update(step0_t_p95=thr, frac_above_step0_p95=float(np.mean(t > thr)))
    per_type = {}
    for t in A.TYPES:
        us = [u for (tt, _), u in units.items() if tt == t]
        per_type[t] = dict(
            median_mean={name: float(np.median([u[name]["mean"] for u in us])) for name in CONTRASTS},
            rel_increase_median_per_draw={x: np.median([u["rel_increase_draws"][x] for u in us], axis=0).tolist()
                                          for x in A.INTERVENTIONS})
    res["per_type"] = per_type
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=A.H5_ROOT)
    args = ap.parse_args()
    report = dict(time=datetime.now().isoformat(timespec="seconds"), amendment="A5.4", ref_percentile=REF_PCT,
                  scope=[f"{m}/{c}" for m, c in SCOPE], excluded=["70m/step143000 (A4.5: step-0 check failed)"],
                  results={})
    ref = {}
    print("draw-level reanalysis (A5.4), descriptive only")
    for model, ckpt in SCOPE:
        run = A.load_run(args.root, model, ckpt)
        if run["status"] != "complete":
            report["results"][f"{model}/{ckpt}"] = dict(status=run["status"])
            print(f"\n{model} {ckpt}: run {run['status']}")
            continue
        units = {k: unit_draw_stats(run["base"], v) for k, v in run["units"].items()}
        if ckpt == "step0":
            ref[model] = {name: np.array([u[name]["t"] for u in units.values()]) for name in CONTRASTS}
        s = summarize(units, ref.get(model) if ckpt != "step0" else None)
        s["units"] = {f"{t}/L{layer:02d}": u for (t, layer), u in units.items()}
        report["results"][f"{model}/{ckpt}"] = dict(status="complete", **s)
        print(f"\n{model} {ckpt}")
        for name in CONTRASTS:
            r = s[name]
            line = (f"  {name:<6} t_u median {r['t_median']:+.2f} [{r['t_min']:+.2f}, {r['t_max']:+.2f}]; "
                    f"all 3 draws > 0 in {r['frac_all_positive']:.3f} of {r['n_units']} units")
            if "step0_t_p95" in r:
                line += (f"; t_u above step-0 {REF_PCT}th percentile ({r['step0_t_p95']:+.2f}) in "
                         f"{r['frac_above_step0_p95']:.3f}")
            print(line)
        print(f"  per type: median d̄_u (nats/token) for D, D_iso; median relative perplexity increase per draw")
        for t, r in s["per_type"].items():
            rel = "  ".join(f"{x} " + "/".join(f"{v:+.2%}" for v in r["rel_increase_median_per_draw"][x])
                            for x in A.INTERVENTIONS)
            print(f"    {t:<18} D {r['median_mean']['D']:+.5f}  D_iso {r['median_mean']['D_iso']:+.5f}  {rel}")
    out = args.root / "draw_level.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
