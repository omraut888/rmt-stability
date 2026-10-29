"""A/A test of the H5 per-unit procedure (PREREGISTRATION.md, Amendment 5, A5.3).

Existing unit files only (100% dose); no eval is run. For each model, checkpoint,
intervention and ordered pair of draws (j, k), j != k: A(w) = NLL_{X,j}(w) -
NLL_{X,k}(w), the A4.4 one-sided paired bootstrap for mean A > 0 (10,000
resamples, the same index matrix, seed 0), and BH at q = 0.01 across the model's
units within each (model, checkpoint, intervention, ordered pair) family.

Reported per family and pooled per model and checkpoint: the fraction of units
significant after BH, the unadjusted fraction with p <= 0.01, and the median p.
Under a valid procedure the draws are exchangeable, every unit is null, and the
two fractions should be near 0 and near 0.01. A5.3's rule: the procedure is
anticonservative for a model and checkpoint if the pooled unadjusted fraction
exceeds 0.05. A/A compares draws of one intervention only, so no bulk-versus-noise
contrast is computed or printed.

Output: printed table and results/h5/aa_diagnostic.json.
"""
import argparse
import json
from datetime import datetime
from itertools import permutations
from pathlib import Path

import numpy as np

import analyze_h5 as A

MODELS = ["70m", "160m"]
CHECKPOINTS = ["step0", "step143000"]
ALPHA = 0.01
RULE = 0.05
PAIRS = list(permutations(range(A.DRAWS), 2))


def family(units, x, j, k, idx):
    """p-values and BH rejections over units for A = draw j - draw k of intervention x."""
    p = np.array([A.p_one_sided(arrs[x][j] - arrs[x][k], idx) for arrs in units])
    return p, A.bh_reject(p)


def summarize(p, reject):
    return dict(n_units=len(p), frac_bh=float(reject.mean()), frac_p01=float(np.mean(p <= ALPHA)),
                median_p=float(np.median(p)))


def diagnose(root, model, ckpt):
    run = A.load_run(root, model, ckpt)
    if run["status"] != "complete":
        return dict(status=run["status"])
    units = [run["units"][k] for k in sorted(run["units"], key=lambda k: (A.TYPES.index(k[0]), k[1]))]
    idx = A.boot_index(len(run["base"]))
    fams, ps, rejects = {}, [], []
    for x in A.INTERVENTIONS:
        for j, k in PAIRS:
            p, rj = family(units, x, j, k, idx)
            fams[f"{x}/draw{j}-draw{k}"] = summarize(p, rj)
            ps.append(p)
            rejects.append(rj)
    pooled = summarize(np.concatenate(ps), np.concatenate(rejects))
    per_x = {x: summarize(np.concatenate([p for (f, p) in zip(fams, ps) if f.startswith(x + "/")]),
                          np.concatenate([r for (f, r) in zip(fams, rejects) if f.startswith(x + "/")]))
             for x in A.INTERVENTIONS}
    return dict(status="complete", pooled=pooled, anticonservative=pooled["frac_p01"] > RULE,
                per_intervention=per_x, families=fams)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=A.H5_ROOT)
    args = ap.parse_args()
    report = dict(time=datetime.now().isoformat(timespec="seconds"), amendment="A5.3", n_boot=A.N_BOOT,
                  boot_seed=A.BOOT_SEED, q=A.Q, alpha=ALPHA, rule=RULE, results={})
    print(f"A/A diagnostic (A5.3): fraction of units significant, BH q = {A.Q} within each family; "
          f"unadjusted p <= {ALPHA}; median p")
    for model in MODELS:
        for ckpt in CHECKPOINTS:
            r = report["results"][f"{model}/{ckpt}"] = diagnose(args.root, model, ckpt)
            if r["status"] != "complete":
                print(f"\n{model} {ckpt}: run {r['status']}")
                continue
            pl = r["pooled"]
            print(f"\n{model} {ckpt}: pooled over {len(r['families'])} families x {pl['n_units'] // len(r['families'])}"
                  f" units: BH {pl['frac_bh']:.3f}, p <= {ALPHA} {pl['frac_p01']:.3f}, median p {pl['median_p']:.3f}"
                  f" -> {'ANTICONSERVATIVE' if r['anticonservative'] else 'not anticonservative'} "
                  f"(rule: p <= {ALPHA} fraction > {RULE})")
            for x, s in r["per_intervention"].items():
                fs = [f for f in r["families"] if f.startswith(x + "/")]
                bh = [r["families"][f]["frac_bh"] for f in fs]
                print(f"  {x:<10} BH {s['frac_bh']:.3f} (families {min(bh):.3f}-{max(bh):.3f}), "
                      f"p <= {ALPHA} {s['frac_p01']:.3f}, median p {s['median_p']:.3f}")
    out = args.root / "aa_diagnostic.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
