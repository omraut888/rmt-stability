"""Exploratory summaries of the Pythia extension (A9.7 (i), (ii), (iii), (v), (vi)), from committed records.

Descriptive only; H6 and H7 are scripts/h6_h7.py. Reads results/extension/
ext_<model>_<rev>.json for 1B, 1.4B, 6.9B and 12B, and, reported separately as an
exploratory replication (A9.10.3), 2.8B.

  (i)   per model, type and §4 checkpoint: (a) and (b) pass counts, and per type the
        first §4 checkpoint at which more than half the layers fail (a), as A3.1;
  (ii)  the same counts at step128, step256 and step512, and per type the first of
        all nine checkpoints at which more than half the matrices fail (a);
  (iii) best-case (a) pass counts at every checkpoint after step0, the median
        optimal sigma / sigma_hat, and how many optima sit on the grid edge;
  (v)   the medians of the cosine with step0 at step512, step1000, step36000, step72000
        and step143000, embed_in, and the A9.11.2 restart decision at the H6/H7 checkpoints;
  (vi)  by model (70M to 12B) and type, at step72000 and step143000, the median over
        layers of bulk KS / (a) threshold and of absolute bulk KS. 70M, 160M and 410M
        come from the Stage 1 trajectory summaries (results/stage1/).

Output: summary_extension.json in --out-dir; missing records are listed, not guessed.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import outputs
from extension_run import CHECKPOINTS, COUNTED, EXPLORATORY, RESTART_REVS
from restart_rule import COSINE_REVS, PREVIOUS, is_restart
from pythia import TYPES

ROOT = Path(__file__).resolve().parents[1]
SECTION4 = ["step0", "step1000", "step8000", "step36000", "step72000", "step143000"]
STAGE1 = {"70m": "512", "160m": "768", "410m": "1024"}


def first_majority_fail(counts, revs, t):
    for r in revs:
        c = counts.get(r, {}).get(t)
        if c and c["n"] - c["pass_a"] > c["n"] / 2:
            return r
    return None


def model_summary(recs):
    counts = {r: rec["pass_counts"] for r, rec in recs.items()}
    out = dict(checkpoints=list(recs), pass_counts=counts,
               first_majority_failing_a_section4={t: first_majority_fail(counts, SECTION4, t) for t in TYPES},
               first_majority_failing_a_all9={t: first_majority_fail(counts, CHECKPOINTS, t) for t in TYPES})
    out["best_case"] = {r: {t: dict(pass_a_best=counts[r][t]["pass_a_best"], grid_edge=counts[r][t]["grid_edge"],
                                    median_sigma_ratio=float(np.median([c["sigma_ratio"] for c in rec["matrices"].values()
                                                                        if c["type"] == t])))
                            for t in TYPES} for r, rec in recs.items() if r != "step0"}
    out["step0_cosine"] = {r: {k: recs[r]["step0_cosine"][k] for k in ("median", "n", "embed_in_cosine")}
                           for r in COSINE_REVS if r in recs and "step0_cosine" in recs[r]}
    out["restart"] = {r: is_restart(out["step0_cosine"][r]["median"], out["step0_cosine"][PREVIOUS[r]]["median"])
                      for r in RESTART_REVS if r in out["step0_cosine"] and PREVIOUS[r] in out["step0_cosine"]}
    out["scaling"] = {r: {t: dict(median_ks_over_threshold=float(np.median([c["bulk_ks"] / c["ks_threshold"] for c in cs])),
                                  median_bulk_ks=float(np.median([c["bulk_ks"] for c in cs])))
                          for t in TYPES for cs in [[c for c in recs[r]["matrices"].values() if c["type"] == t]]}
                      for r in ("step72000", "step143000") if r in recs}
    return out


def stage1_scaling(model):
    d = json.loads((ROOT / "results" / "stage1" / f"summary_trajectory_{model}.json").read_text())
    th = d["settings"]["thresholds"]
    h = STAGE1[model]
    shape_of = {t: (f"{h}x{h}" if t in ("Q", "K", "V", "attention.dense") else f"{h}x{4 * int(h)}") for t in TYPES}
    return {r: {t: dict(median_ks_over_threshold=float(np.median(np.array(d["summary"][t][r]["bulk_ks"]["per_layer"])
                                                                 / th[shape_of[t]]["ks_q99"])),
                        median_bulk_ks=float(d["summary"][t][r]["bulk_ks"]["median"])) for t in TYPES}
            for r in ("step72000", "step143000")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    outputs.add_out_dir(p)
    args = p.parse_args()
    out = outputs.out_dir(args.out_dir)
    committed = outputs.COMMITTED_DIR
    res = dict(amendment="A9.7 (i)-(iii), (v), (vi)", counted={}, exploratory_2_8b={}, missing={}, scaling={})
    for model in COUNTED + EXPLORATORY:
        recs = {r: json.loads((committed / f"ext_{model}_{r}.json").read_text())
                for r in CHECKPOINTS if (committed / f"ext_{model}_{r}.json").exists()}
        res["missing"][model] = [r for r in CHECKPOINTS if r not in recs]
        if recs:
            s = model_summary(recs)
            (res["counted"] if model in COUNTED else res["exploratory_2_8b"])[model] = s
            if model in COUNTED:
                res["scaling"][model] = s["scaling"]
    for model in STAGE1:
        res["scaling"][model] = stage1_scaling(model)
    (out / "summary_extension.json").write_text(json.dumps(res, indent=1))

    for group, label in (("counted", "counted models"), ("exploratory_2_8b", "2.8B, exploratory replication only")):
        for model, s in res[group].items():
            print(f"\npythia-{model} ({label}); (a) / best-case (a) / (b) passes per type")
            print(f"{'checkpoint':<11}" + "".join(f"{t:>20}" for t in TYPES))
            for r, c in s["pass_counts"].items():
                print(f"{r:<11}" + "".join(f"{c[t]['pass_a']:>6}/{c[t]['pass_a_best']:>3}/{c[t]['pass_b']:>3} of {c[t]['n']:<3}"
                                           for t in TYPES))
            print("  first §4 checkpoint with > half of layers failing (a):", s["first_majority_failing_a_section4"])
            print("  first of nine checkpoints with > half failing (a):", s["first_majority_failing_a_all9"])
            print("  cosine with step0:", {r: round(v["median"], 4) for r, v in s["step0_cosine"].items()},
                  "; A9.11.2 restarts:", {r: v["restart"] for r, v in s["restart"].items()})
    print("\nscaling (vi): median bulk KS / (a) threshold, step143000")
    for model, s in res["scaling"].items():
        if "step143000" in s:
            print(f"  {model:<5}" + "".join(f" {t}: {s['step143000'][t]['median_ks_over_threshold']:.1f}" for t in TYPES))
    print(f"\nmissing records: { {m: v for m, v in res['missing'].items() if v} }")
    print(f"wrote {out / 'summary_extension.json'}")


if __name__ == "__main__":
    main()
