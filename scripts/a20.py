"""Amendment 20.3: descriptive checks of the A17 comparison, from existing records only.

Reads results/extension/a17_control_cell<ii>.json, a17_trained_<model>.json and a17_summary.json, and the
committed records that define the A17 bands (through a17.band_members). Simulates nothing, reads no weights
and does not enter the A17.6 rule: the A17 outcomes (sigma_hat A, best-case C) stand whatever this shows.

  (i)   peak amplitude (max_pos) alongside location (max_pos_at) at sigma_hat and best-case, for the trained
        matrices of each counted band and each family's control replicates; counts of max_pos = 0,
        max_pos <= EPS and location = 0; and the band comparison with the controls of max_pos <= EPS excluded.
  (ii)  excluded and retained fractions at sigma_hat and best-case, trained and per family, with the
        difference of medians and whether the A17.3 tolerance (10% of the trained median) would hold.
  (iii) the controls at the true noise scale (curves.true_sigma) alongside sigma_hat and best-case, and the
        band comparison of trained matrices (at sigma_hat and at best-case) with controls at the true scale.

As a check, the band comparison at sigma_hat and best-case without exclusion must reproduce a17_summary.json.
Writes results/extension/a20_descriptive.json (refuses to overwrite). Usage: python a20.py
"""
import json
import sys
from pathlib import Path

import numpy as np

import a11
import a17

OUT = a11.ROOT / "results" / "extension"
EPS = 0.001  # A20.3(i), fixed in the amendment
TOL = 0.10   # A17.3
SCALES = ("sigma_hat", "best_case")
CTRL_SCALES = ("sigma_hat", "best_case", "true_sigma")


def dist(v):
    v = np.asarray(v, dtype=float)
    return dict(n=int(len(v)), median=float(np.median(v)), p10=float(np.percentile(v, 10)),
                p90=float(np.percentile(v, 90)))


def counts(amp, loc, eps=EPS):
    amp, loc = np.asarray(amp, float), np.asarray(loc, float)
    return dict(n=int(len(amp)), amp_zero=int(np.sum(amp == 0)), amp_le_eps=int(np.sum(amp <= eps)),
                loc_zero=int(np.sum(loc == 0)), loc_zero_with_positive_amp=int(np.sum((loc == 0) & (amp > 0))))


def compare(trained_locs, control_locs):
    """The A17.6 band comparison (a17.band_result), on any trained and control locations."""
    if len(control_locs) == 0:
        return None
    return a17.band_result(list(trained_locs), list(control_locs))


def tolerance(trained_median, family_median, tol=TOL):
    return dict(difference=float(family_median - trained_median),
                relative=float((family_median - trained_median) / trained_median),
                within=bool(abs(family_median - trained_median) <= tol * trained_median))


def band_data(shape, level, ctrl, trained, members):
    idx = {f: a11.cells().index(next(c for c in a11.cells() if (c["shape"], c["level"], c["family"]) ==
                                     (shape, level, f))) for f in a11.FAMILIES}
    cells = {f: ctrl[i] for f, i in idx.items()}
    if any(c["status"] != "matched" for c in cells.values()):
        return None
    tr = [trained[k]["curves"] for k in members[level]]
    reps = {f: [r["curves"] for r in c["replicates"]] for f, c in cells.items()}
    return tr, reps


def analyse(ctrl, trained, summary):
    out = dict(eps=EPS, bands={}, checks=[])
    for s in a11.SHAPES:
        members = a17.band_members(s)
        for lv in a11.RM_LEVELS:
            bd = band_data(s, lv, ctrl, trained, members)
            key = f"{s}/{lv}"
            if bd is None:
                out["bands"][key] = None
                continue
            tr, reps = bd
            band = dict(i={}, ii={}, iii={})
            for sc in SCALES:
                tl = [c[sc]["max_pos_at"] for c in tr]
                ta = [c[sc]["max_pos"] for c in tr]
                fam = {f: dict(location=dist([c[sc]["max_pos_at"] for c in v]),
                               amplitude=dist([c[sc]["max_pos"] for c in v]),
                               counts=counts([c[sc]["max_pos"] for c in v], [c[sc]["max_pos_at"] for c in v]))
                       for f, v in reps.items()}
                all_c = [c[sc] for v in reps.values() for c in v]
                kept = [c["max_pos_at"] for c in all_c if c["max_pos"] > EPS]
                full = compare(tl, [c["max_pos_at"] for c in all_c])
                ref = summary["scales"][sc]["shapes"][s]["bands"][lv]
                for k in ("trained_median", "control_min", "control_p5", "separated", "frac_below_control_min"):
                    if full[k] != ref[k]:
                        out["checks"].append(f"{key} {sc} {k}: {full[k]} vs a17_summary {ref[k]}")
                band["i"][sc] = dict(trained=dict(location=dist(tl), amplitude=dist(ta), counts=counts(ta, tl)),
                                     families=fam, comparison=full,
                                     comparison_excluding_le_eps=compare(tl, kept),
                                     n_controls_excluded=int(len(all_c) - len(kept)))
                te = [c[sc]["excluded_fraction"] for c in tr]
                tmed = float(np.median(te))
                band["ii"][sc] = dict(
                    trained=dict(excluded=dist(te), retained=dist(1 - np.asarray(te))),
                    families={f: dict(excluded=dist([c[sc]["excluded_fraction"] for c in v]),
                                      retained=dist([1 - c[sc]["excluded_fraction"] for c in v]),
                                      vs_trained=tolerance(tmed, float(np.median([c[sc]["excluded_fraction"]
                                                                                  for c in v]))))
                              for f, v in reps.items()})
            true = {f: dict(location=dist([c["true_sigma"]["max_pos_at"] for c in v]),
                            amplitude=dist([c["true_sigma"]["max_pos"] for c in v]),
                            excluded=dist([c["true_sigma"]["excluded_fraction"] for c in v]),
                            counts=counts([c["true_sigma"]["max_pos"] for c in v],
                                          [c["true_sigma"]["max_pos_at"] for c in v]))
                    for f, v in reps.items()}
            true_locs = [c["true_sigma"]["max_pos_at"] for v in reps.values() for c in v]
            band["iii"] = dict(families=true,
                               trained_sigma_hat_vs_controls_true=compare([c["sigma_hat"]["max_pos_at"] for c in tr],
                                                                          true_locs),
                               trained_best_case_vs_controls_true=compare([c["best_case"]["max_pos_at"] for c in tr],
                                                                          true_locs))
            out["bands"][key] = band
    out["shapes"] = shape_rollup(out["bands"])
    return out


def shape_rollup(bands):
    """Descriptive shape-level separation (A17.6 shape rule) for each comparison computed per band."""
    comps = {"sigma_hat": ("i", "sigma_hat", "comparison"), "best_case": ("i", "best_case", "comparison"),
             "sigma_hat_excluding_le_eps": ("i", "sigma_hat", "comparison_excluding_le_eps"),
             "best_case_excluding_le_eps": ("i", "best_case", "comparison_excluding_le_eps"),
             "trained_sigma_hat_vs_controls_true": ("iii", None, "trained_sigma_hat_vs_controls_true"),
             "trained_best_case_vs_controls_true": ("iii", None, "trained_best_case_vs_controls_true")}
    out = {}
    for name, (part, sc, k) in comps.items():
        shapes = {}
        for s in a11.SHAPES:
            res = {}
            for lv in a11.RM_LEVELS:
                b = bands[f"{s}/{lv}"]
                res[lv] = None if b is None else (b[part][sc][k] if sc else b[part][k])
            shapes[s] = a17.shape_result(res)
        out[name] = dict(shapes={s: v["separated"] for s, v in shapes.items()},
                         n_separated=sum(v["separated"] for v in shapes.values()),
                         descriptive_outcome=a17.outcome(shapes))
    return out


def load_inputs(in_dir=OUT):
    ctrl = {i: json.loads((in_dir / f"a17_control_cell{i:02d}.json").read_text()) for i in range(36)}
    trained = {}
    for m in a17.MODELS:
        trained.update(json.loads((in_dir / f"a17_trained_{m}.json").read_text())["matrices"])
    summary = json.loads((in_dir / "a17_summary.json").read_text())
    return ctrl, trained, summary


def main():
    dest = OUT / "a20_descriptive.json"
    if dest.exists():
        sys.exit(f"refusing to overwrite {dest}")
    res = analyse(*load_inputs())
    res.update(amendment="A20.3", code_commit=a11._commit(),
               note="descriptive; the A17 outcomes (sigma_hat A, best-case C) stand under A17.6 whatever this shows")
    dest.write_text(json.dumps(res, indent=1))
    print(f"wrote {dest}; {len(res['checks'])} check failures")
    return 1 if res["checks"] else 0


if __name__ == "__main__":
    sys.exit(main())
