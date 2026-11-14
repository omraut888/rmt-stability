"""Bottom-40 overlap ratios against the exact iid floor, from the committed raw overlaps.

The committed trap records divide the bottom-40 windowed overlap (w = 2) by (2w + 1)/m = 5/m.
windowed_overlap truncates the window at the end of the spectrum, so the expected overlap of
random bases is 4.925/m (rmt.overlap.iid_floor). This script recomputes every ratio from the
stored raw values, without rerunning anything:

  results/synthetic/synthetic_validation_rho.json   bottom_obs, bottom_null_mean, bottom_null_hi
  results/exploratory/trap_real_data.json           bottom_overlap, shape, type, rho_hat

and checks that each stored floor is the legacy 5/m. The null comparisons, coverage results and
Spearman correlations do not depend on the floor; every ratio is scaled by 5 / 4.925 = 1.0152.

Output: results/exploratory/trap_exact_floor.json (refuses to overwrite).
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from rmt.overlap import iid_floor

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "results" / "synthetic" / "synthetic_validation_rho.json"
REAL = ROOT / "results" / "exploratory" / "trap_real_data.json"
OUT = ROOT / "results" / "exploratory" / "trap_exact_floor.json"
N_BOTTOM, WINDOW = 40, 2


def synthetic(path=SYN):
    runs = json.loads(Path(path).read_text())["runs"]
    seeds = sorted(runs)
    rhos = sorted(runs[seeds[0]], key=float)
    legacy = runs[seeds[0]][rhos[0]]["bottom_floor"]
    m = round(5 / legacy)
    floor = iid_floor(m, N_BOTTOM, WINDOW)
    out = {}
    for r in rhos:
        cells = [runs[s][r] for s in seeds]
        assert all(abs(c["bottom_floor"] - 5 / m) < 1e-15 for c in cells), "stored floor is not 5/m"
        obs = [c["bottom_obs"] / floor for c in cells]
        hi = [c["bottom_null_hi"] / floor for c in cells]
        out[r] = dict(obs_over_floor=obs, null_mean_over_floor=[c["bottom_null_mean"] / floor for c in cells],
                      null_hi_over_floor=hi, mean_obs=float(np.mean(obs)), mean_null_hi=float(np.mean(hi)),
                      any_obs_above_own_null_hi=bool(any(o > h for o, h in zip(obs, hi))))
    return dict(m=m, floor=floor, legacy_floor=5 / m, seeds=seeds, rhos=rhos, by_rho=out)


def real(path=REAL):
    models = json.loads(Path(path).read_text())["models"]
    out, allr = {}, []
    for model, d in models.items():
        mats = {}
        for k, c in d["matrices"].items():
            m = int(c["shape"].split("x")[0])
            assert abs(c["floor"] - 5 / m) < 1e-15, f"{model} {k}: stored floor is not 5/m"
            mats[k] = dict(type=c["type"], rho_hat=c["rho_hat"], obs_over_floor=c["bottom_overlap"] / iid_floor(m, N_BOTTOM, WINDOW))
        ratios = [v["obs_over_floor"] for v in mats.values()]
        allr += ratios
        by_type = {}
        for v in mats.values():
            by_type.setdefault(v["type"], []).append(v["obs_over_floor"])
        out[model] = dict(matrices=mats, min=float(min(ratios)), max=float(max(ratios)),
                          median_by_type={t: float(np.median(v)) for t, v in by_type.items()},
                          spearman_ratio_rho_hat=float(spearmanr(ratios, [v["rho_hat"] for v in mats.values()])[0]))
    meds = [(t, v) for d in out.values() for t, v in d["median_by_type"].items()]
    att = [v for t, v in meds if not t.startswith("mlp")]
    mlp = [v for t, v in meds if t.startswith("mlp")]
    return dict(models=out, min=float(min(allr)), max=float(max(allr)),
                attention_type_medians=[float(min(att)), float(max(att))],
                mlp_type_medians=[float(min(mlp)), float(max(mlp))])


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    syn, rl = synthetic(), real()
    res = dict(note="Ratios against the exact iid floor (mean truncated window size / m), recomputed from the "
                    "committed raw overlaps; the committed records used (2w + 1)/m.",
               n_bottom=N_BOTTOM, window=WINDOW, scale_vs_legacy=5 / (iid_floor(1000, N_BOTTOM, WINDOW) * 1000),
               synthetic=syn, real=rl)
    OUT.write_text(json.dumps(res, indent=1))
    print("synthetic mean obs/floor:", {r: round(v["mean_obs"], 2) for r, v in syn["by_rho"].items()})
    print("real range %.2f-%.2f; attention type medians %.2f-%.2f; MLP %.2f-%.2f" %
          (rl["min"], rl["max"], *rl["attention_type_medians"], *rl["mlp_type_medians"]))
    print("spearman:", {m: round(v["spearman_ratio_rho_hat"], 2) for m, v in rl["models"].items()})
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
