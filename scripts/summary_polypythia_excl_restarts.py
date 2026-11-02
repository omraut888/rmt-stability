"""Version 2 of the PolyPythia summary (PREREGISTRATION.md, Amendment 6, A6.2): post-restart checkpoints excluded.

The checkpoints after a restart verified by integrity_polypythia.py (A6.1) are
dropped from polypythia_full.json, and the rest is summarised exactly as
polypythia_regime.summarize does for version 1. No download, no new statistic.

Also records, by identity, every trained matrix-checkpoint (step 8000 onward) that
passes gate (a), over seed 0 (results/stage1/trajectory_<size>.json, from
regime_trajectory.py) and seeds 1-9 (polypythia_full.json, restarts excluded),
using the stored pass flags and the thresholds for the matrix's shape.

Outputs (tracked): results/exploratory/summary_polypythia_excl_restarts.json and
results/exploratory/gate_a_passes.json.
"""
import argparse
import json
from pathlib import Path

from derive_regime_thresholds import load_thresholds
from polypythia_regime import SIZES, summarize

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "exploratory"
STAGE1_DIR = ROOT / "results" / "stage1"
FIRST_TRAINED_STEP = 8000
EXCLUDED = ["410m/seed3/step143000", "410m/seed4/step143000"]  # A6.1: restarts at step75000-76000, step122000-123000


def exclude(full, excluded=EXCLUDED):
    missing = [k for k in excluded if k not in full]
    if missing:
        raise KeyError(f"excluded checkpoints not in the full record: {missing}")
    return {k: v for k, v in full.items() if k not in excluded}


def seed0_records(stage1_dir=STAGE1_DIR, sizes=SIZES):
    """Seed-0 per-matrix records from regime_trajectory.py, keyed like polypythia_full.json."""
    out = {}
    for size in sizes:
        traj = json.loads((stage1_dir / f"trajectory_{size}.json").read_text())
        for rev, cells in traj["matrices"].items():
            out[f"{size}/seed0/{rev}"] = dict(matrices=cells)
    return out


def gate_a_passes(records, thresholds, first_step=FIRST_TRAINED_STEP):
    """Every matrix-checkpoint at step >= first_step whose stored gate-(a) flag is set, sorted."""
    rows = []
    for key, rec in records.items():
        size, seed, rev = key.split("/")
        step = int(rev.removeprefix("step"))
        if step < first_step:
            continue
        for c in rec["matrices"].values():
            if not c["pass_a"]:
                continue
            th = thresholds[c["shape"]]
            if not c["bulk_ks"] <= th["ks_q99"]:
                raise ValueError(f"{key} {c['type']}/{c['layer']}: pass_a set but KS above the threshold")
            rows.append(dict(size=size, seed=int(seed.removeprefix("seed")), step=step, type=c["type"],
                             layer=c["layer"], bulk_ks=c["bulk_ks"], ks_threshold=th["ks_q99"],
                             bulk_ipr=c["bulk_ipr"], ipr_threshold=th["ipr_q99"], pass_b=c["pass_b"]))
    return sorted(rows, key=lambda r: (SIZES.index(r["size"]), r["seed"], r["step"], r["type"], r["layer"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--stage1-dir", type=Path, default=STAGE1_DIR)
    args = p.parse_args()
    full = json.loads((args.out_dir / "polypythia_full.json").read_text())
    kept = exclude(full)
    out = args.out_dir / "summary_polypythia_excl_restarts.json"
    out.write_text(json.dumps(dict(thresholds="results/synthetic/regime_thresholds*.json", excluded=EXCLUDED,
                                   rule="PREREGISTRATION.md A6.2", n_checkpoints=len(kept), summary=summarize(kept)),
                              indent=1))
    print(f"{len(kept)} of {len(full)} checkpoints kept, excluded {EXCLUDED}; wrote {out}")
    records = {**seed0_records(args.stage1_dir), **kept}
    passes = gate_a_passes(records, load_thresholds())
    out = args.out_dir / "gate_a_passes.json"
    out.write_text(json.dumps(dict(
        description=f"trained matrix-checkpoints (step >= {FIRST_TRAINED_STEP}) passing gate (a), seeds 0-9",
        sources=["results/stage1/trajectory_<size>.json (seed 0)", "results/exploratory/polypythia_full.json (seeds 1-9)"],
        excluded=EXCLUDED, rule="PREREGISTRATION.md A6.2", thresholds="results/synthetic/regime_thresholds*.json",
        n_checkpoints=sum(int(k.split("/")[2].removeprefix("step")) >= FIRST_TRAINED_STEP for k in records),
        n_passes=len(passes), passes=passes), indent=1))
    print(f"{len(passes)} trained gate-(a) passes; wrote {out}")


if __name__ == "__main__":
    main()
