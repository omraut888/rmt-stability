"""Version 2 of the PolyPythia summary (PREREGISTRATION.md, Amendment 6, A6.2): post-restart checkpoints excluded.

The checkpoints after a restart verified by integrity_polypythia.py (A6.1) are
dropped from polypythia_full.json, and the rest is summarised exactly as
polypythia_regime.summarize does for version 1. No download, no new statistic.

Output: results/exploratory/summary_polypythia_excl_restarts.json (tracked).
"""
import argparse
import json
from pathlib import Path

from polypythia_regime import summarize

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "exploratory"
EXCLUDED = ["410m/seed3/step143000", "410m/seed4/step143000"]  # A6.1: restarts at step75000-76000, step122000-123000


def exclude(full, excluded=EXCLUDED):
    missing = [k for k in excluded if k not in full]
    if missing:
        raise KeyError(f"excluded checkpoints not in the full record: {missing}")
    return {k: v for k, v in full.items() if k not in excluded}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    full = json.loads((args.out_dir / "polypythia_full.json").read_text())
    kept = exclude(full)
    out = args.out_dir / "summary_polypythia_excl_restarts.json"
    out.write_text(json.dumps(dict(thresholds="results/synthetic/regime_thresholds*.json", excluded=EXCLUDED,
                                   rule="PREREGISTRATION.md A6.2", n_checkpoints=len(kept), summary=summarize(kept)),
                              indent=1))
    print(f"{len(kept)} of {len(full)} checkpoints kept, excluded {EXCLUDED}; wrote {out}")


if __name__ == "__main__":
    main()
