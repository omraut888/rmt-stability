"""Regime trajectory (Amendment 2, analysis ii): exploratory and descriptive.

For every matrix of a Pythia model at steps 0, 1000, 8000, 36000, 72000 and
143000: bulk KS (gate a), bulk-vector IPR (gate b), the TW99 outlier count r
and the entry excess kurtosis, computed as in scripts/stage1_gate_and_regime.py.
Each checkpoint is analysed on its own; nothing is compared across checkpoints.
Pass flags for (a) and (b) are added where thresholds for the shape exist
(load_thresholds); they are descriptive here.

Outputs in results/stage1/: trajectory_<model>.json (every matrix, ignored by
git) and summary_trajectory_<model>.json (per type and checkpoint: median,
min and max over layers, pass counts, and the per-layer values; tracked).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis

from derive_regime_thresholds import bulk_ipr, bulk_ks, load_thresholds
from pythia import REVISIONS, TYPES, config, load_layer, open_rev, shapes
from stage1_gate_and_regime import OUT_DIR, spectrum

STATS = ["bulk_ks", "bulk_ipr", "r_tw99", "excess_kurtosis"]


def matrix_stats(Y, th):
    m, n = Y.shape
    cell = dict(shape=f"{m}x{n}", bulk_ks=bulk_ks(Y), bulk_ipr=bulk_ipr(Y), r_tw99=spectrum(Y)[2],
                excess_kurtosis=float(kurtosis(Y, axis=None)))
    if th is not None:
        cell.update(pass_a=bool(cell["bulk_ks"] <= th["ks_q99"]), pass_b=bool(cell["bulk_ipr"] <= th["ipr_q99"]))
    return cell


def summarize(cells, layers, revs):
    out = {}
    for t in TYPES:
        out[t] = {}
        for rev in revs:
            c = [cells[rev][f"{t}/{i}"] for i in layers]
            row = {s: dict(median=float(np.median([x[s] for x in c])), min=float(min(x[s] for x in c)),
                           max=float(max(x[s] for x in c)), per_layer=[x[s] for x in c]) for s in STATS}
            if "pass_a" in c[0]:
                row.update(pass_a=sum(x["pass_a"] for x in c), pass_b=sum(x["pass_b"] for x in c),
                           pass_ab=sum(x["pass_a"] and x["pass_b"] for x in c))
            out[t][rev] = row
    return out


def print_table(summary, revs, n):
    print(f"\nsummary (median over {n} layers [min, max]; pass counts where thresholds exist)")
    print(f"{'type':<18} {'checkpoint':<11} {'bulk KS':>24} {'bulk IPR':>22} {'r':>16} {'kurtosis':>22} {'(a)+(b)':>8}")
    for t, rows in summary.items():
        for j, rev in enumerate(revs):
            row = rows[rev]
            f = lambda s, fmt: f"{row[s]['median']:{fmt}} [{row[s]['min']:{fmt}}, {row[s]['max']:{fmt}}]"
            ab = f"{row['pass_ab']}/{n}" if "pass_ab" in row else "-"
            print(f"{t if j == 0 else '':<18} {rev:<11} {f('bulk_ks', '.4f'):>24} {f('bulk_ipr', '.2f'):>22}"
                  f" {f('r_tw99', '.0f'):>16} {f('excess_kurtosis', '.2f'):>22} {ab:>8}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="160m", help="Pythia size, e.g. 70m, 160m, 410m (default 160m)")
    p.add_argument("--layers", type=int, nargs="+", help="default: every layer")
    p.add_argument("--revisions", nargs="+", default=REVISIONS)
    p.add_argument("--out-dir", default=str(OUT_DIR))
    args = p.parse_args()

    t0 = time.time()
    cfg = config(args.model)
    layers = args.layers if args.layers is not None else list(range(cfg["num_hidden_layers"]))
    try:
        thresholds = load_thresholds(shapes(cfg))
    except FileNotFoundError as e:
        print(f"no pass flags: {e}")
        thresholds = {}
    print(f"model pythia-{args.model}, layers {layers}, revisions {args.revisions},"
          f" thresholds for {list(thresholds) or 'none'}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(repo=f"EleutherAI/pythia-{args.model}", layers=layers, revisions=args.revisions,
                    stats=STATS, thresholds=thresholds)

    cells = {}
    for rev in args.revisions:
        tr = time.time()
        cells[rev] = {}
        with open_rev(args.model, rev) as f:
            for i in layers:
                for t, Y in load_layer(f, i, cfg["num_attention_heads"]).items():
                    c = cells[rev][f"{t}/{i}"] = dict(type=t, layer=i, **matrix_stats(Y, thresholds.get(
                        f"{Y.shape[0]}x{Y.shape[1]}")))
                    flags = f" | (a) {'pass' if c['pass_a'] else 'FAIL'} (b) {'pass' if c['pass_b'] else 'FAIL'}" \
                        if "pass_a" in c else ""
                    print(f"{rev} {t:<18} layer {i:2d} | bulk KS {c['bulk_ks']:.4f} | bulk IPR {c['bulk_ipr']:.3f}"
                          f" | r {c['r_tw99']:3d} | kurt {c['excess_kurtosis']:7.2f}{flags}", flush=True)
        print(f"{rev}: done in {time.time() - tr:.0f}s", flush=True)
        # saved after every checkpoint so a long run can be interrupted
        with open(out_dir / f"trajectory_{args.model}.json", "w") as f:
            json.dump(dict(settings=settings, matrices=cells), f, indent=1)

    revs = list(cells)
    summary = summarize(cells, layers, revs)
    with open(out_dir / f"summary_trajectory_{args.model}.json", "w") as f:
        json.dump(dict(settings=settings, n_layers=len(layers), summary=summary), f, indent=1)
    print_table(summary, revs, len(layers))
    print(f"\ntotal runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
