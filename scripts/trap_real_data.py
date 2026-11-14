"""The real-data trap (PREREGISTRATION.md, Amendment 4, A4.6 (i)): exploratory and descriptive.

The naive comparison §2 and §8 (entry 4) warn against, run on real weights to
show the trap, not to test stability. For every matrix of Pythia-70M, 160M and
410M (local cache), step72000 against step143000:
  - bottom-40 windowed overlap: the mean over the bottom 40 left singular
    directions i of windowed_overlap(|U72^T U143|^2, i, w = 2), as in
    validate_rho.py, against the iid floor (mean truncated window size)/m (rmt.overlap.iid_floor; 4.925/m for 40 and w = 2); reported as obs/floor;
  - the union-subspace rho_hat (rmt.null.residual_correlation, method "union")
    with r = max(r72, r143), the TW99 outlier counts of the two matrices
    (stage1_gate_and_regime.spectrum).
No null comparison: the rho-null is uncalibrated in this regime (A2.3 (iii)).
A ratio above 1 is not evidence of learned stable structure.

Output: results/exploratory/trap_real_data.json (every matrix, and per model
and type the median, min and max of obs/floor and rho_hat).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from pythia import TYPES, config, load_layer, open_rev
from rmt.null import residual_correlation
from rmt.overlap import iid_floor, squared_overlaps, windowed_overlap
from stage1_gate_and_regime import spectrum

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "exploratory"
REV_A, REV_B = "step72000", "step143000"
WINDOW, N_BOTTOM = 2, 40
MODELS = ["70m", "160m", "410m"]


def trap_cell(Ya, Yb):
    m = Ya.shape[0]
    Ua = np.linalg.svd(Ya, full_matrices=False)[0]
    Ub = np.linalg.svd(Yb, full_matrices=False)[0]
    O = squared_overlaps(Ua, Ub)
    bottom = float(np.mean([windowed_overlap(O, i, WINDOW) for i in range(m - N_BOTTOM, m)]))
    floor = iid_floor(m, N_BOTTOM, WINDOW)
    ra, rb = spectrum(Ya)[2], spectrum(Yb)[2]
    r = max(ra, rb)
    return dict(shape=f"{m}x{Ya.shape[1]}", bottom_overlap=bottom, floor=floor, obs_over_floor=bottom / floor,
                r_a=ra, r_b=rb, r_union=r, rho_hat=residual_correlation(Ya, Yb, r=r, method="union"))


def summarize(cells):
    out = {}
    for t in TYPES:
        c = [v for v in cells.values() if v["type"] == t]
        out[t] = {s: dict(median=float(np.median([x[s] for x in c])), min=float(min(x[s] for x in c)),
                          max=float(max(x[s] for x in c))) for s in ("obs_over_floor", "rho_hat")}
        out[t]["n_layers"] = len(c)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--layers", type=int, nargs="+", help="smoke tests only: restrict layers")
    p.add_argument("--types", nargs="+", choices=TYPES, help="smoke tests only: restrict types")
    p.add_argument("--out", type=Path, default=OUT_DIR / "trap_real_data.json")
    args = p.parse_args()
    t0 = time.time()
    report = dict(settings=dict(revisions=[REV_A, REV_B], window=WINDOW, n_bottom=N_BOTTOM, side="left",
                                rho="union, r = max(r_a, r_b)", restricted=bool(args.layers or args.types)),
                  models={})
    for model in args.models:
        cfg = config(model)
        layers = args.layers if args.layers is not None else list(range(cfg["num_hidden_layers"]))
        types = args.types or TYPES
        cells = {}
        tm = time.time()
        with open_rev(model, REV_A) as fa, open_rev(model, REV_B) as fb:
            for i in layers:
                A = load_layer(fa, i, cfg["num_attention_heads"])
                B = load_layer(fb, i, cfg["num_attention_heads"])
                for t in types:
                    c = cells[f"{t}/{i}"] = dict(type=t, layer=i, **trap_cell(A[t], B[t]))
                    print(f"{model} {t:<18} layer {i:2d} | bottom overlap {c['bottom_overlap']:.4f} "
                          f"({c['obs_over_floor']:.1f}x floor) | rho_hat {c['rho_hat']:.3f} | r {c['r_a']}/{c['r_b']}",
                          flush=True)
        report["models"][model] = dict(matrices=cells, summary=summarize(cells) if not args.types else None,
                                       runtime_s=round(time.time() - tm, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))

    print("\nsummary (median over layers [min, max]); descriptive, no null comparison")
    for model, res in report["models"].items():
        for t, row in (res["summary"] or {}).items():
            f = lambda s, fmt: f"{row[s]['median']:{fmt}} [{row[s]['min']:{fmt}}, {row[s]['max']:{fmt}}]"
            print(f"{model:<5} {t:<18} obs/floor {f('obs_over_floor', '.2f'):>22}   rho_hat {f('rho_hat', '.3f'):>22}")
    print(f"\nwritten {args.out}\ntotal runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
