"""Figure 1: gate (a) at sigma_hat for trained matrices and the high-rank Gaussian controls (A11.1).

Reads the same records as a11_control.py (whose functions it reuses): the 36 control cells
(results/extension/a11_control_cell<ii>.json, 100 matrices each) and the trained matrices of the six shapes
(Pythia-160M, 1B, 1.4B and 12B at step72000 and step143000; 1056 in all). No weights are read.

  gate_vs_controls.pdf   KS over the bulk-fit threshold at the median-based sigma_hat, per shape: every trained
                         matrix (ink) and every control matrix of the S1 and S2 families (violet, filled and
                         open), the controls pooled over the three r/m bands of the shape (300 per family).
                         Horizontal jitter only separates the points. Values above the line fail.
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S
from a11_control import FAMILIES, LEVELS, SHAPE_LABEL, SHAPES, control, trained


def main():
    S.setup()
    rng = np.random.default_rng(0)  # jitter only
    style = {"trained": dict(color=S.INK, s=3, lw=0, alpha=0.6),
             "S1": dict(color=S.VIOLET, s=3, lw=0, alpha=0.5),
             "S2": dict(facecolors="none", edgecolors=S.VIOLET, s=3, lw=0.4, alpha=0.6)}
    label = {"trained": "trained (Pythia-160M to 12B)", "S1": "spread-strength controls", "S2": "resampled-strength controls"}
    off = {"trained": -0.27, "S1": 0.0, "S2": 0.27}
    fig, ax = plt.subplots(figsize=(S.FULL_WIDTH, 2.1), constrained_layout=True)
    n_tr = n_ct = 0
    for i, s in enumerate(SHAPES):
        vals = {"trained": np.array([r[2] for r in trained(s)])}
        for f in FAMILIES:
            vals[f] = np.concatenate([control(s, lv, f)[0] for lv in LEVELS])
        n_tr += len(vals["trained"]); n_ct += len(vals["S1"]) + len(vals["S2"])
        for k, v in vals.items():
            x = i + off[k] + rng.uniform(-0.09, 0.09, len(v))
            ax.scatter(x, v, label=label[k] if i == 0 else None, zorder=2, **style[k])
            ax.plot([i + off[k] - 0.11, i + off[k] + 0.11], [np.median(v)] * 2, color=S.GREY_DARK, lw=0.9, zorder=3)
    assert (n_tr, n_ct) == (1056, 3600), (n_tr, n_ct)
    S.gate_line(ax)
    ax.set_yscale("log")
    ax.set_ylim(0.8, 400)
    ax.set_ylabel("bulk KS / bulk-fit threshold\nat $\\hat\\sigma$")
    ax.set_xticks(range(len(SHAPES)), [SHAPE_LABEL[s] for s in SHAPES])
    ax.set_xlim(-0.6, len(SHAPES) - 0.4)
    ax.legend(loc="upper left", ncol=3, fontsize=6.5, handletextpad=0.2, columnspacing=1.0, markerscale=2.5)
    S.save(fig, "gate_vs_controls.pdf")


if __name__ == "__main__":
    main()
