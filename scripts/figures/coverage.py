"""Figure: where the Gaussian and resampled nulls are calibrated.

Reads
  results/synthetic/validate_heavy_tail.json             Stage 1b, Gaussian null, r = 6 (A1.1)
  results/synthetic/validate_resampled_null_fixed_r.json  Stage 1c, resampled null, r = 6 (A1.2)
  results/synthetic/validate_resampled_null.json          Stage 1c, resampled null, r by parallel analysis (A1.2)
  results/stage1/summary_160m.json                        gate (c) on Pythia-160M residuals (A2.1)
No weights are read.

  coverage.pdf  (a) share of the 90 top-direction overlaps inside the null's 95% band,
                with its Wilson 95% interval, per noise condition and null. The dashed
                line is 82/90, the gate (c) and w = 2 rule (A1.4, A1.5); the dotted line
                is the nominal 0.95.
                (b) gate (c) on Pythia-160M step143000: synthetic noise resampled iid
                from the residual entries of each matrix type, primary Gaussian null.
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S

CONDITIONS = ["gauss", "t5", "t3", "powerlaw", "gauss_sq", "t3_sq"]
COND_LABEL = {
    "gauss": "Gaussian", "t5": r"$t_5$", "t3": r"$t_3$", "powerlaw": "power-law bulk",
    "gauss_sq": "Gaussian, square", "t3_sq": r"$t_3$, square",
}
NULLS = [
    ("synthetic/validate_heavy_tail.json", "Gaussian null, $r=6$",
     dict(marker="o", mfc=S.VIOLET, mec=S.VIOLET, color=S.VIOLET)),
    ("synthetic/validate_resampled_null_fixed_r.json", "resampled null, $r=6$",
     dict(marker="s", mfc="white", mec=S.VIOLET, color=S.VIOLET)),
    ("synthetic/validate_resampled_null.json", "resampled null, $r$ by PA",
     dict(marker="^", mfc=S.VIOLET_LIGHT, mec=S.VIOLET_LIGHT, color=S.VIOLET_LIGHT)),
]
GATE_C = 82 / 90


def interval(ax, y, rec, style, label=None):
    lo, hi = rec["coverage_wilson95"]
    c = rec["coverage_hits"] / rec["coverage_total"]
    ax.plot([lo, hi], [y, y], color=style["color"], lw=1.0, solid_capstyle="butt", zorder=2)
    ax.plot([c], [y], ls="none", ms=4, mew=0.8, zorder=3, label=label,
            **{k: v for k, v in style.items() if k != "color"})


def refs(ax):
    ax.axvline(GATE_C, color=S.INK, lw=0.6, ls="--", zorder=1)
    ax.axvline(0.95, color=S.GREY_DARK, lw=0.6, ls=":", zorder=1)


def main():
    S.setup()
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.FULL_WIDTH, 2.2), constrained_layout=True,
                               gridspec_kw=dict(width_ratios=[1.35, 1]))

    offsets = np.array([-0.22, 0.0, 0.22])
    for (path, label, style), off in zip(NULLS, offsets):
        summ = S.load(path)["summary"]
        for i, c in enumerate(CONDITIONS):
            interval(a, i + off, summ[c], style, label=label if i == 0 else None)
    refs(a)
    a.set_yticks(range(len(CONDITIONS)))
    a.set_yticklabels([COND_LABEL[c] for c in CONDITIONS])
    a.invert_yaxis()
    a.set_xlim(0, 1.0)
    a.set_xlabel("coverage of the 95% band (of 90)")
    fig.legend(*a.get_legend_handles_labels(), loc="outside upper left", ncol=3, handletextpad=0.2)
    a.annotate("82/90", (GATE_C, 1), xycoords=("data", "axes fraction"), xytext=(-2, -1),
               textcoords="offset points", ha="right", va="top", fontsize=6.5)
    S.panel_label(a, "(a)", x=-0.42, y=1.0)

    rc = S.load("stage1/summary_160m.json")["regime_c"]
    style = NULLS[0][2]
    for i, t in enumerate(S.TYPES):
        interval(b, i, rc[t], style)
    refs(b)
    b.set_yticks(range(len(S.TYPES)))
    b.set_yticklabels([S.TYPE_LABEL[t] for t in S.TYPES])
    b.invert_yaxis()
    b.set_xlim(0.7, 1.0)
    b.set_xlabel("coverage, 160M residual noise")
    S.panel_label(b, "(b)", x=-0.42, y=1.0)
    S.save(fig, "coverage.pdf")


if __name__ == "__main__":
    main()
