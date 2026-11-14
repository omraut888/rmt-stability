"""Figure: regime-gate statistics at step 0 and after training, and the best-case fit.

Reads
  results/stage1/summary_trajectory_<size>.json  gates (a) and (b) per matrix (A2.3 (ii))
  results/stage1/summary_best_mp_fit.json        best-case sigma for gate (a) (A3.2, A4.1)
  results/extension/ext_<model>_<rev>.json        best-case fits of 1B, 1.4B, 6.9B, 12B (A9.5, A10.1)
No weights are read.

  gate_stats.pdf  (a) every matrix of Pythia-70M, 160M and 410M at step0 (grey) and
                  step143000 (teal): bulk KS for gate (a) against bulk-vector IPR for gate (b),
                  each divided by its shape's threshold. A matrix is in the regime only
                  inside the dashed corner (both <= 1). Marker shape is model size.
                  (b) the trained matrix-checkpoints at step72000 and step143000, all seven
                  Pythia sizes (504 for 70M-410M, 1296 for 1B-12B): best-case KS, minimised
                  over sigma, against KS at the median sigma_hat, both divided by the threshold.
                  Points below the diagonal are where the search helped. Two fall below 1, both
                  1B attention.dense layer 15 (0.98 at step72000, 0.95 at step143000).
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S

STEPS = {"step0": S.GREY, "step143000": S.TEAL}
STEP_LABEL = {"step0": "step 0", "step143000": "step 143000"}


def ratios(model, rev):
    d = S.load(f"stage1/summary_trajectory_{model}.json")
    ths = d["settings"]["thresholds"]
    by_sq = {s.split("x")[0] == s.split("x")[1]: th for s, th in ths.items()}
    ks, ipr = [], []
    for t in S.TYPES:
        th = by_sq[not t.startswith("mlp")]
        ks += [v / th["ks_q99"] for v in d["summary"][t][rev]["bulk_ks"]["per_layer"]]
        ipr += [v / th["ipr_q99"] for v in d["summary"][t][rev]["bulk_ipr"]["per_layer"]]
    return np.array(ks), np.array(ipr)


def main():
    S.setup()
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.FULL_WIDTH, 2.4), constrained_layout=True)

    for rev, colour in STEPS.items():
        for m in S.MODELS:
            ks, ipr = ratios(m, rev)
            a.scatter(ks, ipr, s=7, marker=S.MODEL_STYLE[m]["marker"], facecolor="none",
                      edgecolor=colour, lw=0.6, zorder=3 if rev == "step0" else 2)
    a.set_xscale("log")
    a.set_yscale("log")
    a.axvline(1.0, color=S.INK, lw=0.6, ls="--", zorder=1)
    a.axhline(1.0, color=S.INK, lw=0.6, ls="--", zorder=1)
    a.set_xlabel("bulk KS / threshold for gate (a)")
    a.set_ylabel("bulk IPR / threshold for gate (b)")
    handles = [plt.Line2D([], [], ls="none", marker="o", mfc="none", mec=c, label=STEP_LABEL[r])
               for r, c in STEPS.items()]
    handles += [plt.Line2D([], [], ls="none", marker=S.MODEL_STYLE[m]["marker"], mfc="none",
                           mec=S.INK, label=S.MODEL_LABEL[m]) for m in S.MODELS]
    a.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handletextpad=0.2,
             labelspacing=0.3, columnspacing=0.8, borderaxespad=0.2)
    S.panel_label(a, "(a)", x=-0.22, y=1.04)

    bf = S.load("stage1/summary_best_mp_fit.json")["models"]
    lo, hi = np.inf, 0
    for m in S.ALL_MODELS:
        if m in S.STAGE1_MODELS:
            recs = list(bf[m]["matrices"].values())
        else:
            recs = [c for rev in ("step72000", "step143000") for c in S.ext_record(m, rev)["matrices"].values()]
        x = np.array([r["bulk_ks"] / r["ks_threshold"] for r in recs])
        y = np.array([r["best_ks"] / r["ks_threshold"] for r in recs])
        lo, hi = min(lo, y.min(), x.min()), max(hi, x.max())
        st = S.ALL_STYLE[m]
        b.scatter(x, y, s=5, marker=st["marker"], facecolor="none", edgecolor=st["color"], lw=0.5,
                  label=f"Pythia-{S.ALL_LABEL[m]}", zorder=3)
    lim = (min(lo, 1.0) / 1.3, hi * 1.3)
    b.plot(lim, lim, color=S.GREY_DARK, lw=0.6, zorder=1)
    S.gate_line(b)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(lim)
    b.set_ylim(lim)
    b.set_xlabel(r"KS / threshold at median $\hat\sigma$")
    b.set_ylabel(r"best-case KS / threshold")
    b.legend(loc="upper left", handletextpad=0.2, ncol=2, columnspacing=0.6, labelspacing=0.25)
    S.panel_label(b, "(b)", x=-0.22, y=1.04)
    S.save(fig, "gate_stats.pdf")


if __name__ == "__main__":
    main()
