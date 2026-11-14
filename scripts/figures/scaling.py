"""Figure: departure from the bulk reference against model size, 70M to 12B, at step 143000.

Reads
  results/stage1/summary_trajectory_<size>.json   70M, 160M, 410M (per-layer bulk KS, thresholds)
  results/extension/ext_<model>_step143000.json   1B, 1.4B, 6.9B, 12B (per-matrix records)
No weights are read. 2.8B is not shown: it is not counted (A9.3, A9.10.3).

  scaling.pdf  (a) bulk KS / its shape's (a) threshold, median and interquartile range over
               all matrices of each model, against nominal parameters (log-log). 1 is the gate.
               (b) absolute bulk KS, same summary, with each shape's (a) threshold drawn as a
               step line (solid: square h x h; dotted: MLP h x 4h). The ratio in (a) grows with
               size mostly because the threshold falls, while the absolute KS in (b) does not grow
               (A10.4 (vi)).
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S

REV = "step143000"


def model_values(model):
    """(ratios, absolute KS, {"square": threshold, "mlp": threshold}) over all matrices."""
    if model in S.STAGE1_MODELS:
        d = S.load(f"stage1/summary_trajectory_{model}.json")
        by_sq = {s.split("x")[0] == s.split("x")[1]: th["ks_q99"] for s, th in d["settings"]["thresholds"].items()}
        ks, ratio = [], []
        for t in S.TYPES:
            th = by_sq[not t.startswith("mlp")]
            v = d["summary"][t][REV]["bulk_ks"]["per_layer"]
            ks += v
            ratio += [x / th for x in v]
        return np.array(ratio), np.array(ks), {"square": by_sq[True], "mlp": by_sq[False]}
    m = S.ext_record(model, REV)["matrices"].values()
    th = {}
    for c in m:
        th["mlp" if c["type"].startswith("mlp") else "square"] = c["ks_threshold"]
    return (np.array([c["bulk_ks"] / c["ks_threshold"] for c in m]), np.array([c["bulk_ks"] for c in m]), th)


def summary(ax, x, v, st):
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    ax.plot([x, x], [q1, q3], color=st["color"], lw=0.9, zorder=2)
    ax.plot([x], [med], ls="none", marker=st["marker"], color=st["color"], ms=4.5, zorder=3)


def edges(xs):
    """Bin edges halfway (in log) between neighbouring models, for the threshold step lines."""
    lx = np.log10(xs)
    mid = (lx[1:] + lx[:-1]) / 2
    return 10 ** np.concatenate([[lx[0] - (mid[0] - lx[0])], mid, [lx[-1] + (lx[-1] - mid[-1])]])


def main():
    S.setup()
    vals = {m: model_values(m) for m in S.ALL_MODELS}
    xs = np.array([S.NOMINAL_PARAMS[m] for m in S.ALL_MODELS])
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.FULL_WIDTH, 2.3), constrained_layout=True)
    for m, x in zip(S.ALL_MODELS, xs):
        summary(a, x, vals[m][0], S.ALL_STYLE[m])
        summary(b, x, vals[m][1], S.ALL_STYLE[m])
    S.gate_line(a)
    e = edges(xs)
    for key, ls, label in (("square", "-", r"threshold, $h\times h$"), ("mlp", ":", r"threshold, $h\times 4h$")):
        th = [vals[m][2][key] for m in S.ALL_MODELS]
        b.stairs(th, e, color=S.GREY_DARK, lw=0.8, ls=ls, label=label, baseline=None, zorder=1)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([S.ALL_LABEL[m] for m in S.ALL_MODELS], rotation=45)
        ax.minorticks_off()
        ax.set_xlim(e[0], e[-1])
        ax.set_xlabel("Pythia model (nominal parameters, log scale)")
    a.set_ylabel("bulk KS / threshold")
    b.set_ylabel("bulk KS")
    b.legend(loc="center right", handlelength=1.8)
    S.panel_label(a, "(a)", x=-0.2, y=1.04)
    S.panel_label(b, "(b)", x=-0.2, y=1.04)
    S.save(fig, "scaling.pdf")


if __name__ == "__main__":
    main()
