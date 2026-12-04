"""Figure: the rank-matched Gaussian control (A11.1) next to trained matrices of the same shape and r/m band.

Reads
  results/extension/a11_control_cell<ii>.json   the 36 cells (100 matrices each)
  results/extension/a11_control_summary.json    labels and bands (control-summary)
  results/stage1/summary_trajectory_160m.json, results/stage1/summary_best_mp_fit.json   160M
  results/extension/ext_{1b,1.4b,12b}_{step72000,step143000}.json                        1B, 1.4B, 12B
No weights are read.

  a11_control.pdf   (a) gate (a) at the median-based sigma_hat, (b) best-case (a): KS over the gate
                    threshold, per shape and r/m band (p10, p50, p90). For each band: trained matrices of
                    that shape in the band (tertiles of observed r/m, as in control-summary; median and
                    10th-90th percentile), and the S1 and S2 controls of that cell (median and 10th-90th
                    percentile over 100 matrices). Values above the line fail.

The controls' planted r/m comes from the trained matrices' observed TW99 counts, and the controls show
0.43-0.56 (S1) and 0.64-0.87 (S2) of it as outliers (a11_control_secondary.json): a trained matrix in a band
likely carries more signal rank than the control in that band. The caption must say so.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

import style as S

SHAPES = ["768x768", "768x3072", "2048x2048", "2048x8192", "5120x5120", "5120x20480"]
SHAPE_SOURCE = {"768x768": ("160m",), "768x3072": ("160m",), "2048x2048": ("1b", "1.4b"),
                "2048x8192": ("1b", "1.4b"), "5120x5120": ("12b",), "5120x20480": ("12b",)}
LEVELS = ["p10", "p50", "p90"]
FAMILIES = ["S1", "S2"]
SHAPE_LABEL = {"768x768": "768²", "768x3072": "768×3072", "2048x2048": "2048²", "2048x8192": "2048×8192",
               "5120x5120": "5120²", "5120x20480": "5120×20480"}


def cell_index(shape, level, family):
    return (SHAPES.index(shape) * len(LEVELS) + LEVELS.index(level)) * len(FAMILIES) + FAMILIES.index(family)


def control(shape, level, family):
    """(KS / threshold at sigma_hat, best-case KS / threshold) for the 100 matrices of a cell."""
    d = S.load(f"extension/a11_control_cell{cell_index(shape, level, family):02d}.json")
    assert (d["cell"]["shape"], d["cell"]["level"], d["cell"]["family"]) == (shape, level, family)
    t = d["thresholds"]["ks_q99"]
    return (np.array([x["bulk_ks"] / t for x in d["matrices"]]), np.array([x["best_ks"] / t for x in d["matrices"]]))


def trained(shape):
    """[(r/m, pass_a, KS / threshold at sigma_hat, best-case KS / threshold)] in the order of a11.trained_rows."""
    m = int(shape.split("x")[0])
    sq = shape.split("x")[0] == shape.split("x")[1]
    out = []
    for model in SHAPE_SOURCE[shape]:
        for rev in ("step72000", "step143000"):
            if model == "160m":
                tr = S.load(f"stage1/summary_trajectory_{model}.json")["summary"]
                bf = S.load("stage1/summary_best_mp_fit.json")["models"][model]["matrices"]
                for t, v in tr.items():
                    if (not t.startswith("mlp")) == sq:
                        for i, r in enumerate(v[rev]["r_tw99"]["per_layer"]):
                            b = bf[f"{rev}/{t}/{i}"]
                            out.append((r / m, b["pass_a"], b["bulk_ks"] / b["ks_threshold"], b["best_ks"] / b["ks_threshold"]))
            else:
                rec = S.ext_record(model, rev)
                out += [(c["r_tw99"] / m, c["pass_a"], c["bulk_ks"] / c["ks_threshold"], c["best_ks"] / c["ks_threshold"])
                        for c in rec["matrices"].values() if c["shape"] == shape]
    return out


def trained_bands(shape):
    """Tertiles of observed r/m, sorted exactly as control-summary sorts (r/m, pass_a)."""
    rows = sorted(trained(shape), key=lambda r: (r[0], r[1]))
    return {lv: [rows[i] for i in b] for lv, b in zip(LEVELS, np.array_split(np.arange(len(rows)), 3))}


def check_bands(bands, summary):
    """The bands must be those of a11_control_summary.json (size and r/m range)."""
    for s, by in bands.items():
        for lv, rows in by.items():
            ref = summary["trained"][s][lv]
            assert len(rows) == ref["n"] and [rows[0][0], rows[-1][0]] == ref["rm_range"], f"band {s} {lv}"


def interval(ax, x, v, **kw):
    lo, med, hi = np.percentile(v, [10, 50, 90])
    ax.plot([x, x], [lo, hi], color=kw.get("color"), lw=0.9, solid_capstyle="butt", zorder=2)
    ax.plot([x], [med], ls="none", zorder=3, **kw)


def main():
    S.setup()
    summary = S.load("extension/a11_control_summary.json")
    bands = {s: trained_bands(s) for s in SHAPES}
    check_bands(bands, summary)
    style = {"trained": dict(color=S.INK, marker="s", ms=3.6, mfc=S.INK, mec=S.INK),
             "S1": dict(color=S.VIOLET, marker="o", ms=3.6, mfc=S.VIOLET, mec=S.VIOLET),
             "S2": dict(color=S.VIOLET, marker="o", ms=3.6, mfc="white", mec=S.VIOLET)}
    label = {"trained": "trained, same shape and r/m band", "S1": "spread-strength controls",
             "S2": "resampled-strength controls"}
    off = {"trained": -0.22, "S1": 0.0, "S2": 0.22}

    fig, axes = plt.subplots(2, 1, figsize=(S.FULL_WIDTH, 3.9), sharex=True, constrained_layout=True)
    for k, (ax, name) in enumerate(zip(axes, ("bulk-fit test at $\\hat\\sigma$", "bulk-fit test, best-case scale"))):
        for i, s in enumerate(SHAPES):
            for j, lv in enumerate(LEVELS):
                x = i * 3.6 + j
                interval(ax, x + off["trained"], [r[2 + k] for r in bands[s][lv]], **style["trained"],
                         label=label["trained"] if (i, j) == (0, 0) else None)
                for f in FAMILIES:
                    interval(ax, x + off[f], control(s, lv, f)[k], **style[f], label=label[f] if (i, j) == (0, 0) else None)
            if i:
                ax.axvline(i * 3.6 - 0.8, color=S.GREY, lw=0.5, zorder=0)
        S.gate_line(ax)
        ax.set_yscale("log")
        ax.set_ylabel(f"KS / threshold,\n{name}")
        S.panel_label(ax, "(a)" if k == 0 else "(b)", x=-0.11, y=1.04)
    axes[0].legend(loc="upper left", ncol=3, fontsize=6.5, handletextpad=0.3, columnspacing=1.0)
    ticks = [i * 3.6 + j for i in range(len(SHAPES)) for j in range(len(LEVELS))]
    axes[1].set_xticks(ticks, [lv for _ in SHAPES for lv in LEVELS], fontsize=6)
    for i, s in enumerate(SHAPES):
        axes[1].annotate(SHAPE_LABEL[s], (i * 3.6 + 1, 0), xycoords=("data", "axes fraction"), xytext=(0, -18),
                         textcoords="offset points", ha="center", va="top", fontsize=7)
    axes[1].set_xlim(-0.7, (len(SHAPES) - 1) * 3.6 + 2.7)
    S.save(fig, "a11_control.pdf")


if __name__ == "__main__":
    main()
