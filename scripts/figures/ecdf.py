"""Figures: signed ECDF - MP curves of trained matrices (A11.2) and of rank-matched controls (A15).

Reads
  results/extension/a11_ecdf_{160m,1b,12b}.json        trained representative matrices (A11.2)
  results/extension/a11_control_desc_cell<ii>.json      re-simulated controls (A15), representative replicate
  results/extension/a11_control_summary.json            r/m bands of the trained matrices per shape
No weights are read.

  ecdf_trained_vs_control.pdf       (new Figure 1) rows Pythia-160M, 1B, 12B (shapes 768, 2048, 5120); one
                                    panel per matrix type. The bulk ECDF - MP at sigma_hat of the trained
                                    representative matrix at step143000 (ink), against the representative S1 and
                                    S2 controls (violet, solid and dashed) of the same shape and the r/m band
                                    that contains the trained matrix's observed r/m.
  ecdf_trained_vs_control_best.pdf  the same at each matrix's best-case sigma (appendix).
  ecdf_trained_onset.pdf            trained only: step0, first failing checkpoint and step143000 at sigma_hat
                                    (appendix). Needs no A15 records.

The x axis is lambda / lambda_plus. Every control comparison carries the A14.2 rank-matching caveat (the
controls' TW99 counts are 0.43-0.56 (S1) and 0.64-0.87 (S2) of the planted r/m), which the caption must state.

Usage: python ecdf.py [--onset-only]   (without A15 records, only ecdf_trained_onset.pdf can be built)
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

import style as S

MODELS = ["160m", "1b", "12b"]
MODEL_LABEL = {"160m": "Pythia-160M", "1b": "Pythia-1B", "12b": "Pythia-12B"}
SHAPES = ["768x768", "768x3072", "2048x2048", "2048x8192", "5120x5120", "5120x20480"]
LEVELS = ["p10", "p50", "p90"]
FAMILIES = ["S1", "S2"]


def cell_index(shape, level, family):
    return (SHAPES.index(shape) * len(LEVELS) + LEVELS.index(level)) * len(FAMILIES) + FAMILIES.index(family)


def band_for(rm, bands):
    """The r/m band (p10, p50, p90) whose trained range contains rm; the nearest band if none does."""
    for lv in LEVELS:
        lo, hi = bands[lv]["rm_range"]
        if lo <= rm <= hi:
            return lv
    return min(LEVELS, key=lambda lv: min(abs(rm - bands[lv]["rm_range"][0]), abs(rm - bands[lv]["rm_range"][1])))


def trained(model, load=S.load):
    """{type: (key, shape, first_failure, curves by revision)} from the committed A11.2 record."""
    d = load(f"extension/a11_ecdf_{model}.json")["matrices"]
    return {v["type"]: (k, v["shape"], v["first_failure"], v["curves"]) for k, v in d.items()}


def control_curve(shape, level, family, scale, load=S.load):
    """The representative replicate's curve of an A15 control cell (None if the record is missing)."""
    try:
        d = load(f"extension/a11_control_desc_cell{cell_index(shape, level, family):02d}.json")
    except FileNotFoundError:
        return None
    assert (d["cell"]["shape"], d["cell"]["level"], d["cell"]["family"]) == (shape, level, family)
    rep = [r for r in d["replicates"] if r["rep"] == d["representative_rep"]][0]
    return rep["curves"][scale]


def pairs(scale, load=S.load):
    """[(model, type, trained curve at step143000, band, {family: control curve})] for the main figure."""
    bands = load("extension/a11_control_summary.json")["trained"]
    out = []
    for model in MODELS:
        for t, (key, shape, _, curves) in trained(model, load).items():
            c = curves["step143000"][scale]
            lv = band_for(curves["step143000"]["sigma_hat"]["excluded_fraction"], bands[shape])
            out.append((model, t, c, lv, {f: control_curve(shape, lv, f, scale, load) for f in FAMILIES}))
    return out


def draw(ax, c, **kw):
    x = np.asarray(c["x"]) / c["lambda_plus"]
    ax.plot(x, c["bulk"], **kw)


def grid():
    fig, axes = plt.subplots(len(MODELS), len(S.TYPES), figsize=(S.FULL_WIDTH, 3.6), sharex=True, sharey="row",
                             constrained_layout=True)
    for ax in axes.flat:
        ax.axhline(0, color=S.GREY_DARK, lw=0.5, zorder=1)
        ax.axvline(1, color=S.GREY, lw=0.5, ls=":", zorder=1)
        ax.set_xlim(0, 1.15)
        ax.tick_params(labelsize=6)
    for j, t in enumerate(S.TYPES):
        axes[0, j].set_title(S.TYPE_LABEL[t], fontsize=7)
    for i, m in enumerate(MODELS):
        axes[i, 0].set_ylabel(f"{MODEL_LABEL[m]}\nECDF $-$ MP", fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel(r"$\lambda/\lambda_+$", fontsize=7)
    return fig, axes


def trained_vs_control(scale, name, load=S.load):
    rows = pairs(scale, load)
    missing = [(m, t) for m, t, _, _, cc in rows if any(v is None for v in cc.values())]
    if missing:
        raise SystemExit(f"A15 control records missing for {len(missing)} panels (e.g. {missing[0]}): "
                         "run and commit a11.py control-desc first, or use --onset-only")
    fig, axes = grid()
    for m, t, c, lv, cc in rows:
        ax = axes[MODELS.index(m), S.TYPES.index(t)]
        draw(ax, cc["S1"], color=S.VIOLET, lw=0.9, label="control S1", zorder=2)
        draw(ax, cc["S2"], color=S.VIOLET, lw=0.9, ls="--", label="control S2", zorder=2)
        draw(ax, c, color=S.INK, lw=1.1, label="trained, step 143000", zorder=3)
        ax.annotate(lv, (0.97, 0.05), xycoords="axes fraction", ha="right", fontsize=5.5, color=S.GREY_DARK)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=3, fontsize=6.5)
    S.save(fig, name)


def onset(load=S.load):
    fig, axes = grid()
    shade = {"step0": dict(color=S.GREY, lw=0.8), "first": dict(color=S.GREY_DARK, lw=0.9, ls="--"),
             "step143000": dict(color=S.INK, lw=1.1)}
    for m in MODELS:
        for t, (_, _, first, curves) in trained(m, load).items():
            ax = axes[MODELS.index(m), S.TYPES.index(t)]
            draw(ax, curves["step0"]["sigma_hat"], label="step 0", zorder=2, **shade["step0"])
            draw(ax, curves[first]["sigma_hat"], label="first failing checkpoint", zorder=2, **shade["first"])
            draw(ax, curves["step143000"]["sigma_hat"], label="step 143000", zorder=3, **shade["step143000"])
            ax.annotate(first.replace("step", "step "), (0.97, 0.05), xycoords="axes fraction", ha="right",
                        fontsize=5.5, color=S.GREY_DARK)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=3, fontsize=6.5)
    S.save(fig, "ecdf_trained_onset.pdf")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--onset-only", action="store_true")
    a = p.parse_args(argv)
    S.setup()
    onset()
    if not a.onset_only:
        trained_vs_control("sigma_hat", "ecdf_trained_vs_control.pdf")
        trained_vs_control("best_case", "ecdf_trained_vs_control_best.pdf")


if __name__ == "__main__":
    main()
